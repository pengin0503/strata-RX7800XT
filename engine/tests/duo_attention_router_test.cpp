// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// engine/tests/duo_attention_router_test.cpp
//
// Standalone C++20 unit tests for strata::core::duo_attention_router.hpp.

#include "strata/core/duo_attention_router.hpp"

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

void test_dynamic_env_toggle() {
    // Default OFF when unset.
    unsetenv("STRATA_DUO_ATTENTION");
    CHECK(!duo_attention_enabled());

    // Truthy values (case-insensitive + whitespace).
    setenv("STRATA_DUO_ATTENTION", "1", 1);
    CHECK(duo_attention_enabled());

    setenv("STRATA_DUO_ATTENTION", "0", 1);
    CHECK(!duo_attention_enabled());

    setenv("STRATA_DUO_ATTENTION", "true", 1);
    CHECK(duo_attention_enabled());

    setenv("STRATA_DUO_ATTENTION", "FALSE", 1);
    CHECK(!duo_attention_enabled());

    setenv("STRATA_DUO_ATTENTION", "  On  ", 1);
    CHECK(duo_attention_enabled());

    setenv("STRATA_DUO_ATTENTION", "off", 1);
    CHECK(!duo_attention_enabled());

    setenv("STRATA_DUO_ATTENTION", "YeS", 1);
    CHECK(duo_attention_enabled());

    setenv("STRATA_DUO_ATTENTION", "no", 1);
    CHECK(!duo_attention_enabled());

    setenv("STRATA_DUO_ATTENTION", "   ", 1);
    CHECK(!duo_attention_enabled());

    setenv("STRATA_DUO_ATTENTION", "maybe", 1);
    CHECK(!duo_attention_enabled());

    // Clean up.
    unsetenv("STRATA_DUO_ATTENTION");
    CHECK(!duo_attention_enabled());
}

void test_online_ema_classification() {
    DuoAttentionConfig cfg{};
    cfg.num_layers                    = 32U;
    cfg.num_kv_heads                  = 8U;
    cfg.sink_tokens                   = 128U;
    cfg.recent_window                 = 1024U;
    cfg.mode                          = DuoClassificationMode::TopRatio;
    cfg.retrieval_head_ratio          = 0.35;  // ceil(256 * 0.35) = 90 retrieval heads
    cfg.retrieval_threshold           = 0.40;
    cfg.min_retrieval_heads_per_layer = 1U;
    cfg.ema_alpha                     = 0.25;

    DuoAttentionRouter router(cfg);
    CHECK(router.valid());
    CHECK(router.total_heads() == 256U);

    // Designate first 90 heads (across layers) as synthetic retrieval heads (high middle_mass),
    // and remaining 166 heads as synthetic streaming heads (high sink + recent mass).
    // Distribute retrieval heads so every layer has at least 2 (first 26 layers get 3, last 6 get 2 => 90).
    auto is_synthetic_retrieval = [](uint32_t l, uint32_t h) {
        const uint32_t quota = (l < 26U) ? 3U : 2U;
        return h < quota;
    };

    for (int step = 0; step < 12; ++step) {
        for (uint32_t l = 0U; l < cfg.num_layers; ++l) {
            for (uint32_t h = 0U; h < cfg.num_kv_heads; ++h) {
                if (is_synthetic_retrieval(l, h)) {
                    CHECK(router.observe_head_attention(l, h, 0.10, 0.18, 0.72));
                } else {
                    CHECK(router.observe_head_attention(l, h, 0.48, 0.49, 0.03));
                }
            }
        }
    }

    router.reclassify();
    CHECK(router.retrieval_head_count() == 90U);
    CHECK(router.streaming_head_count() == 166U);

    for (uint32_t l = 0U; l < cfg.num_layers; ++l) {
        for (uint32_t h = 0U; h < cfg.num_kv_heads; ++h) {
            const DuoHeadState* st = router.head_state(l, h);
            CHECK(st != nullptr);
            CHECK(st->observations == 12U);
            CHECK(st->calibrated);
            if (is_synthetic_retrieval(l, h)) {
                CHECK(router.is_retrieval_head(l, h));
                CHECK(!router.is_streaming_head(l, h));
                CHECK(std::fabs(st->gate_score - 0.72) < 1e-6);
            } else {
                CHECK(router.is_streaming_head(l, h));
                CHECK(!router.is_retrieval_head(l, h));
                CHECK(std::fabs(st->gate_score - 0.03) < 1e-6);
            }
        }
    }

    // Threshold classification should produce the exact same split.
    CHECK(router.classify_by_threshold(0.40));
    CHECK(router.retrieval_head_count() == 90U);
    CHECK(router.streaming_head_count() == 166U);
}

void test_offline_gate_score_loading() {
    DuoAttentionConfig cfg{};
    cfg.num_layers                    = 4U;
    cfg.num_kv_heads                  = 4U;
    cfg.mode                          = DuoClassificationMode::Threshold;
    cfg.retrieval_threshold           = 0.50;
    cfg.min_retrieval_heads_per_layer = 0U;

    DuoAttentionRouter router(cfg);
    CHECK(router.valid());

    std::vector<double> scores = {
        0.95, 0.10, 0.60, 0.05,
        0.20, 0.80, 0.30, 0.49,
        1.50, -0.2, 0.50, 0.00,  // out-of-range finite values clamp to [0, 1]
        0.10, 0.10, 0.10, 0.10
    };
    CHECK(router.load_gate_scores(scores, true));

    // Clamping verification.
    CHECK(std::fabs(router.gate_score(2U, 0U) - 1.0) < 1e-12);
    CHECK(std::fabs(router.gate_score(2U, 1U) - 0.0) < 1e-12);

    // Threshold >= 0.50 => 5 heads: (0,0), (0,2), (1,1), (2,0), (2,2).
    CHECK(router.retrieval_head_count() == 5U);
    CHECK(router.streaming_head_count() == 11U);
    CHECK(router.is_retrieval_head(0U, 0U));
    CHECK(router.is_retrieval_head(0U, 2U));
    CHECK(router.is_retrieval_head(1U, 1U));
    CHECK(router.is_retrieval_head(2U, 0U));
    CHECK(router.is_retrieval_head(2U, 2U));
    CHECK(router.is_streaming_head(1U, 3U));
    CHECK(router.layer_retrieval_count(3U) == 0U);

    // Atomic rejection on wrong size or NaN entry (existing scores preserved).
    std::vector<double> bad_size(10U, 0.5);
    CHECK(!router.load_gate_scores(bad_size));
    CHECK(router.retrieval_head_count() == 5U);

    std::vector<double> bad_nan = scores;
    bad_nan[7] = std::numeric_limits<double>::quiet_NaN();
    CHECK(!router.load_gate_scores(bad_nan));
    CHECK(std::fabs(router.gate_score(1U, 3U) - 0.49) < 1e-12);
}

void test_per_layer_safety_floor() {
    DuoAttentionConfig cfg{};
    cfg.num_layers                    = 4U;
    cfg.num_kv_heads                  = 8U;
    cfg.mode                          = DuoClassificationMode::TopRatio;
    cfg.retrieval_head_ratio          = 0.25;  // 8 heads globally (all in layer 0)
    cfg.min_retrieval_heads_per_layer = 2U;    // safety floor: >= 2 per layer

    DuoAttentionRouter router(cfg);
    CHECK(router.valid());

    // Layer 0 has all high scores [0.90..0.97]; layers 1..3 have low scores [0.01..0.08].
    for (uint32_t h = 0U; h < 8U; ++h) {
        CHECK(router.set_gate_score(0U, h, 0.90 + 0.01 * static_cast<double>(h)));
        CHECK(router.set_gate_score(1U, h, 0.01 + 0.01 * static_cast<double>(h)));
        CHECK(router.set_gate_score(2U, h, 0.08 - 0.01 * static_cast<double>(h)));
        CHECK(router.set_gate_score(3U, h, 0.02));  // all tied -> deterministic head 0, 1
    }

    router.reclassify();

    // Layer 0 keeps all 8 from TopRatio; layers 1, 2, 3 each get 2 promoted by floor => 14 total.
    CHECK(router.layer_retrieval_count(0U) == 8U);
    CHECK(router.layer_retrieval_count(1U) == 2U);
    CHECK(router.layer_retrieval_count(2U) == 2U);
    CHECK(router.layer_retrieval_count(3U) == 2U);
    CHECK(router.retrieval_head_count() == 14U);
    CHECK(router.streaming_head_count() == 18U);

    // Layer 1 highest scores are heads 7 (0.08) and 6 (0.07).
    CHECK(router.is_retrieval_head(1U, 7U));
    CHECK(router.is_retrieval_head(1U, 6U));
    CHECK(router.is_streaming_head(1U, 0U));

    // Layer 2 highest scores are heads 0 (0.08) and 1 (0.07).
    CHECK(router.is_retrieval_head(2U, 0U));
    CHECK(router.is_retrieval_head(2U, 1U));
    CHECK(router.is_streaming_head(2U, 7U));

    // Layer 3 tied -> deterministic tie-break promotes heads 0 and 1.
    CHECK(router.is_retrieval_head(3U, 0U));
    CHECK(router.is_retrieval_head(3U, 1U));
    CHECK(router.is_streaming_head(3U, 2U));

    // Floor larger than num_kv_heads is clamped safely to num_kv_heads.
    cfg.min_retrieval_heads_per_layer = 99U;
    CHECK(router.configure(cfg));
    CHECK(router.config().min_retrieval_heads_per_layer == cfg.num_kv_heads);
    CHECK(router.retrieval_head_count() == 32U);
}

void test_ring_buffer_slot_mapping_128k() {
    DuoAttentionConfig cfg{};
    cfg.num_layers                    = 2U;
    cfg.num_kv_heads                  = 2U;
    cfg.sink_tokens                   = 128U;
    cfg.recent_window                 = 1024U;
    cfg.mode                          = DuoClassificationMode::Threshold;
    cfg.retrieval_threshold           = 0.5;
    cfg.min_retrieval_heads_per_layer = 1U;

    DuoAttentionRouter router(cfg);
    CHECK(router.set_gate_score(0U, 0U, 0.9));  // Retrieval
    CHECK(router.set_gate_score(0U, 1U, 0.1));  // Streaming
    CHECK(router.set_gate_score(1U, 0U, 0.8));  // Retrieval
    CHECK(router.set_gate_score(1U, 1U, 0.2));  // Streaming
    router.reclassify();

    CHECK(router.is_retrieval_head(0U, 0U));
    CHECK(router.is_streaming_head(0U, 1U));
    CHECK(router.streaming_capacity_tokens() == 1152U);

    constexpr uint64_t k128K = 131072U;
    for (uint64_t pos = 0U; pos < k128K; ++pos) {
        const DuoSlotMapping rm = router.map_kv_slot(0U, 0U, pos);
        CHECK(rm.valid);
        CHECK(rm.role == DuoHeadRole::Retrieval);
        CHECK(rm.physical_slot == pos);
        CHECK(rm.is_sink == (pos < 128U));
        CHECK(!rm.evicted_previous);

        const DuoSlotMapping sm = router.map_kv_slot(0U, 1U, pos);
        CHECK(sm.valid);
        CHECK(sm.role == DuoHeadRole::Streaming);
        if (pos < 128U) {
            CHECK(sm.is_sink);
            CHECK(sm.physical_slot == pos);
            CHECK(!sm.evicted_previous);
        } else {
            CHECK(!sm.is_sink);
            const uint64_t expected_slot = 128U + ((pos - 128U) % 1024U);
            CHECK(sm.physical_slot == expected_slot);
            CHECK(sm.physical_slot >= 128U && sm.physical_slot < 1152U);
            CHECK(sm.evicted_previous == (pos >= 1152U));
        }
    }

    // Extreme position near UINT64_MAX must not overflow.
    const uint64_t max_pos = std::numeric_limits<uint64_t>::max();
    const DuoSlotMapping extreme = router.map_kv_slot(0U, 1U, max_pos);
    CHECK(extreme.valid);
    CHECK(extreme.physical_slot >= 128U && extreme.physical_slot < 1152U);
    CHECK(extreme.evicted_previous);

    // Token capacity queries.
    CHECK(router.head_kv_tokens(0U, 0U, k128K) == k128K);
    CHECK(router.head_kv_tokens(0U, 1U, k128K) == 1152U);
    CHECK(router.head_kv_tokens(0U, 1U, 500U) == 500U);

    // Streaming head with recent_window == 0 rejects non-sink positions safely.
    cfg.recent_window = 0U;
    CHECK(router.configure(cfg));
    CHECK(router.set_gate_score(0U, 0U, 0.9));
    CHECK(router.set_gate_score(0U, 1U, 0.1));
    router.reclassify();
    CHECK(router.map_kv_slot(0U, 1U, 10U).valid);
    CHECK(!router.map_kv_slot(0U, 1U, 128U).valid);
}

void test_memory_savings_128k_and_hardware_fit() {
    DuoAttentionConfig cfg{};
    cfg.num_layers                    = 32U;
    cfg.num_kv_heads                  = 8U;
    cfg.sink_tokens                   = 128U;
    cfg.recent_window                 = 1024U;
    cfg.mode                          = DuoClassificationMode::TopRatio;
    cfg.retrieval_head_ratio          = 0.35;  // 90 retrieval, 166 streaming
    cfg.min_retrieval_heads_per_layer = 1U;

    DuoAttentionRouter router(cfg);
    for (uint32_t l = 0U; l < cfg.num_layers; ++l) {
        for (uint32_t h = 0U; h < cfg.num_kv_heads; ++h) {
            const uint32_t quota = (l < 26U) ? 3U : 2U;
            CHECK(router.set_gate_score(l, h, (h < quota) ? 0.9 : 0.05));
        }
    }
    router.reclassify();
    CHECK(router.retrieval_head_count() == 90U);
    CHECK(router.streaming_head_count() == 166U);

    constexpr uint64_t k128K = 131072U;
    const DuoKvMemoryRequest req = DuoKvMemoryRequest::fp16(k128K, 128U, 0U);
    CHECK(req.bytes_per_token_per_head == 512U);

    const DuoMemorySavings s = router.compute_memory_savings(req);
    CHECK(s.valid);
    CHECK(!s.overflow_clamped);
    CHECK(s.total_head_count == 256U);
    CHECK(s.retrieval_head_count == 90U);
    CHECK(s.streaming_head_count == 166U);

    const uint64_t expected_full = 256ULL * k128K * 512ULL;  // 16 GiB
    const uint64_t expected_duo  = (90ULL * k128K + 166ULL * 1152ULL) * 512ULL;
    CHECK(s.full_kv_bytes == expected_full);
    CHECK(s.duo_kv_bytes == expected_duo);
    CHECK(s.saved_bytes == expected_full - expected_duo);
    CHECK(s.reduction_percent > 60.0 && s.reduction_percent < 66.0);
    CHECK(std::fabs(s.bandwidth_reduction_percent - s.reduction_percent) < 1e-12);

    // Hardware context fit:
    // Full KV at 512 B/tok/head * 256 heads = 131,072 B/token => 16 GiB fits 131,072 tokens,
    // 28 GiB fits 229,376 tokens. DuoAttention should more than 2.5x max context on both.
    CHECK(s.max_context_rx7800xt_full == 131072U);
    CHECK(s.max_context_dual_gpu_full == 229376U);
    CHECK(s.max_context_rx7800xt_duo > 350000U);
    CHECK(s.max_context_dual_gpu_duo > 620000U);

    // Realistic reserved model weights (e.g., 8 GiB weights on 16 GiB RX 7800 XT / 28 GiB dual-GPU).
    const DuoKvMemoryRequest req_with_weights =
        DuoKvMemoryRequest::k8v4(k128K, 128U, 8ULL * 1024ULL * 1024ULL * 1024ULL);
    CHECK(req_with_weights.bytes_per_token_per_head == 192U);
    const DuoMemorySavings sw = router.compute_memory_savings(req_with_weights);
    CHECK(sw.valid);
    CHECK(sw.reduction_percent > 60.0);
    CHECK(sw.max_context_rx7800xt_duo > 2U * sw.max_context_rx7800xt_full);
    CHECK(sw.max_context_dual_gpu_duo > 2U * sw.max_context_dual_gpu_full);

    // Short sequence <= streaming capacity => zero memory savings.
    const DuoMemorySavings s_short =
        router.compute_memory_savings(DuoKvMemoryRequest::int8(512U, 128U, 0U));
    CHECK(s_short.valid);
    CHECK(s_short.full_kv_bytes == s_short.duo_kv_bytes);
    CHECK(s_short.saved_bytes == 0U);
    CHECK(std::fabs(s_short.reduction_percent) < 1e-12);
}

void test_nan_inf_bounds_and_overflow_guards() {
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const double pinf = std::numeric_limits<double>::infinity();
    const double ninf = -std::numeric_limits<double>::infinity();

    // Invalid geometry rejected safely.
    DuoAttentionConfig bad_cfg{};
    bad_cfg.num_layers   = 0U;
    bad_cfg.num_kv_heads = 8U;
    DuoAttentionRouter invalid_router(bad_cfg);
    CHECK(!invalid_router.valid());
    CHECK(!invalid_router.set_gate_score(0U, 0U, 0.5));
    CHECK(!invalid_router.observe_head_attention(0U, 0U, 0.3, 0.3, 0.4));
    CHECK(!invalid_router.map_kv_slot(0U, 0U, 0U).valid);
    CHECK(!invalid_router.compute_memory_savings(DuoKvMemoryRequest::fp16(1024U, 128U)).valid);

    // Overflowing layer * head count rejected safely.
    bad_cfg.num_layers   = 100000U;
    bad_cfg.num_kv_heads = 100000U;
    CHECK(!invalid_router.configure(bad_cfg));
    CHECK(!invalid_router.valid());

    // NaN/Inf in config sanitized cleanly.
    DuoAttentionConfig cfg{};
    cfg.num_layers           = 2U;
    cfg.num_kv_heads         = 4U;
    cfg.retrieval_threshold  = qnan;
    cfg.retrieval_head_ratio = pinf;
    cfg.ema_alpha            = ninf;
    DuoAttentionRouter router(cfg);
    CHECK(router.valid());
    CHECK(std::isfinite(router.config().retrieval_threshold));
    CHECK(std::isfinite(router.config().retrieval_head_ratio));
    CHECK(std::isfinite(router.config().ema_alpha));
    CHECK(router.config().ema_alpha > 0.0 && router.config().ema_alpha <= 1.0);

    // Seed valid state on (0, 0).
    CHECK(router.observe_head_attention(0U, 0U, 0.2, 0.2, 0.6));
    const double baseline_score = router.gate_score(0U, 0U);
    CHECK(std::fabs(baseline_score - 0.6) < 1e-12);

    // NaN / Inf / negative / zero-sum observations must fail without corrupting state.
    CHECK(!router.observe_head_attention(0U, 0U, qnan, 0.2, 0.6));
    CHECK(!router.observe_head_attention(0U, 0U, 0.2, pinf, 0.6));
    CHECK(!router.observe_head_attention(0U, 0U, 0.2, 0.2, ninf));
    CHECK(!router.observe_head_attention(0U, 0U, -0.1, 0.5, 0.6));
    CHECK(!router.observe_head_attention(0U, 0U, 0.0, 0.0, 0.0));
    CHECK(std::fabs(router.gate_score(0U, 0U) - baseline_score) < 1e-12);
    CHECK(router.head_state(0U, 0U)->observations == 1U);

    // NaN / Inf in setters & classifiers rejected.
    CHECK(!router.set_gate_score(0U, 0U, qnan));
    CHECK(!router.set_gate_score(0U, 0U, pinf));
    CHECK(!router.set_gate_score(0U, 0U, ninf));
    CHECK(!router.classify_by_threshold(qnan));
    CHECK(!router.classify_by_ratio(pinf));
    CHECK(std::fabs(router.gate_score(0U, 0U) - baseline_score) < 1e-12);

    // Out-of-bounds indices handled safely.
    CHECK(!router.set_gate_score(2U, 0U, 0.5));
    CHECK(!router.set_gate_score(0U, 4U, 0.5));
    CHECK(!router.observe_head_attention(99U, 0U, 0.1, 0.1, 0.8));
    CHECK(router.head_state(2U, 0U) == nullptr);
    CHECK(!router.map_kv_slot(2U, 0U, 10U).valid);
    CHECK(router.head_kv_tokens(2U, 0U, 1024U) == 0U);

    // Integer overflow clamp in compute_memory_savings.
    DuoKvMemoryRequest huge{};
    huge.seq_len                  = std::numeric_limits<uint64_t>::max();
    huge.bytes_per_token_per_head = 512U;
    huge.reserved_non_kv_bytes    = kDuoDualGpuVramBytes + 1024ULL;  // > VRAM
    const DuoMemorySavings ov = router.compute_memory_savings(huge);
    CHECK(ov.valid);
    CHECK(ov.overflow_clamped);
    CHECK(ov.max_context_rx7800xt_full == 0U);
    CHECK(ov.max_context_rx7800xt_duo == 0U);
    CHECK(ov.max_context_dual_gpu_full == 0U);
    CHECK(ov.max_context_dual_gpu_duo == 0U);
}

void test_default_retrieval_uncalibrated_preserved() {
    // Regression: default_retrieval_uncalibrated=true must NOT demote uncalibrated heads
    // in TopRatio mode on configure(), nor let uncalibrated heads crowd out calibrated
    // retrieval heads during partial calibration.
    DuoAttentionConfig cfg{};
    cfg.num_layers                    = 4U;
    cfg.num_kv_heads                  = 4U;
    cfg.mode                          = DuoClassificationMode::TopRatio;
    cfg.retrieval_head_ratio          = 0.25;
    cfg.min_retrieval_heads_per_layer = 0U;
    cfg.default_retrieval_uncalibrated = true;

    DuoAttentionRouter router(cfg);
    CHECK(router.valid());
    CHECK(router.retrieval_head_count() == 16U);
    CHECK(router.streaming_head_count() == 0U);

    // Calibrate only 4 heads in layer 0: head 0 strong Retrieval (0.9), heads 1..3 Streaming (0.05).
    // With ratio=0.25 over 4 calibrated heads => ceil(4 * 0.25) = 1 calibrated retrieval head (0,0),
    // 3 calibrated streaming heads (0,1..3), and all 12 uncalibrated heads in layers 1..3 remain Retrieval.
    CHECK(router.set_gate_score(0U, 0U, 0.90));
    CHECK(router.set_gate_score(0U, 1U, 0.05));
    CHECK(router.set_gate_score(0U, 2U, 0.05));
    CHECK(router.set_gate_score(0U, 3U, 0.05));
    router.reclassify();

    CHECK(router.is_retrieval_head(0U, 0U));
    CHECK(router.is_streaming_head(0U, 1U));
    CHECK(router.is_streaming_head(0U, 2U));
    CHECK(router.is_streaming_head(0U, 3U));
    for (uint32_t l = 1U; l < 4U; ++l) {
        for (uint32_t h = 0U; h < 4U; ++h) {
            CHECK(router.is_retrieval_head(l, h));
        }
    }
    CHECK(router.retrieval_head_count() == 13U);
    CHECK(router.streaming_head_count() == 3U);

    // When default_retrieval_uncalibrated=false and floor=0, uncalibrated heads can be Streaming.
    cfg.default_retrieval_uncalibrated = false;
    cfg.mode                           = DuoClassificationMode::Threshold;
    cfg.retrieval_threshold            = 0.5;
    CHECK(router.configure(cfg));
    CHECK(router.retrieval_head_count() == 0U);
    CHECK(router.streaming_head_count() == 16U);
}

}  // namespace

int main() {
    run_test("dynamic_env_toggle", test_dynamic_env_toggle);
    run_test("online_ema_classification", test_online_ema_classification);
    run_test("offline_gate_score_loading", test_offline_gate_score_loading);
    run_test("per_layer_safety_floor", test_per_layer_safety_floor);
    run_test("ring_buffer_slot_mapping_128k", test_ring_buffer_slot_mapping_128k);
    run_test("memory_savings_128k_and_hardware_fit", test_memory_savings_128k_and_hardware_fit);
    run_test("nan_inf_bounds_and_overflow_guards", test_nan_inf_bounds_and_overflow_guards);
    run_test("default_retrieval_uncalibrated_preserved", test_default_retrieval_uncalibrated_preserved);

    std::printf("\nSummary: %d passed, %d failed\n", g_tests_passed, g_tests_failed);
    return (g_tests_failed == 0) ? 0 : 1;
}
