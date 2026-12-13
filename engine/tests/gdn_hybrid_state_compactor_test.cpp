// engine/tests/gdn_hybrid_state_compactor_test.cpp
//
// Standalone C++20 verification suite for Pack 22 Lane 6:
// GDN-Hybrid-State-Compactor (DeltaNet/GDN O(1) Linear-State + Softmax-KV
// Asymmetric VRAM Budget Optimizer).

#include "strata/core/gdn_hybrid_state_compactor.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string>

namespace {

using namespace strata::core;

int g_tests_passed = 0;

void set_env_var(const char* key, const char* value) {
#if defined(_WIN32)
    _putenv_s(key, value ? value : "");
#else
    if (value == nullptr) {
        unsetenv(key);
    } else {
        setenv(key, value, 1);
    }
#endif
}

struct ScopedEnvGuard {
    const char* key;
    explicit ScopedEnvGuard(const char* k) : key(k) {}
    ~ScopedEnvGuard() { set_env_var(key, nullptr); }
};

#define CHECK(cond)                                                                           \
    do {                                                                                      \
        if (!(cond)) {                                                                        \
            std::cerr << "FAIL [" << __FILE__ << ":" << __LINE__ << "]: " #cond << std::endl; \
            std::exit(1);                                                                     \
        }                                                                                     \
    } while (0)

GdnHybridModelConfig make_qwen35_hybrid_40l(
    std::uint64_t target_ctx = 196608ULL,
    SoftmaxKvPrecision kv_prec = SoftmaxKvPrecision::K8V4) {
    GdnHybridModelConfig cfg{};
    cfg.layers = GdnHybridStateCompactor::make_periodic_hybrid_layers(40u, 4u);  // 30 GDN + 10 Softmax
    cfg.gdn_num_heads = 32u;
    cfg.gdn_head_dim_k = 128u;
    cfg.gdn_head_dim_v = 128u;
    cfg.gdn_conv_channels = 8192u;
    cfg.gdn_conv_kernel = 4u;
    cfg.gdn_state_precision = GdnStatePrecision::FP32;

    cfg.softmax_num_kv_heads = 2u;
    cfg.softmax_head_dim = 256u;
    cfg.softmax_kv_precision = kv_prec;
    cfg.kv_quant_group_size = 32u;

    cfg.batch_size = 1u;
    cfg.target_context_tokens = target_ctx;
    cfg.allow_softmax_kv_eviction = false;
    cfg.allow_gdn_eviction = false;
    return cfg;
}

void test_dynamic_env_toggle() {
    ScopedEnvGuard g1(kEnvGdnHybridCompactor);
    ScopedEnvGuard g2(kEnvGdnHybridKvFp8);

    set_env_var(kEnvGdnHybridCompactor, nullptr);
    set_env_var(kEnvGdnHybridKvFp8, nullptr);
    CHECK(!gdn_hybrid_compactor_enabled());

    set_env_var(kEnvGdnHybridCompactor, "0");
    CHECK(!gdn_hybrid_compactor_enabled());

    set_env_var(kEnvGdnHybridCompactor, "true");
    CHECK(!gdn_hybrid_compactor_enabled());

    set_env_var(kEnvGdnHybridCompactor, "1");
    CHECK(gdn_hybrid_compactor_enabled());

    // Verify NOT static-cached: turning back off takes effect immediately.
    set_env_var(kEnvGdnHybridCompactor, "0");
    CHECK(!gdn_hybrid_compactor_enabled());

    set_env_var(kEnvGdnHybridCompactor, "1");
    CHECK(gdn_hybrid_compactor_enabled());

    // Violating STRATA_KV_FP8 disables compactor immediately.
    set_env_var(kEnvGdnHybridKvFp8, "1");
    CHECK(!gdn_hybrid_fp8_invariant_ok());
    CHECK(!gdn_hybrid_compactor_enabled());

    set_env_var(kEnvGdnHybridKvFp8, "0");
    CHECK(gdn_hybrid_fp8_invariant_ok());
    CHECK(gdn_hybrid_compactor_enabled());

    ++g_tests_passed;
}

void test_hybrid_3to1_multiplier_and_rx7800xt_192k_zero_ssd() {
    ScopedEnvGuard g_fp8(kEnvGdnHybridKvFp8);
    set_env_var(kEnvGdnHybridKvFp8, nullptr);

    // 40-layer Strata-Mix / Qwen3.5 (30 GDN + 10 Softmax), 192K target context.
    // RX 7800 XT 16 GiB (14.5 GiB safe cap, 10.5 GiB weights -> 4.0 GiB KV budget).
    const auto cfg = make_qwen35_hybrid_40l(196608ULL, SoftmaxKvPrecision::K8V4);
    GdnHardwareVramBudget hw{};
    hw.primary_vram_total_bytes = kGdnCompactorRx7800XtSafeCapBytes;  // 14.5 GiB
    hw.primary_vram_reserved_bytes = (10752ULL << 20);                // 10.5 GiB weights/activations
    hw.primary_mall_bytes = kRdna3MallBytes;                          // 64 MiB MALL
    hw.enable_secondary_gpu = false;

    const auto plan = GdnHybridStateCompactor::plan(cfg, hw);
    CHECK(plan.status == GdnCompactorStatus::Ok);
    CHECK(plan.gdn_linear_guard_ok);
    CHECK(plan.fp8_invariant_ok);
    CHECK(plan.zero_ssd_pass);
    CHECK(plan.ssd_spill_bytes == 0ULL);

    CHECK(plan.total_layers == 40u);
    CHECK(plan.gdn_layer_count == 30u);
    CHECK(plan.softmax_layer_count == 10u);

    // Exact GDN FP32 state: 30 * (32*128*128 + 8192*3) * 4 = 65,863,680 B (~62.81 MiB <= 64 MiB MALL).
    CHECK(plan.total_gdn_state_bytes == 65863680ULL);
    CHECK(plan.gdn_fits_in_mall);
    CHECK(plan.gdn_placement == GdnPlacementTier::Rx7800XtMallPinned);
    CHECK(plan.softmax_placement == GdnPlacementTier::Rx7800XtVramPinned);

    // Softmax K8V4: elems=512, groups=16 -> 512 + 256 + 64 = 832 B/tok/layer.
    CHECK(plan.softmax_kv_bytes_per_token_per_layer == 832ULL);
    CHECK(plan.softmax_kv_bytes_per_token_total == 8320ULL);

    // Uniform allocation gets only 4 GiB / 40 = 102.4 MiB/layer -> ~129K tokens (< 192K!).
    CHECK(plan.uniform_max_context_tokens < 196608ULL);
    // Compacted asymmetric allocation gets ~403 MiB/Softmax-layer -> ~508K tokens (>> 192K!).
    CHECK(plan.compacted_max_context_tokens >= 196608ULL);
    CHECK(plan.context_capacity_multiplier >= 3.5);
    CHECK(plan.context_capacity_multiplier <= 4.0);

    // Verify per-layer allocations & invariants.
    CHECK(plan.layer_allocations.size() == 40u);
    std::uint32_t gdn_seen = 0u;
    std::uint32_t sm_seen = 0u;
    for (const auto& a : plan.layer_allocations) {
        if (a.kind == LayerAttentionKind::GdnLinearRecurrence) {
            ++gdn_seen;
            CHECK(a.pinned_state_bytes == plan.gdn_state_bytes_per_layer);
            CHECK(a.kv_budget_bytes == 0ULL);
            CHECK(a.secondary_gpu_bytes == 0ULL);
            CHECK(!a.eviction_allowed);
        } else {
            ++sm_seen;
            CHECK(a.pinned_state_bytes == 0ULL);
            CHECK(a.kv_budget_bytes == plan.per_softmax_layer_vram_bytes);
        }
    }
    CHECK(gdn_seen == 30u);
    CHECK(sm_seen == 10u);

    ++g_tests_passed;
}

void test_1m_context_single_rx7800xt_and_dual_gpu_28gib_zero_ssd() {
    ScopedEnvGuard g_fp8(kEnvGdnHybridKvFp8);
    set_env_var(kEnvGdnHybridKvFp8, nullptr);

    constexpr std::uint64_t kOneMillionCtx = 1048576ULL;
    const auto cfg = make_qwen35_hybrid_40l(kOneMillionCtx, SoftmaxKvPrecision::K8V4);

    // Case A: Single RX 7800 XT 16 GiB (14.5 GiB safe cap, 5.5 GiB weights -> 9.0 GiB KV budget).
    {
        GdnHardwareVramBudget hw{};
        hw.primary_vram_total_bytes = kGdnCompactorRx7800XtSafeCapBytes;
        hw.primary_vram_reserved_bytes = (5632ULL << 20);  // 5.5 GiB weights
        hw.primary_mall_bytes = kRdna3MallBytes;
        hw.enable_secondary_gpu = false;

        const auto plan = GdnHybridStateCompactor::plan(cfg, hw);
        CHECK(plan.status == GdnCompactorStatus::Ok);
        CHECK(plan.zero_ssd_pass);
        CHECK(plan.ssd_spill_bytes == 0ULL);
        CHECK(plan.compacted_max_context_tokens >= kOneMillionCtx);
        CHECK(plan.uniform_max_context_tokens < kOneMillionCtx);
        CHECK(plan.context_capacity_multiplier >= 3.8);
        CHECK(plan.context_capacity_multiplier <= 4.0);
    }

    // Case B: Dual-GPU 28 GiB (RX 7800 XT 16 GiB + RTX 3060 12 GiB sm_86).
    // Primary has 4.0 GiB free KV VRAM, secondary RTX 3060 donates 6.0 GiB -> 10.0 GiB total.
    {
        GdnHardwareVramBudget hw{};
        hw.primary_vram_total_bytes = kGdnCompactorRx7800XtSafeCapBytes;  // 14.5 GiB
        hw.primary_vram_reserved_bytes = (10752ULL << 20);                // 10.5 GiB weights
        hw.primary_mall_bytes = kRdna3MallBytes;
        hw.enable_secondary_gpu = true;
        hw.secondary_vram_total_bytes = kGdnCompactorRtx3060SafeCapBytes; // 11.0 GiB
        hw.secondary_vram_reserved_bytes = (5120ULL << 20);               // 5.0 GiB weights

        const auto plan = GdnHybridStateCompactor::plan(cfg, hw);
        CHECK(plan.status == GdnCompactorStatus::Ok);
        CHECK(plan.zero_ssd_pass);
        CHECK(plan.ssd_spill_bytes == 0ULL);
        CHECK(plan.gdn_fits_in_mall);
        CHECK(plan.gdn_placement == GdnPlacementTier::Rx7800XtMallPinned);
        CHECK(plan.softmax_placement == GdnPlacementTier::DualGpuVramSplit);
        CHECK(plan.compacted_max_context_tokens >= kOneMillionCtx);
        CHECK(plan.context_capacity_multiplier >= 3.9);
        CHECK(plan.context_capacity_multiplier <= 4.0);

        for (const auto& a : plan.layer_allocations) {
            if (a.kind == LayerAttentionKind::GdnLinearRecurrence) {
                CHECK(a.primary_gpu_bytes == plan.gdn_state_bytes_per_layer);
                CHECK(a.secondary_gpu_bytes == 0ULL);
            } else {
                CHECK(a.primary_gpu_bytes > 0ULL);
                CHECK(a.secondary_gpu_bytes > 0ULL);
            }
        }
    }

    ++g_tests_passed;
}

void test_gdn_linear_only_guard_rejections() {
    ScopedEnvGuard g_fp8(kEnvGdnHybridKvFp8);
    set_env_var(kEnvGdnHybridKvFp8, nullptr);

    GdnHardwareVramBudget hw{};
    hw.primary_vram_total_bytes = kGdnCompactorRx7800XtSafeCapBytes;
    hw.primary_vram_reserved_bytes = (8192ULL << 20);

    // 1. Reject FP16, Q8_0, Q4 for GDN recurrent state.
    const GdnStatePrecision forbidden_gdn_precs[] = {
        GdnStatePrecision::FP16_Rejected,
        GdnStatePrecision::Q8_0_Rejected,
        GdnStatePrecision::Q4_Rejected,
    };
    for (const auto prec : forbidden_gdn_precs) {
        auto cfg = make_qwen35_hybrid_40l();
        cfg.gdn_state_precision = prec;
        const auto plan = GdnHybridStateCompactor::plan(cfg, hw);
        CHECK(plan.status == GdnCompactorStatus::GdnLinearGuardViolation);
        CHECK(!plan.gdn_linear_guard_ok);
        CHECK(!plan.zero_ssd_pass);
    }

    // 2. Allow BF16 for GDN state (halves GDN footprint vs FP32).
    {
        auto cfg_fp32 = make_qwen35_hybrid_40l();
        auto cfg_bf16 = make_qwen35_hybrid_40l();
        cfg_bf16.gdn_state_precision = GdnStatePrecision::BF16;
        const auto p32 = GdnHybridStateCompactor::plan(cfg_fp32, hw);
        const auto p16 = GdnHybridStateCompactor::plan(cfg_bf16, hw);
        CHECK(p32.status == GdnCompactorStatus::Ok);
        CHECK(p16.status == GdnCompactorStatus::Ok);
        CHECK(p16.gdn_linear_guard_ok);
        CHECK(p16.total_gdn_state_bytes * 2ULL == p32.total_gdn_state_bytes);
    }

    // 3. Reject global allow_gdn_eviction = true.
    {
        auto cfg = make_qwen35_hybrid_40l();
        cfg.allow_gdn_eviction = true;
        const auto plan = GdnHybridStateCompactor::plan(cfg, hw);
        CHECK(plan.status == GdnCompactorStatus::GdnLinearGuardViolation);
        CHECK(!plan.gdn_linear_guard_ok);
    }

    // 4. Reject per-layer eviction_requested = true on a GDN layer.
    {
        auto cfg = make_qwen35_hybrid_40l();
        cfg.layers[0].eviction_requested = true;  // Layer 0 is GDN
        const auto plan = GdnHybridStateCompactor::plan(cfg, hw);
        CHECK(plan.status == GdnCompactorStatus::GdnLinearGuardViolation);
        CHECK(!plan.gdn_linear_guard_ok);
    }

    // 5. Softmax-only eviction flag is permitted and NEVER leaks onto GDN layers.
    {
        auto cfg = make_qwen35_hybrid_40l();
        cfg.allow_softmax_kv_eviction = true;
        const auto plan = GdnHybridStateCompactor::plan(cfg, hw);
        CHECK(plan.status == GdnCompactorStatus::Ok);
        CHECK(plan.gdn_linear_guard_ok);
        for (const auto& a : plan.layer_allocations) {
            if (a.kind == LayerAttentionKind::GdnLinearRecurrence) {
                CHECK(!a.eviction_allowed);
            } else {
                CHECK(a.eviction_allowed);
            }
        }
    }

    ++g_tests_passed;
}

void test_fp8_strict_rejection() {
    ScopedEnvGuard g_fp8(kEnvGdnHybridKvFp8);
    set_env_var(kEnvGdnHybridKvFp8, nullptr);

    GdnHardwareVramBudget hw{};
    hw.primary_vram_total_bytes = kGdnCompactorRx7800XtSafeCapBytes;
    hw.primary_vram_reserved_bytes = (8192ULL << 20);

    // 1. SoftmaxKvPrecision::FP8_Forbidden rejected.
    {
        auto cfg = make_qwen35_hybrid_40l(196608ULL, SoftmaxKvPrecision::FP8_Forbidden);
        const auto plan = GdnHybridStateCompactor::plan(cfg, hw);
        CHECK(plan.status == GdnCompactorStatus::Fp8Forbidden);
        CHECK(!plan.fp8_invariant_ok);
        CHECK(!plan.zero_ssd_pass);
    }

    // 2. GdnStatePrecision::FP8_Rejected rejected.
    {
        auto cfg = make_qwen35_hybrid_40l();
        cfg.gdn_state_precision = GdnStatePrecision::FP8_Rejected;
        const auto plan = GdnHybridStateCompactor::plan(cfg, hw);
        CHECK(plan.status == GdnCompactorStatus::Fp8Forbidden);
        CHECK(!plan.fp8_invariant_ok);
    }

    // 3. Runtime env STRATA_KV_FP8=1 rejected even with valid K8V4 config.
    {
        set_env_var(kEnvGdnHybridKvFp8, "1");
        const auto cfg = make_qwen35_hybrid_40l();
        const auto plan = GdnHybridStateCompactor::plan(cfg, hw);
        CHECK(plan.status == GdnCompactorStatus::Fp8Forbidden);
        CHECK(!plan.fp8_invariant_ok);
        set_env_var(kEnvGdnHybridKvFp8, "0");
        const auto ok_plan = GdnHybridStateCompactor::plan(cfg, hw);
        CHECK(ok_plan.status == GdnCompactorStatus::Ok);
        CHECK(ok_plan.fp8_invariant_ok);
    }

    ++g_tests_passed;
}

void test_softmax_precisions_ordering() {
    ScopedEnvGuard g_fp8(kEnvGdnHybridKvFp8);
    set_env_var(kEnvGdnHybridKvFp8, nullptr);

    GdnHardwareVramBudget hw{};
    hw.primary_vram_total_bytes = kGdnCompactorRx7800XtSafeCapBytes;
    hw.primary_vram_reserved_bytes = (8192ULL << 20);  // 6.5 GiB KV budget

    const auto p_k8v4 = GdnHybridStateCompactor::plan(
        make_qwen35_hybrid_40l(196608ULL, SoftmaxKvPrecision::K8V4), hw);
    const auto p_q8 = GdnHybridStateCompactor::plan(
        make_qwen35_hybrid_40l(196608ULL, SoftmaxKvPrecision::Q8_0), hw);
    const auto p_fp16 = GdnHybridStateCompactor::plan(
        make_qwen35_hybrid_40l(196608ULL, SoftmaxKvPrecision::FP16), hw);

    CHECK(p_k8v4.status == GdnCompactorStatus::Ok);
    CHECK(p_q8.status == GdnCompactorStatus::Ok);
    CHECK(p_fp16.status == GdnCompactorStatus::Ok);

    // K8V4 (832 B) < Q8_0 (1088 B) < FP16 (2048 B)
    CHECK(p_k8v4.softmax_kv_bytes_per_token_per_layer == 832ULL);
    CHECK(p_q8.softmax_kv_bytes_per_token_per_layer == 1088ULL);
    CHECK(p_fp16.softmax_kv_bytes_per_token_per_layer == 2048ULL);
    CHECK(p_k8v4.compacted_max_context_tokens > p_q8.compacted_max_context_tokens);
    CHECK(p_q8.compacted_max_context_tokens > p_fp16.compacted_max_context_tokens);

    ++g_tests_passed;
}

void test_edge_cases_all_gdn_and_all_softmax() {
    ScopedEnvGuard g_fp8(kEnvGdnHybridKvFp8);
    set_env_var(kEnvGdnHybridKvFp8, nullptr);

    GdnHardwareVramBudget hw{};
    hw.primary_vram_total_bytes = kGdnCompactorRx7800XtSafeCapBytes;
    hw.primary_vram_reserved_bytes = (10752ULL << 20);  // 4.0 GiB KV budget

    // 1. All-GDN (40 GDN, 0 Softmax): O(1) memory for arbitrary context length.
    {
        auto cfg = make_qwen35_hybrid_40l(10000000ULL);  // 10M tokens
        cfg.layers = GdnHybridStateCompactor::make_all_gdn_layers(40u);
        const auto plan = GdnHybridStateCompactor::plan(cfg, hw);
        CHECK(plan.status == GdnCompactorStatus::Ok);
        CHECK(plan.gdn_layer_count == 40u);
        CHECK(plan.softmax_layer_count == 0u);
        CHECK(plan.zero_ssd_pass);
        CHECK(plan.ssd_spill_bytes == 0ULL);
        CHECK(plan.compacted_max_context_tokens == std::numeric_limits<std::uint64_t>::max());
        CHECK(plan.context_capacity_multiplier == 1.0);
        CHECK(plan.donated_softmax_vram_bytes == 0ULL);
    }

    // 2. All-Softmax (0 GDN, 40 Softmax): compacted == uniform, multiplier == 1.0.
    {
        auto cfg = make_qwen35_hybrid_40l(65536ULL, SoftmaxKvPrecision::K8V4);
        cfg.layers = GdnHybridStateCompactor::make_all_softmax_layers(40u);
        const auto plan = GdnHybridStateCompactor::plan(cfg, hw);
        CHECK(plan.status == GdnCompactorStatus::Ok);
        CHECK(plan.gdn_layer_count == 0u);
        CHECK(plan.softmax_layer_count == 40u);
        CHECK(plan.total_gdn_state_bytes == 0ULL);
        CHECK(plan.compacted_max_context_tokens == plan.uniform_max_context_tokens);
        CHECK(std::abs(plan.context_capacity_multiplier - 1.0) < 1e-9);
        CHECK(plan.zero_ssd_pass);
    }

    ++g_tests_passed;
}

void test_insufficient_vram_overflow_nan_and_invalid_configs() {
    ScopedEnvGuard g_fp8(kEnvGdnHybridKvFp8);
    set_env_var(kEnvGdnHybridKvFp8, nullptr);

    // 1. NaN / Inf headroom rejected cleanly.
    {
        const auto cfg = make_qwen35_hybrid_40l();
        GdnHardwareVramBudget hw{};
        hw.safety_headroom_ratio = std::numeric_limits<double>::quiet_NaN();
        CHECK(GdnHybridStateCompactor::plan(cfg, hw).status == GdnCompactorStatus::NonFiniteInput);

        hw.safety_headroom_ratio = std::numeric_limits<double>::infinity();
        CHECK(GdnHybridStateCompactor::plan(cfg, hw).status == GdnCompactorStatus::NonFiniteInput);

        hw.safety_headroom_ratio = -0.05;
        CHECK(GdnHybridStateCompactor::plan(cfg, hw).status == GdnCompactorStatus::InvalidConfig);

        hw.safety_headroom_ratio = 0.5;
        CHECK(GdnHybridStateCompactor::plan(cfg, hw).status == GdnCompactorStatus::InvalidConfig);
    }

    // 2. Empty layers / zero batch size rejected.
    {
        auto cfg = make_qwen35_hybrid_40l();
        cfg.layers.clear();
        GdnHardwareVramBudget hw{};
        CHECK(GdnHybridStateCompactor::plan(cfg, hw).status == GdnCompactorStatus::InvalidConfig);

        cfg = make_qwen35_hybrid_40l();
        cfg.batch_size = 0u;
        CHECK(GdnHybridStateCompactor::plan(cfg, hw).status == GdnCompactorStatus::InvalidConfig);
    }

    // 3. Overflow detection on extreme GDN dims and extreme target_context_tokens.
    {
        auto cfg = make_qwen35_hybrid_40l();
        cfg.gdn_num_heads = std::numeric_limits<std::uint32_t>::max();
        cfg.gdn_head_dim_k = std::numeric_limits<std::uint32_t>::max();
        cfg.gdn_head_dim_v = std::numeric_limits<std::uint32_t>::max();
        GdnHardwareVramBudget hw{};
        CHECK(GdnHybridStateCompactor::plan(cfg, hw).status == GdnCompactorStatus::OverflowDetected);
    }
    {
        auto cfg = make_qwen35_hybrid_40l(std::numeric_limits<std::uint64_t>::max());
        GdnHardwareVramBudget hw{};
        CHECK(GdnHybridStateCompactor::plan(cfg, hw).status == GdnCompactorStatus::OverflowDetected);
    }

    // 4. Insufficient VRAM for GDN states (and reserved > total safely clamped without underflow).
    {
        const auto cfg = make_qwen35_hybrid_40l();
        GdnHardwareVramBudget hw{};
        hw.primary_vram_total_bytes = 32ULL << 20;     // 32 MiB < 62.81 MiB GDN state
        hw.primary_vram_reserved_bytes = 64ULL << 20;  // reserved > total -> clamped to 0
        const auto plan = GdnHybridStateCompactor::plan(cfg, hw);
        CHECK(plan.status == GdnCompactorStatus::InsufficientVramForGdnStates);
        CHECK(!plan.zero_ssd_pass);
        CHECK(plan.ssd_spill_bytes == plan.total_gdn_state_bytes);
    }

    // 5. Insufficient VRAM for target 1M context on tight 1 GiB KV budget.
    {
        const auto cfg = make_qwen35_hybrid_40l(1048576ULL, SoftmaxKvPrecision::K8V4);
        GdnHardwareVramBudget hw{};
        hw.primary_vram_total_bytes = 2ULL << 30;
        hw.primary_vram_reserved_bytes = 1ULL << 30;  // Only 1 GiB free
        const auto plan = GdnHybridStateCompactor::plan(cfg, hw);
        CHECK(plan.status == GdnCompactorStatus::InsufficientVramForTargetContext);
        CHECK(!plan.zero_ssd_pass);
        CHECK(plan.ssd_spill_bytes > 0ULL);
        CHECK(plan.context_capacity_multiplier >= 3.5);
    }

    ++g_tests_passed;
}

void test_adversarial_regressions() {
    ScopedEnvGuard g_fp8(kEnvGdnHybridKvFp8);
    set_env_var(kEnvGdnHybridKvFp8, nullptr);

    // Regression 11: apply_headroom near UINT64_MAX with tiny positive safety_headroom_ratio
    // must not trigger float-to-uint64 UB or wrap to 0.
    {
        const auto cfg = make_qwen35_hybrid_40l(196608ULL, SoftmaxKvPrecision::K8V4);
        GdnHardwareVramBudget hw{};
        hw.primary_vram_total_bytes = std::numeric_limits<std::uint64_t>::max();
        hw.primary_vram_reserved_bytes = 0ULL;
        hw.safety_headroom_ratio = 1e-18;
        const auto plan = GdnHybridStateCompactor::plan(cfg, hw);
        CHECK(plan.status == GdnCompactorStatus::Ok);
        CHECK(plan.primary_available_kv_vram_bytes == std::numeric_limits<std::uint64_t>::max());
        CHECK(plan.zero_ssd_pass);
    }

    // Regression 12: Dual-GPU per-layer Softmax split must preserve exact invariant
    // primary_gpu_bytes + secondary_gpu_bytes == kv_budget_bytes even when
    // (primary_rem + secondary_rem) >= softmax_count, without exceeding either GPU's budget.
    {
        auto cfg = make_qwen35_hybrid_40l(1024ULL, SoftmaxKvPrecision::K8V4);
        cfg.layers = GdnHybridStateCompactor::make_periodic_hybrid_layers(8u, 4u);  // 6 GDN + 2 Softmax
        std::uint64_t gdn_per_layer = 0ULL;
        CHECK(GdnHybridStateCompactor::compute_gdn_state_bytes_per_layer(cfg, gdn_per_layer));
        const std::uint64_t total_gdn = gdn_per_layer * 6ULL;

        GdnHardwareVramBudget hw{};
        // Choose odd remainders mod 2: primary_rem = 1, secondary_rem = 1 -> 1 + 1 == 2 == softmax_count.
        hw.primary_vram_total_bytes = total_gdn + 1000001ULL;
        hw.primary_vram_reserved_bytes = 0ULL;
        hw.enable_secondary_gpu = true;
        hw.secondary_vram_total_bytes = 1000001ULL;
        hw.secondary_vram_reserved_bytes = 0ULL;

        const auto plan = GdnHybridStateCompactor::plan(cfg, hw);
        CHECK(plan.status == GdnCompactorStatus::Ok);
        CHECK(plan.softmax_layer_count == 2u);
        std::uint64_t sum_primary = 0ULL;
        std::uint64_t sum_secondary = 0ULL;
        for (const auto& a : plan.layer_allocations) {
            sum_primary += a.primary_gpu_bytes;
            sum_secondary += a.secondary_gpu_bytes;
            if (a.kind == LayerAttentionKind::FullSoftmaxAttention) {
                CHECK(a.primary_gpu_bytes + a.secondary_gpu_bytes == a.kv_budget_bytes);
                CHECK(a.kv_budget_bytes == plan.per_softmax_layer_vram_bytes);
            }
        }
        CHECK(sum_primary <= plan.primary_available_kv_vram_bytes);
        CHECK(sum_secondary <= plan.secondary_available_kv_vram_bytes);
    }

    ++g_tests_passed;
}

}  // namespace

int main() {
    test_dynamic_env_toggle();
    test_hybrid_3to1_multiplier_and_rx7800xt_192k_zero_ssd();
    test_1m_context_single_rx7800xt_and_dual_gpu_28gib_zero_ssd();
    test_gdn_linear_only_guard_rejections();
    test_fp8_strict_rejection();
    test_softmax_precisions_ordering();
    test_edge_cases_all_gdn_and_all_softmax();
    test_insufficient_vram_overflow_nan_and_invalid_configs();
    test_adversarial_regressions();

    std::cout << "gdn_hybrid_state_compactor_test: ALL " << g_tests_passed
              << " TESTS PASSED" << std::endl;
    return 0;
}
