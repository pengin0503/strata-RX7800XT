#include "strata/kernels/r20_moe_shared_fusion_plan.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <vector>

namespace {

using namespace strata::kernels::r20;

int g_failures = 0;

#define EXPECT_TRUE(cond, msg)                                                      \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg)); \
            ++g_failures;                                                           \
        }                                                                           \
    } while (0)

void test_default_off_and_lds_contract() {
    MoeSharedFusionConfig default_cfg{};
    EXPECT_TRUE(!default_cfg.enabled, "Default config must be OFF");

    MoeSharedLayerWorkload workload{};
    KernelResourceEstimate est{};
    const auto plan = plan_moe_shared_fusion(default_cfg, workload, est);

    EXPECT_TRUE(plan.decision == FusionDecision::DisabledByConfig,
                "Default-OFF config must return DisabledByConfig");
    EXPECT_TRUE(!plan.fuse_enabled, "fuse_enabled must be false when disabled");
    EXPECT_TRUE(plan.accounting.eliminated_launches_total == 0,
                "Disabled config must report 0 eliminated launches");
    EXPECT_TRUE(plan.accounting.eliminated_barriers_total == 0,
                "Disabled config must report 0 eliminated barriers");
    EXPECT_TRUE(plan.accounting.eliminated_intermediate_bytes_total == 0,
                "Disabled config must report 0 eliminated bytes");

    // Runtime verification of alignas(16) LDS contract
    MoeSharedFusionLdsTile tile{};
    const auto addr = reinterpret_cast<std::uintptr_t>(&tile);
    EXPECT_TRUE((addr % 16U) == 0U, "LDS tile instance must be 16-byte aligned");
    EXPECT_TRUE((sizeof(MoeSharedFusionLdsTile) % 16U) == 0U,
                "LDS tile size must be a multiple of 16 bytes");
}

void test_bit_exact_fp32_single_layer_and_edge_cases() {
    constexpr size_t kHiddenDim = 4096;
    constexpr size_t kTopK = 8;

    std::mt19937 rng(20261216U);
    std::uniform_real_distribution<float> dist(-3.5f, 3.5f);
    std::uniform_real_distribution<float> wdist(0.01f, 0.35f);

    std::vector<float> shared_out(kHiddenDim);
    std::vector<float> routed_outs(kTopK * kHiddenDim);
    std::vector<float> weights(kTopK);
    std::vector<float> residual_in(kHiddenDim);
    std::vector<float> scratch_shared(kHiddenDim);
    std::vector<float> scratch_routed(kHiddenDim);
    std::vector<float> unfused_out(kHiddenDim);
    std::vector<float> fused_out(kHiddenDim);

    float wsum = 0.0f;
    for (size_t k = 0; k < kTopK; ++k) {
        weights[k] = wdist(rng);
        wsum += weights[k];
    }
    for (size_t k = 0; k < kTopK; ++k) {
        weights[k] /= wsum;
    }

    for (size_t h = 0; h < kHiddenDim; ++h) {
        shared_out[h] = dist(rng);
        residual_in[h] = dist(rng);
        for (size_t k = 0; k < kTopK; ++k) {
            routed_outs[k * kHiddenDim + h] = dist(rng);
        }
    }

    // Inject tricky IEEE-754 edge cases: subnormals, -0.0f, cancellation, large/tiny mix.
    residual_in[0] = -0.0f;
    shared_out[0] = -0.0f;
    for (size_t k = 0; k < kTopK; ++k) {
        routed_outs[k * kHiddenDim + 0] = 0.0f;
    }

    residual_in[1] = 1e6f;
    shared_out[1] = -1e6f;
    for (size_t k = 0; k < kTopK; ++k) {
        routed_outs[k * kHiddenDim + 1] = std::numeric_limits<float>::denorm_min() * 7.0f;
    }

    residual_in[2] = std::numeric_limits<float>::min();
    shared_out[2] = -std::numeric_limits<float>::denorm_min();
    for (size_t k = 0; k < kTopK; ++k) {
        routed_outs[k * kHiddenDim + 2] = (k % 2 == 0) ? 1.0e-20f : -1.0e-20f;
    }

    eval_unfused_3kernel_baseline_fp32(shared_out, routed_outs, weights, residual_in,
                                       scratch_shared, scratch_routed, unfused_out);
    eval_fused_epilogue_single_pass_fp32(shared_out, routed_outs, weights, residual_in,
                                         fused_out);

    const auto parity = compare_fp32_bit_exact(unfused_out, fused_out);
    EXPECT_TRUE(parity.elements_checked == kHiddenDim, "All hidden elements must be checked");
    EXPECT_TRUE(parity.bit_mismatches == 0, "Fused epilogue must be bit-exact (0 mismatches)");
    EXPECT_TRUE(parity.max_ulp_diff == 0, "Max ULP diff must be 0 (Delta-KLD = 0.0)");
    EXPECT_TRUE(parity.max_abs_diff == 0.0, "Max abs diff must be 0.0");
}

void test_bit_exact_fp32_40_layer_chain() {
    constexpr uint32_t kNumLayers = 40;
    constexpr size_t kHiddenDim = 512;
    constexpr size_t kTopK = 8;

    std::mt19937 rng(78001101U);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::vector<float> residual_unfused(kHiddenDim);
    std::vector<float> residual_fused(kHiddenDim);
    for (size_t h = 0; h < kHiddenDim; ++h) {
        const float init = dist(rng);
        residual_unfused[h] = init;
        residual_fused[h] = init;
    }

    std::vector<float> shared_out(kHiddenDim);
    std::vector<float> routed_outs(kTopK * kHiddenDim);
    std::vector<float> weights(kTopK);
    std::vector<float> scratch_shared(kHiddenDim);
    std::vector<float> scratch_routed(kHiddenDim);
    std::vector<float> next_unfused(kHiddenDim);
    std::vector<float> next_fused(kHiddenDim);

    for (uint32_t layer = 0; layer < kNumLayers; ++layer) {
        for (size_t k = 0; k < kTopK; ++k) {
            weights[k] = 0.125f;
        }
        for (size_t h = 0; h < kHiddenDim; ++h) {
            shared_out[h] = dist(rng) * 0.25f;
            for (size_t k = 0; k < kTopK; ++k) {
                routed_outs[k * kHiddenDim + h] = dist(rng) * 0.25f;
            }
        }

        eval_unfused_3kernel_baseline_fp32(shared_out, routed_outs, weights, residual_unfused,
                                           scratch_shared, scratch_routed, next_unfused);
        eval_fused_epilogue_single_pass_fp32(shared_out, routed_outs, weights, residual_fused,
                                             next_fused);

        residual_unfused.swap(next_unfused);
        residual_fused.swap(next_fused);
    }

    const auto parity = compare_fp32_bit_exact(residual_unfused, residual_fused);
    EXPECT_TRUE(parity.bit_mismatches == 0,
                "40-layer chained residual stream must remain bit-exact (0 mismatches)");
    EXPECT_TRUE(parity.max_ulp_diff == 0, "40-layer max ULP diff must be 0");
}

void test_gfx1101_vgpr_occupancy_and_spill_guards() {
    MoeSharedFusionConfig cfg{};
    cfg.enabled = true;
    cfg.max_vgprs_per_wave_budget = 192; // 8 waves/SIMD32
    cfg.min_waves_per_simd = 8;

    MoeSharedLayerWorkload workload{};

    // Case 1: Safe fusion within budget (96 + 32 = 128 -> aligned 144 -> 10 waves/SIMD32).
    {
        KernelResourceEstimate est{};
        est.base_shared_vgprs = 96;
        est.extra_fusion_vgprs = 32;
        est.projected_scratch_spill_bytes = 0;
        const auto plan = plan_moe_shared_fusion(cfg, workload, est);
        EXPECT_TRUE(plan.decision == FusionDecision::ApprovedFused,
                    "Safe VGPR/LDS estimate must be approved");
        EXPECT_TRUE(plan.fuse_enabled, "Approved plan must set fuse_enabled=true");
        EXPECT_TRUE(plan.fused_aligned_vgprs == 144, "128 VGPRs rounds to 144 on gfx1101");
        EXPECT_TRUE(plan.fused_waves_per_simd == 10, "1536/144 = 10 waves/SIMD32");
        EXPECT_TRUE(plan.fused_waves_per_cu == 20, "10*2 = 20 waves/CU");
    }

    // Case 2: Scratch spill > 0 must be rejected immediately.
    {
        KernelResourceEstimate est{};
        est.base_shared_vgprs = 96;
        est.extra_fusion_vgprs = 24;
        est.projected_scratch_spill_bytes = 16;
        const auto plan = plan_moe_shared_fusion(cfg, workload, est);
        EXPECT_TRUE(plan.decision == FusionDecision::RejectedScratchSpill,
                    "Non-zero scratch spill must be rejected");
        EXPECT_TRUE(!plan.fuse_enabled, "Rejected spill plan must disable fusion");
        EXPECT_TRUE(plan.accounting.eliminated_launches_total == 0,
                    "Rejected plan must report 0 eliminated launches");
    }

    // Case 3: VGPR budget exceeded (168 + 48 = 216 > 192).
    {
        KernelResourceEstimate est{};
        est.base_shared_vgprs = 168;
        est.extra_fusion_vgprs = 48;
        est.projected_scratch_spill_bytes = 0;
        const auto plan = plan_moe_shared_fusion(cfg, workload, est);
        EXPECT_TRUE(plan.decision == FusionDecision::RejectedVgprBudget,
                    "Exceeding VGPR budget must be rejected");
        EXPECT_TRUE(!plan.fuse_enabled, "Rejected VGPR budget must disable fusion");
    }

    // Case 4: Occupancy floor violation even if VGPR budget is raised to 256.
    {
        MoeSharedFusionConfig wide_budget_cfg = cfg;
        wide_budget_cfg.max_vgprs_per_wave_budget = 256;
        wide_budget_cfg.min_waves_per_simd = 8;

        KernelResourceEstimate est{};
        est.base_shared_vgprs = 168;
        est.extra_fusion_vgprs = 48; // 216 -> 1536/216 = 7 waves/SIMD32 < 8
        const auto plan = plan_moe_shared_fusion(wide_budget_cfg, workload, est);
        EXPECT_TRUE(plan.decision == FusionDecision::RejectedOccupancyFloor,
                    "Dropping below min_waves_per_simd must be rejected");
        EXPECT_TRUE(plan.fused_waves_per_simd == 7, "1536/216 = 7 waves/SIMD32");
    }

    // Case 5: R18 rule — raising VGPRs with 0 critical-path launches removed.
    {
        KernelResourceEstimate est{};
        est.base_shared_vgprs = 96;
        est.extra_fusion_vgprs = 16;
        est.critical_path_launches_removed_per_layer = 0;
        const auto plan = plan_moe_shared_fusion(cfg, workload, est);
        EXPECT_TRUE(plan.decision == FusionDecision::RejectedR18NoCriticalPathGain,
                    "R18 guard must reject VGPR increase without critical-path launch removal");
    }

    // Case 6: LDS alignment violation (not a multiple of 16 bytes) or overflow.
    {
        KernelResourceEstimate est{};
        est.projected_lds_bytes = 100; // unaligned
        const auto plan_unaligned = plan_moe_shared_fusion(cfg, workload, est);
        EXPECT_TRUE(plan_unaligned.decision == FusionDecision::RejectedLdsContract,
                    "Unaligned LDS size must be rejected");

        est.projected_lds_bytes = Gfx1101ArchSpec::kLdsBytesPerCu + 16;
        const auto plan_overflow = plan_moe_shared_fusion(cfg, workload, est);
        EXPECT_TRUE(plan_overflow.decision == FusionDecision::RejectedLdsContract,
                    "LDS exceeding 64 KiB/CU must be rejected");
    }
}

void test_40_layer_launch_barrier_and_byte_accounting() {
    MoeSharedFusionConfig cfg{};
    cfg.enabled = true;

    MoeSharedLayerWorkload workload{};
    workload.num_layers = 40;
    workload.hidden_dim = 4096;
    workload.top_k = 8;
    workload.batch_tokens = 1;
    workload.activation_elem_bytes = 4; // FP32 exact intermediates
    workload.shared_expert_weight_bytes_per_token = 133860000ULL;

    KernelResourceEstimate est{};
    const auto plan = plan_moe_shared_fusion(cfg, workload, est);
    EXPECT_TRUE(plan.decision == FusionDecision::ApprovedFused,
                "40-layer default workload must be approved when enabled");

    const auto& acc = plan.accounting;
    EXPECT_TRUE(acc.unfused_launches_total == 120, "40 layers * 3 kernels = 120 unfused launches");
    EXPECT_TRUE(acc.fused_launches_total == 40, "40 layers * 1 kernel = 40 fused launches");
    EXPECT_TRUE(acc.eliminated_launches_total == 80, "80 kernel launches eliminated across 40 layers");

    EXPECT_TRUE(acc.unfused_barriers_total == 80, "40 layers * 2 barriers = 80 unfused barriers");
    EXPECT_TRUE(acc.fused_barriers_total == 0, "0 inter-kernel barriers in fused epilogue");
    EXPECT_TRUE(acc.eliminated_barriers_total == 80, "80 barriers eliminated across 40 layers");
    EXPECT_TRUE(acc.eliminated_shared_to_combine_boundaries == 40,
                "40 shared-to-combine pipeline boundaries eliminated");
    EXPECT_TRUE(acc.eliminated_combine_to_residual_boundaries == 40,
                "40 combine-to-residual pipeline boundaries eliminated");

    // 4 * 4096 * 4 = 65,536 bytes/layer; * 40 layers = 2,621,440 bytes/token (2.5 MiB/token).
    constexpr uint64_t kExpectedPerLayer = 4ULL * 4096ULL * 4ULL;
    constexpr uint64_t kExpectedTotal = kExpectedPerLayer * 40ULL;
    EXPECT_TRUE(acc.unfused_intermediate_bytes_per_layer == kExpectedPerLayer,
                "Expected 65,536 intermediate bytes/layer for H=4096 FP32");
    EXPECT_TRUE(acc.eliminated_intermediate_bytes_total == kExpectedTotal,
                "Expected 2,621,440 intermediate bytes/token eliminated across 40 layers");
    EXPECT_TRUE(acc.unfused_epilogue_io_bytes_total - acc.fused_epilogue_io_bytes_total ==
                    kExpectedTotal,
                "Total epilogue I/O delta must equal eliminated intermediate bytes");
    EXPECT_TRUE(acc.shared_expert_weight_bytes_per_token == 133860000ULL,
                "Shared expert weight footprint must be preserved at 133.86 MB/token");
}

} // namespace

int main() {
    test_default_off_and_lds_contract();
    test_bit_exact_fp32_single_layer_and_edge_cases();
    test_bit_exact_fp32_40_layer_chain();
    test_gfx1101_vgpr_occupancy_and_spill_guards();
    test_40_layer_launch_barrier_and_byte_accounting();

    if (g_failures != 0) {
        std::fprintf(stderr, "r20_moe_shared_fusion_plan_test: %d failure(s)\n", g_failures);
        return EXIT_FAILURE;
    }

    std::printf(
        "r20_moe_shared_fusion_plan_test: ALL PASS "
        "(Delta-KLD=0.0 bit-exact FP32, gfx1101 VGPR/spill guards, 40-layer accounting)\n");
    return EXIT_SUCCESS;
}
