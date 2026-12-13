// engine/tests/pregated_moe_scheduler_test.cpp
//
// Pack 19 Lane 7 Standalone C++20 Unit Test Suite:
//   1. Dynamic env toggle STRATA_PREGATED_MOE_SCHED (default OFF, live flip ON/OFF, never cached)
//   2. CrossLayerCoactivationPredictor accuracy (>90% on patterned routing), EMA adaptation & locality
//   3. Single-GPU RX 7800 XT (gfx1101) CPU-vs-PCIe crossover (T=1 CPU wins vs T=16 PCIe+GPU wins)
//   4. Dual-GPU RX 7800 XT (16 GiB) + RTX 3060 (12 GiB, sm_86) 28 GiB placement & fallback
//   5. Bounded sparse memory footprint O(L * E * F) & fixed fanout cap
//   6. NaN / Inf / zero-bandwidth / out-of-bounds / 0-SSD PASS read-only safety

#include "strata/core/pregated_moe_scheduler.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace {

using namespace strata::core;

int g_checks = 0;
int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "[FAIL] line %d: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

void set_env_var(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value ? value : "");
#else
    if (value == nullptr) {
        ::unsetenv(name);
    } else {
        ::setenv(name, value, 1);
    }
#endif
}

// 1. Dynamic env toggle (default OFF, never static const-cached)
void test_dynamic_env_toggle() {
    set_env_var(kEnvPregatedMoeSched, nullptr);
    CHECK(!pregated_moe_sched_enabled());

    set_env_var(kEnvPregatedMoeSched, "");
    CHECK(!pregated_moe_sched_enabled());

    set_env_var(kEnvPregatedMoeSched, "0");
    CHECK(!pregated_moe_sched_enabled());

    set_env_var(kEnvPregatedMoeSched, "true");
    CHECK(!pregated_moe_sched_enabled());

    set_env_var(kEnvPregatedMoeSched, "2");
    CHECK(!pregated_moe_sched_enabled());

    // Dynamically enable at runtime.
    set_env_var(kEnvPregatedMoeSched, "1");
    CHECK(pregated_moe_sched_enabled());

    PregatedMoeScheduler sched(PredictorConfig{8u, 32u, 8u, 0.3f, 0.15f, 0.15f});
    CHECK(sched.is_enabled());
    sched.observe_transition(0u, {1u, 2u}, {5u, 6u});
    const auto preds_on = sched.predict_prefetch(0u, {1u, 2u}, 2u);
    CHECK(preds_on.size() == 2u);

    // Dynamically disable at runtime (must NOT be cached!).
    set_env_var(kEnvPregatedMoeSched, "0");
    CHECK(!pregated_moe_sched_enabled());
    CHECK(!sched.is_enabled());
    const auto preds_off = sched.predict_prefetch(0u, {1u, 2u}, 2u);
    CHECK(preds_off.empty());

    // Re-enable to prove repeated toggling works.
    set_env_var(kEnvPregatedMoeSched, "1");
    CHECK(pregated_moe_sched_enabled());
    CHECK(sched.predict_prefetch(0u, {1u, 2u}, 2u).size() == 2u);

    // Clean up to default OFF.
    set_env_var(kEnvPregatedMoeSched, nullptr);
    CHECK(!pregated_moe_sched_enabled());
}

// 2. Cross-layer Markov prediction accuracy (>90% on patterned routing) & EMA adaptation
void test_cross_layer_markov_accuracy() {
    PredictorConfig cfg{};
    cfg.num_layers = 16u;
    cfg.num_experts = 64u;
    cfg.max_fanout = 8u;
    cfg.ema_alpha = 0.30f;
    cfg.locality_decay = 0.15f;
    cfg.locality_weight = 0.15f;

    CrossLayerCoactivationPredictor predictor(cfg);

    // Define 4 patterned routing regimes across layers 0..14 (top-2 active experts per layer).
    // Each regime maps current layer experts -> deterministic next layer experts, with occasional noise.
    auto pattern_experts = [](std::uint32_t regime, std::uint32_t layer) -> std::vector<std::uint32_t> {
        const std::uint32_t base = (regime * 16u + layer * 3u) % 64u;
        return {base, (base + 1u) % 64u};
    };

    // Warmup phase (8 passes over all 4 regimes).
    for (int pass = 0; pass < 8; ++pass) {
        for (std::uint32_t regime = 0u; regime < 4u; ++regime) {
            for (std::uint32_t layer = 0u; layer + 1u < cfg.num_layers; ++layer) {
                predictor.observe(layer,
                                  pattern_experts(regime, layer),
                                  pattern_experts(regime, layer + 1u));
            }
        }
    }

    // Evaluation phase (200 transitions, including 5% occasional routing perturbation).
    int total_predictions = 0;
    int total_hits = 0;
    for (int step = 0; step < 200; ++step) {
        const std::uint32_t regime = static_cast<std::uint32_t>(step % 4);
        const std::uint32_t layer = static_cast<std::uint32_t>(step % (cfg.num_layers - 1u));
        const auto cur = pattern_experts(regime, layer);
        auto actual_next = pattern_experts(regime, layer + 1u);
        if (step % 20 == 19) {
            // 5% perturbation on one of the two experts.
            actual_next[1] = (actual_next[1] + 7u) % cfg.num_experts;
        }

        const auto preds = predictor.predict_next_layer(layer, cur, 2u);
        CHECK(preds.size() == 2u);
        for (std::uint32_t truth : actual_next) {
            ++total_predictions;
            for (const auto& cand : preds) {
                if (cand.expert_id == truth) {
                    ++total_hits;
                    break;
                }
            }
        }
        predictor.observe(layer, cur, actual_next);
    }

    const double accuracy = static_cast<double>(total_hits) / static_cast<double>(total_predictions);
    CHECK(accuracy > 0.90);

    // EMA adaptation test: shift regime 0 at layer 0 to completely new experts {50, 51}.
    const auto cur0 = pattern_experts(0u, 0u);
    const std::vector<std::uint32_t> shifted_next = {50u, 51u};
    for (int i = 0; i < 12; ++i) {
        predictor.observe(0u, cur0, shifted_next);
    }
    const auto adapted = predictor.predict_next_layer(0u, cur0, 2u);
    CHECK(adapted.size() == 2u);
    bool has50 = false;
    bool has51 = false;
    for (const auto& c : adapted) {
        if (c.expert_id == 50u) has50 = true;
        if (c.expert_id == 51u) has51 = true;
    }
    CHECK(has50 && has51);

    // Reset sequence locality preserves learned Markov transitions.
    predictor.reset_sequence_locality();
    const auto after_loc_reset = predictor.predict_next_layer(0u, cur0, 2u);
    CHECK(after_loc_reset.size() == 2u);
    CHECK(after_loc_reset[0].locality_score == 0.0f);
    CHECK(after_loc_reset[0].markov_score > 0.5f);
}

// 3. Single-GPU RX 7800 XT (gfx1101) CPU-vs-PCIe crossover & 0-SSD PASS
void test_single_gpu_rx7800xt_crossover() {
    auto hw = HeteroHardwareProfile::rx7800xt_single_gpu();
    CHECK(!hw.has_secondary_gpu);
    CHECK(hw.total_physical_vram_gib() == 16.0);
    CHECK(hw.total_safe_vram_mib() == opt::kRx7800XtSafeHipCapMiB);
    // Even if a caller attempts to enable NVMe writes, planner enforces 0-SSD PASS.
    hw.nvme_write_allowed = true;

    HeteroExpertPlacementPlanner planner(hw);
    CHECK(!planner.profile().nvme_write_allowed);

    // T = 1 (single-token decode, 16 MiB Q4_K expert in DDR5): CPU Zen 5 MUST beat PCIe + GPU.
    ExpertPlacementRequest req_t1{};
    req_t1.layer = 5u;
    req_t1.expert_id = 12u;
    req_t1.residency = ExpertResidency::HostRamDdr5;
    req_t1.expert_bytes = 16ULL << 20;  // 16 MiB
    req_t1.bytes_per_param = 0.5625;    // Q4_K
    req_t1.batch_tokens = 1u;
    req_t1.prefetch_overlap_ratio = 0.0;

    const ExpertPlacementDecision dec_t1 = planner.plan_expert(req_t1);
    CHECK(dec_t1.target == ExecTarget::CpuZen5);
    CHECK(dec_t1.cpu_compute_us < dec_t1.pcie_transfer_us + dec_t1.gpu_compute_us);
    CHECK(dec_t1.estimated_us == dec_t1.cpu_compute_us);
    CHECK(!dec_t1.ssd_write_issued);

    // T = 16 (batched decode / prefill, same 16 MiB expert in DDR5): PCIe + RX 7800 XT MUST beat CPU.
    ExpertPlacementRequest req_t16 = req_t1;
    req_t16.batch_tokens = 16u;

    const ExpertPlacementDecision dec_t16 = planner.plan_expert(req_t16);
    CHECK(dec_t16.target == ExecTarget::PcieStreamToGpu);
    CHECK(dec_t16.pcie_transfer_us + dec_t16.gpu_compute_us <= dec_t16.cpu_compute_us);
    CHECK(!dec_t16.ssd_write_issued);

    // Lookahead prefetch overlap (85% hidden PCIe transfer) lets GPU win even at T = 1.
    ExpertPlacementRequest req_t1_prefetched = req_t1;
    req_t1_prefetched.prefetch_overlap_ratio = 0.85;
    const ExpertPlacementDecision dec_pref = planner.plan_expert(req_t1_prefetched);
    CHECK(dec_pref.target == ExecTarget::PcieStreamToGpu);
    CHECK(dec_pref.estimated_us < dec_t1.estimated_us);

    // Resident on RX 7800 XT VRAM -> PrimaryGpu, zero PCIe transfer.
    ExpertPlacementRequest req_vram = req_t1;
    req_vram.residency = ExpertResidency::PrimaryGpuVram;
    const ExpertPlacementDecision dec_vram = planner.plan_expert(req_vram);
    CHECK(dec_vram.target == ExecTarget::PrimaryGpu);
    CHECK(dec_vram.pcie_transfer_us == 0.0);
    CHECK(dec_vram.estimated_us < dec_t1.estimated_us);

    // Cold expert on NVMe -> NvmeReadOnlyStream with O_DIRECT hint and strictly 0 SSD writes.
    ExpertPlacementRequest req_nvme = req_t1;
    req_nvme.residency = ExpertResidency::NvmeColdReadOnly;
    const ExpertPlacementDecision dec_nvme = planner.plan_expert(req_nvme);
    CHECK(dec_nvme.target == ExecTarget::NvmeReadOnlyStream);
    CHECK(dec_nvme.read_only_odirect_hint);
    CHECK(!dec_nvme.ssd_write_issued);
    CHECK(dec_nvme.nvme_read_us > 0.0);
    CHECK(dec_nvme.estimated_us > dec_nvme.nvme_read_us);

    // In single-GPU mode, SecondaryGpuVram safely falls back (never returns SecondaryGpu).
    ExpertPlacementRequest req_sec = req_t1;
    req_sec.residency = ExpertResidency::SecondaryGpuVram;
    const ExpertPlacementDecision dec_sec_fallback = planner.plan_expert(req_sec);
    CHECK(dec_sec_fallback.target == ExecTarget::CpuZen5);
    CHECK(!dec_sec_fallback.used_secondary_gpu);
}

// 4. Dual-GPU RX 7800 XT (16 GiB) + RTX 3060 (12 GiB, sm_86) 28 GiB mode
void test_dual_gpu_rx7800xt_plus_rtx3060() {
    const auto hw = HeteroHardwareProfile::rx7800xt_plus_rtx3060_dual_gpu();
    CHECK(hw.has_secondary_gpu);
    CHECK(hw.total_physical_vram_gib() == 28.0);
    CHECK(hw.total_safe_vram_mib() == opt::kRx7800XtSafeHipCapMiB + 11264.0);

    HeteroExpertPlacementPlanner planner(hw);

    std::vector<ExpertPlacementRequest> batch;
    // 0: Primary GPU (RX 7800 XT)
    batch.push_back(ExpertPlacementRequest{10u, 0u, ExpertResidency::PrimaryGpuVram, 16ULL << 20, 0.5625, 0.0, 1u, 0.0, 0.9});
    // 1: Secondary GPU (RTX 3060)
    batch.push_back(ExpertPlacementRequest{10u, 1u, ExpertResidency::SecondaryGpuVram, 16ULL << 20, 0.5625, 0.0, 1u, 0.0, 0.8});
    // 2: Host DDR5 T=1 -> CpuZen5
    batch.push_back(ExpertPlacementRequest{10u, 2u, ExpertResidency::HostRamDdr5, 16ULL << 20, 0.5625, 0.0, 1u, 0.0, 0.1});
    // 3: Host DDR5 T=16 -> PcieStreamToGpu
    batch.push_back(ExpertPlacementRequest{10u, 3u, ExpertResidency::HostRamDdr5, 16ULL << 20, 0.5625, 0.0, 16u, 0.0, 0.5});
    // 4: Cold NVMe -> NvmeReadOnlyStream (0 writes)
    batch.push_back(ExpertPlacementRequest{10u, 4u, ExpertResidency::NvmeColdReadOnly, 16ULL << 20, 0.5625, 0.0, 1u, 0.0, 0.0});

    const LayerSchedulePlan plan = planner.plan_layer(batch);
    CHECK(plan.decisions.size() == 5u);
    CHECK(plan.primary_gpu_count == 1u);
    CHECK(plan.secondary_gpu_count == 1u);
    CHECK(plan.cpu_zen5_count == 1u);
    CHECK(plan.pcie_stream_count == 1u);
    CHECK(plan.nvme_readonly_count == 1u);
    CHECK(plan.total_ssd_writes == 0u);

    CHECK(plan.decisions[0].target == ExecTarget::PrimaryGpu);
    CHECK(plan.decisions[1].target == ExecTarget::SecondaryGpu);
    CHECK(plan.decisions[1].used_secondary_gpu);
    CHECK(plan.decisions[1].pcie_transfer_us == 0.0);
    CHECK(plan.decisions[2].target == ExecTarget::CpuZen5);
    CHECK(plan.decisions[3].target == ExecTarget::PcieStreamToGpu);
    CHECK(plan.decisions[4].target == ExecTarget::NvmeReadOnlyStream);
    CHECK(plan.decisions[4].read_only_odirect_hint);
    CHECK(plan.sum_estimated_us > 0.0);
    CHECK(plan.max_expert_us >= plan.decisions[4].estimated_us);
}

// 5. Bounded sparse memory footprint (no O(L * E^2) explosion)
void test_bounded_memory_and_fanout() {
    PredictorConfig cfg{};
    cfg.num_layers = 40u;
    cfg.num_experts = 128u;
    cfg.max_fanout = 8u;

    CrossLayerCoactivationPredictor predictor(cfg);
    const std::size_t initial_bytes = predictor.memory_bytes();

    // Dense O(L * E^2) float table would be 40 * 128 * 128 * 4 = 2,621,440 bytes (~2.5 MiB).
    // Sparse table with fanout=8 must stay well under 600 KiB.
    const std::size_t dense_equiv_bytes =
        static_cast<std::size_t>(cfg.num_layers) * cfg.num_experts * cfg.num_experts * sizeof(float);
    CHECK(initial_bytes < dense_equiv_bytes / 4u);
    CHECK(initial_bytes < 600u * 1024u);

    // Hammer (layer=0, expert=0) with all 128 possible next experts repeatedly.
    for (std::uint32_t nxt = 0u; nxt < cfg.num_experts; ++nxt) {
        predictor.observe(0u, {0u}, {nxt});
    }
    CHECK(predictor.row_fanout(0u, 0u) <= cfg.max_fanout);
    CHECK(predictor.memory_bytes() == initial_bytes);

    // Verify extreme fanout configs are clamped safely to [1, 64].
    CrossLayerCoactivationPredictor p_zero(PredictorConfig{4u, 16u, 0u, 0.2f, 0.1f, 0.1f});
    CHECK(p_zero.max_fanout() == 1u);
    CrossLayerCoactivationPredictor p_huge(PredictorConfig{4u, 16u, 5000u, 0.2f, 0.1f, 0.1f});
    CHECK(p_huge.max_fanout() == 64u);
}

// 6. NaN / Inf / zero-bandwidth / out-of-bounds safety
void test_nan_inf_zero_bw_and_bounds_safety() {
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const double pinf = std::numeric_limits<double>::infinity();
    const double ninf = -std::numeric_limits<double>::infinity();
    const float qnanf = std::numeric_limits<float>::quiet_NaN();
    const float pinff = std::numeric_limits<float>::infinity();

    // Predictor with invalid hyperparams & out-of-bounds calls.
    PredictorConfig bad_cfg{};
    bad_cfg.num_layers = 4u;
    bad_cfg.num_experts = 8u;
    bad_cfg.max_fanout = 4u;
    bad_cfg.ema_alpha = qnanf;
    bad_cfg.locality_decay = pinff;
    bad_cfg.locality_weight = -5.0f;

    CrossLayerCoactivationPredictor predictor(bad_cfg);
    CHECK(std::isfinite(predictor.ema_alpha()) && predictor.ema_alpha() > 0.0f);
    CHECK(std::isfinite(predictor.locality_weight()) && predictor.locality_weight() >= 0.0f);

    // Out-of-bounds layer & expert IDs must be safely ignored.
    predictor.observe(3u, {0u}, {1u});         // layer == num_layers - 1 (no next layer)
    predictor.observe(999u, {0u}, {1u});       // layer >> num_layers
    predictor.observe(0u, {99u}, {1u});        // cur >= num_experts
    predictor.observe(0u, {0u}, {99u});        // nxt >= num_experts
    predictor.observe(0u, {}, {1u});           // empty cur
    predictor.observe(0u, {0u}, {});           // empty nxt
    CHECK(predictor.predict_next_layer(3u, {0u}, 4u).empty());
    CHECK(predictor.predict_next_layer(0u, {0u}, 0u).empty());
    CHECK(predictor.predict_next_layer(999u, {0u}, 4u).empty());

    // Valid observe after bad calls still produces clean finite scores.
    predictor.observe(0u, {2u}, {5u});
    const auto cands = predictor.predict_next_layer(0u, {2u}, 2u);
    CHECK(cands.size() == 1u);
    CHECK(cands[0].expert_id == 5u);
    CHECK(std::isfinite(cands[0].confidence) && cands[0].confidence > 0.0f &&
          cands[0].confidence <= 1.0f);

    // Planner with zero / NaN / Inf bandwidths and edge-case requests.
    HeteroHardwareProfile broken_hw{};
    broken_hw.primary_gpu_bw_gbps = 0.0;
    broken_hw.primary_gpu_tflops = qnan;
    broken_hw.pcie_primary_bw_gbps = 0.0;
    broken_hw.cpu_ddr_bw_gbps = ninf;
    broken_hw.cpu_tflops = pinf;
    broken_hw.nvme_read_bw_gbps = qnan;
    broken_hw.nvme_read_overhead_us = -10.0;

    HeteroExpertPlacementPlanner broken_planner(broken_hw);

    ExpertPlacementRequest bad_req{};
    bad_req.residency = ExpertResidency::HostRamDdr5;
    bad_req.expert_bytes = 16ULL << 20;
    bad_req.bytes_per_param = qnan;
    bad_req.explicit_flops_per_token = ninf;
    bad_req.batch_tokens = 4u;
    bad_req.prefetch_overlap_ratio = pinf;
    bad_req.lookahead_confidence = qnan;

    const auto d_host = broken_planner.plan_expert(bad_req);
    CHECK(std::isfinite(d_host.estimated_us));
    CHECK(std::isfinite(d_host.cpu_compute_us));
    CHECK(std::isfinite(d_host.pcie_transfer_us));
    CHECK(std::isfinite(d_host.gpu_compute_us));
    CHECK(!d_host.ssd_write_issued);

    bad_req.residency = ExpertResidency::NvmeColdReadOnly;
    const auto d_nvme = broken_planner.plan_expert(bad_req);
    CHECK(d_nvme.target == ExecTarget::NvmeReadOnlyStream);
    CHECK(std::isfinite(d_nvme.estimated_us));
    CHECK(std::isfinite(d_nvme.nvme_read_us));
    CHECK(!d_nvme.ssd_write_issued);

    // Zero batch_tokens and zero expert_bytes must return 0 latency with no division by zero.
    ExpertPlacementRequest zero_req{};
    zero_req.batch_tokens = 0u;
    zero_req.expert_bytes = 0u;
    const auto d_zero = broken_planner.plan_expert(zero_req);
    CHECK(d_zero.estimated_us == 0.0);
    CHECK(!d_zero.ssd_write_issued);

    // Zero PCIe BW with healthy CPU must route to CPU Zen 5.
    auto zero_pcie_hw = HeteroHardwareProfile::rx7800xt_single_gpu();
    zero_pcie_hw.pcie_primary_bw_gbps = 0.0;
    HeteroExpertPlacementPlanner zero_pcie_planner(zero_pcie_hw);
    ExpertPlacementRequest t16_req{};
    t16_req.residency = ExpertResidency::HostRamDdr5;
    t16_req.batch_tokens = 16u;
    const auto d_zpcie = zero_pcie_planner.plan_expert(t16_req);
    CHECK(d_zpcie.target == ExecTarget::CpuZen5);
    CHECK(std::isfinite(d_zpcie.estimated_us));

    // Verify exec_target_name covers all targets cleanly.
    CHECK(exec_target_name(ExecTarget::PrimaryGpu)[0] != '\0');
    CHECK(exec_target_name(ExecTarget::SecondaryGpu)[0] != '\0');
    CHECK(exec_target_name(ExecTarget::CpuZen5)[0] != '\0');
    CHECK(exec_target_name(ExecTarget::PcieStreamToGpu)[0] != '\0');
    CHECK(exec_target_name(ExecTarget::NvmeReadOnlyStream)[0] != '\0');
}

// 7. Adversarial Regressions (UINT32_MAX layer wrap, hot_ring decay, invalid cur pollution, +Inf FLOPs)
void test_adversarial_regressions() {
    // 7a. layer = UINT32_MAX must NOT wrap layer+1 to 0 and crash in observe/predict/row_fanout.
    {
        PredictorConfig cfg{4u, 8u, 2u, 0.3f, 0.2f, 0.5f};
        CrossLayerCoactivationPredictor p(cfg);
        constexpr std::uint32_t kMaxLayer = std::numeric_limits<std::uint32_t>::max();
        p.observe(kMaxLayer, {0u}, {1u});
        CHECK(p.predict_next_layer(kMaxLayer, {0u}, 4u).empty());
        CHECK(p.row_fanout(kMaxLayer, 0u) == 0u);
    }

    // 7b. Out-of-bounds current_experts must NOT pollute locality_heat / hot_ring.
    {
        PredictorConfig cfg{4u, 8u, 2u, 0.3f, 0.2f, 0.5f};
        CrossLayerCoactivationPredictor p(cfg);
        p.observe(0u, {99u}, {1u});  // all cur out of bounds
        CHECK(p.predict_next_layer(0u, {0u}, 4u).empty());
    }

    // 7c. Stale decayed entries in hot_ring_ must be evicted by newly active experts after >64 steps.
    {
        PredictorConfig cfg{4u, 16u, 2u, 0.3f, 0.2f, 1.0f};
        CrossLayerCoactivationPredictor p(cfg);
        // Saturate hot_ring_ at layer 1 with experts 0 and 1.
        for (int i = 0; i < 20; ++i) {
            p.observe(0u, {0u}, {0u, 1u});
        }
        // Advance >64 steps touching only expert 2 so 0 and 1 decay to 0.0f heat.
        for (int i = 0; i < 70; ++i) {
            p.observe(0u, {1u}, {2u});
        }
        // Now touch expert 15 once; it must evict the stale 0.0f entry and appear in predictions.
        p.observe(0u, {1u}, {15u});
        const auto cands = p.predict_next_layer(0u, {}, 2u);
        bool found15 = false;
        for (const auto& c : cands) {
            if (c.expert_id == 15u) found15 = true;
        }
        CHECK(found15);
    }

    // 7d. +Inf total_flops overflow must NOT return 0.0 us compute time.
    {
        HeteroExpertPlacementPlanner planner(HeteroHardwareProfile::rx7800xt_single_gpu());
        ExpertPlacementRequest req{};
        req.residency = ExpertResidency::PrimaryGpuVram;
        req.expert_bytes = 0u;
        req.explicit_flops_per_token = 1.0e308;
        req.batch_tokens = 10u;  // product overflows to +Inf
        const auto d = planner.plan_expert(req);
        CHECK(d.estimated_us >= pregated_detail::kUnavailableLatencyUs);
    }
}

}  // namespace

int main() {
    test_dynamic_env_toggle();
    test_cross_layer_markov_accuracy();
    test_single_gpu_rx7800xt_crossover();
    test_dual_gpu_rx7800xt_plus_rtx3060();
    test_bounded_memory_and_fanout();
    test_nan_inf_zero_bw_and_bounds_safety();
    test_adversarial_regressions();

    if (g_failures != 0) {
        std::fprintf(stderr, "FAILED: %d / %d checks failed.\n", g_failures, g_checks);
        return 1;
    }
    std::printf("PASS: %d / %d checks passed.\n", g_checks, g_checks);
    return 0;
}
