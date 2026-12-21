// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// tests/test_glimmer_rdna3_asm_e2e_megagraph_w7.cpp
//
// Unit tests for Track 7 (Wave 7 / Session 11 Part 21):
// Muse Glimmer 1.5-30B E2E Zero-Bubble Mega-Graph RDNA3 ASM Scheduler &
// `buffer_gl0_inv` / `s_sleep` Cross-Layer Barrier.

#include "../engine/src/glimmer/hip/glimmer_rdna3_asm_e2e_megagraph_w7_gfx1101.hpp"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

using namespace strata::glimmer::megagraph_w7;

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* name) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "[FAIL] %s\n", name);
    }
}

bool approx(double a, double b, double eps = 1e-9) {
    return std::fabs(a - b) <= eps;
}

void test_env_kill_switch() {
    const char* prev = std::getenv("STRATA_GLIMMER_ASM_MEGAGRAPH_W7");
    std::string saved = (prev != nullptr) ? prev : "";
    const bool had_prev = (prev != nullptr);

    unsetenv("STRATA_GLIMMER_ASM_MEGAGRAPH_W7");
    check(env_enabled(), "env unset defaults to ON");

    setenv("STRATA_GLIMMER_ASM_MEGAGRAPH_W7", "", 1);
    check(env_enabled(), "env empty defaults to ON");

    setenv("STRATA_GLIMMER_ASM_MEGAGRAPH_W7", "1", 1);
    check(env_enabled(), "env '1' enables megagraph");

    setenv("STRATA_GLIMMER_ASM_MEGAGRAPH_W7", "0", 1);
    check(!env_enabled(), "env '0' disables megagraph");

    auto plan = GlimmerMegaGraph60CuPlan::make_default(LoraPath::ZeroLora);
    const auto dis_res = simulate_glimmer_megagraph_60cu(plan);
    check(dis_res.skipped_disabled && !dis_res.ok, "disabled env skips simulation");

    if (had_prev) {
        setenv("STRATA_GLIMMER_ASM_MEGAGRAPH_W7", saved.c_str(), 1);
    } else {
        unsetenv("STRATA_GLIMMER_ASM_MEGAGRAPH_W7");
    }
}

void test_contracts_and_baselines() {
    auto plan = GlimmerMegaGraph60CuPlan::make_default(LoraPath::ZeroLora);
    check(plan.validate(), "default ZeroLora plan validates");
    check(plan.num_cus == 60u, "num_cus == 60");
    check(plan.wave_size == 32u, "wave_size == 32");
    check(plan.vgpr_count <= 64u, "VGPR <= 64 contract");
    check(plan.lds_bytes == 0u, "LDS == 0 B contract");
    check(plan.scratch_bytes == 0u, "SCR == 0 B contract");
    check(plan.zero_capture_alloc == 1u && plan.graph_capture_allocs == 0u,
          "zero graph capture allocations");
    check(plan.slab_alignment == 256u && (plan.slab_bytes % 256u) == 0u,
          "256 B slab alignment");

    check(approx(kBaselineVerifyMs, 54.53), "verify baseline == 54.53 ms");
    check(approx(kBaselineDraftMs, 7.67), "draft baseline == 7.67 ms");
    check(approx(kBaselineCtxMs, 0.92), "ctx baseline == 0.92 ms");
    check(approx(plan.total_baseline_ms(), 63.12), "total baseline == 63.12 ms");

    // Reject invalid VGPR, LDS, SCR, and non-zero capture allocs.
    {
        auto bad = plan;
        bad.vgpr_count = 65u;
        check(!bad.validate(), "rejects VGPR > 64");
    }
    {
        auto bad = plan;
        bad.lds_bytes = 256u;
        check(!bad.validate(), "rejects LDS > 0");
    }
    {
        auto bad = plan;
        bad.scratch_bytes = 16u;
        check(!bad.validate(), "rejects SCR > 0");
    }
    {
        auto bad = plan;
        bad.graph_capture_allocs = 1u;
        check(!bad.validate(), "rejects graph_capture_allocs > 0");
    }
}

void test_backoff_ladder() {
    uint32_t s = 1u;
    check(s == 1u, "backoff step 0 == 1");
    s = next_sleep_backoff(s);
    check(s == 2u, "backoff step 1 == 2");
    s = next_sleep_backoff(s);
    check(s == 4u, "backoff step 2 == 4");
    s = next_sleep_backoff(s);
    check(s == 8u, "backoff step 3 == 8");
    s = next_sleep_backoff(s);
    check(s == 8u, "backoff step 4 caps at 8");
}

void test_megagraph_nodes_topology() {
    auto p0 = GlimmerMegaGraph60CuPlan::make_default(LoraPath::ZeroLora);
    const auto nodes0 = build_megagraph_nodes(p0);
    check(nodes0.size() == 61u, "61 total nodes (52 verify + 8 draft + 1 ctx)");

    uint32_t swa = 0u, glob = 0u, vcnt = 0u, dcnt = 0u, ccnt = 0u;
    for (const auto& n : nodes0) {
        if (n.stage == MegaStage::Verify) {
            ++vcnt;
            if (n.is_global_attn) ++glob;
            else ++swa;
        } else if (n.stage == MegaStage::Draft) {
            ++dcnt;
        } else if (n.stage == MegaStage::Ctx) {
            ++ccnt;
        }
        check(n.lora_extra_tiles == 0u, "ZeroLora node has 0 extra LoRA tiles");
    }
    check(vcnt == 52u && swa == 39u && glob == 13u, "verify 39 SWA + 13 Global");
    check(dcnt == 8u, "draft 8 layers");
    check(ccnt == 1u, "ctx 1 node");

    auto pf = GlimmerMegaGraph60CuPlan::make_default(LoraPath::Fused);
    const auto nodesf = build_megagraph_nodes(pf);
    check(nodesf.size() == 61u, "LoRA-fused also has 61 nodes");
    check(nodesf[0].total_tiles > nodes0[0].total_tiles,
          "LoRA-fused verify node includes extra adapter tiles");
    check(nodesf[52].total_tiles > nodes0[52].total_tiles,
          "LoRA-fused draft node includes extra adapter tiles");
}

void test_sim_zero_lora_and_fused() {
    unsetenv("STRATA_GLIMMER_ASM_MEGAGRAPH_W7");

    // 0-LoRA Uniform
    {
        auto p = GlimmerMegaGraph60CuPlan::make_default(LoraPath::ZeroLora);
        MegaGraphSimConfig cfg{MegaCostModel::Uniform, 8u, 12u, 0x1101u};
        const auto r = simulate_glimmer_megagraph_60cu(p, cfg);
        check(r.ok, "0-LoRA uniform sim ok");
        check(r.nodes_executed == 61u, "0-LoRA uniform 61 nodes executed");
        check(r.total_tiles_executed == r.total_tiles_expected, "0-LoRA uniform exact-once");
        check(r.duplicate_claims == 0u && r.lost_tiles == 0u, "0-LoRA uniform zero dup/lost");
        check(r.graph_capture_allocs == 0u, "0-LoRA uniform zero allocs");
        check(r.epoch_strictly_monotonic && r.stage_order_preserved,
              "0-LoRA uniform epoch monotonic & stage order");
        check(r.stage_tiles_executed[0] == 52u * 120u, "0-LoRA verify tiles == 6240");
        check(r.stage_tiles_executed[1] == 8u * 90u, "0-LoRA draft tiles == 720");
        check(r.stage_tiles_executed[2] == 60u, "0-LoRA ctx tiles == 60");
    }

    // 0-LoRA Skewed Heavy-Tail
    {
        auto p = GlimmerMegaGraph60CuPlan::make_default(LoraPath::ZeroLora);
        MegaGraphSimConfig cfg{MegaCostModel::SkewedHeavyTail, 8u, 16u, 0x7800u};
        const auto r = simulate_glimmer_megagraph_60cu(p, cfg);
        check(r.ok, "0-LoRA skewed heavy-tail sim ok");
        check(r.duplicate_claims == 0u && r.lost_tiles == 0u,
              "0-LoRA skewed zero dup/lost");
        check(r.cross_layer_barriers > 0u, "0-LoRA skewed exercised cross-layer barriers");
    }

    // LoRA-Fused Skewed Alternating
    {
        auto p = GlimmerMegaGraph60CuPlan::make_default(LoraPath::Fused);
        MegaGraphSimConfig cfg{MegaCostModel::SkewedAlternating, 6u, 10u, 0xA11CEu};
        const auto r = simulate_glimmer_megagraph_60cu(p, cfg);
        check(r.ok, "LoRA-fused alternating sim ok");
        check(r.stage_tiles_executed[0] == 52u * 144u, "LoRA-fused verify tiles == 7488");
        check(r.stage_tiles_executed[1] == 8u * 102u, "LoRA-fused draft tiles == 816");
        check(r.stage_tiles_executed[2] == 60u, "LoRA-fused ctx tiles == 60");
        check(r.duplicate_claims == 0u && r.lost_tiles == 0u,
              "LoRA-fused zero dup/lost");
        check(r.graph_capture_allocs == 0u, "LoRA-fused zero allocs");
    }
}

void test_replay_monotonic_epochs() {
    auto p = GlimmerMegaGraph60CuPlan::make_default(LoraPath::Fused);
    const auto r1 = simulate_glimmer_megagraph_60cu(p);
    const auto r2 = simulate_glimmer_megagraph_60cu(p);
    check(r1.ok && r2.ok, "two consecutive megagraph replays ok");
    check(r2.final_epoch > r1.final_epoch, "epoch strictly increases across replays");
    check(r2.final_epoch == 1u + 2u * 61u, "final_epoch == 123 after 2x61 nodes");
}

void test_multithread_claim_exact_once() {
    constexpr uint32_t kTotalTiles = 2048u;
    constexpr int kThreads = 8;
    std::atomic<uint32_t> counter{0u};
    std::vector<std::atomic<uint32_t>> seen(kTotalTiles);
    for (auto& s : seen) s.store(0u, std::memory_order_relaxed);

    std::vector<std::thread> workers;
    workers.reserve(kThreads);
    for (int t = 0; t < kThreads; ++t) {
        workers.emplace_back([&]() {
            while (true) {
                const uint32_t id = rdna3_w7_claim_tile_u32(&counter);
                if (id >= kTotalTiles) break;
                seen[id].fetch_add(1u, std::memory_order_relaxed);
            }
        });
    }
    for (auto& w : workers) w.join();

    uint32_t exact_once = 0u;
    for (uint32_t i = 0u; i < kTotalTiles; ++i) {
        if (seen[i].load(std::memory_order_relaxed) == 1u) ++exact_once;
    }
    check(exact_once == kTotalTiles, "multithreaded atomic claim covers all tiles exact-once");
}

void test_disabled_plan_flag() {
    auto p = GlimmerMegaGraph60CuPlan::make_default(LoraPath::ZeroLora);
    p.enabled = 0u;
    const auto r = simulate_glimmer_megagraph_60cu(p);
    check(r.skipped_disabled && !r.ok, "plan.enabled=0 skips simulation cleanly");
}

}  // namespace

int main() {
    test_env_kill_switch();
    test_contracts_and_baselines();
    test_backoff_ladder();
    test_megagraph_nodes_topology();
    test_sim_zero_lora_and_fused();
    test_replay_monotonic_epochs();
    test_multithread_claim_exact_once();
    test_disabled_plan_flag();

    std::printf("test_glimmer_rdna3_asm_e2e_megagraph_w7: %d passed, %d failed\n",
                g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
