// SPDX-FileCopyrightText: 2026 pengin0503 and the strata-RX7800XT contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Track 7 of s11p29: Host verification test for direct wiring of
// Spec / 0.2.36 / Head2bit / HIPGraph / Master headers into core runtime files:
//   - engine/src/core/session.cpp
//   - engine/src/core/graph.cpp
//   - engine/src/core/verify.cpp
//   - engine/src/core/dflash2.cpp
//   - engine/src/core/mtp.cpp
//   - engine/src/core/layer.cpp

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "engine/src/spec/strata_0236_spec_policy.hpp"
#include "engine/src/spec/swift_spec_unified_dispatch.hpp"
#include "engine/src/kernels/hip/swift_hipgraph_contract_w4_gfx1101.hpp"
#include "engine/src/spec/strata_0236_dual_suffix_drafter.hpp"
#include "engine/src/spec/swift_rdna3_asm_head2bit_w6_gfx1101.hpp"
#include "engine/src/spec/strata_0236_partial_mtp_budget.hpp"
#include "engine/src/kernels/hip/swift_w3_to_w11_master_wiring_gfx1101.hpp"

namespace {

std::string read_file(const char* path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        std::fprintf(stderr, "FAIL: cannot open %s\n", path);
        std::exit(1);
    }
    return std::string((std::istreambuf_iterator<char>(ifs)),
                       std::istreambuf_iterator<char>());
}

void require_contains(const std::string& content, const char* needle, const char* file) {
    if (content.find(needle) == std::string::npos) {
        std::fprintf(stderr, "FAIL: %s missing expected token: %s\n", file, needle);
        std::exit(1);
    }
}

void require_absent(const std::string& content, const char* needle, const char* file) {
    if (content.find(needle) != std::string::npos) {
        std::fprintf(stderr, "FAIL: %s contains forbidden token: %s\n", file, needle);
        std::exit(1);
    }
}

void test_session_headers() {
    strata::spec::ConfidenceCalibrator8Bin cal;
    const double p0 = cal.calibrate(0, 0.90f);
    assert(p0 > 0.8 && p0 < 1.0);
    cal.update_prob(0, 0.90f, true);
    assert(cal.calibrate(0, 0.90f) >= p0);

    const auto dec = strata::spec::RenewalRewardDraftGate::evaluate(
        /*expected_tokens_cur=*/1.8, /*survival_cur=*/0.8, /*p_hat_next=*/0.9,
        /*spent_draft_ms=*/0.2, /*step_draft_ms=*/0.2,
        /*verify_cur_ms=*/4.0, /*verify_next_ms=*/4.2);
    assert(dec.rate_next > dec.rate_current);
    assert(dec.continue_drafting);

    assert(strata::spec::should_skip_spec_rollback(4u, 4u));
    assert(!strata::spec::should_skip_spec_rollback(3u, 4u));

    assert(!strata::spec::spec_allow_cpu_experts(0.5f, true, 0));
    assert(strata::spec::spec_allow_cpu_experts(0.5f, true, 1));
    assert(strata::spec::spec_allow_cpu_experts(0.5f, true, -1));
    assert(!strata::spec::spec_allow_cpu_experts(0.95f, true, -1));

    const uint32_t mask = strata::spec::unified_dispatch::active_module_mask();
    assert((mask & strata::spec::unified_dispatch::kStrata0236Mask) ==
           strata::spec::unified_dispatch::kStrata0236Mask);
    const std::string summary = strata::spec::unified_dispatch::dispatch_summary();
    assert(summary.find("swift_spec_unified_dispatch") != std::string::npos);

    strata::spec::unified_dispatch::Spec0236Context ctx;
    ctx.init_for_vram(16ULL * strata::spec::kBytesPerGiB, 5u);
    assert(ctx.mtp_budget.use_partial_mtp);
    assert(ctx.graph_plan.is_valid());
}

void test_graph_contract_w4() {
    namespace w4 = strata::kernels::swift_hipgraph_w4;
    constexpr w4::Gfx1101KernelSpec kGood{"ok_kernel", 32u, 128u, 0u, 0u};
    const auto rep_ok = w4::Gfx1101KernelContract::validate(kGood);
    assert(rep_ok.ok());
    assert(rep_ok.vgpr_waves_per_simd == 4u);

    constexpr w4::Gfx1101KernelSpec kSpill{"bad_spill", 32u, 128u, 0u, 16u};
    const auto rep_spill = w4::Gfx1101KernelContract::validate(kSpill);
    assert(!rep_spill.ok());
    assert(rep_spill.status == w4::ContractStatus::kScratchSpill);

    w4::SwiftGraphSlabPlanner<8> planner;
    std::size_t off0 = 0;
    assert(planner.reserve("a", 128u, 256u, &off0) == w4::SlabStatus::kOk);
    assert(off0 == 0u);
    {
        w4::SwiftGraphSlabPlanner<8>::ScopedCaptureGuard guard(planner);
        assert(planner.reserve("b", 256u) == w4::SlabStatus::kCaptureActive);
        assert(planner.finalize() == w4::SlabStatus::kCaptureActive);
    }
    std::size_t total = 0;
    assert(planner.finalize(&total) == w4::SlabStatus::kOk);
    assert(total == 256u);
}

void test_dual_suffix_drafter() {
    strata::spec::DualOrderSuffixDrafter drafter;
    const std::vector<int32_t> prompt = {10, 20, 30, 40, 50, 60, 70, 80, 90, 100};
    drafter.reset(prompt);
    drafter.append_token(10);
    drafter.append_token(20);
    drafter.append_token(30);
    drafter.append_token(40);
    drafter.append_token(50);

    const int32_t tail[3] = {60, 70, 80};
    int32_t ext[4] = {};
    strata::spec::DualOrderSuffixDrafter::MatchMeta meta{};
    const size_t n_ext = drafter.propose_after(tail, 3u, ext, 4u, &meta);
    assert(n_ext == 4u);
    assert(ext[0] == 90 && ext[1] == 100 && ext[2] == 10 && ext[3] == 20);
    assert(meta.used_long_order);
    assert(meta.match_len == 8u);
}

void test_head2bit_w6() {
    namespace w6 = strata::spec::swift_w6;
    static_assert(w6::kScratchBytes == 0);
    static_assert(w6::kLdsBytes == 0);
    static_assert(w6::kDynamicAllocBytes == 0);
    assert(w6::is_supported_screen_k(64));
    assert(w6::is_supported_screen_k(128));
    assert(w6::is_supported_screen_k(256));
    assert(!w6::is_supported_screen_k(12));

    uint8_t weights[16]{};
    for (int i = 0; i < 16; ++i) weights[i] = static_cast<uint8_t>(i & 3);
    const uint32_t pw = w6::pack_16x2bit(weights);
    const uint32_t act = w6::pack_4xi8(1, 2, 3, 4);
    const int32_t dot = w6::rdna3_unpack_2bit_16x_dot4_iu8(pw, act, act, act, act, 0);
    // 4 repeats of (0*1 + 1*2 + 2*3 + 3*4) = 4 * 20 = 80
    assert(dot == 80);

    float scores[64]{};
    int32_t ids[64]{};
    for (int i = 0; i < 64; ++i) {
        scores[i] = static_cast<float>(i);
        ids[i] = 1000 + i;
    }
    float out_val[w6::kTopKOut]{};
    int32_t out_tok[w6::kTopKOut]{};
    assert(w6::swift_head2bit_topk16_screen_host(scores, ids, 64, out_val, out_tok));
    assert(out_tok[0] == 1063 && out_val[0] == 63.0f);
    assert(out_tok[15] == 1048 && out_val[15] == 48.0f);
}

void test_partial_mtp_budget() {
    const auto rx7800 = strata::spec::plan_partial_mtp_for_vram(16ULL * strata::spec::kBytesPerGiB);
    assert(rx7800.use_partial_mtp);
    assert(rx7800.hot_experts == strata::spec::kDefaultHotExperts);
    assert(rx7800.topk == strata::spec::kPartialMtpTopK);
    assert(rx7800.saved_bytes_vs_full_mtp > 0ULL);

    const auto big = strata::spec::plan_partial_mtp_for_vram(24ULL * strata::spec::kBytesPerGiB);
    assert(!big.use_partial_mtp);
    assert(big.hot_experts == strata::spec::kDefaultTotalMtpExperts);
    assert(big.topk == strata::spec::kFullMtpTopK);

    const auto plan = strata::spec::PingPongGraphDepthPlan::build(5u, false);
    assert(plan.is_valid());
    assert(plan.dynamic_hip_malloc_during_capture == 0u);
    assert(plan.num_buffers == 2u);
}

void test_master_wiring() {
    namespace sm = strata::swift_master;
    static_assert(sm::kTotalMasterArmCount == 23u);
    const uint32_t mask = sm::master_active_mask();
    const uint32_t w811 = sm::w8_w11_active_mask();
    assert((w811 & sm::kW8W11AllActiveMask) == w811);
    assert((mask >> sm::kW3W4ArmCount) == w811);
    const std::string summary = sm::master_summary();
    assert(summary.find("swift_w3_to_w11_master") != std::string::npos);
}

void test_source_wiring() {
    const std::string session = read_file("engine/src/core/session.cpp");
    require_contains(session, "../spec/strata_0236_spec_policy.hpp", "session.cpp");
    require_contains(session, "../spec/swift_spec_unified_dispatch.hpp", "session.cpp");
    require_contains(session, "unified_dispatch::active_module_mask()", "session.cpp");
    require_contains(session, "spec_allow_cpu_experts(", "session.cpp");
    require_contains(session, "should_skip_spec_rollback(", "session.cpp");
    require_absent(session, "static float* s_scratch", "session.cpp");
    require_absent(session, "v_dot4_i32_i8", "session.cpp");

    const std::string graph = read_file("engine/src/core/graph.cpp");
    require_contains(graph, "../kernels/hip/swift_hipgraph_contract_w4_gfx1101.hpp", "graph.cpp");
    require_contains(graph, "swift_graph_guard_w4_enabled()", "graph.cpp");
    require_contains(graph, "Gfx1101KernelContract::validate(", "graph.cpp");
    require_contains(graph, "kRequiredScratchBytes", "graph.cpp");
    require_absent(graph, "static float* s_scratch", "graph.cpp");
    require_absent(graph, "v_dot4_i32_i8", "graph.cpp");

    const std::string verify = read_file("engine/src/core/verify.cpp");
    require_contains(verify, "../spec/strata_0236_dual_suffix_drafter.hpp", "verify.cpp");
    require_contains(verify, "DualOrderSuffixDrafter", "verify.cpp");
    require_contains(verify, "propose_after(", "verify.cpp");
    require_absent(verify, "static float* s_scratch", "verify.cpp");
    require_absent(verify, "v_dot4_i32_i8", "verify.cpp");

    const std::string df2 = read_file("engine/src/core/dflash2.cpp");
    require_contains(df2, "../spec/swift_rdna3_asm_head2bit_w6_gfx1101.hpp", "dflash2.cpp");
    require_contains(df2, "swift_asm_head2bit_w6_enabled()", "dflash2.cpp");
    require_contains(df2, "is_supported_screen_k(", "dflash2.cpp");
    require_absent(df2, "static float* s_scratch", "dflash2.cpp");
    require_absent(df2, "v_dot4_i32_i8", "dflash2.cpp");

    const std::string mtp = read_file("engine/src/core/mtp.cpp");
    require_contains(mtp, "../spec/strata_0236_partial_mtp_budget.hpp", "mtp.cpp");
    require_contains(mtp, "plan_partial_mtp_for_vram(", "mtp.cpp");
    require_contains(mtp, "PingPongGraphDepthPlan::build(", "mtp.cpp");
    require_absent(mtp, "static float* s_scratch", "mtp.cpp");
    require_absent(mtp, "v_dot4_i32_i8", "mtp.cpp");

    const std::string layer = read_file("engine/src/core/layer.cpp");
    require_contains(layer, "../kernels/hip/swift_w3_to_w11_master_wiring_gfx1101.hpp", "layer.cpp");
    require_contains(layer, "::strata::swift_master::master_active_mask()", "layer.cpp");
    require_contains(layer, "::strata::swift_master::w8_w11_active_mask()", "layer.cpp");
    require_absent(layer, "static float* s_scratch", "layer.cpp");
    require_absent(layer, "v_dot4_i32_i8", "layer.cpp");
}

}  // namespace

int main() {
    test_session_headers();
    test_graph_contract_w4();
    test_dual_suffix_drafter();
    test_head2bit_w6();
    test_partial_mtp_budget();
    test_master_wiring();
    test_source_wiring();
    std::printf("PASS: test_core_runtime_wiring_s11p29 (all 6 core files + 7 headers verified)\n");
    return 0;
}
