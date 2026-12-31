// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// tests/test_q4lite_model_mixers_wiring_s11p29.cpp
//
// Track 5 of s11p29 verification:
//   1. Host C++20 compilation & runtime verification of all 17 Swift W3-W11
//      and RDNA3 W9-W10 headers wired into q4_model.cu, q4_mixers_fn.cu,
//      q4_tier.cu, and q4_draft.cpp.
//   2. Source-level wiring assertions across all 4 owned files ensuring every
//      header has a direct #include and its actual runtime or compile-time contract preserves RX 7800 XT
//      (gfx1101) invariants (SCR = 0 B, no v_dot4_i32_i8, no static float* s_scratch).

#include "swift_hipgraph_contract_w4_gfx1101.hpp"
#include "swift_rdna3_asm_persistent_dispatch_w6_gfx1101.hpp"
#include "swift_w11_deferred_moe_hc_qsa_gfx1101.hpp"
#include "rdna3_w9_gelu_erfc_tail_fastmod_gfx1101.hpp"

#include "swift_bf16_router_w3_gfx1101.hpp"
#include "swift_moe_decode_w3_gfx1101.hpp"
#include "swift_moe_q81_parity_w4_gfx1101.hpp"
#include "swift_rdna3_asm_bf16_router_w5_gfx1101.hpp"
#include "swift_rdna3_asm_gr_hc_vopd_w5_gfx1101.hpp"
#include "swift_rdna3_asm_kq_vopd_w5_gfx1101.hpp"
#include "swift_rdna3_asm_moe_iq3s_w5_gfx1101.hpp"
#include "swift_w9_split_gate_up_mmvq_gfx1101.hpp"
#include "swift_w10_fused_swiglu_q8_epilogue_gfx1101.hpp"
#include "swift_w11_no_sh_fork_fused_router_gfx1101.hpp"
#include "swift_w11_vec4_moe_combine_gfx1101.hpp"

#include "rdna3_w10_gpu_flag_sync_sdma_q8_gfx1101.hpp"
#include "swift_kq_t26_head2bit_w4_gfx1101.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>

namespace {

std::string read_file_all(const char* path) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        std::fprintf(stderr, "FAIL: cannot open %s\n", path);
        std::abort();
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

void require_contains(const std::string& haystack, const char* needle, const char* file) {
    if (haystack.find(needle) == std::string::npos) {
        std::fprintf(stderr, "FAIL: %s missing expected token: %s\n", file, needle);
        std::abort();
    }
}

void require_absent(const std::string& haystack, const char* needle, const char* file) {
    if (haystack.find(needle) != std::string::npos) {
        std::fprintf(stderr, "FAIL: %s contains forbidden token: %s\n", file, needle);
        std::abort();
    }
}

void test_q4_model_headers_host() {
    namespace hg_w4 = strata::kernels::swift_hipgraph_w4;
    namespace ps_w6 = strata::kernels::swift_asm_persistent_w6;
    namespace dm_w11 = strata::kernels::swift_w11_deferred_moe_hc_qsa;
    namespace ge_w9 = strata::kernels::w9_gelu_erfc_fastmod;

    static_assert(hg_w4::kRequiredScratchBytes == 0u && hg_w4::kWaveSize == 32u);
    static_assert(ps_w6::kScratchBytes == 0u && ps_w6::kLdsBytes == 0u && ps_w6::kWaveSize == 32u);
    static_assert(dm_w11::kScratchBytes == 0u && dm_w11::kLdsBytes == 0u && dm_w11::kWaveSize == 32);
    static_assert(ge_w9::kScratchBytes == 0u && ge_w9::kExtraLdsBytes == 0u && ge_w9::kWaveSize == 32);

    (void) hg_w4::swift_graph_guard_w4_enabled();
    (void) ps_w6::env_enabled();
    const auto ps_layout = ps_w6::compute_single_slab_layout();
    assert(ps_layout.total_slab_bytes > 0u);

    const bool dm_on = dm_w11::env_enabled();
    const auto dm_stats = dm_w11::compute_deferred_moe_launch_stats(dm_w11::kA3bLayers, dm_w11::kA3bHiddenDim, dm_on);
    (void) dm_stats;

    const float gelu_tail = ge_w9::rdna3_gelu_exact_w9(-6.0f, true);
    assert(std::isfinite(gelu_tail));
}

void test_q4_mixers_headers_host() {
    namespace sw3_br = strata::kernels::swift_w3;
    namespace sw3_moe = strata::kernels::swift_moe_w3;
    namespace sw4_q81 = strata::kernels::swift_moe_q81_w4;
    namespace sw5_br = strata::kernels::swift_w5;
    namespace sw5_gr = strata::kernels::swift_asm_gr_hc_vopd_w5;
    namespace sw5_kq = strata::kernels::swift_rdna3_asm_kq_vopd_w5;
    namespace sw5_iq = strata::kernels::swift_asm_moe_iq3s_w5;
    namespace sw9_gu = strata::kernels::swift_w9_split_gate_up_mmvq;
    namespace sw10_ep = strata::kernels::swift_w10_fused_swiglu_q8;
    namespace sw11_rf = strata::kernels::swift_w11_no_sh_fork_fused_router;
    namespace sw11_v4 = strata::kernels::swift_w11_vec4_moe_combine;

    static_assert(sw3_br::kScratchBytes == 0 && sw3_moe::kScratchBytes == 0 && sw3_moe::kLdsBytes == 0);
    static_assert(sw4_q81::kScratchBytes == 0 && sw4_q81::kLdsBytes == 0 && sw4_q81::kWaveSize == 32);
    static_assert(sw5_br::kScratchBytes == 0 && sw5_gr::kScratchBytes == 0u && sw5_kq::kScratchBytes == 0 && sw5_iq::kScratchBytes == 0);
    static_assert(sw9_gu::kScratchBytes == 0u && sw10_ep::kScratchBytes == 0u && sw11_v4::kScratchBytes == 0u);

    (void) sw3_br::swift_bf16_router_w3_enabled();
    (void) sw5_br::swift_asm_bf16_router_w5_enabled();
    (void) sw5_gr::env_enabled();
    (void) sw5_iq::swift_asm_moe_iq3s_w5_enabled();
    assert(sw9_gu::should_split_gate_up_mmvq_w9(2048, 1));
    assert(std::isfinite(sw10_ep::rdna3_silu_f32(1.0f)));
    const auto sched = sw11_rf::build_shared_expert_schedule(40, true);
    (void) sched;
    assert(std::isfinite(sw11_v4::rdna3_sigmoid_f32(0.5f)));
    assert(sw3_moe::kQ81BlockBytes == 36u);
    assert(sw4_q81::kQ81BlockBytes == 36u);
    assert(sw5_kq::kWaveSize == 32);
}

void test_q4_tier_and_draft_headers_host() {
    namespace w10_sdma = strata::kernels::w10_gpu_flag_sync_sdma_q8;
    namespace kq_w4 = strata::kernels::swift_kq_t26_head2bit_w4;

    static_assert(w10_sdma::kScratchBytes == 0u && w10_sdma::kCaptureAllocBytes == 0u && w10_sdma::kExtraLdsBytes == 0u);
    static_assert(kq_w4::kScratchBytes == 0 && kq_w4::kLdsBytes == 0 && kq_w4::kRowsPerWarp == 1);

    (void) w10_sdma::env_enabled();
    assert(w10_sdma::SdmaQ8OverlapPlan::ring_slot_for_chunk(0u) == 0u);
    assert(w10_sdma::SdmaQ8OverlapPlan::buffer_idx_for_chunk(0u) == 0u);

    (void) kq_w4::swift_kq_t26_head2bit_w4_enabled();
    const auto plan = kq_w4::plan_kq_t26(kq_w4::kTypeQ4K, 2048, 2048, 4);
    assert(plan.t_tokens == 4);
}

void test_source_wiring_assertions() {
    const std::string q4_model = read_file_all("engine/src/q4lite/q4_model.cu");
    require_contains(q4_model, "#include \"../kernels/hip/swift_hipgraph_contract_w4_gfx1101.hpp\"", "q4_model.cu");
    require_contains(q4_model, "#include \"../kernels/hip/swift_rdna3_asm_persistent_dispatch_w6_gfx1101.hpp\"", "q4_model.cu");
    require_contains(q4_model, "#include \"../kernels/hip/swift_w11_deferred_moe_hc_qsa_gfx1101.hpp\"", "q4_model.cu");
    require_contains(q4_model, "#include \"../kernels/hip/rdna3_w9_gelu_erfc_tail_fastmod_gfx1101.hpp\"", "q4_model.cu");
    require_contains(q4_model, "q4_model_swift_contracts_active_gfx1101(", "q4_model.cu");
    require_absent(q4_model, "v_dot4_i32_i8", "q4_model.cu");
    require_absent(q4_model, "static float* s_scratch", "q4_model.cu");

    const std::string q4_mixers = read_file_all("engine/src/q4lite/q4_mixers_fn.cu");
    require_contains(q4_mixers, "#include \"../kernels/hip/swift_bf16_router_w3_gfx1101.hpp\"", "q4_mixers_fn.cu");
    require_contains(q4_mixers, "#include \"../kernels/hip/swift_moe_decode_w3_gfx1101.hpp\"", "q4_mixers_fn.cu");
    require_contains(q4_mixers, "#include \"../kernels/hip/swift_moe_q81_parity_w4_gfx1101.hpp\"", "q4_mixers_fn.cu");
    require_contains(q4_mixers, "#include \"../kernels/hip/swift_rdna3_asm_bf16_router_w5_gfx1101.hpp\"", "q4_mixers_fn.cu");
    require_contains(q4_mixers, "#include \"../kernels/hip/swift_rdna3_asm_gr_hc_vopd_w5_gfx1101.hpp\"", "q4_mixers_fn.cu");
    require_contains(q4_mixers, "#include \"../kernels/hip/swift_rdna3_asm_kq_vopd_w5_gfx1101.hpp\"", "q4_mixers_fn.cu");
    require_contains(q4_mixers, "#include \"../kernels/hip/swift_rdna3_asm_moe_iq3s_w5_gfx1101.hpp\"", "q4_mixers_fn.cu");
    require_contains(q4_mixers, "#include \"../kernels/hip/swift_w9_split_gate_up_mmvq_gfx1101.hpp\"", "q4_mixers_fn.cu");
    require_contains(q4_mixers, "#include \"../kernels/hip/swift_w10_fused_swiglu_q8_epilogue_gfx1101.hpp\"", "q4_mixers_fn.cu");
    require_contains(q4_mixers, "#include \"../kernels/hip/swift_w11_no_sh_fork_fused_router_gfx1101.hpp\"", "q4_mixers_fn.cu");
    require_contains(q4_mixers, "#include \"../kernels/hip/swift_w11_vec4_moe_combine_gfx1101.hpp\"", "q4_mixers_fn.cu");
    require_absent(q4_mixers, "v_dot4_i32_i8", "q4_mixers_fn.cu");
    require_absent(q4_mixers, "static float* s_scratch", "q4_mixers_fn.cu");

    const std::string q4_tier = read_file_all("engine/src/q4lite/q4_tier.cu");
    require_contains(q4_tier, "#include \"../kernels/hip/rdna3_w10_gpu_flag_sync_sdma_q8_gfx1101.hpp\"", "q4_tier.cu");
    // The removed ring-slot marker was a dead planning probe, not GPU
    // synchronization. Check the actual event-gated staging path instead.
    require_contains(q4_tier, "w10_sdma::kCaptureAllocBytes == 0u", "q4_tier.cu");
    require_contains(q4_tier, "e = cudaEventSynchronize(ev[buf]);", "q4_tier.cu");
    require_contains(q4_tier, "e = cudaMemcpyAsync(sec4_ + pos[k], stage", "q4_tier.cu");
    require_contains(q4_tier, "e = cudaEventRecord(ev[buf], xfer_stream);", "q4_tier.cu");
    require_contains(q4_tier, "if (n_stage_bufs > 1) buf ^= 1;", "q4_tier.cu");
    // A failed event record can leave a transfer in flight without an armed
    // event. Drain the stream before freeing pinned memory on any error.
    require_contains(q4_tier, "e = cudaEventSynchronize(ev[b]);", "q4_tier.cu");
    require_contains(q4_tier, "if (!ok) destroy_xfer();\n        cudaFreeHost(st);", "q4_tier.cu");
    require_absent(q4_tier, "v_dot4_i32_i8", "q4_tier.cu");
    require_absent(q4_tier, "static float* s_scratch", "q4_tier.cu");

    const std::string q4_draft = read_file_all("engine/src/q4lite/q4_draft.cpp");
    require_contains(q4_draft, "#include \"../kernels/hip/swift_kq_t26_head2bit_w4_gfx1101.hpp\"", "q4_draft.cpp");
    // HostDrafter delegates suffix work to the shared matcher; the KQ plan
    // call was a discarded probe, not a real kernel dispatch.
    require_contains(q4_draft, "kq_w4::kRowsPerWarp == 1", "q4_draft.cpp");
    require_contains(q4_draft, "sfx_->propose(max_k", "q4_draft.cpp");
    require_contains(q4_draft, "strata::spec::swift_sam_hybrid_skip_min(is_dflash2)", "q4_draft.cpp");
    require_absent(q4_draft, "v_dot4_i32_i8", "q4_draft.cpp");
    require_absent(q4_draft, "static float* s_scratch", "q4_draft.cpp");
}

}  // namespace

int main() {
    test_q4_model_headers_host();
    test_q4_mixers_headers_host();
    test_q4_tier_and_draft_headers_host();
    test_source_wiring_assertions();
    std::printf("PASS: test_q4lite_model_mixers_wiring_s11p29 (all 17 headers + 4 files verified)\n");
    return 0;
}
