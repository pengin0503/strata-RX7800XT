// Track 7 (S11P28) Verification Test: Prefill Runtime Wiring
// Tests host execution of:
//   - swift_prefill_w3w4_unified_wiring_gfx1101.hpp
//   - swift_w7_prefill_callsite_bridge_gfx1101.hpp
//   - swift_w11_gdn_chunk_wmma_nospill_gfx1101.hpp
// And source-level wiring assertions across:
//   - engine/src/prefill/swift_w7_prefill_callsite_bridge_gfx1101.hpp
//   - engine/src/prefill/prefill.cpp
//   - engine/src/prefill/gdn_chunk.cu

#include "swift_prefill_w3w4_unified_wiring_gfx1101.hpp"
#include "swift_w7_prefill_callsite_bridge_gfx1101.hpp"
#include "swift_w11_gdn_chunk_wmma_nospill_gfx1101.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace {

std::string read_file_text(const char* path) {
    std::ifstream ifs(path);
    assert(ifs.is_open() && "Failed to open file for source-level verification");
    return std::string(std::istreambuf_iterator<char>(ifs),
                       std::istreambuf_iterator<char>());
}

bool contains(const std::string& haystack, const char* needle) {
    return haystack.find(needle) != std::string::npos;
}

}  // namespace

int main() {
    namespace w3w4 = strata::prefill::w3w4_wiring;
    namespace w7   = strata::prefill::w7_bridge;
    namespace w11  = strata::kernels::swift_w11_gdn_chunk_wmma_nospill;

    // ------------------------------------------------------------------------
    // 1. Compile-time & locked RX 7800 XT invariants
    // ------------------------------------------------------------------------
    static_assert(w7::kW7MaxScratchBytes == 0, "W7 SCR must be 0 B");
    static_assert(w7::kW7MaxLdsBytes <= 32768, "W7 LDS must be <= 32 KiB");
    static_assert(w7::kNativeH11pBridgeContractW7.is_valid(), "native_h11p contract invalid");
    static_assert(w7::kGdnKvqBridgeContractW7.is_valid(), "GDN+KVQ contract invalid");
    static_assert(w3w4::kW3W4ArmCount == 3u, "W3/W4 arm count must be 3");
    static_assert(w11::DefaultBudget::is_zero_spill(), "W11 GDN WMMA must be zero-spill");
    static_assert(w11::PaddedLdsTmp<2>::verify_all_columns_bank_conflict_free(),
                  "W11 s_tmp[2][16][17] must be bank-conflict-free");

    // ------------------------------------------------------------------------
    // 2. Host execution: W3/W4 unified wiring + W7 bridge facade
    // ------------------------------------------------------------------------
    const uint32_t mask_w3w4 = w3w4::w3w4_active_mask();
    const uint32_t mask_w7   = w7::w7_w3w4_active_mask();
    assert(mask_w3w4 == mask_w7);
    const std::string summary_w3w4 = w3w4::w3w4_summary();
    const std::string summary_w7   = w7::w7_w3w4_summary();
    assert(summary_w3w4 == summary_w7);
    assert(contains(summary_w7, "prefill_w3w4:"));

    // Ping-pong stage index wraps modulo 4.
    assert(w7::w7_pingpong_stage_idx(0) == 0);
    assert(w7::w7_pingpong_stage_idx(3) == 3);
    assert(w7::w7_pingpong_stage_idx(4) == 0);
    assert(w7::w7_pingpong_stage_idx(7) == 3);

    // Bridge predicates honor kill-switch and shape bounds.
    assert(!w7::w7_should_use_wmma_prefill_w5(16, 16, 16, /*wire_on=*/false));
    assert(!w7::w7_should_use_gdn_chunk64_w6(64, 128, 128, /*wire_on=*/false));
    assert(!w7::w7_should_use_fused_kvq8_w6(8, 128, /*wire_on=*/false));

    // Runtime toggle queries execute cleanly without throwing.
    (void)w7::w7_tail_vec4_active();
    (void)w7::w7_qsa_prompt_attn_w2_active();
    (void)w7::w7_w8_branchless_overfetch_active();
    (void)w11::env_enabled();

    // W4 long-ctx SDMA trim budget & page coalescing dispatch.
    w3w4::longctx_w4::TrimRingConfig cfg{};
    const auto trim_dec = w7::w7_dispatch_evaluate_kvg_trim_budget(cfg);
    (void)trim_dec;

    const std::vector<uint32_t> pages = {10u, 11u, 12u, 13u, 20u, 21u};
    const auto coal = w7::w7_dispatch_coalesce_sdma_page_spans(pages);
    assert(coal.spans.size() == 2u);
    assert(coal.spans[0].start_page == 10u && coal.spans[0].page_count == 4u);
    assert(coal.spans[1].start_page == 20u && coal.spans[1].page_count == 2u);

    // W3 shared epilogue sigmoid dispatch: gated off when wire_on=false, active when forced on.
    const float shared_in[4] = {1.0f, 2.0f, -1.0f, 0.5f};
    const float sg[4]        = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc_out[4]         = {1.0f, 1.0f, 1.0f, 1.0f};
    assert(!w7::w7_dispatch_shared_epilogue_sigmoid_w3(
        shared_in, sg, acc_out, 2, 2, 2, 2, /*wire_on=*/false, /*arm_on=*/true));
    assert(w7::w7_dispatch_shared_epilogue_sigmoid_w3(
        shared_in, sg, acc_out, 2, 2, 2, 2, /*wire_on=*/true, /*arm_on=*/true));
    // sigmoid(0) = 0.5 -> acc_out[i] = 0.5 * shared_in[i]
    assert(std::fabs(acc_out[0] - 0.5f) < 1e-5f);
    assert(std::fabs(acc_out[1] - 1.0f) < 1e-5f);
    assert(std::fabs(acc_out[2] - (-0.5f)) < 1e-5f);
    assert(std::fabs(acc_out[3] - 0.25f) < 1e-5f);

    // W4 GDN chunk prefix scan dispatch (forced on).
    const float g_chunk[4] = {-0.1f, -0.2f, -0.3f, -0.4f};
    float g_cumsum[4]      = {};
    int clamped            = -1;
    assert(w7::w7_dispatch_gdn_chunk_prefix_w4(
        g_chunk, g_cumsum, 4, &clamped, /*wire_on=*/true, /*arm_on=*/true));
    assert(std::fabs(g_cumsum[0] - (-0.1f)) < 1e-5f);
    assert(std::fabs(g_cumsum[3] - (-1.0f)) < 1e-5f);
    assert(clamped == 0);

    // ------------------------------------------------------------------------
    // 3. Source-level wiring assertions
    // ------------------------------------------------------------------------
    const std::string bridge_src = read_file_text(
        "engine/src/prefill/swift_w7_prefill_callsite_bridge_gfx1101.hpp");
    assert(contains(bridge_src, "#include \"swift_prefill_w3w4_unified_wiring_gfx1101.hpp\""));
    assert(contains(bridge_src, "#include \"prefill_tail_fusion_gfx1101.hpp\""));
    assert(contains(bridge_src, "#include \"qsa_prompt_attn_wave2_gfx1101.hpp\""));
    assert(contains(bridge_src, "#include \"rdna3_w8_branchless_overfetch_pipe_gfx1101.hpp\""));
    assert(!contains(bridge_src, "rdna3_gfx1101_common.hpp"));
    assert(!contains(bridge_src, "v_dot4_i32_i8"));
    assert(!contains(bridge_src, "static float* s_scratch"));
    assert(!contains(bridge_src, "hipMalloc("));

    const std::string prefill_src = read_file_text("engine/src/prefill/prefill.cpp");
    assert(contains(prefill_src, "#include \"swift_prefill_w3w4_unified_wiring_gfx1101.hpp\""));
    assert(contains(prefill_src, "#include \"swift_w7_prefill_callsite_bridge_gfx1101.hpp\""));
    assert(contains(prefill_src, "prefill_w3w4_wiring_active_mask"));
    assert(contains(prefill_src, "prefill_eval_longctx_sdma_trim"));
    assert(contains(prefill_src, "prefill_coalesce_sdma_spans"));
    assert(contains(prefill_src, "prefill_dispatch_shared_epilogue_w3"));
    assert(contains(prefill_src, "prefill_dispatch_gdn_chunk64_w6"));
    assert(contains(prefill_src, "prefill_dispatch_fused_kvq8_w6"));
    assert(contains(prefill_src, "prefill_w8_overfetch_active"));
    assert(contains(prefill_src, "prefill_tail_vec4_active"));
    assert(contains(prefill_src, "prefill_qsa_prompt_attn_w2_active"));
    assert(!contains(prefill_src, "v_dot4_i32_i8"));
    assert(!contains(prefill_src, "static float* s_scratch"));

    const std::string gdn_src = read_file_text("engine/src/prefill/gdn_chunk.cu");
    assert(contains(gdn_src, "#if defined(__HIP_PLATFORM_AMD__)"));
    assert(contains(gdn_src, "#include \"swift_prefill_w3w4_unified_wiring_gfx1101.hpp\""));
    assert(contains(gdn_src, "#include \"swift_w7_prefill_callsite_bridge_gfx1101.hpp\""));
    assert(contains(gdn_src, "#include \"kernels/hip/swift_w11_gdn_chunk_wmma_nospill_gfx1101.hpp\""));
    assert(contains(gdn_src, "gdn_w4_kvq_hook"));
    assert(contains(gdn_src, "gdn_w6_chunk64_hook"));
    assert(contains(gdn_src, "gdn_w11_nospill_hook"));
    assert(!contains(gdn_src, "v_dot4_i32_i8"));
    assert(!contains(gdn_src, "static float* s_scratch"));

    std::printf("PASS test_prefill_runtime_wiring_s11p28: %s (SCR=0B, W11_zero_spill=1)\n",
                summary_w7.c_str());
    return 0;
}
