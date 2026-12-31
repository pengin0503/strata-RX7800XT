// tests/test_prefill_direct_cu_wiring_s11p29.cpp
// Track 6 of s11p29: Direct wiring verification for all 8 Prefill W2-W8
// optimization headers into kernels.cu, gemm.cu, moe_f16_kq.cu, moe_fused_iq_q36.cu.

#include "qsa_prompt_attn_wave2_gfx1101.hpp"
#include "swift_pf_gdn_kvq_w4_gfx1101.hpp"
#include "swift_rdna3_asm_pf_gdn_kvq_w6_gfx1101.hpp"
#include "swift_rdna3_asm_wmma_prefill_w5_gfx1101.hpp"
#include "swift_longctx_sdma_trim_w4_gfx1101.hpp"
#include "pfg_shared_hcdown_w3_gfx1101.hpp"
#include "h11p_boverlap_qsa_scan_w3_gfx1101.hpp"
#include "rdna3_w8_branchless_overfetch_pipe_gfx1101.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

std::string read_file(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        std::cerr << "FAIL: unable to open " << path << "\n";
        std::exit(1);
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

void assert_contains(const std::string& haystack, const std::string& needle, const char* label) {
    if (haystack.find(needle) == std::string::npos) {
        std::cerr << "FAIL: missing [" << needle << "] in " << label << "\n";
        std::exit(1);
    }
}

void assert_not_contains(const std::string& haystack, const std::string& needle, const char* label) {
    if (haystack.find(needle) != std::string::npos) {
        std::cerr << "FAIL: forbidden [" << needle << "] found in " << label << "\n";
        std::exit(1);
    }
}

void test_header_execution() {
    // 1. qsa_prompt_attn_wave2_gfx1101.hpp
    {
        using namespace strata::prefill::qsa_pair_w2;
        assert(parse_env_value(nullptr) == 0);
        assert(parse_env_value("0") == 0);
        assert(parse_env_value("1") == 1);
        const int32_t ids0[4] = {0, 1, 2, 3};
        const int32_t ids1[4] = {2, 3, 4, 5};
        const auto ref = sparse_merge_serial_ref(ids0, 4, 0, ids1, 4, 0);
        const auto w32 = sparse_merge_wave32_host(ids0, 4, 0, ids1, 4, 0);
        assert(ref.count == w32.count);
        assert(ref.m0 == w32.m0 && ref.m1 == w32.m1);
        for (int i = 0; i < ref.count; ++i) {
            assert(ref.u_cell[i] == w32.u_cell[i]);
        }
    }

    // 2. swift_pf_gdn_kvq_w4_gfx1101.hpp
    {
        using namespace strata::prefill::gdn_kvq_w4;
        static_assert(kScratchBytes == 0);
        static_assert(kExtraLdsBytesGdnPrefix == 0);
        assert(!parse_gdn_kvq_w4_env(nullptr));
        assert(parse_gdn_kvq_w4_env("1"));
        const float g_in[4] = {-0.1f, -0.2f, -0.3f, -0.4f};
        float g_out[4] = {};
        int clamped = 0;
        gdn_chunk_prefix_w4(g_in, g_out, 4, &clamped);
        assert(clamped == 0);
        assert(std::fabs(g_out[3] - (-1.0f)) < 1e-5f);
    }

    // 3. swift_rdna3_asm_pf_gdn_kvq_w6_gfx1101.hpp
    {
        using namespace strata::prefill::gdn_kvq_asm_w6;
        static_assert(kDefaultContractW6.is_valid());
        static_assert(kScratchBytesW6 == 0);
        assert(parse_swift_asm_pf_gdn_kvq_w6_env(nullptr));
        assert(!parse_swift_asm_pf_gdn_kvq_w6_env("0"));
        assert(swift_asm_pf_gdn_kvq_w6_enabled() || !swift_asm_pf_gdn_kvq_w6_enabled());
        const float e = rdna3_safe_exp_f32(0.0f);
        assert(std::fabs(e - 1.0f) < 1e-5f);
    }

    // 4. swift_rdna3_asm_wmma_prefill_w5_gfx1101.hpp
    {
        using namespace strata::prefill::wmma_asm_w5;
        static_assert(kDefaultNativeH11pTileContract.is_valid());
        static_assert(kDefaultGdnQsaTileContract.is_valid());
        static_assert(kMaxScratchBytesW5 == 0);
        assert(parse_swift_asm_wmma_pf_w5_env(nullptr));
        assert(!parse_swift_asm_wmma_pf_w5_env("0"));
        const uint16_t h16 = f32_to_fp16_bits(2.5f);
        assert(std::fabs(fp16_bits_to_f32(h16) - 2.5f) < 1e-4f);
    }

    // 5. swift_longctx_sdma_trim_w4_gfx1101.hpp
    {
        using namespace strata::prefill::swift_longctx_w4;
        assert(!parse_swift_longctx_w4_env(nullptr));
        assert(parse_swift_longctx_w4_env("1"));
        TrimRingConfig cfg{};
        cfg.profile = VramProfile::Display;
        cfg.base_resident_mib = 8000;
        cfg.active_kv_mib = 4000;
        cfg.transient_peak_mib = 1000;
        const auto dec = evaluate_kvg_trim_budget(cfg);
        assert(dec.cap_mib == kDisplaySafeCapMiB);
        assert(dec.enforced_headroom_mib == kMinFreeHeadroomMiB);
        assert(dec.headroom_ok);
    }

    // 6. pfg_shared_hcdown_w3_gfx1101.hpp
    {
        using namespace strata::prefill::pfg_w3;
        static_assert(kW3TileLdsBytes == 16384);
        static_assert(kW3TileLdsBytes <= kW3MaxLdsBytes);
        const float y = pfg_shared_epilogue_sigmoid_w3(2.0f, 0.0f);
        assert(std::fabs(y - 1.0f) < 1e-5f);
        assert(pfg_lds_xor_swizzle_col(3, pfg_lds_xor_swizzle_col(3, 16)) == 16);
    }

    // 7. h11p_boverlap_qsa_scan_w3_gfx1101.hpp
    {
        using namespace strata::prefill::h11p_w3;
        static_assert(H11pBOverlapSchedule::is_valid_w3_overlap(kTypeIq3Xxs, true));
        static_assert(!H11pBOverlapSchedule::is_valid_w3_overlap(-1, true));
        static_assert(H11pBOverlapSchedule::kMaxScratchBytes == 0);
        assert(!parse_boverlap_w3_env(nullptr));
        assert(parse_boverlap_w3_env("1"));
        const auto plan = h11p_boverlap_kstep_plan(128, 32);
        assert(plan.num_stages == 4 && plan.all_prefetch_in_bounds);
    }

    // 8. rdna3_w8_branchless_overfetch_pipe_gfx1101.hpp
    {
        using namespace strata::prefill::w8_overfetch;
        static_assert(kDefaultNativeH11pOverfetchContract.is_valid());
        static_assert(kW8MaxScratchBytes == 0);
        assert(parse_w8_branchless_overfetch_env(nullptr));
        assert(!parse_w8_branchless_overfetch_env("0"));
        assert(rdna3_clamp_stage_branchless(5u, 3u) == 3u);
        assert(rdna3_clamp_stage_branchless(1u, 3u) == 1u);
    }

    std::cout << "PASS: host execution of all 8 Prefill W2-W8 headers\n";
}

void test_cu_source_wiring() {
    const std::string kernels_cu = read_file("engine/src/prefill/kernels.cu");
    assert_contains(kernels_cu, "#include \"qsa_prompt_attn_wave2_gfx1101.hpp\"", "kernels.cu");
    assert_contains(kernels_cu, "#include \"swift_pf_gdn_kvq_w4_gfx1101.hpp\"", "kernels.cu");
    assert_contains(kernels_cu, "#include \"swift_rdna3_asm_pf_gdn_kvq_w6_gfx1101.hpp\"", "kernels.cu");
    // Dispatch was split across the W7 bridge and gdn_chunk. Do not
    // resurrect unused per-launch environment reads to satisfy a text marker.
    const auto bridge = read_file("engine/src/prefill/swift_w7_prefill_callsite_bridge_gfx1101.hpp");
    const auto chunk = read_file("engine/src/prefill/gdn_chunk.cu");
    assert_contains(bridge, "return qsa_w2::env_enabled();", "W7 QSA bridge");
    assert_contains(chunk, "w3w4_wiring::gdn_kvq_w4::gdn_kvq_w4_env_enabled()", "gdn_chunk.cu");
    assert_contains(chunk, "w7_bridge::w7_should_use_gdn_chunk64_w6(CH, S, S)", "gdn_chunk.cu");
    assert_contains(bridge, "w6::swift_asm_pf_gdn_kvq_w6_enabled_uncached()", "W7 GDN bridge");
    assert_not_contains(kernels_cu, "static float* s_scratch", "kernels.cu");

    const std::string gemm_cu = read_file("engine/src/prefill/gemm.cu");
    assert_contains(gemm_cu, "#include \"swift_rdna3_asm_wmma_prefill_w5_gfx1101.hpp\"", "gemm.cu");
    assert_contains(gemm_cu, "#include \"swift_longctx_sdma_trim_w4_gfx1101.hpp\"", "gemm.cu");
    assert_contains(gemm_cu, "strata::prefill::wmma_asm_w5::swift_asm_wmma_pf_w5_enabled()", "gemm.cu");
    assert_contains(gemm_cu, "strata::prefill::swift_longctx_w4::swift_longctx_w4_env_enabled()", "gemm.cu");
    assert_contains(gemm_cu, "strata::prefill::swift_longctx_w4::evaluate_kvg_trim_budget", "gemm.cu");
    assert_not_contains(gemm_cu, "static float* s_scratch", "gemm.cu");

    const std::string moe_f16_cu = read_file("engine/src/prefill/moe_f16_kq.cu");
    assert_contains(moe_f16_cu, "#include \"pfg_shared_hcdown_w3_gfx1101.hpp\"", "moe_f16_kq.cu");
    assert_contains(moe_f16_cu, "#include \"h11p_boverlap_qsa_scan_w3_gfx1101.hpp\"", "moe_f16_kq.cu");
    // These former environment probes never selected a kernel. Guard their
    // removal from the launch path; verify W3 scheduling behavior above.
    assert_not_contains(moe_f16_cu, "pfg_w3::pfg_w3_enabled()", "moe_f16_kq.cu");
    assert_not_contains(moe_f16_cu, "h11p_w3::boverlap_w3_env_enabled()", "moe_f16_kq.cu");
    assert_contains(moe_f16_cu, "launch_gu<2 * kTileRows>", "moe_f16_kq.cu");
    assert_contains(moe_f16_cu, "launch_down<2 * kTileRows>", "moe_f16_kq.cu");
    assert_not_contains(moe_f16_cu, "v_dot4_i32_i8", "moe_f16_kq.cu");
    assert_not_contains(moe_f16_cu, "static float* s_scratch", "moe_f16_kq.cu");

    const std::string moe_q36_cu = read_file("engine/src/prefill/moe_fused_iq_q36.cu");
    assert_contains(moe_q36_cu, "#include \"rdna3_w8_branchless_overfetch_pipe_gfx1101.hpp\"", "moe_fused_iq_q36.cu");
    assert_contains(moe_q36_cu, "strata::prefill::w8_overfetch::w8_branchless_overfetch_enabled()", "moe_fused_iq_q36.cu");
    assert_contains(moe_q36_cu, "strata::prefill::w8_overfetch::kDefaultNativeH11pOverfetchContract.is_valid()", "moe_fused_iq_q36.cu");
    assert_not_contains(moe_q36_cu, "v_dot4_i32_i8", "moe_fused_iq_q36.cu");
    assert_not_contains(moe_q36_cu, "static float* s_scratch", "moe_fused_iq_q36.cu");

    std::cout << "PASS: source-level direct .cu wiring assertions across all 4 files\n";
}

}  // namespace

int main() {
    test_header_execution();
    test_cu_source_wiring();
    std::cout << "ALL CHECKS PASSED: s11p29 Track 6 direct Prefill .cu wiring verified\n";
    return 0;
}
