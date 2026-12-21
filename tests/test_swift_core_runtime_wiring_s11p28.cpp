// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// tests/test_swift_core_runtime_wiring_s11p28.cpp
//
// Track 6 verification test:
//   1) Verifies swift_w3_to_w11_master_wiring_gfx1101.hpp compiles cleanly with
//      zero warnings under -std=c++20 -O2 -Wall -Wextra -Werror.
//   2) Verifies all 4 core Swift runtime files (q4_loop.cu, q4_engine.cu,
//      q4_gdn_wmma.cu, q4_main.cpp) include the master wiring header under
//      #if defined(__HIP_PLATFORM_AMD__), wire [swift_master] telemetry hooks
//      strictly to stderr (never stdout), and violate zero RX 7800 XT invariants
//      (no v_dot4_i32_i8, no static float* s_scratch, no hipMalloc in hooks).
//   3) Verifies default-ON / opt-in arm masks and W11 GDN/QSA SCR=0B constants.

#include "engine/src/kernels/hip/swift_w3_to_w11_master_wiring_gfx1101.hpp"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>

namespace {

std::string read_file(const char* path) {
    std::ifstream f(path);
    if (!f) {
        std::fprintf(stderr, "FAIL: cannot open %s\n", path);
        std::exit(1);
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

void check_runtime_file(const char* path, const char* expected_tag) {
    const std::string src = read_file(path);
    assert(src.find("#if defined(__HIP_PLATFORM_AMD__)") != std::string::npos);
    assert(src.find("../kernels/hip/swift_w3_to_w11_master_wiring_gfx1101.hpp") != std::string::npos);
    assert(src.find(expected_tag) != std::string::npos);
    // Invariant checks: never emit v_dot4_i32_i8 or static float* s_scratch
    assert(src.find("v_dot4_i32_i8") == std::string::npos);
    assert(src.find("static float* s_scratch") == std::string::npos);
    // Telemetry must log to stderr only (no stdout printf with [swift_master])
    const std::size_t tag_pos = src.find(expected_tag);
    assert(tag_pos != std::string::npos);
    const std::size_t ctx_start = (tag_pos > 160u) ? (tag_pos - 160u) : 0u;
    const std::string ctx = src.substr(ctx_start, 320u);
    assert(ctx.find("std::fprintf(stderr,") != std::string::npos);
    assert(ctx.find("hipMalloc") == std::string::npos);
}

}  // namespace

int main() {
    namespace M = strata::swift_master;
    namespace SB = strata::swift_bridge;

    // 1. Static invariants for RX 7800 XT / gfx1101
    static_assert(M::kW3W4ArmCount == 5u);
    static_assert(M::kW8W11ArmCount == 18u);
    static_assert(M::kTotalMasterArmCount == 23u);
    static_assert(strata::kernels::swift_w11_fused_gdn_dec_inplace::kScratchBytes == 0u);
    static_assert(strata::kernels::swift_w11_fused_gdn_dec_inplace::kNoCaptureAlloc);
    static_assert(strata::kernels::swift_w11_gdn_chunk_wmma_nospill::kTargetScratchBytes == 0u);
    static_assert(strata::kernels::swift_w11_gdn_chunk_wmma_nospill::kLdsPaddedStride == 17);

    // 2. Verify all 4 core Swift runtime files are wired cleanly
    check_runtime_file("engine/src/q4lite/q4_loop.cu", "[swift_master][q4_loop]");
    check_runtime_file("engine/src/q4lite/q4_engine.cu", "[swift_master][q4_engine]");
    check_runtime_file("engine/src/q4lite/q4_gdn_wmma.cu", "[swift_master][q4_gdn_wmma]");
    check_runtime_file("engine/src/q4lite/q4_main.cpp", "[swift_master][q4_main]");

    // 3. Verify W3-W11 defaults and per-arm override for W11 GDN/QSA hooks
    const M::MasterArmDesc* w34 = M::w3_w4_arm_table();
    for (uint32_t i = 0u; i < M::kW3W4ArmCount; ++i) {
        ::unsetenv(w34[i].env_var);
    }
    M::w4_kq_h2b::reset_swift_kq_t26_head2bit_w4_env_cache_for_test();

    const SB::W8ToW11ArmDesc* w811 = SB::w8_to_w11_arm_table();
    for (uint32_t i = 0u; i < M::kW8W11ArmCount; ++i) {
        ::unsetenv(w811[i].env_var);
    }

    assert(M::w3_w4_active_mask() == 0u);
    assert(M::w8_w11_active_mask() == M::kW8W11AllActiveMask);
    assert(M::master_default_on_w8_w11_all_active());
    assert(M::master_active_count(M::master_active_mask()) == 18u);

    // Confirm W11 GDN/QSA bits are default-ON and individually disable-able
    const uint32_t m_def = M::w8_w11_active_mask();
    assert((m_def & (1u << SB::kW11FusedGdnDecInplace)) != 0u);
    assert((m_def & (1u << SB::kW11GdnChunkWmmaNospill)) != 0u);
    assert((m_def & (1u << SB::kW11DeferredMoeHcQsa)) != 0u);

    ::setenv("STRATA_SWIFT_W11_GDN_CHUNK_WMMA_NOSPILL", "0", 1);
    const uint32_t m_no_nospill = M::w8_w11_active_mask();
    ::unsetenv("STRATA_SWIFT_W11_GDN_CHUNK_WMMA_NOSPILL");
    assert((m_no_nospill & (1u << SB::kW11GdnChunkWmmaNospill)) == 0u);
    assert((m_no_nospill & (1u << SB::kW11FusedGdnDecInplace)) != 0u);

    // Restore clean defaults
    assert(M::w8_w11_active_mask() == M::kW8W11AllActiveMask);

    std::printf("PASS: test_swift_core_runtime_wiring_s11p28 (4/4 core files wired, SCR=0B, 18/18 W8-W11 default-ON)\n");
    return 0;
}
