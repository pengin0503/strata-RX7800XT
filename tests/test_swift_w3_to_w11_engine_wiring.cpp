// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// tests/test_swift_w3_to_w11_engine_wiring.cpp
//
// Host verification test for Track 5:
//   Verifies all 6 Swift headers (W3/W4 + W8-W11 unified bridge, 23 total arms)
//   compile together in a single translation unit with zero symbol collisions,
//   zero warnings under -Wall -Wextra -Werror, and expected default flag states:
//     - W3/W4 (5 arms): opt-in default=0 when env vars are unset.
//     - W8-W11 (18 arms): default-ON (all 18 active, mask 0x3FFFF) when unset.
//
// Build & run:
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -I. tests/test_swift_w3_to_w11_engine_wiring.cpp -o /tmp/test_swift_w3_to_w11_engine_wiring && /tmp/test_swift_w3_to_w11_engine_wiring

#include "engine/src/kernels/hip/swift_w3_to_w11_master_wiring_gfx1101.hpp"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <string>

int main() {
    namespace M = strata::swift_master;

    static_assert(M::kW3W4ArmCount == 5u);
    static_assert(M::kW8W11ArmCount == 18u);
    static_assert(M::kTotalMasterArmCount == 23u);
    static_assert(M::kW3W4AllMask == 0x1Fu);
    static_assert(M::kW8W11AllActiveMask == 0x3FFFFu);
    static_assert(M::kAllMasterMask == 0x7FFFFFu);

    // Ensure all W3/W4 env vars are unset so we test true defaults.
    const M::MasterArmDesc* w34 = M::w3_w4_arm_table();
    for (uint32_t i = 0u; i < M::kW3W4ArmCount; ++i) {
        assert(w34[i].name != nullptr);
        assert(w34[i].env_var != nullptr);
        assert(w34[i].is_enabled != nullptr);
        unsetenv(w34[i].env_var);
    }
    M::w4_kq_h2b::reset_swift_kq_t26_head2bit_w4_env_cache_for_test();

    // Ensure all W8-W11 env vars are unset so default-ON behavior is verified.
    const strata::swift_bridge::W8ToW11ArmDesc* w811 = strata::swift_bridge::w8_to_w11_arm_table();
    for (uint32_t i = 0u; i < M::kW8W11ArmCount; ++i) {
        assert(w811[i].name != nullptr);
        assert(w811[i].env_var != nullptr);
        assert(w811[i].is_enabled != nullptr);
        unsetenv(w811[i].env_var);
    }

    // 1. Default state: W3/W4 opt-in (0/5), W8-W11 default-ON (18/18).
    const uint32_t m_w34_default  = M::w3_w4_active_mask();
    const uint32_t m_w811_default = M::w8_w11_active_mask();
    const uint32_t m_all_default  = M::master_active_mask();

    assert(m_w34_default == 0u);
    assert(m_w811_default == M::kW8W11AllActiveMask);
    assert(M::master_default_on_w8_w11_all_active());
    assert(M::master_active_count(m_w811_default) == 18u);
    assert(M::master_active_count(m_all_default) == 18u);
    assert(m_all_default == (M::kW8W11AllActiveMask << M::kW3W4ArmCount));

    // 2. Enabling all W3/W4 env vars activates all 23/23 master arms.
    for (uint32_t i = 0u; i < M::kW3W4ArmCount; ++i) {
        setenv(w34[i].env_var, "1", 1);
    }
    M::w4_kq_h2b::reset_swift_kq_t26_head2bit_w4_env_cache_for_test();

    const uint32_t m_w34_on = M::w3_w4_active_mask();
    const uint32_t m_all_on = M::master_active_mask();
    assert(m_w34_on == M::kW3W4AllMask);
    assert(m_all_on == M::kAllMasterMask);
    assert(M::master_active_count(m_all_on) == 23u);

    // 3. Summary formatting sanity check.
    const std::string summary = M::master_summary();
    assert(summary.find("swift_w3_to_w11_master active=23/23") != std::string::npos);
    assert(summary.find("swift_w8_to_w11_unified_bridge active=18/18") != std::string::npos);

    // 4. Lightweight symbol smoke check across all 6 headers in the single TU.
    assert(M::w3_router::meets_60cu_wave_occupancy(256));
    assert(M::w3_moe::kQ81BlockBytes == 36u);
    const auto spec = M::w4_graph::Gfx1101KernelSpec{
        "smoke", 256u, 96u, 0u, 0u, 8u, 4u, 2u, 4u
    };
    assert(M::w4_graph::Gfx1101KernelContract::is_valid(spec));
    assert(M::w4_kq_h2b::plan_kq_t26(M::w4_kq_h2b::kTypeQ4K, 256, 256, 4).valid);
    assert(M::w4_moe_q81::plan_fused_tile_ring(8, 2048, 256).eligible);

    // Restore clean unset state.
    for (uint32_t i = 0u; i < M::kW3W4ArmCount; ++i) {
        unsetenv(w34[i].env_var);
    }
    M::w4_kq_h2b::reset_swift_kq_t26_head2bit_w4_env_cache_for_test();

    std::printf("PASS: test_swift_w3_to_w11_engine_wiring (%s)\n", summary.c_str());
    return 0;
}
