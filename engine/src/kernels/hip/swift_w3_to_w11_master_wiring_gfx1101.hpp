// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// engine/src/kernels/hip/swift_w3_to_w11_master_wiring_gfx1101.hpp
//
// Track 5 — Master Wiring Header for Swift W3/W4 + W8–W11 Unified Bridge
// (RX 7800 XT / gfx1101 / Wave32).
//
// Aggregates all 6 previously test-only Swift headers into a single
// collision-free master dispatch/status interface under `strata::swift_master`:
//   - W3 (2 headers, opt-in default=0):
//       1) swift_bf16_router_w3_gfx1101.hpp       (STRATA_SWIFT_BF16_ROUTER_W3)
//       2) swift_moe_decode_w3_gfx1101.hpp        (STRATA_SWIFT_MOE_DEC_W3)
//   - W4 (3 headers, opt-in default=0):
//       3) swift_hipgraph_contract_w4_gfx1101.hpp (STRATA_SWIFT_GRAPH_GUARD_W4)
//       4) swift_kq_t26_head2bit_w4_gfx1101.hpp   (STRATA_SWIFT_KQ_T26_HEAD2BIT_W4)
//       5) swift_moe_q81_parity_w4_gfx1101.hpp    (STRATA_SWIFT_MOE_Q81_PARITY_W4)
//   - W8–W11 Unified Bridge (18 arms, default-ON = 1):
//       6) swift_w8_to_w11_unified_bridge_gfx1101.hpp
//
// Zero runtime overhead when included; zero hipMalloc, zero static scratch.
#pragma once

#include <cstdint>
#include <string>

// --- Swift Wave 3 (opt-in default=0) ---
#include "swift_bf16_router_w3_gfx1101.hpp"
#include "swift_moe_decode_w3_gfx1101.hpp"

// --- Swift Wave 4 (opt-in default=0) ---
#include "swift_hipgraph_contract_w4_gfx1101.hpp"
#include "swift_kq_t26_head2bit_w4_gfx1101.hpp"
#include "swift_moe_q81_parity_w4_gfx1101.hpp"

// --- Swift Wave 8–11 Unified Bridge (18 arms, default-ON=1) ---
#include "swift_w8_to_w11_unified_bridge_gfx1101.hpp"

namespace strata::swift_master {

namespace w3_router   = strata::kernels::swift_w3;
namespace w3_moe      = strata::kernels::swift_moe_w3;
namespace w4_graph    = strata::kernels::swift_hipgraph_w4;
namespace w4_kq_h2b   = strata::kernels::swift_kq_t26_head2bit_w4;
namespace w4_moe_q81  = strata::kernels::swift_moe_q81_w4;
namespace w8_w11      = strata::swift_bridge;

enum W3ToW4ArmBit : uint32_t {
    kW3Bf16Router       = 0u,
    kW3MoeDecode        = 1u,
    kW4HipGraphContract = 2u,
    kW4KqT26Head2Bit    = 3u,
    kW4MoeQ81Parity     = 4u,
};

inline constexpr uint32_t kW3W4ArmCount        = 5u;
inline constexpr uint32_t kW8W11ArmCount       = w8_w11::kW8ToW11ArmCount; // 18u
inline constexpr uint32_t kTotalMasterArmCount = kW3W4ArmCount + kW8W11ArmCount; // 23u

inline constexpr uint32_t kW3W4AllMask         = (1u << kW3W4ArmCount) - 1u;        // 0x00001Fu
inline constexpr uint32_t kW8W11AllActiveMask  = w8_w11::kW8ToW11AllActiveMask;     // 0x03FFFFu
inline constexpr uint32_t kAllMasterMask       = (1u << kTotalMasterArmCount) - 1u; // 0x7FFFFFu

static_assert(kW8W11ArmCount == 18u, "Expected 18 W8-W11 arms in unified bridge");
static_assert(kTotalMasterArmCount == 23u, "Expected 23 total master arms (5 W3/W4 + 18 W8-W11)");
static_assert(kW8W11AllActiveMask == 0x3FFFFu, "Unexpected W8-W11 all-active mask");
static_assert(kAllMasterMask == 0x7FFFFFu, "Unexpected master mask");

struct MasterArmDesc {
    uint32_t    bit;
    const char* name;
    const char* env_var;
    bool        default_on;
    bool        (*is_enabled)() noexcept;
};

[[nodiscard]] inline const MasterArmDesc* w3_w4_arm_table() noexcept {
    static constexpr MasterArmDesc kTable[kW3W4ArmCount] = {
        {kW3Bf16Router,       "swift_bf16_router_w3",       "STRATA_SWIFT_BF16_ROUTER_W3",     false, &w3_router::swift_bf16_router_w3_enabled},
        {kW3MoeDecode,        "swift_moe_decode_w3",        "STRATA_SWIFT_MOE_DEC_W3",         false, &w3_moe::swift_moe_dec_w3_enabled},
        {kW4HipGraphContract, "swift_hipgraph_contract_w4", "STRATA_SWIFT_GRAPH_GUARD_W4",     false, &w4_graph::swift_graph_guard_w4_enabled},
        {kW4KqT26Head2Bit,    "swift_kq_t26_head2bit_w4",   "STRATA_SWIFT_KQ_T26_HEAD2BIT_W4", false, &w4_kq_h2b::swift_kq_t26_head2bit_w4_enabled},
        {kW4MoeQ81Parity,     "swift_moe_q81_parity_w4",    "STRATA_SWIFT_MOE_Q81_PARITY_W4",  false, &w4_moe_q81::swift_moe_q81_parity_w4_enabled},
    };
    return kTable;
}

[[nodiscard]] inline uint32_t w3_w4_active_mask() noexcept {
    const MasterArmDesc* table = w3_w4_arm_table();
    uint32_t mask = 0u;
    for (uint32_t i = 0u; i < kW3W4ArmCount; ++i) {
        if (table[i].is_enabled()) {
            mask |= (1u << table[i].bit);
        }
    }
    return mask;
}

[[nodiscard]] inline uint32_t w8_w11_active_mask() noexcept {
    return w8_w11::w8_to_w11_active_mask();
}

[[nodiscard]] inline uint32_t master_active_mask() noexcept {
    return w3_w4_active_mask() | (w8_w11_active_mask() << kW3W4ArmCount);
}

[[nodiscard]] inline uint32_t master_active_count(uint32_t mask) noexcept {
    uint32_t count = 0u;
    while (mask != 0u) {
        count += (mask & 1u);
        mask >>= 1u;
    }
    return count;
}

[[nodiscard]] inline bool master_default_on_w8_w11_all_active() noexcept {
    return w8_w11_active_mask() == kW8W11AllActiveMask;
}

[[nodiscard]] inline std::string master_summary() {
    const MasterArmDesc* table = w3_w4_arm_table();
    const uint32_t m_w34  = w3_w4_active_mask();
    const uint32_t m_w811 = w8_w11_active_mask();
    const uint32_t m_all  = m_w34 | (m_w811 << kW3W4ArmCount);

    std::string out = "swift_w3_to_w11_master active=";
    out += std::to_string(master_active_count(m_all));
    out += "/";
    out += std::to_string(kTotalMasterArmCount);
    out += " w3_w4=[";
    for (uint32_t i = 0u; i < kW3W4ArmCount; ++i) {
        if (i != 0u) {
            out += ", ";
        }
        out += table[i].name;
        out += ((m_w34 & (1u << table[i].bit)) != 0u) ? "=1" : "=0";
    }
    out += "] ";
    out += w8_w11::w8_to_w11_summary();
    return out;
}

}  // namespace strata::swift_master
