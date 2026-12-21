#pragma once

// ============================================================================
// Swift Wave 8–11 Unified Bridge Header (gfx1101 / RDNA3)
//
// Aggregates all 18 active Wave 8–11 Swift & shared RDNA3 headers from:
//   - engine/src/kernels/hip/ (17 headers)
//   - engine/src/prefill/     (1 header)
//
// Exposes a single collision-free runtime query interface under
// `strata::swift_bridge`:
//   - `kW8ToW11ArmCount`        : constexpr 18
//   - `kW8ToW11AllActiveMask`   : constexpr (1u << 18) - 1 (0x3FFFFu)
//   - `w8_to_w11_active_mask()` : uint32_t bitmask of currently enabled arms
//   - `w8_to_w11_summary()`     : human-readable status summary string
//
// All 18 arms are default-ON (`= 1`) when their respective STRATA_* env var
// is unset or empty; setting an individual env var to "0" disables that arm.
// ============================================================================

#include <cstdint>
#include <string>

// --- Wave 8 (4 headers) ---
#include "rdna3_w8_mmq_q8_repack_gfx1101.hpp"
#include "rdna3_w8_mul24_kquant_wmma_gfx1101.hpp"
#include "swift_w8_strided_gate_conv512_gfx1101.hpp"
#include "../../prefill/rdna3_w8_branchless_overfetch_pipe_gfx1101.hpp"

// --- Wave 9 (3 headers) ---
#include "rdna3_w9_gelu_erfc_tail_fastmod_gfx1101.hpp"
#include "rdna3_w9_mmq_j32_nospill_gfx1101.hpp"
#include "swift_w9_split_gate_up_mmvq_gfx1101.hpp"

// --- Wave 10 (5 headers) ---
#include "rdna3_w10_deterministic_smoothk_chunk_gfx1101.hpp"
#include "rdna3_w10_gpu_flag_sync_sdma_q8_gfx1101.hpp"
#include "rdna3_w10_lazy_exp_base_attn_gfx1101.hpp"
#include "rdna3_w10_zero_repack_wmma_d128_d256_gfx1101.hpp"
#include "swift_w10_fused_swiglu_q8_epilogue_gfx1101.hpp"

// --- Wave 11 (6 headers) ---
#include "rdna3_w11_lds_only_barrier_shuf_t_gfx1101.hpp"
#include "swift_w11_deferred_moe_hc_qsa_gfx1101.hpp"
#include "swift_w11_fused_gdn_dec_inplace_gfx1101.hpp"
#include "swift_w11_gdn_chunk_wmma_nospill_gfx1101.hpp"
#include "swift_w11_no_sh_fork_fused_router_gfx1101.hpp"
#include "swift_w11_vec4_moe_combine_gfx1101.hpp"

namespace strata::swift_bridge {

enum W8ToW11ArmBit : uint32_t {
    kW8MmqQ8Repack             = 0,
    kW8Mul24KquantWmma         = 1,
    kW8StridedGateConv512      = 2,
    kW8BranchlessOverfetch     = 3,
    kW9GeluErfcFastmod         = 4,
    kW9MmqJ32Nospill           = 5,
    kW9SplitGateUpMmvq         = 6,
    kW10DeterministicSmoothk   = 7,
    kW10GpuFlagSyncSdmaQ8      = 8,
    kW10LazyExpBaseAttn        = 9,
    kW10ZeroRepackWmmaD128D256 = 10,
    kW10FusedSwigluQ8Epilogue  = 11,
    kW11LdsOnlyBarrierShufT    = 12,
    kW11DeferredMoeHcQsa       = 13,
    kW11FusedGdnDecInplace     = 14,
    kW11GdnChunkWmmaNospill    = 15,
    kW11NoShForkFusedRouter    = 16,
    kW11Vec4MoeCombine         = 17,
};

inline constexpr uint32_t kW8ToW11ArmCount = 18u;
inline constexpr uint32_t kW8ToW11AllActiveMask = (1u << kW8ToW11ArmCount) - 1u;

struct W8ToW11ArmDesc {
    uint32_t bit;
    const char* name;
    const char* env_var;
    bool (*is_enabled)() noexcept;
};

inline const W8ToW11ArmDesc* w8_to_w11_arm_table() noexcept {
    static constexpr W8ToW11ArmDesc kTable[kW8ToW11ArmCount] = {
        {kW8MmqQ8Repack,             "rdna3_w8_mmq_q8_repack",                "STRATA_W8_MMQ_Q8_REPACK",              &strata::kernels::rdna3_w8_mmq_q8_repack::env_enabled},
        {kW8Mul24KquantWmma,         "rdna3_w8_mul24_kquant_wmma",            "STRATA_W8_MUL24_KQUANT_WMMA",          &strata::kernels::w8_mul24_kquant_wmma::env_enabled},
        {kW8StridedGateConv512,      "swift_w8_strided_gate_conv512",         "STRATA_SWIFT_W8_STRIDED_GATE_CONV512", &strata::kernels::swift_w8_strided_gate_conv512::env_enabled},
        {kW8BranchlessOverfetch,     "rdna3_w8_branchless_overfetch_pipe",    "STRATA_W8_BRANCHLESS_OVERFETCH",       &strata::prefill::w8_overfetch::w8_branchless_overfetch_enabled},
        {kW9GeluErfcFastmod,         "rdna3_w9_gelu_erfc_tail_fastmod",       "STRATA_W9_GELU_ERFC_FASTMOD",          &strata::kernels::w9_gelu_erfc_fastmod::env_enabled},
        {kW9MmqJ32Nospill,           "rdna3_w9_mmq_j32_nospill",              "STRATA_W9_MMQ_J32_NOSPILL",            &strata::kernels::rdna3_w9_mmq_j32_nospill::env_enabled},
        {kW9SplitGateUpMmvq,         "swift_w9_split_gate_up_mmvq",           "STRATA_SWIFT_W9_SPLIT_GATE_UP_MMVQ",   &strata::kernels::swift_w9_split_gate_up_mmvq::env_enabled},
        {kW10DeterministicSmoothk,   "rdna3_w10_deterministic_smoothk_chunk", "STRATA_W10_DETERMINISTIC_SMOOTHK",     &strata::kernels::w10_deterministic_smoothk_chunk::env_enabled},
        {kW10GpuFlagSyncSdmaQ8,      "rdna3_w10_gpu_flag_sync_sdma_q8",       "STRATA_W10_GPU_FLAG_SYNC_SDMA_Q8",     &strata::kernels::w10_gpu_flag_sync_sdma_q8::env_enabled},
        {kW10LazyExpBaseAttn,        "rdna3_w10_lazy_exp_base_attn",          "STRATA_W10_LAZY_EXP_BASE_ATTN",        &strata::kernels::w10_lazy_exp_base_attn::env_enabled},
        {kW10ZeroRepackWmmaD128D256, "rdna3_w10_zero_repack_wmma_d128_d256",  "STRATA_W10_ZERO_REPACK_WMMA_D128_256", &strata::kernels::rdna3_w10_zero_repack_wmma::env_enabled},
        {kW10FusedSwigluQ8Epilogue,  "swift_w10_fused_swiglu_q8_epilogue",    "STRATA_SWIFT_W10_FUSED_SWIGLU_Q8",     &strata::kernels::swift_w10_fused_swiglu_q8::env_enabled},
        {kW11LdsOnlyBarrierShufT,    "rdna3_w11_lds_only_barrier_shuf_t",     "STRATA_W11_LDS_ONLY_BARRIER_SHUF_T",   &strata::kernels::w11_lds_only_barrier_shuf_t::env_enabled},
        {kW11DeferredMoeHcQsa,       "swift_w11_deferred_moe_hc_qsa",         "STRATA_SWIFT_W11_DEFERRED_MOE_HC_QSA", &strata::kernels::swift_w11_deferred_moe_hc_qsa::env_enabled},
        {kW11FusedGdnDecInplace,     "swift_w11_fused_gdn_dec_inplace",       "STRATA_SWIFT_W11_FUSED_GDN_DEC_INPLACE", &strata::kernels::swift_w11_fused_gdn_dec_inplace::env_enabled},
        {kW11GdnChunkWmmaNospill,    "swift_w11_gdn_chunk_wmma_nospill",      "STRATA_SWIFT_W11_GDN_CHUNK_WMMA_NOSPILL", &strata::kernels::swift_w11_gdn_chunk_wmma_nospill::env_enabled},
        {kW11NoShForkFusedRouter,    "swift_w11_no_sh_fork_fused_router",     "STRATA_SWIFT_W11_NO_SH_FORK_FUSED_ROUTER", &strata::kernels::swift_w11_no_sh_fork_fused_router::env_enabled},
        {kW11Vec4MoeCombine,         "swift_w11_vec4_moe_combine",            "STRATA_SWIFT_W11_VEC4_MOE_COMBINE",    &strata::kernels::swift_w11_vec4_moe_combine::env_enabled},
    };
    return kTable;
}

inline uint32_t w8_to_w11_active_mask() noexcept {
    const W8ToW11ArmDesc* table = w8_to_w11_arm_table();
    uint32_t mask = 0u;
    for (uint32_t i = 0; i < kW8ToW11ArmCount; ++i) {
        if (table[i].is_enabled()) {
            mask |= (1u << table[i].bit);
        }
    }
    return mask;
}

inline uint32_t w8_to_w11_active_count(uint32_t mask) noexcept {
    uint32_t count = 0u;
    while (mask != 0u) {
        count += (mask & 1u);
        mask >>= 1u;
    }
    return count;
}

inline std::string w8_to_w11_summary() {
    const W8ToW11ArmDesc* table = w8_to_w11_arm_table();
    const uint32_t mask = w8_to_w11_active_mask();
    const uint32_t active = w8_to_w11_active_count(mask);

    std::string out = "swift_w8_to_w11_unified_bridge active=";
    out += std::to_string(active);
    out += "/";
    out += std::to_string(kW8ToW11ArmCount);
    out += " mask=0x";
    static constexpr char kHex[] = "0123456789ABCDEF";
    for (int shift = 16; shift >= 0; shift -= 4) {
        out.push_back(kHex[(mask >> shift) & 0xFu]);
    }
    out += " [";
    for (uint32_t i = 0; i < kW8ToW11ArmCount; ++i) {
        if (i != 0u) {
            out += ", ";
        }
        out += table[i].name;
        out += ((mask & (1u << table[i].bit)) != 0u) ? "=1" : "=0";
    }
    out += "]";
    return out;
}

}  // namespace strata::swift_bridge
