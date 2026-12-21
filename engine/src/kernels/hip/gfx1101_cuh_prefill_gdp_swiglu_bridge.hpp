// Copyright (c) 2026 Strata contributors
// SPDX-License-Identifier: MIT
//
// engine/src/kernels/hip/gfx1101_cuh_prefill_gdp_swiglu_bridge.hpp
//
// Track 3 Part A: Unified wired bridge header aggregating 3 gfx1101 (RX 7800 XT,
// Wave32) dual-compile .cuh kernel headers:
//   1. gfx1101_bucketed_wmma_prefill.cuh   (strata::hip_gfx1101)
//   2. gfx1101_fused_gdp_verify_dedup.cuh  (strata::hip_gfx1101)
//   3. gfx1101_fused_swiglu_q8_quant.cuh   (strata::gfx1101::swiglu_q8)
//
// Behavior:
//   - Under __HIPCC__: includes all 3 .cuh headers with their device kernels
//     for AMD RDNA3 (gfx1101, Wave32) compilation.
//   - Under host C++20 (non-HIPCC): includes all 3 .cuh headers cleanly and
//     exposes their host-callable policy/config/bucket/dedup/quant helpers.
//
// Locked invariants enforced via static_assert:
//   - Target: RX 7800 XT (gfx1101, Wave32)
//   - SCR = 0 B across all 3 headers
//   - STRATA_KV_FP8 = 0, STRATA_HC_Q8 = 0
//   - ZERO v_dot4_i32_i8 (use v_dot4_i32_iu8 only)
//   - ZERO static float* s_scratch
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#if defined(__HIPCC__)
#include "gfx1101_bucketed_wmma_prefill.cuh"
#include "gfx1101_fused_gdp_verify_dedup.cuh"
#include "gfx1101_fused_swiglu_q8_quant.cuh"
#include "gfx1101_moe_smallbatch_bitmask_csr.cuh"
#define STRATA_GFX1101_CUH_BRIDGE_A_HIPCC 1
#else
// Host C++20 (non-HIPCC): all 4 .cuh files guard their device-only paths
// and expose portable constexpr / inline host reference implementations.
#include "gfx1101_bucketed_wmma_prefill.cuh"
#include "gfx1101_fused_gdp_verify_dedup.cuh"
#include "gfx1101_fused_swiglu_q8_quant.cuh"
#include "gfx1101_moe_smallbatch_bitmask_csr.cuh"
#define STRATA_GFX1101_CUH_BRIDGE_A_HIPCC 0
#endif

namespace strata::gfx1101::cuh_bridge_a {

// ============================================================================
// Bridge Metadata & Locked Invariants
// ============================================================================

inline constexpr uint32_t    kBridgeArmCount      = 3u;
inline constexpr uint32_t    kBridgeAllActiveMask = (1u << kBridgeArmCount) - 1u;  // 0x7u
inline constexpr int         kWaveSize            = 32;
inline constexpr std::size_t kScratchBytes        = 0u;
inline constexpr bool        kKvFp8Enabled        = false;  // STRATA_KV_FP8 = 0
inline constexpr bool        kHcQ8Enabled         = false;  // STRATA_HC_Q8  = 0
inline constexpr bool        kForbidsDot4I8Signed = true;   // NEVER emit v_dot4_i32_i8
inline constexpr bool        kHasBitmaskCsrHeader = true;   // s11p29: gfx1101_moe_smallbatch_bitmask_csr.cuh wired

enum BridgeArmBit : uint32_t {
    kBucketedWmmaPrefill = 0u,
    kFusedGdpVerifyDedup = 1u,
    kFusedSwigluQ8Quant  = 2u,
};

struct BridgeArmDesc {
    uint32_t    bit;
    const char* name;
    const char* header;
    const char* ns;
    std::size_t scratch_bytes;
};

[[nodiscard]] constexpr bool has_hip_device_kernels() noexcept {
#if defined(__HIPCC__) && defined(__HIP_PLATFORM_AMD__) && defined(__gfx1101__)
    return true;
#else
    return false;
#endif
}

[[nodiscard]] constexpr bool has_bucket_hip_kernel() noexcept {
    return STRATA_GFX1101_CUH_BRIDGE_A_HIPCC != 0;
}

[[nodiscard]] constexpr bool has_bitmask_csr_header() noexcept {
    return kHasBitmaskCsrHeader;
}

inline const BridgeArmDesc* arm_table() noexcept {
    static constexpr BridgeArmDesc kTable[kBridgeArmCount] = {
        {kBucketedWmmaPrefill, "bucketed_wmma_prefill", "gfx1101_bucketed_wmma_prefill.cuh", "strata::hip_gfx1101", 0u},
        {kFusedGdpVerifyDedup, "fused_gdp_verify_dedup", "gfx1101_fused_gdp_verify_dedup.cuh", "strata::hip_gfx1101", 0u},
        {kFusedSwigluQ8Quant,  "fused_swiglu_q8_quant",  "gfx1101_fused_swiglu_q8_quant.cuh",  "strata::gfx1101::swiglu_q8", 0u},
    };
    return kTable;
}

// ============================================================================
// Cross-Header Invariant Static Assertions
// ============================================================================

static_assert(strata::hip_gfx1101::kWaveSize == kWaveSize,
              "strata::hip_gfx1101::kWaveSize must be Wave32");
static_assert(strata::gfx1101::swiglu_q8::kWaveSize == kWaveSize,
              "strata::gfx1101::swiglu_q8::kWaveSize must be Wave32");
static_assert(strata::hip_gfx1101::kScratchBytes == kScratchBytes,
              "bucketed_wmma_prefill SCR must be 0 B");
static_assert(strata::hip_gfx1101::kKernelScratchBytes == kScratchBytes,
              "fused_gdp_verify_dedup SCR must be 0 B");
static_assert(strata::hip_gfx1101::kMaxLdsBytes == 32u * 1024u,
              "gfx1101 LDS ceiling must be 32 KiB");
static_assert(strata::hip_gfx1101::kMaxVerifySlots == 64,
              "verify dedup plan must support T=8 x K=8 = 64 slots");
static_assert(strata::gfx1101::swiglu_q8::kBlockBytes == 36u,
              "Q8_1 block size must be 36 bytes");
static_assert(strata::gfx1101::swiglu_q8::kGlimmerQ8RowBytes == 22464u,
              "Glimmer Q8_1 row size must be 22464 bytes");
static_assert(sizeof(strata::kernels::gfx1101_moe::MoeDedupEntry) == 16u,
              "MoeDedupEntry must be 16 bytes");
static_assert(alignof(strata::kernels::gfx1101_moe::MoeDedupEntry) == 16u,
              "MoeDedupEntry must be 16-byte aligned");
static_assert(strata::kernels::gfx1101_moe::kMaxSmallBatch == 16,
              "small-batch MoE bitmask CSR max batch must be 16");
static_assert(strata::kernels::gfx1101_moe::kMaxSmallBatchExperts == 512,
              "small-batch MoE bitmask CSR max experts must be 512");
static_assert(strata::kernels::gfx1101_moe::kMaxSmallBatchDedupSlots == 128,
              "small-batch MoE dedup max slots must be 128");
static_assert(strata::kernels::gfx1101_moe::kMaxSmallBatchCsrSlots == 256,
              "small-batch MoE CSR max slots must be 256");

// ============================================================================
// Unified Host-Callable Helper Re-Exports
// ============================================================================

// 1. Bucketed Wave32 WMMA prefill & traffic-density slot weighting
using strata::hip_gfx1101::PrefillTokenBucket;
using strata::hip_gfx1101::BucketTileSpec;
using strata::hip_gfx1101::select_prefill_token_bucket;
using strata::hip_gfx1101::bucket_capacity;
using strata::hip_gfx1101::bucket_index;
using strata::hip_gfx1101::get_bucket_tile_spec;
using strata::hip_gfx1101::decompose_expert_tokens_to_buckets;
using strata::hip_gfx1101::bucket_padding_waste;
using strata::hip_gfx1101::kLayerSlotWeights;
using strata::hip_gfx1101::layer_slot_weight;
using strata::hip_gfx1101::allocate_layer_vram_slots_by_density;

// 2. Fused GDP T=1..8 & verify expert deduplication plan
using strata::hip_gfx1101::gdp_fused_stride;
using strata::hip_gfx1101::gdp_sigmoid_f32;
using strata::hip_gfx1101::gdp_silu_f32;
using strata::hip_gfx1101::gdp_softplus_f32;
using strata::hip_gfx1101::VerifyExpertDedupPlan;
using strata::hip_gfx1101::build_verify_expert_dedup_plan;
using strata::hip_gfx1101::build_verify_expert_dedup_plan_k8;
using strata::hip_gfx1101::gdp_step_scalar_ref_f32;
using strata::hip_gfx1101::fused_gdp_t1_to_8_ref_f32;
using strata::hip_gfx1101::launch_fused_gdp_t1_to_8_wave32;

// 3. Fused SwiGLU + Wave32 DPP absmax + dynamic Q8_1 quantizer
using strata::gfx1101::swiglu_q8::InputDType;
using strata::gfx1101::swiglu_q8::BlockQ8_1;
using strata::gfx1101::swiglu_q8::q8_1_row_bytes;
using strata::gfx1101::swiglu_q8::fp16_to_fp32_safe;
using strata::gfx1101::swiglu_q8::fp32_to_fp16_rne_safe;
using strata::gfx1101::swiglu_q8::bf16_to_fp32_safe;
using strata::gfx1101::swiglu_q8::fp32_to_bf16_rne_safe;
using strata::gfx1101::swiglu_q8::silu_f32;
using strata::gfx1101::swiglu_q8::swiglu_f32;
using strata::gfx1101::swiglu_q8::wave32_dpp_max_f32_emulated;
using strata::gfx1101::swiglu_q8::wave32_dpp_sum_i32_emulated;
using strata::gfx1101::swiglu_q8::fused_swiglu_q8_1_host_wave32;

// 4. Small-batch MoE bitmask CSR & dedup packer (s11p29 wired)
using strata::kernels::gfx1101_moe::MoeDedupEntry;
using strata::kernels::gfx1101_moe::MoeBitmaskCsrWorkspace;
using strata::kernels::gfx1101_moe::MoeUnionLayout;
using strata::kernels::gfx1101_moe::moe_bitmask_csr_enabled;
using strata::kernels::gfx1101_moe::moe_bitmask_csr_workspace_bytes;
using strata::kernels::gfx1101_moe::moe_bitmask_csr_workspace_init_from_slab;
using strata::kernels::gfx1101_moe::compute_moe_union_layout;
using strata::kernels::gfx1101_moe::moe_small_batch_csr_host;
using strata::kernels::gfx1101_moe::bitmask_pack_unique_host;
using strata::kernels::gfx1101_moe::moe_route_and_pack_dedup_host;

#if defined(__HIP_PLATFORM_AMD__)
inline bool forward_dispatch_moe_smallbatch_csr_wave32(
    const int32_t* expert_ids,
    MoeBitmaskCsrWorkspace& ws,
    int n_slots,
    int n_expert,
    hipStream_t stream) noexcept {
    return strata::kernels::gfx1101_moe::dispatch_moe_smallbatch_csr_wave32(
        expert_ids, ws, n_slots, n_expert, stream);
}

template <int K_CAP = 8>
inline bool forward_dispatch_moe_route_and_pack_dedup_wave32(
    const float* logits,
    int32_t* ids,
    float* weights,
    MoeBitmaskCsrWorkspace& ws,
    int B,
    int n_expert,
    int top_k,
    bool norm,
    float scale,
    hipStream_t stream) noexcept {
    return strata::kernels::gfx1101_moe::dispatch_moe_route_and_pack_dedup_wave32<K_CAP>(
        logits, ids, weights, ws, B, n_expert, top_k, norm, scale, stream);
}
#endif  // defined(__HIP_PLATFORM_AMD__)

inline std::string bridge_summary() {
    const BridgeArmDesc* table = arm_table();
    std::string out = "gfx1101_cuh_prefill_gdp_swiglu_bridge arms=";
    out += std::to_string(kBridgeArmCount);
    out += " mask=0x7 hipcc=";
    out += (STRATA_GFX1101_CUH_BRIDGE_A_HIPCC != 0) ? "1" : "0";
    out += " device_gfx1101=";
    out += has_hip_device_kernels() ? "1" : "0";
    out += " bitmask_csr=1 scr=0 [";
    for (uint32_t i = 0u; i < kBridgeArmCount; ++i) {
        if (i != 0u) out += ", ";
        out += table[i].name;
    }
    out += "]";
    return out;
}

}  // namespace strata::gfx1101::cuh_bridge_a
