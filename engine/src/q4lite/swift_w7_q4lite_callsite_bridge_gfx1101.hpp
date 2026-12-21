// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// engine/src/q4lite/swift_w7_q4lite_callsite_bridge_gfx1101.hpp
//
// Track 4 (Wave 7 / Session 11 Part 21):
// Unified zero-overhead live callsite wiring bridge connecting:
//   1) engine/src/q4lite/q4_gdn.cu            -> swift_rdna3_asm_gdn_state_w6_gfx1101.hpp
//   2) engine/src/q4lite/q4_attn.cu           -> swift_rdna3_asm_qsa_k5v4_w6_gfx1101.hpp
//   3) engine/src/kernels/cuda/head_screen_2bit.cu -> swift_rdna3_asm_head2bit_w6_gfx1101.hpp
//   4) engine/src/q4lite/q4_loop.cu           -> swift_rdna3_asm_persistent_dispatch_w6_gfx1101.hpp
//
// Architecture target: AMD RX 7800 XT 16 GB (gfx1101, RDNA3, Wave32, 60 CUs), ROCm 10.2.
//
// Runtime master switch:
//   - STRATA_SWIFT_W7_Q4LITE_WIRE (default = 1 / ON; exact "0" disables all 4 bridges).
//
// HIP-Graph capture safety contract:
//   - Zero device heap allocations (no dynamic malloc during capture).
//   - SCR = 0 B, LDS = 0 B across all 4 bridged Wave 6 kernels.
//   - Runtime safety gate requires STRATA_KV_FP8 == 0 and STRATA_HC_Q8 == 0.
//   - All device inline ASM strictly guarded with:
//       #if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
//     with exact C++20 host fallbacks.
#pragma once

#include "../kernels/hip/rdna3_gfx1101_common.hpp"
#include "swift_rdna3_asm_gdn_state_w6_gfx1101.hpp"
#include "swift_rdna3_asm_qsa_k5v4_w6_gfx1101.hpp"
#include "../spec/swift_rdna3_asm_head2bit_w6_gfx1101.hpp"
#include "../kernels/hip/swift_rdna3_asm_persistent_dispatch_w6_gfx1101.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define STRATA_W7_BRIDGE_HD __host__ __device__ __forceinline__
#else
#define STRATA_W7_BRIDGE_HD inline
#endif

namespace strata::q4lite::swift_w7_q4lite_bridge {

namespace gdn_w6     = strata::q4lite::swift_asm_gdn_state_w6;
namespace qsa_w6     = strata::q4lite::swift_rdna3_asm_qsa_k5v4_w6;
namespace head_w6    = strata::spec::swift_w6;
namespace persist_w6 = strata::kernels::swift_asm_persistent_w6;

// ============================================================================
// 1. Compile-Time Architecture & Capture-Safety Assertions
// ============================================================================
inline constexpr int kWaveSize = 32;
inline constexpr int kGfx1101Cus = 60;
inline constexpr std::size_t kBridgeLdsBytes = 0u;
inline constexpr std::size_t kBridgeScratchBytes = 0u;
inline constexpr std::size_t kBridgeDynamicAllocBytes = 0u;

static_assert(gdn_w6::kWaveSize == kWaveSize, "GDN W6 must use Wave32");
static_assert(qsa_w6::kWaveSize == kWaveSize, "QSA W6 must use Wave32");
static_assert(head_w6::kWaveSize == kWaveSize, "Head2bit W6 must use Wave32");
static_assert(persist_w6::kWaveSize == kWaveSize, "Persistent W6 must use Wave32");

static_assert(gdn_w6::kScratchBytes == 0u, "GDN W6 SCR must be 0 B");
static_assert(qsa_w6::kScratchBytes == 0, "QSA W6 SCR must be 0 B");
static_assert(head_w6::kScratchBytes == 0, "Head2bit W6 SCR must be 0 B");
static_assert(persist_w6::kScratchBytes == 0u, "Persistent W6 SCR must be 0 B");

static_assert(gdn_w6::kLdsBytes == 0u, "GDN W6 LDS must be 0 B");
static_assert(qsa_w6::kLdsBytes == 0, "QSA W6 LDS must be 0 B");
static_assert(head_w6::kLdsBytes == 0, "Head2bit W6 LDS must be 0 B");
static_assert(persist_w6::kLdsBytes == 0u, "Persistent W6 LDS must be 0 B");
static_assert(head_w6::kDynamicAllocBytes == 0, "Head2bit W6 dynamic alloc must be 0 B");
static_assert(persist_w6::kGfx1101Cus == static_cast<uint32_t>(kGfx1101Cus),
              "Persistent W6 must target 60 CUs on gfx1101");

// ============================================================================
// 2. Runtime Env Flags & Capture-Safety Contract
// ============================================================================
inline constexpr bool env_is_explicit_zero(const char* v) noexcept {
    return v != nullptr && v[0] == '0' && v[1] == '\0';
}

inline constexpr bool env_is_unset_or_zero(const char* v) noexcept {
    return v == nullptr || v[0] == '\0' || (v[0] == '0' && v[1] == '\0');
}

/// Master default-ON switch: STRATA_SWIFT_W7_Q4LITE_WIRE (default = 1; "0" disables).
inline bool wire_enabled() noexcept {
    return strata::rdna3::env_enabled("STRATA_SWIFT_W7_Q4LITE_WIRE", true);
}

/// Safety assertion helper: STRATA_KV_FP8 must be unset/empty/"0".
inline bool kv_fp8_disabled() noexcept {
    return !strata::rdna3::env_enabled("STRATA_KV_FP8", false);
}

/// Safety assertion helper: STRATA_HC_Q8 must be unset/empty/"0".
inline bool hc_q8_disabled() noexcept {
    return !strata::rdna3::env_enabled("STRATA_HC_Q8", false);
}

/// Full HIP-Graph capture safety check for Wave 7 q4lite callsite wiring.
inline bool capture_safety_ok() noexcept {
    return kv_fp8_disabled() && hc_q8_disabled();
}

/// Combined gate per bridged subsystem (respects master kill-switch, safety
/// contract, and individual Wave 6 env flag).
inline bool gdn_bridge_enabled() noexcept {
    return wire_enabled() && capture_safety_ok() && gdn_w6::env_enabled();
}

inline bool qsa_k5v4_bridge_enabled() noexcept {
    return wire_enabled() && capture_safety_ok() && qsa_w6::swift_rdna3_asm_qsa_k5v4_w6_enabled();
}

inline bool head2bit_bridge_enabled() noexcept {
    return wire_enabled() && capture_safety_ok() && head_w6::swift_asm_head2bit_w6_enabled();
}

inline bool persistent_bridge_enabled() noexcept {
    return wire_enabled() && capture_safety_ok() && persist_w6::env_enabled();
}

/// Optional test helper to flush cached QSA W6 env flag after setenv/unsetenv.
inline void reset_cached_flags_for_test() noexcept {
    qsa_w6::reset_swift_rdna3_asm_qsa_k5v4_w6_env_cache_for_test();
}

// ============================================================================
// 3. Bridge Status Metadata
// ============================================================================
struct BridgeContractStatus {
    bool master_wire_on = false;
    bool kv_fp8_zero = false;
    bool hc_q8_zero = false;
    bool gdn_on = false;
    bool qsa_on = false;
    bool head2bit_on = false;
    bool persistent_on = false;
    std::size_t lds_bytes = kBridgeLdsBytes;
    std::size_t scratch_bytes = kBridgeScratchBytes;
    std::size_t dynamic_alloc_bytes = kBridgeDynamicAllocBytes;
};

inline BridgeContractStatus query_contract_status() noexcept {
    BridgeContractStatus st{};
    st.master_wire_on = wire_enabled();
    st.kv_fp8_zero = kv_fp8_disabled();
    st.hc_q8_zero = hc_q8_disabled();
    const bool safe = st.master_wire_on && st.kv_fp8_zero && st.hc_q8_zero;
    st.gdn_on = safe && gdn_w6::env_enabled();
    st.qsa_on = safe && qsa_w6::swift_rdna3_asm_qsa_k5v4_w6_enabled();
    st.head2bit_on = safe && head_w6::swift_asm_head2bit_w6_enabled();
    st.persistent_on = safe && persist_w6::env_enabled();
    return st;
}

// ============================================================================
// 4. Bridge 1: q4_gdn.cu -> swift_rdna3_asm_gdn_state_w6_gfx1101.hpp
//    Zero-overhead dispatch for Wave32 GDN recurrent state update (SCR=0 B).
// ============================================================================
inline bool gdn_state_geometry_supported(int num_heads, int head_dim, int num_steps) noexcept {
    return (num_heads > 0) &&
           (num_steps > 0) &&
           (head_dim >= 2) &&
           (head_dim <= gdn_w6::kMaxSupportedHeadDim) &&
           ((head_dim & 1) == 0);
}

/// Host reference dispatch matching `swift_gdn_state_asm_w6_kernel`.
inline bool dispatch_gdn_state_w6_host(
    float* state,
    const float* q,
    const float* k,
    const float* v,
    const float* a_vals,
    const float* b_vals,
    const float* dt_bias,
    const float* neg_exp_a_log,
    float* y_out,
    int num_heads,
    int head_dim,
    int num_steps) noexcept {
    if (!gdn_bridge_enabled()) return false;
    if (!state || !q || !k || !v || !a_vals || !b_vals || !dt_bias || !neg_exp_a_log || !y_out) {
        return false;
    }
    if (!gdn_state_geometry_supported(num_heads, head_dim, num_steps)) {
        return false;
    }
    gdn_w6::swift_gdn_state_asm_w6_host_ref(
        state, q, k, v, a_vals, b_vals, dt_bias, neg_exp_a_log, y_out,
        num_heads, head_dim, num_steps);
    return true;
}

#if defined(__HIPCC__)
/// Device launch wrapper (HIP-Graph capture safe: zero dynamic allocations, 0 B LDS, SCR=0 B).
inline bool dispatch_gdn_state_w6_hip(
    float* state,
    const float* q,
    const float* k,
    const float* v,
    const float* a_vals,
    const float* b_vals,
    const float* dt_bias,
    const float* neg_exp_a_log,
    float* y_out,
    int num_heads,
    int head_dim,
    int num_steps,
    hipStream_t stream) noexcept {
    if (!gdn_bridge_enabled()) return false;
    if (!state || !q || !k || !v || !a_vals || !b_vals || !dt_bias || !neg_exp_a_log || !y_out) {
        return false;
    }
    if (!gdn_state_geometry_supported(num_heads, head_dim, num_steps)) {
        return false;
    }
    const dim3 block(static_cast<unsigned int>(gdn_w6::kWaveSize), 1u, 1u);
    const dim3 grid(static_cast<unsigned int>(head_dim / 2),
                    static_cast<unsigned int>(num_heads), 1u);
    gdn_w6::swift_gdn_state_asm_w6_kernel<<<grid, block, 0u, stream>>>(
        state, q, k, v, a_vals, b_vals, dt_bias, neg_exp_a_log, y_out,
        num_heads, head_dim, num_steps);
    return hipGetLastError() == hipSuccess;
}
#endif

// ============================================================================
// 5. Bridge 2: q4_attn.cu -> swift_rdna3_asm_qsa_k5v4_w6_gfx1101.hpp
//    Zero-overhead dispatch for QSA Sparse Attention + K5/V4 (4.75 bpw, SCR=0 B).
// ============================================================================
/// Host reference dispatch matching `swift_qsa_k5v4_asm_w6_kernel`.
inline bool dispatch_qsa_k5v4_w6_host(
    const std::array<float, qsa_w6::kWaveSize>& q_f32,
    const uint32_t* k_packed,
    const uint32_t* v_packed,
    const float* k_scales,
    const float* v_scales,
    float q_scale,
    float inv_sqrt_d,
    int n_tokens,
    std::array<float, qsa_w6::kWaveSize>& out_f32) noexcept {
    if (!qsa_k5v4_bridge_enabled()) return false;
    if (!k_packed || !v_packed || !k_scales || !v_scales || n_tokens <= 0 || q_scale <= 0.0f) {
        return false;
    }
    out_f32 = qsa_w6::swift_qsa_k5v4_asm_w6_host(
        q_f32, k_packed, v_packed, k_scales, v_scales, q_scale, inv_sqrt_d, n_tokens);
    return true;
}

#if defined(__HIPCC__)
/// Device launch wrapper (HIP-Graph capture safe: zero dynamic allocations, 0 B LDS, SCR=0 B).
inline bool dispatch_qsa_k5v4_w6_hip(
    const float* q_f32,
    const uint32_t* k_packed,
    const uint32_t* v_packed,
    const float* k_scales,
    const float* v_scales,
    float q_scale,
    float inv_sqrt_d,
    int n_tokens,
    float* out_f32,
    hipStream_t stream) noexcept {
    if (!qsa_k5v4_bridge_enabled()) return false;
    if (!q_f32 || !k_packed || !v_packed || !k_scales || !v_scales || !out_f32 ||
        n_tokens <= 0 || q_scale <= 0.0f) {
        return false;
    }
    qsa_w6::swift_qsa_k5v4_asm_w6_kernel<<<1u, static_cast<unsigned int>(qsa_w6::kWaveSize), 0u, stream>>>(
        q_f32, k_packed, v_packed, k_scales, v_scales, q_scale, inv_sqrt_d, n_tokens, out_f32);
    return hipGetLastError() == hipSuccess;
}
#endif

// ============================================================================
// 6. Bridge 3: head_screen_2bit.cu -> swift_rdna3_asm_head2bit_w6_gfx1101.hpp
//    Zero-overhead dispatch for 2-bit screened head Top-16 (SCR=0 B, 0 B LDS).
// ============================================================================
/// Host reference dispatch for pre-scored Top-16 candidate screening.
inline bool dispatch_head2bit_topk16_w6_host(
    const float* top_scores,
    const int32_t* top_ids,
    int m_slots,
    int top_k,
    float* out_val,
    int32_t* out_tok) noexcept {
    if (!head2bit_bridge_enabled()) return false;
    if (!top_scores || !top_ids || !out_val || !out_tok || m_slots <= 0) return false;
    if (!head_w6::is_supported_screen_k(top_k)) return false;

    for (int slot = 0; slot < m_slots; ++slot) {
        const std::size_t in_off = static_cast<std::size_t>(slot) * static_cast<std::size_t>(top_k);
        const std::size_t out_off = static_cast<std::size_t>(slot) * static_cast<std::size_t>(head_w6::kTopKOut);
        if (!head_w6::swift_head2bit_topk16_screen_host(
                top_scores + in_off,
                top_ids + in_off,
                top_k,
                out_val + out_off,
                out_tok + out_off)) {
            return false;
        }
    }
    return true;
}

/// Host reference dispatch for full 2-bit packed scoring + Top-16 screening.
inline bool dispatch_head2bit_screen_w6_host(
    const uint32_t* w2bit_packed,
    const uint32_t* act_i8x4,
    const float* d_w,
    const float* d_act,
    const float* zero_w,
    const int32_t* sum_act_i32,
    const int32_t* cand_ids,
    float* out_val,
    int32_t* out_tok,
    int m_slots,
    int top_k,
    int n_words_per_cand) noexcept {
    if (!head2bit_bridge_enabled()) return false;
    return head_w6::swift_head2bit_screen_host_ref(
        w2bit_packed, act_i8x4, d_w, d_act, zero_w, sum_act_i32, cand_ids,
        out_val, out_tok, m_slots, top_k, n_words_per_cand);
}

#if defined(__HIPCC__)
/// Device launch wrapper (HIP-Graph capture safe: zero dynamic allocations, 0 B LDS, SCR=0 B).
inline bool dispatch_head2bit_screen_w6_hip(
    const volatile uint32_t* ready_flag,
    uint32_t ready_value,
    const uint32_t* w2bit_packed,
    const uint32_t* act_i8x4,
    const float* d_w,
    const float* d_act,
    const float* zero_w,
    const int32_t* sum_act_i32,
    const float* pre_scores,
    const int32_t* cand_ids,
    float* out_val,
    int32_t* out_tok,
    int m_slots,
    int top_k,
    int n_words_per_cand,
    hipStream_t stream) noexcept {
    if (!head2bit_bridge_enabled()) return false;
    if (!cand_ids || !out_val || !out_tok || m_slots <= 0) return false;
    if (!head_w6::is_supported_screen_k(top_k)) return false;
    const bool use_2bit = (w2bit_packed != nullptr && act_i8x4 != nullptr && n_words_per_cand > 0);
    if (!use_2bit && pre_scores == nullptr) return false;

    const dim3 grid(static_cast<unsigned int>(m_slots), 1u, 1u);
    const dim3 block(static_cast<unsigned int>(head_w6::kWaveSize), 1u, 1u);
    head_w6::swift_head2bit_screen_asm_w6_kernel<<<grid, block, 0u, stream>>>(
        ready_flag, ready_value, w2bit_packed, act_i8x4, d_w, d_act, zero_w,
        sum_act_i32, pre_scores, cand_ids, out_val, out_tok, top_k, n_words_per_cand);
    return hipGetLastError() == hipSuccess;
}
#endif

// ============================================================================
// 7. Bridge 4: q4_loop.cu -> swift_rdna3_asm_persistent_dispatch_w6_gfx1101.hpp
//    Zero-allocation pre-capture 60-CU persistent ring plan & epoch handoff.
// ============================================================================
inline bool prepare_persistent_ring_plan(
    persist_w6::PersistentRing60CuPlan& plan,
    uint32_t waves_per_cu,
    uint32_t num_layers,
    std::array<uint32_t, persist_w6::kNumStages> stage_tiles = {60u, 120u, 120u, 60u, 240u}) noexcept {
    if (!persistent_bridge_enabled()) return false;
    plan = persist_w6::PersistentRing60CuPlan::make_default(waves_per_cu, num_layers, stage_tiles);
    return plan.validate();
}

/// Validates and advances the persistent ring epoch counter for a fused loop step.
inline bool dispatch_persistent_epoch_step(
    persist_w6::PersistentRing60CuPlan& plan,
    uint64_t* out_epoch = nullptr) noexcept {
    if (!persistent_bridge_enabled()) return false;
    if (!plan.validate()) return false;
    if (out_epoch != nullptr) {
        *out_epoch = plan.epoch;
    }
    return plan.advance_epoch();
}

/// Host deterministic 60-CU work-stealing simulation entry point.
inline bool dispatch_persistent_60cu_sim_host(
    persist_w6::PersistentRing60CuPlan& plan,
    const persist_w6::PersistentSimConfig& cfg,
    persist_w6::PersistentSimResult& out_res) {
    if (!persistent_bridge_enabled()) return false;
    if (!plan.validate()) return false;
    out_res = persist_w6::simulate_persistent_60cu_dispatch(plan, cfg);
    return out_res.ok;
}

/// Zero-LDS barrier-free stage handoff helper (safe for device/host call paths).
STRATA_W7_BRIDGE_HD void bridge_stage_handoff_barrier_free(
    bool with_backoff = false,
    uint32_t sleep_units = 1u) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    persist_w6::rdna3_stage_handoff_barrier_free(with_backoff, sleep_units);
#else
    (void)with_backoff;
    (void)sleep_units;
#endif
}

}  // namespace strata::q4lite::swift_w7_q4lite_bridge
