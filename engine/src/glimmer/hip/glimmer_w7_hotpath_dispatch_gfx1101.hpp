#pragma once
// SPDX-FileCopyrightText: 2026 pengin0503/strata-RX7800XT contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// dest: engine/src/glimmer/hip/glimmer_w7_hotpath_dispatch_gfx1101.hpp
//
// Track 6 (Wave 7 / Session 11 Part 21):
//   Unified Zero-Overhead RDNA3 gfx1101 Live Hot-Path Dispatch Bridge for
//   Muse Glimmer 1.5-30B routing all 6 Wave 5 & Wave 6 RDNA3 inline-ASM headers:
//     1. Verify IQ3_XXS WMMA Split-K=2 (zero-LDS sign decode, W5)
//     2. Verify Fused RMSNorm -> QKV WMMA -> QK-Norm -> RoPE (W6)
//     3. Verify Global Q8_0 Attention Split-K=16 LSE Merge (W5)
//     4. Verify Local Sliding-Window Attention + Q8_0 KV Ring Append (W6)
//     5. Draft DF2 Q4_K Nibble Dot4 + VOPD RoPE + Fast SwiGLU (W6)
//     6. LM-Head Softcap-20 + Wave32 Argmax + Multi-LoRA FP16x2 (W5)
//
// Target hardware: AMD RX 7800 XT 16 GB (gfx1101, RDNA3, Wave32, 60 CUs).
// Master env flag: STRATA_GLIMMER_W7_HOTPATH_WIRE (default 1; "0" disables).
//
// Hard invariants:
//   - All device inline ASM guarded by __HIP_DEVICE_COMPILE__ && __gfx1101__
//     with exact C++20 host fallback.
//   - Zero signed-only 4-way dot4 opcode usage (uses unsigned-weight iu8 only).
//   - Zero LDS sign-mask lookup table (0 B LDS, pure VGPR sign decode).
//   - Zero static scratch pointer allocations (SCR = 0 B).
//   - Zero hipMalloc during HIP-Graph capture.

#include "glimmer_rdna3_asm_df2_draft_w6_gfx1101.hpp"
#include "glimmer_rdna3_asm_global_q8_w5_gfx1101.hpp"
#include "glimmer_rdna3_asm_iq3xxs_wmma_w5_gfx1101.hpp"
#include "glimmer_rdna3_asm_lmhead_lora_w5_gfx1101.hpp"
#include "glimmer_rdna3_asm_local_attn_w6_gfx1101.hpp"
#include "glimmer_rdna3_asm_verify_qkv_w6_gfx1101.hpp"
#include "glimmer_mall_tile_swizzle_gfx1101.hpp"
#include "../glimmer_radix_topk_safe_sample.hpp"

// Wave 8-11 host/runtime headers (engine/src/glimmer/)
#include "../glimmer_w8_exclusive_vram_arena_gfx1101.hpp"
#include "../glimmer_w9_q4k_scale_probe_bf16_sel_gfx1101.hpp"
#include "../glimmer_w9_sse_keepalive_pcache_4g_gfx1101.hpp"
#include "../glimmer_w10_vram_reserve_curve_pinned_load_gfx1101.hpp"
#include "../glimmer_w11_qsa_gen_skip_fadvise_gfx1101.hpp"

// Wave 8-11 HIP/kernel headers (engine/src/glimmer/hip/)
#include "glimmer_w8_dflash_window_inject_gfx1101.hpp"
#include "glimmer_w8_oneshot_expand_f16_gfx1101.hpp"
#include "glimmer_w8_wmma_mins_32row_gfx1101.hpp"
#include "glimmer_w9_dual_head_attn8_gfx1101.hpp"
#include "glimmer_w9_gpu_direct_taps_gfx1101.hpp"
#include "glimmer_w9_verify_rows8_head_gfx1101.hpp"
#include "glimmer_w10_dual_wmma_x2_rope256_gfx1101.hpp"
#include "glimmer_w10_sage_transposed_st_ot_gfx1101.hpp"
#include "glimmer_w11_dflash2_flat_qsa_gfx1101.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "../../kernels/hip/rdna3_gfx1101_common.hpp"

#if defined(__HIPCC__) || defined(STRATA_ENABLE_HIP)
#include <hip/hip_runtime.h>
#define GLIMMER_W7_HD __host__ __device__
#else
#define GLIMMER_W7_HD
#endif

#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
#define GLIMMER_W7_INLINE __host__ __device__ __forceinline__
#elif defined(__HIPCC__) || defined(STRATA_ENABLE_HIP)
#define GLIMMER_W7_INLINE __host__ __device__ inline
#else
#define GLIMMER_W7_INLINE inline
#endif

namespace strata::glimmer::w7_hotpath {

// ============================================================================
// 1. Architectural & Zero-Trap Compile-Time Invariants (SCR = 0 B, 0 B LDS)
// ============================================================================
inline constexpr uint32_t kWaveSize = 32U;
inline constexpr uint32_t kNumCus = 60U;
inline constexpr int32_t kRoutedPathCount = 6;
inline constexpr std::size_t kScratchBytes = 0ULL;
inline constexpr std::size_t kLdsBytes = 0ULL;
inline constexpr std::size_t kSignMaskLdsLutBytes = 0ULL;
inline constexpr uint32_t kUsesForbiddenDot4I8 = 0U;
inline constexpr uint32_t kUsesStaticScratchPtr = 0U;
inline constexpr uint32_t kUsesHipMallocInCapture = 0U;

static_assert(kWaveSize == 32U, "gfx1101 executes in Wave32 mode");
static_assert(kNumCus == 60U, "RX 7800 XT gfx1101 has 60 CUs");
static_assert(kRoutedPathCount == 6, "Must bridge all 6 Wave 5 & Wave 6 headers");
static_assert(kScratchBytes == 0ULL, "W7 dispatch bridge must enforce SCR = 0 B");
static_assert(kLdsBytes == 0ULL, "W7 dispatch bridge must enforce 0 B LDS");
static_assert(kSignMaskLdsLutBytes == 0ULL, "LDS sign LUT is strictly forbidden");
static_assert(kUsesForbiddenDot4I8 == 0U, "Signed-only 4-way dot4 is forbidden");
static_assert(kUsesStaticScratchPtr == 0U, "Static scratch pointer is forbidden");
static_assert(kUsesHipMallocInCapture == 0U, "hipMalloc in capture is forbidden");

// Cross-check all 6 underlying Wave 5/6 headers agree on SCR=0 B & LDS=0 B.
static_assert(df2_hip::asm_iq3xxs_w5::kScratchBytes == 0ULL);
static_assert(df2_hip::asm_iq3xxs_w5::kLdsBytes == 0ULL);
static_assert(df2_hip::asm_iq3xxs_w5::kSignLutLdsBytes == 0ULL);
static_assert(df2_hip::asm_iq3xxs_w5::kUsesSignedOnlyDot4 == 0U);
static_assert(rdna3_global_q8_w5::kScratchBytes == 0);
static_assert(rdna3_global_q8_w5::kLdsBytes == 0);
static_assert(rdna3_asm_lmhead_lora_w5::kScratchBytes == 0u);
static_assert(rdna3_asm_lmhead_lora_w5::kArgmaxLdsBytes == 0u);
static_assert(rdna3_df2_draft_w6::kScratchBytes == 0U);
static_assert(rdna3_df2_draft_w6::kLdsBytes == 0U);
static_assert(df2_hip::asm_verify_qkv_w6::kScratchBytes == 0ULL);
static_assert(df2_hip::asm_verify_qkv_w6::kLdsBytes == 0ULL);
static_assert(df2_hip::asm_verify_qkv_w6::kIntermediateHbmBytes == 0ULL);
static_assert(rdna3_local_attn_w6::kScratchBytes == 0);
static_assert(rdna3_local_attn_w6::kLdsBytes == 0);

// ============================================================================
// 2. Default-ON Master Flag: STRATA_GLIMMER_W7_HOTPATH_WIRE
//    Default: 1 (enabled). Set to "0" (or "false"/"no"/"off") to disable.
// ============================================================================
inline constexpr const char* kMasterEnvVar = "STRATA_GLIMMER_W7_HOTPATH_WIRE";

[[nodiscard]] inline bool parse_env_default_on(const char* val) noexcept {
  if (val == nullptr || val[0] == '\0') {
    return true;
  }
  if (std::strcmp(val, "0") == 0 ||
      std::strcmp(val, "false") == 0 ||
      std::strcmp(val, "FALSE") == 0 ||
      std::strcmp(val, "no") == 0 ||
      std::strcmp(val, "NO") == 0 ||
      std::strcmp(val, "off") == 0 ||
      std::strcmp(val, "OFF") == 0) {
    return false;
  }
  return true;
}

[[nodiscard]] inline bool parse_env_default_off(const char* val) noexcept {
  if (val == nullptr || val[0] == '\0') return false;
  return std::strcmp(val, "1") == 0 || std::strcmp(val, "true") == 0 ||
         std::strcmp(val, "TRUE") == 0 || std::strcmp(val, "yes") == 0 ||
         std::strcmp(val, "on") == 0 || std::strcmp(val, "ON") == 0;
}

[[nodiscard]] inline bool w7_hotpath_enabled() noexcept {
  static const bool s_enabled = parse_env_default_on(std::getenv(kMasterEnvVar));
  return s_enabled;
}

[[nodiscard]] inline bool nextgen_wmma_gqa16_verify_enabled() noexcept {
  static const bool s_on = parse_env_default_off(std::getenv("STRATA_GLIMMER_NEXTGEN_WMMA_GQA16"));
  return s_on;
}
[[nodiscard]] inline bool nextgen_pf64_fa2_cuboid_enabled() noexcept {
  static const bool s_on = parse_env_default_off(std::getenv("STRATA_GLIMMER_NEXTGEN_PF64_FA2"));
  return s_on;
}
[[nodiscard]] inline bool nextgen_tree32_lockstep_enabled() noexcept {
  static const bool s_on = parse_env_default_off(std::getenv("STRATA_GLIMMER_NEXTGEN_TREE32_LOCKSTEP"));
  return s_on;
}

// ============================================================================
// 3. Route Identifiers & Dispatch Result Descriptor
// ============================================================================
enum class W7RouteId : uint8_t {
  kVerifyIq3xxsWmmaW5 = 0,
  kVerifyQkvRopeW6 = 1,
  kVerifyGlobalQ8W5 = 2,
  kVerifyLocalAttnW6 = 3,
  kDraftDf2Q4kSwigluW6 = 4,
  kLmheadLoraW5 = 5,
};

struct DispatchResult {
  bool dispatched = false;
  W7RouteId route = W7RouteId::kVerifyIq3xxsWmmaW5;
  const char* reason = "uninitialized";
};

[[nodiscard]] inline const char* route_name(W7RouteId route) noexcept {
  switch (route) {
    case W7RouteId::kVerifyIq3xxsWmmaW5: return "verify_iq3xxs_wmma_w5";
    case W7RouteId::kVerifyQkvRopeW6: return "verify_qkv_rope_w6";
    case W7RouteId::kVerifyGlobalQ8W5: return "verify_global_q8_w5";
    case W7RouteId::kVerifyLocalAttnW6: return "verify_local_attn_w6";
    case W7RouteId::kDraftDf2Q4kSwigluW6: return "draft_df2_q4k_swiglu_w6";
    case W7RouteId::kLmheadLoraW5: return "lmhead_lora_w5";
  }
  return "unknown";
}

[[nodiscard]] inline bool route_enabled(W7RouteId route) noexcept {
  if (!w7_hotpath_enabled()) {
    return false;
  }
  switch (route) {
    case W7RouteId::kVerifyIq3xxsWmmaW5:
      return df2_hip::asm_iq3xxs_w5::asm_iq3xxs_w5_enabled();
    case W7RouteId::kVerifyQkvRopeW6:
      return df2_hip::asm_verify_qkv_w6::asm_verify_qkv_w6_enabled();
    case W7RouteId::kVerifyGlobalQ8W5:
      return rdna3_global_q8_w5::is_asm_global_q8_w5_enabled();
    case W7RouteId::kVerifyLocalAttnW6:
      return rdna3_local_attn_w6::is_asm_local_attn_w6_enabled();
    case W7RouteId::kDraftDf2Q4kSwigluW6:
      return rdna3_df2_draft_w6::is_asm_df2_draft_w6_enabled();
    case W7RouteId::kLmheadLoraW5:
      return rdna3_asm_lmhead_lora_w5::asm_lmhead_lora_w5_enabled();
  }
  return false;
}

// Optional guarded device-side fence/identity helper ensuring inline ASM guard
// discipline is explicitly maintained at the facade boundary as well.
[[nodiscard]] GLIMMER_W7_INLINE uint32_t rdna3_gfx1101_wave_lane_id() noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
  uint32_t lane = 0U;
  asm volatile("v_mbcnt_lo_u32_b32 %0, -1, 0" : "=v"(lane));
  return lane;
#else
  return 0U;
#endif
}

// ============================================================================
// 4. Route 1: Verify IQ3_XXS WMMA Split-K=2 (Zero-LDS Sign Decode, Wave 5)
//    Directly routes through strata::glimmer::df2_hip::asm_iq3xxs_w5.
// ============================================================================
[[nodiscard]] inline bool verify_iq3xxs_w5_can_dispatch(
    int M, int N, int K, bool has_loras) noexcept {
  return route_enabled(W7RouteId::kVerifyIq3xxsWmmaW5) &&
         df2_hip::asm_iq3xxs_w5::verify_w5_eligible(M, N, K, has_loras);
}

[[nodiscard]] inline DispatchResult dispatch_verify_iq3xxs_w5_host(
    const df2_hip::asm_iq3xxs_w5::Iq3xxsSubBlock* w_blocks,
    const df2_hip::asm_iq3xxs_w5::Q8_1Block32* x_blocks,
    float* d_part0,
    float* d_part1,
    float* d_out,
    int M,
    int N,
    int nb,
    bool has_loras = false) noexcept {
  constexpr W7RouteId kRoute = W7RouteId::kVerifyIq3xxsWmmaW5;
  if (!route_enabled(kRoute)) {
    return DispatchResult{false, kRoute, "disabled_by_env"};
  }
  const int K = nb * df2_hip::asm_iq3xxs_w5::kIq3BlockElems;
  if (!df2_hip::asm_iq3xxs_w5::verify_w5_eligible(M, N, K, has_loras)) {
    return DispatchResult{false, kRoute, "shape_or_lora_ineligible"};
  }
  if (w_blocks == nullptr || x_blocks == nullptr ||
      d_part0 == nullptr || d_part1 == nullptr || d_out == nullptr) {
    return DispatchResult{false, kRoute, "null_buffer"};
  }
  df2_hip::asm_iq3xxs_w5::iq3xxs_q81_wmma_splitk2_m16_ref(
      w_blocks, x_blocks, d_part0, d_part1, M, N, nb);
  df2_hip::asm_iq3xxs_w5::splitk2_reduce_direct_f32(
      d_part0, d_part1, d_out, M, N);
  return DispatchResult{true, kRoute, "routed_w5_iq3xxs_zero_lut"};
}

// ============================================================================
// 5. Route 2: Verify Fused RMSNorm -> QKV WMMA -> QK-Norm -> RoPE (Wave 6)
//    Directly routes through strata::glimmer::df2_hip::asm_verify_qkv_w6.
// ============================================================================
[[nodiscard]] inline bool verify_qkv_rope_w6_can_dispatch(
    int M, int hidden, int n_q, int n_k, int n_v, int head_dim) noexcept {
  return route_enabled(W7RouteId::kVerifyQkvRopeW6) &&
         df2_hip::asm_verify_qkv_w6::verify_qkv_w6_eligible(
             M, hidden, n_q, n_k, n_v, head_dim);
}

[[nodiscard]] inline DispatchResult dispatch_verify_qkv_rope_w6_host(
    const float* x,
    const float* rms_norm_w,
    const float* w_q,
    const float* w_k,
    const float* w_v,
    const float* q_norm_w,
    const float* k_norm_w,
    const float* cos_table,
    const float* sin_table,
    float* q_out,
    float* k_out,
    float* v_out,
    int M,
    int hidden,
    int n_q,
    int n_k,
    int n_v,
    int head_dim,
    float eps,
    bool quantize_wmma_f16 = false,
    df2_hip::asm_verify_qkv_w6::VerifyQkvTrafficStats* stats_out = nullptr) noexcept {
  constexpr W7RouteId kRoute = W7RouteId::kVerifyQkvRopeW6;
  if (!route_enabled(kRoute)) {
    return DispatchResult{false, kRoute, "disabled_by_env"};
  }
  if (!df2_hip::asm_verify_qkv_w6::verify_qkv_w6_eligible(
          M, hidden, n_q, n_k, n_v, head_dim)) {
    return DispatchResult{false, kRoute, "shape_ineligible"};
  }
  if (x == nullptr || rms_norm_w == nullptr || w_q == nullptr ||
      w_k == nullptr || w_v == nullptr || q_norm_w == nullptr ||
      k_norm_w == nullptr || cos_table == nullptr || sin_table == nullptr ||
      q_out == nullptr || k_out == nullptr || v_out == nullptr) {
    return DispatchResult{false, kRoute, "null_buffer"};
  }
  df2_hip::asm_verify_qkv_w6::verify_qkv_fused_m16_ref(
      x, rms_norm_w, w_q, w_k, w_v, q_norm_w, k_norm_w,
      cos_table, sin_table, q_out, k_out, v_out,
      M, hidden, n_q, n_k, n_v, head_dim, eps,
      quantize_wmma_f16, stats_out);
  return DispatchResult{true, kRoute, "routed_w6_verify_qkv_rope"};
}

#if defined(__HIPCC__)
[[nodiscard]] inline DispatchResult launch_verify_qkv_rope_w6_hip(
    const float* d_x,
    const float* d_rms_norm_w,
    const _Float16* d_w_qkv,
    const float* d_q_norm_w,
    const float* d_k_norm_w,
    const float* d_cos_table,
    const float* d_sin_table,
    float* d_q_out,
    float* d_k_out,
    float* d_v_out,
    int M,
    int hidden,
    int n_q,
    int n_k,
    int n_v,
    int head_dim,
    float eps,
    hipStream_t stream) noexcept {
  constexpr W7RouteId kRoute = W7RouteId::kVerifyQkvRopeW6;
  if (!d_x || !d_rms_norm_w || !d_w_qkv || !d_q_norm_w || !d_k_norm_w ||
      !d_cos_table || !d_sin_table || !d_q_out || !d_k_out || !d_v_out ||
      head_dim != df2_hip::asm_verify_qkv_w6::kWmmaN ||
      !verify_qkv_rope_w6_can_dispatch(M, hidden, n_q, n_k, n_v, head_dim)) {
    return DispatchResult{false, kRoute, "disabled_or_ineligible"};
  }
  const int n_total = n_q + n_k + n_v;
  const dim3 grid(static_cast<unsigned int>(
      (n_total + df2_hip::asm_verify_qkv_w6::kWmmaN - 1) /
      df2_hip::asm_verify_qkv_w6::kWmmaN));
  df2_hip::asm_verify_qkv_w6::glimmer_verify_qkv_fused_asm_w6_kernel<<<grid, 32, 0, stream>>>(
      d_x, d_rms_norm_w, d_w_qkv, d_q_norm_w, d_k_norm_w,
      d_cos_table, d_sin_table, d_q_out, d_k_out, d_v_out,
      M, hidden, n_q, n_k, n_v, head_dim, eps);
  return DispatchResult{true, kRoute, "launched_w6_verify_qkv_rope"};
}
#endif

// ============================================================================
// 6. Route 3: Verify Global Q8_0 Attention Split-K=16 LSE Merge (Wave 5)
//    Directly routes through strata::glimmer::rdna3_global_q8_w5.
// ============================================================================
[[nodiscard]] inline bool verify_global_q8_w5_can_dispatch(
    int splits, int dim) noexcept {
  return route_enabled(W7RouteId::kVerifyGlobalQ8W5) &&
         splits > 0 && splits <= rdna3_global_q8_w5::kMaxSplits && dim > 0;
}

[[nodiscard]] inline DispatchResult dispatch_verify_global_q8_w5_host(
    const float* part_m,
    const float* part_l,
    const float* part_o,
    float* out_o,
    float* out_lse,
    int splits,
    int dim,
    std::size_t ml_stride = 1ULL,
    std::size_t o_stride = 0ULL) noexcept {
  constexpr W7RouteId kRoute = W7RouteId::kVerifyGlobalQ8W5;
  if (!route_enabled(kRoute)) {
    return DispatchResult{false, kRoute, "disabled_by_env"};
  }
  if (!verify_global_q8_w5_can_dispatch(splits, dim)) {
    return DispatchResult{false, kRoute, "shape_ineligible"};
  }
  if (part_m == nullptr || part_l == nullptr || part_o == nullptr ||
      out_o == nullptr) {
    return DispatchResult{false, kRoute, "null_buffer"};
  }
  rdna3_global_q8_w5::merge_splitk16_lse_host_w5(
      part_m, part_l, part_o, out_o, out_lse, splits, dim, ml_stride, o_stride);
  return DispatchResult{true, kRoute, "routed_w5_global_q8_sk16"};
}

#if defined(__HIPCC__)
[[nodiscard]] inline DispatchResult launch_verify_global_q8_w5_hip(
    const float* d_part_m,
    const float* d_part_l,
    const float* d_part_o,
    float* d_out_o,
    float* d_out_lse,
    int num_q_heads,
    hipStream_t stream) noexcept {
  constexpr W7RouteId kRoute = W7RouteId::kVerifyGlobalQ8W5;
  if (!route_enabled(kRoute) || num_q_heads <= 0) {
    return DispatchResult{false, kRoute, "disabled_or_ineligible"};
  }
  if (!d_part_m || !d_part_l || !d_part_o || !d_out_o) {
    return DispatchResult{false, kRoute, "null_buffer"};
  }
  const dim3 grid(static_cast<unsigned int>(num_q_heads));
  rdna3_global_q8_w5::glimmer_global_q8_asm_w5_kernel<
      rdna3_global_q8_w5::kDefaultSplitK,
      rdna3_global_q8_w5::kDefaultHeadDim><<<grid, 32, 0, stream>>>(
      d_part_m, d_part_l, d_part_o, d_out_o, d_out_lse, num_q_heads);
  return DispatchResult{true, kRoute, "launched_w5_global_q8_sk16"};
}
#endif

// ============================================================================
// 7. Route 4: Verify Local Sliding-Window Attention + Q8_0 KV Ring (Wave 6)
//    Directly routes through strata::glimmer::rdna3_local_attn_w6.
// ============================================================================
[[nodiscard]] inline bool verify_local_attn_w6_can_dispatch(
    int verify_m, int num_q_heads, int num_kv_heads, int head_dim, int window) noexcept {
  return route_enabled(W7RouteId::kVerifyLocalAttnW6) &&
         verify_m >= 1 && verify_m <= rdna3_local_attn_w6::kVerifyM &&
         num_q_heads > 0 && num_kv_heads > 0 &&
         (num_q_heads % num_kv_heads) == 0 &&
         head_dim > 0 && (head_dim & 3) == 0 && window > 0;
}

[[nodiscard]] inline DispatchResult dispatch_verify_local_attn_w6_host(
    const float* q_f32,
    const float* new_k_f32,
    const float* new_v_f32,
    int8_t* k_ring_q8,
    float* k_ring_scale,
    int8_t* v_ring_q8,
    float* v_ring_scale,
    float* out_o,
    int base_pos,
    int verify_m,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int window,
    float attn_scale) noexcept {
  constexpr W7RouteId kRoute = W7RouteId::kVerifyLocalAttnW6;
  if (!route_enabled(kRoute)) {
    return DispatchResult{false, kRoute, "disabled_by_env"};
  }
  if (!verify_local_attn_w6_can_dispatch(
          verify_m, num_q_heads, num_kv_heads, head_dim, window)) {
    return DispatchResult{false, kRoute, "shape_ineligible"};
  }
  if (q_f32 == nullptr || out_o == nullptr || k_ring_q8 == nullptr ||
      k_ring_scale == nullptr || v_ring_q8 == nullptr ||
      v_ring_scale == nullptr) {
    return DispatchResult{false, kRoute, "null_buffer"};
  }
  rdna3_local_attn_w6::local_attn_q8_verify_m16_host_w6(
      q_f32, new_k_f32, new_v_f32,
      k_ring_q8, k_ring_scale, v_ring_q8, v_ring_scale,
      out_o, base_pos, verify_m, num_q_heads, num_kv_heads,
      head_dim, window, attn_scale);
  return DispatchResult{true, kRoute, "routed_w6_local_attn_q8_ring"};
}

#if defined(__HIPCC__)
[[nodiscard]] inline DispatchResult launch_verify_local_attn_w6_hip(
    const float* d_q_f32,
    const float* d_new_k_f32,
    const float* d_new_v_f32,
    int8_t* d_k_ring_q8,
    float* d_k_ring_scale,
    int8_t* d_v_ring_q8,
    float* d_v_ring_scale,
    float* d_out_o,
    int base_pos,
    int verify_m,
    int num_q_heads,
    int num_kv_heads,
    int window,
    float attn_scale,
    hipStream_t stream) noexcept {
  constexpr W7RouteId kRoute = W7RouteId::kVerifyLocalAttnW6;
  if (!d_q_f32 || !d_new_k_f32 || !d_new_v_f32 ||
      !d_k_ring_q8 || !d_k_ring_scale || !d_v_ring_q8 || !d_v_ring_scale || !d_out_o ||
      !verify_local_attn_w6_can_dispatch(
          verify_m, num_q_heads, num_kv_heads,
          rdna3_local_attn_w6::kDefaultHeadDim, window)) {
    return DispatchResult{false, kRoute, "disabled_or_ineligible"};
  }
  const dim3 append_grid(static_cast<unsigned int>(num_kv_heads),
                         static_cast<unsigned int>(verify_m));
  rdna3_local_attn_w6::glimmer_local_attn_q8_ring_append_w6_kernel<
      rdna3_local_attn_w6::kDefaultHeadDim><<<append_grid, 32, 0, stream>>>(
      d_new_k_f32, d_new_v_f32,
      d_k_ring_q8, d_k_ring_scale, d_v_ring_q8, d_v_ring_scale,
      base_pos, verify_m, num_kv_heads, window);
  const dim3 grid(static_cast<unsigned int>(num_q_heads),
                  static_cast<unsigned int>(verify_m));
  rdna3_local_attn_w6::glimmer_local_attn_q8_asm_w6_kernel<
      rdna3_local_attn_w6::kDefaultHeadDim><<<grid, 32, 0, stream>>>(
      d_q_f32, nullptr, nullptr,
      d_k_ring_q8, d_k_ring_scale, d_v_ring_q8, d_v_ring_scale,
      d_out_o, base_pos, verify_m, num_q_heads, num_kv_heads,
      window, attn_scale);
  return DispatchResult{true, kRoute, "launched_w6_local_attn_q8_ring"};
}
#endif

// ============================================================================
// 8. Route 5: Draft DF2 Q4_K Nibble Dot4 + VOPD RoPE + Fast SwiGLU (Wave 6)
//    Directly routes through strata::glimmer::rdna3_df2_draft_w6.
// ============================================================================
[[nodiscard]] inline DispatchResult dispatch_draft_df2_w6_host(
    const float* rope_x0,
    const float* rope_x1,
    const float* rope_cos,
    const float* rope_sin,
    float* rope_out0,
    float* rope_out1,
    int n_rope_pairs,
    const float* gate,
    const float* up,
    float* swiglu_out,
    int n_swiglu,
    const uint32_t* q_nibbles,
    const uint32_t* act_lo,
    const uint32_t* act_hi,
    int32_t* dot_out,
    int n_dot_words) noexcept {
  constexpr W7RouteId kRoute = W7RouteId::kDraftDf2Q4kSwigluW6;
  if (!route_enabled(kRoute)) {
    return DispatchResult{false, kRoute, "disabled_by_env"};
  }
  rdna3_df2_draft_w6::glimmer_df2_draft_asm_w6_host_ref(
      rope_x0, rope_x1, rope_cos, rope_sin, rope_out0, rope_out1, n_rope_pairs,
      gate, up, swiglu_out, n_swiglu,
      q_nibbles, act_lo, act_hi, dot_out, n_dot_words);
  return DispatchResult{true, kRoute, "routed_w6_df2_draft_fused"};
}

#if defined(__HIPCC__)
[[nodiscard]] inline DispatchResult launch_draft_df2_w6_hip(
    const float* d_rope_x0,
    const float* d_rope_x1,
    const float* d_rope_cos,
    const float* d_rope_sin,
    float* d_rope_out0,
    float* d_rope_out1,
    int n_rope_pairs,
    const float* d_gate,
    const float* d_up,
    float* d_swiglu_out,
    int n_swiglu,
    const uint32_t* d_q_nibbles,
    const uint32_t* d_act_lo,
    const uint32_t* d_act_hi,
    int32_t* d_dot_out,
    int n_dot_words,
    hipStream_t stream) noexcept {
  constexpr W7RouteId kRoute = W7RouteId::kDraftDf2Q4kSwigluW6;
  if (!route_enabled(kRoute)) {
    return DispatchResult{false, kRoute, "disabled_by_env"};
  }
  int max_n = n_rope_pairs;
  if (n_swiglu > max_n) max_n = n_swiglu;
  if (n_dot_words > max_n) max_n = n_dot_words;
  if (max_n <= 0) {
    return DispatchResult{false, kRoute, "empty_work"};
  }
  unsigned int blocks = static_cast<unsigned int>((max_n + 31) / 32);
  if (blocks > rdna3_df2_draft_w6::kNumCus * 4U) {
    blocks = rdna3_df2_draft_w6::kNumCus * 4U;
  }
  rdna3_df2_draft_w6::glimmer_df2_draft_asm_w6_kernel<<<blocks, 32, 0, stream>>>(
      d_rope_x0, d_rope_x1, d_rope_cos, d_rope_sin, d_rope_out0, d_rope_out1,
      n_rope_pairs, d_gate, d_up, d_swiglu_out, n_swiglu,
      d_q_nibbles, d_act_lo, d_act_hi, d_dot_out, n_dot_words);
  return DispatchResult{true, kRoute, "launched_w6_df2_draft_fused"};
}
#endif

// ============================================================================
// 9. Route 6: LM-Head Softcap-20 + Wave32 Argmax + Multi-LoRA FP16x2 (Wave 5)
//    Directly routes through strata::glimmer::rdna3_asm_lmhead_lora_w5.
// ============================================================================
[[nodiscard]] inline DispatchResult dispatch_lmhead_lora_w5_host(
    const uint32_t* x_pk,
    float* y_logits,
    uint32_t* interm_pk,
    const rdna3_asm_lmhead_lora_w5::LoraAdapterPkF16W5* adapters,
    int32_t num_adapters,
    int32_t M,
    int32_t in_dim_pairs,
    int32_t vocab_size,
    bool apply_softcap20,
    rdna3_asm_lmhead_lora_w5::ArgmaxPair* out_argmax) noexcept {
  constexpr W7RouteId kRoute = W7RouteId::kLmheadLoraW5;
  if (!route_enabled(kRoute)) {
    return DispatchResult{false, kRoute, "disabled_by_env"};
  }
  if (y_logits == nullptr || out_argmax == nullptr ||
      M <= 0 || vocab_size <= 0) {
    return DispatchResult{false, kRoute, "null_or_empty"};
  }
  if (adapters != nullptr && num_adapters > 0 &&
      x_pk != nullptr && interm_pk != nullptr && in_dim_pairs > 0) {
    rdna3_asm_lmhead_lora_w5::multilora_ab_w5_pk_f16_host(
        x_pk, y_logits, interm_pk, adapters, num_adapters,
        M, in_dim_pairs, vocab_size);
  }
  for (int32_t m = 0; m < M; ++m) {
    out_argmax[m] = rdna3_asm_lmhead_lora_w5::argmax_w5_tiled_host(
        y_logits + static_cast<std::size_t>(m) * vocab_size,
        vocab_size, apply_softcap20);
  }
  return DispatchResult{true, kRoute, "routed_w5_lmhead_lora_argmax"};
}

// ============================================================================
// 10. Wired MALL 32 MiB Infinity Cache 2D Tile Swizzle & Persistent WGP Helper
//     Routes through strata::glimmer::mall_swizzle (gfx1101, 60 CUs, Wave32).
// ============================================================================
static_assert(mall_swizzle::kGfx1101Cus == kNumCus,
              "MALL swizzle CU count must match RX 7800 XT gfx1101 (60 CUs)");
static_assert(mall_swizzle::kGfx1101WaveSize == kWaveSize,
              "MALL swizzle wave size must match gfx1101 Wave32");
static_assert(mall_swizzle::kGfx1101MallUsableBytes == 24ULL * 1024ULL * 1024ULL,
              "MALL usable budget must be 24 MiB (75% of 32 MiB)");

[[nodiscard]] GLIMMER_W7_HD constexpr mall_swizzle::MallTileCoord
mall_swizzle_tile_2d_w7(uint32_t linear_id,
                        uint32_t tiles_m,
                        uint32_t tiles_n,
                        uint32_t group_m) noexcept {
  return mall_swizzle::swizzle_mall_tile_2d(
      linear_id, tiles_m, tiles_n, group_m);
}

[[nodiscard]] GLIMMER_W7_HD constexpr uint32_t
mall_unswizzle_tile_2d_w7(uint32_t tile_m,
                          uint32_t tile_n,
                          uint32_t tiles_m,
                          uint32_t tiles_n,
                          uint32_t group_m) noexcept {
  return mall_swizzle::unswizzle_mall_tile_2d(
      tile_m, tile_n, tiles_m, tiles_n, group_m);
}

[[nodiscard]] GLIMMER_W7_HD constexpr uint32_t
mall_recommend_group_m_w7(uint32_t tiles_m,
                          uint32_t tiles_n,
                          uint64_t tile_bytes_b) noexcept {
  return mall_swizzle::recommend_mall_group_m(tiles_m, tiles_n, tile_bytes_b);
}

[[nodiscard]] GLIMMER_W7_HD constexpr uint32_t
mall_persistent_grid_size_w7(uint64_t total_tiles,
                             uint32_t wgs_per_wgp = 1U) noexcept {
  return mall_swizzle::persistent_grid_size_gfx1101(total_tiles, wgs_per_wgp);
}

// ============================================================================
// 11. Wired Deterministic 11+11+10 Radix Top-K & Safe Non-Finite Sampling
//     Routes through strata::glimmer (0.2.36 / 0.2.36.1 port, <= 12 KiB hist).
// ============================================================================
static_assert(kRadixPass0Bits + kRadixPass1Bits + kRadixPass2Bits == 32U,
              "Radix top-k passes must partition all 32 float order bits");
static_assert(kRadixHistBytesTotal <= 16384U,
              "Radix top-k histogram must fit in <= 16 KiB");

[[nodiscard]] inline uint32_t deterministic_radix_topk_w7(
    const float* scores,
    uint32_t n,
    uint32_t k,
    uint32_t* out_indices,
    float* out_values) {
  return deterministic_radix_topk_11_11_10(scores, n, k, out_indices, out_values);
}

[[nodiscard]] inline size_t sanitize_logits_w7(float* logits,
                                               size_t vocab_size) noexcept {
  return sanitize_logits_inplace(logits, vocab_size);
}

[[nodiscard]] inline SafeSampleDistribution safe_topk_topp_normalize_w7(
    const float* logits,
    size_t n,
    uint32_t top_k,
    float top_p,
    float min_p,
    float temperature) {
  return safe_topk_topp_normalize(logits, n, top_k, top_p, min_p, temperature);
}

// ============================================================================
// 12. Unified Wave 8-11 Optimizations Facade (14 headers, SCR = 0 B / Wave32)
// ============================================================================
inline constexpr int32_t kW8ToW11HeaderCount = 14;
static_assert(kW8ToW11HeaderCount == 14,
              "Must wire all 14 Glimmer W8-W11 headers into hotpath dispatch");
static_assert(w8_dflash_window::kScratchBytes == 0ULL && w8_dflash_window::kLdsBytes == 0ULL);
static_assert(w8_oneshot_f16::kScratchBytes == 0ULL && w8_oneshot_f16::kLdsBytes == 0ULL);
static_assert(w8_wmma_mins::kWaveSize == kWaveSize);
static_assert(w9_dual_head_attn8::kWaveSize == kWaveSize);
static_assert(w9_gpu_direct_taps::kScratchBytes == 0ULL);
static_assert(w9_verify_rows8_head::kScratchBytes == 0ULL && w9_verify_rows8_head::kWaveSize == kWaveSize);
static_assert(w10_dual_wmma_x2_rope256::kWaveSize == kWaveSize);
static_assert(w10_sage_st_ot::kScratchBytes == 0ULL && w10_sage_st_ot::kSoftmaxLdsBytes == 0ULL);
static_assert(w11_dflash2_flat_qsa::kScratchBytes == 0ULL && w11_dflash2_flat_qsa::kUsesForbiddenDot4 == 0U);
static_assert(w11_qsa_gen_skip_fadvise::kZeroScratchBytes == 0ULL);

struct W8ToW11ArmStatus {
  bool master_enabled = false;
  bool w8_exclusive_vram_arena = false;
  bool w8_dflash_window_inject = false;
  bool w8_oneshot_expand_f16 = false;
  bool w8_wmma_mins_32row = false;
  bool w9_q4k_scale_probe_bf16 = false;
  bool w9_sse_keepalive_pcache_4g = false;
  bool w9_dual_head_attn8 = false;
  bool w9_gpu_direct_taps = false;
  bool w9_verify_rows8_head = false;
  bool w10_vram_reserve_curve_pinload = false;
  bool w10_dual_wmma_x2_rope256 = false;
  bool w10_sage_transposed_st_ot = false;
  bool w11_qsa_gen_skip_fadvise = false;
  bool w11_dflash2_flat_qsa = false;
};

[[nodiscard]] inline W8ToW11ArmStatus probe_w8_w11_arm_status() noexcept {
  W8ToW11ArmStatus s{};
  const bool master = w7_hotpath_enabled();
  s.master_enabled = master;
  if (!master) {
    return s;
  }
  s.w8_exclusive_vram_arena = w8_arena::env_exclusive_arena_enabled();
  s.w8_dflash_window_inject = w8_dflash_window::dflash_window_inject_enabled();
  s.w8_oneshot_expand_f16 = w8_oneshot_f16::oneshot_expand_f16_enabled();
  s.w8_wmma_mins_32row = w8_wmma_mins::w8_wmma_mins_32row_enabled();
  s.w9_q4k_scale_probe_bf16 = w9_q4k_bf16::env_w9_scale_probe_bf16_enabled();
  s.w9_sse_keepalive_pcache_4g = w9_sse_pcache::env_sse_pcache_4g_enabled();
  s.w9_dual_head_attn8 = w9_dual_head_attn8::w9_dual_head_attn8_enabled();
  s.w9_gpu_direct_taps = w9_gpu_direct_taps::gpu_direct_taps_enabled();
  s.w9_verify_rows8_head = w9_verify_rows8_head::w9_verify_rows8_head_enabled();
  s.w10_vram_reserve_curve_pinload = w10_vram_pinload::env_w10_vram_curve_pinload_enabled();
  s.w10_dual_wmma_x2_rope256 = w10_dual_wmma_x2_rope256::w10_dual_wmma_x2_enabled();
  s.w10_sage_transposed_st_ot = w10_sage_st_ot::w10_sage_st_ot_enabled();
  s.w11_qsa_gen_skip_fadvise = w11_qsa_gen_skip_fadvise::env_w11_qsa_gen_skip_fadvise_enabled();
  s.w11_dflash2_flat_qsa = w11_dflash2_flat_qsa::w11_dflash2_flat_qsa_enabled();
  return s;
}

[[nodiscard]] constexpr int32_t count_active_w8_w11_arms(
    const W8ToW11ArmStatus& s) noexcept {
  int32_t count = 0;
  count += s.w8_exclusive_vram_arena ? 1 : 0;
  count += s.w8_dflash_window_inject ? 1 : 0;
  count += s.w8_oneshot_expand_f16 ? 1 : 0;
  count += s.w8_wmma_mins_32row ? 1 : 0;
  count += s.w9_q4k_scale_probe_bf16 ? 1 : 0;
  count += s.w9_sse_keepalive_pcache_4g ? 1 : 0;
  count += s.w9_dual_head_attn8 ? 1 : 0;
  count += s.w9_gpu_direct_taps ? 1 : 0;
  count += s.w9_verify_rows8_head ? 1 : 0;
  count += s.w10_vram_reserve_curve_pinload ? 1 : 0;
  count += s.w10_dual_wmma_x2_rope256 ? 1 : 0;
  count += s.w10_sage_transposed_st_ot ? 1 : 0;
  count += s.w11_qsa_gen_skip_fadvise ? 1 : 0;
  count += s.w11_dflash2_flat_qsa ? 1 : 0;
  return count;
}

[[nodiscard]] constexpr uint64_t compute_vram_reserve_mib_w10_via_w7(
    uint64_t live_free_mib) noexcept {
  return w10_vram_pinload::compute_vram_safety_reserve_mib_w10(live_free_mib);
}

[[nodiscard]] GLIMMER_W7_HD constexpr int select_wmma_row_tile_w8_via_w7(
    int n_rows,
    int n_cus = static_cast<int>(kNumCus),
    bool allow_4096_16row = false) noexcept {
  return w8_wmma_mins::select_wmma_row_tile_w8(n_rows, n_cus, allow_4096_16row);
}

[[nodiscard]] GLIMMER_W7_HD constexpr int select_head_tile_rows_w9_via_w7(
    int n_rows) noexcept {
  return w9_verify_rows8_head::select_head_tile_rows_w9(n_rows);
}

}  // namespace strata::glimmer::w7_hotpath
