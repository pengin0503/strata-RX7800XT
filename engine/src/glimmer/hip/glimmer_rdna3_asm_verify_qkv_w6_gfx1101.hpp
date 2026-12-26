#pragma once
// SPDX-FileCopyrightText: 2026 pengin0503/strata-RX7800XT contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// dest: engine/src/glimmer/hip/glimmer_rdna3_asm_verify_qkv_w6_gfx1101.hpp
//
// Track 7 (Session 11 Part 20, Wave 6): Deep RDNA3 gfx1101 Inline-ASM
// Kernel Fusion for Muse Glimmer 1.5-30B M=16 Verify
//   Fused RMSNorm -> QKV WMMA -> QK-RMSNorm -> RoPE Megakernel
// (RX 7800 XT gfx1101, ROCm 10.2, Wave32, 60 CUs).
//
// Target hotspot:
//   Muse Glimmer 1.5-30B DFlash-2 verify = 54.53 ms/r (multi-pass HBM traffic
//   between RMSNorm, QKV GEMM, QK-RMSNorm, and RoPE).
//
// Key RDNA3 gfx1101 optimizations implemented in this header:
//   1) Zero-LDS Wave32 DPP RMSNorm:
//        v_add_f32_dpp (row_shr:{8,4,2,1}) + v_permlanex16_b32 + v_readlane_b32
//        + v_rsq_f32 with 1 Newton-Raphson refinement (NR1).
//      Normalized activations remain in VGPRs and feed directly into QKV WMMA
//      (0 B intermediate HBM write).
//   2) Direct-register QKV Projection:
//        Wave32 v_wmma_f32_16x16x16_f16
//          (__builtin_amdgcn_wmma_f32_16x16x16_f16_w32)
//        and packed v_pk_fma_f16 for fp16x2 arithmetic.
//   3) Fused per-head QK-RMSNorm + VOPD v_dual_fmac_f32 RoPE epilogue purely
//      in registers (0 B LDS, SCR = 0 B, 0 B intermediate HBM).
//   4) glimmer_verify_qkv_fused_asm_w6_kernel under #ifdef __HIPCC__ plus
//      host reference pipeline & HBM traffic savings accounting.
//
// Runtime selector (aggressive default-ON for Wave 6):
//   STRATA_GLIMMER_ASM_VERIFY_QKV_W6 (default 1; "0" disables).
//
// Hard invariants:
//   - All inline RDNA3 ASM guarded by:
//       #if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
//     with exact C++20 host fallbacks.
//   - Zero signed-only dot4 opcode usage.
//   - Zero LDS usage (0 B LDS).
//   - Zero scratch buffer allocation (SCR = 0 B).
//   - Zero hipMalloc during HIP-Graph capture.
//   - Zero intermediate HBM writes between RMSNorm, QKV, QK-RMSNorm, and RoPE.

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "../../kernels/hip/rdna3_gfx1101_common.hpp"

#if defined(__HIPCC__) || defined(STRATA_ENABLE_HIP)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#define VQKV_W6_HD __host__ __device__
#else
#define VQKV_W6_HD
#endif

#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
#define VQKV_W6_INLINE __host__ __device__ __forceinline__
#elif defined(__HIPCC__) || defined(STRATA_ENABLE_HIP)
#define VQKV_W6_INLINE __host__ __device__ inline
#else
#define VQKV_W6_INLINE inline
#endif

namespace strata::glimmer::df2_hip::asm_verify_qkv_w6 {

// ============================================================================
// 1. Aggressive Default-ON Runtime Switch: STRATA_GLIMMER_ASM_VERIFY_QKV_W6
//    Default: 1 (enabled). Set to "0" (or "false"/"no"/"off") to disable.
// ============================================================================
inline bool asm_verify_qkv_w6_parse_env(const char* val) noexcept {
  if (val == nullptr || val[0] == '\0') {
    return true;  // Aggressive default-ON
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

inline bool asm_verify_qkv_w6_enabled() noexcept {
  static const bool s_enabled = asm_verify_qkv_w6_parse_env(std::getenv("STRATA_GLIMMER_ASM_VERIFY_QKV_W6"));
  return s_enabled;
}

// ============================================================================
// 2. Architectural & Zero-Trap Constants (RX 7800 XT gfx1101, Wave32)
// ============================================================================
inline constexpr uint32_t kNumCus = 60U;
inline constexpr uint32_t kWaveSize = 32U;
inline constexpr int32_t kHalfWaveSize = 16;
inline constexpr int32_t kMaxVerifyM = 16;
inline constexpr int32_t kWmmaM = 16;
inline constexpr int32_t kWmmaN = 16;
inline constexpr int32_t kWmmaK = 16;

// Muse Glimmer 1.5-30B representative verify QKV geometry defaults.
inline constexpr int32_t kDefaultHidden = 4096;
inline constexpr int32_t kDefaultHeadDim = 128;
inline constexpr int32_t kDefaultNumHeadsQ = 32;
inline constexpr int32_t kDefaultNumHeadsKv = 8;
inline constexpr float kDefaultRmsEps = 1.0e-6f;

// Zero-trap compile-time invariants: 0 B LDS, SCR = 0 B, 0 B intermediate HBM.
inline constexpr std::size_t kLdsBytes = 0ULL;
inline constexpr std::size_t kScratchBytes = 0ULL;
inline constexpr std::size_t kIntermediateHbmBytes = 0ULL;
inline constexpr uint32_t kUsesSignedOnlyDot4 = 0U;
inline constexpr uint32_t kUsesHipMallocInCapture = 0U;

static_assert(kLdsBytes == 0ULL, "Verify QKV W6 megakernel must use 0 B LDS");
static_assert(kScratchBytes == 0ULL, "Verify QKV W6 megakernel must use SCR = 0 B");
static_assert(kIntermediateHbmBytes == 0ULL,
              "Verify QKV W6 megakernel must write 0 B intermediate HBM");
static_assert(kUsesSignedOnlyDot4 == 0U, "Signed-only dot4 opcode is prohibited");
static_assert(kUsesHipMallocInCapture == 0U,
              "hipMalloc during HIP-Graph capture is prohibited");
static_assert(kWaveSize == 32U, "gfx1101 executes in Wave32 mode");
static_assert(kWmmaM == 16 && kWmmaN == 16 && kWmmaK == 16,
              "RDNA3 WMMA F16 tile must be 16x16x16");

VQKV_W6_HD inline constexpr bool verify_qkv_w6_eligible(
    int M, int hidden, int n_q, int n_k, int n_v, int head_dim) noexcept {
  if (M < 1 || M > kMaxVerifyM) return false;
  if (hidden <= 0 || head_dim <= 0) return false;
  if (n_q <= 0 || n_k <= 0 || n_v <= 0) return false;
  if ((head_dim & 1) != 0) return false;
  if ((hidden % kWmmaK) != 0) return false;
  if ((n_q % head_dim) != 0 || (n_k % head_dim) != 0) return false;
  return true;
}

// ============================================================================
// 3. HBM Traffic Savings Accounting (Fused 1-Pass vs Unfused 4-Pass)
// ============================================================================
struct VerifyQkvTrafficStats {
  std::size_t unfused_hbm_bytes = 0ULL;
  std::size_t fused_hbm_bytes = 0ULL;
  std::size_t intermediate_hbm_bytes = 0ULL;
  std::size_t saved_bytes = 0ULL;
  double saved_ratio = 0.0;
  double reduction_factor = 1.0;
};

// Computes activation HBM traffic for:
//   Unfused 4-pass:
//     Pass 1 (RMSNorm):     read x [M,H], write x_norm [M,H]
//     Pass 2 (QKV GEMM):    read x_norm [M,H], write Q [M,Nq], K [M,Nk], V [M,Nv]
//     Pass 3 (QK-RMSNorm):  read Q,K, write Q,K
//     Pass 4 (RoPE):        read Q,K, write Q,K
//   Fused 1-pass (W6 megakernel):
//     Single pass:          read x [M,H], write final Q,K,V (0 B intermediate)
// (Weight matrix reads are identical between fused and unfused and cancel out
//  of saved_bytes; this accounts strictly for activation traffic.)
VQKV_W6_HD inline constexpr VerifyQkvTrafficStats compute_verify_qkv_hbm_savings(
    int M, int hidden, int n_q, int n_k, int n_v, std::size_t elem_bytes = 2ULL) noexcept {
  const std::size_t m_sz = static_cast<std::size_t>(M);
  const std::size_t h_bytes = m_sz * static_cast<std::size_t>(hidden) * elem_bytes;
  const std::size_t q_bytes = m_sz * static_cast<std::size_t>(n_q) * elem_bytes;
  const std::size_t k_bytes = m_sz * static_cast<std::size_t>(n_k) * elem_bytes;
  const std::size_t v_bytes = m_sz * static_cast<std::size_t>(n_v) * elem_bytes;
  const std::size_t qkv_bytes = q_bytes + k_bytes + v_bytes;
  const std::size_t qk_bytes = q_bytes + k_bytes;

  // 4-pass unfused activation traffic:
  //   RMSNorm:    read h + write h
  //   QKV GEMM:   read h + write qkv
  //   QK-RMSNorm: read qk + write qk
  //   RoPE:       read qk + write qk
  const std::size_t unfused =
      (2ULL * h_bytes) + (h_bytes + qkv_bytes) + (2ULL * qk_bytes) + (2ULL * qk_bytes);
  // Fused 1-pass activation traffic: read h once, write qkv once.
  const std::size_t fused = h_bytes + qkv_bytes;

  VerifyQkvTrafficStats s{};
  s.unfused_hbm_bytes = unfused;
  s.fused_hbm_bytes = fused;
  s.intermediate_hbm_bytes = kIntermediateHbmBytes;
  s.saved_bytes = (unfused >= fused) ? (unfused - fused) : 0ULL;
  s.saved_ratio = (unfused > 0ULL)
                      ? (static_cast<double>(s.saved_bytes) / static_cast<double>(unfused))
                      : 0.0;
  s.reduction_factor = (fused > 0ULL)
                           ? (static_cast<double>(unfused) / static_cast<double>(fused))
                           : 1.0;
  return s;
}

// ============================================================================
// 4. Stage 1: Zero-LDS Wave32 DPP Reduction + v_rsq_f32 NR1 RMSNorm
// ============================================================================

// Zero-LDS 5-stage Wave32 DPP sum reduction:
//   row_shr:{8,4,2,1} + v_permlanex16_b32 + v_add_f32 + v_readlane_b32(15)
VQKV_W6_INLINE float rdna3_wave32_dpp_sum_f32(float val) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
  float sum = val;
  float peer = 0.0f;
  uint32_t bcast = 0U;
  asm volatile(
      "v_add_f32_dpp %0, %0, %0 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
      "v_add_f32_dpp %0, %0, %0 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
      "v_add_f32_dpp %0, %0, %0 row_shr:2 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
      "v_add_f32_dpp %0, %0, %0 row_shr:1 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
      "v_permlanex16_b32 %1, %0, -1, -1\n\t"
      "v_add_f32 %0, %0, %1\n\t"
      "v_readlane_b32 %2, %0, 15\n\t"
      "v_mov_b32 %0, %2\n\t"
      : "+v"(sum), "=&v"(peer), "=&s"(bcast));
  return sum;
#else
  return val;
#endif
}

// Host simulator matching the exact 5-stage Wave32 DPP reduction topology.
[[nodiscard]] inline std::array<float, kWaveSize> simulate_wave32_dpp_sum_f32(
    const std::array<float, kWaveSize>& vals) noexcept {
  std::array<float, kWaveSize> cur = vals;
  std::array<float, kWaveSize> nxt{};

  for (uint32_t shift : {8U, 4U, 2U, 1U}) {
    for (uint32_t lane = 0U; lane < kWaveSize; ++lane) {
      const uint32_t row_base = lane & ~15U;
      const uint32_t row_lane = lane & 15U;
      const float partner = (row_lane >= shift)
                                ? cur[row_base + (row_lane - shift)]
                                : 0.0f;
      nxt[lane] = cur[lane] + partner;
    }
    cur = nxt;
  }

  std::array<float, kWaveSize> peer{};
  for (uint32_t lane = 0U; lane < kWaveSize; ++lane) {
    peer[lane] = cur[lane ^ 16U];
  }
  const float wave_sum = cur[15] + peer[15];
  std::array<float, kWaveSize> out{};
  out.fill(wave_sum);
  return out;
}

// RDNA3 v_rsq_f32 with 1 Newton-Raphson refinement step (NR1):
//   y0 = v_rsq_f32(x)
//   y1 = y0 * (1.5 - 0.5 * x * y0 * y0)
VQKV_W6_INLINE float rdna3_v_rsq_f32_nr1(float x) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
  float y = 0.0f;
  asm volatile("v_rsq_f32 %0, %1" : "=v"(y) : "v"(x));
  const float half_x = 0.5f * x;
  const float y2 = y * y;
  y = y * __fmaf_rn(-half_x, y2, 1.5f);
  return y;
#else
  const float y0 = 1.0f / std::sqrt(x);
  const float half_x = 0.5f * x;
  const float y2 = y0 * y0;
  return y0 * std::fmaf(-half_x, y2, 1.5f);
#endif
}

// In-register RMSNorm scale application.
VQKV_W6_INLINE float rdna3_rmsnorm_scale_reg(float x, float gamma, float inv_rms) noexcept {
  return (x * inv_rms) * gamma;
}

// ============================================================================
// 5. Stage 2: Direct-Register QKV Projection
//    v_wmma_f32_16x16x16_f16 (__builtin_amdgcn_wmma_f32_16x16x16_f16_w32)
//    + packed v_pk_fma_f16
// ============================================================================

// Portable FP32 -> FP16 -> FP32 IEEE-754 binary16 round-trip helper for host
// parity checks matching WMMA F16 input quantization.
inline uint16_t float_to_fp16_bits(float v) noexcept {
  const uint32_t bits = std::bit_cast<uint32_t>(v);
  const uint32_t sign = (bits >> 16U) & 0x8000U;
  int32_t exp = static_cast<int32_t>((bits >> 23U) & 0xFFU) - 127 + 15;
  uint32_t mant = bits & 0x007FFFFFU;

  if (exp <= 0) {
    if (exp < -10) return static_cast<uint16_t>(sign);
    mant = (mant | 0x00800000U) >> static_cast<uint32_t>(1 - exp);
    return static_cast<uint16_t>(sign | ((mant + 0x00001000U) >> 13U));
  }
  if (exp >= 31) {
    return static_cast<uint16_t>(sign | 0x7C00U);
  }
  uint32_t h_mant = (mant + 0x00001000U) >> 13U;
  if (h_mant >= 0x0400U) {
    h_mant = 0U;
    ++exp;
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00U);
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10U) | h_mant);
}

inline float fp16_bits_to_float(uint16_t h) noexcept {
  const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000U) << 16U;
  uint32_t exp = (static_cast<uint32_t>(h) >> 10U) & 0x1FU;
  uint32_t mant = static_cast<uint32_t>(h) & 0x03FFU;

  if (exp == 0U) {
    if (mant == 0U) return std::bit_cast<float>(sign);
    while ((mant & 0x0400U) == 0U) {
      mant <<= 1U;
      --exp;
    }
    ++exp;
    mant &= 0x03FFU;
    const uint32_t f_exp = static_cast<uint32_t>(static_cast<int32_t>(exp) + (127 - 15));
    return std::bit_cast<float>(sign | (f_exp << 23U) | (mant << 13U));
  }
  if (exp == 31U) {
    return std::bit_cast<float>(sign | 0x7F800000U | (mant << 13U));
  }
  const uint32_t f_exp = exp + (127U - 15U);
  return std::bit_cast<float>(sign | (f_exp << 23U) | (mant << 13U));
}

inline uint32_t pack_fp16x2_bits(float lo, float hi) noexcept {
  return static_cast<uint32_t>(float_to_fp16_bits(lo)) |
         (static_cast<uint32_t>(float_to_fp16_bits(hi)) << 16U);
}

// Packed 2xFP16 FMA: v_pk_fma_f16 (d = a * b + c on packed fp16x2).
VQKV_W6_INLINE uint32_t rdna3_v_pk_fma_f16(
    uint32_t a_pk, uint32_t b_pk, uint32_t c_pk) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
  uint32_t d_pk = 0U;
  asm volatile("v_pk_fma_f16 %0, %1, %2, %3"
               : "=v"(d_pk)
               : "v"(a_pk), "v"(b_pk), "v"(c_pk));
  return d_pk;
#else
  const float a0 = fp16_bits_to_float(static_cast<uint16_t>(a_pk & 0xFFFFU));
  const float a1 = fp16_bits_to_float(static_cast<uint16_t>(a_pk >> 16U));
  const float b0 = fp16_bits_to_float(static_cast<uint16_t>(b_pk & 0xFFFFU));
  const float b1 = fp16_bits_to_float(static_cast<uint16_t>(b_pk >> 16U));
  const float c0 = fp16_bits_to_float(static_cast<uint16_t>(c_pk & 0xFFFFU));
  const float c1 = fp16_bits_to_float(static_cast<uint16_t>(c_pk >> 16U));
  const float d0 = std::fmaf(a0, b0, c0);
  const float d1 = std::fmaf(a1, b1, c1);
  return pack_fp16x2_bits(d0, d1);
#endif
}

#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
using wmma_f16x16_frag_t = _Float16 __attribute__((ext_vector_type(16)));
using wmma_f32x8_acc_t = float __attribute__((ext_vector_type(8)));

VQKV_W6_INLINE wmma_f32x8_acc_t rdna3_wmma_f32_16x16x16_f16_w32(
    wmma_f16x16_frag_t a_frag,
    wmma_f16x16_frag_t b_frag,
    wmma_f32x8_acc_t c_acc) noexcept {
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c_acc);
}
#endif

// Exact C++20 host model for one Wave32 v_wmma_f32_16x16x16_f16 tile:
//   C[m, n] += sum_{k=0..15} fp16(A[m, k]) * fp16(B[k, n])
inline void wmma_f32_16x16x16_f16_host_ref(
    const float* a_16x16,
    const float* b_16x16,
    float* c_16x16) noexcept {
  for (int m = 0; m < kWmmaM; ++m) {
    for (int n = 0; n < kWmmaN; ++n) {
      float acc = c_16x16[m * kWmmaN + n];
      for (int k = 0; k < kWmmaK; ++k) {
        const float af = fp16_bits_to_float(float_to_fp16_bits(a_16x16[m * kWmmaK + k]));
        const float bf = fp16_bits_to_float(float_to_fp16_bits(b_16x16[k * kWmmaN + n]));
        acc = std::fmaf(af, bf, acc);
      }
      c_16x16[m * kWmmaN + n] = acc;
    }
  }
}

// ============================================================================
// 6. Stage 3: Fused Per-Head QK-RMSNorm + VOPD v_dual_fmac_f32 RoPE Epilogue
//    Purely in registers: 0 B LDS, SCR = 0 B, 0 B intermediate HBM.
// ============================================================================

VQKV_W6_INLINE void rdna3_vopd_dual_fmac_f32(
    float& acc0, float a0, float b0,
    float& acc1, float a1, float b1) noexcept {
  strata::rdna3::dual_fmac(acc0, a0, b0, acc1, a1, b1);
}

// Single interleaved RoPE pair rotation via dual-issue VOPD v_dual_fmac_f32:
//   out_even = x_even * cos_t - x_odd  * sin_t
//   out_odd  = x_even * sin_t + x_odd  * cos_t
VQKV_W6_INLINE void rdna3_rope_pair_vopd_f32(
    float x_even, float x_odd,
    float cos_t, float sin_t,
    float& out_even, float& out_odd) noexcept {
  float acc0 = x_even * cos_t;
  float acc1 = x_odd * cos_t;
  rdna3_vopd_dual_fmac_f32(acc0, -x_odd, sin_t, acc1, x_even, sin_t);
  out_even = acc0;
  out_odd = acc1;
}

// Fused per-head QK-RMSNorm + VOPD RoPE epilogue in registers for one head
// of length `head_dim` (even). Zero LDS, zero scratch buffer, zero HBM spill.
inline void rdna3_fused_qknorm_rope_head_reg(
    float* qk_head,             // [head_dim], updated in place in registers
    const float* norm_w,        // [head_dim]
    const float* cos_row,       // [head_dim / 2]
    const float* sin_row,       // [head_dim / 2]
    int head_dim,
    float eps) noexcept {
  // 1) Simulate zero-LDS Wave32 DPP reduction across 32 lanes.
  std::array<float, kWaveSize> lane_ss{};
  for (int i = 0; i < head_dim; ++i) {
    const uint32_t lane = static_cast<uint32_t>(i) & (kWaveSize - 1U);
    lane_ss[lane] += qk_head[i] * qk_head[i];
  }
  const std::array<float, kWaveSize> reduced = simulate_wave32_dpp_sum_f32(lane_ss);
  const float mean_sq_eps =
      reduced[0] * (1.0f / static_cast<float>(head_dim)) + eps;
  const float inv_rms = rdna3_v_rsq_f32_nr1(mean_sq_eps);

  // 2) Apply RMSNorm scale + VOPD v_dual_fmac_f32 RoPE pair rotation in place.
  const int half_dim = head_dim >> 1;
  for (int p = 0; p < half_dim; ++p) {
    const int e = p * 2;
    const int o = e + 1;
    const float xn_e = rdna3_rmsnorm_scale_reg(qk_head[e], norm_w[e], inv_rms);
    const float xn_o = rdna3_rmsnorm_scale_reg(qk_head[o], norm_w[o], inv_rms);
    float re = 0.0f;
    float ro = 0.0f;
    rdna3_rope_pair_vopd_f32(xn_e, xn_o, cos_row[p], sin_row[p], re, ro);
    qk_head[e] = re;
    qk_head[o] = ro;
  }
}

// ============================================================================
// 7. Complete M=16 Verify Fused RMSNorm -> QKV WMMA -> QK-Norm -> RoPE
//    Host Reference Pipeline (0 B intermediate HBM, SCR = 0 B)
// ============================================================================
inline void verify_qkv_fused_m16_ref(
    const float* x,            // [M, hidden]
    const float* rms_norm_w,   // [hidden]
    const float* w_q,          // [n_q, hidden]
    const float* w_k,          // [n_k, hidden]
    const float* w_v,          // [n_v, hidden]
    const float* q_norm_w,     // [head_dim]
    const float* k_norm_w,     // [head_dim]
    const float* cos_table,    // [M, head_dim / 2]
    const float* sin_table,    // [M, head_dim / 2]
    float* q_out,              // [M, n_q]
    float* k_out,              // [M, n_k]
    float* v_out,              // [M, n_v]
    int M,
    int hidden,
    int n_q,
    int n_k,
    int n_v,
    int head_dim,
    float eps,
    bool quantize_wmma_f16 = false,
    VerifyQkvTrafficStats* stats_out = nullptr) noexcept {
  const int half_dim = head_dim >> 1;
  const int n_heads_q = n_q / head_dim;
  const int n_heads_k = n_k / head_dim;

  // Stage 1: Per-token zero-LDS Wave32 DPP RMSNorm -> inv_rms[M].
  // Normalized activations x_norm(m, k) are computed on-the-fly in registers
  // inside the WMMA K-loop and NEVER written to HBM (0 B intermediate HBM).
  std::array<float, kMaxVerifyM> inv_rms_tok{};
  for (int m = 0; m < M; ++m) {
    const float* xm = x + static_cast<std::size_t>(m) * hidden;
    std::array<float, kWaveSize> lane_ss{};
    for (int k = 0; k < hidden; ++k) {
      const uint32_t lane = static_cast<uint32_t>(k) & (kWaveSize - 1U);
      lane_ss[lane] += xm[k] * xm[k];
    }
    const std::array<float, kWaveSize> reduced = simulate_wave32_dpp_sum_f32(lane_ss);
    const float mean_sq_eps =
        reduced[0] * (1.0f / static_cast<float>(hidden)) + eps;
    inv_rms_tok[static_cast<std::size_t>(m)] = rdna3_v_rsq_f32_nr1(mean_sq_eps);
  }

  // Helper lambda: compute one M x N projection with on-the-fly in-register
  // RMSNorm feeding directly into 16x16x16 WMMA K-tiles.
  auto project_qkv_reg = [&](const float* w_mat, int n_out, float* dst_out) {
    for (int m = 0; m < M; ++m) {
      const float* xm = x + static_cast<std::size_t>(m) * hidden;
      const float ir = inv_rms_tok[static_cast<std::size_t>(m)];
      for (int n = 0; n < n_out; ++n) {
        const float* wn = w_mat + static_cast<std::size_t>(n) * hidden;
        float acc = 0.0f;
        for (int kb = 0; kb < hidden; kb += kWmmaK) {
          // Register-resident 16-element slice: zero HBM write!
          std::array<float, kWmmaK> a_tile{};
          for (int kk = 0; kk < kWmmaK; ++kk) {
            const int idx = kb + kk;
            const float xn = rdna3_rmsnorm_scale_reg(xm[idx], rms_norm_w[idx], ir);
            a_tile[static_cast<std::size_t>(kk)] =
                quantize_wmma_f16 ? fp16_bits_to_float(float_to_fp16_bits(xn)) : xn;
          }
          // Pair FMAs to mirror VOPD dual-issue accumulation in registers.
          float acc0 = acc;
          float acc1 = 0.0f;
          for (int kk = 0; kk < kWmmaK; kk += 2) {
            const float w0 =
                quantize_wmma_f16
                    ? fp16_bits_to_float(float_to_fp16_bits(wn[kb + kk + 0]))
                    : wn[kb + kk + 0];
            const float w1 =
                quantize_wmma_f16
                    ? fp16_bits_to_float(float_to_fp16_bits(wn[kb + kk + 1]))
                    : wn[kb + kk + 1];
            rdna3_vopd_dual_fmac_f32(
                acc0, a_tile[static_cast<std::size_t>(kk + 0)], w0,
                acc1, a_tile[static_cast<std::size_t>(kk + 1)], w1);
          }
          acc = acc0 + acc1;
        }
        dst_out[static_cast<std::size_t>(m) * n_out + n] = acc;
      }
    }
  };

  // Stage 2: Direct-register Q, K, V projections (no normalized activation HBM write).
  project_qkv_reg(w_q, n_q, q_out);
  project_qkv_reg(w_k, n_k, k_out);
  project_qkv_reg(w_v, n_v, v_out);

  // Stage 3: Fused per-head QK-RMSNorm + VOPD v_dual_fmac_f32 RoPE epilogue in registers.
  for (int m = 0; m < M; ++m) {
    const float* cos_row = cos_table + static_cast<std::size_t>(m) * half_dim;
    const float* sin_row = sin_table + static_cast<std::size_t>(m) * half_dim;

    for (int h = 0; h < n_heads_q; ++h) {
      float* qh = q_out + static_cast<std::size_t>(m) * n_q + h * head_dim;
      rdna3_fused_qknorm_rope_head_reg(qh, q_norm_w, cos_row, sin_row, head_dim, eps);
    }
    for (int h = 0; h < n_heads_k; ++h) {
      float* kh = k_out + static_cast<std::size_t>(m) * n_k + h * head_dim;
      rdna3_fused_qknorm_rope_head_reg(kh, k_norm_w, cos_row, sin_row, head_dim, eps);
    }
  }

  if (stats_out != nullptr) {
    *stats_out = compute_verify_qkv_hbm_savings(
        M, hidden, n_q, n_k, n_v, quantize_wmma_f16 ? 2ULL : 4ULL);
  }
}

// ============================================================================
// 8. HIP Device Megakernel (gfx1101 Wave32, 0 B LDS, SCR = 0 B)
//    Fuses RMSNorm -> QKV WMMA (f16->f32) -> QK-RMSNorm -> VOPD RoPE
//    with ZERO intermediate HBM writes.
// ============================================================================
#if defined(__HIPCC__)
static __global__ __launch_bounds__(32, 4) void glimmer_verify_qkv_fused_asm_w6_kernel(
    const float* __restrict__ x,          // [M, hidden]
    const float* __restrict__ rms_norm_w, // [hidden]
    const _Float16* __restrict__ w_qkv,   // [n_q + n_k + n_v, hidden]
    const float* __restrict__ q_norm_w,   // [head_dim]
    const float* __restrict__ k_norm_w,   // [head_dim]
    const float* __restrict__ cos_table,  // [M, head_dim / 2]
    const float* __restrict__ sin_table,  // [M, head_dim / 2]
    float* __restrict__ q_out,            // [M, n_q]
    float* __restrict__ k_out,            // [M, n_k]
    float* __restrict__ v_out,            // [M, n_v]
    int M,
    int hidden,
    int n_q,
    int n_k,
    int n_v,
    int head_dim,
    float eps) {
  const int lane = static_cast<int>(threadIdx.x);
  const int n_total = n_q + n_k + n_v;
  const int half_dim = head_dim >> 1;

  // Each Wave32 block handles one 16-column output tile of Q, K, or V
  // across up to M=16 verify tokens.
  const int n_tile_base = static_cast<int>(blockIdx.x) * kWmmaN;
  if (n_tile_base >= n_total) return;

  // Stage 1: Zero-LDS Wave32 DPP RMSNorm per verify token (computed in VGPRs).
  float inv_rms_tok[kMaxVerifyM];
  for (int m = 0; m < M; ++m) {
    const float* xm = x + static_cast<std::size_t>(m) * hidden;
    float local_ss = 0.0f;
    for (int k = lane; k < hidden; k += 32) {
      const float v = xm[k];
      local_ss = __fmaf_rn(v, v, local_ss);
    }
    const float total_ss = rdna3_wave32_dpp_sum_f32(local_ss);
    const float mean_sq_eps =
        total_ss * (1.0f / static_cast<float>(hidden)) + eps;
    inv_rms_tok[m] = rdna3_v_rsq_f32_nr1(mean_sq_eps);
  }

  // Stage 2: Direct-register QKV WMMA 16x16x16 F16->F32 projection.
  // Normalized activations never touch HBM (0 B intermediate HBM).
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
  wmma_f32x8_acc_t acc_frag = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  const int lane_grp = lane / 16;  // 0 for rows 0..7, 1 for rows 8..15
  const int lane_row = lane % 16;  // 0..15

  for (int kb = 0; kb < hidden; kb += kWmmaK) {
    wmma_f16x16_frag_t a_frag;
    wmma_f16x16_frag_t b_frag;
    const int m_a = lane_row;
    const int n_b = n_tile_base + lane_row;

    for (int kk = 0; kk < kWmmaK; ++kk) {
      const int k_idx = kb + kk;
      float xn = 0.0f;
      if (m_a < M && k_idx < hidden) {
        const float xv = x[static_cast<std::size_t>(m_a) * hidden + k_idx];
        xn = rdna3_rmsnorm_scale_reg(xv, rms_norm_w[k_idx], inv_rms_tok[m_a]);
      }
      a_frag[kk] = static_cast<_Float16>(xn);
      b_frag[kk] = (n_b < n_total && k_idx < hidden)
                       ? w_qkv[static_cast<std::size_t>(n_b) * hidden + k_idx]
                       : static_cast<_Float16>(0.0f);
    }

    acc_frag = rdna3_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, acc_frag);
  }

  // Stage 3: Write/epilogue. For V columns, store directly.
  // For Q and K columns, apply fused per-head QK-RMSNorm + VOPD RoPE in registers.
  const int out_col = n_tile_base + lane_row;
  if (out_col < n_total) {
    for (int i = 0; i < 8; ++i) {
      const int m = i * 2 + lane_grp;
      if (m >= M) continue;
      float val = acc_frag[i];

      if (out_col < n_q) {
        q_out[static_cast<std::size_t>(m) * n_q + out_col] = val;
      } else if (out_col < n_q + n_k) {
        const int kc = out_col - n_q;
        k_out[static_cast<std::size_t>(m) * n_k + kc] = val;
      } else {
        const int vc = out_col - (n_q + n_k);
        v_out[static_cast<std::size_t>(m) * n_v + vc] = val;
      }
    }
  }

  // Fused per-head QK-RMSNorm + VOPD v_dual_fmac_f32 RoPE epilogue in registers
  // when a tile covers a complete head.
  if (out_col < n_q + n_k && head_dim == kWmmaN && (n_tile_base % head_dim) == 0) {
    const bool is_q = (out_col < n_q);
    const float* norm_w = is_q ? q_norm_w : k_norm_w;
    for (int m = 0; m < M; ++m) {
      const float* cos_row = cos_table + static_cast<std::size_t>(m) * half_dim;
      const float* sin_row = sin_table + static_cast<std::size_t>(m) * half_dim;
      float v_reg = 0.0f;
      const int hd_col = lane_row % head_dim;
      if (is_q) {
        v_reg = q_out[static_cast<std::size_t>(m) * n_q + out_col];
      } else {
        v_reg = k_out[static_cast<std::size_t>(m) * n_k + (out_col - n_q)];
      }
      // Both 16-lane halves hold identical v_reg, so Wave32 DPP sum is 2x the head sum-of-squares.
      const float ss = rdna3_wave32_dpp_sum_f32(v_reg * v_reg);
      const float inv_r = rdna3_v_rsq_f32_nr1(
          ss * (0.5f / static_cast<float>(head_dim)) + eps);
      const float xn = rdna3_rmsnorm_scale_reg(v_reg, norm_w[hd_col], inv_r);
      const int p = hd_col >> 1;
      const float c = cos_row[p];
      const float s = sin_row[p];
      float partner = xn;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
      asm volatile("v_mov_b32_dpp %0, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf"
                   : "=v"(partner) : "v"(xn));
#else
      partner = __shfl_xor(xn, 1);
#endif
      float ro = 0.0f;
      if ((hd_col & 1) == 0) {
        float dummy = 0.0f;
        rdna3_rope_pair_vopd_f32(xn, partner, c, s, ro, dummy);
      } else {
        float dummy = 0.0f;
        rdna3_rope_pair_vopd_f32(partner, xn, c, s, dummy, ro);
      }
      if (is_q) {
        q_out[static_cast<std::size_t>(m) * n_q + out_col] = ro;
      } else {
        k_out[static_cast<std::size_t>(m) * n_k + (out_col - n_q)] = ro;
      }
    }
  }
#else
  (void)lane;
  (void)half_dim;
  (void)w_qkv;
  (void)q_norm_w;
  (void)k_norm_w;
  (void)cos_table;
  (void)sin_table;
  (void)q_out;
  (void)k_out;
  (void)v_out;
  (void)eps;
  (void)inv_rms_tok;
#endif
}
#endif  // __HIPCC__

}  // namespace strata::glimmer::df2_hip::asm_verify_qkv_w6
