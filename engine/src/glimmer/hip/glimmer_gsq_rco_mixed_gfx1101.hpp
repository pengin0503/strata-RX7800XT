#pragma once
// SPDX-FileCopyrightText: 2026 pengin0503/strata-RX7800XT contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// dest: engine/src/glimmer/hip/glimmer_gsq_rco_mixed_gfx1101.hpp
//
// Wave s11p57-s11p58: GSQ-RCO 14-Type Mixed-Precision Wave32 GEMV & Host Reference
// (RX 7800 XT gfx1101, Wave32, strictly opt-in STRATA_GLIMMER_GSQ_RCO_MIXED=1, default 0).
//
// Supports all 8 newly added GSQ-RCO low-bit/mixed quantization formats from
// ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF alongside existing K/IQ types:
//   - IQ1_S   (id=19, qk=256, 50 B)
//   - IQ1_M   (id=29, qk=256, 56 B)
//   - IQ2_XXS (id=16, qk=256, 66 B)
//   - Q2_0    (id=42, qk=64,  18 B)
//   - IQ2_XS  (id=17, qk=256, 74 B)
//   - IQ2_S   (id=22, qk=256, 82 B)
//   - Q2_K    (id=10, qk=256, 84 B)
//   - IQ4_XS  (id=23, qk=256, 136 B)
//
// Wave s11p58 additions:
//   - Complete gfx1101 Wave32 HIP GEMV kernels for all 8 GSQ-RCO types
//     (Q2_0, Q2_K, IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S, IQ1_M, IQ4_XS) with
//     align-2/align-1 safe byte loads and zero LDS / zero static scratch.
//   - Unified launch_gsq_rco_gemv_wave32(mckp::GgmlType, ...) dispatcher.
//   - Host-callable gsq_rco_mixed_dispatch_spec(mckp::GgmlType) descriptor.
//
// Design guarantees:
//   - Opt-in runtime selectors (default OFF):
//       STRATA_GLIMMER_GSQ_RCO_MIXED=0|1 (default: 0)
//       STRATA_GLIMMER_GSQ_RCO_FUSED=0|1 (default: 0)
//   - Strict exact-"1" env parsing (rejects "", "0", "true", "yes", "2").
//   - Zero raw v_dot4_i32_i8 inline ASM.
//   - Zero static scratch pointers or heap allocations on hot path.
//   - Strict pointer, dimension, and qk-divisibility guards.

#ifndef STRATA_ENABLE_HIP
#include "../glimmer_mckp_quant_dispatch.hpp"
#include "../glimmer_quant_dequant.hpp"
#else
// Lightweight enum + quant_spec for HIP TUs (avoids pulling host-only GGML_COMMON_IMPL_CPP).
#include <cstddef>
#include <cstdint>
namespace strata::glimmer::mckp {
enum class GgmlType : int32_t {
  kF32 = 0,
  kF16 = 1,
  kQ4_0 = 2,
  kQ8_0 = 8,
  kQ2_K = 10,
  kQ3_K = 11,
  kQ4_K = 12,
  kQ5_K = 13,
  kQ6_K = 14,
  kIQ2_XXS = 16,
  kIQ2_XS = 17,
  kIQ3_XXS = 18,
  kIQ1_S = 19,
  kIQ3_S = 21,
  kIQ2_S = 22,
  kIQ4_XS = 23,
  kIQ1_M = 29,
  kBF16 = 30,
  kQ2_0 = 42,
  kUnknown = -1,
};
struct QuantSpecLite {
  uint32_t qk = 0U;
  uint32_t block_bytes = 0U;
};
[[nodiscard]] constexpr QuantSpecLite quant_spec(GgmlType t) noexcept {
  switch (t) {
    case GgmlType::kF32:     return {1U, 4U};
    case GgmlType::kF16:     return {1U, 2U};
    case GgmlType::kBF16:    return {1U, 2U};
    case GgmlType::kQ4_0:    return {32U, 18U};
    case GgmlType::kQ8_0:    return {32U, 34U};
    case GgmlType::kQ2_0:    return {64U, 18U};
    case GgmlType::kQ2_K:    return {256U, 84U};
    case GgmlType::kQ3_K:    return {256U, 110U};
    case GgmlType::kQ4_K:    return {256U, 144U};
    case GgmlType::kQ5_K:    return {256U, 176U};
    case GgmlType::kQ6_K:    return {256U, 210U};
    case GgmlType::kIQ1_S:   return {256U, 50U};
    case GgmlType::kIQ1_M:   return {256U, 56U};
    case GgmlType::kIQ2_XXS: return {256U, 66U};
    case GgmlType::kIQ2_XS:  return {256U, 74U};
    case GgmlType::kIQ2_S:   return {256U, 82U};
    case GgmlType::kIQ3_XXS: return {256U, 98U};
    case GgmlType::kIQ3_S:   return {256U, 110U};
    case GgmlType::kIQ4_XS:  return {256U, 136U};
    default:                 return {0U, 0U};
  }
}
}  // namespace strata::glimmer::mckp
#endif

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>

#ifdef STRATA_ENABLE_HIP
#include <hip/hip_runtime.h>
#define GSQ_HD __host__ __device__
#else
#define GSQ_HD
#endif

namespace strata::glimmer::df2_hip::gsq_rco_mixed {

// --- Strictly Opt-In Default-Off Runtime Selectors ---
inline constexpr bool kDefaultGsqRcoMixedEnabled = false;
inline constexpr bool kDefaultGsqRcoFusedEnabled = false;

[[nodiscard]] inline bool parse_strict_opt_in_one(const char* val) noexcept {
  if (val == nullptr) return false;
  return val[0] == '1' && val[1] == '\0';
}

[[nodiscard]] inline bool gsq_rco_mixed_enabled() noexcept {
  static const bool s_enabled = []() noexcept {
    const char* v = std::getenv("STRATA_GLIMMER_GSQ_RCO_MIXED");
    if (v == nullptr) return kDefaultGsqRcoMixedEnabled;
    return parse_strict_opt_in_one(v);
  }();
  return s_enabled;
}

[[nodiscard]] inline bool gsq_rco_fused_enabled() noexcept {
  static const bool s_enabled = []() noexcept {
    const char* v = std::getenv("STRATA_GLIMMER_GSQ_RCO_FUSED");
    if (v == nullptr) return kDefaultGsqRcoFusedEnabled;
    return parse_strict_opt_in_one(v);
  }();
  return s_enabled;
}

// --- Route Classification for GSQ-RCO 14-Type Mixed Precision ---
enum class GsqRcoRoute : uint8_t {
  kReject = 0,
  kExistingNative = 1,   // IQ3_XXS, IQ3_S, Q3_K, Q4_K, Q5_K, Q6_K, Q8_0, F16, BF16, F32
  kGsqRcoMixedWave32 = 2,// Opt-in Wave32 kernel for IQ1_S/IQ1_M/IQ2_XXS/Q2_0/IQ2_XS/IQ2_S/Q2_K/IQ4_XS
  kCpuSafeFallback = 3,  // Default-safe host/CPU fallback when opt-in is OFF
};

[[nodiscard]] constexpr bool is_gsq_rco_new_lowbit_type(mckp::GgmlType type) noexcept {
  switch (type) {
    case mckp::GgmlType::kQ2_K:
    case mckp::GgmlType::kIQ2_XXS:
    case mckp::GgmlType::kIQ2_XS:
    case mckp::GgmlType::kIQ1_S:
    case mckp::GgmlType::kIQ2_S:
    case mckp::GgmlType::kIQ4_XS:
    case mckp::GgmlType::kIQ1_M:
    case mckp::GgmlType::kQ2_0:
      return true;
    default:
      return false;
  }
}

// --- Wave s11p58: Host-Callable Wave32 Dispatch Specification Descriptor ---
struct GsqRcoDispatchSpec {
  mckp::GgmlType type;
  uint16_t block_bytes;
  uint16_t qk;
  bool has_wave32_kernel;
  uint32_t lds_bytes;  // 0 B when reading __device__ LUTs directly via L1/const cache
};

[[nodiscard]] constexpr GsqRcoDispatchSpec gsq_rco_mixed_dispatch_spec(
    mckp::GgmlType type) noexcept {
  switch (type) {
    case mckp::GgmlType::kQ2_0:    return {type,  18U,  64U, true, 0U};
    case mckp::GgmlType::kQ2_K:    return {type,  84U, 256U, true, 0U};
    case mckp::GgmlType::kIQ2_XXS: return {type,  66U, 256U, true, 0U};
    case mckp::GgmlType::kIQ2_XS:  return {type,  74U, 256U, true, 0U};
    case mckp::GgmlType::kIQ2_S:   return {type,  82U, 256U, true, 0U};
    case mckp::GgmlType::kIQ1_S:   return {type,  50U, 256U, true, 0U};
    case mckp::GgmlType::kIQ1_M:   return {type,  56U, 256U, true, 0U};
    case mckp::GgmlType::kIQ4_XS:  return {type, 136U, 256U, true, 0U};
    case mckp::GgmlType::kIQ3_S:   return {type, 110U, 256U, true, 0U};
    case mckp::GgmlType::kQ3_K:    return {type, 110U, 256U, true, 0U};
    default: {
      const auto s = mckp::quant_spec(type);
      return {type, static_cast<uint16_t>(s.block_bytes), static_cast<uint16_t>(s.qk), false, 0U};
    }
  }
}

[[nodiscard]] constexpr GsqRcoRoute select_gsq_rco_route(
    mckp::GgmlType type,
    int32_t n_out,
    int32_t k_dim,
    bool opt_in_enabled = kDefaultGsqRcoMixedEnabled) noexcept {
  const auto spec = mckp::quant_spec(type);
  if (spec.qk == 0U || spec.block_bytes == 0U || n_out <= 0 || k_dim <= 0) {
    return GsqRcoRoute::kReject;
  }
  if ((k_dim % static_cast<int32_t>(spec.qk)) != 0) {
    return GsqRcoRoute::kReject;
  }
  if (is_gsq_rco_new_lowbit_type(type)) {
    return opt_in_enabled ? GsqRcoRoute::kGsqRcoMixedWave32
                          : GsqRcoRoute::kCpuSafeFallback;
  }
  return GsqRcoRoute::kExistingNative;
}

// --- Align-2 / Align-1 Safe Little-Endian Byte Readers ---
GSQ_HD inline uint16_t gsq_read_le_u16(const uint8_t* p) noexcept {
  return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) |
                               static_cast<uint16_t>(static_cast<uint16_t>(p[1]) << 8U));
}

GSQ_HD inline uint32_t gsq_read_le_u32(const uint8_t* p) noexcept {
  return static_cast<uint32_t>(p[0]) |
         (static_cast<uint32_t>(p[1]) << 8U) |
         (static_cast<uint32_t>(p[2]) << 16U) |
         (static_cast<uint32_t>(p[3]) << 24U);
}

#ifndef STRATA_ENABLE_HIP
// --- Host-Callable Reference GEMV for All 14 GSQ-RCO Types ---
// Computes y[n] = dot_f64(dequant(W[n, :]), x[:]) for n in [0, n_out).
[[nodiscard]] inline bool gemv_mixed_host_ref(
    mckp::GgmlType type,
    const uint8_t* w_bytes,
    std::size_t w_total_bytes,
    const float* x,
    float* y,
    int32_t n_out,
    int32_t k_dim) noexcept {
  if (w_bytes == nullptr || x == nullptr || y == nullptr || n_out <= 0 || k_dim <= 0) {
    return false;
  }
  const std::size_t k_sz = static_cast<std::size_t>(k_dim);
  const std::size_t n_sz = static_cast<std::size_t>(n_out);
  const std::size_t rb = mckp::row_bytes(type, k_sz);
  if (rb == 0U) return false;
  if (n_sz > (w_total_bytes / rb)) return false;

  for (std::size_t row = 0; row < n_sz; ++row) {
    float dot = 0.0f;
    if (!quant::vec_dot_quant_f32(type, w_bytes + row * rb, rb, x, k_sz, dot)) {
      return false;
    }
    y[row] = dot;
  }
  return true;
}

// --- Wave s11p59: Host-Callable Batched M-Token GEMM Reference ---
// Computes Y[m, n] = dot_f64(dequant(W[n, :]), X[m, :]) for m in [0, M), n in [0, N).
// Row-major layouts: X is [M, K], Y is [M, N], W is [N, row_bytes(type, K)].
[[nodiscard]] inline bool gemm_mixed_host_ref(
    mckp::GgmlType type,
    const uint8_t* w_bytes,
    std::size_t w_total_bytes,
    const float* x_mat,
    float* y_mat,
    int32_t M,
    int32_t N,
    int32_t K) noexcept {
  if (w_bytes == nullptr || x_mat == nullptr || y_mat == nullptr ||
      M <= 0 || N <= 0 || K <= 0) {
    return false;
  }
  const auto spec = mckp::quant_spec(type);
  if (spec.qk == 0U || spec.block_bytes == 0U ||
      (K % static_cast<int32_t>(spec.qk)) != 0) {
    return false;
  }
  const std::size_t m_sz = static_cast<std::size_t>(M);
  const std::size_t n_sz = static_cast<std::size_t>(N);
  const std::size_t k_sz = static_cast<std::size_t>(K);
  const std::size_t rb = mckp::row_bytes(type, k_sz);
  if (rb == 0U || n_sz > (w_total_bytes / rb)) {
    return false;
  }
  const std::size_t max_sz = std::numeric_limits<std::size_t>::max();
  if (m_sz > (max_sz / k_sz) || m_sz > (max_sz / n_sz)) {
    return false;
  }
  for (std::size_t m = 0; m < m_sz; ++m) {
    if (!gemv_mixed_host_ref(
            type, w_bytes, w_total_bytes,
            x_mat + m * k_sz, y_mat + m * n_sz, N, K)) {
      return false;
    }
  }
  return true;
}
#endif  // !STRATA_ENABLE_HIP

#ifdef STRATA_ENABLE_HIP
// Wave32 warp-reduce sum (gfx1101 native 32-lane wave, zero LDS).
__device__ __forceinline__ float wave32_reduce_sum(float v) noexcept {
  v += __shfl_xor(v, 16, 32);
  v += __shfl_xor(v, 8, 32);
  v += __shfl_xor(v, 4, 32);
  v += __shfl_xor(v, 2, 32);
  v += __shfl_xor(v, 1, 32);
  return v;
}

__device__ __forceinline__ float gsq_fp16_to_f32(uint16_t h) noexcept {
  union { uint16_t u; __half h; } c;
  c.u = h;
  const float v = __half2float(c.h);
  return isfinite(v) ? v : 0.0f;
}

// 1. Wave32 Q2_0 GEMV kernel (18 B / 64 elems, q in {0,1,2,3} -> {-1,0,+1,+2}).
// Each Wave32 (32 lanes) processes 1 output row; 4 waves (128 threads) per block.
__device__ __forceinline__ void gsq_rco_gemv_q2_0_wave32_impl(
    const uint8_t* __restrict__ w_bytes,
    const float* __restrict__ x,
    float* __restrict__ y,
    int32_t n_out,
    int32_t k_dim) {
  const int32_t wave_id = static_cast<int32_t>(threadIdx.x >> 5);
  const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
  const int32_t row = static_cast<int32_t>(blockIdx.x) * 4 + wave_id;
  if (row >= n_out) return;

  const int32_t num_blocks = k_dim / 64;
  const std::size_t row_stride = static_cast<std::size_t>(num_blocks) * 18U;
  const uint8_t* row_ptr = w_bytes + static_cast<std::size_t>(row) * row_stride;

  float acc = 0.0f;
  for (int32_t b = lane; b < num_blocks; b += 32) {
    const uint8_t* blk = row_ptr + static_cast<std::size_t>(b) * 18U;
    const float d = gsq_fp16_to_f32(gsq_read_le_u16(blk));
    const uint8_t* qs = blk + 2;
    const float* xb = x + static_cast<std::size_t>(b) * 64U;
    float bsum = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      const uint8_t byte = qs[j];
      bsum += static_cast<float>(static_cast<int>(byte & 3U) - 1) * xb[j * 4 + 0];
      bsum += static_cast<float>(static_cast<int>((byte >> 2U) & 3U) - 1) * xb[j * 4 + 1];
      bsum += static_cast<float>(static_cast<int>((byte >> 4U) & 3U) - 1) * xb[j * 4 + 2];
      bsum += static_cast<float>(static_cast<int>((byte >> 6U) & 3U) - 1) * xb[j * 4 + 3];
    }
    acc += d * bsum;
  }
  acc = wave32_reduce_sum(acc);
  if (lane == 0) {
    y[row] = isfinite(acc) ? acc : 0.0f;
  }
}

// 2. Wave32 Q2_K GEMV kernel (84 B / 256 elems: scales[16], qs[64], d[2], dmin[2]).
__device__ __forceinline__ void gsq_rco_gemv_q2_k_wave32_impl(
    const uint8_t* __restrict__ w_bytes,
    const float* __restrict__ x,
    float* __restrict__ y,
    int32_t n_out,
    int32_t k_dim) {
  const int32_t wave_id = static_cast<int32_t>(threadIdx.x >> 5);
  const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
  const int32_t row = static_cast<int32_t>(blockIdx.x) * 4 + wave_id;
  if (row >= n_out) return;

  const int32_t nb = k_dim / 256;
  const uint8_t* row_ptr =
      w_bytes + static_cast<std::size_t>(row) * static_cast<std::size_t>(nb) * 84U;
  float acc = 0.0f;
  for (int32_t b = lane; b < nb; b += 32) {
    const uint8_t* blk = row_ptr + static_cast<std::size_t>(b) * 84U;
    const uint8_t* sc = blk;
    const uint8_t* q = blk + 16;
    const float d = gsq_fp16_to_f32(gsq_read_le_u16(blk + 80));
    const float dmin = gsq_fp16_to_f32(gsq_read_le_u16(blk + 82));
    const float* xb = x + static_cast<std::size_t>(b) * 256U;
    int is = 0;
    float bsum = 0.0f;
    for (int n128 = 0; n128 < 256; n128 += 128, q += 32) {
      for (int j = 0, shift = 0; j < 4; ++j, shift += 2) {
        const uint8_t s0 = sc[is++];
        const float dl0 = d * static_cast<float>(s0 & 0x0FU);
        const float ml0 = dmin * static_cast<float>(s0 >> 4U);
        for (int l = 0; l < 16; ++l) {
          bsum += (dl0 * static_cast<float>((q[l] >> shift) & 3U) - ml0) *
                  xb[n128 + j * 32 + l];
        }
        const uint8_t s1 = sc[is++];
        const float dl1 = d * static_cast<float>(s1 & 0x0FU);
        const float ml1 = dmin * static_cast<float>(s1 >> 4U);
        for (int l = 0; l < 16; ++l) {
          bsum += (dl1 * static_cast<float>((q[l + 16] >> shift) & 3U) - ml1) *
                  xb[n128 + j * 32 + 16 + l];
        }
      }
    }
    acc += bsum;
  }
  acc = wave32_reduce_sum(acc);
  if (lane == 0) {
    y[row] = isfinite(acc) ? acc : 0.0f;
  }
}

#ifdef GGML_COMMON_IMPL_HIP
// 3. Wave32 IQ2_XXS GEMV kernel (66 B / 256 elems: d[2], qs[64]).
__device__ __forceinline__ void gsq_rco_gemv_iq2_xxs_wave32_impl(
    const uint8_t* __restrict__ w_bytes,
    const float* __restrict__ x,
    float* __restrict__ y,
    int32_t n_out,
    int32_t k_dim) {
  const int32_t wave_id = static_cast<int32_t>(threadIdx.x >> 5);
  const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
  const int32_t row = static_cast<int32_t>(blockIdx.x) * 4 + wave_id;
  if (row >= n_out) return;

  const int32_t nb = k_dim / 256;
  const uint8_t* row_ptr =
      w_bytes + static_cast<std::size_t>(row) * static_cast<std::size_t>(nb) * 66U;
  float acc = 0.0f;
  for (int32_t b = lane; b < nb; b += 32) {
    const uint8_t* blk = row_ptr + static_cast<std::size_t>(b) * 66U;
    const float d = gsq_fp16_to_f32(gsq_read_le_u16(blk));
    const uint8_t* qs = blk + 2;
    const float* xb = x + static_cast<std::size_t>(b) * 256U;
    float bsum = 0.0f;
    for (int ib32 = 0; ib32 < 8; ++ib32) {
      const uint32_t aux0 = gsq_read_le_u32(qs + ib32 * 8);
      const uint32_t aux1 = gsq_read_le_u32(qs + ib32 * 8 + 4);
      const float db = d * fmaf(static_cast<float>(aux1 >> 28U), 0.25f, 0.125f);
      for (int l = 0; l < 4; ++l) {
        const uint32_t gidx = (aux0 >> (8 * l)) & 0xFFU;
        const uint64_t g64 = iq2xxs_grid[gidx];
        const uint8_t signs = ksigns_iq2xs[(aux1 >> (7 * l)) & 0x7FU];
        const float* xl = xb + ib32 * 32 + l * 8;
        float gsum = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const float mag = static_cast<float>((g64 >> (8 * j)) & 0xFFU);
          gsum += (((signs & kmask_iq2xs[j]) != 0U) ? -mag : mag) * xl[j];
        }
        bsum += db * gsum;
      }
    }
    acc += bsum;
  }
  acc = wave32_reduce_sum(acc);
  if (lane == 0) {
    y[row] = isfinite(acc) ? acc : 0.0f;
  }
}

// 4. Wave32 IQ2_XS GEMV kernel (74 B / 256 elems: d[2], qs[64], scales[8]).
__device__ __forceinline__ void gsq_rco_gemv_iq2_xs_wave32_impl(
    const uint8_t* __restrict__ w_bytes,
    const float* __restrict__ x,
    float* __restrict__ y,
    int32_t n_out,
    int32_t k_dim) {
  const int32_t wave_id = static_cast<int32_t>(threadIdx.x >> 5);
  const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
  const int32_t row = static_cast<int32_t>(blockIdx.x) * 4 + wave_id;
  if (row >= n_out) return;

  const int32_t nb = k_dim / 256;
  const uint8_t* row_ptr =
      w_bytes + static_cast<std::size_t>(row) * static_cast<std::size_t>(nb) * 74U;
  float acc = 0.0f;
  for (int32_t b = lane; b < nb; b += 32) {
    const uint8_t* blk = row_ptr + static_cast<std::size_t>(b) * 74U;
    const float d = gsq_fp16_to_f32(gsq_read_le_u16(blk));
    const uint8_t* qs = blk + 2;
    const uint8_t* sc = blk + 66;
    const float* xb = x + static_cast<std::size_t>(b) * 256U;
    float bsum = 0.0f;
    for (int ib32 = 0; ib32 < 8; ++ib32) {
      const float db0 = d * (0.5f + static_cast<float>(sc[ib32] & 0x0FU)) * 0.25f;
      const float db1 = d * (0.5f + static_cast<float>(sc[ib32] >> 4U)) * 0.25f;
      for (int l = 0; l < 4; ++l) {
        const uint16_t q16 = gsq_read_le_u16(qs + (4 * ib32 + l) * 2);
        const uint64_t g64 = iq2xs_grid[q16 & 511U];
        const uint8_t signs = ksigns_iq2xs[(q16 >> 9U) & 0x7FU];
        const float* xl = xb + ib32 * 32 + l * 8;
        float gsum = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const float mag = static_cast<float>((g64 >> (8 * j)) & 0xFFU);
          gsum += (((signs & kmask_iq2xs[j]) != 0U) ? -mag : mag) * xl[j];
        }
        bsum += ((l < 2) ? db0 : db1) * gsum;
      }
    }
    acc += bsum;
  }
  acc = wave32_reduce_sum(acc);
  if (lane == 0) {
    y[row] = isfinite(acc) ? acc : 0.0f;
  }
}

// 5. Wave32 IQ2_S GEMV kernel (82 B / 256 elems: d[2], qs[32], signs[32], qh[8], scales[8]).
__device__ __forceinline__ void gsq_rco_gemv_iq2_s_wave32_impl(
    const uint8_t* __restrict__ w_bytes,
    const float* __restrict__ x,
    float* __restrict__ y,
    int32_t n_out,
    int32_t k_dim) {
  const int32_t wave_id = static_cast<int32_t>(threadIdx.x >> 5);
  const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
  const int32_t row = static_cast<int32_t>(blockIdx.x) * 4 + wave_id;
  if (row >= n_out) return;

  const int32_t nb = k_dim / 256;
  const uint8_t* row_ptr =
      w_bytes + static_cast<std::size_t>(row) * static_cast<std::size_t>(nb) * 82U;
  float acc = 0.0f;
  for (int32_t b = lane; b < nb; b += 32) {
    const uint8_t* blk = row_ptr + static_cast<std::size_t>(b) * 82U;
    const float d = gsq_fp16_to_f32(gsq_read_le_u16(blk));
    const uint8_t* qs = blk + 2;
    const uint8_t* signs = blk + 34;
    const uint8_t* qh = blk + 66;
    const uint8_t* sc = blk + 74;
    const float* xb = x + static_cast<std::size_t>(b) * 256U;
    float bsum = 0.0f;
    for (int ib32 = 0; ib32 < 8; ++ib32) {
      const float db0 = d * (0.5f + static_cast<float>(sc[ib32] & 0x0FU)) * 0.25f;
      const float db1 = d * (0.5f + static_cast<float>(sc[ib32] >> 4U)) * 0.25f;
      const uint8_t qh_b = qh[ib32];
      for (int l = 0; l < 4; ++l) {
        const uint32_t gidx = static_cast<uint32_t>(qs[ib32 * 4 + l]) |
                              ((static_cast<uint32_t>(qh_b) << (8 - 2 * l)) & 0x300U);
        const uint64_t g64 = iq2s_grid[gidx & 1023U];
        const uint8_t sg = signs[ib32 * 4 + l];
        const float* xl = xb + ib32 * 32 + l * 8;
        float gsum = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const float mag = static_cast<float>((g64 >> (8 * j)) & 0xFFU);
          gsum += (((sg & kmask_iq2xs[j]) != 0U) ? -mag : mag) * xl[j];
        }
        bsum += ((l < 2) ? db0 : db1) * gsum;
      }
    }
    acc += bsum;
  }
  acc = wave32_reduce_sum(acc);
  if (lane == 0) {
    y[row] = isfinite(acc) ? acc : 0.0f;
  }
}

// 6. Wave32 IQ1_S GEMV kernel (50 B / 256 elems: d[2], qs[32], qh[16]; iq1s_grid_gpu[2048]).
__device__ __forceinline__ void gsq_rco_gemv_iq1_s_wave32_impl(
    const uint8_t* __restrict__ w_bytes,
    const float* __restrict__ x,
    float* __restrict__ y,
    int32_t n_out,
    int32_t k_dim) {
  const int32_t wave_id = static_cast<int32_t>(threadIdx.x >> 5);
  const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
  const int32_t row = static_cast<int32_t>(blockIdx.x) * 4 + wave_id;
  if (row >= n_out) return;

  const int32_t nb = k_dim / 256;
  const uint8_t* row_ptr =
      w_bytes + static_cast<std::size_t>(row) * static_cast<std::size_t>(nb) * 50U;
  float acc = 0.0f;
  for (int32_t b = lane; b < nb; b += 32) {
    const uint8_t* blk = row_ptr + static_cast<std::size_t>(b) * 50U;
    const float d = gsq_fp16_to_f32(gsq_read_le_u16(blk));
    const uint8_t* qs = blk + 2;
    const uint8_t* qh = blk + 34;
    const float* xb = x + static_cast<std::size_t>(b) * 256U;
    float bsum = 0.0f;
    for (int ib = 0; ib < 8; ++ib) {
      const uint16_t qh_ib = gsq_read_le_u16(qh + ib * 2);
      const float dl = d * static_cast<float>(2 * static_cast<int>((qh_ib >> 12U) & 7U) + 1);
      const float delta = ((qh_ib & 0x8000U) != 0U) ? -IQ1S_DELTA : IQ1S_DELTA;
      for (int l = 0; l < 4; ++l) {
        const uint32_t gidx = static_cast<uint32_t>(qs[ib * 4 + l]) |
                              ((static_cast<uint32_t>((qh_ib >> (3U * l)) & 7U)) << 8U);
        const uint32_t g32 = iq1s_grid_gpu[gidx & (NGRID_IQ1S - 1U)];
        const float* xl = xb + ib * 32 + l * 8;
        float gsum = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int gv_lo = static_cast<int>((g32 >> (8 * j)) & 0x0FU) - 1;
          const int gv_hi = static_cast<int>((g32 >> (8 * j + 4)) & 0x0FU) - 1;
          gsum += (static_cast<float>(gv_lo) + delta) * xl[j];
          gsum += (static_cast<float>(gv_hi) + delta) * xl[j + 4];
        }
        bsum += dl * gsum;
      }
    }
    acc += bsum;
  }
  acc = wave32_reduce_sum(acc);
  if (lane == 0) {
    y[row] = isfinite(acc) ? acc : 0.0f;
  }
}

// 7. Wave32 IQ1_M GEMV kernel (56 B / 256 elems: qs[32], qh[16], scales[8]; iq1s_grid_gpu[2048]).
__device__ __forceinline__ void gsq_rco_gemv_iq1_m_wave32_impl(
    const uint8_t* __restrict__ w_bytes,
    const float* __restrict__ x,
    float* __restrict__ y,
    int32_t n_out,
    int32_t k_dim) {
  const int32_t wave_id = static_cast<int32_t>(threadIdx.x >> 5);
  const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
  const int32_t row = static_cast<int32_t>(blockIdx.x) * 4 + wave_id;
  if (row >= n_out) return;

  const int32_t nb = k_dim / 256;
  const uint8_t* row_ptr =
      w_bytes + static_cast<std::size_t>(row) * static_cast<std::size_t>(nb) * 56U;
  float acc = 0.0f;
  for (int32_t b = lane; b < nb; b += 32) {
    const uint8_t* blk = row_ptr + static_cast<std::size_t>(b) * 56U;
    const uint8_t* qs = blk;
    const uint8_t* qh = blk + 32;
    const uint16_t sc0 = gsq_read_le_u16(blk + 48);
    const uint16_t sc1 = gsq_read_le_u16(blk + 50);
    const uint16_t sc2 = gsq_read_le_u16(blk + 52);
    const uint16_t sc3 = gsq_read_le_u16(blk + 54);
    const uint16_t sc[4] = {sc0, sc1, sc2, sc3};
    const uint16_t d16 = static_cast<uint16_t>(
        (sc0 >> 12U) | ((sc1 >> 8U) & 0x00F0U) |
        ((sc2 >> 4U) & 0x0F00U) | (sc3 & 0xF000U));
    const float d = gsq_fp16_to_f32(d16);
    const float* xb = x + static_cast<std::size_t>(b) * 256U;
    float bsum = 0.0f;
    for (int ib = 0; ib < 8; ++ib) {
      const uint16_t sw = sc[ib >> 1];
      const int sh = 6 * (ib & 1);
      const float dl1 = d * static_cast<float>(2 * static_cast<int>((sw >> (sh + 0)) & 7U) + 1);
      const float dl2 = d * static_cast<float>(2 * static_cast<int>((sw >> (sh + 3)) & 7U) + 1);
      const uint8_t* ql = qs + ib * 4;
      const uint8_t* qhl = qh + ib * 2;
      const uint32_t idx[4] = {
          static_cast<uint32_t>(ql[0]) | ((static_cast<uint32_t>(qhl[0]) << 8U) & 0x700U),
          static_cast<uint32_t>(ql[1]) | ((static_cast<uint32_t>(qhl[0]) << 4U) & 0x700U),
          static_cast<uint32_t>(ql[2]) | ((static_cast<uint32_t>(qhl[1]) << 8U) & 0x700U),
          static_cast<uint32_t>(ql[3]) | ((static_cast<uint32_t>(qhl[1]) << 4U) & 0x700U),
      };
      const float delta[4] = {
          ((qhl[0] & 0x08U) != 0U) ? -IQ1M_DELTA : IQ1M_DELTA,
          ((qhl[0] & 0x80U) != 0U) ? -IQ1M_DELTA : IQ1M_DELTA,
          ((qhl[1] & 0x08U) != 0U) ? -IQ1M_DELTA : IQ1M_DELTA,
          ((qhl[1] & 0x80U) != 0U) ? -IQ1M_DELTA : IQ1M_DELTA,
      };
      for (int l = 0; l < 4; ++l) {
        const uint32_t g32 = iq1s_grid_gpu[idx[l] & (NGRID_IQ1S - 1U)];
        const float* xl = xb + ib * 32 + l * 8;
        float gsum = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int gv_lo = static_cast<int>((g32 >> (8 * j)) & 0x0FU) - 1;
          const int gv_hi = static_cast<int>((g32 >> (8 * j + 4)) & 0x0FU) - 1;
          gsum += (static_cast<float>(gv_lo) + delta[l]) * xl[j];
          gsum += (static_cast<float>(gv_hi) + delta[l]) * xl[j + 4];
        }
        bsum += ((l < 2) ? dl1 : dl2) * gsum;
      }
    }
    acc += bsum;
  }
  acc = wave32_reduce_sum(acc);
  if (lane == 0) {
    y[row] = isfinite(acc) ? acc : 0.0f;
  }
}

// 8. Wave32 IQ4_XS GEMV kernel (136 B / 256 elems: d[2], scales_h[2], scales_l[4], qs[128]).
__device__ __forceinline__ void gsq_rco_gemv_iq4_xs_wave32_impl(
    const uint8_t* __restrict__ w_bytes,
    const float* __restrict__ x,
    float* __restrict__ y,
    int32_t n_out,
    int32_t k_dim) {
  const int32_t wave_id = static_cast<int32_t>(threadIdx.x >> 5);
  const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
  const int32_t row = static_cast<int32_t>(blockIdx.x) * 4 + wave_id;
  if (row >= n_out) return;

  const int32_t nb = k_dim / 256;
  const uint8_t* row_ptr =
      w_bytes + static_cast<std::size_t>(row) * static_cast<std::size_t>(nb) * 136U;
  float acc = 0.0f;
  for (int32_t b = lane; b < nb; b += 32) {
    const uint8_t* blk = row_ptr + static_cast<std::size_t>(b) * 136U;
    const float d = gsq_fp16_to_f32(gsq_read_le_u16(blk));
    const uint16_t scales_h = gsq_read_le_u16(blk + 2);
    const uint8_t* scales_l = blk + 4;
    const uint8_t* qs = blk + 8;
    const float* xb = x + static_cast<std::size_t>(b) * 256U;
    float bsum = 0.0f;
    for (int ib = 0; ib < 8; ++ib) {
      const int ls = ((scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0F) |
                     (((scales_h >> (2 * ib)) & 3) << 4);
      const float dl = d * static_cast<float>(ls - 32);
      const uint8_t* q = qs + ib * 16;
      const float* xl = xb + ib * 32;
      float gsum = 0.0f;
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        gsum += static_cast<float>(kvalues_iq4nl[q[j] & 0x0FU]) * xl[j];
        gsum += static_cast<float>(kvalues_iq4nl[q[j] >> 4U]) * xl[j + 16];
      }
      bsum += dl * gsum;
    }
    acc += bsum;
  }
  acc = wave32_reduce_sum(acc);
  if (lane == 0) {
    y[row] = isfinite(acc) ? acc : 0.0f;
  }
}

// 9. Wave32 Q3_K GEMV kernel (110 B / 256 elems: hmask[32], qs[64], scales[12], d[2]).
__device__ __forceinline__ void gsq_rco_gemv_q3_k_wave32_impl(
    const uint8_t* __restrict__ w_bytes,
    const float* __restrict__ x,
    float* __restrict__ y,
    int32_t n_out,
    int32_t k_dim) {
  const int32_t wave_id = static_cast<int32_t>(threadIdx.x >> 5);
  const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
  const int32_t row = static_cast<int32_t>(blockIdx.x) * 4 + wave_id;
  if (row >= n_out) return;

  const int32_t nb = k_dim / 256;
  const uint8_t* row_ptr =
      w_bytes + static_cast<std::size_t>(row) * static_cast<std::size_t>(nb) * 110U;
  float acc = 0.0f;
  for (int32_t b = lane; b < nb; b += 32) {
    const uint8_t* blk = row_ptr + static_cast<std::size_t>(b) * 110U;
    const uint8_t* hmask = blk;
    const uint8_t* qs = blk + 32;
    const uint8_t* sc_raw = blk + 96;
    const float d = gsq_fp16_to_f32(gsq_read_le_u16(blk + 108));
    const uint32_t kmask1 = 0x03030303U;
    const uint32_t kmask2 = 0x0F0F0F0FU;
    const uint32_t aux0 = gsq_read_le_u32(sc_raw + 0);
    const uint32_t aux1 = gsq_read_le_u32(sc_raw + 4);
    const uint32_t aux2 = gsq_read_le_u32(sc_raw + 8);
    const uint32_t sc_words[4] = {
        (aux0 & kmask2) | (((aux2 >> 0U) & kmask1) << 4U),
        (aux1 & kmask2) | (((aux2 >> 2U) & kmask1) << 4U),
        ((aux0 >> 4U) & kmask2) | (((aux2 >> 4U) & kmask1) << 4U),
        ((aux1 >> 4U) & kmask2) | (((aux2 >> 6U) & kmask1) << 4U),
    };
    const float* xb = x + static_cast<std::size_t>(b) * 256U;
    float bsum = 0.0f;
    for (int ks = 0; ks < 16; ++ks) {
      const int32_t sc_i =
          static_cast<int32_t>((sc_words[ks >> 2] >> ((ks & 3) * 8)) & 0xFFU) - 32;
      const float dl = d * static_cast<float>(sc_i);
      const int k_off = ks * 16;
      const int half128 = k_off >> 7;
      const int within128 = k_off & 127;
      const int shift_q = (within128 >> 5) * 2;
      const int q_off = half128 * 32 + (within128 & 31);
      const uint8_t hm_bit = static_cast<uint8_t>(1U << (half128 * 4 + (within128 >> 5)));
      const float* xl = xb + k_off;
      float gsum = 0.0f;
#pragma unroll
      for (int e = 0; e < 16; ++e) {
        const int idx = q_off + e;
        const int32_t low2 = static_cast<int32_t>((qs[idx] >> shift_q) & 3U);
        const int32_t high = ((hmask[idx & 31] & hm_bit) != 0U) ? 0 : 4;
        gsum += static_cast<float>(low2 - high) * xl[e];
      }
      bsum += dl * gsum;
    }
    acc += bsum;
  }
  acc = wave32_reduce_sum(acc);
  if (lane == 0) {
    y[row] = isfinite(acc) ? acc : 0.0f;
  }
}

// 10. Wave32 IQ3_S GEMV kernel (110 B / 256 elems: d[2], qs[64], qh[8], signs[32], scales[4]).
__device__ __forceinline__ void gsq_rco_gemv_iq3_s_wave32_impl(
    const uint8_t* __restrict__ w_bytes,
    const float* __restrict__ x,
    float* __restrict__ y,
    int32_t n_out,
    int32_t k_dim) {
  const int32_t wave_id = static_cast<int32_t>(threadIdx.x >> 5);
  const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
  const int32_t row = static_cast<int32_t>(blockIdx.x) * 4 + wave_id;
  if (row >= n_out) return;

  const int32_t nb = k_dim / 256;
  const uint8_t* row_ptr =
      w_bytes + static_cast<std::size_t>(row) * static_cast<std::size_t>(nb) * 110U;
  float acc = 0.0f;
  for (int32_t b = lane; b < nb; b += 32) {
    const uint8_t* blk = row_ptr + static_cast<std::size_t>(b) * 110U;
    const float d = gsq_fp16_to_f32(gsq_read_le_u16(blk));
    const uint8_t* qs = blk + 2;
    const uint8_t* qh = blk + 66;
    const uint8_t* signs = blk + 74;
    const uint8_t* scales = blk + 106;
    const float* xb = x + static_cast<std::size_t>(b) * 256U;
    float bsum = 0.0f;
    for (int ib32 = 0; ib32 < 8; ++ib32) {
      const uint8_t sc_byte = scales[ib32 >> 1];
      const int32_t sc_nib = ((ib32 & 1) == 0) ? static_cast<int32_t>(sc_byte & 0x0FU)
                                               : static_cast<int32_t>(sc_byte >> 4U);
      const float db = d * static_cast<float>(1 + 2 * sc_nib);
      const uint8_t qh_b = qh[ib32];
      for (int l = 0; l < 4; ++l) {
        const uint8_t sign_b = signs[ib32 * 4 + l];
        const uint32_t idx1 =
            static_cast<uint32_t>(qs[ib32 * 8 + 2 * l]) |
            ((static_cast<uint32_t>(qh_b) << (8 - 2 * l)) & 256U);
        const uint32_t idx2 =
            static_cast<uint32_t>(qs[ib32 * 8 + 2 * l + 1]) |
            ((static_cast<uint32_t>(qh_b) << (7 - 2 * l)) & 256U);
        const uint32_t g1 = iq3s_grid[idx1 & 511U];
        const uint32_t g2 = iq3s_grid[idx2 & 511U];
        const float* xl = xb + ib32 * 32 + l * 8;
        float gsum = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float mag = static_cast<float>((g1 >> (8 * j)) & 0xFFU);
          gsum += (((sign_b & (1U << j)) != 0U) ? -mag : mag) * xl[j];
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float mag = static_cast<float>((g2 >> (8 * j)) & 0xFFU);
          gsum += (((sign_b & (1U << (j + 4))) != 0U) ? -mag : mag) * xl[j + 4];
        }
        bsum += db * gsum;
      }
    }
    acc += bsum;
  }
  acc = wave32_reduce_sum(acc);
  if (lane == 0) {
    y[row] = isfinite(acc) ? acc : 0.0f;
  }
}

#endif  // GGML_COMMON_IMPL_HIP


// ============================================================================
// M-Batched FP16 WMMA GEMM for GSQ-RCO 10 mixed types (16 K values decode)
// ============================================================================
using gsq_wmma_h16 = _Float16 __attribute__((ext_vector_type(16)));
using gsq_wmma_f8 = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ __half2 gsq_h2_sub1024(uint32_t raw) {
  union { __half2 h; uint32_t u; } a;
  a.u = raw;
  return __hsub2(a.h, __half2half2(__ushort_as_half(0x6400u)));
}

__device__ __forceinline__ __half2 gsq_h2_mag2(uint32_t g, int pair) {
  uint32_t raw;
  if (pair == 0) {
    raw = 0x64006400u | (g & 0xFFu) | ((g & 0xFF00u) << 8U);
  } else {
    raw = 0x64006400u | ((g >> 16U) & 0xFFu) | ((g >> 8U) & 0x00FF0000u);
  }
  return gsq_h2_sub1024(raw);
}

__device__ __forceinline__ __half2 gsq_h2_nib2(uint32_t g, int shift) {
  const uint32_t raw = 0x64006400u | ((g >> shift) & 0x0Fu) |
                       (((g >> (shift + 8)) & 0x0Fu) << 16U);
  return gsq_h2_sub1024(raw);
}

__device__ __forceinline__ __half2 gsq_h2_scale_sign(__half2 mag, uint32_t signmask,
                                                     __half2 scale) {
  union { __half2 h; uint32_t u; } x;
  x.h = mag;
  x.u ^= signmask;
  return __hmul2(x.h, scale);
}

__device__ __forceinline__ __half2 gsq_h2_raw_scale_sign(uint32_t rawh, uint32_t signmask,
                                                         __half2 scale) {
  union { __half2 h; uint32_t u; } x;
  x.u = rawh ^ signmask;
  return __hmul2(x.h, scale);
}

__device__ __forceinline__ uint32_t gsq_sign_mask2(unsigned bits0, unsigned bits1) {
  return ((bits0 & 1u) << 15U) | ((bits0 & 2u) << 30U) |
         ((bits1 & 1u) << 14U) | ((bits1 & 2u) << 29U);
}

__device__ __forceinline__ gsq_wmma_h16 gsq_shfl_xor16_half16(gsq_wmma_h16 v) noexcept {
  union { gsq_wmma_h16 h; uint32_t u[8]; } src, dst;
  src.h = v;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    dst.u[i] = static_cast<uint32_t>(__builtin_amdgcn_permlanex16(
        static_cast<int>(src.u[i]), static_cast<int>(src.u[i]),
        0x76543210u, 0xfedcba98u, false, false));
#else
    dst.u[i] = static_cast<uint32_t>(__shfl_xor(static_cast<int>(src.u[i]), 16, 32));
#endif
  }
  return dst.h;
}

template <int TYPE>
__device__ __forceinline__ void gsq_wmma_decode16(
    const uint8_t* __restrict__ blk, int k_off, gsq_wmma_h16& out,
    const uint8_t* __restrict__ s_lut, const uint8_t* __restrict__ s_ksign,
    const _Float16* __restrict__ s_iq4) noexcept;

template <>
__device__ __forceinline__ void gsq_wmma_decode16<42>(
    const uint8_t* __restrict__ blk, int k_off, gsq_wmma_h16& out,
    const uint8_t* __restrict__ s_lut, const uint8_t* __restrict__ s_ksign,
    const _Float16* __restrict__ s_iq4) noexcept {
  // Q2_0: 4 sub-blocks of 64 elems (18 B each) per 256-elem macro-block.
  const int sub = k_off >> 6;
  const int off = k_off & 63;
  const uint8_t* b2 = blk + static_cast<size_t>(sub) * 18U;
  const float d = gsq_fp16_to_f32(gsq_read_le_u16(b2));
  const uint32_t w = static_cast<uint32_t>(gsq_read_le_u16(b2 + 2 + (off >> 2))) |
                     (static_cast<uint32_t>(gsq_read_le_u16(b2 + 4 + (off >> 2))) << 16);
  const __half2 d2 = __half2half2(__float2half(d));
  const __half2 m1 = __half2half2(__float2half(-1.0f));
  union { gsq_wmma_h16 h; __half2 h2[8]; } u;
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const float f0 = static_cast<float>(static_cast<int>((w >> (4 * e)) & 3U) - 1);
    const float f1 = static_cast<float>(static_cast<int>((w >> (4 * e + 2)) & 3U) - 1);
    u.h2[e] = __hmul2(__halves2half2(__float2half(f0), __float2half(f1)), d2);
  }
  out = u.h;
  (void)m1;
}

template <>
__device__ __forceinline__ void gsq_wmma_decode16<10>(
    const uint8_t* __restrict__ blk, int k_off, gsq_wmma_h16& out,
    const uint8_t* __restrict__ s_lut, const uint8_t* __restrict__ s_ksign,
    const _Float16* __restrict__ s_iq4) noexcept {
  // Q2_K: scales[16]@0, qs[64]@16, d@80, dmin@82.
  const float d = gsq_fp16_to_f32(gsq_read_le_u16(blk + 80));
  const float minv = gsq_fp16_to_f32(gsq_read_le_u16(blk + 82));
  const int n128 = k_off >> 7;
  const int within = k_off & 127;
  const int j = within >> 5;
  const int which = (within >> 4) & 1;
  const uint8_t sbyte = blk[n128 * 8 + j * 2 + which];
  const float dl = d * static_cast<float>(sbyte & 0x0FU);
  const float ml = minv * static_cast<float>(sbyte >> 4);
  const uint8_t* qp = blk + 16 + n128 * 32 + (which ? 16 : 0);
  const uint32_t qw[4] = {
      gsq_read_le_u32(qp), gsq_read_le_u32(qp + 4),
      gsq_read_le_u32(qp + 8), gsq_read_le_u32(qp + 12)};
  const int shift = 2 * j;
#pragma unroll
  for (int e = 0; e < 16; ++e) {
    const int code = static_cast<int>((qw[e >> 2] >> (8 * (e & 3) + shift)) & 3U);
    out[e] = static_cast<_Float16>(dl * static_cast<float>(code) - ml);
  }
}

template <>
__device__ __forceinline__ void gsq_wmma_decode16<16>(
    const uint8_t* __restrict__ blk, int k_off, gsq_wmma_h16& out,
    const uint8_t* __restrict__ s_lut, const uint8_t* __restrict__ s_ksign,
    const _Float16* __restrict__ s_iq4) noexcept {
  // IQ2_XXS (half2 packed + shared LUT): d@0, qs[64]@2.
  const uint64_t* lut64 = reinterpret_cast<const uint64_t*>(s_lut);
  const float d = gsq_fp16_to_f32(gsq_read_le_u16(blk));
  const int ib32 = k_off >> 5;
  const int is_hi = (k_off >> 4) & 1;
  const int l0 = is_hi * 2;
  const uint32_t aux0 = gsq_read_le_u32(blk + 2 + ib32 * 8);
  const uint32_t aux1 = gsq_read_le_u32(blk + 2 + ib32 * 8 + 4);
  const float db = d * fmaf(static_cast<float>(aux1 >> 28U), 0.25f, 0.125f);
  const __half2 sc2 = __half2half2(__float2half(db));
  union { gsq_wmma_h16 h; __half2 h2[8]; } u;
#pragma unroll
  for (int q = 0; q < 2; ++q) {
    const int l = l0 + q;
    const uint64_t g64 = lut64[(aux0 >> (8 * l)) & 0xFFU];
    const uint32_t sg = static_cast<uint32_t>(s_ksign[(aux1 >> (7 * l)) & 0x7FU]);
    const uint32_t glo = static_cast<uint32_t>(g64);
    const uint32_t ghi = static_cast<uint32_t>(g64 >> 32);
    u.h2[q * 4 + 0] = gsq_h2_scale_sign(gsq_h2_mag2(glo, 0), ((sg & 1U) << 15) | ((sg & 2U) << 30), sc2);
    u.h2[q * 4 + 1] = gsq_h2_scale_sign(gsq_h2_mag2(glo, 1), ((sg & 4U) << 13) | ((sg & 8U) << 28), sc2);
    u.h2[q * 4 + 2] = gsq_h2_scale_sign(gsq_h2_mag2(ghi, 0), ((sg & 16U) << 11) | ((sg & 32U) << 26), sc2);
    u.h2[q * 4 + 3] = gsq_h2_scale_sign(gsq_h2_mag2(ghi, 1), ((sg & 64U) << 9) | ((sg & 128U) << 24), sc2);
  }
  out = u.h;
}

template <>
__device__ __forceinline__ void gsq_wmma_decode16<17>(
    const uint8_t* __restrict__ blk, int k_off, gsq_wmma_h16& out,
    const uint8_t* __restrict__ s_lut, const uint8_t* __restrict__ s_ksign,
    const _Float16* __restrict__ s_iq4) noexcept {
  // IQ2_XS (half2 packed + shared LUT): d@0, qs[64]@2, scales[8]@66.
  const uint64_t* lut64 = reinterpret_cast<const uint64_t*>(s_lut);
  const float d = gsq_fp16_to_f32(gsq_read_le_u16(blk));
  const int ib32 = k_off >> 5;
  const int is_hi = (k_off >> 4) & 1;
  const int l0 = is_hi * 2;
  const uint8_t sbyte = blk[66 + ib32];
  const int snib = is_hi ? (sbyte >> 4U) : (sbyte & 0x0FU);
  const __half2 sc2 = __half2half2(__float2half(d * fmaf(static_cast<float>(snib), 0.25f, 0.125f)));
  const uint32_t qw = gsq_read_le_u32(blk + 2 + (4 * ib32 + l0) * 2);
  union { gsq_wmma_h16 h; __half2 h2[8]; } u;
#pragma unroll
  for (int q = 0; q < 2; ++q) {
    const uint32_t q16 = (qw >> (16 * q)) & 0xFFFFU;
    const uint64_t g64 = lut64[q16 & 511U];
    const uint32_t sg = static_cast<uint32_t>(s_ksign[(q16 >> 9) & 0x7FU]);
    const uint32_t glo = static_cast<uint32_t>(g64);
    const uint32_t ghi = static_cast<uint32_t>(g64 >> 32);
    u.h2[q * 4 + 0] = gsq_h2_scale_sign(gsq_h2_mag2(glo, 0), ((sg & 1U) << 15) | ((sg & 2U) << 30), sc2);
    u.h2[q * 4 + 1] = gsq_h2_scale_sign(gsq_h2_mag2(glo, 1), ((sg & 4U) << 13) | ((sg & 8U) << 28), sc2);
    u.h2[q * 4 + 2] = gsq_h2_scale_sign(gsq_h2_mag2(ghi, 0), ((sg & 16U) << 11) | ((sg & 32U) << 26), sc2);
    u.h2[q * 4 + 3] = gsq_h2_scale_sign(gsq_h2_mag2(ghi, 1), ((sg & 64U) << 9) | ((sg & 128U) << 24), sc2);
  }
  out = u.h;
}

template <>
__device__ __forceinline__ void gsq_wmma_decode16<22>(
    const uint8_t* __restrict__ blk, int k_off, gsq_wmma_h16& out,
    const uint8_t* __restrict__ s_lut, const uint8_t* __restrict__ s_ksign,
    const _Float16* __restrict__ s_iq4) noexcept {
  // IQ2_S (half2 packed + shared LUT): d@0, qs[32]@2, signs[32]@34, qh[8]@66, sc[8]@74.
  const uint64_t* lut64 = reinterpret_cast<const uint64_t*>(s_lut);
  const float d = gsq_fp16_to_f32(gsq_read_le_u16(blk));
  const int ib32 = k_off >> 5;
  const int is_hi = (k_off >> 4) & 1;
  const int l0 = is_hi * 2;
  const uint8_t sc = blk[74 + ib32];
  const int snib = is_hi ? (sc >> 4U) : (sc & 0x0FU);
  const __half2 sc2 = __half2half2(__float2half(d * fmaf(static_cast<float>(snib), 0.25f, 0.125f)));
  const uint8_t qh_b = blk[66 + ib32];
  const uint16_t qws = gsq_read_le_u16(blk + 2 + ib32 * 4 + l0);
  const uint16_t sgs = gsq_read_le_u16(blk + 34 + ib32 * 4 + l0);
  union { gsq_wmma_h16 h; __half2 h2[8]; } u;
#pragma unroll
  for (int q = 0; q < 2; ++q) {
    const int l = l0 + q;
    const uint32_t gidx = static_cast<uint32_t>((qws >> (8 * q)) & 0xFFU) |
                          ((static_cast<uint32_t>((qh_b >> (2 * l)) & 3U)) << 8);
    const uint64_t g64 = lut64[gidx & 1023U];
    const uint32_t sg = static_cast<uint32_t>((sgs >> (8 * q)) & 0xFFU);
    const uint32_t glo = static_cast<uint32_t>(g64);
    const uint32_t ghi = static_cast<uint32_t>(g64 >> 32);
    u.h2[q * 4 + 0] = gsq_h2_scale_sign(gsq_h2_mag2(glo, 0), ((sg & 1U) << 15) | ((sg & 2U) << 30), sc2);
    u.h2[q * 4 + 1] = gsq_h2_scale_sign(gsq_h2_mag2(glo, 1), ((sg & 4U) << 13) | ((sg & 8U) << 28), sc2);
    u.h2[q * 4 + 2] = gsq_h2_scale_sign(gsq_h2_mag2(ghi, 0), ((sg & 16U) << 11) | ((sg & 32U) << 26), sc2);
    u.h2[q * 4 + 3] = gsq_h2_scale_sign(gsq_h2_mag2(ghi, 1), ((sg & 64U) << 9) | ((sg & 128U) << 24), sc2);
  }
  out = u.h;
}

template <>
__device__ __forceinline__ void gsq_wmma_decode16<19>(
    const uint8_t* __restrict__ blk, int k_off, gsq_wmma_h16& out,
    const uint8_t* __restrict__ s_lut, const uint8_t* __restrict__ s_ksign,
    const _Float16* __restrict__ s_iq4) noexcept {
  // IQ1_S (half2 packed + shared LUT): d@0, qs[32]@2, qh[16]@34.
  const uint32_t* lut32 = reinterpret_cast<const uint32_t*>(s_lut);
  const float d = gsq_fp16_to_f32(gsq_read_le_u16(blk));
  const int ib = k_off >> 5;
  const int is_hi = (k_off >> 4) & 1;
  const int l0 = is_hi * 2;
  const uint16_t qh_ib = gsq_read_le_u16(blk + 34 + ib * 2);
  // Wave s11p62: Fold (nib + delta - 1) * dl into single __hfma2 (v_pk_fma_f16).
  const float dl_f = d * static_cast<float>(2 * static_cast<int>((qh_ib >> 12U) & 7U) + 1);
  const __half2 dl2 = __half2half2(__float2half(dl_f));
  const float delta = ((qh_ib & 0x8000U) != 0U) ? -IQ1S_DELTA : IQ1S_DELTA;
  const __half2 off_dl2 = __half2half2(__float2half((delta - 1.0f) * dl_f));
  const uint16_t qws = gsq_read_le_u16(blk + 2 + ib * 4 + l0);
  const int shifts[4] = {0, 16, 4, 20};
  union { gsq_wmma_h16 h; __half2 h2[8]; } u;
#pragma unroll
  for (int q = 0; q < 2; ++q) {
    const int l = l0 + q;
    const uint32_t gidx = static_cast<uint32_t>((qws >> (8 * q)) & 0xFFU) |
                          (static_cast<uint32_t>((qh_ib >> (3 * l)) & 7U) << 8U);
    const uint32_t g32 = lut32[gidx & 2047U];
#pragma unroll
    for (int pr = 0; pr < 4; ++pr) {
      u.h2[q * 4 + pr] = __hfma2(gsq_h2_nib2(g32, shifts[pr]), dl2, off_dl2);
    }
  }
  out = u.h;
}

template <>
__device__ __forceinline__ void gsq_wmma_decode16<29>(
    const uint8_t* __restrict__ blk, int k_off, gsq_wmma_h16& out,
    const uint8_t* __restrict__ s_lut, const uint8_t* __restrict__ s_ksign,
    const _Float16* __restrict__ s_iq4) noexcept {
  // IQ1_M (half2 packed + shared LUT): qs[32]@0, qh[16]@32, scales[4 x u16]@48.
  const uint32_t* lut32 = reinterpret_cast<const uint32_t*>(s_lut);
  const int ib = k_off >> 5;
  const int is_hi = (k_off >> 4) & 1;
  const int l0 = is_hi * 2;
  // Wave s11p62: Reuse sc[0..3] to eliminate redundant 5th u16 load + fold into __hfma2.
  const uint16_t sc_w[4] = {
      gsq_read_le_u16(blk + 48), gsq_read_le_u16(blk + 50),
      gsq_read_le_u16(blk + 52), gsq_read_le_u16(blk + 54)};
  const uint16_t d16 = static_cast<uint16_t>(
      (sc_w[0] >> 12U) | ((sc_w[1] >> 8U) & 0x00F0U) |
      ((sc_w[2] >> 4U) & 0x0F00U) | (sc_w[3] & 0xF000U));
  const float d = gsq_fp16_to_f32(d16);
  const uint16_t sw = sc_w[ib >> 1];
  const int sh = 6 * (ib & 1);
  const int s3 = is_hi ? static_cast<int>((sw >> (sh + 3)) & 7U)
                       : static_cast<int>((sw >> sh) & 7U);
  const float dl_f = d * static_cast<float>(2 * s3 + 1);
  const __half2 dl = __half2half2(__float2half(dl_f));
  const uint16_t qls = gsq_read_le_u16(blk + ib * 4 + l0);
  const uint8_t qhl = blk[32 + ib * 2 + is_hi];
  const int shifts[4] = {0, 16, 4, 20};
  union { gsq_wmma_h16 h; __half2 h2[8]; } u;
#pragma unroll
  for (int q = 0; q < 2; ++q) {
    const uint32_t gidx = static_cast<uint32_t>((qls >> (8 * q)) & 0xFFU) |
                          ((static_cast<uint32_t>(qhl) << (q == 0 ? 8U : 4U)) & 0x700U);
    const uint32_t g32 = lut32[gidx & 2047U];
    const float delta = ((qhl & (q == 0 ? 0x08U : 0x80U)) != 0U) ? -IQ1M_DELTA : IQ1M_DELTA;
    const __half2 off_dl2 = __half2half2(__float2half((delta - 1.0f) * dl_f));
#pragma unroll
    for (int pr = 0; pr < 4; ++pr) {
      u.h2[q * 4 + pr] = __hfma2(gsq_h2_nib2(g32, shifts[pr]), dl, off_dl2);
    }
  }
  out = u.h;
}

template <>
__device__ __forceinline__ void gsq_wmma_decode16<23>(
    const uint8_t* __restrict__ blk, int k_off, gsq_wmma_h16& out,
    const uint8_t* __restrict__ s_lut, const uint8_t* __restrict__ s_ksign,
    const _Float16* __restrict__ s_iq4) noexcept {
  // IQ4_XS (half2 packed + shared 16-entry half LUT): d@0, scales_h@2, scales_l[4]@4, qs[128]@8.
  const float d = gsq_fp16_to_f32(gsq_read_le_u16(blk));
  const uint16_t scales_h = gsq_read_le_u16(blk + 2);
  const uint8_t* scales_l = blk + 4;
  const int ib = k_off >> 5;
  const int hi = (k_off >> 4) & 1;
  const int ls = ((scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0F) |
                 (((scales_h >> (2 * ib)) & 3) << 4);
  const float dl = d * static_cast<float>(ls - 32);
  const __half2 dl2 = __half2half2(__float2half(dl));
  const uint8_t* q = blk + 8 + ib * 16;
  union { gsq_wmma_h16 h; __half2 h2[8]; } u;
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const uint8_t b0 = q[2 * e];
    const uint8_t b1 = q[2 * e + 1];
    const int n0 = hi ? (b0 >> 4U) : (b0 & 0x0FU);
    const int n1 = hi ? (b1 >> 4U) : (b1 & 0x0FU);
    u.h2[e] = __hmul2(__halves2half2(s_iq4[n0], s_iq4[n1]), dl2);
  }
  out = u.h;
}

template <>
__device__ __forceinline__ void gsq_wmma_decode16<11>(
    const uint8_t* __restrict__ blk, int k_off, gsq_wmma_h16& out,
    const uint8_t* __restrict__ s_lut, const uint8_t* __restrict__ s_ksign,
    const _Float16* __restrict__ s_iq4) noexcept {
  // Q3_K: hmask[32]@0, qs[64]@32, scales[12]@96, d@108.
  const float d_all = gsq_fp16_to_f32(gsq_read_le_u16(blk + 108));
  const uint32_t kmask1 = 0x03030303U;
  const uint32_t kmask2 = 0x0F0F0F0FU;
  const uint32_t aux0 = gsq_read_le_u32(blk + 96);
  const uint32_t aux1 = gsq_read_le_u32(blk + 100);
  const uint32_t aux2 = gsq_read_le_u32(blk + 104);
  const uint32_t sc_words[4] = {
      (aux0 & kmask2) | (((aux2 >> 0U) & kmask1) << 4U),
      (aux1 & kmask2) | (((aux2 >> 2U) & kmask1) << 4U),
      ((aux0 >> 4U) & kmask2) | (((aux2 >> 4U) & kmask1) << 4U),
      ((aux1 >> 4U) & kmask2) | (((aux2 >> 6U) & kmask1) << 4U),
  };
  const int ks = k_off >> 4;
  const int32_t sc_i = static_cast<int32_t>((sc_words[ks >> 2] >> ((ks & 3) * 8)) & 0xFFU) - 32;
  const float dl = d_all * static_cast<float>(sc_i);
  const int half128 = k_off >> 7;
  const int within128 = k_off & 127;
  const int shift_q = (within128 >> 5) * 2;
  const int q_off = half128 * 32 + (within128 & 31);
  const uint8_t hm_bit = static_cast<uint8_t>(1U << (half128 * 4 + (within128 >> 5)));
  const uint8_t* hmask = blk + (q_off & 31);
  const uint8_t* qs = blk + 32 + q_off;
  const uint32_t hw[4] = {
      gsq_read_le_u32(hmask), gsq_read_le_u32(hmask + 4),
      gsq_read_le_u32(hmask + 8), gsq_read_le_u32(hmask + 12)};
  const uint32_t qw[4] = {
      gsq_read_le_u32(qs), gsq_read_le_u32(qs + 4),
      gsq_read_le_u32(qs + 8), gsq_read_le_u32(qs + 12)};
#pragma unroll
  for (int e = 0; e < 16; ++e) {
    const int low2 = static_cast<int>((qw[e >> 2] >> (8 * (e & 3) + shift_q)) & 3U);
    const int high = (((hw[e >> 2] >> (8 * (e & 3))) & hm_bit) != 0U) ? 0 : 4;
    out[e] = static_cast<_Float16>(dl * static_cast<float>(low2 - high));
  }
}

template <>
__device__ __forceinline__ void gsq_wmma_decode16<21>(
    const uint8_t* __restrict__ blk, int k_off, gsq_wmma_h16& out,
    const uint8_t* __restrict__ s_lut, const uint8_t* __restrict__ s_ksign,
    const _Float16* __restrict__ s_iq4) noexcept {
  // IQ3_S (pre-converted half2 shared LUT): d@0, qs[64]@2, qh[8]@66, signs[32]@74, scales[4]@106.
  const uint2* lut2 = reinterpret_cast<const uint2*>(s_lut);
  const float d = gsq_fp16_to_f32(gsq_read_le_u16(blk));
  const int ib32 = k_off >> 5;
  const int is_hi = (k_off >> 4) & 1;
  const int l0 = is_hi * 2;
  const uint8_t sc_byte = blk[106 + (ib32 >> 1)];
  const int sc_nib = ((ib32 & 1) == 0) ? (sc_byte & 0x0FU) : (sc_byte >> 4U);
  const __half2 db2 = __half2half2(__float2half(d * static_cast<float>(1 + 2 * sc_nib)));
  const uint8_t qh_b = blk[66 + ib32];
  const uint32_t qw = gsq_read_le_u32(blk + 2 + ib32 * 8 + (is_hi ? 4 : 0));
  const uint16_t sgw = gsq_read_le_u16(blk + 74 + ib32 * 4 + (is_hi ? 2 : 0));
  union { gsq_wmma_h16 h; __half2 h2[8]; } u;
#pragma unroll
  for (int q = 0; q < 2; ++q) {
    const int l = l0 + q;
    const uint32_t sg = static_cast<uint32_t>((sgw >> (8 * q)) & 0xFFU);
    const uint32_t idx1 = ((qw >> (16 * q)) & 0xFFU) |
                          ((static_cast<uint32_t>((qh_b >> (2 * l)) & 1U)) << 8);
    const uint32_t idx2 = ((qw >> (16 * q + 8)) & 0xFFU) |
                          ((static_cast<uint32_t>((qh_b >> (2 * l + 1)) & 1U)) << 8);
    const uint2 g1 = lut2[idx1 & 511U];
    const uint2 g2 = lut2[idx2 & 511U];
    u.h2[q * 4 + 0] = gsq_h2_raw_scale_sign(g1.x, ((sg & 1U) << 15) | ((sg & 2U) << 30), db2);
    u.h2[q * 4 + 1] = gsq_h2_raw_scale_sign(g1.y, ((sg & 4U) << 13) | ((sg & 8U) << 28), db2);
    u.h2[q * 4 + 2] = gsq_h2_raw_scale_sign(g2.x, ((sg & 16U) << 11) | ((sg & 32U) << 26), db2);
    u.h2[q * 4 + 3] = gsq_h2_raw_scale_sign(g2.y, ((sg & 64U) << 9) | ((sg & 128U) << 24), db2);
  }
  out = u.h;
}

// Q5_K (type 13, 176 B / 256 elems): d(2) + dmin(2) + scales(12) + qh(32) + qs(128)
template <>
__device__ __forceinline__ void gsq_wmma_decode16<13>(
    const uint8_t* __restrict__ blk, int k_half, gsq_wmma_h16& out,
    const uint8_t*, const uint8_t*, const _Float16*) noexcept {
  const float d = gsq_fp16_to_f32(gsq_read_le_u16(blk));
  const float dmin = gsq_fp16_to_f32(gsq_read_le_u16(blk + 2));
  const uint8_t* sc_ptr = blk + 4;
  const uint8_t* qh = blk + 16;
  const uint8_t* qs = blk + 48;
  const int j64 = k_half >> 6;         // 0..3 (each j64 covers 64 elems)
  const int sub32 = (k_half >> 5) & 1; // 0 = low nibbles, 1 = high nibbles
  const int off16 = k_half & 16;       // 0 or 16 within 32-elem sub-block
  const int is = 2 * j64 + sub32;
  uint8_t sc = 0, m = 0;
  if (is < 4) {
    sc = sc_ptr[is] & 63U;
    m = sc_ptr[is + 4] & 63U;
  } else {
    sc = (sc_ptr[is + 4] & 0x0FU) | ((sc_ptr[is - 4] >> 6) << 4);
    m = (sc_ptr[is + 4] >> 4) | ((sc_ptr[is] >> 6) << 4);
  }
  const float ds = d * static_cast<float>(sc);
  const float dm = dmin * static_cast<float>(m);
  const uint8_t hm_bit = static_cast<uint8_t>(1U << is);
  const uint8_t* q_ptr = qs + j64 * 32 + off16;
  const uint8_t* h_ptr = qh + off16;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const uint32_t ql = sub32 ? (static_cast<uint32_t>(q_ptr[i]) >> 4)
                              : (static_cast<uint32_t>(q_ptr[i]) & 0x0FU);
    const uint32_t q5 = ql | ((h_ptr[i] & hm_bit) ? 16U : 0U);
    out[i] = static_cast<_Float16>(fmaf(ds, static_cast<float>(q5), -dm));
  }
}

// Q6_K (type 14, 210 B / 256 elems): ql(128) + qh(64) + scales(16) + d(2)
template <>
__device__ __forceinline__ void gsq_wmma_decode16<14>(
    const uint8_t* __restrict__ blk, int k_half, gsq_wmma_h16& out,
    const uint8_t*, const uint8_t*, const _Float16*) noexcept {
  const uint8_t* ql = blk;
  const uint8_t* qh = blk + 128;
  const int8_t* scales = reinterpret_cast<const int8_t*>(blk + 192);
  const float d = gsq_fp16_to_f32(gsq_read_le_u16(blk + 208));
  const int n128 = k_half >> 7;         // 0 or 1
  const int local128 = k_half & 127;    // 0,16,32,48,64,80,96,112
  const int q_grp = local128 >> 5;      // 0..3 (which 32-elem quadrant of 128)
  const int off16 = local128 & 16;      // 0 or 16
  const int sc_idx = n128 * 8 + (local128 >> 4);
  const float ds = d * static_cast<float>(scales[sc_idx]);
  const uint8_t* ql_p = ql + n128 * 64 + ((q_grp & 1) ? 32 : 0) + off16;
  const uint8_t* qh_p = qh + n128 * 32 + off16;
  const int ql_shift = (q_grp >= 2) ? 4 : 0;
  const int qh_shift = 2 * q_grp;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const int q6 = static_cast<int>(((ql_p[i] >> ql_shift) & 0x0FU) |
                                    (((qh_p[i] >> qh_shift) & 0x03U) << 4)) - 32;
    out[i] = static_cast<_Float16>(ds * static_cast<float>(q6));
  }
}


// --- Thin 1D GEMV and 2D-Grid M-Batched GEMM Wave32 Wrappers (Zero LDS, Zero Static Scratch) ---
#define GSQ_DEFINE_WAVE32_GEMV_GEMM_WRAPPERS(TAG)                               \
  __global__ void __launch_bounds__(128) gsq_rco_gemv_##TAG##_wave32_kernel(    \
      const uint8_t* __restrict__ w_bytes,                                      \
      const float* __restrict__ x,                                              \
      float* __restrict__ y,                                                    \
      int32_t n_out,                                                            \
      int32_t k_dim) {                                                          \
    gsq_rco_gemv_##TAG##_wave32_impl(w_bytes, x, y, n_out, k_dim);              \
  }                                                                             \
  __global__ void __launch_bounds__(128) gsq_rco_gemm_##TAG##_wave32_kernel(    \
      const uint8_t* __restrict__ w_bytes,                                      \
      const float* __restrict__ x_mat,                                          \
      float* __restrict__ y_mat,                                                \
      int32_t M,                                                                \
      int32_t N,                                                                \
      int32_t K) {                                                              \
    const int32_t m = static_cast<int32_t>(blockIdx.y);                         \
    if (m >= M) return;                                                         \
    const std::size_t m_sz = static_cast<std::size_t>(m);                       \
    gsq_rco_gemv_##TAG##_wave32_impl(                                           \
        w_bytes,                                                                \
        x_mat + m_sz * static_cast<std::size_t>(K),                             \
        y_mat + m_sz * static_cast<std::size_t>(N),                             \
        N, K);                                                                  \
  }

GSQ_DEFINE_WAVE32_GEMV_GEMM_WRAPPERS(q2_0)
GSQ_DEFINE_WAVE32_GEMV_GEMM_WRAPPERS(q2_k)
#ifdef GGML_COMMON_IMPL_HIP
GSQ_DEFINE_WAVE32_GEMV_GEMM_WRAPPERS(q3_k)
GSQ_DEFINE_WAVE32_GEMV_GEMM_WRAPPERS(iq3_s)
GSQ_DEFINE_WAVE32_GEMV_GEMM_WRAPPERS(iq2_xxs)
GSQ_DEFINE_WAVE32_GEMV_GEMM_WRAPPERS(iq2_xs)
GSQ_DEFINE_WAVE32_GEMV_GEMM_WRAPPERS(iq2_s)
GSQ_DEFINE_WAVE32_GEMV_GEMM_WRAPPERS(iq1_s)
GSQ_DEFINE_WAVE32_GEMV_GEMM_WRAPPERS(iq1_m)
GSQ_DEFINE_WAVE32_GEMV_GEMM_WRAPPERS(iq4_xs)
#endif
#undef GSQ_DEFINE_WAVE32_GEMV_GEMM_WRAPPERS

inline bool launch_gsq_rco_gemv_q2_0_wave32(
    const uint8_t* d_w_bytes,
    const float* d_x,
    float* d_y,
    int32_t n_out,
    int32_t k_dim,
    hipStream_t stream) noexcept {
  if (!gsq_rco_mixed_enabled()) return false;
  if (d_w_bytes == nullptr || d_x == nullptr || d_y == nullptr ||
      n_out <= 0 || k_dim <= 0 || (k_dim % 64) != 0) {
    return false;
  }
  const dim3 grid(static_cast<unsigned int>(n_out / 4 + ((n_out % 4) != 0 ? 1 : 0)));
  const dim3 block(128);
  gsq_rco_gemv_q2_0_wave32_kernel<<<grid, block, 0, stream>>>(
      d_w_bytes, d_x, d_y, n_out, k_dim);
  return true;
}

// Unified Wave32 GSQ-RCO Dispatcher (strictly opt-in default OFF + pointer/dim/qk guards).
inline bool launch_gsq_rco_gemv_wave32(
    mckp::GgmlType type,
    const uint8_t* d_w_bytes,
    const float* d_x,
    float* d_y,
    int32_t n_out,
    int32_t k_dim,
    hipStream_t stream) noexcept {
  if (!gsq_rco_mixed_enabled()) return false;
  if (d_w_bytes == nullptr || d_x == nullptr || d_y == nullptr ||
      n_out <= 0 || k_dim <= 0) {
    return false;
  }
  const auto spec = gsq_rco_mixed_dispatch_spec(type);
  if (!spec.has_wave32_kernel || spec.qk == 0U ||
      (k_dim % static_cast<int32_t>(spec.qk)) != 0) {
    return false;
  }
  const dim3 grid(static_cast<unsigned int>(n_out / 4 + ((n_out % 4) != 0 ? 1 : 0)));
  const dim3 block(128);
  switch (type) {
    case mckp::GgmlType::kQ2_0:
      gsq_rco_gemv_q2_0_wave32_kernel<<<grid, block, spec.lds_bytes, stream>>>(
          d_w_bytes, d_x, d_y, n_out, k_dim);
      return true;
    case mckp::GgmlType::kQ2_K:
      gsq_rco_gemv_q2_k_wave32_kernel<<<grid, block, spec.lds_bytes, stream>>>(
          d_w_bytes, d_x, d_y, n_out, k_dim);
      return true;
#ifdef GGML_COMMON_IMPL_HIP
    case mckp::GgmlType::kIQ2_XXS:
      gsq_rco_gemv_iq2_xxs_wave32_kernel<<<grid, block, spec.lds_bytes, stream>>>(
          d_w_bytes, d_x, d_y, n_out, k_dim);
      return true;
    case mckp::GgmlType::kIQ2_XS:
      gsq_rco_gemv_iq2_xs_wave32_kernel<<<grid, block, spec.lds_bytes, stream>>>(
          d_w_bytes, d_x, d_y, n_out, k_dim);
      return true;
    case mckp::GgmlType::kIQ2_S:
      gsq_rco_gemv_iq2_s_wave32_kernel<<<grid, block, spec.lds_bytes, stream>>>(
          d_w_bytes, d_x, d_y, n_out, k_dim);
      return true;
    case mckp::GgmlType::kIQ1_S:
      gsq_rco_gemv_iq1_s_wave32_kernel<<<grid, block, spec.lds_bytes, stream>>>(
          d_w_bytes, d_x, d_y, n_out, k_dim);
      return true;
    case mckp::GgmlType::kIQ1_M:
      gsq_rco_gemv_iq1_m_wave32_kernel<<<grid, block, spec.lds_bytes, stream>>>(
          d_w_bytes, d_x, d_y, n_out, k_dim);
      return true;
    case mckp::GgmlType::kIQ4_XS:
      gsq_rco_gemv_iq4_xs_wave32_kernel<<<grid, block, spec.lds_bytes, stream>>>(
          d_w_bytes, d_x, d_y, n_out, k_dim);
      return true;
    case mckp::GgmlType::kQ3_K:
      gsq_rco_gemv_q3_k_wave32_kernel<<<grid, block, spec.lds_bytes, stream>>>(
          d_w_bytes, d_x, d_y, n_out, k_dim);
      return true;
    case mckp::GgmlType::kIQ3_S:
      gsq_rco_gemv_iq3_s_wave32_kernel<<<grid, block, spec.lds_bytes, stream>>>(
          d_w_bytes, d_x, d_y, n_out, k_dim);
      return true;
#endif
    default:
      return false;
  }
}

// Wave s11p59: M-Batched 2D-Grid Wave32 GSQ-RCO GEMM Dispatcher (verify M <= 16 & prefill).
// Strictly opt-in (STRATA_GLIMMER_GSQ_RCO_MIXED=1), zero LDS, zero static scratch.
inline bool launch_gsq_rco_gemm_wave32(
    mckp::GgmlType type,
    const uint8_t* d_w,
    const float* d_x,
    float* d_y,
    int32_t M,
    int32_t N,
    int32_t K,
    hipStream_t stream) noexcept {
  if (!gsq_rco_mixed_enabled()) return false;
  if (d_w == nullptr || d_x == nullptr || d_y == nullptr ||
      M <= 0 || N <= 0 || K <= 0) {
    return false;
  }
  const auto spec = gsq_rco_mixed_dispatch_spec(type);
  if (!spec.has_wave32_kernel || spec.qk == 0U ||
      (K % static_cast<int32_t>(spec.qk)) != 0) {
    return false;
  }
  const std::size_t m_sz = static_cast<std::size_t>(M);
  const std::size_t n_sz = static_cast<std::size_t>(N);
  const std::size_t k_sz = static_cast<std::size_t>(K);
  const std::size_t max_sz = std::numeric_limits<std::size_t>::max();
  if (m_sz > (max_sz / k_sz) || m_sz > (max_sz / n_sz)) {
    return false;
  }

  const unsigned int grid_x =
      static_cast<unsigned int>(N / 4 + ((N % 4) != 0 ? 1 : 0));
  constexpr int32_t kMaxGridY = 65535;
  const dim3 block(128);

  for (int32_t m0 = 0; m0 < M; m0 += kMaxGridY) {
    const int32_t m_chunk = ((M - m0) < kMaxGridY) ? (M - m0) : kMaxGridY;
    const dim3 grid(grid_x, static_cast<unsigned int>(m_chunk));
    const float* d_x_c = d_x + static_cast<std::size_t>(m0) * k_sz;
    float* d_y_c = d_y + static_cast<std::size_t>(m0) * n_sz;

    switch (type) {
      case mckp::GgmlType::kQ2_0:
        gsq_rco_gemm_q2_0_wave32_kernel<<<grid, block, spec.lds_bytes, stream>>>(
            d_w, d_x_c, d_y_c, m_chunk, N, K);
        break;
      case mckp::GgmlType::kQ2_K:
        gsq_rco_gemm_q2_k_wave32_kernel<<<grid, block, spec.lds_bytes, stream>>>(
            d_w, d_x_c, d_y_c, m_chunk, N, K);
        break;
#ifdef GGML_COMMON_IMPL_HIP
      case mckp::GgmlType::kIQ2_XXS:
        gsq_rco_gemm_iq2_xxs_wave32_kernel<<<grid, block, spec.lds_bytes, stream>>>(
            d_w, d_x_c, d_y_c, m_chunk, N, K);
        break;
      case mckp::GgmlType::kIQ2_XS:
        gsq_rco_gemm_iq2_xs_wave32_kernel<<<grid, block, spec.lds_bytes, stream>>>(
            d_w, d_x_c, d_y_c, m_chunk, N, K);
        break;
      case mckp::GgmlType::kIQ2_S:
        gsq_rco_gemm_iq2_s_wave32_kernel<<<grid, block, spec.lds_bytes, stream>>>(
            d_w, d_x_c, d_y_c, m_chunk, N, K);
        break;
      case mckp::GgmlType::kIQ1_S:
        gsq_rco_gemm_iq1_s_wave32_kernel<<<grid, block, spec.lds_bytes, stream>>>(
            d_w, d_x_c, d_y_c, m_chunk, N, K);
        break;
      case mckp::GgmlType::kIQ1_M:
        gsq_rco_gemm_iq1_m_wave32_kernel<<<grid, block, spec.lds_bytes, stream>>>(
            d_w, d_x_c, d_y_c, m_chunk, N, K);
        break;
      case mckp::GgmlType::kIQ4_XS:
        gsq_rco_gemm_iq4_xs_wave32_kernel<<<grid, block, spec.lds_bytes, stream>>>(
            d_w, d_x_c, d_y_c, m_chunk, N, K);
        break;
      case mckp::GgmlType::kQ3_K:
        gsq_rco_gemm_q3_k_wave32_kernel<<<grid, block, spec.lds_bytes, stream>>>(
            d_w, d_x_c, d_y_c, m_chunk, N, K);
        break;
      case mckp::GgmlType::kIQ3_S:
        gsq_rco_gemm_iq3_s_wave32_kernel<<<grid, block, spec.lds_bytes, stream>>>(
            d_w, d_x_c, d_y_c, m_chunk, N, K);
        break;
#endif
      default:
        return false;
    }
  }
  return true;
}

// ============================================================================
// M-Batched FP16 WMMA GEMM kernel + f16 launcher
// ============================================================================
template <int TYPE, int BLK256, int MTILE = 1, int WARPS = 4>
__global__ void __launch_bounds__(WARPS * 32) gsq_wmma_gemm_kernel(
    const uint8_t* __restrict__ W,
    const uint16_t* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1101__) || defined(__gfx1100__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__GFX11__))
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int is_hi = lane >> 4;
  const int m_base = static_cast<int>(blockIdx.y) * (16 * MTILE);
  const int col = static_cast<int>(blockIdx.x) * (16 * WARPS) + warp_id * 16 + lane16;
  const bool col_valid = (col < N);
  const int safe_col = col_valid ? col : 0;
  const int nb = K >> 8;
  // Wave s11p62: Extend XOR-swizzled LDS X staging to MTILE=2 (prefill chunks, 0 impact on MTILE=1 occupancy).
  constexpr bool kStageX = (MTILE == 1 || MTILE == 2);
  constexpr int kXRows = kStageX ? (16 * MTILE) : 1;
  constexpr int kXStride = kStageX ? 256 : 16; // XOR-swizzled 8-elem chunks: 0 LDS bank conflicts
  __shared__ __align__(16) _Float16 s_X[kXRows][kXStride];
  constexpr int kLutBytes = (TYPE == 21) ? 4096 :
                            (TYPE == 22 || TYPE == 19 || TYPE == 29) ? 8192 :
                            (TYPE == 17) ? 4096 : (TYPE == 16) ? 2048 : 16;
  constexpr int kKsignBytes = (TYPE == 16 || TYPE == 17) ? 128 : 16;
  constexpr int kIq4Elems = (TYPE == 23) ? 16 : 2;
  __shared__ __align__(16) uint8_t s_lut[kLutBytes];
  __shared__ __align__(16) uint8_t s_ksign[kKsignBytes];
  __shared__ __align__(16) _Float16 s_iq4[kIq4Elems];
  if constexpr (TYPE == 21) {
    uint2* dst = reinterpret_cast<uint2*>(s_lut);
    for (int i = tid; i < 512; i += WARPS * 32) {
      const uint32_t g = iq3s_grid[i];
      union { __half2 h; uint32_t u; } x, y;
      x.h = __halves2half2(__float2half(static_cast<float>(g & 0xFFU)),
                           __float2half(static_cast<float>((g >> 8) & 0xFFU)));
      y.h = __halves2half2(__float2half(static_cast<float>((g >> 16) & 0xFFU)),
                           __float2half(static_cast<float>((g >> 24) & 0xFFU)));
      dst[i] = make_uint2(x.u, y.u);
    }
  } else if constexpr (TYPE == 22) {
    const uint64_t* src = iq2s_grid;
    uint64_t* dst = reinterpret_cast<uint64_t*>(s_lut);
    for (int i = tid; i < 1024; i += WARPS * 32) dst[i] = src[i];
  } else if constexpr (TYPE == 17) {
    const uint64_t* src = iq2xs_grid;
    uint64_t* dst = reinterpret_cast<uint64_t*>(s_lut);
    for (int i = tid; i < 512; i += WARPS * 32) dst[i] = src[i];
  } else if constexpr (TYPE == 16) {
    const uint64_t* src = iq2xxs_grid;
    uint64_t* dst = reinterpret_cast<uint64_t*>(s_lut);
    for (int i = tid; i < 256; i += WARPS * 32) dst[i] = src[i];
  } else if constexpr (TYPE == 19 || TYPE == 29) {
    const uint32_t* src = iq1s_grid_gpu;
    uint32_t* dst = reinterpret_cast<uint32_t*>(s_lut);
    for (int i = tid; i < 2048; i += WARPS * 32) dst[i] = src[i];
  }
  if constexpr (TYPE == 16 || TYPE == 17) {
    if (tid < 128) s_ksign[tid] = ksigns_iq2xs[tid];
  }
  if constexpr (TYPE == 23) {
    if (tid < 16) s_iq4[tid] = static_cast<_Float16>(kvalues_iq4nl[tid]);
  }
  __syncthreads();
  const uint8_t* w_row = W + static_cast<size_t>(safe_col) * static_cast<size_t>(nb) * BLK256;
  gsq_wmma_f8 acc[MTILE];
#pragma unroll
  for (int mt = 0; mt < MTILE; ++mt) {
    acc[mt] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  }
  const uint16_t* x_rows[MTILE == 1 ? 1 : MTILE];
  bool a_valid[MTILE == 1 ? 1 : MTILE];
  if constexpr (MTILE > 1) {
#pragma unroll
    for (int mt = 0; mt < MTILE; ++mt) {
      const int gm_a = m_base + mt * 16 + lane16;
      a_valid[mt] = (gm_a < M);
      x_rows[mt] = X + static_cast<size_t>(a_valid[mt] ? gm_a : 0) * static_cast<size_t>(K);
    }
  }
  auto load_a = [&](int mt, int kb, int k_local) -> gsq_wmma_h16 {
    union { gsq_wmma_h16 h; uint4 u[2]; } atmp;
    if constexpr (kStageX) {
      (void)kb;
      const int mr = mt * 16 + lane16;
      const int k_chunk = k_local >> 3;
      const int sw0 = (k_chunk ^ (mr & 7)) << 3;
      const int sw1 = ((k_chunk + 1) ^ (mr & 7)) << 3;
      atmp.u[0] = *reinterpret_cast<const uint4*>(&s_X[mr][sw0]);
      atmp.u[1] = *reinterpret_cast<const uint4*>(&s_X[mr][sw1]);
    } else {
      (void)k_local;
      const int k_pos = kb * 256 + k_local;
      if (a_valid[mt]) {
        const uint4* p = reinterpret_cast<const uint4*>(x_rows[mt] + k_pos);
        atmp.u[0] = p[0];
        atmp.u[1] = p[1];
      } else {
        atmp.u[0] = {0u, 0u, 0u, 0u};
        atmp.u[1] = {0u, 0u, 0u, 0u};
      }
    }
    return atmp.h;
  };
  for (int kb = 0; kb < nb; ++kb) {
    if constexpr (kStageX) {
      const int k_base = kb * 256;
      for (int i = tid; i < 16 * MTILE * 32; i += WARPS * 32) {
        const int mr = i >> 5;
        const int c8_idx = i & 31;
        const int c8 = c8_idx * 8;
        const int sw_c8 = (c8_idx ^ (mr & 7)) << 3;
        const int gm = m_base + mr;
        uint4 v = {0u, 0u, 0u, 0u};
        if (gm < M) {
          v = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(gm) * K + k_base + c8);
        }
        *reinterpret_cast<uint4*>(&s_X[mr][sw_c8]) = v;
      }
      __syncthreads();
    }
    const uint8_t* blk = w_row + static_cast<size_t>(kb) * BLK256;
#pragma unroll
    for (int ib32 = 0; ib32 < 8; ++ib32) {
      const int k_half = ib32 * 32 + (is_hi ? 16 : 0);
      gsq_wmma_h16 b_own;
      gsq_wmma_decode16<TYPE>(blk, k_half, b_own, s_lut, s_ksign, s_iq4);
      const gsq_wmma_h16 b_oth = gsq_shfl_xor16_half16(b_own);
      const int k0_local = ib32 * 32 + (is_hi ? 16 : 0);
      const int k1_local = ib32 * 32 + (is_hi ? 0 : 16);
#pragma unroll
      for (int mt = 0; mt < MTILE; ++mt) {
        const gsq_wmma_h16 a0 = load_a(mt, kb, k0_local);
        acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b_own, acc[mt]);
        const gsq_wmma_h16 a1 = load_a(mt, kb, k1_local);
        acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b_oth, acc[mt]);
      }
    }
    if constexpr (kStageX) {
      if (kb + 1 < nb) __syncthreads();
    }
  }
  if (col_valid) {
#pragma unroll
    for (int mt = 0; mt < MTILE; ++mt) {
#pragma unroll
      for (int vg = 0; vg < 8; ++vg) {
        const int gm = m_base + mt * 16 + vg * 2 + is_hi;
        if (gm < M) {
          const float out_v = acc[mt][vg];
          Y[static_cast<size_t>(gm) * N + col] = isfinite(out_v) ? out_v : 0.0f;
        }
      }
    }
  }
#else
  (void)W; (void)X; (void)Y; (void)M; (void)N; (void)K;
#endif
}

// ============================================================================
// f16 WMMA GEMM launcher for GSQ-RCO mixed types
// ============================================================================
inline bool launch_gsq_rco_gemm_f16_wave32(
    mckp::GgmlType type,
    const uint8_t* d_w,
    const uint16_t* d_x_f16,
    float* d_y_f32,
    int32_t M,
    int32_t N,
    int32_t K,
    hipStream_t stream) noexcept {
  if (!gsq_rco_mixed_enabled()) return false;
  if (d_w == nullptr || d_x_f16 == nullptr || d_y_f32 == nullptr ||
      M <= 0 || N <= 0 || K <= 0 || (K & 255) != 0 ||
      (reinterpret_cast<uintptr_t>(d_x_f16) & 15U) != 0U) {
    return false;
  }
  const size_t m_sz = static_cast<size_t>(M);
  const size_t n_sz = static_cast<size_t>(N);
  const size_t k_sz = static_cast<size_t>(K);
  const size_t max_sz = std::numeric_limits<size_t>::max();
  if (m_sz > (max_sz / k_sz) || m_sz > (max_sz / n_sz)) return false;
#define GSQ_LAUNCH_WMMA(TYPE, BLK)                                             \
  do {                                                                         \
    if (M <= 16) {                                                             \
      constexpr int kWarps = (TYPE == 19 || TYPE == 22 || TYPE == 29) ? 8 : 4;\
      constexpr int kTileN = 16 * kWarps;                                      \
      const unsigned int gxw =                                                  \
          static_cast<unsigned int>(N / kTileN + ((N % kTileN) != 0 ? 1 : 0)); \
      gsq_wmma_gemm_kernel<TYPE, BLK, 1, kWarps>                               \
          <<<dim3(gxw, 1u), kWarps * 32, 0, stream>>>(                         \
              d_w, d_x_f16, d_y_f32, M, N, K);                                 \
    } else if (M <= 32) {                                                      \
      const unsigned int gx =                                                   \
          static_cast<unsigned int>(N / 64 + ((N % 64) != 0 ? 1 : 0));         \
      gsq_wmma_gemm_kernel<TYPE, BLK, 2><<<dim3(gx, 1u), 128, 0, stream>>>(    \
          d_w, d_x_f16, d_y_f32, M, N, K);                                     \
    } else {                                                                   \
      const unsigned int gx =                                                   \
          static_cast<unsigned int>(N / 64 + ((N % 64) != 0 ? 1 : 0));         \
      constexpr int32_t kMaxChunkM = 65535 * 64;                               \
      for (int32_t m_off = 0; m_off < M; m_off += kMaxChunkM) {                \
        const int32_t m_chunk = std::min<int32_t>(kMaxChunkM, M - m_off);      \
        const unsigned int gy =                                                 \
            static_cast<unsigned int>(m_chunk / 64 + ((m_chunk % 64) != 0 ? 1 : 0)); \
        gsq_wmma_gemm_kernel<TYPE, BLK, 4><<<dim3(gx, gy), 128, 0, stream>>>(  \
            d_w,                                                               \
            d_x_f16 + static_cast<size_t>(m_off) * k_sz,                       \
            d_y_f32 + static_cast<size_t>(m_off) * n_sz,                       \
            m_chunk, N, K);                                                    \
      }                                                                        \
    }                                                                          \
  } while (0)
  switch (type) {
    case mckp::GgmlType::kQ2_0:    GSQ_LAUNCH_WMMA(42, 72);  break;
    case mckp::GgmlType::kQ2_K:    GSQ_LAUNCH_WMMA(10, 84);  break;
    case mckp::GgmlType::kIQ2_XXS: GSQ_LAUNCH_WMMA(16, 66);  break;
    case mckp::GgmlType::kIQ2_XS:  GSQ_LAUNCH_WMMA(17, 74);  break;
    case mckp::GgmlType::kIQ2_S:   GSQ_LAUNCH_WMMA(22, 82);  break;
    case mckp::GgmlType::kIQ1_S:   GSQ_LAUNCH_WMMA(19, 50);  break;
    case mckp::GgmlType::kIQ1_M:   GSQ_LAUNCH_WMMA(29, 56);  break;
    case mckp::GgmlType::kIQ4_XS:  GSQ_LAUNCH_WMMA(23, 136); break;
    case mckp::GgmlType::kQ3_K:    GSQ_LAUNCH_WMMA(11, 110); break;
    case mckp::GgmlType::kQ5_K:    GSQ_LAUNCH_WMMA(13, 176); break;
    case mckp::GgmlType::kQ6_K:    GSQ_LAUNCH_WMMA(14, 210); break;
    case mckp::GgmlType::kIQ3_S:   GSQ_LAUNCH_WMMA(21, 110); break;
    default:
      return false;
  }
  return hipGetLastError() == hipSuccess;
#undef GSQ_LAUNCH_WMMA
}
#endif  // STRATA_ENABLE_HIP

}  // namespace strata::glimmer::df2_hip::gsq_rco_mixed
