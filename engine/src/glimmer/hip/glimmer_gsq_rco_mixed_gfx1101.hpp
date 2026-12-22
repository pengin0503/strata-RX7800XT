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
  const char* v = std::getenv("STRATA_GLIMMER_GSQ_RCO_MIXED");
  if (v == nullptr) return kDefaultGsqRcoMixedEnabled;
  return parse_strict_opt_in_one(v);
}

[[nodiscard]] inline bool gsq_rco_fused_enabled() noexcept {
  const char* v = std::getenv("STRATA_GLIMMER_GSQ_RCO_FUSED");
  if (v == nullptr) return kDefaultGsqRcoFusedEnabled;
  return parse_strict_opt_in_one(v);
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
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000U) << 16U;
  const uint32_t exp = static_cast<uint32_t>((h >> 10U) & 0x1FU);
  const uint32_t mant = static_cast<uint32_t>(h & 0x03FFU);
  if (exp == 0x1FU) return 0.0f;
  if (exp == 0U) {
    if (mant == 0U) return 0.0f;
    const float val = static_cast<float>(mant) * (1.0f / 16777216.0f);
    return (sign != 0U) ? -val : val;
  }
  const uint32_t bits = sign | ((exp + 112U) << 23U) | (mant << 13U);
  return __uint_as_float(bits);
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
      const float db = d * (0.5f + static_cast<float>(aux1 >> 28U)) * 0.25f;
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
#endif  // STRATA_ENABLE_HIP

}  // namespace strata::glimmer::df2_hip::gsq_rco_mixed
