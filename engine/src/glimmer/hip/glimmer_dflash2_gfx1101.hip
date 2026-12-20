// ============================================================================
// Muse Glimmer 1.5-30B — RDNA3 (gfx1101) Batched FP16 WMMA & DFlash-2 Kernels
//
// Lean 4 Verified Invariants: Theorems 72-76 in proofs/lean/StrataOptProofs.lean
// Zero flat-scratch spills (SCR = 0 B) verified via llvm-readelf --notes.
// ============================================================================

#include "glimmer_dflash2_gfx1101.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#ifndef GGML_COMMON_IMPL_HIP
#define GGML_COMMON_IMPL_HIP
#endif
#include "strata/quant/strata-quant-common.h"

#include <cmath>
#include <cstdint>

namespace strata::glimmer::df2_hip {

namespace {

using half16_t = _Float16 __attribute__((ext_vector_type(16)));
using float8_t = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ float warp_sum32(float v) {
#pragma unroll
  for (int o = 16; o >= 1; o >>= 1) {
    v += __shfl_xor(v, o, 32);
  }
  return v;
}

__device__ __forceinline__ float warp_max32(float v) {
#pragma unroll
  for (int o = 16; o >= 1; o >>= 1) {
    v = fmaxf(v, __shfl_xor(v, o, 32));
  }
  return v;
}

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
  return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ void get_scale_min_k4(int j, const uint8_t* q, uint8_t& sc, uint8_t& m) {
  if (j < 4) {
    sc = q[j] & 63U;
    m = q[j + 4] & 63U;
  } else {
    sc = (q[j + 4] & 0x0FU) | ((q[j - 4] >> 6) << 4);
    m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
  }
}

// Exchange half16_t between lane l and lane (l ^ 16) via 8x RDNA3 v_permlanex16_b32
__device__ __forceinline__ half16_t shfl_xor16_half16(half16_t v) {
  union {
    half16_t h;
    uint32_t u[8];
  } src, dst;
  src.h = v;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    dst.u[i] = static_cast<uint32_t>(__shfl_xor(static_cast<int>(src.u[i]), 16, 32));
  }
  return dst.h;
}

// Helper: load a_frag[16] from padded LDS s_X[m_row][k_off .. k_off+15]
__device__ __forceinline__ half16_t load_a_frag_lds(const _Float16* s_row) {
  half16_t a;
  const uint4* p = reinterpret_cast<const uint4*>(s_row);
  union {
    half16_t h;
    uint4 u[2];
  } tmp;
  tmp.u[0] = p[0];
  tmp.u[1] = p[1];
  a = tmp.h;
  return a;
}

// Helper: dequantize 16 IQ3_XXS weights for half-wave `is_hi` (0: l=0,1; 1: l=2,3)
__device__ __forceinline__ half16_t dequant_iq3xxs_16(
    const uint8_t* q3_ib, uint32_t aux32, float db, int is_hi, const uint32_t* s_grid) {
  half16_t b;
  const int l0 = is_hi * 2;
#pragma unroll
  for (int sub = 0; sub < 2; ++sub) {
    const int l = l0 + sub;
    const uint32_t s7 = (aux32 >> (7 * l)) & 0x7FU;
    const uint32_t sg = s7 | ((static_cast<uint32_t>(__popc(s7)) & 1U) << 7);
    const uint32_t g1 = s_grid[q3_ib[2 * l]];
    const uint32_t g2 = s_grid[q3_ib[2 * l + 1]];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float v1 = static_cast<float>((g1 >> (8 * j)) & 0xFFU);
      const float v2 = static_cast<float>((g2 >> (8 * j)) & 0xFFU);
      b[sub * 8 + j] = static_cast<_Float16>(db * ((sg & (1U << j)) ? -v1 : v1));
      b[sub * 8 + j + 4] = static_cast<_Float16>(db * ((sg & (1U << (j + 4))) ? -v2 : v2));
    }
  }
  return b;
}

// Helper: dequantize 16 Q4_K weights (either low or high nibbles of 16 bytes)
__device__ __forceinline__ half16_t dequant_q4k_16(
    const uint8_t* qs16, float d_sc, float dm_m, int hi_nibble) {
  half16_t b;
  const uint32_t* p32 = reinterpret_cast<const uint32_t*>(qs16);
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    uint32_t q4 = p32[w];
    if (hi_nibble) q4 >>= 4;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float qv = static_cast<float>((q4 >> (8 * j)) & 0x0FU);
      b[w * 4 + j] = static_cast<_Float16>(fmaf(d_sc, qv, -dm_m));
    }
  }
  return b;
}

// Helper: dequantize 16 Q4_K weights from preloaded uint4 (0 global loads!)
__device__ __forceinline__ half16_t dequant_q4k_16_u4(
    uint4 q16, float d_sc, float dm_m, int hi_nibble) {
  half16_t b;
  const uint32_t words[4] = {q16.x, q16.y, q16.z, q16.w};
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    uint32_t q4 = words[w];
    if (hi_nibble) q4 >>= 4;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float qv = static_cast<float>((q4 >> (8 * j)) & 0x0FU);
      b[w * 4 + j] = static_cast<_Float16>(fmaf(d_sc, qv, -dm_m));
    }
  }
  return b;
}

// ============================================================================
// 0. Load-Time 16-Row Tile-SOA Weight Repack Kernels (0 B extra VRAM, Lean Thm 77)
//    IQ3_XXS tile (16 rows x 1 block = 1,568 B, 32B aligned):
//      [0..31]    : uint16_t d_bits[16]
//      [32..543]  : uint32_t aux32[8][16]         (ib32 * 16 + lane16)
//      [544..1567]: uint32_t q3_half[8][2][16]    ((ib32 * 2 + is_hi) * 16 + lane16)
//    Q4_K tile (16 rows x 1 block = 2,304 B, 256B aligned):
//      [0..63]    : uint32_t dm[16]
//      [64..255]  : uint32_t sc[3][16]            (s_idx * 16 + lane16)
//      [256..2303]: uint4    qs[4][32]            (j64 * 32 + is_hi * 16 + lane16)
// ============================================================================
__global__ void repack_iq3xxs_tile16_soa_kernel(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    int N, int nb) {
  const int grp = blockIdx.x;
  const int kb = blockIdx.y;
  const int lane16 = threadIdx.x;  // 0..15
  const int row = grp * 16 + lane16;
  if (row >= N || kb >= nb) return;

  const uint8_t* blk = src + (static_cast<size_t>(row) * nb + kb) * 98ULL;
  uint8_t* tile = dst + (static_cast<size_t>(grp) * nb + kb) * 1568ULL;

  uint16_t d_bits;
  memcpy(&d_bits, blk, 2);
  reinterpret_cast<uint16_t*>(tile)[lane16] = d_bits;

  uint32_t* sc_dst = reinterpret_cast<uint32_t*>(tile + 32);
  uint32_t* q3_dst = reinterpret_cast<uint32_t*>(tile + 544);
#pragma unroll
  for (int ib32 = 0; ib32 < 8; ++ib32) {
    uint32_t aux32, q_lo, q_hi;
    memcpy(&aux32, blk + 66 + ib32 * 4, 4);
    memcpy(&q_lo, blk + 2 + ib32 * 8, 4);
    memcpy(&q_hi, blk + 2 + ib32 * 8 + 4, 4);
    sc_dst[ib32 * 16 + lane16] = aux32;
    q3_dst[ib32 * 32 + lane16] = q_lo;
    q3_dst[ib32 * 32 + 16 + lane16] = q_hi;
  }
}

__global__ void repack_q4k_tile16_soa_kernel(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    int N, int nb) {
  const int grp = blockIdx.x;
  const int kb = blockIdx.y;
  const int lane16 = threadIdx.x;  // 0..15
  const int row = grp * 16 + lane16;
  if (row >= N || kb >= nb) return;

  const uint8_t* blk = src + (static_cast<size_t>(row) * nb + kb) * 144ULL;
  uint8_t* tile = dst + (static_cast<size_t>(grp) * nb + kb) * 2304ULL;

  uint32_t dm;
  memcpy(&dm, blk, 4);
  reinterpret_cast<uint32_t*>(tile)[lane16] = dm;

  uint32_t* sc_dst = reinterpret_cast<uint32_t*>(tile + 64);
#pragma unroll
  for (int s = 0; s < 3; ++s) {
    uint32_t sv;
    memcpy(&sv, blk + 4 + s * 4, 4);
    sc_dst[s * 16 + lane16] = sv;
  }

  uint4* qs_dst = reinterpret_cast<uint4*>(tile + 256);
#pragma unroll
  for (int j64 = 0; j64 < 4; ++j64) {
    uint4 q_lo, q_hi;
    memcpy(&q_lo, blk + 16 + j64 * 32, 16);
    memcpy(&q_hi, blk + 16 + j64 * 32 + 16, 16);
    qs_dst[j64 * 32 + lane16] = q_lo;
    qs_dst[j64 * 32 + 16 + lane16] = q_hi;
  }
}

// Direct L1/L2 256-bit load of a_frag[16] from X[gm, k_off..k_off+15] (M<=16 fits 100% in L2/MALL!)
__device__ __forceinline__ half16_t load_a_frag_global(const uint16_t* X, int gm, int M, int K, int k_off) {
  union {
    half16_t h;
    uint4 u[2];
  } tmp;
  if (gm < M) {
    const uint4* p = reinterpret_cast<const uint4*>(X + static_cast<size_t>(gm) * K + k_off);
    tmp.u[0] = p[0];
    tmp.u[1] = p[1];
  } else {
    tmp.u[0] = {0u, 0u, 0u, 0u};
    tmp.u[1] = {0u, 0u, 0u, 0u};
  }
  return tmp.h;
}

__device__ __forceinline__ uint2 pack_grid_u32_to_h2(uint32_t g);

// ============================================================================
// 1a. M<=16 Sequential-HBM Cooperative Dequant-to-LDS RDNA3 FP16 WMMA IQ3_XXS!
//     BN = 32 (4 waves = 2 N-tiles x 2 K-halves), BK = 256 (1 full block_iq3_xxs)
//     - 8 consecutive lanes read 1 contiguous 98B block_iq3_xxs (100% sequential HBM!)
//     - v_pk_mul_f16 dequant into s_W[32][264] (ZERO shfl_xor16, pure ds_load_b128 WMMA!)
//     - 128 blocks on W_q(4096), 208 blocks on W_o/Down(6656) -> ZERO 60-CU tail-wave waste!
// ============================================================================
__device__ __forceinline__ void dequant_iq3xxs_32_to_lds(
    const uint8_t* blk, int ib32, _Float16* dst32, const uint2* s_grid_h2) {
  uint16_t d_bits;
  memcpy(&d_bits, blk, 2);
  const float d = __half2float(__ushort_as_half(d_bits));
  uint32_t aux32;
  memcpy(&aux32, blk + 66 + ib32 * 4, 4);
  const float db = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
  const __half2 db2 = __half2half2(__float2half(db));
  const uint8_t* q3_ib = blk + 2 + ib32 * 8;

#pragma unroll
  for (int l = 0; l < 4; ++l) {
    const uint32_t s7 = (aux32 >> (7 * l)) & 0x7FU;
    const uint32_t sg = s7 | ((static_cast<uint32_t>(__popc(s7)) & 1U) << 7);
    const uint2 g1 = s_grid_h2[q3_ib[2 * l]];
    const uint2 g2 = s_grid_h2[q3_ib[2 * l + 1]];

    const uint32_t m0 = ((sg & 0x01U) ? 0x00008000U : 0U) | ((sg & 0x02U) ? 0x80000000U : 0U);
    const uint32_t m1 = ((sg & 0x04U) ? 0x00008000U : 0U) | ((sg & 0x08U) ? 0x80000000U : 0U);
    const uint32_t m2 = ((sg & 0x10U) ? 0x00008000U : 0U) | ((sg & 0x20U) ? 0x80000000U : 0U);
    const uint32_t m3 = ((sg & 0x40U) ? 0x00008000U : 0U) | ((sg & 0x80U) ? 0x80000000U : 0U);

    const uint32_t x0 = g1.x ^ m0, x1 = g1.y ^ m1, x2 = g2.x ^ m2, x3 = g2.y ^ m3;
    union { __half2 h2[4]; uint4 u4; } pack;
    pack.h2[0] = __hmul2(*reinterpret_cast<const __half2*>(&x0), db2);
    pack.h2[1] = __hmul2(*reinterpret_cast<const __half2*>(&x1), db2);
    pack.h2[2] = __hmul2(*reinterpret_cast<const __half2*>(&x2), db2);
    pack.h2[3] = __hmul2(*reinterpret_cast<const __half2*>(&x3), db2);
    *reinterpret_cast<uint4*>(dst32 + l * 8) = pack.u4;
  }
}

__global__ void __launch_bounds__(128) gemm_wmma_iq3xxs_m16_kernel(
    const uint8_t* __restrict__ W,
    const uint16_t* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K) {
  constexpr int X_STRIDE = 264;
  __shared__ _Float16 s_X[16][X_STRIDE];
  __shared__ _Float16 s_W[32][X_STRIDE];
  __shared__ uint2 s_grid_h2[256];

  const int tid = threadIdx.x;
  const int wave = tid >> 5;     // 0..3
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int is_hi = lane >> 4;
  const int grp8 = tid >> 3;     // 0..15 (16 groups of 8 lanes)
  const int ib32 = tid & 7;      // 0..7  (8 sub-blocks per block_iq3_xxs!)

  s_grid_h2[tid] = pack_grid_u32_to_h2(iq3xxs_grid[tid]);
  s_grid_h2[tid + 128] = pack_grid_u32_to_h2(iq3xxs_grid[tid + 128]);
  __syncthreads();

  const int n_base = blockIdx.x * 32;
  const int nb = K >> 8;

  // Wave 0,1 own rows 0..15 (K-halves 0, 1); Wave 2,3 own rows 16..31 (K-halves 0, 1)
  const int w_n_off = (wave >> 1) * 16;
  const int w_k_off = (wave & 1) * 128;
  float8_t acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  for (int kb = 0; kb < nb; ++kb) {
    const int k_base = kb * 256;
    // 1. Load s_X[16][256] (512 uint4 / 128 threads = 4 uint4/thread)
#pragma unroll
    for (int idx = tid; idx < 16 * 32; idx += 128) {
      const int mr = idx >> 5;
      const int kc = (idx & 31) << 3;
      uint4 v = {0u, 0u, 0u, 0u};
      if (mr < M) v = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(mr) * K + k_base + kc);
      *reinterpret_cast<uint4*>(&s_X[mr][kc]) = v;
    }
    // 2. Cooperative sequential-HBM dequant of 32 rows (2 rows per 8-lane group!)
#pragma unroll
    for (int rs = 0; rs < 2; ++rs) {
      const int r = grp8 + rs * 16;
      const int gr = n_base + r;
      if (gr < N) {
        const uint8_t* blk = W + (static_cast<size_t>(gr) * nb + kb) * 98ULL;
        dequant_iq3xxs_32_to_lds(blk, ib32, &s_W[r][ib32 * 32], s_grid_h2);
      }
    }
    __syncthreads();

    // 3. Pure LDS-to-WMMA compute (8 K-steps of 16 = 128 K-elems per wave, ZERO dequant!)
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      const int ko = w_k_off + ks * 16;
      const half16_t a = load_a_frag_lds(&s_X[lane16][ko]);
      const half16_t b = load_a_frag_lds(&s_W[w_n_off + lane16][ko]);
      acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc);
    }
    __syncthreads();
  }

  // Final K-half reduction via reused s_X buffer (float s_red[2][16][16] = 2048 B)
  float* s_red = reinterpret_cast<float*>(s_X);
  if ((wave & 1) == 1) {
    const int n_tile = wave >> 1;
#pragma unroll
    for (int vg = 0; vg < 8; ++vg) {
      const int gm = vg * 2 + is_hi;
      s_red[(n_tile * 16 + gm) * 16 + lane16] = acc[vg];
    }
  }
  __syncthreads();
  if ((wave & 1) == 0) {
    const int n_tile = wave >> 1;
    const int n_row = n_base + n_tile * 16 + lane16;
    if (n_row < N) {
#pragma unroll
      for (int vg = 0; vg < 8; ++vg) {
        const int gm = vg * 2 + is_hi;
        if (gm < M) {
          Y[static_cast<size_t>(gm) * N + n_row] = acc[vg] + s_red[(n_tile * 16 + gm) * 16 + lane16];
        }
      }
    }
  }
}

// Ultra-fast RDNA3 packed FP16 IQ3_XXS dequant:
// s_grid_h2[256] holds 4 pre-converted FP16 values as uint2 (2x __half2) in 2 KiB LDS!
// Uses branchless FP16 sign-bit XOR + native RDNA3 v_pk_mul_f16 (__hmul2): ~16 ops vs 100+ ops!
__device__ __forceinline__ half16_t dequant_iq3xxs_16_h2(
    const uint8_t* q3_ib, uint32_t aux32, float db, int is_hi, const uint2* s_grid_h2) {
  const __half2 db2 = __half2half2(__float2half(db));
  union {
    half16_t h;
    __half2 h2[8];
  } out;
  const int l0 = is_hi * 2;
#pragma unroll
  for (int sub = 0; sub < 2; ++sub) {
    const int l = l0 + sub;
    const uint32_t s7 = (aux32 >> (7 * l)) & 0x7FU;
    const uint32_t sg = s7 | ((static_cast<uint32_t>(__popc(s7)) & 1U) << 7);
    const uint2 g1 = s_grid_h2[q3_ib[2 * l]];
    const uint2 g2 = s_grid_h2[q3_ib[2 * l + 1]];

    const uint32_t m0 = ((sg & 0x01U) ? 0x00008000U : 0U) | ((sg & 0x02U) ? 0x80000000U : 0U);
    const uint32_t m1 = ((sg & 0x04U) ? 0x00008000U : 0U) | ((sg & 0x08U) ? 0x80000000U : 0U);
    const uint32_t m2 = ((sg & 0x10U) ? 0x00008000U : 0U) | ((sg & 0x20U) ? 0x80000000U : 0U);
    const uint32_t m3 = ((sg & 0x40U) ? 0x00008000U : 0U) | ((sg & 0x80U) ? 0x80000000U : 0U);

    const uint32_t x0 = g1.x ^ m0;
    const uint32_t x1 = g1.y ^ m1;
    const uint32_t x2 = g2.x ^ m2;
    const uint32_t x3 = g2.y ^ m3;

    out.h2[sub * 4 + 0] = __hmul2(*reinterpret_cast<const __half2*>(&x0), db2);
    out.h2[sub * 4 + 1] = __hmul2(*reinterpret_cast<const __half2*>(&x1), db2);
    out.h2[sub * 4 + 2] = __hmul2(*reinterpret_cast<const __half2*>(&x2), db2);
    out.h2[sub * 4 + 3] = __hmul2(*reinterpret_cast<const __half2*>(&x3), db2);
  }
  return out.h;
}

// Zero-global-load packed FP16 IQ3_XXS dequant from 128B coalesced Tile-SOA uint32_t q3_half!
__device__ __forceinline__ half16_t dequant_iq3xxs_16_h2_u32(
    uint32_t q3_half, uint32_t aux32, float db, int is_hi, const uint2* s_grid_h2) {
  const __half2 db2 = __half2half2(__float2half(db));
  union {
    half16_t h;
    __half2 h2[8];
  } out;
  const int l0 = is_hi * 2;
#pragma unroll
  for (int sub = 0; sub < 2; ++sub) {
    const int l = l0 + sub;
    const uint32_t s7 = (aux32 >> (7 * l)) & 0x7FU;
    const uint32_t sg = s7 | ((static_cast<uint32_t>(__popc(s7)) & 1U) << 7);
    const uint2 g1 = s_grid_h2[(q3_half >> (sub * 16 + 0)) & 0xFFU];
    const uint2 g2 = s_grid_h2[(q3_half >> (sub * 16 + 8)) & 0xFFU];

    const uint32_t m0 = ((sg & 0x01U) ? 0x00008000U : 0U) | ((sg & 0x02U) ? 0x80000000U : 0U);
    const uint32_t m1 = ((sg & 0x04U) ? 0x00008000U : 0U) | ((sg & 0x08U) ? 0x80000000U : 0U);
    const uint32_t m2 = ((sg & 0x10U) ? 0x00008000U : 0U) | ((sg & 0x20U) ? 0x80000000U : 0U);
    const uint32_t m3 = ((sg & 0x40U) ? 0x00008000U : 0U) | ((sg & 0x80U) ? 0x80000000U : 0U);

    const uint32_t x0 = g1.x ^ m0;
    const uint32_t x1 = g1.y ^ m1;
    const uint32_t x2 = g2.x ^ m2;
    const uint32_t x3 = g2.y ^ m3;

    out.h2[sub * 4 + 0] = __hmul2(*reinterpret_cast<const __half2*>(&x0), db2);
    out.h2[sub * 4 + 1] = __hmul2(*reinterpret_cast<const __half2*>(&x1), db2);
    out.h2[sub * 4 + 2] = __hmul2(*reinterpret_cast<const __half2*>(&x2), db2);
    out.h2[sub * 4 + 3] = __hmul2(*reinterpret_cast<const __half2*>(&x3), db2);
  }
  return out.h;
}

__device__ __forceinline__ uint2 pack_grid_u32_to_h2(uint32_t g) {
  const __half2 h0 = __halves2half2(
      __float2half(static_cast<float>(g & 0xFFU)),
      __float2half(static_cast<float>((g >> 8) & 0xFFU)));
  const __half2 h1 = __halves2half2(
      __float2half(static_cast<float>((g >> 16) & 0xFFU)),
      __float2half(static_cast<float>((g >> 24) & 0xFFU)));
  uint2 res;
  res.x = *reinterpret_cast<const uint32_t*>(&h0);
  res.y = *reinterpret_cast<const uint32_t*>(&h1);
  return res;
}

// ============================================================================
// 1b. Unified RDNA3 FP16 WMMA IQ3_XXS GEMM (128 threads = 4 waves, BN=64, v_pk_mul_f16!)
//     Optional Split-K via blockIdx.z (split_k=2 on K=19968/N=6656 eliminates 60-CU tail wave!)
// ============================================================================
template <int M_TILES, int SPLIT_K = 1, bool REPACK16 = false>
__global__ void __launch_bounds__(128) gemm_wmma_iq3xxs_kernel(
    const uint8_t* __restrict__ W,
    const uint16_t* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K) {
  constexpr int BM = M_TILES * 16;
  constexpr int X_STRIDE = 264;
  __shared__ _Float16 s_X[BM][X_STRIDE];
  __shared__ uint2 s_grid_h2[256];

  const int tid = threadIdx.x;
  const int wave = tid >> 5;   // 0..3
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int is_hi = lane >> 4;

  s_grid_h2[tid] = pack_grid_u32_to_h2(iq3xxs_grid[tid]);
  s_grid_h2[tid + 128] = pack_grid_u32_to_h2(iq3xxs_grid[tid + 128]);

  const int grp = blockIdx.x * 4 + wave;
  const int n_row = grp * 16 + lane16;
  const int m_base = blockIdx.y * BM;
  const int nb = K >> 8;
  const int sk = (SPLIT_K > 1) ? static_cast<int>(blockIdx.z) : 0;
  const int kb_beg = (SPLIT_K > 1) ? ((nb * sk) / SPLIT_K) : 0;
  const int kb_end = (SPLIT_K > 1) ? ((nb * (sk + 1)) / SPLIT_K) : nb;
  const uint8_t* w_row = (!REPACK16 && n_row < N) ? (W + static_cast<size_t>(n_row) * nb * 98ULL) : nullptr;
  const uint8_t* w_grp = (REPACK16 && n_row < N) ? (W + static_cast<size_t>(grp) * nb * 1568ULL) : nullptr;

  float8_t acc[M_TILES];
#pragma unroll
  for (int mt = 0; mt < M_TILES; ++mt) {
    acc[mt] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  }

  for (int kb = kb_beg; kb < kb_end; ++kb) {
    const int k_base = kb * 256;
    for (int idx = tid; idx < BM * 32; idx += 128) {
      const int mr = idx >> 5;
      const int kc = (idx & 31) << 3;
      const int gm = m_base + mr;
      uint4 v = {0u, 0u, 0u, 0u};
      if (gm < M) {
        v = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(gm) * K + k_base + kc);
      }
      *reinterpret_cast<uint4*>(&s_X[mr][kc]) = v;
    }
    __syncthreads();

    if constexpr (REPACK16) {
      if (w_grp != nullptr) {
        const uint8_t* tile = w_grp + static_cast<size_t>(kb) * 1568ULL;
        const float d = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(tile)[lane16]));
        const uint32_t* sc_arr = reinterpret_cast<const uint32_t*>(tile + 32);
        const uint32_t* q3_arr = reinterpret_cast<const uint32_t*>(tile + 544);
#pragma unroll
        for (int ib32 = 0; ib32 < 8; ++ib32) {
          const uint32_t aux32 = sc_arr[ib32 * 16 + lane16];
          const uint32_t q3_half = q3_arr[ib32 * 32 + lane];
          const float db = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
          const half16_t b_own = dequant_iq3xxs_16_h2_u32(q3_half, aux32, db, is_hi, s_grid_h2);
          const half16_t b_oth = shfl_xor16_half16(b_own);
          const half16_t b0 = is_hi ? b_oth : b_own;
          const half16_t b1 = is_hi ? b_own : b_oth;
#pragma unroll
          for (int mt = 0; mt < M_TILES; ++mt) {
            const half16_t a0 = load_a_frag_lds(&s_X[mt * 16 + lane16][ib32 * 32]);
            acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, acc[mt]);
            const half16_t a1 = load_a_frag_lds(&s_X[mt * 16 + lane16][ib32 * 32 + 16]);
            acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, acc[mt]);
          }
        }
      }
    } else if (w_row != nullptr) {
      const uint8_t* blk = w_row + static_cast<size_t>(kb) * 98ULL;
      uint16_t d_bits;
      memcpy(&d_bits, blk, 2);
      const float d = __half2float(__ushort_as_half(d_bits));
      const uint8_t* q3 = blk + 2;
      const uint8_t* sc_ptr = blk + 66;

#pragma unroll
      for (int ib32 = 0; ib32 < 8; ++ib32) {
        uint32_t aux32;
        memcpy(&aux32, sc_ptr + ib32 * 4, 4);
        const float db = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;

        const half16_t b_own = dequant_iq3xxs_16_h2(q3 + ib32 * 8, aux32, db, is_hi, s_grid_h2);
        const half16_t b_oth = shfl_xor16_half16(b_own);
        const half16_t b0 = is_hi ? b_oth : b_own;
        const half16_t b1 = is_hi ? b_own : b_oth;

#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
          const half16_t a0 = load_a_frag_lds(&s_X[mt * 16 + lane16][ib32 * 32]);
          acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, acc[mt]);
          const half16_t a1 = load_a_frag_lds(&s_X[mt * 16 + lane16][ib32 * 32 + 16]);
          acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, acc[mt]);
        }
      }
    }
    __syncthreads();
  }

  if (n_row < N) {
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
#pragma unroll
      for (int vg = 0; vg < 8; ++vg) {
        const int gm = m_base + mt * 16 + vg * 2 + is_hi;
        if (gm < M) {
          if constexpr (SPLIT_K == 1) {
            Y[static_cast<size_t>(gm) * N + n_row] = acc[mt][vg];
          } else {
            atomicAdd(&Y[static_cast<size_t>(gm) * N + n_row], acc[mt][vg]);
          }
        }
      }
    }
  }
}

// ============================================================================
// 1c. High-Throughput Prefill WMMA IQ3_XXS (BM=64, BN=64, BK=128 -> 19.4 KiB LDS, 4x weight reuse!)
// ============================================================================
template <bool REPACK16 = false>
__global__ void __launch_bounds__(128) gemm_wmma_iq3xxs_pf64_kernel(
    const uint8_t* __restrict__ W,
    const uint16_t* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K) {
  constexpr int BM = 64;
  constexpr int X_STRIDE = 136;  // BK=128 (+8 FP16 pad) -> 64*136*2 = 17,408 B LDS!
  __shared__ _Float16 s_X[BM][X_STRIDE];
  __shared__ uint2 s_grid_h2[256];

  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int is_hi = lane >> 4;

  s_grid_h2[tid] = pack_grid_u32_to_h2(iq3xxs_grid[tid]);
  s_grid_h2[tid + 128] = pack_grid_u32_to_h2(iq3xxs_grid[tid + 128]);

  const int grp = blockIdx.x * 4 + wave;
  const int n_row = grp * 16 + lane16;
  const int m_base = blockIdx.y * BM;
  const int nb = K >> 8;
  const uint8_t* w_row = (!REPACK16 && n_row < N) ? (W + static_cast<size_t>(n_row) * nb * 98ULL) : nullptr;
  const uint8_t* w_grp = (REPACK16 && n_row < N) ? (W + static_cast<size_t>(grp) * nb * 1568ULL) : nullptr;

  float8_t acc[4] = {
      {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f},
      {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f},
      {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f},
      {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f},
  };

  for (int kb = 0; kb < nb; ++kb) {
    const uint8_t* blk = (!REPACK16 && w_row) ? (w_row + static_cast<size_t>(kb) * 98ULL) : nullptr;
    const uint8_t* tile = (REPACK16 && w_grp) ? (w_grp + static_cast<size_t>(kb) * 1568ULL) : nullptr;
    float d = 0.0f;
    if constexpr (REPACK16) {
      if (tile != nullptr) d = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(tile)[lane16]));
    } else if (blk != nullptr) {
      uint16_t d_bits;
      memcpy(&d_bits, blk, 2);
      d = __half2float(__ushort_as_half(d_bits));
    }

#pragma unroll
    for (int half_b = 0; half_b < 2; ++half_b) {
      const int k_base = kb * 256 + half_b * 128;
      // 64 rows x 16 uint4 = 1024 uint4 / 128 threads = 8 coalesced 128-bit loads/thread
      for (int idx = tid; idx < BM * 16; idx += 128) {
        const int mr = idx >> 4;
        const int kc = (idx & 15) << 3;
        const int gm = m_base + mr;
        uint4 v = {0u, 0u, 0u, 0u};
        if (gm < M) v = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(gm) * K + k_base + kc);
        *reinterpret_cast<uint4*>(&s_X[mr][kc]) = v;
      }
      __syncthreads();

      if constexpr (REPACK16) {
        if (tile != nullptr) {
          const uint32_t* sc_arr = reinterpret_cast<const uint32_t*>(tile + 32);
          const uint32_t* q3_arr = reinterpret_cast<const uint32_t*>(tile + 544);
#pragma unroll 1
          for (int s = 0; s < 4; ++s) {
            const int ib32 = half_b * 4 + s;
            const uint32_t aux32 = sc_arr[ib32 * 16 + lane16];
            const uint32_t q3_half = q3_arr[ib32 * 32 + lane];
            const float db = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
            const half16_t b_own = dequant_iq3xxs_16_h2_u32(q3_half, aux32, db, is_hi, s_grid_h2);
            const half16_t b_oth = shfl_xor16_half16(b_own);
            const half16_t b0 = is_hi ? b_oth : b_own;
            const half16_t b1 = is_hi ? b_own : b_oth;
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
              const half16_t a0 = load_a_frag_lds(&s_X[mt * 16 + lane16][s * 32]);
              acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, acc[mt]);
              const half16_t a1 = load_a_frag_lds(&s_X[mt * 16 + lane16][s * 32 + 16]);
              acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, acc[mt]);
            }
            __builtin_amdgcn_sched_barrier(0);
          }
        }
      } else if (blk != nullptr) {
        const uint8_t* q3 = blk + 2;
        const uint8_t* sc_ptr = blk + 66;
#pragma unroll 1
        for (int s = 0; s < 4; ++s) {
          const int ib32 = half_b * 4 + s;
          uint32_t aux32;
          memcpy(&aux32, sc_ptr + ib32 * 4, 4);
          const float db = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
          const half16_t b_own = dequant_iq3xxs_16_h2(q3 + ib32 * 8, aux32, db, is_hi, s_grid_h2);
          const half16_t b_oth = shfl_xor16_half16(b_own);
          const half16_t b0 = is_hi ? b_oth : b_own;
          const half16_t b1 = is_hi ? b_own : b_oth;
#pragma unroll
          for (int mt = 0; mt < 4; ++mt) {
            const half16_t a0 = load_a_frag_lds(&s_X[mt * 16 + lane16][s * 32]);
            acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, acc[mt]);
            const half16_t a1 = load_a_frag_lds(&s_X[mt * 16 + lane16][s * 32 + 16]);
            acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, acc[mt]);
          }
          __builtin_amdgcn_sched_barrier(0);
        }
      }
      __syncthreads();
    }
  }

  if (n_row < N) {
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
      for (int vg = 0; vg < 8; ++vg) {
        const int gm = m_base + mt * 16 + vg * 2 + is_hi;
        if (gm < M) Y[static_cast<size_t>(gm) * N + n_row] = acc[mt][vg];
      }
    }
  }
}

template <bool REPACK16 = false>
__global__ void __launch_bounds__(128) gemm_wmma_iq3xxs_fused_gu_silu_pf64_kernel(
    const uint8_t* __restrict__ Wg,
    const uint8_t* __restrict__ Wu,
    const uint16_t* __restrict__ X,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    int M, int N, int K) {
  constexpr int BM = 64;
  constexpr int X_STRIDE = 136;
  __shared__ _Float16 s_X[BM][X_STRIDE];
  __shared__ uint2 s_grid_h2[256];

  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int is_hi = lane >> 4;

  s_grid_h2[tid] = pack_grid_u32_to_h2(iq3xxs_grid[tid]);
  s_grid_h2[tid + 128] = pack_grid_u32_to_h2(iq3xxs_grid[tid + 128]);

  const int grp = blockIdx.x * 4 + wave;
  const int n_row = grp * 16 + lane16;
  const int m_base = blockIdx.y * BM;
  const int nb = K >> 8;
  const uint8_t* wg_row = (!REPACK16 && n_row < N) ? (Wg + static_cast<size_t>(n_row) * nb * 98ULL) : nullptr;
  const uint8_t* wu_row = (!REPACK16 && n_row < N) ? (Wu + static_cast<size_t>(n_row) * nb * 98ULL) : nullptr;
  const uint8_t* wg_grp = (REPACK16 && n_row < N) ? (Wg + static_cast<size_t>(grp) * nb * 1568ULL) : nullptr;
  const uint8_t* wu_grp = (REPACK16 && n_row < N) ? (Wu + static_cast<size_t>(grp) * nb * 1568ULL) : nullptr;

  float8_t acc_g[4] = {
      {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f},
      {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}};
  float8_t acc_u[4] = {
      {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f},
      {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}};

  for (int kb = 0; kb < nb; ++kb) {
    const uint8_t* blkg = (!REPACK16 && wg_row) ? (wg_row + static_cast<size_t>(kb) * 98ULL) : nullptr;
    const uint8_t* blku = (!REPACK16 && wu_row) ? (wu_row + static_cast<size_t>(kb) * 98ULL) : nullptr;
    const uint8_t* tileg = (REPACK16 && wg_grp) ? (wg_grp + static_cast<size_t>(kb) * 1568ULL) : nullptr;
    const uint8_t* tileu = (REPACK16 && wu_grp) ? (wu_grp + static_cast<size_t>(kb) * 1568ULL) : nullptr;
    float dg = 0.0f, du = 0.0f;
    if constexpr (REPACK16) {
      if (tileg != nullptr) {
        dg = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(tileg)[lane16]));
        du = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(tileu)[lane16]));
      }
    } else if (blkg != nullptr) {
      uint16_t dg_b, du_b;
      memcpy(&dg_b, blkg, 2);
      memcpy(&du_b, blku, 2);
      dg = __half2float(__ushort_as_half(dg_b));
      du = __half2float(__ushort_as_half(du_b));
    }

#pragma unroll
    for (int half_b = 0; half_b < 2; ++half_b) {
      const int k_base = kb * 256 + half_b * 128;
      for (int idx = tid; idx < BM * 16; idx += 128) {
        const int mr = idx >> 4;
        const int kc = (idx & 15) << 3;
        const int gm = m_base + mr;
        uint4 v = {0u, 0u, 0u, 0u};
        if (gm < M) v = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(gm) * K + k_base + kc);
        *reinterpret_cast<uint4*>(&s_X[mr][kc]) = v;
      }
      __syncthreads();

      if constexpr (REPACK16) {
        if (tileg != nullptr) {
          const uint32_t* scg_arr = reinterpret_cast<const uint32_t*>(tileg + 32);
          const uint32_t* q3g_arr = reinterpret_cast<const uint32_t*>(tileg + 544);
          const uint32_t* scu_arr = reinterpret_cast<const uint32_t*>(tileu + 32);
          const uint32_t* q3u_arr = reinterpret_cast<const uint32_t*>(tileu + 544);
#pragma unroll 1
          for (int s = 0; s < 4; ++s) {
            const int ib32 = half_b * 4 + s;
            const uint32_t auxg = scg_arr[ib32 * 16 + lane16];
            const uint32_t auxu = scu_arr[ib32 * 16 + lane16];
            const uint32_t qg_half = q3g_arr[ib32 * 32 + lane];
            const uint32_t qu_half = q3u_arr[ib32 * 32 + lane];
            const float dbg = dg * (0.5f + static_cast<float>(auxg >> 28)) * 0.5f;
            const float dbu = du * (0.5f + static_cast<float>(auxu >> 28)) * 0.5f;
            const half16_t bg_own = dequant_iq3xxs_16_h2_u32(qg_half, auxg, dbg, is_hi, s_grid_h2);
            const half16_t bg_oth = shfl_xor16_half16(bg_own);
            const half16_t bg0 = is_hi ? bg_oth : bg_own;
            const half16_t bg1 = is_hi ? bg_own : bg_oth;

            const half16_t bu_own = dequant_iq3xxs_16_h2_u32(qu_half, auxu, dbu, is_hi, s_grid_h2);
            const half16_t bu_oth = shfl_xor16_half16(bu_own);
            const half16_t bu0 = is_hi ? bu_oth : bu_own;
            const half16_t bu1 = is_hi ? bu_own : bu_oth;
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
              const half16_t a0 = load_a_frag_lds(&s_X[mt * 16 + lane16][s * 32]);
              acc_g[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bg0, acc_g[mt]);
              acc_u[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bu0, acc_u[mt]);
              const half16_t a1 = load_a_frag_lds(&s_X[mt * 16 + lane16][s * 32 + 16]);
              acc_g[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bg1, acc_g[mt]);
              acc_u[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bu1, acc_u[mt]);
            }
            __builtin_amdgcn_sched_barrier(0);
          }
        }
      } else if (blkg != nullptr) {
#pragma unroll 1
        for (int s = 0; s < 4; ++s) {
          const int ib32 = half_b * 4 + s;
          uint32_t auxg, auxu;
          memcpy(&auxg, blkg + 66 + ib32 * 4, 4);
          memcpy(&auxu, blku + 66 + ib32 * 4, 4);
          const float dbg = dg * (0.5f + static_cast<float>(auxg >> 28)) * 0.5f;
          const float dbu = du * (0.5f + static_cast<float>(auxu >> 28)) * 0.5f;
          const half16_t bg_own = dequant_iq3xxs_16_h2(blkg + 2 + ib32 * 8, auxg, dbg, is_hi, s_grid_h2);
          const half16_t bg_oth = shfl_xor16_half16(bg_own);
          const half16_t bg0 = is_hi ? bg_oth : bg_own;
          const half16_t bg1 = is_hi ? bg_own : bg_oth;

          const half16_t bu_own = dequant_iq3xxs_16_h2(blku + 2 + ib32 * 8, auxu, dbu, is_hi, s_grid_h2);
          const half16_t bu_oth = shfl_xor16_half16(bu_own);
          const half16_t bu0 = is_hi ? bu_oth : bu_own;
          const half16_t bu1 = is_hi ? bu_own : bu_oth;

#pragma unroll
          for (int mt = 0; mt < 4; ++mt) {
            const half16_t a0 = load_a_frag_lds(&s_X[mt * 16 + lane16][s * 32]);
            acc_g[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bg0, acc_g[mt]);
            acc_u[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bu0, acc_u[mt]);
            const half16_t a1 = load_a_frag_lds(&s_X[mt * 16 + lane16][s * 32 + 16]);
            acc_g[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bg1, acc_g[mt]);
            acc_u[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bu1, acc_u[mt]);
          }
          __builtin_amdgcn_sched_barrier(0);
        }
      }
      __syncthreads();
    }
  }

  if (n_row < N) {
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
      for (int vg = 0; vg < 8; ++vg) {
        const int gm = m_base + mt * 16 + vg * 2 + is_hi;
        if (gm < M) {
          const float g = acc_g[mt][vg];
          const float u = acc_u[mt][vg];
          const float v = (g / (1.0f + expf(-g))) * u;
          const size_t idx = static_cast<size_t>(gm) * N + n_row;
          if (out_f32) out_f32[idx] = v;
          if (out_f16) out_f16[idx] = __half_as_ushort(__float2half(v));
        }
      }
    }
  }
}

// Fused pair (W_q + W_gate): 1 launch, 128 blocks on 60 CUs (eliminates 4-block tail wave!)
template <int M_TILES, bool REPACK16 = false>
__global__ void __launch_bounds__(128) gemm_wmma_iq3xxs_pair_kernel(
    const uint8_t* __restrict__ W0,
    const uint8_t* __restrict__ W1,
    const uint16_t* __restrict__ X,
    float* __restrict__ Y0,
    float* __restrict__ Y1,
    int M, int N, int K) {
  constexpr int BM = M_TILES * 16;
  constexpr int X_STRIDE = 264;
  __shared__ _Float16 s_X[BM][X_STRIDE];
  __shared__ uint2 s_grid_h2[256];

  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int is_hi = lane >> 4;

  s_grid_h2[tid] = pack_grid_u32_to_h2(iq3xxs_grid[tid]);
  s_grid_h2[tid + 128] = pack_grid_u32_to_h2(iq3xxs_grid[tid + 128]);

  const int n_blocks = (N + 63) / 64;
  const int is_second = (static_cast<int>(blockIdx.x) >= n_blocks) ? 1 : 0;
  const int bx = is_second ? (static_cast<int>(blockIdx.x) - n_blocks) : static_cast<int>(blockIdx.x);
  const uint8_t* W = is_second ? W1 : W0;
  float* Y = is_second ? Y1 : Y0;

  const int grp = bx * 4 + wave;
  const int n_row = grp * 16 + lane16;
  const int m_base = blockIdx.y * BM;
  const int nb = K >> 8;
  const uint8_t* w_row = (!REPACK16 && n_row < N) ? (W + static_cast<size_t>(n_row) * nb * 98ULL) : nullptr;
  const uint8_t* w_grp = (REPACK16 && n_row < N) ? (W + static_cast<size_t>(grp) * nb * 1568ULL) : nullptr;

  float8_t acc[M_TILES];
#pragma unroll
  for (int mt = 0; mt < M_TILES; ++mt) acc[mt] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  for (int kb = 0; kb < nb; ++kb) {
    const int k_base = kb * 256;
    for (int idx = tid; idx < BM * 32; idx += 128) {
      const int mr = idx >> 5;
      const int kc = (idx & 31) << 3;
      const int gm = m_base + mr;
      uint4 v = {0u, 0u, 0u, 0u};
      if (gm < M) v = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(gm) * K + k_base + kc);
      *reinterpret_cast<uint4*>(&s_X[mr][kc]) = v;
    }
    __syncthreads();

    if constexpr (REPACK16) {
      if (w_grp != nullptr) {
        const uint8_t* tile = w_grp + static_cast<size_t>(kb) * 1568ULL;
        const float d = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(tile)[lane16]));
        const uint32_t* sc_arr = reinterpret_cast<const uint32_t*>(tile + 32);
        const uint32_t* q3_arr = reinterpret_cast<const uint32_t*>(tile + 544);
#pragma unroll
        for (int ib32 = 0; ib32 < 8; ++ib32) {
          const uint32_t aux32 = sc_arr[ib32 * 16 + lane16];
          const uint32_t q3_half = q3_arr[ib32 * 32 + lane];
          const float db = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
          const half16_t b_own = dequant_iq3xxs_16_h2_u32(q3_half, aux32, db, is_hi, s_grid_h2);
          const half16_t b_oth = shfl_xor16_half16(b_own);
          const half16_t b0 = is_hi ? b_oth : b_own;
          const half16_t b1 = is_hi ? b_own : b_oth;
#pragma unroll
          for (int mt = 0; mt < M_TILES; ++mt) {
            const half16_t a0 = load_a_frag_lds(&s_X[mt * 16 + lane16][ib32 * 32]);
            acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, acc[mt]);
            const half16_t a1 = load_a_frag_lds(&s_X[mt * 16 + lane16][ib32 * 32 + 16]);
            acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, acc[mt]);
          }
        }
      }
    } else if (w_row != nullptr) {
      const uint8_t* blk = w_row + static_cast<size_t>(kb) * 98ULL;
      uint16_t d_bits;
      memcpy(&d_bits, blk, 2);
      const float d = __half2float(__ushort_as_half(d_bits));
      const uint8_t* q3 = blk + 2;
      const uint8_t* sc_ptr = blk + 66;
#pragma unroll
      for (int ib32 = 0; ib32 < 8; ++ib32) {
        uint32_t aux32;
        memcpy(&aux32, sc_ptr + ib32 * 4, 4);
        const float db = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
        const half16_t b_own = dequant_iq3xxs_16_h2(q3 + ib32 * 8, aux32, db, is_hi, s_grid_h2);
        const half16_t b_oth = shfl_xor16_half16(b_own);
        const half16_t b0 = is_hi ? b_oth : b_own;
        const half16_t b1 = is_hi ? b_own : b_oth;
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
          const half16_t a0 = load_a_frag_lds(&s_X[mt * 16 + lane16][ib32 * 32]);
          acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, acc[mt]);
          const half16_t a1 = load_a_frag_lds(&s_X[mt * 16 + lane16][ib32 * 32 + 16]);
          acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, acc[mt]);
        }
      }
    }
    __syncthreads();
  }

  if (n_row < N) {
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
#pragma unroll
      for (int vg = 0; vg < 8; ++vg) {
        const int gm = m_base + mt * 16 + vg * 2 + is_hi;
        if (gm < M) Y[static_cast<size_t>(gm) * N + n_row] = acc[mt][vg];
      }
    }
  }
}

// ============================================================================
// 2a. M<=16 Sequential-HBM Cooperative Dequant-to-LDS Fused Gate+Up+SiLU IQ3_XXS!
//     BN = 16 (4 waves = 2 matrices {Gate, Up} x 2 K-halves {0..127, 128..255}!)
// ============================================================================
__global__ void __launch_bounds__(128) gemm_wmma_iq3xxs_fused_gu_silu_m16_kernel(
    const uint8_t* __restrict__ Wg,
    const uint8_t* __restrict__ Wu,
    const uint16_t* __restrict__ X,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    int M, int N, int K) {
  constexpr int X_STRIDE = 264;
  __shared__ _Float16 s_X[16][X_STRIDE];
  __shared__ _Float16 s_W[32][X_STRIDE];  // [0..15] = Wg, [16..31] = Wu
  __shared__ uint2 s_grid_h2[256];

  const int tid = threadIdx.x;
  const int wave = tid >> 5;     // 0,1 = Gate (K0,K1); 2,3 = Up (K0,K1)
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int is_hi = lane >> 4;
  const int grp8 = tid >> 3;     // 0..15 (1 row per 8-lane group!)
  const int ib32 = tid & 7;      // 0..7

  s_grid_h2[tid] = pack_grid_u32_to_h2(iq3xxs_grid[tid]);
  s_grid_h2[tid + 128] = pack_grid_u32_to_h2(iq3xxs_grid[tid + 128]);
  __syncthreads();

  const int n_base = blockIdx.x * 16;
  const int nb = K >> 8;
  const int w_mat_off = (wave >> 1) * 16;
  const int w_k_off = (wave & 1) * 128;
  float8_t acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  for (int kb = 0; kb < nb; ++kb) {
    const int k_base = kb * 256;
#pragma unroll
    for (int idx = tid; idx < 16 * 32; idx += 128) {
      const int mr = idx >> 5;
      const int kc = (idx & 31) << 3;
      uint4 v = {0u, 0u, 0u, 0u};
      if (mr < M) v = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(mr) * K + k_base + kc);
      *reinterpret_cast<uint4*>(&s_X[mr][kc]) = v;
    }
    const int gr = n_base + grp8;
    if (gr < N) {
      dequant_iq3xxs_32_to_lds(Wg + (static_cast<size_t>(gr) * nb + kb) * 98ULL,
                               ib32, &s_W[grp8][ib32 * 32], s_grid_h2);
      dequant_iq3xxs_32_to_lds(Wu + (static_cast<size_t>(gr) * nb + kb) * 98ULL,
                               ib32, &s_W[16 + grp8][ib32 * 32], s_grid_h2);
    }
    __syncthreads();

#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      const int ko = w_k_off + ks * 16;
      const half16_t a = load_a_frag_lds(&s_X[lane16][ko]);
      const half16_t b = load_a_frag_lds(&s_W[w_mat_off + lane16][ko]);
      acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc);
    }
    __syncthreads();
  }

  // Reduce Gate (waves 0+1) and Up (waves 2+3) via reused s_X (4 x 16 x 16 floats = 4096 B)
  float* s_red = reinterpret_cast<float*>(s_X);
#pragma unroll
  for (int vg = 0; vg < 8; ++vg) {
    const int gm = vg * 2 + is_hi;
    s_red[(wave * 16 + gm) * 16 + lane16] = acc[vg];
  }
  __syncthreads();
  if (wave == 0) {
    const int n_row = n_base + lane16;
    if (n_row < N) {
#pragma unroll
      for (int vg = 0; vg < 8; ++vg) {
        const int gm = vg * 2 + is_hi;
        if (gm < M) {
          const float g = s_red[(0 * 16 + gm) * 16 + lane16] + s_red[(1 * 16 + gm) * 16 + lane16];
          const float u = s_red[(2 * 16 + gm) * 16 + lane16] + s_red[(3 * 16 + gm) * 16 + lane16];
          const float v = (g / (1.0f + expf(-g))) * u;
          const size_t idx = static_cast<size_t>(gm) * N + n_row;
          if (out_f32) out_f32[idx] = v;
          if (out_f16) out_f16[idx] = __half_as_ushort(__float2half(v));
        }
      }
    }
  }
}

// ============================================================================
// 2b. Unified Fused Gate + Up + SiLU WMMA IQ3_XXS (128 threads = 4 waves, BN=64, v_pk_mul_f16!)
// ============================================================================
template <int M_TILES, bool REPACK16 = false>
__global__ void __launch_bounds__(128) gemm_wmma_iq3xxs_fused_gu_silu_kernel(
    const uint8_t* __restrict__ Wg,
    const uint8_t* __restrict__ Wu,
    const uint16_t* __restrict__ X,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    int M, int N, int K) {
  constexpr int BM = M_TILES * 16;
  constexpr int X_STRIDE = 264;
  __shared__ _Float16 s_X[BM][X_STRIDE];
  __shared__ uint2 s_grid_h2[256];

  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int is_hi = lane >> 4;

  s_grid_h2[tid] = pack_grid_u32_to_h2(iq3xxs_grid[tid]);
  s_grid_h2[tid + 128] = pack_grid_u32_to_h2(iq3xxs_grid[tid + 128]);

  const int grp = blockIdx.x * 4 + wave;
  const int n_row = grp * 16 + lane16;
  const int m_base = blockIdx.y * BM;
  const int nb = K >> 8;
  const uint8_t* wg_row = (!REPACK16 && n_row < N) ? (Wg + static_cast<size_t>(n_row) * nb * 98ULL) : nullptr;
  const uint8_t* wu_row = (!REPACK16 && n_row < N) ? (Wu + static_cast<size_t>(n_row) * nb * 98ULL) : nullptr;
  const uint8_t* wg_grp = (REPACK16 && n_row < N) ? (Wg + static_cast<size_t>(grp) * nb * 1568ULL) : nullptr;
  const uint8_t* wu_grp = (REPACK16 && n_row < N) ? (Wu + static_cast<size_t>(grp) * nb * 1568ULL) : nullptr;

  float8_t acc_g[M_TILES];
  float8_t acc_u[M_TILES];
#pragma unroll
  for (int mt = 0; mt < M_TILES; ++mt) {
    acc_g[mt] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    acc_u[mt] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  }

  for (int kb = 0; kb < nb; ++kb) {
    const int k_base = kb * 256;
    for (int idx = tid; idx < BM * 32; idx += 128) {
      const int mr = idx >> 5;
      const int kc = (idx & 31) << 3;
      const int gm = m_base + mr;
      uint4 v = {0u, 0u, 0u, 0u};
      if (gm < M) {
        v = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(gm) * K + k_base + kc);
      }
      *reinterpret_cast<uint4*>(&s_X[mr][kc]) = v;
    }
    __syncthreads();

    if constexpr (REPACK16) {
      if (wg_grp != nullptr) {
        const uint8_t* tileg = wg_grp + static_cast<size_t>(kb) * 1568ULL;
        const uint8_t* tileu = wu_grp + static_cast<size_t>(kb) * 1568ULL;
        const float dg = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(tileg)[lane16]));
        const float du = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(tileu)[lane16]));
        const uint32_t* scg_arr = reinterpret_cast<const uint32_t*>(tileg + 32);
        const uint32_t* q3g_arr = reinterpret_cast<const uint32_t*>(tileg + 544);
        const uint32_t* scu_arr = reinterpret_cast<const uint32_t*>(tileu + 32);
        const uint32_t* q3u_arr = reinterpret_cast<const uint32_t*>(tileu + 544);
#pragma unroll
        for (int ib32 = 0; ib32 < 8; ++ib32) {
          const uint32_t auxg = scg_arr[ib32 * 16 + lane16];
          const uint32_t auxu = scu_arr[ib32 * 16 + lane16];
          const uint32_t qg_half = q3g_arr[ib32 * 32 + lane];
          const uint32_t qu_half = q3u_arr[ib32 * 32 + lane];
          const float dbg = dg * (0.5f + static_cast<float>(auxg >> 28)) * 0.5f;
          const float dbu = du * (0.5f + static_cast<float>(auxu >> 28)) * 0.5f;

          const half16_t bg_own = dequant_iq3xxs_16_h2_u32(qg_half, auxg, dbg, is_hi, s_grid_h2);
          const half16_t bg_oth = shfl_xor16_half16(bg_own);
          const half16_t bg0 = is_hi ? bg_oth : bg_own;
          const half16_t bg1 = is_hi ? bg_own : bg_oth;

          const half16_t bu_own = dequant_iq3xxs_16_h2_u32(qu_half, auxu, dbu, is_hi, s_grid_h2);
          const half16_t bu_oth = shfl_xor16_half16(bu_own);
          const half16_t bu0 = is_hi ? bu_oth : bu_own;
          const half16_t bu1 = is_hi ? bu_own : bu_oth;
#pragma unroll
          for (int mt = 0; mt < M_TILES; ++mt) {
            const half16_t a0 = load_a_frag_lds(&s_X[mt * 16 + lane16][ib32 * 32]);
            acc_g[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bg0, acc_g[mt]);
            acc_u[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bu0, acc_u[mt]);
            const half16_t a1 = load_a_frag_lds(&s_X[mt * 16 + lane16][ib32 * 32 + 16]);
            acc_g[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bg1, acc_g[mt]);
            acc_u[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bu1, acc_u[mt]);
          }
        }
      }
    } else if (wg_row != nullptr) {
      const uint8_t* blkg = wg_row + static_cast<size_t>(kb) * 98ULL;
      const uint8_t* blku = wu_row + static_cast<size_t>(kb) * 98ULL;
      uint16_t dg_bits, du_bits;
      memcpy(&dg_bits, blkg, 2);
      memcpy(&du_bits, blku, 2);
      const float dg = __half2float(__ushort_as_half(dg_bits));
      const float du = __half2float(__ushort_as_half(du_bits));

#pragma unroll
      for (int ib32 = 0; ib32 < 8; ++ib32) {
        uint32_t auxg, auxu;
        memcpy(&auxg, blkg + 66 + ib32 * 4, 4);
        memcpy(&auxu, blku + 66 + ib32 * 4, 4);
        const float dbg = dg * (0.5f + static_cast<float>(auxg >> 28)) * 0.5f;
        const float dbu = du * (0.5f + static_cast<float>(auxu >> 28)) * 0.5f;

        const half16_t bg_own = dequant_iq3xxs_16_h2(blkg + 2 + ib32 * 8, auxg, dbg, is_hi, s_grid_h2);
        const half16_t bg_oth = shfl_xor16_half16(bg_own);
        const half16_t bg0 = is_hi ? bg_oth : bg_own;
        const half16_t bg1 = is_hi ? bg_own : bg_oth;

        const half16_t bu_own = dequant_iq3xxs_16_h2(blku + 2 + ib32 * 8, auxu, dbu, is_hi, s_grid_h2);
        const half16_t bu_oth = shfl_xor16_half16(bu_own);
        const half16_t bu0 = is_hi ? bu_oth : bu_own;
        const half16_t bu1 = is_hi ? bu_own : bu_oth;

#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
          const half16_t a0 = load_a_frag_lds(&s_X[mt * 16 + lane16][ib32 * 32]);
          acc_g[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bg0, acc_g[mt]);
          acc_u[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bu0, acc_u[mt]);
          const half16_t a1 = load_a_frag_lds(&s_X[mt * 16 + lane16][ib32 * 32 + 16]);
          acc_g[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bg1, acc_g[mt]);
          acc_u[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bu1, acc_u[mt]);
        }
      }
    }
    __syncthreads();
  }

  if (n_row < N) {
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
#pragma unroll
      for (int vg = 0; vg < 8; ++vg) {
        const int gm = m_base + mt * 16 + vg * 2 + is_hi;
        if (gm < M) {
          const float g = acc_g[mt][vg];
          const float u = acc_u[mt][vg];
          const float v = (g / (1.0f + expf(-g))) * u;
          const size_t idx = static_cast<size_t>(gm) * N + n_row;
          if (out_f32) out_f32[idx] = v;
          if (out_f16) out_f16[idx] = __half_as_ushort(__float2half(v));
        }
      }
    }
  }
}

// ============================================================================
// 3a. M<=16 RDNA3 Wave32-per-Block FP16 WMMA Q4_K GEMM (ZERO LDS, ZERO barriers!)
// ============================================================================
__global__ void __launch_bounds__(32) gemm_wmma_q4k_m16_kernel(
    const uint8_t* __restrict__ W,
    const uint16_t* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K,
    float output_mult,
    float softcap) {
  const int lane = threadIdx.x;
  const int lane16 = lane & 15;
  const int is_hi = lane >> 4;
  const int n_row = blockIdx.x * 16 + lane16;
  if (n_row >= N) return;

  const int nb = K >> 8;
  const uint8_t* w_row = W + static_cast<size_t>(n_row) * nb * 144ULL;
  float8_t acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  for (int kb = 0; kb < nb; ++kb) {
    const int k_base = kb * 256;
    const uint8_t* blk = w_row + static_cast<size_t>(kb) * 144ULL;
    const __half2 dm = *reinterpret_cast<const __half2*>(blk);
    const float d = __half2float(__low2half(dm));
    const float dmin = __half2float(__high2half(dm));
    const uint8_t* sc_ptr = blk + 4;
    const uint8_t* qs = blk + 16;

#pragma unroll
    for (int j64 = 0; j64 < 4; ++j64) {
      uint8_t sc0, m0, sc1, m1;
      get_scale_min_k4(2 * j64, sc_ptr, sc0, m0);
      get_scale_min_k4(2 * j64 + 1, sc_ptr, sc1, m1);
      const uint8_t* q32 = qs + j64 * 32;

      {
        const half16_t b_own = dequant_q4k_16(q32 + is_hi * 16, d * sc0, dmin * m0, 0);
        const half16_t b_oth = shfl_xor16_half16(b_own);
        const half16_t a0 = load_a_frag_global(X, lane16, M, K, k_base + j64 * 64);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, is_hi ? b_oth : b_own, acc);
        const half16_t a1 = load_a_frag_global(X, lane16, M, K, k_base + j64 * 64 + 16);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, is_hi ? b_own : b_oth, acc);
      }
      {
        const half16_t b_own = dequant_q4k_16(q32 + is_hi * 16, d * sc1, dmin * m1, 1);
        const half16_t b_oth = shfl_xor16_half16(b_own);
        const half16_t a0 = load_a_frag_global(X, lane16, M, K, k_base + j64 * 64 + 32);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, is_hi ? b_oth : b_own, acc);
        const half16_t a1 = load_a_frag_global(X, lane16, M, K, k_base + j64 * 64 + 48);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, is_hi ? b_own : b_oth, acc);
      }
    }
  }

#pragma unroll
  for (int vg = 0; vg < 8; ++vg) {
    const int gm = vg * 2 + is_hi;
    if (gm < M) {
      float v = acc[vg] * output_mult;
      if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
      Y[static_cast<size_t>(gm) * N + n_row] = v;
    }
  }
}

// ============================================================================
// 3b. M<=16 & Prefill RDNA3 FP16 WMMA Q4_K GEMM (with 16-row Tile-SOA REPACK16!)
// ============================================================================
template <int M_TILES, bool REPACK16 = false>
__global__ void __launch_bounds__(128) gemm_wmma_q4k_kernel(
    const uint8_t* __restrict__ W,
    const uint16_t* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K,
    float output_mult,
    float softcap) {
  constexpr int BM = M_TILES * 16;
  constexpr int X_STRIDE = 264;
  __shared__ _Float16 s_X[BM][X_STRIDE];

  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int is_hi = lane >> 4;

  const int grp = blockIdx.x * 4 + wave;
  const int n_row = grp * 16 + lane16;
  const int m_base = blockIdx.y * BM;
  const int nb = K >> 8;
  const uint8_t* w_row = (!REPACK16 && n_row < N) ? (W + static_cast<size_t>(n_row) * nb * 144ULL) : nullptr;
  const uint8_t* w_grp = (REPACK16 && n_row < N) ? (W + static_cast<size_t>(grp) * nb * 2304ULL) : nullptr;

  float8_t acc[M_TILES];
#pragma unroll
  for (int mt = 0; mt < M_TILES; ++mt) {
    acc[mt] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  }

  for (int kb = 0; kb < nb; ++kb) {
    const int k_base = kb * 256;
    for (int idx = tid; idx < BM * 32; idx += 128) {
      const int mr = idx >> 5;
      const int kc = (idx & 31) << 3;
      const int gm = m_base + mr;
      uint4 v = {0u, 0u, 0u, 0u};
      if (gm < M) {
        v = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(gm) * K + k_base + kc);
      }
      *reinterpret_cast<uint4*>(&s_X[mr][kc]) = v;
    }
    __syncthreads();

    if constexpr (REPACK16) {
      if (w_grp != nullptr) {
        const uint8_t* tile = w_grp + static_cast<size_t>(kb) * 2304ULL;
        const uint32_t dm_u32 = reinterpret_cast<const uint32_t*>(tile)[lane16];
        const __half2 dm = *reinterpret_cast<const __half2*>(&dm_u32);
        const float d = __half2float(__low2half(dm));
        const float dmin = __half2float(__high2half(dm));
        const uint32_t* sc_arr = reinterpret_cast<const uint32_t*>(tile + 64);
        uint32_t sc_u32[3] = {sc_arr[lane16], sc_arr[16 + lane16], sc_arr[32 + lane16]};
        const uint8_t* sc_ptr = reinterpret_cast<const uint8_t*>(sc_u32);
        const uint4* qs_arr = reinterpret_cast<const uint4*>(tile + 256);
#pragma unroll
        for (int j64 = 0; j64 < 4; ++j64) {
          uint8_t sc0, m0, sc1, m1;
          get_scale_min_k4(2 * j64, sc_ptr, sc0, m0);
          get_scale_min_k4(2 * j64 + 1, sc_ptr, sc1, m1);
          const uint4 q16 = qs_arr[j64 * 32 + lane];
          {
            const half16_t b_own = dequant_q4k_16_u4(q16, d * sc0, dmin * m0, 0);
            const half16_t b_oth = shfl_xor16_half16(b_own);
            const half16_t b0 = is_hi ? b_oth : b_own;
            const half16_t b1 = is_hi ? b_own : b_oth;
#pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
              const half16_t a0 = load_a_frag_lds(&s_X[mt * 16 + lane16][j64 * 64]);
              acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, acc[mt]);
              const half16_t a1 = load_a_frag_lds(&s_X[mt * 16 + lane16][j64 * 64 + 16]);
              acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, acc[mt]);
            }
          }
          {
            const half16_t b_own = dequant_q4k_16_u4(q16, d * sc1, dmin * m1, 1);
            const half16_t b_oth = shfl_xor16_half16(b_own);
            const half16_t b0 = is_hi ? b_oth : b_own;
            const half16_t b1 = is_hi ? b_own : b_oth;
#pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
              const half16_t a0 = load_a_frag_lds(&s_X[mt * 16 + lane16][j64 * 64 + 32]);
              acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, acc[mt]);
              const half16_t a1 = load_a_frag_lds(&s_X[mt * 16 + lane16][j64 * 64 + 48]);
              acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, acc[mt]);
            }
          }
        }
      }
    } else if (w_row != nullptr) {
      const uint8_t* blk = w_row + static_cast<size_t>(kb) * 144ULL;
      const __half2 dm = *reinterpret_cast<const __half2*>(blk);
      const float d = __half2float(__low2half(dm));
      const float dmin = __half2float(__high2half(dm));
      const uint8_t* sc_ptr = blk + 4;
      const uint8_t* qs = blk + 16;

#pragma unroll
      for (int j64 = 0; j64 < 4; ++j64) {
        uint8_t sc0, m0, sc1, m1;
        get_scale_min_k4(2 * j64, sc_ptr, sc0, m0);
        get_scale_min_k4(2 * j64 + 1, sc_ptr, sc1, m1);
        const uint8_t* q32 = qs + j64 * 32;

        {
          const half16_t b_own = dequant_q4k_16(q32 + is_hi * 16, d * sc0, dmin * m0, 0);
          const half16_t b_oth = shfl_xor16_half16(b_own);
          const half16_t b0 = is_hi ? b_oth : b_own;
          const half16_t b1 = is_hi ? b_own : b_oth;
#pragma unroll
          for (int mt = 0; mt < M_TILES; ++mt) {
            const half16_t a0 = load_a_frag_lds(&s_X[mt * 16 + lane16][j64 * 64]);
            acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, acc[mt]);
            const half16_t a1 = load_a_frag_lds(&s_X[mt * 16 + lane16][j64 * 64 + 16]);
            acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, acc[mt]);
          }
        }
        {
          const half16_t b_own = dequant_q4k_16(q32 + is_hi * 16, d * sc1, dmin * m1, 1);
          const half16_t b_oth = shfl_xor16_half16(b_own);
          const half16_t b0 = is_hi ? b_oth : b_own;
          const half16_t b1 = is_hi ? b_own : b_oth;
#pragma unroll
          for (int mt = 0; mt < M_TILES; ++mt) {
            const half16_t a0 = load_a_frag_lds(&s_X[mt * 16 + lane16][j64 * 64 + 32]);
            acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, acc[mt]);
            const half16_t a1 = load_a_frag_lds(&s_X[mt * 16 + lane16][j64 * 64 + 48]);
            acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, acc[mt]);
          }
        }
      }
    }
    __syncthreads();
  }

  if (n_row < N) {
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
#pragma unroll
      for (int vg = 0; vg < 8; ++vg) {
        const int gm = m_base + mt * 16 + vg * 2 + is_hi;
        if (gm < M) {
          float v = acc[mt][vg] * output_mult;
          if (softcap > 0.0f) {
            v = softcap * tanhf(v / softcap);
          }
          Y[static_cast<size_t>(gm) * N + n_row] = v;
        }
      }
    }
  }
}

// ============================================================================
// 4. M<=16 Fused Q4_K Gate + Up + SiLU WMMA (4 Waves/Block, s_X LDS, REPACK16!)
// ============================================================================
template <bool REPACK16 = false>
__global__ void __launch_bounds__(128) gemm_wmma_q4k_fused_gu_silu_kernel(
    const uint8_t* __restrict__ Wg,
    const uint8_t* __restrict__ Wu,
    const uint16_t* __restrict__ X,
    uint16_t* __restrict__ out_f16,
    int M, int N, int K) {
  constexpr int X_STRIDE = 264;
  __shared__ _Float16 s_X[16][X_STRIDE];

  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int is_hi = lane >> 4;
  const int grp = blockIdx.x * 4 + wave;
  const int n_row = grp * 16 + lane16;
  const int nb = K >> 8;
  const uint8_t* wg_row = (!REPACK16 && n_row < N) ? (Wg + static_cast<size_t>(n_row) * nb * 144ULL) : nullptr;
  const uint8_t* wu_row = (!REPACK16 && n_row < N) ? (Wu + static_cast<size_t>(n_row) * nb * 144ULL) : nullptr;
  const uint8_t* wg_grp = (REPACK16 && n_row < N) ? (Wg + static_cast<size_t>(grp) * nb * 2304ULL) : nullptr;
  const uint8_t* wu_grp = (REPACK16 && n_row < N) ? (Wu + static_cast<size_t>(grp) * nb * 2304ULL) : nullptr;

  float8_t acc_g = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float8_t acc_u = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  for (int kb = 0; kb < nb; ++kb) {
    const int k_base = kb * 256;
    for (int idx = tid; idx < 16 * 32; idx += 128) {
      const int mr = idx >> 5;
      const int kc = (idx & 31) << 3;
      uint4 v = {0u, 0u, 0u, 0u};
      if (mr < M) v = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(mr) * K + k_base + kc);
      *reinterpret_cast<uint4*>(&s_X[mr][kc]) = v;
    }
    __syncthreads();

    if constexpr (REPACK16) {
      if (wg_grp != nullptr) {
        const uint8_t* tileg = wg_grp + static_cast<size_t>(kb) * 2304ULL;
        const uint8_t* tileu = wu_grp + static_cast<size_t>(kb) * 2304ULL;
        const uint32_t dmg_u = reinterpret_cast<const uint32_t*>(tileg)[lane16];
        const uint32_t dmu_u = reinterpret_cast<const uint32_t*>(tileu)[lane16];
        const __half2 dmg = *reinterpret_cast<const __half2*>(&dmg_u);
        const __half2 dmu = *reinterpret_cast<const __half2*>(&dmu_u);
        const float dg = __half2float(__low2half(dmg)), dming = __half2float(__high2half(dmg));
        const float du = __half2float(__low2half(dmu)), dminu = __half2float(__high2half(dmu));
        const uint32_t* scg_arr = reinterpret_cast<const uint32_t*>(tileg + 64);
        const uint32_t* scu_arr = reinterpret_cast<const uint32_t*>(tileu + 64);
        uint32_t scg_u32[3] = {scg_arr[lane16], scg_arr[16 + lane16], scg_arr[32 + lane16]};
        uint32_t scu_u32[3] = {scu_arr[lane16], scu_arr[16 + lane16], scu_arr[32 + lane16]};
        const uint8_t* scg_p = reinterpret_cast<const uint8_t*>(scg_u32);
        const uint8_t* scu_p = reinterpret_cast<const uint8_t*>(scu_u32);
        const uint4* qsg_arr = reinterpret_cast<const uint4*>(tileg + 256);
        const uint4* qsu_arr = reinterpret_cast<const uint4*>(tileu + 256);
#pragma unroll
        for (int j64 = 0; j64 < 4; ++j64) {
          uint8_t scg0, mg0, scg1, mg1, scu0, mu0, scu1, mu1;
          get_scale_min_k4(2 * j64, scg_p, scg0, mg0);
          get_scale_min_k4(2 * j64 + 1, scg_p, scg1, mg1);
          get_scale_min_k4(2 * j64, scu_p, scu0, mu0);
          get_scale_min_k4(2 * j64 + 1, scu_p, scu1, mu1);
          const uint4 qg16 = qsg_arr[j64 * 32 + lane];
          const uint4 qu16 = qsu_arr[j64 * 32 + lane];
          {
            const half16_t a0 = load_a_frag_lds(&s_X[lane16][j64 * 64]);
            const half16_t a1 = load_a_frag_lds(&s_X[lane16][j64 * 64 + 16]);
            const half16_t bg_own = dequant_q4k_16_u4(qg16, dg * scg0, dming * mg0, 0);
            const half16_t bg_oth = shfl_xor16_half16(bg_own);
            acc_g = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, is_hi ? bg_oth : bg_own, acc_g);
            acc_g = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, is_hi ? bg_own : bg_oth, acc_g);

            const half16_t bu_own = dequant_q4k_16_u4(qu16, du * scu0, dminu * mu0, 0);
            const half16_t bu_oth = shfl_xor16_half16(bu_own);
            acc_u = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, is_hi ? bu_oth : bu_own, acc_u);
            acc_u = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, is_hi ? bu_own : bu_oth, acc_u);
          }
          {
            const half16_t a0 = load_a_frag_lds(&s_X[lane16][j64 * 64 + 32]);
            const half16_t a1 = load_a_frag_lds(&s_X[lane16][j64 * 64 + 48]);
            const half16_t bg_own = dequant_q4k_16_u4(qg16, dg * scg1, dming * mg1, 1);
            const half16_t bg_oth = shfl_xor16_half16(bg_own);
            acc_g = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, is_hi ? bg_oth : bg_own, acc_g);
            acc_g = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, is_hi ? bg_own : bg_oth, acc_g);

            const half16_t bu_own = dequant_q4k_16_u4(qu16, du * scu1, dminu * mu1, 1);
            const half16_t bu_oth = shfl_xor16_half16(bu_own);
            acc_u = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, is_hi ? bu_oth : bu_own, acc_u);
            acc_u = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, is_hi ? bu_own : bu_oth, acc_u);
          }
          __builtin_amdgcn_sched_barrier(0);
        }
      }
    } else if (wg_row != nullptr) {
      const uint8_t* blkg = wg_row + static_cast<size_t>(kb) * 144ULL;
      const uint8_t* blku = wu_row + static_cast<size_t>(kb) * 144ULL;
      const __half2 dmg = *reinterpret_cast<const __half2*>(blkg);
      const __half2 dmu = *reinterpret_cast<const __half2*>(blku);
      const float dg = __half2float(__low2half(dmg)), dming = __half2float(__high2half(dmg));
      const float du = __half2float(__low2half(dmu)), dminu = __half2float(__high2half(dmu));

#pragma unroll
      for (int j64 = 0; j64 < 4; ++j64) {
        uint8_t scg0, mg0, scg1, mg1, scu0, mu0, scu1, mu1;
        get_scale_min_k4(2 * j64, blkg + 4, scg0, mg0);
        get_scale_min_k4(2 * j64 + 1, blkg + 4, scg1, mg1);
        get_scale_min_k4(2 * j64, blku + 4, scu0, mu0);
        get_scale_min_k4(2 * j64 + 1, blku + 4, scu1, mu1);

        const uint8_t* qg = blkg + 16 + j64 * 32;
        const uint8_t* qu = blku + 16 + j64 * 32;

        {
          const half16_t a0 = load_a_frag_lds(&s_X[lane16][j64 * 64]);
          const half16_t a1 = load_a_frag_lds(&s_X[lane16][j64 * 64 + 16]);
          const half16_t bg_own = dequant_q4k_16(qg + is_hi * 16, dg * scg0, dming * mg0, 0);
          const half16_t bg_oth = shfl_xor16_half16(bg_own);
          acc_g = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, is_hi ? bg_oth : bg_own, acc_g);
          acc_g = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, is_hi ? bg_own : bg_oth, acc_g);

          const half16_t bu_own = dequant_q4k_16(qu + is_hi * 16, du * scu0, dminu * mu0, 0);
          const half16_t bu_oth = shfl_xor16_half16(bu_own);
          acc_u = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, is_hi ? bu_oth : bu_own, acc_u);
          acc_u = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, is_hi ? bu_own : bu_oth, acc_u);
        }
        {
          const half16_t a0 = load_a_frag_lds(&s_X[lane16][j64 * 64 + 32]);
          const half16_t a1 = load_a_frag_lds(&s_X[lane16][j64 * 64 + 48]);
          const half16_t bg_own = dequant_q4k_16(qg + is_hi * 16, dg * scg1, dming * mg1, 1);
          const half16_t bg_oth = shfl_xor16_half16(bg_own);
          acc_g = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, is_hi ? bg_oth : bg_own, acc_g);
          acc_g = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, is_hi ? bg_own : bg_oth, acc_g);

          const half16_t bu_own = dequant_q4k_16(qu + is_hi * 16, du * scu1, dminu * mu1, 1);
          const half16_t bu_oth = shfl_xor16_half16(bu_own);
          acc_u = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, is_hi ? bu_oth : bu_own, acc_u);
          acc_u = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, is_hi ? bu_own : bu_oth, acc_u);
        }
        __builtin_amdgcn_sched_barrier(0);
      }
    }
    __syncthreads();
  }

  if (n_row < N) {
#pragma unroll
    for (int vg = 0; vg < 8; ++vg) {
      const int gm = vg * 2 + is_hi;
      if (gm < M) {
        const float g = acc_g[vg];
        const float u = acc_u[vg];
        const float v = (g / (1.0f + expf(-g))) * u;
        out_f16[static_cast<size_t>(gm) * N + n_row] = __half_as_ushort(__float2half(v));
      }
    }
  }
}

// ============================================================================
// 5a. M<=16 Split-K Q8_0 WMMA (fixes 4-block 56-CU idle on N=256 W_k/W_v: 6.1ms -> <0.6ms!)
//     16 rows/block (1 Wave32), Split-K = 4 (blockIdx.y = 0..3) -> 64 blocks on 60 CUs!
// ============================================================================
__global__ void __launch_bounds__(32) gemm_wmma_q8_0_m16_splitk_kernel(
    const uint8_t* __restrict__ W,
    const uint16_t* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K, int split_k) {
  const int lane = threadIdx.x;
  const int lane16 = lane & 15;
  const int is_hi = lane >> 4;
  const int n_row = blockIdx.x * 16 + lane16;
  if (n_row >= N) return;

  const int nb32 = K >> 5;
  const int sk = blockIdx.y;
  const int b_beg = (nb32 * sk) / split_k;
  const int b_end = (nb32 * (sk + 1)) / split_k;
  const uint8_t* w_row = W + static_cast<size_t>(n_row) * nb32 * 34ULL;

  float8_t acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

#pragma unroll 1
  for (int ib = b_beg; ib < b_end; ++ib) {
    const uint8_t* blk = w_row + static_cast<size_t>(ib) * 34ULL;
    uint16_t d_bits;
    memcpy(&d_bits, blk, 2);
    const float d = __half2float(__ushort_as_half(d_bits));
    const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2 + is_hi * 16);
    half16_t b_own;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      b_own[j] = static_cast<_Float16>(d * static_cast<float>(qs[j]));
    }
    const half16_t b_oth = shfl_xor16_half16(b_own);
    const half16_t a0 = load_a_frag_global(X, lane16, M, K, ib * 32);
    acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, is_hi ? b_oth : b_own, acc);
    const half16_t a1 = load_a_frag_global(X, lane16, M, K, ib * 32 + 16);
    acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, is_hi ? b_own : b_oth, acc);
  }

#pragma unroll
  for (int vg = 0; vg < 8; ++vg) {
    const int gm = vg * 2 + is_hi;
    if (gm < M) {
      if (split_k == 1) {
        Y[static_cast<size_t>(gm) * N + n_row] = acc[vg];
      } else {
        atomicAdd(&Y[static_cast<size_t>(gm) * N + n_row], acc[vg]);
      }
    }
  }
}

// ============================================================================
// 5b. Unified RDNA3 FP16 WMMA Q8_0 GEMM (Prefill M>16)
// ============================================================================
template <int M_TILES>
__global__ void __launch_bounds__(128) gemm_wmma_q8_0_kernel(
    const uint8_t* __restrict__ W,
    const uint16_t* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K) {
  constexpr int BM = M_TILES * 16;
  constexpr int X_STRIDE = 136;  // BK = 128 (+8 pad)
  __shared__ _Float16 s_X[BM][X_STRIDE];

  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int is_hi = lane >> 4;

  const int n_row = blockIdx.x * 64 + wave * 16 + lane16;
  const int m_base = blockIdx.y * BM;
  const int nb32 = K >> 5;
  const uint8_t* w_row = (n_row < N) ? (W + static_cast<size_t>(n_row) * nb32 * 34ULL) : nullptr;

  float8_t acc[M_TILES];
#pragma unroll
  for (int mt = 0; mt < M_TILES; ++mt) {
    acc[mt] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  }

  for (int k_base = 0; k_base < K; k_base += 128) {
    for (int idx = tid; idx < BM * 16; idx += 128) {
      const int mr = idx >> 4;
      const int kc = (idx & 15) << 3;
      const int gm = m_base + mr;
      uint4 v = {0u, 0u, 0u, 0u};
      if (gm < M) {
        v = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(gm) * K + k_base + kc);
      }
      *reinterpret_cast<uint4*>(&s_X[mr][kc]) = v;
    }
    __syncthreads();

    if (w_row != nullptr) {
      const int b0 = k_base >> 5;
#pragma unroll
      for (int ib = 0; ib < 4; ++ib) {
        const uint8_t* blk = w_row + static_cast<size_t>(b0 + ib) * 34ULL;
        uint16_t d_bits;
        memcpy(&d_bits, blk, 2);
        const float d = __half2float(__ushort_as_half(d_bits));
        const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2 + is_hi * 16);
        half16_t b_own;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
          b_own[j] = static_cast<_Float16>(d * static_cast<float>(qs[j]));
        }
        const half16_t b_oth = shfl_xor16_half16(b_own);
        const half16_t b0_f = is_hi ? b_oth : b_own;
        const half16_t b1_f = is_hi ? b_own : b_oth;

#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
          const half16_t a0 = load_a_frag_lds(&s_X[mt * 16 + lane16][ib * 32]);
          acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0_f, acc[mt]);
          const half16_t a1 = load_a_frag_lds(&s_X[mt * 16 + lane16][ib * 32 + 16]);
          acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1_f, acc[mt]);
        }
      }
    }
    __syncthreads();
  }

  if (n_row < N) {
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
#pragma unroll
      for (int vg = 0; vg < 8; ++vg) {
        const int gm = m_base + mt * 16 + vg * 2 + is_hi;
        if (gm < M) {
          Y[static_cast<size_t>(gm) * N + n_row] = acc[mt][vg];
        }
      }
    }
  }
}

// ============================================================================
// 6. Unified RDNA3 FP16 WMMA BF16 GEMM (DFlash-2 conv_proj, selector_hidden)
// ============================================================================
__global__ void __launch_bounds__(128) gemm_wmma_bf16_kernel(
    const uint16_t* __restrict__ W,
    const uint16_t* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K) {
  constexpr int X_STRIDE = 136;
  __shared__ _Float16 s_X[16][X_STRIDE];

  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int is_hi = lane >> 4;

  const int n_row = blockIdx.x * 64 + wave * 16 + lane16;
  const int m_base = blockIdx.y * 16;
  const uint16_t* w_row = (n_row < N) ? (W + static_cast<size_t>(n_row) * K) : nullptr;

  float8_t acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  for (int k_base = 0; k_base < K; k_base += 128) {
    for (int idx = tid; idx < 16 * 16; idx += 128) {
      const int mr = idx >> 4;
      const int kc = (idx & 15) << 3;
      const int gm = m_base + mr;
      uint4 v = {0u, 0u, 0u, 0u};
      if (gm < M) {
        v = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(gm) * K + k_base + kc);
      }
      *reinterpret_cast<uint4*>(&s_X[mr][kc]) = v;
    }
    __syncthreads();

    if (w_row != nullptr) {
#pragma unroll
      for (int ib = 0; ib < 4; ++ib) {
        const uint16_t* wp = w_row + k_base + ib * 32 + is_hi * 16;
        half16_t b_own;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
          b_own[j] = static_cast<_Float16>(bf16_to_f32(wp[j]));
        }
        const half16_t b_oth = shfl_xor16_half16(b_own);
        const half16_t b0_f = is_hi ? b_oth : b_own;
        const half16_t b1_f = is_hi ? b_own : b_oth;
        const half16_t a0 = load_a_frag_lds(&s_X[lane16][ib * 32]);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0_f, acc);
        const half16_t a1 = load_a_frag_lds(&s_X[lane16][ib * 32 + 16]);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1_f, acc);
      }
    }
    __syncthreads();
  }

  if (n_row < N) {
#pragma unroll
    for (int vg = 0; vg < 8; ++vg) {
      const int gm = m_base + vg * 2 + is_hi;
      if (gm < M) {
        Y[static_cast<size_t>(gm) * N + n_row] = acc[vg];
      }
    }
  }
}

// ============================================================================
// 7. Batched Embedding + Optional Weightless embd_norm
// ============================================================================
__global__ void embd_q4k_batched_kernel(
    const uint8_t* __restrict__ tok_embd,
    const int32_t* __restrict__ tokens,
    float* __restrict__ out,
    int H, int apply_embd_norm, float eps) {
  const int m = blockIdx.x;
  const int tok = tokens[m];
  const int nb = H >> 8;
  const uint8_t* row = tok_embd + static_cast<size_t>(tok) * nb * 144ULL;
  float* dst = out + static_cast<size_t>(m) * H;

  const int tid = threadIdx.x;
  float ss = 0.0f;
  for (int i = tid; i < H; i += blockDim.x) {
    const int kb = i >> 8;
    const int off = i & 255;
    const uint8_t* blk = row + static_cast<size_t>(kb) * 144ULL;
    const __half2 dm = *reinterpret_cast<const __half2*>(blk);
    const float d = __half2float(__low2half(dm));
    const float dmin = __half2float(__high2half(dm));
    const int j64 = off >> 6;
    const int in64 = off & 63;
    const int is_hi = in64 >> 5;
    const int idx = in64 & 31;
    uint8_t sc, mn;
    get_scale_min_k4(2 * j64 + is_hi, blk + 4, sc, mn);
    const uint8_t qbyte = blk[16 + j64 * 32 + idx];
    const uint8_t qv = is_hi ? (qbyte >> 4) : (qbyte & 0x0FU);
    const float val = d * static_cast<float>(sc) * static_cast<float>(qv) - dmin * static_cast<float>(mn);
    dst[i] = val;
    ss += val * val;
  }

  if (apply_embd_norm) {
    __shared__ float s_red[32];
    ss = warp_sum32(ss);
    if ((tid & 31) == 0) s_red[tid >> 5] = ss;
    __syncthreads();
    const int nwarps = blockDim.x >> 5;
    float tot = (tid < nwarps) ? s_red[tid] : 0.0f;
    if (tid < 32) tot = warp_sum32(tot);
    if (tid == 0) s_red[0] = rsqrtf(tot / static_cast<float>(H) + eps);
    __syncthreads();
    const float inv = s_red[0];
    for (int i = tid; i < H; i += blockDim.x) {
      dst[i] *= inv;
    }
  }
}

__global__ void f32_to_f16_batched_kernel(const float* __restrict__ in, uint16_t* __restrict__ out, int total) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < total) {
    out[i] = __half_as_ushort(__float2half(in[i]));
  }
}

__global__ void rmsnorm_batched_f16_kernel(
    const float* __restrict__ in,
    const float* __restrict__ w,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    int H, float eps) {
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  const float* src = in + static_cast<size_t>(m) * H;
  float* dst32 = out_f32 ? (out_f32 + static_cast<size_t>(m) * H) : nullptr;
  uint16_t* dst16 = out_f16 ? (out_f16 + static_cast<size_t>(m) * H) : nullptr;

  float ss = 0.0f;
  for (int i = tid; i < H; i += blockDim.x) {
    const float v = src[i];
    ss += v * v;
  }
  __shared__ float s_red[32];
  ss = warp_sum32(ss);
  if ((tid & 31) == 0) s_red[tid >> 5] = ss;
  __syncthreads();
  const int nwarps = blockDim.x >> 5;
  float tot = (tid < nwarps) ? s_red[tid] : 0.0f;
  if (tid < 32) tot = warp_sum32(tot);
  if (tid == 0) s_red[0] = rsqrtf(tot / static_cast<float>(H) + eps);
  __syncthreads();
  const float inv = s_red[0];

  for (int i = tid; i < H; i += blockDim.x) {
    const float y = src[i] * inv * (w ? w[i] : 1.0f);
    if (dst32) dst32[i] = y;
    if (dst16) dst16[i] = __half_as_ushort(__float2half(y));
  }
}

__global__ void post_norm_res_next_norm_batched_f16_kernel(
    float* __restrict__ res,
    const float* __restrict__ sub,
    const float* __restrict__ w_post,
    const float* __restrict__ w_next,
    float* __restrict__ norm_f32,
    uint16_t* __restrict__ norm_f16,
    int H, float eps_post, float eps_next) {
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  float* r_row = res + static_cast<size_t>(m) * H;
  const float* s_row = sub + static_cast<size_t>(m) * H;
  float* n32 = norm_f32 ? (norm_f32 + static_cast<size_t>(m) * H) : nullptr;
  uint16_t* n16 = norm_f16 ? (norm_f16 + static_cast<size_t>(m) * H) : nullptr;

  __shared__ float s_red[32];
  float ss1 = 0.0f;
  for (int i = tid; i < H; i += blockDim.x) {
    const float v = s_row[i];
    ss1 += v * v;
  }
  ss1 = warp_sum32(ss1);
  if ((tid & 31) == 0) s_red[tid >> 5] = ss1;
  __syncthreads();
  const int nwarps = blockDim.x >> 5;
  float tot1 = (tid < nwarps) ? s_red[tid] : 0.0f;
  if (tid < 32) tot1 = warp_sum32(tot1);
  if (tid == 0) s_red[0] = rsqrtf(tot1 / static_cast<float>(H) + eps_post);
  __syncthreads();
  const float inv1 = s_red[0];

  float ss2 = 0.0f;
  for (int i = tid; i < H; i += blockDim.x) {
    const float nr = r_row[i] + s_row[i] * inv1 * w_post[i];
    r_row[i] = nr;
    ss2 += nr * nr;
  }
  ss2 = warp_sum32(ss2);
  if ((tid & 31) == 0) s_red[tid >> 5] = ss2;
  __syncthreads();
  float tot2 = (tid < nwarps) ? s_red[tid] : 0.0f;
  if (tid < 32) tot2 = warp_sum32(tot2);
  if (tid == 0) s_red[0] = rsqrtf(tot2 / static_cast<float>(H) + eps_next);
  __syncthreads();
  const float inv2 = s_red[0];

  for (int i = tid; i < H; i += blockDim.x) {
    const float y = r_row[i] * inv2 * w_next[i];
    if (n32) n32[i] = y;
    if (n16) n16[i] = __half_as_ushort(__float2half(y));
  }
}

__global__ void post_norm_add_residual_batched_kernel(
    float* __restrict__ res,
    const float* __restrict__ sub,
    const float* __restrict__ w_post,
    int H, float eps_post) {
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  float* r_row = res + static_cast<size_t>(m) * H;
  const float* s_row = sub + static_cast<size_t>(m) * H;
  __shared__ float s_red[32];
  float ss = 0.0f;
  for (int i = tid; i < H; i += blockDim.x) {
    const float v = s_row[i];
    ss += v * v;
  }
  ss = warp_sum32(ss);
  if ((tid & 31) == 0) s_red[tid >> 5] = ss;
  __syncthreads();
  const int nwarps = blockDim.x >> 5;
  float tot = (tid < nwarps) ? s_red[tid] : 0.0f;
  if (tid < 32) tot = warp_sum32(tot);
  if (tid == 0) s_red[0] = rsqrtf(tot / static_cast<float>(H) + eps_post);
  __syncthreads();
  const float inv = s_red[0];
  for (int i = tid; i < H; i += blockDim.x) {
    r_row[i] += s_row[i] * inv * w_post[i];
  }
}

// ============================================================================
// 8. Batched QK-Norm + RoPE (Interleaved or NeoX) + Optional KV Store
//    Grid: (n_q_heads + n_kv_heads, M), Block: 64 threads (1 thread per pair!)
// ============================================================================
__global__ void qknorm_rope_kvstore_batched_kernel(
    float* __restrict__ Q,
    float* __restrict__ K,
    const float* __restrict__ V,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    uint16_t* __restrict__ k_cache,
    uint16_t* __restrict__ v_cache,
    int start_pos,
    int n_q_heads,
    int n_kv_heads,
    int kv_cap,
    int apply_rope,
    int is_neox,
    float rope_theta,
    float eps,
    const int32_t* __restrict__ d_pos_ptr) {
  const int h_idx = blockIdx.x;
  const int m = blockIdx.y;
  const int pair = threadIdx.x;  // 0..63 (head_dim = 128)
  const int pos = (d_pos_ptr ? *d_pos_ptr : start_pos) + m;

  const bool is_q = (h_idx < n_q_heads);
  const int hd = is_q ? h_idx : (h_idx - n_q_heads);
  float* vec = is_q
                   ? (Q + (static_cast<size_t>(m) * n_q_heads + hd) * 128ULL)
                   : (K + (static_cast<size_t>(m) * n_kv_heads + hd) * 128ULL);
  const float* nw = is_q ? q_norm : k_norm;

  const int i0 = is_neox ? pair : (pair * 2);
  const int i1 = is_neox ? (pair + 64) : (pair * 2 + 1);

  float x0 = vec[i0];
  float x1 = vec[i1];

  // RMSNorm over 128 elements (64 threads = 2 warps)
  __shared__ float s_ss[2];
  float ss = x0 * x0 + x1 * x1;
  ss = warp_sum32(ss);
  if ((pair & 31) == 0) s_ss[pair >> 5] = ss;
  __syncthreads();
  const float inv = rsqrtf((s_ss[0] + s_ss[1]) / 128.0f + eps);
  x0 *= inv * (nw ? nw[i0] : 1.0f);
  x1 *= inv * (nw ? nw[i1] : 1.0f);

  if (apply_rope) {
    const float freq = powf(rope_theta, -2.0f * static_cast<float>(pair) / 128.0f);
    const float ang = static_cast<float>(pos) * freq;
    float s, c;
    sincosf(ang, &s, &c);
    const float r0 = x0 * c - x1 * s;
    const float r1 = x0 * s + x1 * c;
    x0 = r0;
    x1 = r1;
  }

  vec[i0] = x0;
  vec[i1] = x1;

  if (!is_q && k_cache != nullptr && v_cache != nullptr) {
    const int slot = pos % kv_cap;
    const size_t base = (static_cast<size_t>(slot) * n_kv_heads + hd) * 128ULL;
    k_cache[base + i0] = __half_as_ushort(__float2half(x0));
    k_cache[base + i1] = __half_as_ushort(__float2half(x1));
    const float* v_vec = V + (static_cast<size_t>(m) * n_kv_heads + hd) * 128ULL;
    v_cache[base + i0] = __half_as_ushort(__float2half(v_vec[i0]));
    v_cache[base + i1] = __half_as_ushort(__float2half(v_vec[i1]));
  }
}

// ============================================================================
// 9. Batched Causal GQA-16 Attention + Sigmoid Gate (Target M=1..512)
//    Grid: (32, M), Block: 32 threads (1 Wave32 per (head, token), 4 dims/lane)
// ============================================================================
__global__ void __launch_bounds__(32) gqa_attn_causal_gated_batched_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ Gate,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    int start_pos,
    int is_swa,
    int swa_window,
    int kv_cap,
    const int32_t* __restrict__ d_pos_ptr) {
  const int qh = blockIdx.x;  // 0..31
  const int m = blockIdx.y;   // 0..M-1
  const int lane = threadIdx.x;  // 0..31
  const int kvh = qh >> 4;    // 32Q / 2KV = 16:1
  const int pos = (d_pos_ptr ? *d_pos_ptr : start_pos) + m;
  const int k_start = (is_swa && pos >= swa_window) ? (pos - swa_window + 1) : 0;

  const size_t q_off = (static_cast<size_t>(m) * 32 + qh) * 128ULL + lane * 4;
  float q0 = Q[q_off + 0], q1 = Q[q_off + 1], q2 = Q[q_off + 2], q3 = Q[q_off + 3];
  const float scale = 0.08838834764831845f;  // 1 / sqrt(128)
  q0 *= scale; q1 *= scale; q2 *= scale; q3 *= scale;

  float m_max = -1e30f;
  float l_sum = 0.0f;
  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

  for (int kp = k_start; kp <= pos; ++kp) {
    const int slot = is_swa ? (kp % kv_cap) : kp;
    const size_t kv_off = (static_cast<size_t>(slot) * 2 + kvh) * 128ULL + lane * 4;
    const uint2 k4 = *reinterpret_cast<const uint2*>(k_cache + kv_off);
    const __half2 kh0 = *reinterpret_cast<const __half2*>(&k4.x);
    const __half2 kh1 = *reinterpret_cast<const __half2*>(&k4.y);
    float dot = q0 * __half2float(__low2half(kh0)) + q1 * __half2float(__high2half(kh0)) +
                q2 * __half2float(__low2half(kh1)) + q3 * __half2float(__high2half(kh1));
    dot = warp_sum32(dot);

    const float new_max = fmaxf(m_max, dot);
    const float alpha = expf(m_max - new_max);
    const float p = expf(dot - new_max);
    l_sum = l_sum * alpha + p;
    o0 *= alpha; o1 *= alpha; o2 *= alpha; o3 *= alpha;
    m_max = new_max;

    const uint2 v4 = *reinterpret_cast<const uint2*>(v_cache + kv_off);
    const __half2 vh0 = *reinterpret_cast<const __half2*>(&v4.x);
    const __half2 vh1 = *reinterpret_cast<const __half2*>(&v4.y);
    o0 = fmaf(p, __half2float(__low2half(vh0)), o0);
    o1 = fmaf(p, __half2float(__high2half(vh0)), o1);
    o2 = fmaf(p, __half2float(__low2half(vh1)), o2);
    o3 = fmaf(p, __half2float(__high2half(vh1)), o3);
  }

  const float inv_l = 1.0f / l_sum;
  float vals[4] = {o0 * inv_l, o1 * inv_l, o2 * inv_l, o3 * inv_l};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float g = Gate[q_off + j];
    const float sig = 1.0f / (1.0f + expf(-g));
    const float y = vals[j] * sig;
    if (out_f32) out_f32[q_off + j] = y;
    if (out_f16) out_f16[q_off + j] = __half_as_ushort(__float2half(y));
  }
}

// ============================================================================
// 9b. 256K Global Q8_0 KV Store & Causal GQA-16 Attention (136 B/head, Lean Thm 78)
//     Layout per (slot, kv_head): [0..7] uint16_t d_f16[4] | [8..135] int8_t qs[128]
// ============================================================================
__device__ __forceinline__ void quantize_store_head128_q8(
    float x0, float x1, int tid, int i0, int i1, uint8_t* dst) {
  const int grp = tid >> 4;  // 0..3 (each 16 lanes = 32 contiguous elements)
  float amax = fmaxf(fabsf(x0), fabsf(x1));
#pragma unroll
  for (int o = 8; o >= 1; o >>= 1) {
    amax = fmaxf(amax, __shfl_xor(amax, o, 16));
  }
  const float d = amax * (1.0f / 127.0f);
  const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
  if ((tid & 15) == 0) {
    reinterpret_cast<uint16_t*>(dst)[grp] = __half_as_ushort(__float2half(d));
  }
  int8_t* qs = reinterpret_cast<int8_t*>(dst + 8);
  qs[i0] = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(x0 * inv_d, -127.0f), 127.0f)));
  qs[i1] = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(x1 * inv_d, -127.0f), 127.0f)));
}

__global__ void __launch_bounds__(64) qknorm_kvstore_q8_batched_kernel(
    float* __restrict__ Q,
    float* __restrict__ K,
    const float* __restrict__ V,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    uint8_t* __restrict__ k_cache_q8,
    uint8_t* __restrict__ v_cache_q8,
    int start_pos,
    int n_q_heads,
    int n_kv_heads,
    int kv_cap,
    float eps,
    const int32_t* __restrict__ d_pos_ptr) {
  const int h_idx = blockIdx.x;  // 0..(n_q_heads + n_kv_heads - 1)
  const int m = blockIdx.y;      // 0..M-1
  const int tid = threadIdx.x;   // 0..63
  const bool is_q = (h_idx < n_q_heads);
  const int hd = is_q ? h_idx : (h_idx - n_q_heads);
  const int pos = (d_pos_ptr ? *d_pos_ptr : start_pos) + m;

  float* vec = is_q
      ? (Q + (static_cast<size_t>(m) * n_q_heads + hd) * 128ULL)
      : (K + (static_cast<size_t>(m) * n_kv_heads + hd) * 128ULL);
  const float* nw = is_q ? q_norm : k_norm;

  const int i0 = 2 * tid;
  const int i1 = 2 * tid + 1;
  float x0 = vec[i0];
  float x1 = vec[i1];

  __shared__ float s_sum[2];
  float ss = warp_sum32(x0 * x0 + x1 * x1);
  if ((tid & 31) == 0) s_sum[tid >> 5] = ss;
  __syncthreads();
  const float inv = rsqrtf((s_sum[0] + s_sum[1]) * (1.0f / 128.0f) + eps);
  x0 *= inv * (nw ? nw[i0] : 1.0f);
  x1 *= inv * (nw ? nw[i1] : 1.0f);

  vec[i0] = x0;
  vec[i1] = x1;

  if (!is_q && k_cache_q8 != nullptr && v_cache_q8 != nullptr && pos < kv_cap) {
    const size_t head_off = (static_cast<size_t>(pos) * n_kv_heads + hd) * 136ULL;
    quantize_store_head128_q8(x0, x1, tid, i0, i1, k_cache_q8 + head_off);
    const float* v_vec = V + (static_cast<size_t>(m) * n_kv_heads + hd) * 128ULL;
    quantize_store_head128_q8(v_vec[i0], v_vec[i1], tid, i0, i1, v_cache_q8 + head_off);
  }
}

__global__ void __launch_bounds__(32) gqa_attn_causal_gated_q8_batched_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ Gate,
    const uint8_t* __restrict__ k_cache_q8,
    const uint8_t* __restrict__ v_cache_q8,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    int start_pos,
    int kv_cap,
    const int32_t* __restrict__ d_pos_ptr) {
  const int qh = blockIdx.x;    // 0..31
  const int m = blockIdx.y;     // 0..M-1
  const int lane = threadIdx.x; // 0..31
  const int grp = lane >> 3;    // 0..3 (which 32-elem Q8_0 sub-block)
  const int kvh = qh >> 4;      // 32Q / 2KV = 16:1
  int pos = (d_pos_ptr ? *d_pos_ptr : start_pos) + m;
  if (pos >= kv_cap) pos = kv_cap - 1;

  const size_t q_off = (static_cast<size_t>(m) * 32 + qh) * 128ULL + lane * 4;
  const float scale = 0.08838834764831845f;  // 1 / sqrt(128)
  const float q0 = Q[q_off + 0] * scale;
  const float q1 = Q[q_off + 1] * scale;
  const float q2 = Q[q_off + 2] * scale;
  const float q3 = Q[q_off + 3] * scale;

  float m_max = -1e30f;
  float l_sum = 0.0f;
  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

  for (int kp = 0; kp <= pos; ++kp) {
    const size_t head_off = (static_cast<size_t>(kp) * 2 + kvh) * 136ULL;
    const uint8_t* k_ptr = k_cache_q8 + head_off;
    const float dk = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(k_ptr)[grp]));
    const uint32_t k4 = reinterpret_cast<const uint32_t*>(k_ptr + 8)[lane];
    const float k0 = static_cast<float>(static_cast<int8_t>(k4 & 0xFFU));
    const float k1 = static_cast<float>(static_cast<int8_t>((k4 >> 8) & 0xFFU));
    const float k2 = static_cast<float>(static_cast<int8_t>((k4 >> 16) & 0xFFU));
    const float k3 = static_cast<float>(static_cast<int8_t>((k4 >> 24) & 0xFFU));
    float dot = dk * (q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3);
    dot = warp_sum32(dot);

    const float new_max = fmaxf(m_max, dot);
    const float alpha = expf(m_max - new_max);
    const float p = expf(dot - new_max);
    l_sum = l_sum * alpha + p;
    o0 *= alpha; o1 *= alpha; o2 *= alpha; o3 *= alpha;
    m_max = new_max;

    const uint8_t* v_ptr = v_cache_q8 + head_off;
    const float p_dv = p * __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(v_ptr)[grp]));
    const uint32_t v4 = reinterpret_cast<const uint32_t*>(v_ptr + 8)[lane];
    o0 = fmaf(p_dv, static_cast<float>(static_cast<int8_t>(v4 & 0xFFU)), o0);
    o1 = fmaf(p_dv, static_cast<float>(static_cast<int8_t>((v4 >> 8) & 0xFFU)), o1);
    o2 = fmaf(p_dv, static_cast<float>(static_cast<int8_t>((v4 >> 16) & 0xFFU)), o2);
    o3 = fmaf(p_dv, static_cast<float>(static_cast<int8_t>((v4 >> 24) & 0xFFU)), o3);
  }

  const float inv_l = 1.0f / l_sum;
  float vals[4] = {o0 * inv_l, o1 * inv_l, o2 * inv_l, o3 * inv_l};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float g = Gate[q_off + j];
    const float sig = 1.0f / (1.0f + expf(-g));
    const float y = vals[j] * sig;
    if (out_f32) out_f32[q_off + j] = y;
    if (out_f16) out_f16[q_off + j] = __half_as_ushort(__float2half(y));
  }
}

__global__ void silu_mul_batched_f16_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    int total) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < total) {
    const float g = gate[i];
    const float v = (g / (1.0f + expf(-g))) * up[i];
    if (out_f32) out_f32[i] = v;
    if (out_f16) out_f16[i] = __half_as_ushort(__float2half(v));
  }
}

// ============================================================================
// 10. Fast Single-Read Tiled Batched LoRA Helpers (F32 & F16, Lean Thm 79) + Batched Argmax
//     Reads A and B ONCE per chunk of up to 16 (A) / 64 (B) tokens instead of M times!
// ============================================================================
__global__ void lora_a_batched_f32_kernel(
    const float* __restrict__ A, const float* __restrict__ X, float* __restrict__ tmp,
    int M, int in_dim, int rank) {
  const int r = blockIdx.x;
  const int m_base = blockIdx.y * 16;
  const int cur_m = (m_base + 16 <= M) ? 16 : (M - m_base);
  const int tid = threadIdx.x;
  const float* a_row = A + static_cast<size_t>(r) * in_dim;

  float acc[16] = {0.f};
  for (int i = tid * 4; i < in_dim; i += blockDim.x * 4) {
    const float4 av = *reinterpret_cast<const float4*>(a_row + i);
    for (int m = 0; m < cur_m; ++m) {
      const float4 xv = *reinterpret_cast<const float4*>(X + static_cast<size_t>(m_base + m) * in_dim + i);
      acc[m] = fmaf(av.x, xv.x, fmaf(av.y, xv.y, fmaf(av.z, xv.z, fmaf(av.w, xv.w, acc[m]))));
    }
  }
  __shared__ float s_red[16][8];
  const int nw = blockDim.x >> 5;
  for (int m = 0; m < cur_m; ++m) {
    float v = warp_sum32(acc[m]);
    if ((tid & 31) == 0) s_red[m][tid >> 5] = v;
  }
  __syncthreads();
  if (tid < cur_m) {
    float tot = 0.0f;
    for (int w = 0; w < nw; ++w) tot += s_red[tid][w];
    tmp[static_cast<size_t>(m_base + tid) * rank + r] = tot;
  }
}

__global__ void lora_b_batched_f32_kernel(
    const float* __restrict__ B, const float* __restrict__ tmp, float* __restrict__ Y,
    int M, int out_dim, int rank, float scale) {
  __shared__ float s_T[64][32];
  const int m_base = blockIdx.y * 64;
  const int cur_m = (m_base + 64 <= M) ? 64 : (M - m_base);
  const int tid = threadIdx.x;
  if (rank <= 32) {
    for (int idx = tid; idx < cur_m * rank; idx += blockDim.x) {
      const int lm = idx / rank;
      const int r = idx % rank;
      s_T[lm][r] = tmp[static_cast<size_t>(m_base + lm) * rank + r] * scale;
    }
    __syncthreads();
  }
  const int o = blockIdx.x * blockDim.x + tid;
  if (o < out_dim) {
    const float* b_row = B + static_cast<size_t>(o) * rank;
    if (rank <= 32) {
      float br[32];
      for (int r = 0; r < rank; ++r) br[r] = b_row[r];
      for (int lm = 0; lm < cur_m; ++lm) {
        float acc = 0.0f;
        for (int r = 0; r < rank; ++r) acc = fmaf(br[r], s_T[lm][r], acc);
        Y[static_cast<size_t>(m_base + lm) * out_dim + o] += acc;
      }
    } else {
      for (int lm = 0; lm < cur_m; ++lm) {
        const float* t_row = tmp + static_cast<size_t>(m_base + lm) * rank;
        float acc = 0.0f;
        for (int r = 0; r < rank; ++r) acc = fmaf(b_row[r], t_row[r], acc);
        Y[static_cast<size_t>(m_base + lm) * out_dim + o] += acc * scale;
      }
    }
  }
}

__global__ void lora_a_batched_f16_kernel(
    const uint16_t* __restrict__ A, const float* __restrict__ X, float* __restrict__ tmp,
    int M, int in_dim, int rank) {
  const int r = blockIdx.x;
  const int m_base = blockIdx.y * 16;
  const int cur_m = (m_base + 16 <= M) ? 16 : (M - m_base);
  const int tid = threadIdx.x;
  const uint16_t* a_row = A + static_cast<size_t>(r) * in_dim;

  float acc[16] = {0.f};
  for (int i = tid * 8; i < in_dim; i += blockDim.x * 8) {
    const uint4 ah = *reinterpret_cast<const uint4*>(a_row + i);
    const __half2 h0 = *reinterpret_cast<const __half2*>(&ah.x);
    const __half2 h1 = *reinterpret_cast<const __half2*>(&ah.y);
    const __half2 h2 = *reinterpret_cast<const __half2*>(&ah.z);
    const __half2 h3 = *reinterpret_cast<const __half2*>(&ah.w);
    const float a0 = __half2float(__low2half(h0)), a1 = __half2float(__high2half(h0));
    const float a2 = __half2float(__low2half(h1)), a3 = __half2float(__high2half(h1));
    const float a4 = __half2float(__low2half(h2)), a5 = __half2float(__high2half(h2));
    const float a6 = __half2float(__low2half(h3)), a7 = __half2float(__high2half(h3));
    for (int m = 0; m < cur_m; ++m) {
      const float* xp = X + static_cast<size_t>(m_base + m) * in_dim + i;
      const float4 x0 = *reinterpret_cast<const float4*>(xp);
      const float4 x1 = *reinterpret_cast<const float4*>(xp + 4);
      acc[m] = fmaf(a0, x0.x, fmaf(a1, x0.y, fmaf(a2, x0.z, fmaf(a3, x0.w,
               fmaf(a4, x1.x, fmaf(a5, x1.y, fmaf(a6, x1.z, fmaf(a7, x1.w, acc[m]))))))));
    }
  }
  __shared__ float s_red[16][8];
  const int nw = blockDim.x >> 5;
  for (int m = 0; m < cur_m; ++m) {
    float v = warp_sum32(acc[m]);
    if ((tid & 31) == 0) s_red[m][tid >> 5] = v;
  }
  __syncthreads();
  if (tid < cur_m) {
    float tot = 0.0f;
    for (int w = 0; w < nw; ++w) tot += s_red[tid][w];
    tmp[static_cast<size_t>(m_base + tid) * rank + r] = tot;
  }
}

__global__ void lora_b_batched_f16_kernel(
    const uint16_t* __restrict__ B, const float* __restrict__ tmp, float* __restrict__ Y,
    int M, int out_dim, int rank, float scale) {
  __shared__ float s_T[64][32];
  const int m_base = blockIdx.y * 64;
  const int cur_m = (m_base + 64 <= M) ? 64 : (M - m_base);
  const int tid = threadIdx.x;
  if (rank <= 32) {
    for (int idx = tid; idx < cur_m * rank; idx += blockDim.x) {
      const int lm = idx / rank;
      const int r = idx % rank;
      s_T[lm][r] = tmp[static_cast<size_t>(m_base + lm) * rank + r] * scale;
    }
    __syncthreads();
  }
  const int o = blockIdx.x * blockDim.x + tid;
  if (o < out_dim) {
    const uint16_t* b_row = B + static_cast<size_t>(o) * rank;
    if (rank <= 32) {
      float br[32];
      for (int r = 0; r < rank; ++r) br[r] = __half2float(__ushort_as_half(b_row[r]));
      for (int lm = 0; lm < cur_m; ++lm) {
        float acc = 0.0f;
        for (int r = 0; r < rank; ++r) acc = fmaf(br[r], s_T[lm][r], acc);
        Y[static_cast<size_t>(m_base + lm) * out_dim + o] += acc;
      }
    } else {
      for (int lm = 0; lm < cur_m; ++lm) {
        const float* t_row = tmp + static_cast<size_t>(m_base + lm) * rank;
        float acc = 0.0f;
        for (int r = 0; r < rank; ++r) acc = fmaf(__half2float(__ushort_as_half(b_row[r])), t_row[r], acc);
        Y[static_cast<size_t>(m_base + lm) * out_dim + o] += acc * scale;
      }
    }
  }
}

__global__ void lora_embd_batched_f32_kernel(
    const float* __restrict__ lora_a,
    const float* __restrict__ lora_b,
    const int32_t* __restrict__ tokens,
    float scale, float* __restrict__ out,
    int H, int V, int rank) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  const int m = blockIdx.y;
  if (c < H) {
    const int tok = tokens[m];
    float acc = 0.0f;
    for (int r = 0; r < rank; ++r) {
      acc = fmaf(lora_a[static_cast<size_t>(r) * V + tok], lora_b[static_cast<size_t>(r) * H + c], acc);
    }
    out[static_cast<size_t>(m) * H + c] += acc * scale;
  }
}

__global__ void argmax_batched_f32_kernel(
    const float* __restrict__ logits, int V, int32_t* __restrict__ out_ids) {
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  const float* row = logits + static_cast<size_t>(m) * V;
  float best_v = -1e30f;
  int32_t best_i = 0;
  for (int i = tid; i < V; i += blockDim.x) {
    const float v = row[i];
    if (v > best_v) {
      best_v = v;
      best_i = i;
    }
  }
  __shared__ float s_v[256];
  __shared__ int32_t s_i[256];
  s_v[tid] = best_v;
  s_i[tid] = best_i;
  __syncthreads();
  for (int stride = 128; stride >= 1; stride >>= 1) {
    if (tid < stride) {
      if (s_v[tid + stride] > s_v[tid] ||
          (s_v[tid + stride] == s_v[tid] && s_i[tid + stride] < s_i[tid])) {
        s_v[tid] = s_v[tid + stride];
        s_i[tid] = s_i[tid + stride];
      }
    }
    __syncthreads();
  }
  if (tid == 0) out_ids[m] = s_i[0];
}

// ============================================================================
// 11. DFlash-2 Specific Kernels
// ============================================================================
__global__ void df2_pack_tap_f16_kernel(
    const float* __restrict__ layer_inp,
    uint16_t* __restrict__ taps_f16,
    int tap_slot, int M, int H) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = M * H;
  if (idx < total) {
    const int m = idx / H;
    const int c = idx % H;
    taps_f16[static_cast<size_t>(m) * (5 * H) + static_cast<size_t>(tap_slot) * H + c] =
        __half_as_ushort(__float2half(layer_inp[idx]));
  }
}

// Exact llama.cpp build_dflash2_conv (Lean Theorem 74):
//   dyn:  [M, 2 (side), 2 (tap), 416 (group)] -> stride 1664 per token
//   base: [2 (side), 2 (tap), H=6656]
//   out[b, c] = (base[side,0,c] + dyn[b,side,0,c/16]) * x[b,c]
//             + (b > 0 ? (base[side,1,c] + dyn[b,side,1,c/16]) * x[b-1,c] : 0)
__global__ void df2_conv_kernel(
    const float* __restrict__ x,
    const float* __restrict__ dyn,
    const float* __restrict__ base,
    float* __restrict__ res_f32,
    uint16_t* __restrict__ out_f16,
    int M, int H, int side) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  const int b = blockIdx.y;
  if (c >= H || b >= M) return;
  const int n_groups = H >> 4;  // 416
  const int g = c >> 4;
  const float* d_row = dyn + static_cast<size_t>(b) * (4 * n_groups) + side * (2 * n_groups);
  const float* b_side = base + static_cast<size_t>(side) * (2 * H);

  const float w0 = b_side[c] + d_row[g];
  float acc = w0 * x[static_cast<size_t>(b) * H + c];
  if (b > 0) {
    const float w1 = b_side[H + c] + d_row[n_groups + g];
    acc = fmaf(w1, x[static_cast<size_t>(b - 1) * H + c], acc);
  }
  const size_t idx = static_cast<size_t>(b) * H + c;
  if (side == 0 && out_f16 != nullptr) {
    out_f16[idx] = __half_as_ushort(__float2half(acc));
  } else if (side == 1 && res_f32 != nullptr) {
    res_f32[idx] += acc;
  }
}

// DFlash-2 Context KV Injection: K-norm + RoPE (NeoX or Norm) + store into 2064-slot ring
__global__ void df2_inject_kv_kernel(
    const float* __restrict__ K_in,
    const float* __restrict__ V_in,
    const float* __restrict__ k_norm,
    uint16_t* __restrict__ k_ring,
    uint16_t* __restrict__ v_ring,
    int start_pos, int kv_cap, int is_neox, float rope_theta, float eps) {
  const int hd = blockIdx.x;   // 0..7
  const int m = blockIdx.y;    // 0..M-1
  const int pair = threadIdx.x;  // 0..63
  const int pos = start_pos + m;
  const int slot = pos % kv_cap;

  const int i0 = is_neox ? pair : (pair * 2);
  const int i1 = is_neox ? (pair + 64) : (pair * 2 + 1);
  const size_t src_base = (static_cast<size_t>(m) * 8 + hd) * 128ULL;
  float x0 = K_in[src_base + i0];
  float x1 = K_in[src_base + i1];

  __shared__ float s_ss[2];
  float ss = x0 * x0 + x1 * x1;
  ss = warp_sum32(ss);
  if ((pair & 31) == 0) s_ss[pair >> 5] = ss;
  __syncthreads();
  const float inv = rsqrtf((s_ss[0] + s_ss[1]) / 128.0f + eps);
  x0 *= inv * k_norm[i0];
  x1 *= inv * k_norm[i1];

  const float freq = powf(rope_theta, -2.0f * static_cast<float>(pair) / 128.0f);
  const float ang = static_cast<float>(pos) * freq;
  float s, c;
  sincosf(ang, &s, &c);
  const float r0 = x0 * c - x1 * s;
  const float r1 = x0 * s + x1 * c;

  const size_t dst_base = (static_cast<size_t>(slot) * 8 + hd) * 128ULL;
  k_ring[dst_base + i0] = __half_as_ushort(__float2half(r0));
  k_ring[dst_base + i1] = __half_as_ushort(__float2half(r1));
  v_ring[dst_base + i0] = __half_as_ushort(__float2half(V_in[src_base + i0]));
  v_ring[dst_base + i1] = __half_as_ushort(__float2half(V_in[src_base + i1]));
}

// DFlash-2 Non-Causal Bidirectional GQA-4 (32Q / 8KV) Attention over [ring, block]
// Grid: (32, M), Block: 32 threads (1 Wave32 per (head, token))
__global__ void __launch_bounds__(32) df2_bidir_attn_gqa4_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K_blk,
    const float* __restrict__ V_blk,
    const uint16_t* __restrict__ k_ring,
    const uint16_t* __restrict__ v_ring,
    uint16_t* __restrict__ out_f16,
    int M, int ctx_len_arg, int swa_window, int kv_cap,
    const int32_t* __restrict__ d_ctx_len_ptr) {
  const int ctx_len = d_ctx_len_ptr ? *d_ctx_len_ptr : ctx_len_arg;
  const int qh = blockIdx.x;   // 0..31
  const int m = blockIdx.y;    // 0..M-1
  const int lane = threadIdx.x;  // 0..31
  const int kvh = qh >> 2;     // 32Q / 8KV = 4:1

  const size_t q_off = (static_cast<size_t>(m) * 32 + qh) * 128ULL + lane * 4;
  const float scale = 0.08838834764831845f;
  const float q0 = Q[q_off + 0] * scale;
  const float q1 = Q[q_off + 1] * scale;
  const float q2 = Q[q_off + 2] * scale;
  const float q3 = Q[q_off + 3] * scale;

  float m_max = -1e30f;
  float l_sum = 0.0f;
  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

  // 1. Attend over committed context KV ring within SWA window
  const int k_start = (ctx_len > swa_window) ? (ctx_len - swa_window) : 0;
  for (int kp = k_start; kp < ctx_len; ++kp) {
    const int slot = kp % kv_cap;
    const size_t kv_off = (static_cast<size_t>(slot) * 8 + kvh) * 128ULL + lane * 4;
    const uint2 k4 = *reinterpret_cast<const uint2*>(k_ring + kv_off);
    const __half2 kh0 = *reinterpret_cast<const __half2*>(&k4.x);
    const __half2 kh1 = *reinterpret_cast<const __half2*>(&k4.y);
    float dot = q0 * __half2float(__low2half(kh0)) + q1 * __half2float(__high2half(kh0)) +
                q2 * __half2float(__low2half(kh1)) + q3 * __half2float(__high2half(kh1));
    dot = warp_sum32(dot);

    const float new_max = fmaxf(m_max, dot);
    const float alpha = expf(m_max - new_max);
    const float p = expf(dot - new_max);
    l_sum = l_sum * alpha + p;
    o0 *= alpha; o1 *= alpha; o2 *= alpha; o3 *= alpha;
    m_max = new_max;

    const uint2 v4 = *reinterpret_cast<const uint2*>(v_ring + kv_off);
    const __half2 vh0 = *reinterpret_cast<const __half2*>(&v4.x);
    const __half2 vh1 = *reinterpret_cast<const __half2*>(&v4.y);
    o0 = fmaf(p, __half2float(__low2half(vh0)), o0);
    o1 = fmaf(p, __half2float(__high2half(vh0)), o1);
    o2 = fmaf(p, __half2float(__low2half(vh1)), o2);
    o3 = fmaf(p, __half2float(__high2half(vh1)), o3);
  }

  // 2. Attend non-causally over ALL M block positions (0..M-1)
  for (int mb = 0; mb < M; ++mb) {
    const size_t bk_off = (static_cast<size_t>(mb) * 8 + kvh) * 128ULL + lane * 4;
    float dot = q0 * K_blk[bk_off + 0] + q1 * K_blk[bk_off + 1] +
                q2 * K_blk[bk_off + 2] + q3 * K_blk[bk_off + 3];
    dot = warp_sum32(dot);

    const float new_max = fmaxf(m_max, dot);
    const float alpha = expf(m_max - new_max);
    const float p = expf(dot - new_max);
    l_sum = l_sum * alpha + p;
    o0 *= alpha; o1 *= alpha; o2 *= alpha; o3 *= alpha;
    m_max = new_max;

    o0 = fmaf(p, V_blk[bk_off + 0], o0);
    o1 = fmaf(p, V_blk[bk_off + 1], o1);
    o2 = fmaf(p, V_blk[bk_off + 2], o2);
    o3 = fmaf(p, V_blk[bk_off + 3], o3);
  }

  const float inv_l = 1.0f / l_sum;
  out_f16[q_off + 0] = __half_as_ushort(__float2half(o0 * inv_l));
  out_f16[q_off + 1] = __half_as_ushort(__float2half(o1 * inv_l));
  out_f16[q_off + 2] = __half_as_ushort(__float2half(o2 * inv_l));
  out_f16[q_off + 3] = __half_as_ushort(__float2half(o3 * inv_l));
}

// ============================================================================
// 12. Exact Top-16 Per Slot + BF16 Candidate Selector Markov Walk
// ============================================================================
static constexpr int kTopKParts = 64;

__global__ void __launch_bounds__(256) df2_topk16_part_kernel(
    const float* __restrict__ logits,
    int V,
    float* __restrict__ part_val,
    int32_t* __restrict__ part_idx) {
  const int slot = blockIdx.x;
  const int blk = blockIdx.y;
  const int tid = threadIdx.x;
  const float* row = logits + static_cast<size_t>(slot) * V;

  const int chunk = (V + kTopKParts - 1) / kTopKParts;
  const int beg = blk * chunk;
  const int end = (beg + chunk < V) ? (beg + chunk) : V;

  // Each thread keeps its own exact Top-16? Better: 16 passes over chunk in registers/L1!
  // Chunk is only 3157 floats -> 13 floats/thread -> fits 100% in 13 VGPRs!
  float reg_v[14];
  int32_t reg_i[14];
  int cnt = 0;
  for (int i = beg + tid; i < end && cnt < 14; i += 256) {
    reg_v[cnt] = row[i];
    reg_i[cnt] = i;
    ++cnt;
  }

  __shared__ float s_v[256];
  __shared__ int32_t s_i[256];
  __shared__ int s_win_t;

  for (int k = 0; k < 16; ++k) {
    float bv = -1e30f;
    int32_t bi = -1;
    int bpos = -1;
    for (int j = 0; j < cnt; ++j) {
      if (reg_v[j] > bv) {
        bv = reg_v[j];
        bi = reg_i[j];
        bpos = j;
      }
    }
    s_v[tid] = bv;
    s_i[tid] = bi;
    __syncthreads();
    for (int stride = 128; stride >= 1; stride >>= 1) {
      if (tid < stride) {
        if (s_v[tid + stride] > s_v[tid] ||
            (s_v[tid + stride] == s_v[tid] && s_i[tid + stride] < s_i[tid])) {
          s_v[tid] = s_v[tid + stride];
          s_i[tid] = s_i[tid + stride];
        }
      }
      __syncthreads();
    }
    const int32_t win_id = s_i[0];
    if (tid == 0) {
      const size_t out_off = (static_cast<size_t>(slot) * kTopKParts + blk) * 16ULL + k;
      part_val[out_off] = s_v[0];
      part_idx[out_off] = win_id;
    }
    if (bpos >= 0 && bi == win_id) {
      reg_v[bpos] = -1e30f;
    }
    __syncthreads();
  }
}

__global__ void __launch_bounds__(256) df2_topk16_merge_kernel(
    const float* __restrict__ part_val,
    const int32_t* __restrict__ part_idx,
    float* __restrict__ top16_val,
    int32_t* __restrict__ top16_idx) {
  const int slot = blockIdx.x;
  const int tid = threadIdx.x;
  const size_t base = static_cast<size_t>(slot) * kTopKParts * 16ULL;

  // 64 * 16 = 1024 candidates -> 4 per thread in registers!
  float rv[4];
  int32_t ri[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int idx = tid + j * 256;
    rv[j] = part_val[base + idx];
    ri[j] = part_idx[base + idx];
  }

  __shared__ float s_v[256];
  __shared__ int32_t s_i[256];

  for (int k = 0; k < 16; ++k) {
    float bv = -1e30f;
    int32_t bi = -1;
    int bpos = -1;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (rv[j] > bv) {
        bv = rv[j];
        bi = ri[j];
        bpos = j;
      }
    }
    s_v[tid] = bv;
    s_i[tid] = bi;
    __syncthreads();
    for (int stride = 128; stride >= 1; stride >>= 1) {
      if (tid < stride) {
        if (s_v[tid + stride] > s_v[tid] ||
            (s_v[tid + stride] == s_v[tid] && s_i[tid + stride] < s_i[tid])) {
          s_v[tid] = s_v[tid + stride];
          s_i[tid] = s_i[tid + stride];
        }
      }
      __syncthreads();
    }
    const int32_t win_id = s_i[0];
    if (tid == 0) {
      top16_val[slot * 16 + k] = s_v[0];
      top16_idx[slot * 16 + k] = win_id;
    }
    if (bpos >= 0 && bi == win_id) {
      rv[bpos] = -1e30f;
    }
    __syncthreads();
  }
}

// Single-block (256 threads = 8 Wave32s) Candidate Selector Markov Walk (Lean Thm 76)
__global__ void __launch_bounds__(256) df2_selector_walk_kernel(
    const float* __restrict__ top16_val,
    const int32_t* __restrict__ top16_idx,
    const float* __restrict__ gate,
    const uint16_t* __restrict__ pred_cb,
    const uint16_t* __restrict__ succ_cb,
    int32_t anchor_tok_arg,
    int M_slots,
    int rank,
    int use_selector,
    int32_t* __restrict__ out_draft_toks,
    const int32_t* __restrict__ d_anchor_ptr) {
  const int tid = threadIdx.x;
  const int wave = tid >> 5;   // 0..7
  const int lane = tid & 31;   // 0..31

  __shared__ float s_ph[256];
  __shared__ float s_scores[16];
  __shared__ int32_t s_pred;

  if (tid == 0) {
    const int32_t a_tok = d_anchor_ptr ? *d_anchor_ptr : anchor_tok_arg;
    out_draft_toks[0] = a_tok;
    s_pred = a_tok;
  }
  __syncthreads();

  for (int slot = 0; slot < M_slots; ++slot) {
    if (!use_selector) {
      if (tid == 0) {
        out_draft_toks[slot + 1] = top16_idx[slot * 16 + 0];
      }
      continue;
    }

    const int32_t pred = s_pred;
    // All 256 threads compute ph[tid] = pred_cb[pred, tid] * gate[slot, tid]
    s_ph[tid] = bf16_to_f32(pred_cb[static_cast<size_t>(pred) * rank + tid]) *
                gate[static_cast<size_t>(slot) * rank + tid];
    __syncthreads();

    // 8 waves handle 16 candidates (2 candidates per wave, 8 elements per lane)
#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      const int k = wave * 2 + sub;
      const int32_t cand = top16_idx[slot * 16 + k];
      const uint16_t* sc_row = succ_cb + static_cast<size_t>(cand) * rank;
      float acc = 0.0f;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int r = lane + j * 32;
        acc = fmaf(s_ph[r], bf16_to_f32(sc_row[r]), acc);
      }
      acc = warp_sum32(acc);
      if (lane == 0) {
        s_scores[k] = top16_val[slot * 16 + k] + acc;
      }
    }
    __syncthreads();

    if (tid == 0) {
      int best_k = 0;
      float best_s = s_scores[0];
      for (int k = 1; k < 16; ++k) {
        if (s_scores[k] > best_s) {
          best_s = s_scores[k];
          best_k = k;
        }
      }
      const int32_t chosen = top16_idx[slot * 16 + best_k];
      out_draft_toks[slot + 1] = chosen;
      s_pred = chosen;
    }
    __syncthreads();
  }
}

__device__ __forceinline__ int32_t sudot4_ss_df2(int32_t a, int32_t b, int32_t c) {
#if defined(__gfx1101__) || defined(__gfx1100__) || defined(__gfx1102__) || defined(__gfx1103__)
  return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#else
  int32_t s = c;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    s += static_cast<int32_t>(static_cast<int8_t>((a >> (8 * i)) & 0xFF)) *
         static_cast<int32_t>(static_cast<int8_t>((b >> (8 * i)) & 0xFF));
  }
  return s;
#endif
}

// Lean 4 Theorem 70: 3-op branchless SWAR 4-byte 2's complement negation
__device__ __forceinline__ int32_t swar_negate_4bytes_df2(uint32_t g, uint32_t s4) {
  const uint32_t ones = (s4 * 0x00204081U) & 0x01010101U;
  const uint32_t mask = ones * 0xFFU;
  return static_cast<int32_t>((g ^ mask) + ones);
}

// Quantize [M, K] FP16 -> [M, K/32] block_q8_1 (36 B/block: half d, half s, int8_t qs[32])
__global__ void quantize_f16_to_q8_1_batched_kernel(
    const uint16_t* __restrict__ X,
    uint8_t* __restrict__ Xq8,
    int K) {
  const int blk_idx = blockIdx.x * blockDim.y + threadIdx.y;  // 0 .. (K/32)-1
  const int m = blockIdx.y;
  const int lane = threadIdx.x;  // 0..31
  const int nb32 = K >> 5;
  if (blk_idx >= nb32) return;

  const float v = __half2float(__ushort_as_half(
      X[static_cast<size_t>(m) * K + blk_idx * 32 + lane]));
  float amax = fabsf(v);
  amax = warp_max32(amax);
  const float d = amax / 127.0f;
  const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
  const int q = __float2int_rn(v * id);
  const int8_t q8 = static_cast<int8_t>(q < -127 ? -127 : (q > 127 ? 127 : q));
  float sum_q = warp_sum32(static_cast<float>(q8));

  uint8_t* dst = Xq8 + (static_cast<size_t>(m) * nb32 + blk_idx) * 36ULL;
  if (lane == 0) {
    const __half2 ds = __halves2half2(__float2half(d), __float2half(d * sum_q));
    *reinterpret_cast<__half2*>(dst) = ds;
  }
  reinterpret_cast<int8_t*>(dst + 4)[lane] = q8;
}

// ============================================================================
// Wave-4 Multi-Token M<=16 IQ3_XXS sudot4 GEMM (100% SEQUENTIAL HBM STREAMING!)
// 1 Wave32 = 1 output row, 4 blocks (392 B contiguous) per iteration!
// Decodes w_s8[8] ONCE, reuses across all M<=16 tokens in registers (~48 VGPRs, 0 LDS!)
// ============================================================================
__global__ void __launch_bounds__(128) gemm_sudot4_iq3xxs_m16_kernel(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ Xq8,
    float* __restrict__ Y,
    int M, int N, int K) {
  __shared__ uint32_t s_grid[256];
  const int tid = threadIdx.x;
  s_grid[tid] = iq3xxs_grid[tid];
  s_grid[tid + 128] = iq3xxs_grid[tid + 128];
  __syncthreads();

  const int wave = tid >> 5;   // 0..3
  const int lane = tid & 31;
  const int n_row = blockIdx.x * 4 + wave;
  if (n_row >= N) return;

  const int kb_off = lane >> 3;  // 0..3 (4 consecutive blocks)
  const int ib32 = lane & 7;     // 0..7 (8 sub-blocks per block)
  const int nb = K >> 8;
  const int nb32 = K >> 5;
  const uint8_t* w_row = W + static_cast<size_t>(n_row) * nb * 98ULL;

  float acc[16];
#pragma unroll
  for (int m = 0; m < 16; ++m) acc[m] = 0.0f;

  for (int kb0 = 0; kb0 < nb; kb0 += 4) {
    const int kb = kb0 + kb_off;
    if (kb < nb) {
      const uint8_t* blk = w_row + static_cast<size_t>(kb) * 98ULL;
      uint16_t d_bits;
      memcpy(&d_bits, blk, 2);
      const float d = __half2float(__ushort_as_half(d_bits));
      uint32_t aux32;
      memcpy(&aux32, blk + 66 + ib32 * 4, 4);
      const float db = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;

      // Decode 32 signed int8 weights ONCE into 8 int32 registers!
      int32_t w8[8];
      const uint8_t* q3_ib = blk + 2 + ib32 * 8;
#pragma unroll
      for (int l = 0; l < 4; ++l) {
        const uint32_t s7 = (aux32 >> (7 * l)) & 0x7FU;
        const uint32_t sg = s7 | ((static_cast<uint32_t>(__popc(s7)) & 1U) << 7);
        w8[2 * l] = swar_negate_4bytes_df2(s_grid[q3_ib[2 * l]], sg & 0x0FU);
        w8[2 * l + 1] = swar_negate_4bytes_df2(s_grid[q3_ib[2 * l + 1]], sg >> 4);
      }

      const int x_blk = kb * 8 + ib32;
      // Reuse decoded w8[8] across all M tokens!
      for (int m = 0; m < M; ++m) {
        const uint8_t* xptr = Xq8 + (static_cast<size_t>(m) * nb32 + x_blk) * 36ULL;
        const float dx = __half2float(*reinterpret_cast<const __half*>(xptr));
        const int32_t* xq = reinterpret_cast<const int32_t*>(xptr + 4);
        int32_t isum = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          isum = sudot4_ss_df2(w8[j], xq[j], isum);
        }
        acc[m] = fmaf(db * dx, static_cast<float>(isum), acc[m]);
      }
    }
  }

  for (int m = 0; m < M; ++m) {
    const float tot = warp_sum32(acc[m]);
    if (lane == 0) {
      Y[static_cast<size_t>(m) * N + n_row] = tot;
    }
  }
}

// ============================================================================
// Wave-4 Multi-Token M<=16 Fused Gate + Up + SiLU IQ3_XXS sudot4 GEMM!
// ============================================================================
__global__ void __launch_bounds__(128) gemm_sudot4_iq3xxs_fused_gu_silu_m16_kernel(
    const uint8_t* __restrict__ Wg,
    const uint8_t* __restrict__ Wu,
    const uint8_t* __restrict__ Xq8,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    int M, int N, int K) {
  __shared__ uint32_t s_grid[256];
  const int tid = threadIdx.x;
  s_grid[tid] = iq3xxs_grid[tid];
  s_grid[tid + 128] = iq3xxs_grid[tid + 128];
  __syncthreads();

  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int n_row = blockIdx.x * 4 + wave;
  if (n_row >= N) return;

  const int kb_off = lane >> 3;
  const int ib32 = lane & 7;
  const int nb = K >> 8;
  const int nb32 = K >> 5;
  const uint8_t* wg_row = Wg + static_cast<size_t>(n_row) * nb * 98ULL;
  const uint8_t* wu_row = Wu + static_cast<size_t>(n_row) * nb * 98ULL;

  float acc_g[16];
  float acc_u[16];
#pragma unroll
  for (int m = 0; m < 16; ++m) { acc_g[m] = 0.0f; acc_u[m] = 0.0f; }

  for (int kb0 = 0; kb0 < nb; kb0 += 4) {
    const int kb = kb0 + kb_off;
    if (kb < nb) {
      const uint8_t* blkg = wg_row + static_cast<size_t>(kb) * 98ULL;
      const uint8_t* blku = wu_row + static_cast<size_t>(kb) * 98ULL;
      uint16_t dg_bits, du_bits;
      memcpy(&dg_bits, blkg, 2);
      memcpy(&du_bits, blku, 2);
      const float dg = __half2float(__ushort_as_half(dg_bits));
      const float du = __half2float(__ushort_as_half(du_bits));
      uint32_t auxg, auxu;
      memcpy(&auxg, blkg + 66 + ib32 * 4, 4);
      memcpy(&auxu, blku + 66 + ib32 * 4, 4);
      const float dbg = dg * (0.5f + static_cast<float>(auxg >> 28)) * 0.5f;
      const float dbu = du * (0.5f + static_cast<float>(auxu >> 28)) * 0.5f;

      int32_t wg8[8], wu8[8];
      const uint8_t* qg_ib = blkg + 2 + ib32 * 8;
      const uint8_t* qu_ib = blku + 2 + ib32 * 8;
#pragma unroll
      for (int l = 0; l < 4; ++l) {
        const uint32_t sg7 = (auxg >> (7 * l)) & 0x7FU;
        const uint32_t sg = sg7 | ((static_cast<uint32_t>(__popc(sg7)) & 1U) << 7);
        wg8[2 * l] = swar_negate_4bytes_df2(s_grid[qg_ib[2 * l]], sg & 0x0FU);
        wg8[2 * l + 1] = swar_negate_4bytes_df2(s_grid[qg_ib[2 * l + 1]], sg >> 4);

        const uint32_t su7 = (auxu >> (7 * l)) & 0x7FU;
        const uint32_t su = su7 | ((static_cast<uint32_t>(__popc(su7)) & 1U) << 7);
        wu8[2 * l] = swar_negate_4bytes_df2(s_grid[qu_ib[2 * l]], su & 0x0FU);
        wu8[2 * l + 1] = swar_negate_4bytes_df2(s_grid[qu_ib[2 * l + 1]], su >> 4);
      }

      const int x_blk = kb * 8 + ib32;
      for (int m = 0; m < M; ++m) {
        const uint8_t* xptr = Xq8 + (static_cast<size_t>(m) * nb32 + x_blk) * 36ULL;
        const float dx = __half2float(*reinterpret_cast<const __half*>(xptr));
        const int32_t* xq = reinterpret_cast<const int32_t*>(xptr + 4);
        int32_t sg_i = 0, su_i = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int32_t xv = xq[j];
          sg_i = sudot4_ss_df2(wg8[j], xv, sg_i);
          su_i = sudot4_ss_df2(wu8[j], xv, su_i);
        }
        acc_g[m] = fmaf(dbg * dx, static_cast<float>(sg_i), acc_g[m]);
        acc_u[m] = fmaf(dbu * dx, static_cast<float>(su_i), acc_u[m]);
      }
    }
  }

  for (int m = 0; m < M; ++m) {
    const float g = warp_sum32(acc_g[m]);
    const float u = warp_sum32(acc_u[m]);
    if (lane == 0) {
      const float v = (g / (1.0f + expf(-g))) * u;
      const size_t idx = static_cast<size_t>(m) * N + n_row;
      if (out_f32) out_f32[idx] = v;
      if (out_f16) out_f16[idx] = __half_as_ushort(__float2half(v));
    }
  }
}

}  // namespace

// ============================================================================
// Public Launch Wrappers
// ============================================================================

void launch_repack_iq3xxs_tile16_soa(
    const uint8_t* d_src_iq3xxs, uint8_t* d_dst_repack16, int N, int K, hipStream_t stream) {
  const int n_groups = N / 16;
  const int nb = K >> 8;
  dim3 grid(n_groups, nb);
  repack_iq3xxs_tile16_soa_kernel<<<grid, 16, 0, stream>>>(d_src_iq3xxs, d_dst_repack16, N, nb);
}

void launch_repack_q4k_tile16_soa(
    const uint8_t* d_src_q4k, uint8_t* d_dst_repack16, int N, int K, hipStream_t stream) {
  const int n_groups = N / 16;
  const int nb = K >> 8;
  dim3 grid(n_groups, nb);
  repack_q4k_tile16_soa_kernel<<<grid, 16, 0, stream>>>(d_src_q4k, d_dst_repack16, N, nb);
}

void launch_gemm_wmma_iq3xxs(
    const uint8_t* d_w_iq3xxs, const uint16_t* d_x_f16, float* d_y_f32,
    int M, int N, int K, hipStream_t stream, bool repacked16) {
  if (M <= 16) {
    if (K >= 16384 && N <= 8192) {
      (void)hipMemsetAsync(d_y_f32, 0, static_cast<size_t>(M) * N * sizeof(float), stream);
      dim3 grid((N + 63) / 64, 1, 2);
      if (repacked16) {
        gemm_wmma_iq3xxs_kernel<1, 2, true><<<grid, 128, 0, stream>>>(d_w_iq3xxs, d_x_f16, d_y_f32, M, N, K);
      } else {
        gemm_wmma_iq3xxs_kernel<1, 2, false><<<grid, 128, 0, stream>>>(d_w_iq3xxs, d_x_f16, d_y_f32, M, N, K);
      }
    } else {
      dim3 grid((N + 63) / 64, 1);
      if (repacked16) {
        gemm_wmma_iq3xxs_kernel<1, 1, true><<<grid, 128, 0, stream>>>(d_w_iq3xxs, d_x_f16, d_y_f32, M, N, K);
      } else {
        gemm_wmma_iq3xxs_kernel<1, 1, false><<<grid, 128, 0, stream>>>(d_w_iq3xxs, d_x_f16, d_y_f32, M, N, K);
      }
    }
  } else if (M >= 48) {
    dim3 grid((N + 63) / 64, (M + 63) / 64);
    if (repacked16) {
      gemm_wmma_iq3xxs_pf64_kernel<true><<<grid, 128, 0, stream>>>(d_w_iq3xxs, d_x_f16, d_y_f32, M, N, K);
    } else {
      gemm_wmma_iq3xxs_pf64_kernel<false><<<grid, 128, 0, stream>>>(d_w_iq3xxs, d_x_f16, d_y_f32, M, N, K);
    }
  } else {
    dim3 grid((N + 63) / 64, (M + 31) / 32);
    if (repacked16) {
      gemm_wmma_iq3xxs_kernel<2, 1, true><<<grid, 128, 0, stream>>>(d_w_iq3xxs, d_x_f16, d_y_f32, M, N, K);
    } else {
      gemm_wmma_iq3xxs_kernel<2, 1, false><<<grid, 128, 0, stream>>>(d_w_iq3xxs, d_x_f16, d_y_f32, M, N, K);
    }
  }
}

void launch_gemm_wmma_iq3xxs_pair(
    const uint8_t* d_w0_iq3xxs, const uint8_t* d_w1_iq3xxs,
    const uint16_t* d_x_f16, float* d_y0_f32, float* d_y1_f32,
    int M, int N, int K, hipStream_t stream, bool repacked16) {
  const int nb_n = (N + 63) / 64;
  if (M <= 16) {
    dim3 grid(nb_n * 2, 1);
    if (repacked16) {
      gemm_wmma_iq3xxs_pair_kernel<1, true><<<grid, 128, 0, stream>>>(
          d_w0_iq3xxs, d_w1_iq3xxs, d_x_f16, d_y0_f32, d_y1_f32, M, N, K);
    } else {
      gemm_wmma_iq3xxs_pair_kernel<1, false><<<grid, 128, 0, stream>>>(
          d_w0_iq3xxs, d_w1_iq3xxs, d_x_f16, d_y0_f32, d_y1_f32, M, N, K);
    }
  } else if (M >= 48) {
    dim3 grid(nb_n, (M + 63) / 64);
    if (repacked16) {
      gemm_wmma_iq3xxs_pf64_kernel<true><<<grid, 128, 0, stream>>>(d_w0_iq3xxs, d_x_f16, d_y0_f32, M, N, K);
      gemm_wmma_iq3xxs_pf64_kernel<true><<<grid, 128, 0, stream>>>(d_w1_iq3xxs, d_x_f16, d_y1_f32, M, N, K);
    } else {
      gemm_wmma_iq3xxs_pf64_kernel<false><<<grid, 128, 0, stream>>>(d_w0_iq3xxs, d_x_f16, d_y0_f32, M, N, K);
      gemm_wmma_iq3xxs_pf64_kernel<false><<<grid, 128, 0, stream>>>(d_w1_iq3xxs, d_x_f16, d_y1_f32, M, N, K);
    }
  } else {
    dim3 grid(nb_n * 2, (M + 31) / 32);
    if (repacked16) {
      gemm_wmma_iq3xxs_pair_kernel<2, true><<<grid, 128, 0, stream>>>(
          d_w0_iq3xxs, d_w1_iq3xxs, d_x_f16, d_y0_f32, d_y1_f32, M, N, K);
    } else {
      gemm_wmma_iq3xxs_pair_kernel<2, false><<<grid, 128, 0, stream>>>(
          d_w0_iq3xxs, d_w1_iq3xxs, d_x_f16, d_y0_f32, d_y1_f32, M, N, K);
    }
  }
}

void launch_gemm_wmma_iq3xxs_fused_gate_up_silu(
    const uint8_t* d_w_gate_iq3xxs, const uint8_t* d_w_up_iq3xxs,
    const uint16_t* d_x_f16, float* d_out_f32, uint16_t* d_out_f16,
    int M, int N, int K, hipStream_t stream, bool repacked16) {
  if (M <= 16) {
    dim3 grid((N + 63) / 64, 1);
    if (repacked16) {
      gemm_wmma_iq3xxs_fused_gu_silu_kernel<1, true><<<grid, 128, 0, stream>>>(
          d_w_gate_iq3xxs, d_w_up_iq3xxs, d_x_f16, d_out_f32, d_out_f16, M, N, K);
    } else {
      gemm_wmma_iq3xxs_fused_gu_silu_kernel<1, false><<<grid, 128, 0, stream>>>(
          d_w_gate_iq3xxs, d_w_up_iq3xxs, d_x_f16, d_out_f32, d_out_f16, M, N, K);
    }
  } else if (M >= 48) {
    dim3 grid((N + 63) / 64, (M + 63) / 64);
    if (repacked16) {
      gemm_wmma_iq3xxs_fused_gu_silu_pf64_kernel<true><<<grid, 128, 0, stream>>>(
          d_w_gate_iq3xxs, d_w_up_iq3xxs, d_x_f16, d_out_f32, d_out_f16, M, N, K);
    } else {
      gemm_wmma_iq3xxs_fused_gu_silu_pf64_kernel<false><<<grid, 128, 0, stream>>>(
          d_w_gate_iq3xxs, d_w_up_iq3xxs, d_x_f16, d_out_f32, d_out_f16, M, N, K);
    }
  } else {
    dim3 grid((N + 63) / 64, (M + 31) / 32);
    if (repacked16) {
      gemm_wmma_iq3xxs_fused_gu_silu_kernel<2, true><<<grid, 128, 0, stream>>>(
          d_w_gate_iq3xxs, d_w_up_iq3xxs, d_x_f16, d_out_f32, d_out_f16, M, N, K);
    } else {
      gemm_wmma_iq3xxs_fused_gu_silu_kernel<2, false><<<grid, 128, 0, stream>>>(
          d_w_gate_iq3xxs, d_w_up_iq3xxs, d_x_f16, d_out_f32, d_out_f16, M, N, K);
    }
  }
}

void launch_gemm_wmma_q4k(
    const uint8_t* d_w_q4k, const uint16_t* d_x_f16, float* d_y_f32,
    int M, int N, int K, float output_mult, float softcap, hipStream_t stream, bool repacked16) {
  if (M <= 16) {
    dim3 grid((N + 63) / 64, 1);
    if (repacked16) {
      gemm_wmma_q4k_kernel<1, true><<<grid, 128, 0, stream>>>(d_w_q4k, d_x_f16, d_y_f32, M, N, K, output_mult, softcap);
    } else {
      gemm_wmma_q4k_kernel<1, false><<<grid, 128, 0, stream>>>(d_w_q4k, d_x_f16, d_y_f32, M, N, K, output_mult, softcap);
    }
  } else {
    dim3 grid((N + 63) / 64, (M + 31) / 32);
    if (repacked16) {
      gemm_wmma_q4k_kernel<2, true><<<grid, 128, 0, stream>>>(d_w_q4k, d_x_f16, d_y_f32, M, N, K, output_mult, softcap);
    } else {
      gemm_wmma_q4k_kernel<2, false><<<grid, 128, 0, stream>>>(d_w_q4k, d_x_f16, d_y_f32, M, N, K, output_mult, softcap);
    }
  }
}

void launch_gemm_wmma_q4k_fused_gate_up_silu(
    const uint8_t* d_w_gate_q4k, const uint8_t* d_w_up_q4k,
    const uint16_t* d_x_f16, uint16_t* d_out_f16,
    int M, int N, int K, hipStream_t stream, bool repacked16) {
  dim3 grid((N + 63) / 64, (M + 15) / 16);
  if (repacked16) {
    gemm_wmma_q4k_fused_gu_silu_kernel<true><<<grid, 128, 0, stream>>>(
        d_w_gate_q4k, d_w_up_q4k, d_x_f16, d_out_f16, M, N, K);
  } else {
    gemm_wmma_q4k_fused_gu_silu_kernel<false><<<grid, 128, 0, stream>>>(
        d_w_gate_q4k, d_w_up_q4k, d_x_f16, d_out_f16, M, N, K);
  }
}

void launch_gemm_wmma_q8_0(
    const uint8_t* d_w_q8_0, const uint16_t* d_x_f16, float* d_y_f32,
    int M, int N, int K, hipStream_t stream) {
  if (M <= 16) {
    const int split_k = (N <= 512) ? 8 : 1;
    if (split_k > 1) {
      (void)hipMemsetAsync(d_y_f32, 0, static_cast<size_t>(M) * N * sizeof(float), stream);
    }
    dim3 grid((N + 15) / 16, split_k);
    gemm_wmma_q8_0_m16_splitk_kernel<<<grid, 32, 0, stream>>>(d_w_q8_0, d_x_f16, d_y_f32, M, N, K, split_k);
  } else {
    dim3 grid((N + 63) / 64, (M + 31) / 32);
    gemm_wmma_q8_0_kernel<2><<<grid, 128, 0, stream>>>(d_w_q8_0, d_x_f16, d_y_f32, M, N, K);
  }
}

void launch_gemm_wmma_bf16(
    const uint16_t* d_w_bf16, const uint16_t* d_x_f16, float* d_y_f32,
    int M, int N, int K, hipStream_t stream) {
  dim3 grid((N + 63) / 64, (M + 15) / 16);
  gemm_wmma_bf16_kernel<<<grid, 128, 0, stream>>>(d_w_bf16, d_x_f16, d_y_f32, M, N, K);
}

void launch_quantize_f16_to_q8_1_batched(
    const uint16_t* d_x_f16, uint8_t* d_xq8_1, int M, int K, hipStream_t stream) {
  const int nb32 = K >> 5;
  dim3 block(32, 4);
  dim3 grid((nb32 + 3) / 4, M);
  quantize_f16_to_q8_1_batched_kernel<<<grid, block, 0, stream>>>(d_x_f16, d_xq8_1, K);
}

void launch_gemm_sudot4_iq3xxs_m16(
    const uint8_t* d_w_iq3xxs, const uint8_t* d_xq8_1, float* d_y_f32,
    int M, int N, int K, hipStream_t stream) {
  gemm_sudot4_iq3xxs_m16_kernel<<<(N + 3) / 4, 128, 0, stream>>>(d_w_iq3xxs, d_xq8_1, d_y_f32, M, N, K);
}

void launch_gemm_sudot4_iq3xxs_fused_gu_silu_m16(
    const uint8_t* d_w_gate_iq3xxs, const uint8_t* d_w_up_iq3xxs,
    const uint8_t* d_xq8_1, float* d_out_f32, uint16_t* d_out_f16,
    int M, int N, int K, hipStream_t stream) {
  gemm_sudot4_iq3xxs_fused_gu_silu_m16_kernel<<<(N + 3) / 4, 128, 0, stream>>>(
      d_w_gate_iq3xxs, d_w_up_iq3xxs, d_xq8_1, d_out_f32, d_out_f16, M, N, K);
}

void launch_embd_q4k_batched(
    const uint8_t* d_tok_embd_q4k, const int32_t* d_tokens, float* d_out_f32,
    int M, int H, int apply_embd_norm, float eps, hipStream_t stream) {
  embd_q4k_batched_kernel<<<M, 256, 0, stream>>>(d_tok_embd_q4k, d_tokens, d_out_f32, H, apply_embd_norm, eps);
}

void launch_f32_to_f16_batched(const float* d_in, uint16_t* d_out, int total_elems, hipStream_t stream) {
  f32_to_f16_batched_kernel<<<(total_elems + 255) / 256, 256, 0, stream>>>(d_in, d_out, total_elems);
}

void launch_rmsnorm_batched_f16(
    const float* d_in_f32, const float* d_w_f32, float* d_out_f32, uint16_t* d_out_f16,
    int M, int H, float eps, hipStream_t stream) {
  rmsnorm_batched_f16_kernel<<<M, 256, 0, stream>>>(d_in_f32, d_w_f32, d_out_f32, d_out_f16, H, eps);
}

void launch_post_norm_res_next_norm_batched_f16(
    float* d_res_f32, const float* d_sub_f32, const float* d_w_post, const float* d_w_next,
    float* d_norm_f32, uint16_t* d_norm_f16, int M, int H, float eps_post, float eps_next, hipStream_t stream) {
  post_norm_res_next_norm_batched_f16_kernel<<<M, 256, 0, stream>>>(
      d_res_f32, d_sub_f32, d_w_post, d_w_next, d_norm_f32, d_norm_f16, H, eps_post, eps_next);
}

void launch_post_norm_add_residual_batched(
    float* d_res_f32, const float* d_sub_f32, const float* d_w_post,
    int M, int H, float eps_post, hipStream_t stream) {
  post_norm_add_residual_batched_kernel<<<M, 256, 0, stream>>>(d_res_f32, d_sub_f32, d_w_post, H, eps_post);
}

void launch_qknorm_rope_kvstore_batched(
    float* d_q, float* d_k, const float* d_v,
    const float* d_q_norm, const float* d_k_norm,
    uint16_t* d_k_cache, uint16_t* d_v_cache,
    int M, int start_pos, int n_q_heads, int n_kv_heads, int kv_cap,
    int apply_rope, int is_neox, float rope_theta, float eps, hipStream_t stream,
    const int32_t* d_pos_ptr) {
  dim3 grid(n_q_heads + n_kv_heads, M);
  qknorm_rope_kvstore_batched_kernel<<<grid, 64, 0, stream>>>(
      d_q, d_k, d_v, d_q_norm, d_k_norm, d_k_cache, d_v_cache,
      start_pos, n_q_heads, n_kv_heads, kv_cap, apply_rope, is_neox, rope_theta, eps, d_pos_ptr);
}

void launch_gqa_attn_causal_gated_batched(
    const float* d_q, const float* d_gate,
    const uint16_t* d_k_cache, const uint16_t* d_v_cache,
    float* d_out_f32, uint16_t* d_out_f16,
    int M, int start_pos, int is_swa, int swa_window, int kv_cap, hipStream_t stream,
    const int32_t* d_pos_ptr) {
  dim3 grid(32, M);
  gqa_attn_causal_gated_batched_kernel<<<grid, 32, 0, stream>>>(
      d_q, d_gate, d_k_cache, d_v_cache, d_out_f32, d_out_f16, start_pos, is_swa, swa_window, kv_cap, d_pos_ptr);
}

void launch_qknorm_kvstore_q8_batched(
    float* d_q, float* d_k, const float* d_v,
    const float* d_q_norm, const float* d_k_norm,
    uint8_t* d_k_cache_q8, uint8_t* d_v_cache_q8,
    int M, int start_pos, int n_q_heads, int n_kv_heads, int kv_cap,
    float eps, hipStream_t stream, const int32_t* d_pos_ptr) {
  dim3 grid(n_q_heads + n_kv_heads, M);
  qknorm_kvstore_q8_batched_kernel<<<grid, 64, 0, stream>>>(
      d_q, d_k, d_v, d_q_norm, d_k_norm, d_k_cache_q8, d_v_cache_q8,
      start_pos, n_q_heads, n_kv_heads, kv_cap, eps, d_pos_ptr);
}

void launch_gqa_attn_causal_gated_q8_batched(
    const float* d_q, const float* d_gate,
    const uint8_t* d_k_cache_q8, const uint8_t* d_v_cache_q8,
    float* d_out_f32, uint16_t* d_out_f16,
    int M, int start_pos, int kv_cap, hipStream_t stream, const int32_t* d_pos_ptr) {
  dim3 grid(32, M);
  gqa_attn_causal_gated_q8_batched_kernel<<<grid, 32, 0, stream>>>(
      d_q, d_gate, d_k_cache_q8, d_v_cache_q8, d_out_f32, d_out_f16, start_pos, kv_cap, d_pos_ptr);
}

void launch_silu_mul_batched_f16(
    const float* d_gate, const float* d_up, float* d_out_f32, uint16_t* d_out_f16,
    int total_elems, hipStream_t stream) {
  silu_mul_batched_f16_kernel<<<(total_elems + 255) / 256, 256, 0, stream>>>(
      d_gate, d_up, d_out_f32, d_out_f16, total_elems);
}

void launch_lora_add_batched_f32(
    const float* d_a, const float* d_b, const float* d_x, float* d_tmp, float* d_y,
    int M, int in_dim, int out_dim, int rank, float scale, hipStream_t stream) {
  lora_a_batched_f32_kernel<<<dim3(rank, (M + 15) / 16), 256, 0, stream>>>(d_a, d_x, d_tmp, M, in_dim, rank);
  lora_b_batched_f32_kernel<<<dim3((out_dim + 255) / 256, (M + 63) / 64), 256, 0, stream>>>(d_b, d_tmp, d_y, M, out_dim, rank, scale);
}

void launch_lora_add_batched_f16(
    const uint16_t* d_a, const uint16_t* d_b, const float* d_x, float* d_tmp, float* d_y,
    int M, int in_dim, int out_dim, int rank, float scale, hipStream_t stream) {
  lora_a_batched_f16_kernel<<<dim3(rank, (M + 15) / 16), 256, 0, stream>>>(d_a, d_x, d_tmp, M, in_dim, rank);
  lora_b_batched_f16_kernel<<<dim3((out_dim + 255) / 256, (M + 63) / 64), 256, 0, stream>>>(d_b, d_tmp, d_y, M, out_dim, rank, scale);
}

void launch_lora_embd_batched_f32(
    const float* d_lora_a, const float* d_lora_b, const int32_t* d_tokens,
    float scale, float* d_out, int M, int H, int V, int rank, hipStream_t stream) {
  lora_embd_batched_f32_kernel<<<dim3((H + 255) / 256, M), 256, 0, stream>>>(
      d_lora_a, d_lora_b, d_tokens, scale, d_out, H, V, rank);
}

void launch_argmax_batched_f32(const float* d_logits, int M, int V, int32_t* d_out_ids, hipStream_t stream) {
  argmax_batched_f32_kernel<<<M, 256, 0, stream>>>(d_logits, V, d_out_ids);
}

void launch_df2_pack_tap_f16(
    const float* d_layer_inp, uint16_t* d_taps_f16, int tap_slot, int M, int H, hipStream_t stream) {
  const int total = M * H;
  df2_pack_tap_f16_kernel<<<(total + 255) / 256, 256, 0, stream>>>(d_layer_inp, d_taps_f16, tap_slot, M, H);
}

void launch_df2_conv(
    const float* d_x_f32, const float* d_dyn_f32, const float* d_base_f32,
    float* d_res_f32, uint16_t* d_out_f16, int M, int H, int side, hipStream_t stream) {
  dim3 grid((H + 255) / 256, M);
  df2_conv_kernel<<<grid, 256, 0, stream>>>(d_x_f32, d_dyn_f32, d_base_f32, d_res_f32, d_out_f16, M, H, side);
}

void launch_df2_inject_kv(
    const float* d_k_in, const float* d_v_in, const float* d_k_norm,
    uint16_t* d_k_ring, uint16_t* d_v_ring,
    int M, int start_pos, int kv_cap, float rope_theta, float eps, hipStream_t stream) {
  static int s_neox = -1;
  if (s_neox < 0) s_neox = (std::getenv("STRATA_GLIMMER_DF2_ROPE_NORM") != nullptr) ? 0 : 1;
  dim3 grid(8, M);
  df2_inject_kv_kernel<<<grid, 64, 0, stream>>>(
      d_k_in, d_v_in, d_k_norm, d_k_ring, d_v_ring, start_pos, kv_cap, s_neox, rope_theta, eps);
}

void launch_df2_bidir_attn_gqa4(
    const float* d_q, const float* d_k_blk, const float* d_v_blk,
    const uint16_t* d_k_ring, const uint16_t* d_v_ring,
    uint16_t* d_out_f16, int M, int ctx_len, int swa_window, int kv_cap, hipStream_t stream,
    const int32_t* d_ctx_len_ptr) {
  dim3 grid(32, M);
  df2_bidir_attn_gqa4_kernel<<<grid, 32, 0, stream>>>(
      d_q, d_k_blk, d_v_blk, d_k_ring, d_v_ring, d_out_f16, M, ctx_len, swa_window, kv_cap, d_ctx_len_ptr);
}

void launch_df2_topk16_and_select(
    const float* d_logits, const float* d_gate_f32,
    const uint16_t* d_pred_cb_bf16, const uint16_t* d_succ_cb_bf16,
    int32_t anchor_tok, int M_slots, int V, int rank,
    float* d_part_val, int32_t* d_part_idx,
    float* d_top16_val, int32_t* d_top16_idx,
    int32_t* d_out_draft_toks, int use_selector, hipStream_t stream,
    const int32_t* d_anchor_ptr) {
  df2_topk16_part_kernel<<<dim3(M_slots, kTopKParts), 256, 0, stream>>>(d_logits, V, d_part_val, d_part_idx);
  df2_topk16_merge_kernel<<<M_slots, 256, 0, stream>>>(d_part_val, d_part_idx, d_top16_val, d_top16_idx);
  df2_selector_walk_kernel<<<1, 256, 0, stream>>>(
      d_top16_val, d_top16_idx, d_gate_f32, d_pred_cb_bf16, d_succ_cb_bf16,
      anchor_tok, M_slots, rank, use_selector, d_out_draft_toks, d_anchor_ptr);
}


}  // namespace strata::glimmer::df2_hip
