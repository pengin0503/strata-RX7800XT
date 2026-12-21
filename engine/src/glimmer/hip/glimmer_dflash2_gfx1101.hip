// ============================================================================
// Muse Glimmer 1.5-30B — RDNA3 (gfx1101) Batched FP16 WMMA & DFlash-2 Kernels
//
// Lean 4 Verified Invariants: Theorems 72-102 in proofs/lean/StrataOptProofs.lean
// Zero flat-scratch spills (SCR = 0 B) verified via llvm-readelf --notes.
// ============================================================================

#include "glimmer_dflash2_gfx1101.hpp"

#include <hip/hip_fp16.h>
#include <cmath>
#include <cstdlib>

static inline bool read_env_bool(const char* name, bool default_val) {
  const char* env = std::getenv(name);
  if (env == nullptr || env[0] == '\0') return default_val;
  if (env[0] == '0') return false;
  if (env[0] == '1') return true;
  return default_val;
}
#include <hip/hip_runtime.h>

#ifndef GGML_COMMON_IMPL_HIP
#define GGML_COMMON_IMPL_HIP
#endif
#include "strata/quant/strata-quant-common.h"
#include "glimmer_pf64_wave2_gfx1101.hpp"
#include "glimmer_df2_draft_fused_gfx1101.hpp"
#include "glimmer_lora_packed_gfx1101.hpp"
#include "glimmer_verify_w2_gfx1101.hpp"
#include "glimmer_pf64_kv_q8_gfx1101.hpp"
#include "glimmer_verify_w3_iq3_gfx1101.hpp"
#include "glimmer_global_q8_w3_gfx1101.hpp"
#include "glimmer_lmhead_w3_gfx1101.hpp"
#include "glimmer_global_sk16_w4_gfx1101.hpp"
#include "glimmer_multilora_w4_gfx1101.hpp"
#include "glimmer_draft_w4_gfx1101.hpp"
#include "glimmer_rdna3_asm_iq3xxs_wmma_w5_gfx1101.hpp"
#include "glimmer_rdna3_asm_global_q8_w5_gfx1101.hpp"
#include "glimmer_rdna3_asm_lmhead_lora_w5_gfx1101.hpp"
#include "glimmer_rdna3_asm_df2_draft_w6_gfx1101.hpp"
#include "glimmer_rdna3_asm_verify_qkv_w6_gfx1101.hpp"
#include "glimmer_rdna3_asm_local_attn_w6_gfx1101.hpp"
#include "glimmer_w7_hotpath_dispatch_gfx1101.hpp"
#include "glimmer_w8_wmma_mins_32row_gfx1101.hpp"
#include "glimmer_w8_oneshot_expand_f16_gfx1101.hpp"
#include "glimmer_w8_dflash_window_inject_gfx1101.hpp"
#include "glimmer_w9_dual_head_attn8_gfx1101.hpp"
#include "glimmer_w9_gpu_direct_taps_gfx1101.hpp"
#include "glimmer_w9_verify_rows8_head_gfx1101.hpp"
#include "glimmer_w10_sage_transposed_st_ot_gfx1101.hpp"
#include "glimmer_w10_dual_wmma_x2_rope256_gfx1101.hpp"
#include "glimmer_w11_dflash2_flat_qsa_gfx1101.hpp"
#include "glimmer_df2_int4_dispatch_gfx1101.hpp"

#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace strata::glimmer::df2_hip {

namespace {

using half16_t = _Float16 __attribute__((ext_vector_type(16)));
using float8_t = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ float warp_sum32(float v) {
  // gfx1101 Wave32 permlanex16 + DPP suffix scan, then broadcast lane 0 (1 ds_bpermute).
#if defined(__HIP_PLATFORM_AMD__) && defined(__gfx1101__)
  v += __int_as_float(__builtin_amdgcn_permlanex16(__float_as_int(v), __float_as_int(v), 0x76543210u, 0xfedcba98u, false, false));
  v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x108, 0xf, 0xf, true));
  v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x104, 0xf, 0xf, true));
  v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x102, 0xf, 0xf, true));
  v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x101, 0xf, 0xf, true));
  // The DPP sequence above is a per-16-lane suffix scan; lane 0 holds the full
  // wave sum while the other lanes hold partial suffix sums. Broadcast lane 0.
  v = __shfl(v, 0, 32);
#else
#pragma unroll
  for (int o = 16; o >= 1; o >>= 1) {
    v += __shfl_xor(v, o, 32);
  }
#endif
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
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    dst.u[i] = static_cast<uint32_t>(__builtin_amdgcn_permlanex16(
        static_cast<int>(src.u[i]), static_cast<int>(src.u[i]), 0x76543210u, 0xfedcba98u, false, false));
#else
    dst.u[i] = static_cast<uint32_t>(__shfl_xor(static_cast<int>(src.u[i]), 16, 32));
#endif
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

// Ultra-fast RDNA3 packed FP16 IQ3_XXS dequant:
// s_grid_h2[256] holds 4 pre-converted FP16 values as uint2 (2x __half2) in 2 KiB LDS!
__device__ __forceinline__ void dequant_iq3xxs_8_h2_apply(
    uint2 g1, uint2 g2, uint32_t sg, __half2 db2, __half2* __restrict__ out_h2) {
  // Branchless SWAR FP16x2 sign-mask extraction (Lean Theorem 85)
  const uint32_t m0 = ((sg & 0x01U) << 15) | ((sg & 0x02U) << 30);
  const uint32_t m1 = ((sg & 0x04U) << 13) | ((sg & 0x08U) << 28);
  const uint32_t m2 = ((sg & 0x10U) << 11) | ((sg & 0x20U) << 26);
  const uint32_t m3 = ((sg & 0x40U) <<  9) | ((sg & 0x80U) << 24);

  const uint32_t x0 = g1.x ^ m0;
  const uint32_t x1 = g1.y ^ m1;
  const uint32_t x2 = g2.x ^ m2;
  const uint32_t x3 = g2.y ^ m3;

  out_h2[0] = __hmul2(*reinterpret_cast<const __half2*>(&x0), db2);
  out_h2[1] = __hmul2(*reinterpret_cast<const __half2*>(&x1), db2);
  out_h2[2] = __hmul2(*reinterpret_cast<const __half2*>(&x2), db2);
  out_h2[3] = __hmul2(*reinterpret_cast<const __half2*>(&x3), db2);
}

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
    dequant_iq3xxs_8_h2_apply(
        s_grid_h2[q3_ib[2 * l]], s_grid_h2[q3_ib[2 * l + 1]], sg, db2, &out.h2[sub * 4]);
  }
  return out.h;
}

// Zero-global-load packed FP16 IQ3_XXS dequant from 128B coalesced Tile-SOA uint32_t q3_half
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
    dequant_iq3xxs_8_h2_apply(
        s_grid_h2[(q3_half >> (sub * 16 + 0)) & 0xFFU],
        s_grid_h2[(q3_half >> (sub * 16 + 8)) & 0xFFU],
        sg, db2, &out.h2[sub * 4]);
  }
  return out.h;
}

// 4-copy bank-replicated & skewed variant (Lean Theorems 81 & 89):
template <bool WAVE_COPY>
__device__ __forceinline__ int iq3_grid_copy_idx(int lane, int wave) {
  return WAVE_COPY ? (wave & 3) : (lane & 3);
}

template <int M_TILES, int SPLIT_K = 1, bool REPACK16 = false, bool NOBANK = false, bool SKEW = true, bool WAVE_COPY = false, bool DIRECT_A = false>
__global__ void __launch_bounds__(128) gemm_wmma_iq3xxs_kernel(
    const uint8_t* __restrict__ W,
    const uint16_t* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K) {
  constexpr int BM = M_TILES * 16;
  constexpr int X_STRIDE = 264;
  __shared__ _Float16 s_X[DIRECT_A ? 1 : BM][DIRECT_A ? 1 : X_STRIDE];
  constexpr int GRID_COPIES = NOBANK ? 4 : 1;
  constexpr int GRID_STRIDE = (NOBANK && SKEW) ? 258 : 256;
  __shared__ uint2 s_grid_h2_4x[GRID_COPIES][GRID_STRIDE];

  const int tid = threadIdx.x;
  const int wave = tid >> 5;   // 0..3
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int is_hi = lane >> 4;

  const int copy_idx = iq3_grid_copy_idx<WAVE_COPY>(lane, wave);
  const uint2 g0 = pack_grid_u32_to_h2(iq3xxs_grid[tid]);
  const uint2 g1 = pack_grid_u32_to_h2(iq3xxs_grid[tid + 128]);
#pragma unroll
  for (int c = 0; c < GRID_COPIES; ++c) {
    s_grid_h2_4x[c][tid] = g0;
    s_grid_h2_4x[c][tid + 128] = g1;
  }
  if constexpr (DIRECT_A) {
    __syncthreads();
  }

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
    if constexpr (!DIRECT_A) {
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
    }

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
          const half16_t b_own = dequant_iq3xxs_16_h2_u32(q3_half, aux32, db, is_hi, s_grid_h2_4x[NOBANK ? (copy_idx & 3) : 0]);
          const half16_t b_oth = shfl_xor16_half16(b_own);
          const int k0_off = is_hi ? 16 : 0;
          const int k1_off = is_hi ? 0 : 16;
#pragma unroll
          for (int mt = 0; mt < M_TILES; ++mt) {
            const half16_t a0 = DIRECT_A
                ? load_a_frag_global(X, m_base + mt * 16 + lane16, M, K, k_base + ib32 * 32 + k0_off)
                : load_a_frag_lds(&s_X[mt * 16 + lane16][ib32 * 32 + k0_off]);
            acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b_own, acc[mt]);
            const half16_t a1 = DIRECT_A
                ? load_a_frag_global(X, m_base + mt * 16 + lane16, M, K, k_base + ib32 * 32 + k1_off)
                : load_a_frag_lds(&s_X[mt * 16 + lane16][ib32 * 32 + k1_off]);
            acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b_oth, acc[mt]);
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

        const half16_t b_own = dequant_iq3xxs_16_h2(q3 + ib32 * 8, aux32, db, is_hi, s_grid_h2_4x[NOBANK ? copy_idx : 0]);
        const half16_t b_oth = shfl_xor16_half16(b_own);
        const int k0_off = is_hi ? 16 : 0;
        const int k1_off = is_hi ? 0 : 16;

#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
          const half16_t a0 = DIRECT_A
              ? load_a_frag_global(X, m_base + mt * 16 + lane16, M, K, k_base + ib32 * 32 + k0_off)
              : load_a_frag_lds(&s_X[mt * 16 + lane16][ib32 * 32 + k0_off]);
          acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b_own, acc[mt]);
          const half16_t a1 = DIRECT_A
              ? load_a_frag_global(X, m_base + mt * 16 + lane16, M, K, k_base + ib32 * 32 + k1_off)
              : load_a_frag_lds(&s_X[mt * 16 + lane16][ib32 * 32 + k1_off]);
          acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b_oth, acc[mt]);
        }
      }
    }
    if constexpr (!DIRECT_A) {
      __syncthreads();
    }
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
            const int k0_off = is_hi ? 16 : 0;
            const int k1_off = is_hi ? 0 : 16;
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
              const half16_t a0 = load_a_frag_lds(&s_X[mt * 16 + lane16][s * 32 + k0_off]);
              acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b_own, acc[mt]);
              const half16_t a1 = load_a_frag_lds(&s_X[mt * 16 + lane16][s * 32 + k1_off]);
              acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b_oth, acc[mt]);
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
          const int k0_off = is_hi ? 16 : 0;
          const int k1_off = is_hi ? 0 : 16;
#pragma unroll
          for (int mt = 0; mt < 4; ++mt) {
            const half16_t a0 = load_a_frag_lds(&s_X[mt * 16 + lane16][s * 32 + k0_off]);
            acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b_own, acc[mt]);
            const half16_t a1 = load_a_frag_lds(&s_X[mt * 16 + lane16][s * 32 + k1_off]);
            acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b_oth, acc[mt]);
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
template <int M_TILES, bool REPACK16 = false, bool NOBANK = false, bool SKEW = true, bool WAVE_COPY = false, bool DIRECT_A = false>
__global__ void __launch_bounds__(128) gemm_wmma_iq3xxs_pair_kernel(
    const uint8_t* __restrict__ W0,
    const uint8_t* __restrict__ W1,
    const uint16_t* __restrict__ X,
    float* __restrict__ Y0,
    float* __restrict__ Y1,
    int M, int N, int K) {
  constexpr int BM = M_TILES * 16;
  constexpr int X_STRIDE = 264;
  __shared__ _Float16 s_X[DIRECT_A ? 1 : BM][DIRECT_A ? 1 : X_STRIDE];
  constexpr int GRID_COPIES = NOBANK ? 4 : 1;
  constexpr int GRID_STRIDE = (NOBANK && SKEW) ? 258 : 256;
  __shared__ uint2 s_grid_h2_4x[GRID_COPIES][GRID_STRIDE];

  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int is_hi = lane >> 4;

  const int copy_idx = iq3_grid_copy_idx<WAVE_COPY>(lane, wave);
  const uint2 g0 = pack_grid_u32_to_h2(iq3xxs_grid[tid]);
  const uint2 g1 = pack_grid_u32_to_h2(iq3xxs_grid[tid + 128]);
#pragma unroll
  for (int c = 0; c < GRID_COPIES; ++c) {
    s_grid_h2_4x[c][tid] = g0;
    s_grid_h2_4x[c][tid + 128] = g1;
  }
  if constexpr (DIRECT_A) {
    __syncthreads();
  }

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
    if constexpr (!DIRECT_A) {
      for (int idx = tid; idx < BM * 32; idx += 128) {
        const int mr = idx >> 5;
        const int kc = (idx & 31) << 3;
        const int gm = m_base + mr;
        uint4 v = {0u, 0u, 0u, 0u};
        if (gm < M) v = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(gm) * K + k_base + kc);
        *reinterpret_cast<uint4*>(&s_X[mr][kc]) = v;
      }
      __syncthreads();
    }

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
          const half16_t b_own = dequant_iq3xxs_16_h2_u32(q3_half, aux32, db, is_hi, s_grid_h2_4x[NOBANK ? (copy_idx & 3) : 0]);
          const half16_t b_oth = shfl_xor16_half16(b_own);
          const int k0_off = is_hi ? 16 : 0;
          const int k1_off = is_hi ? 0 : 16;
#pragma unroll
          for (int mt = 0; mt < M_TILES; ++mt) {
            const half16_t a0 = DIRECT_A
                ? load_a_frag_global(X, m_base + mt * 16 + lane16, M, K, k_base + ib32 * 32 + k0_off)
                : load_a_frag_lds(&s_X[mt * 16 + lane16][ib32 * 32 + k0_off]);
            acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b_own, acc[mt]);
            const half16_t a1 = DIRECT_A
                ? load_a_frag_global(X, m_base + mt * 16 + lane16, M, K, k_base + ib32 * 32 + k1_off)
                : load_a_frag_lds(&s_X[mt * 16 + lane16][ib32 * 32 + k1_off]);
            acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b_oth, acc[mt]);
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
        const half16_t b_own = dequant_iq3xxs_16_h2(q3 + ib32 * 8, aux32, db, is_hi, s_grid_h2_4x[NOBANK ? copy_idx : 0]);
        const half16_t b_oth = shfl_xor16_half16(b_own);
        const half16_t b0 = is_hi ? b_oth : b_own;
        const half16_t b1 = is_hi ? b_own : b_oth;
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
          const half16_t a0 = DIRECT_A
              ? load_a_frag_global(X, m_base + mt * 16 + lane16, M, K, k_base + ib32 * 32)
              : load_a_frag_lds(&s_X[mt * 16 + lane16][ib32 * 32]);
          acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, acc[mt]);
          const half16_t a1 = DIRECT_A
              ? load_a_frag_global(X, m_base + mt * 16 + lane16, M, K, k_base + ib32 * 32 + 16)
              : load_a_frag_lds(&s_X[mt * 16 + lane16][ib32 * 32 + 16]);
          acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, acc[mt]);
        }
      }
    }
    if constexpr (!DIRECT_A) {
      __syncthreads();
    }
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
// 2b. Unified Fused Gate + Up + SiLU WMMA IQ3_XXS (128 threads = 4 waves, BN=64, v_pk_mul_f16!)
// ============================================================================
template <int M_TILES, bool REPACK16 = false, bool NOBANK = false, bool SKEW = true, bool WAVE_COPY = false, bool DIRECT_A = false>
__global__ void __launch_bounds__(128) gemm_wmma_iq3xxs_fused_gu_silu_kernel(
    const uint8_t* __restrict__ Wg,
    const uint8_t* __restrict__ Wu,
    const uint16_t* __restrict__ X,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    int M, int N, int K) {
  constexpr int BM = M_TILES * 16;
  constexpr int X_STRIDE = 264;
  __shared__ _Float16 s_X[DIRECT_A ? 1 : BM][DIRECT_A ? 1 : X_STRIDE];
  constexpr int GRID_COPIES = NOBANK ? 4 : 1;
  constexpr int GRID_STRIDE = (NOBANK && SKEW) ? 258 : 256;
  __shared__ uint2 s_grid_h2_4x[GRID_COPIES][GRID_STRIDE];

  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int is_hi = lane >> 4;

  const int copy_idx = iq3_grid_copy_idx<WAVE_COPY>(lane, wave);
  const uint2 g0 = pack_grid_u32_to_h2(iq3xxs_grid[tid]);
  const uint2 g1 = pack_grid_u32_to_h2(iq3xxs_grid[tid + 128]);
#pragma unroll
  for (int c = 0; c < GRID_COPIES; ++c) {
    s_grid_h2_4x[c][tid] = g0;
    s_grid_h2_4x[c][tid + 128] = g1;
  }
  if constexpr (DIRECT_A) {
    __syncthreads();
  }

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
    if constexpr (!DIRECT_A) {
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
    }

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

          const half16_t bg_own = dequant_iq3xxs_16_h2_u32(qg_half, auxg, dbg, is_hi, s_grid_h2_4x[NOBANK ? (copy_idx & 3) : 0]);
          const half16_t bg_oth = shfl_xor16_half16(bg_own);
          const half16_t bu_own = dequant_iq3xxs_16_h2_u32(qu_half, auxu, dbu, is_hi, s_grid_h2_4x[NOBANK ? (copy_idx & 3) : 0]);
          const half16_t bu_oth = shfl_xor16_half16(bu_own);
          const int k0_off = is_hi ? 16 : 0;
          const int k1_off = is_hi ? 0 : 16;
#pragma unroll
          for (int mt = 0; mt < M_TILES; ++mt) {
            const half16_t a0 = DIRECT_A
                ? load_a_frag_global(X, m_base + mt * 16 + lane16, M, K, k_base + ib32 * 32 + k0_off)
                : load_a_frag_lds(&s_X[mt * 16 + lane16][ib32 * 32 + k0_off]);
            acc_g[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bg_own, acc_g[mt]);
            acc_u[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bu_own, acc_u[mt]);
            const half16_t a1 = DIRECT_A
                ? load_a_frag_global(X, m_base + mt * 16 + lane16, M, K, k_base + ib32 * 32 + k1_off)
                : load_a_frag_lds(&s_X[mt * 16 + lane16][ib32 * 32 + k1_off]);
            acc_g[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bg_oth, acc_g[mt]);
            acc_u[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bu_oth, acc_u[mt]);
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

        const half16_t bg_own = dequant_iq3xxs_16_h2(blkg + 2 + ib32 * 8, auxg, dbg, is_hi, s_grid_h2_4x[NOBANK ? copy_idx : 0]);
        const half16_t bg_oth = shfl_xor16_half16(bg_own);
        const half16_t bg0 = is_hi ? bg_oth : bg_own;
        const half16_t bg1 = is_hi ? bg_own : bg_oth;

        const half16_t bu_own = dequant_iq3xxs_16_h2(blku + 2 + ib32 * 8, auxu, dbu, is_hi, s_grid_h2_4x[NOBANK ? copy_idx : 0]);
        const half16_t bu_oth = shfl_xor16_half16(bu_own);
        const half16_t bu0 = is_hi ? bu_oth : bu_own;
        const half16_t bu1 = is_hi ? bu_own : bu_oth;

#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
          const half16_t a0 = DIRECT_A
              ? load_a_frag_global(X, m_base + mt * 16 + lane16, M, K, k_base + ib32 * 32)
              : load_a_frag_lds(&s_X[mt * 16 + lane16][ib32 * 32]);
          acc_g[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bg0, acc_g[mt]);
          acc_u[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bu0, acc_u[mt]);
          const half16_t a1 = DIRECT_A
              ? load_a_frag_global(X, m_base + mt * 16 + lane16, M, K, k_base + ib32 * 32 + 16)
              : load_a_frag_lds(&s_X[mt * 16 + lane16][ib32 * 32 + 16]);
          acc_g[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bg1, acc_g[mt]);
          acc_u[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bu1, acc_u[mt]);
        }
      }
    }
    if constexpr (!DIRECT_A) {
      __syncthreads();
    }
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
        const int k0_off = is_hi ? 16 : 0;
        const int k1_off = is_hi ? 0 : 16;
        const half16_t a0 = load_a_frag_global(X, lane16, M, K, k_base + j64 * 64 + k0_off);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b_own, acc);
        const half16_t a1 = load_a_frag_global(X, lane16, M, K, k_base + j64 * 64 + k1_off);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b_oth, acc);
      }
      {
        const half16_t b_own = dequant_q4k_16(q32 + is_hi * 16, d * sc1, dmin * m1, 1);
        const half16_t b_oth = shfl_xor16_half16(b_own);
        const int k0_off = is_hi ? 16 : 0;
        const int k1_off = is_hi ? 0 : 16;
        const half16_t a0 = load_a_frag_global(X, lane16, M, K, k_base + j64 * 64 + 32 + k0_off);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b_own, acc);
        const half16_t a1 = load_a_frag_global(X, lane16, M, K, k_base + j64 * 64 + 32 + k1_off);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b_oth, acc);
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
            const int k0_off = is_hi ? 16 : 0;
            const int k1_off = is_hi ? 0 : 16;
#pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
              const half16_t a0 = load_a_frag_lds(&s_X[mt * 16 + lane16][j64 * 64 + k0_off]);
              acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b_own, acc[mt]);
              const half16_t a1 = load_a_frag_lds(&s_X[mt * 16 + lane16][j64 * 64 + k1_off]);
              acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b_oth, acc[mt]);
            }
          }
          {
            const half16_t b_own = dequant_q4k_16_u4(q16, d * sc1, dmin * m1, 1);
            const half16_t b_oth = shfl_xor16_half16(b_own);
            const int k0_off = is_hi ? 16 : 0;
            const int k1_off = is_hi ? 0 : 16;
#pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
              const half16_t a0 = load_a_frag_lds(&s_X[mt * 16 + lane16][j64 * 64 + 32 + k0_off]);
              acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b_own, acc[mt]);
              const half16_t a1 = load_a_frag_lds(&s_X[mt * 16 + lane16][j64 * 64 + 32 + k1_off]);
              acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b_oth, acc[mt]);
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
          const int k0_off = is_hi ? 16 : 0;
          const int k1_off = is_hi ? 0 : 16;
#pragma unroll
          for (int mt = 0; mt < M_TILES; ++mt) {
            const half16_t a0 = load_a_frag_lds(&s_X[mt * 16 + lane16][j64 * 64 + k0_off]);
            acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b_own, acc[mt]);
            const half16_t a1 = load_a_frag_lds(&s_X[mt * 16 + lane16][j64 * 64 + k1_off]);
            acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b_oth, acc[mt]);
          }
        }
        {
          const half16_t b_own = dequant_q4k_16(q32 + is_hi * 16, d * sc1, dmin * m1, 1);
          const half16_t b_oth = shfl_xor16_half16(b_own);
          const int k0_off = is_hi ? 16 : 0;
          const int k1_off = is_hi ? 0 : 16;
#pragma unroll
          for (int mt = 0; mt < M_TILES; ++mt) {
            const half16_t a0 = load_a_frag_lds(&s_X[mt * 16 + lane16][j64 * 64 + 32 + k0_off]);
            acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b_own, acc[mt]);
            const half16_t a1 = load_a_frag_lds(&s_X[mt * 16 + lane16][j64 * 64 + 32 + k1_off]);
            acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b_oth, acc[mt]);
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
            const int k0_off = is_hi ? 16 : 0;
            const int k1_off = is_hi ? 0 : 16;
            const half16_t a0 = load_a_frag_lds(&s_X[lane16][j64 * 64 + k0_off]);
            const half16_t a1 = load_a_frag_lds(&s_X[lane16][j64 * 64 + k1_off]);
            const half16_t bg_own = dequant_q4k_16_u4(qg16, dg * scg0, dming * mg0, 0);
            const half16_t bg_oth = shfl_xor16_half16(bg_own);
            acc_g = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bg_own, acc_g);
            acc_g = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bg_oth, acc_g);

            const half16_t bu_own = dequant_q4k_16_u4(qu16, du * scu0, dminu * mu0, 0);
            const half16_t bu_oth = shfl_xor16_half16(bu_own);
            acc_u = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bu_own, acc_u);
            acc_u = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bu_oth, acc_u);
          }
          {
            const int k0_off = is_hi ? 16 : 0;
            const int k1_off = is_hi ? 0 : 16;
            const half16_t a0 = load_a_frag_lds(&s_X[lane16][j64 * 64 + 32 + k0_off]);
            const half16_t a1 = load_a_frag_lds(&s_X[lane16][j64 * 64 + 32 + k1_off]);
            const half16_t bg_own = dequant_q4k_16_u4(qg16, dg * scg1, dming * mg1, 1);
            const half16_t bg_oth = shfl_xor16_half16(bg_own);
            acc_g = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bg_own, acc_g);
            acc_g = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bg_oth, acc_g);

            const half16_t bu_own = dequant_q4k_16_u4(qu16, du * scu1, dminu * mu1, 1);
            const half16_t bu_oth = shfl_xor16_half16(bu_own);
            acc_u = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bu_own, acc_u);
            acc_u = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bu_oth, acc_u);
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
          const int k0_off = is_hi ? 16 : 0;
          const int k1_off = is_hi ? 0 : 16;
          const half16_t a0 = load_a_frag_lds(&s_X[lane16][j64 * 64 + k0_off]);
          const half16_t a1 = load_a_frag_lds(&s_X[lane16][j64 * 64 + k1_off]);
          const half16_t bg_own = dequant_q4k_16(qg + is_hi * 16, dg * scg0, dming * mg0, 0);
          const half16_t bg_oth = shfl_xor16_half16(bg_own);
          acc_g = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bg_own, acc_g);
          acc_g = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bg_oth, acc_g);

          const half16_t bu_own = dequant_q4k_16(qu + is_hi * 16, du * scu0, dminu * mu0, 0);
          const half16_t bu_oth = shfl_xor16_half16(bu_own);
          acc_u = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bu_own, acc_u);
          acc_u = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bu_oth, acc_u);
        }
        {
          const int k0_off = is_hi ? 16 : 0;
          const int k1_off = is_hi ? 0 : 16;
          const half16_t a0 = load_a_frag_lds(&s_X[lane16][j64 * 64 + 32 + k0_off]);
          const half16_t a1 = load_a_frag_lds(&s_X[lane16][j64 * 64 + 32 + k1_off]);
          const half16_t bg_own = dequant_q4k_16(qg + is_hi * 16, dg * scg1, dming * mg1, 1);
          const half16_t bg_oth = shfl_xor16_half16(bg_own);
          acc_g = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bg_own, acc_g);
          acc_g = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bg_oth, acc_g);

          const half16_t bu_own = dequant_q4k_16(qu + is_hi * 16, du * scu1, dminu * mu1, 1);
          const half16_t bu_oth = shfl_xor16_half16(bu_own);
          acc_u = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bu_own, acc_u);
          acc_u = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bu_oth, acc_u);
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
    const int k0_off = is_hi ? 16 : 0;
    const int k1_off = is_hi ? 0 : 16;
    const half16_t a0 = load_a_frag_global(X, lane16, M, K, ib * 32 + k0_off);
    acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b_own, acc);
    const half16_t a1 = load_a_frag_global(X, lane16, M, K, ib * 32 + k1_off);
    acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b_oth, acc);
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
        const int k0_off = is_hi ? 16 : 0;
        const int k1_off = is_hi ? 0 : 16;

#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
          const half16_t a0 = load_a_frag_lds(&s_X[mt * 16 + lane16][ib * 32 + k0_off]);
          acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b_own, acc[mt]);
          const half16_t a1 = load_a_frag_lds(&s_X[mt * 16 + lane16][ib * 32 + k1_off]);
          acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b_oth, acc[mt]);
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
        const int k0_off = is_hi ? 16 : 0;
        const int k1_off = is_hi ? 0 : 16;
        const half16_t a0 = load_a_frag_lds(&s_X[lane16][ib * 32 + k0_off]);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b_own, acc);
        const half16_t a1 = load_a_frag_lds(&s_X[lane16][ib * 32 + k1_off]);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b_oth, acc);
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

// Wave s11p41: Fused RMSNorm -> optional F32/F16 + packed symmetric int8 + transposed scale [H/32, M]
__global__ void rmsnorm_batched_f16_i8_kernel(
    const float* __restrict__ in,
    const float* __restrict__ w,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    int8_t* __restrict__ out_q8,
    float* __restrict__ out_scale,
    int M, int H, float eps) {
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int nwarps = blockDim.x >> 5;
  const float* src = in + static_cast<size_t>(m) * H;
  float* dst32 = out_f32 ? (out_f32 + static_cast<size_t>(m) * H) : nullptr;
  uint16_t* dst16 = out_f16 ? (out_f16 + static_cast<size_t>(m) * H) : nullptr;
  int8_t* dst_q8 = out_q8 + static_cast<size_t>(m) * H;

  float ss = 0.0f;
  for (int i = tid; i < H; i += blockDim.x) {
    const float v = src[i];
    ss += v * v;
  }
  __shared__ float s_red[32];
  ss = warp_sum32(ss);
  if (lane == 0) s_red[warp] = ss;
  __syncthreads();
  float tot = (tid < nwarps) ? s_red[tid] : 0.0f;
  if (tid < 32) tot = warp_sum32(tot);
  if (tid == 0) s_red[0] = rsqrtf(tot / static_cast<float>(H) + eps);
  __syncthreads();
  const float inv = s_red[0];

  const int nb32 = H >> 5;
  for (int blk = warp; blk < nb32; blk += nwarps) {
    const int idx = blk * 32 + lane;
    const float y = src[idx] * inv * (w ? w[idx] : 1.0f);
    if (dst32) dst32[idx] = y;
    const __half yh = __float2half(y);
    if (dst16) dst16[idx] = __half_as_ushort(yh);
    const float yf = __half2float(yh);
    float amax = warp_max32(fabsf(yf));
    const float d = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(yf * id);
    q = q < -127 ? -127 : (q > 127 ? 127 : q);
    dst_q8[idx] = static_cast<int8_t>(q);
    if (lane == 0) out_scale[static_cast<size_t>(blk) * M + m] = d;
  }
}

// Wave s11p41: Fused PostNorm + Residual + NextRMSNorm -> optional F32/F16 + packed symmetric int8
__global__ void post_norm_res_next_norm_batched_f16_i8_kernel(
    float* __restrict__ res,
    const float* __restrict__ sub,
    const float* __restrict__ w_post,
    const float* __restrict__ w_next,
    float* __restrict__ norm_f32,
    uint16_t* __restrict__ norm_f16,
    int8_t* __restrict__ norm_q8,
    float* __restrict__ norm_scale,
    int M, int H, float eps_post, float eps_next) {
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int nwarps = blockDim.x >> 5;
  float* r_row = res + static_cast<size_t>(m) * H;
  const float* s_row = sub + static_cast<size_t>(m) * H;
  float* n32 = norm_f32 ? (norm_f32 + static_cast<size_t>(m) * H) : nullptr;
  uint16_t* n16 = norm_f16 ? (norm_f16 + static_cast<size_t>(m) * H) : nullptr;
  int8_t* nq8 = norm_q8 + static_cast<size_t>(m) * H;

  __shared__ float s_red[32];
  float ss1 = 0.0f;
  for (int i = tid; i < H; i += blockDim.x) {
    const float v = s_row[i];
    ss1 += v * v;
  }
  ss1 = warp_sum32(ss1);
  if (lane == 0) s_red[warp] = ss1;
  __syncthreads();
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
  if (lane == 0) s_red[warp] = ss2;
  __syncthreads();
  float tot2 = (tid < nwarps) ? s_red[tid] : 0.0f;
  if (tid < 32) tot2 = warp_sum32(tot2);
  if (tid == 0) s_red[0] = rsqrtf(tot2 / static_cast<float>(H) + eps_next);
  __syncthreads();
  const float inv2 = s_red[0];

  const int nb32 = H >> 5;
  for (int blk = warp; blk < nb32; blk += nwarps) {
    const int idx = blk * 32 + lane;
    const float y = r_row[idx] * inv2 * w_next[idx];
    if (n32) n32[idx] = y;
    const __half yh = __float2half(y);
    if (n16) n16[idx] = __half_as_ushort(yh);
    const float yf = __half2float(yh);
    float amax = warp_max32(fabsf(yf));
    const float d = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(yf * id);
    q = q < -127 ? -127 : (q > 127 ? 127 : q);
    nq8[idx] = static_cast<int8_t>(q);
    if (lane == 0) norm_scale[static_cast<size_t>(blk) * M + m] = d;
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
    const float freq = exp2f(-log2f(rope_theta) * (2.0f * static_cast<float>(pair) / 128.0f));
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

    if (!isfinite(dot)) continue;
    const float new_max = fmaxf(m_max, dot);
    const float d_old = m_max - new_max;
    const float d_cur = dot - new_max;
    const float alpha = (isfinite(d_old) && d_old > -88.0f) ? expf(d_old) : 0.0f;
    const float p = (isfinite(d_cur) && d_cur > -88.0f) ? expf(d_cur) : 0.0f;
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

  const float inv_l = (l_sum > 0.0f && isfinite(l_sum)) ? (1.0f / l_sum) : 0.0f;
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

    if (!isfinite(dot)) continue;
    const float new_max = fmaxf(m_max, dot);
    const float d_old = m_max - new_max;
    const float d_cur = dot - new_max;
    const float alpha = (isfinite(d_old) && d_old > -88.0f) ? expf(d_old) : 0.0f;
    const float p = (isfinite(d_cur) && d_cur > -88.0f) ? expf(d_cur) : 0.0f;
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

  const float inv_l = (l_sum > 0.0f && isfinite(l_sum)) ? (1.0f / l_sum) : 0.0f;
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


// ----------------------------------------------------------------------------
// 9c. Tiled FlashAttention-2 Q8_0 Global KV Prefill
//     BM=16 Q tokens x BN=64 KV tokens, D=128, 4 Wave32 (128 threads)
//     Grid: (32 / 4 = 8, ceil(M / 16))
//     All 4 waves in a CTA share the same KV head (kvh = blockIdx.x >> 2)
//     and cooperatively load 64 K + 64 V Q8_0 heads (17,408 B) into LDS ONCE
//     per BN=64 tile, reusing them across all 16 Q tokens x 4 Q heads (64x).
// ----------------------------------------------------------------------------
__global__ void __launch_bounds__(128) gqa_attn_flash2_q8_prefill_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ Gate,
    const uint8_t* __restrict__ k_cache_q8,
    const uint8_t* __restrict__ v_cache_q8,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    int M,
    int start_pos,
    int kv_cap,
    const int32_t* __restrict__ d_pos_ptr) {
  constexpr int kBM = 16;
  constexpr int kBN = 64;
  constexpr int kHeadU32 = 34;  // 136 bytes / 4
  constexpr int kTileU32 = kBN * kHeadU32;  // 2176 uint32_t = 8,704 bytes
  constexpr float kScale = 0.08838834764831845f;  // 1 / sqrt(128)

  const int qh_group = blockIdx.x;  // 0..7 (each handles 4 Q heads)
  const int m_base = blockIdx.y * kBM;
  const int cur_m = (m_base + kBM <= M) ? kBM : (M - m_base);
  if (cur_m <= 0) return;

  const int tid = threadIdx.x;      // 0..127
  const int wave_id = tid >> 5;     // 0..3
  const int lane = tid & 31;        // 0..31
  const int grp = lane >> 3;        // 0..3 (which 32-elem Q8_0 sub-block)
  const int qh = qh_group * 4 + wave_id;
  const int kvh = qh >> 4;          // 0 or 1 (same for all 4 waves in CTA)

  const int base_pos = d_pos_ptr ? *d_pos_ptr : start_pos;
  int max_pos = base_pos + m_base + cur_m - 1;
  if (max_pos >= kv_cap) max_pos = kv_cap - 1;
  if (max_pos < 0) return;

  // 17,408 B LDS total (<= 65,536 B on gfx1101)
  __shared__ uint32_t s_K[kTileU32];
  __shared__ uint32_t s_V[kTileU32];

  float m_max[kBM];
  float l_sum[kBM];
  float o0[kBM], o1[kBM], o2[kBM], o3[kBM];
#pragma unroll
  for (int r = 0; r < kBM; ++r) {
    m_max[r] = -1e30f;
    l_sum[r] = 0.0f;
    o0[r] = 0.0f;
    o1[r] = 0.0f;
    o2[r] = 0.0f;
    o3[r] = 0.0f;
  }

  for (int k_base = 0; k_base <= max_pos; k_base += kBN) {
    const int tile_len = (k_base + kBN <= max_pos + 1) ? kBN : (max_pos - k_base + 1);

    // Cooperative load of tile_len K and V Q8_0 heads (136 B = 34 u32 each).
    // 2176 / 128 = 17 exact iterations with zero wasted threads on full tiles.
    const int tile_words = tile_len * kHeadU32;
    for (int idx = tid; idx < tile_words; idx += 128) {
      const int local_t = idx / kHeadU32;
      const int w = idx - local_t * kHeadU32;
      const int kp = k_base + local_t;
      const size_t head_off = (static_cast<size_t>(kp) * 2ULL + static_cast<size_t>(kvh)) * 136ULL;
      s_K[idx] = reinterpret_cast<const uint32_t*>(k_cache_q8 + head_off)[w];
      s_V[idx] = reinterpret_cast<const uint32_t*>(v_cache_q8 + head_off)[w];
    }
    __syncthreads();

    // Reuse s_K / s_V across all cur_m Q tokens for this wave's Q head.
    for (int r = 0; r < cur_m; ++r) {
      int q_pos = base_pos + m_base + r;
      if (q_pos >= kv_cap) q_pos = kv_cap - 1;
      const int t_max = (k_base + tile_len - 1 <= q_pos)
                            ? tile_len
                            : (q_pos - k_base + 1);
      if (t_max <= 0) continue;

      const size_t q_off = (static_cast<size_t>(m_base + r) * 32ULL + static_cast<size_t>(qh)) * 128ULL
                         + static_cast<size_t>(lane * 4);
      const float q0 = Q[q_off + 0] * kScale;
      const float q1 = Q[q_off + 1] * kScale;
      const float q2 = Q[q_off + 2] * kScale;
      const float q3 = Q[q_off + 3] * kScale;

      float rm = m_max[r];
      float rl = l_sum[r];
      float ro0 = o0[r], ro1 = o1[r], ro2 = o2[r], ro3 = o3[r];

      for (int t = 0; t < t_max; ++t) {
        const uint32_t* k_w = s_K + t * kHeadU32;
        const uint16_t* k_d = reinterpret_cast<const uint16_t*>(k_w);
        const float dk = __half2float(__ushort_as_half(k_d[grp]));
        const uint32_t k4 = k_w[2 + lane];
        const float k0 = static_cast<float>(static_cast<int8_t>(k4 & 0xFFU));
        const float k1 = static_cast<float>(static_cast<int8_t>((k4 >> 8) & 0xFFU));
        const float k2 = static_cast<float>(static_cast<int8_t>((k4 >> 16) & 0xFFU));
        const float k3 = static_cast<float>(static_cast<int8_t>((k4 >> 24) & 0xFFU));
        float dot = dk * (q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3);
        dot = warp_sum32(dot);

        const float new_max = fmaxf(rm, dot);
        const float alpha = expf(rm - new_max);
        const float p = expf(dot - new_max);
        rl = rl * alpha + p;
        ro0 *= alpha;
        ro1 *= alpha;
        ro2 *= alpha;
        ro3 *= alpha;
        rm = new_max;

        const uint32_t* v_w = s_V + t * kHeadU32;
        const uint16_t* v_d = reinterpret_cast<const uint16_t*>(v_w);
        const float p_dv = p * __half2float(__ushort_as_half(v_d[grp]));
        const uint32_t v4 = v_w[2 + lane];
        ro0 = fmaf(p_dv, static_cast<float>(static_cast<int8_t>(v4 & 0xFFU)), ro0);
        ro1 = fmaf(p_dv, static_cast<float>(static_cast<int8_t>((v4 >> 8) & 0xFFU)), ro1);
        ro2 = fmaf(p_dv, static_cast<float>(static_cast<int8_t>((v4 >> 16) & 0xFFU)), ro2);
        ro3 = fmaf(p_dv, static_cast<float>(static_cast<int8_t>((v4 >> 24) & 0xFFU)), ro3);
      }

      m_max[r] = rm;
      l_sum[r] = rl;
      o0[r] = ro0;
      o1[r] = ro1;
      o2[r] = ro2;
      o3[r] = ro3;
    }

    __syncthreads();
  }

  // Fused epilogue: normalize + sigmoid gate
  for (int r = 0; r < cur_m; ++r) {
    const float inv_l = (l_sum[r] > 0.0f) ? (1.0f / l_sum[r]) : 0.0f;
    const size_t q_off = (static_cast<size_t>(m_base + r) * 32ULL + static_cast<size_t>(qh)) * 128ULL
                       + static_cast<size_t>(lane * 4);
    const float vals[4] = {o0[r] * inv_l, o1[r] * inv_l, o2[r] * inv_l, o3[r] * inv_l};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float g = Gate[q_off + j];
      const float sig = 1.0f / (1.0f + expf(-g));
      const float y = vals[j] * sig;
      if (out_f32) out_f32[q_off + j] = y;
      if (out_f16) out_f16[q_off + j] = __half_as_ushort(__float2half(y));
    }
  }
}

// ----------------------------------------------------------------------------
// 9d. Split-K Decode for Long-Context (32K-256K) Global Q8_0 KV
//     S=4 splits -> 32 Q heads * 4 = 128 Wave32 blocks >= 60 CUs on RX 7800 XT
// ----------------------------------------------------------------------------
template <int kSplits = 4>
__global__ void __launch_bounds__(32) gqa_attn_q8_splitk_decode_kernel(
    const float* __restrict__ Q,
    const uint8_t* __restrict__ k_cache_q8,
    const uint8_t* __restrict__ v_cache_q8,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int start_pos,
    int kv_cap,
    const int32_t* __restrict__ d_pos_ptr) {
  const int qh = blockIdx.x;    // 0..31
  const int split = blockIdx.y; // 0..kSplits-1
  const int lane = threadIdx.x; // 0..31
  const int grp = lane >> 3;    // 0..3
  const int kvh = qh >> 4;      // 32Q / 2KV = 16:1

  int pos = d_pos_ptr ? *d_pos_ptr : start_pos;
  if (pos >= kv_cap) pos = kv_cap - 1;
  const int total_len = (pos >= 0) ? (pos + 1) : 0;
  const int chunk = (total_len + kSplits - 1) / kSplits;
  const int k_start = split * chunk;
  const int k_end = (k_start + chunk < total_len) ? (k_start + chunk) : total_len;

  const size_t ml_idx = static_cast<size_t>(split) * 32ULL + static_cast<size_t>(qh);
  const size_t po_off = ml_idx * 128ULL + static_cast<size_t>(lane * 4);

  if (k_start >= k_end) {
    if (lane == 0) {
      part_m[ml_idx] = -1e30f;
      part_l[ml_idx] = 0.0f;
    }
    part_o[po_off + 0] = 0.0f;
    part_o[po_off + 1] = 0.0f;
    part_o[po_off + 2] = 0.0f;
    part_o[po_off + 3] = 0.0f;
    return;
  }

  const size_t q_off = static_cast<size_t>(qh) * 128ULL + static_cast<size_t>(lane * 4);
  constexpr float kScale = 0.08838834764831845f;
  const float q0 = Q[q_off + 0] * kScale;
  const float q1 = Q[q_off + 1] * kScale;
  const float q2 = Q[q_off + 2] * kScale;
  const float q3 = Q[q_off + 3] * kScale;

  float m_max = -1e30f;
  float l_sum = 0.0f;
  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

  for (int kp = k_start; kp < k_end; ++kp) {
    const size_t head_off = (static_cast<size_t>(kp) * 2ULL + static_cast<size_t>(kvh)) * 136ULL;
    const uint8_t* k_ptr = k_cache_q8 + head_off;
    const float dk = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(k_ptr)[grp]));
    const uint32_t k4 = reinterpret_cast<const uint32_t*>(k_ptr + 8)[lane];
    const float k0 = static_cast<float>(static_cast<int8_t>(k4 & 0xFFU));
    const float k1 = static_cast<float>(static_cast<int8_t>((k4 >> 8) & 0xFFU));
    const float k2 = static_cast<float>(static_cast<int8_t>((k4 >> 16) & 0xFFU));
    const float k3 = static_cast<float>(static_cast<int8_t>((k4 >> 24) & 0xFFU));
    float dot = dk * (q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3);
    dot = warp_sum32(dot);

    if (!isfinite(dot)) continue;
    const float new_max = fmaxf(m_max, dot);
    const float d_old = m_max - new_max;
    const float d_cur = dot - new_max;
    const float alpha = (isfinite(d_old) && d_old > -88.0f) ? expf(d_old) : 0.0f;
    const float p = (isfinite(d_cur) && d_cur > -88.0f) ? expf(d_cur) : 0.0f;
    l_sum = l_sum * alpha + p;
    o0 *= alpha;
    o1 *= alpha;
    o2 *= alpha;
    o3 *= alpha;
    m_max = new_max;

    const uint8_t* v_ptr = v_cache_q8 + head_off;
    const float p_dv = p * __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(v_ptr)[grp]));
    const uint32_t v4 = reinterpret_cast<const uint32_t*>(v_ptr + 8)[lane];
    o0 = fmaf(p_dv, static_cast<float>(static_cast<int8_t>(v4 & 0xFFU)), o0);
    o1 = fmaf(p_dv, static_cast<float>(static_cast<int8_t>((v4 >> 8) & 0xFFU)), o1);
    o2 = fmaf(p_dv, static_cast<float>(static_cast<int8_t>((v4 >> 16) & 0xFFU)), o2);
    o3 = fmaf(p_dv, static_cast<float>(static_cast<int8_t>((v4 >> 24) & 0xFFU)), o3);
  }

  if (lane == 0) {
    part_m[ml_idx] = m_max;
    part_l[ml_idx] = l_sum;
  }
  part_o[po_off + 0] = o0;
  part_o[po_off + 1] = o1;
  part_o[po_off + 2] = o2;
  part_o[po_off + 3] = o3;
}

template <int kSplits = 4>
__global__ void __launch_bounds__(32) gqa_attn_q8_splitk_reduce_kernel(
    const float* __restrict__ Gate,
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const float* __restrict__ part_o,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16) {
  const int qh = blockIdx.x;    // 0..31
  const int lane = threadIdx.x; // 0..31

  float global_max = -1e30f;
#pragma unroll
  for (int s = 0; s < kSplits; ++s) {
    const size_t ml_idx = static_cast<size_t>(s) * 32ULL + static_cast<size_t>(qh);
    if (part_l[ml_idx] > 0.0f) {
      global_max = fmaxf(global_max, part_m[ml_idx]);
    }
  }

  float global_l = 0.0f;
  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
#pragma unroll
  for (int s = 0; s < kSplits; ++s) {
    const size_t ml_idx = static_cast<size_t>(s) * 32ULL + static_cast<size_t>(qh);
    const float l = part_l[ml_idx];
    if (l <= 0.0f) continue;
    const float w = expf(part_m[ml_idx] - global_max);
    global_l += l * w;
    const size_t po_off = ml_idx * 128ULL + static_cast<size_t>(lane * 4);
    o0 = fmaf(part_o[po_off + 0], w, o0);
    o1 = fmaf(part_o[po_off + 1], w, o1);
    o2 = fmaf(part_o[po_off + 2], w, o2);
    o3 = fmaf(part_o[po_off + 3], w, o3);
  }

  const float inv_l = (global_l > 0.0f) ? (1.0f / global_l) : 0.0f;
  const size_t q_off = static_cast<size_t>(qh) * 128ULL + static_cast<size_t>(lane * 4);
  const float vals[4] = {o0 * inv_l, o1 * inv_l, o2 * inv_l, o3 * inv_l};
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
// 9e. 16-Node Zero-Entropy Tree Verification Kernels (gfx1101 Wave32, 0 B LDS)
// ============================================================================

// Device helper: Q8_0 quantize & store 128 elements using 1 Wave32 (4 elems/lane, 0 B LDS)
// Layout per (slot, kv_head): [0..7] uint16_t d_f16[4] | [8..135] int8_t qs[128]
__device__ __forceinline__ void quantize_store_head128_q8_w32(
    float x0, float x1, float x2, float x3, int lane, uint8_t* dst) {
  const int grp = lane >> 3;  // 0..3 (8 lanes = 32 contiguous elements)
  float amax = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
#pragma unroll
  for (int o = 4; o >= 1; o >>= 1) {
    amax = fmaxf(amax, __shfl_xor(amax, o, 8));
  }
  const float d = amax * (1.0f / 127.0f);
  const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
  if ((lane & 7) == 0) {
    reinterpret_cast<uint16_t*>(dst)[grp] = __half_as_ushort(__float2half(d));
  }
  const uint32_t q0 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(fminf(fmaxf(x0 * inv_d, -127.0f), 127.0f))));
  const uint32_t q1 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(fminf(fmaxf(x1 * inv_d, -127.0f), 127.0f))));
  const uint32_t q2 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(fminf(fmaxf(x2 * inv_d, -127.0f), 127.0f))));
  const uint32_t q3 = static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(fminf(fmaxf(x3 * inv_d, -127.0f), 127.0f))));
  reinterpret_cast<uint32_t*>(dst + 8)[lane] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
}

// Grid: (n_q_heads + n_kv_heads, M), Block: 32 threads (1 Wave32, 2 RoPE pairs/lane, 0 B LDS)
__global__ void __launch_bounds__(64) qknorm_rope_tree_batched_kernel(
    float* __restrict__ Q,
    float* __restrict__ K,
    const float* __restrict__ V,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    uint16_t* __restrict__ k_tree_cache,
    uint16_t* __restrict__ v_tree_cache,
    const int32_t* __restrict__ d_tree_depth,
    int base_pos_arg,
    int n_q_heads,
    int n_kv_heads,
    int tree_kv_base,
    int apply_rope,
    int is_neox,
    float rope_theta,
    float eps,
    const int32_t* __restrict__ d_pos_ptr) {
  const int h_idx = blockIdx.x;
  const int m = blockIdx.y;
  const int pair = threadIdx.x;  // 0..63
  const int base_pos = d_pos_ptr ? *d_pos_ptr : base_pos_arg;
  const int pos = base_pos + d_tree_depth[m];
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
  __shared__ float s_ss[2];
  float ss = warp_sum32(x0 * x0 + x1 * x1);
  if ((pair & 31) == 0) s_ss[pair >> 5] = ss;
  __syncthreads();
  const float inv = rsqrtf((s_ss[0] + s_ss[1]) * (1.0f / 128.0f) + eps);
  x0 *= inv * (nw ? nw[i0] : 1.0f);
  x1 *= inv * (nw ? nw[i1] : 1.0f);
  if (apply_rope) {
    const float freq = exp2f(-log2f(rope_theta) * (2.0f * static_cast<float>(pair) / 128.0f));
    const float ang = static_cast<float>(pos) * freq;
    float sn, cs;
    sincosf(ang, &sn, &cs);
    const float r0 = x0 * cs - x1 * sn;
    const float r1 = x0 * sn + x1 * cs;
    x0 = r0;
    x1 = r1;
  }
  vec[i0] = x0;
  vec[i1] = x1;
  if (!is_q && k_tree_cache != nullptr && v_tree_cache != nullptr) {
    const int slot = tree_kv_base + m;
    const size_t base = (static_cast<size_t>(slot) * n_kv_heads + hd) * 128ULL;
    k_tree_cache[base + i0] = __half_as_ushort(__float2half(x0));
    k_tree_cache[base + i1] = __half_as_ushort(__float2half(x1));
    const float* v_vec = V + (static_cast<size_t>(m) * n_kv_heads + hd) * 128ULL;
    v_tree_cache[base + i0] = __half_as_ushort(__float2half(v_vec[i0]));
    v_tree_cache[base + i1] = __half_as_ushort(__float2half(v_vec[i1]));
  }
}

// Companion Q8_0 Global 256K QK-Norm + Tree Scratch Store (no RoPE, 1 Wave32, 0 B LDS)
// Grid: (n_q_heads + n_kv_heads, M), Block: 32 threads
__global__ void __launch_bounds__(32) qknorm_tree_kvstore_q8_batched_kernel(
    float* __restrict__ Q,
    float* __restrict__ K,
    const float* __restrict__ V,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    uint8_t* __restrict__ k_tree_cache_q8,
    uint8_t* __restrict__ v_tree_cache_q8,
    int n_q_heads,
    int n_kv_heads,
    int tree_kv_base,
    float eps) {
  const int h_idx = blockIdx.x;
  const int m = blockIdx.y;
  const int lane = threadIdx.x;  // 0..31 (4 contiguous elems/lane)
  const bool is_q = (h_idx < n_q_heads);
  const int hd = is_q ? h_idx : (h_idx - n_q_heads);

  float* vec = is_q
                   ? (Q + (static_cast<size_t>(m) * n_q_heads + hd) * 128ULL)
                   : (K + (static_cast<size_t>(m) * n_kv_heads + hd) * 128ULL);
  const float* nw = is_q ? q_norm : k_norm;
  const int off = lane * 4;

  float x0 = vec[off + 0];
  float x1 = vec[off + 1];
  float x2 = vec[off + 2];
  float x3 = vec[off + 3];

  float ss = warp_sum32(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3);
  const float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);
  x0 *= inv * (nw ? nw[off + 0] : 1.0f);
  x1 *= inv * (nw ? nw[off + 1] : 1.0f);
  x2 *= inv * (nw ? nw[off + 2] : 1.0f);
  x3 *= inv * (nw ? nw[off + 3] : 1.0f);

  vec[off + 0] = x0;
  vec[off + 1] = x1;
  vec[off + 2] = x2;
  vec[off + 3] = x3;

  if (!is_q && k_tree_cache_q8 != nullptr && v_tree_cache_q8 != nullptr) {
    const int slot = tree_kv_base + m;
    const size_t head_off = (static_cast<size_t>(slot) * n_kv_heads + hd) * 136ULL;
    quantize_store_head128_q8_w32(x0, x1, x2, x3, lane, k_tree_cache_q8 + head_off);
    const float* v_vec = V + (static_cast<size_t>(m) * n_kv_heads + hd) * 128ULL;
    quantize_store_head128_q8_w32(
        v_vec[off + 0], v_vec[off + 1], v_vec[off + 2], v_vec[off + 3],
        lane, v_tree_cache_q8 + head_off);
  }
}

// FP16 SWA Tree-Masked GQA-16 Attention + Sigmoid Gate (M <= 16)
// Grid: (32, M), Block: 32 threads (1 Wave32 per (head, tree_node), 4 dims/lane, 0 B LDS)
__global__ void __launch_bounds__(32) gqa_attn_tree_gated_batched_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ Gate,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    const uint16_t* __restrict__ k_tree_cache,
    const uint16_t* __restrict__ v_tree_cache,
    const int32_t* __restrict__ d_tree_depth,
    const uint16_t* __restrict__ d_tree_masks,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    int M,
    int base_pos_arg,
    int is_swa,
    int swa_window,
    int kv_cap,
    int tree_kv_base,
    const int32_t* __restrict__ d_pos_ptr) {
  const int qh = blockIdx.x;    // 0..31
  const int m = blockIdx.y;     // 0..M-1
  const int lane = threadIdx.x; // 0..31
  const int kvh = qh >> 4;      // 32Q / 2KV = 16:1

  const int base_pos = d_pos_ptr ? *d_pos_ptr : base_pos_arg;
  const int q_pos = base_pos + d_tree_depth[m];
  const int k_start = (is_swa && q_pos >= swa_window) ? (q_pos - swa_window + 1) : 0;

  const size_t q_off = (static_cast<size_t>(m) * 32 + qh) * 128ULL + lane * 4;
  const float scale = 0.08838834764831845f;  // 1 / sqrt(128)
  const float q0 = Q[q_off + 0] * scale;
  const float q1 = Q[q_off + 1] * scale;
  const float q2 = Q[q_off + 2] * scale;
  const float q3 = Q[q_off + 3] * scale;

  float m_max = -1e30f;
  float l_sum = 0.0f;
  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

  // Phase 1: Unmasked prefix KV [k_start .. base_pos - 1]
  for (int kp = k_start; kp < base_pos; ++kp) {
    const int slot = is_swa ? (kp % kv_cap) : kp;
    const size_t kv_off = (static_cast<size_t>(slot) * 2 + kvh) * 128ULL + lane * 4;
    const uint2 k4 = *reinterpret_cast<const uint2*>(k_cache + kv_off);
    const __half2 kh0 = *reinterpret_cast<const __half2*>(&k4.x);
    const __half2 kh1 = *reinterpret_cast<const __half2*>(&k4.y);
    float dot = q0 * __half2float(__low2half(kh0)) + q1 * __half2float(__high2half(kh0)) +
                q2 * __half2float(__low2half(kh1)) + q3 * __half2float(__high2half(kh1));
    dot = warp_sum32(dot);

    if (!isfinite(dot)) continue;
    const float new_max = fmaxf(m_max, dot);
    const float d_old = m_max - new_max;
    const float d_cur = dot - new_max;
    const float alpha = (isfinite(d_old) && d_old > -88.0f) ? expf(d_old) : 0.0f;
    const float p = (isfinite(d_cur) && d_cur > -88.0f) ? expf(d_cur) : 0.0f;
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

  // Phase 2: Masked tree nodes [0 .. M - 1]
  const uint16_t mask = d_tree_masks[m];
  for (int c = 0; c < M; ++c) {
    if (!((mask >> c) & 1U)) continue;
    const int slot = tree_kv_base + c;
    const size_t kv_off = (static_cast<size_t>(slot) * 2 + kvh) * 128ULL + lane * 4;
    const uint2 k4 = *reinterpret_cast<const uint2*>(k_tree_cache + kv_off);
    const __half2 kh0 = *reinterpret_cast<const __half2*>(&k4.x);
    const __half2 kh1 = *reinterpret_cast<const __half2*>(&k4.y);
    float dot = q0 * __half2float(__low2half(kh0)) + q1 * __half2float(__high2half(kh0)) +
                q2 * __half2float(__low2half(kh1)) + q3 * __half2float(__high2half(kh1));
    dot = warp_sum32(dot);

    if (!isfinite(dot)) continue;
    const float new_max = fmaxf(m_max, dot);
    const float d_old = m_max - new_max;
    const float d_cur = dot - new_max;
    const float alpha = (isfinite(d_old) && d_old > -88.0f) ? expf(d_old) : 0.0f;
    const float p = (isfinite(d_cur) && d_cur > -88.0f) ? expf(d_cur) : 0.0f;
    l_sum = l_sum * alpha + p;
    o0 *= alpha; o1 *= alpha; o2 *= alpha; o3 *= alpha;
    m_max = new_max;

    const uint2 v4 = *reinterpret_cast<const uint2*>(v_tree_cache + kv_off);
    const __half2 vh0 = *reinterpret_cast<const __half2*>(&v4.x);
    const __half2 vh1 = *reinterpret_cast<const __half2*>(&v4.y);
    o0 = fmaf(p, __half2float(__low2half(vh0)), o0);
    o1 = fmaf(p, __half2float(__high2half(vh0)), o1);
    o2 = fmaf(p, __half2float(__low2half(vh1)), o2);
    o3 = fmaf(p, __half2float(__high2half(vh1)), o3);
  }

  const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
  const float vals[4] = {o0 * inv_l, o1 * inv_l, o2 * inv_l, o3 * inv_l};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float g = Gate[q_off + j];
    const float sig = 1.0f / (1.0f + expf(-g));
    const float y = vals[j] * sig;
    if (out_f32) out_f32[q_off + j] = y;
    if (out_f16) out_f16[q_off + j] = __half_as_ushort(__float2half(y));
  }
}

// Q8_0 Global 256K Tree-Masked GQA-16 Attention + Sigmoid Gate (M <= 16)
// Grid: (32, M), Block: 32 threads (1 Wave32 per (head, tree_node), 4 dims/lane, 0 B LDS)
__global__ void __launch_bounds__(32) gqa_attn_tree_gated_q8_batched_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ Gate,
    const uint8_t* __restrict__ k_cache_q8,
    const uint8_t* __restrict__ v_cache_q8,
    const uint8_t* __restrict__ k_tree_q8,
    const uint8_t* __restrict__ v_tree_q8,
    const uint16_t* __restrict__ d_tree_masks,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    int M,
    int base_pos_arg,
    int kv_cap,
    int tree_kv_base,
    const int32_t* __restrict__ d_pos_ptr) {
  const int qh = blockIdx.x;    // 0..31
  const int m = blockIdx.y;     // 0..M-1
  const int lane = threadIdx.x; // 0..31
  const int grp = lane >> 3;    // 0..3 (which 32-elem Q8_0 sub-block)
  const int kvh = qh >> 4;      // 32Q / 2KV = 16:1

  int base_pos = d_pos_ptr ? *d_pos_ptr : base_pos_arg;
  if (base_pos > kv_cap) base_pos = kv_cap;

  const size_t q_off = (static_cast<size_t>(m) * 32 + qh) * 128ULL + lane * 4;
  const float scale = 0.08838834764831845f;  // 1 / sqrt(128)
  const float q0 = Q[q_off + 0] * scale;
  const float q1 = Q[q_off + 1] * scale;
  const float q2 = Q[q_off + 2] * scale;
  const float q3 = Q[q_off + 3] * scale;

  float m_max = -1e30f;
  float l_sum = 0.0f;
  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

  // Phase 1: Unmasked prefix KV [0 .. base_pos - 1]
  for (int kp = 0; kp < base_pos; ++kp) {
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

    if (!isfinite(dot)) continue;
    const float new_max = fmaxf(m_max, dot);
    const float d_old = m_max - new_max;
    const float d_cur = dot - new_max;
    const float alpha = (isfinite(d_old) && d_old > -88.0f) ? expf(d_old) : 0.0f;
    const float p = (isfinite(d_cur) && d_cur > -88.0f) ? expf(d_cur) : 0.0f;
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

  // Phase 2: Masked tree nodes [0 .. M - 1]
  const uint16_t mask = d_tree_masks[m];
  for (int c = 0; c < M; ++c) {
    if (!((mask >> c) & 1U)) continue;
    const int slot = tree_kv_base + c;
    const size_t head_off = (static_cast<size_t>(slot) * 2 + kvh) * 136ULL;
    const uint8_t* k_ptr = k_tree_q8 + head_off;
    const float dk = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(k_ptr)[grp]));
    const uint32_t k4 = reinterpret_cast<const uint32_t*>(k_ptr + 8)[lane];
    const float k0 = static_cast<float>(static_cast<int8_t>(k4 & 0xFFU));
    const float k1 = static_cast<float>(static_cast<int8_t>((k4 >> 8) & 0xFFU));
    const float k2 = static_cast<float>(static_cast<int8_t>((k4 >> 16) & 0xFFU));
    const float k3 = static_cast<float>(static_cast<int8_t>((k4 >> 24) & 0xFFU));
    float dot = dk * (q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3);
    dot = warp_sum32(dot);

    if (!isfinite(dot)) continue;
    const float new_max = fmaxf(m_max, dot);
    const float d_old = m_max - new_max;
    const float d_cur = dot - new_max;
    const float alpha = (isfinite(d_old) && d_old > -88.0f) ? expf(d_old) : 0.0f;
    const float p = (isfinite(d_cur) && d_cur > -88.0f) ? expf(d_cur) : 0.0f;
    l_sum = l_sum * alpha + p;
    o0 *= alpha; o1 *= alpha; o2 *= alpha; o3 *= alpha;
    m_max = new_max;

    const uint8_t* v_ptr = v_tree_q8 + head_off;
    const float p_dv = p * __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(v_ptr)[grp]));
    const uint32_t v4 = reinterpret_cast<const uint32_t*>(v_ptr + 8)[lane];
    o0 = fmaf(p_dv, static_cast<float>(static_cast<int8_t>(v4 & 0xFFU)), o0);
    o1 = fmaf(p_dv, static_cast<float>(static_cast<int8_t>((v4 >> 8) & 0xFFU)), o1);
    o2 = fmaf(p_dv, static_cast<float>(static_cast<int8_t>((v4 >> 16) & 0xFFU)), o2);
    o3 = fmaf(p_dv, static_cast<float>(static_cast<int8_t>((v4 >> 24) & 0xFFU)), o3);
  }

  const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
  const float vals[4] = {o0 * inv_l, o1 * inv_l, o2 * inv_l, o3 * inv_l};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float g = Gate[q_off + j];
    const float sig = 1.0f / (1.0f + expf(-g));
    const float y = vals[j] * sig;
    if (out_f32) out_f32[q_off + j] = y;
    if (out_f16) out_f16[q_off + j] = __half_as_ushort(__float2half(y));
  }
}

// FP16 SWA KV Compaction: copy accepted tree nodes [d_accepted_nodes[0..L-1]] -> [base_pos..base_pos+L-1]
// Grid: (n_kv_heads, L_max), Block: 32 threads (1 Wave32, 4 FP16 = uint2 per lane, 0 B LDS)
__global__ void __launch_bounds__(32) tree_kv_compact_accepted_kernel(
    uint16_t* __restrict__ k_cache,
    uint16_t* __restrict__ v_cache,
    const uint16_t* __restrict__ k_tree_cache,
    const uint16_t* __restrict__ v_tree_cache,
    const int32_t* __restrict__ d_accepted_nodes,
    int accepted_len_arg,
    int base_pos_arg,
    int n_kv_heads,
    int is_swa,
    int kv_cap,
    int tree_kv_base,
    const int32_t* __restrict__ d_pos_ptr,
    const int32_t* __restrict__ d_accepted_len) {
  const int i = blockIdx.y;
  const int L = d_accepted_len ? *d_accepted_len : accepted_len_arg;
  if (i >= L) return;

  const int hd = blockIdx.x;
  const int lane = threadIdx.x;  // 0..31 (4 FP16 / lane = 128 FP16 = 256 B)
  const int base_pos = d_pos_ptr ? *d_pos_ptr : base_pos_arg;
  const int src_slot = tree_kv_base + d_accepted_nodes[i];
  const int dst_pos = base_pos + i;
  const int dst_slot = is_swa ? (dst_pos % kv_cap) : dst_pos;
  if (!is_swa && dst_slot >= kv_cap) return;

  const size_t src_off = (static_cast<size_t>(src_slot) * n_kv_heads + hd) * 128ULL + lane * 4;
  const size_t dst_off = (static_cast<size_t>(dst_slot) * n_kv_heads + hd) * 128ULL + lane * 4;
  *reinterpret_cast<uint2*>(k_cache + dst_off) = *reinterpret_cast<const uint2*>(k_tree_cache + src_off);
  *reinterpret_cast<uint2*>(v_cache + dst_off) = *reinterpret_cast<const uint2*>(v_tree_cache + src_off);
}

// Q8_0 Global 256K KV Compaction: 136 B/head = 17 x uint2 (8-byte aligned!)
// Grid: (n_kv_heads, L_max), Block: 32 threads (1 Wave32, lanes 0..16 copy uint2, 0 B LDS)
__global__ void __launch_bounds__(32) tree_kv_compact_accepted_q8_kernel(
    uint8_t* __restrict__ k_cache_q8,
    uint8_t* __restrict__ v_cache_q8,
    const uint8_t* __restrict__ k_tree_q8,
    const uint8_t* __restrict__ v_tree_q8,
    const int32_t* __restrict__ d_accepted_nodes,
    int accepted_len_arg,
    int base_pos_arg,
    int n_kv_heads,
    int kv_cap,
    int tree_kv_base,
    const int32_t* __restrict__ d_pos_ptr,
    const int32_t* __restrict__ d_accepted_len) {
  const int i = blockIdx.y;
  const int L = d_accepted_len ? *d_accepted_len : accepted_len_arg;
  if (i >= L) return;

  const int base_pos = d_pos_ptr ? *d_pos_ptr : base_pos_arg;
  const int dst_slot = base_pos + i;
  if (dst_slot >= kv_cap) return;

  const int hd = blockIdx.x;
  const int lane = threadIdx.x;  // 0..31; 17 x 8 B = 136 B
  if (lane < 17) {
    const int src_slot = tree_kv_base + d_accepted_nodes[i];
    const size_t src_off = (static_cast<size_t>(src_slot) * n_kv_heads + hd) * 136ULL;
    const size_t dst_off = (static_cast<size_t>(dst_slot) * n_kv_heads + hd) * 136ULL;
    reinterpret_cast<uint2*>(k_cache_q8 + dst_off)[lane] =
        reinterpret_cast<const uint2*>(k_tree_q8 + src_off)[lane];
    reinterpret_cast<uint2*>(v_cache_q8 + dst_off)[lane] =
        reinterpret_cast<const uint2*>(v_tree_q8 + src_off)[lane];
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
  if ((in_dim & 3) == 0) {
    for (int i = tid * 4; i < in_dim; i += blockDim.x * 4) {
      const float4 av = *reinterpret_cast<const float4*>(a_row + i);
      for (int m = 0; m < cur_m; ++m) {
        const float4 xv = *reinterpret_cast<const float4*>(X + static_cast<size_t>(m_base + m) * in_dim + i);
        acc[m] = fmaf(av.x, xv.x, fmaf(av.y, xv.y, fmaf(av.z, xv.z, fmaf(av.w, xv.w, acc[m]))));
      }
    }
  } else {
    for (int i = tid; i < in_dim; i += blockDim.x) {
      const float av = a_row[i];
      for (int m = 0; m < cur_m; ++m) {
        acc[m] = fmaf(av, X[static_cast<size_t>(m_base + m) * in_dim + i], acc[m]);
      }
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
  if ((in_dim & 7) == 0) {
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
  } else {
    for (int i = tid; i < in_dim; i += blockDim.x) {
      const float av = __half2float(__ushort_as_half(a_row[i]));
      for (int m = 0; m < cur_m; ++m) {
        acc[m] = fmaf(av, X[static_cast<size_t>(m_base + m) * in_dim + i], acc[m]);
      }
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
  if (tid == 0) out_ids[m] = (s_i[0] >= 0) ? s_i[0] : 0;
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
  constexpr float kLog2E = 1.44269504088896340736f;
  const int k_start = (ctx_len > swa_window) ? (ctx_len - swa_window) : 0;
  int slot = (kv_cap > 0) ? (k_start % kv_cap) : 0;
  for (int kp = k_start; kp < ctx_len; ++kp) {
    const size_t kv_off = (static_cast<size_t>(slot) * 8 + kvh) * 128ULL + lane * 4;
    const uint2 k4 = *reinterpret_cast<const uint2*>(k_ring + kv_off);
    const __half2 kh0 = *reinterpret_cast<const __half2*>(&k4.x);
    const __half2 kh1 = *reinterpret_cast<const __half2*>(&k4.y);
    float dot = q0 * __half2float(__low2half(kh0)) + q1 * __half2float(__high2half(kh0)) +
                q2 * __half2float(__low2half(kh1)) + q3 * __half2float(__high2half(kh1));
    dot = warp_sum32(dot);

    if (!isfinite(dot)) continue;
    const float new_max = fmaxf(m_max, dot);
    const float d_old = m_max - new_max;
    const float d_cur = dot - new_max;
    const float alpha = (isfinite(d_old) && d_old > -88.0f) ? exp2f(d_old * kLog2E) : 0.0f;
    const float p = (isfinite(d_cur) && d_cur > -88.0f) ? exp2f(d_cur * kLog2E) : 0.0f;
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
    if (++slot == kv_cap) slot = 0;
  }

  // 2. Attend non-causally over ALL M block positions (0..M-1)
  for (int mb = 0; mb < M; ++mb) {
    const size_t bk_off = (static_cast<size_t>(mb) * 8 + kvh) * 128ULL + lane * 4;
    float dot = q0 * K_blk[bk_off + 0] + q1 * K_blk[bk_off + 1] +
                q2 * K_blk[bk_off + 2] + q3 * K_blk[bk_off + 3];
    dot = warp_sum32(dot);

    if (!isfinite(dot)) continue;
    const float new_max = fmaxf(m_max, dot);
    const float d_old = m_max - new_max;
    const float d_cur = dot - new_max;
    const float alpha = (isfinite(d_old) && d_old > -88.0f) ? expf(d_old) : 0.0f;
    const float p = (isfinite(d_cur) && d_cur > -88.0f) ? expf(d_cur) : 0.0f;
    l_sum = l_sum * alpha + p;
    o0 *= alpha; o1 *= alpha; o2 *= alpha; o3 *= alpha;
    m_max = new_max;

    o0 = fmaf(p, V_blk[bk_off + 0], o0);
    o1 = fmaf(p, V_blk[bk_off + 1], o1);
    o2 = fmaf(p, V_blk[bk_off + 2], o2);
    o3 = fmaf(p, V_blk[bk_off + 3], o3);
  }

  const float inv_l = (l_sum > 0.0f && isfinite(l_sum)) ? (1.0f / l_sum) : 0.0f;
  out_f16[q_off + 0] = __half_as_ushort(__float2half(o0 * inv_l));
  out_f16[q_off + 1] = __half_as_ushort(__float2half(o1 * inv_l));
  out_f16[q_off + 2] = __half_as_ushort(__float2half(o2 * inv_l));
  out_f16[q_off + 3] = __half_as_ushort(__float2half(o3 * inv_l));
}

// ============================================================================
// 12. Exact Top-16 Per Slot + BF16 Candidate Selector Markov Walk
// ============================================================================
static constexpr int kTopKParts = 64;
static constexpr int kTopKChunkMax = 4096;  // supports V <= 64 * 4096 = 262,144

__device__ __forceinline__ bool df2_better(float va, int32_t ia, float vb, int32_t ib) {
  return (va > vb) || (va == vb && ia < ib);
}

// Pass 1: per-row 64-way partial Top-16 with register-resident logits (no reg_i[])
// and double-buffered 8-wave reduction slots (128 B LDS, 16 barriers total).
template <int kPerThread>
__global__ void __launch_bounds__(256) df2_topk16_part_kernel(
    const float* __restrict__ logits,
    int V,
    float* __restrict__ part_val,
    int32_t* __restrict__ part_idx) {
  const int slot = blockIdx.x;
  const int blk = blockIdx.y;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const float* row = logits + static_cast<size_t>(slot) * V;

  const int chunk = (V + kTopKParts - 1) / kTopKParts;
  const int beg = blk * chunk;
  const int end = (beg + chunk < V) ? (beg + chunk) : V;

  // Double-buffered 8-wave winner slots: 2 * 8 * (4 + 4) = 128 B LDS (16-byte aligned).
  __shared__ __align__(16) float s_wv[2][8];
  __shared__ __align__(16) int32_t s_wi[2][8];

  float rv[kPerThread];
  float tbv = -INFINITY;
  int32_t tbi = 0x7fffffff;
#pragma unroll
  for (int j = 0; j < kPerThread; ++j) {
    const int i = tid + j * 256;
    const float x = (i < chunk && (beg + i) < end) ? row[beg + i] : -INFINITY;
    rv[j] = x;
    if (df2_better(x, i, tbv, tbi)) {
      tbv = x;
      tbi = i;
    }
  }

  for (int k = 0; k < 16; ++k) {
    float bv = tbv;
    int32_t bi = tbi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor(bv, o, 32);
      const int32_t oi = __shfl_xor(bi, o, 32);
      if (df2_better(ov, oi, bv, bi)) {
        bv = ov;
        bi = oi;
      }
    }

    const int buf = k & 1;
    if (lane == 0) {
      s_wv[buf][wave] = bv;
      s_wi[buf][wave] = bi;
    }
    __syncthreads();  // Single barrier per k (double-buffer protects next step's write)

    float v = s_wv[buf][0];
    int32_t ix = s_wi[buf][0];
#pragma unroll
    for (int w = 1; w < 8; ++w) {
      const float cand_v = s_wv[buf][w];
      const int32_t cand_i = s_wi[buf][w];
      if (df2_better(cand_v, cand_i, v, ix)) {
        v = cand_v;
        ix = cand_i;
      }
    }

    if (tid == 0) {
      const size_t out_off = (static_cast<size_t>(slot) * kTopKParts + blk) * 16ULL + k;
      part_val[out_off] = v;
      part_idx[out_off] = (v == -INFINITY) ? -1 : (beg + ix);
    }

    if (k + 1 < 16 && v != -INFINITY && (ix & 255) == tid) {
      rv[ix >> 8] = -INFINITY;
      tbv = -INFINITY;
      tbi = 0x7fffffff;
#pragma unroll
      for (int j = 0; j < kPerThread; ++j) {
        const float x = rv[j];
        const int i = tid + j * 256;
        if (df2_better(x, i, tbv, tbi)) {
          tbv = x;
          tbi = i;
        }
      }
    }
  }
}

// Pass 2: merge 64 * 16 = 1024 candidates per slot (4 per thread in registers)
// using double-buffered 8-wave reduction slots (192 B LDS, 16 barriers total).
__global__ void __launch_bounds__(256) df2_topk16_merge_kernel(
    const float* __restrict__ part_val,
    const int32_t* __restrict__ part_idx,
    float* __restrict__ top16_val,
    int32_t* __restrict__ top16_idx) {
  const int slot = blockIdx.x;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const size_t base = static_cast<size_t>(slot) * kTopKParts * 16ULL;

  // Double-buffered 8-wave winner slots: 2 * 8 * (4 + 4 + 4) = 192 B LDS (16-byte aligned).
  __shared__ __align__(16) float s_wv[2][8];
  __shared__ __align__(16) int32_t s_wi[2][8];
  __shared__ __align__(16) int32_t s_wp[2][8];

  float rv[4];
  int32_t ri[4];
  float tbv = -INFINITY;
  int32_t tbi = 0x7fffffff;
  int32_t tbp = -1;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int idx = tid + j * 256;
    const float x = part_val[base + idx];
    const int32_t ix = part_idx[base + idx];
    rv[j] = x;
    ri[j] = ix;
    if (ix >= 0 && df2_better(x, ix, tbv, tbi)) {
      tbv = x;
      tbi = ix;
      tbp = idx;
    }
  }

  for (int k = 0; k < 16; ++k) {
    float bv = tbv;
    int32_t bi = tbi;
    int32_t bp = tbp;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor(bv, o, 32);
      const int32_t oi = __shfl_xor(bi, o, 32);
      const int32_t op = __shfl_xor(bp, o, 32);
      if (df2_better(ov, oi, bv, bi)) {
        bv = ov;
        bi = oi;
        bp = op;
      }
    }

    const int buf = k & 1;
    if (lane == 0) {
      s_wv[buf][wave] = bv;
      s_wi[buf][wave] = bi;
      s_wp[buf][wave] = bp;
    }
    __syncthreads();  // Single barrier per k (double-buffer protects next step's write)

    float v = s_wv[buf][0];
    int32_t ix = s_wi[buf][0];
    int32_t p = s_wp[buf][0];
#pragma unroll
    for (int w = 1; w < 8; ++w) {
      const float cand_v = s_wv[buf][w];
      const int32_t cand_i = s_wi[buf][w];
      const int32_t cand_p = s_wp[buf][w];
      if (df2_better(cand_v, cand_i, v, ix)) {
        v = cand_v;
        ix = cand_i;
        p = cand_p;
      }
    }

    if (tid == 0) {
      top16_val[slot * 16 + k] = v;
      top16_idx[slot * 16 + k] = (p >= 0) ? ix : -1;
    }

    if (k + 1 < 16 && p >= 0 && (p & 255) == tid) {
      ri[p >> 8] = -1;
      tbv = -INFINITY;
      tbi = 0x7fffffff;
      tbp = -1;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int32_t ix2 = ri[j];
        if (ix2 >= 0 && df2_better(rv[j], ix2, tbv, tbi)) {
          tbv = rv[j];
          tbi = ix2;
          tbp = tid + j * 256;
        }
      }
    }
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
      if (cand < 0) {
        if (lane == 0) s_scores[k] = -INFINITY;
        continue;
      }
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
  const int n_groups = (N + 15) / 16;
  const int nb = K >> 8;
  dim3 grid(n_groups, nb);
  repack_iq3xxs_tile16_soa_kernel<<<grid, 16, 0, stream>>>(d_src_iq3xxs, d_dst_repack16, N, nb);
}

void launch_repack_q4k_tile16_soa(
    const uint8_t* d_src_q4k, uint8_t* d_dst_repack16, int N, int K, hipStream_t stream) {
  const int n_groups = (N + 15) / 16;
  const int nb = K >> 8;
  dim3 grid(n_groups, nb);
  repack_q4k_tile16_soa_kernel<<<grid, 16, 0, stream>>>(d_src_q4k, d_dst_repack16, N, nb);
}


static inline bool glimmer_iq3_nobank_enabled() {
  static const bool s_nobank = read_env_bool("STRATA_GLIMMER_IQ3_NOBANK", true);
  return s_nobank;
}

static inline bool glimmer_iq3_skew_enabled() {
  static const bool s_skew = read_env_bool("STRATA_GLIMMER_IQ3_SKEW", true);
  return s_skew;
}

static inline bool glimmer_iq3_wave_copy_enabled() {
  static const bool s_wave_copy = []() {
    const char* env = std::getenv("STRATA_GLIMMER_IQ3_COPY_MODE");
    return (env != nullptr && (env[0] == 'w' || env[0] == 'W'));
  }();
  return s_wave_copy;
}

static inline bool glimmer_iq3_direct_a_enabled() {
  // Default 0 for safe RX 7800 XT silicon A/B
  static const bool s_direct_a = read_env_bool("STRATA_GLIMMER_IQ3_DIRECT_A", false);
  return s_direct_a;
}

template <typename Fn>
static inline void dispatch_bool1(bool b0, Fn&& fn) {
  if (b0) fn(std::true_type{});
  else    fn(std::false_type{});
}

template <typename Fn>
static inline void dispatch_bool2(bool b0, bool b1, Fn&& fn) {
  dispatch_bool1(b0, [&](auto c0) {
    dispatch_bool1(b1, [&](auto c1) { fn(c0, c1); });
  });
}

template <typename Fn>
static inline void dispatch_bool3(bool b0, bool b1, bool b2, Fn&& fn) {
  dispatch_bool2(b0, b1, [&](auto c0, auto c1) {
    dispatch_bool1(b2, [&](auto c2) { fn(c0, c1, c2); });
  });
}

template <int M_TILES, typename LaunchFn>
static inline void dispatch_iq3xxs_nobank_flags(
    bool skew, bool wave_copy, bool direct_a, LaunchFn&& launch) {
  if constexpr (M_TILES == 1) {
    if (direct_a) {
      dispatch_bool2(skew, wave_copy, [&](auto sk, auto wc) {
        launch(sk, wc, std::true_type{});
      });
      return;
    }
  }
  dispatch_bool2(skew, wave_copy, [&](auto sk, auto wc) {
    launch(sk, wc, std::false_type{});
  });
}

template <int M_TILES, int SPLIT_K>
static inline void dispatch_iq3xxs_nobank(
    dim3 grid, hipStream_t stream, bool skew, bool wave_copy, bool direct_a,
    const uint8_t* w, const uint16_t* x, float* y, int M, int N, int K) {
  dispatch_iq3xxs_nobank_flags<M_TILES>(skew, wave_copy, direct_a, [&](auto sk, auto wc, auto da) {
    gemm_wmma_iq3xxs_kernel<M_TILES, SPLIT_K, true, true, sk.value, wc.value, da.value>
        <<<grid, 128, 0, stream>>>(w, x, y, M, N, K);
  });
}

template <int M_TILES>
static inline void dispatch_iq3xxs_pair_nobank(
    dim3 grid, hipStream_t stream, bool skew, bool wave_copy, bool direct_a,
    const uint8_t* w0, const uint8_t* w1, const uint16_t* x, float* y0, float* y1, int M, int N, int K) {
  dispatch_iq3xxs_nobank_flags<M_TILES>(skew, wave_copy, direct_a, [&](auto sk, auto wc, auto da) {
    gemm_wmma_iq3xxs_pair_kernel<M_TILES, true, true, sk.value, wc.value, da.value>
        <<<grid, 128, 0, stream>>>(w0, w1, x, y0, y1, M, N, K);
  });
}

template <int M_TILES>
static inline void dispatch_iq3xxs_fused_gu_silu_nobank(
    dim3 grid, hipStream_t stream, bool skew, bool wave_copy, bool direct_a,
    const uint8_t* wg, const uint8_t* wu, const uint16_t* x, float* o32, uint16_t* o16, int M, int N, int K) {
  dispatch_iq3xxs_nobank_flags<M_TILES>(skew, wave_copy, direct_a, [&](auto sk, auto wc, auto da) {
    gemm_wmma_iq3xxs_fused_gu_silu_kernel<M_TILES, true, true, sk.value, wc.value, da.value>
        <<<grid, 128, 0, stream>>>(wg, wu, x, o32, o16, M, N, K);
  });
}

void launch_gemm_wmma_iq3xxs(
    const uint8_t* d_w_iq3xxs, const uint16_t* d_x_f16, float* d_y_f32,
    int M, int N, int K, hipStream_t stream, bool repacked16) {
  const bool nobank = repacked16 && glimmer_iq3_nobank_enabled();
  const bool skew = nobank && glimmer_iq3_skew_enabled();
  const bool wave_copy = glimmer_iq3_wave_copy_enabled();
  const bool direct_a = glimmer_iq3_direct_a_enabled();
  if (M <= 16) {
    if (K >= 16384 && N <= 8192) {
      (void)hipMemsetAsync(d_y_f32, 0, static_cast<size_t>(M) * N * sizeof(float), stream);
      dim3 grid((N + 63) / 64, 1, 2);
      if (repacked16) {
        if (nobank) {
          dispatch_iq3xxs_nobank<1, 2>(grid, stream, skew, wave_copy, direct_a, d_w_iq3xxs, d_x_f16, d_y_f32, M, N, K);
        } else {
          gemm_wmma_iq3xxs_kernel<1, 2, true, false><<<grid, 128, 0, stream>>>(d_w_iq3xxs, d_x_f16, d_y_f32, M, N, K);
        }
      } else {
        gemm_wmma_iq3xxs_kernel<1, 2, false><<<grid, 128, 0, stream>>>(d_w_iq3xxs, d_x_f16, d_y_f32, M, N, K);
      }
    } else {
      dim3 grid((N + 63) / 64, 1);
      if (repacked16) {
        if (nobank) {
          dispatch_iq3xxs_nobank<1, 1>(grid, stream, skew, wave_copy, direct_a, d_w_iq3xxs, d_x_f16, d_y_f32, M, N, K);
        } else {
          gemm_wmma_iq3xxs_kernel<1, 1, true, false><<<grid, 128, 0, stream>>>(d_w_iq3xxs, d_x_f16, d_y_f32, M, N, K);
        }
      } else {
        gemm_wmma_iq3xxs_kernel<1, 1, false><<<grid, 128, 0, stream>>>(d_w_iq3xxs, d_x_f16, d_y_f32, M, N, K);
      }
    }
  } else if (M >= 48) {
    if (repacked16 && pf64_w2::pf64_w2_enabled()) {
      pf64_w2::launch_gemm_wmma_iq3xxs_pf64_w2(
          d_w_iq3xxs, d_x_f16, d_y_f32, M, N, K, stream, skew, wave_copy);
    } else {
      dim3 grid((N + 63) / 64, (M + 63) / 64);
      if (repacked16) {
        gemm_wmma_iq3xxs_pf64_kernel<true><<<grid, 128, 0, stream>>>(d_w_iq3xxs, d_x_f16, d_y_f32, M, N, K);
      } else {
        gemm_wmma_iq3xxs_pf64_kernel<false><<<grid, 128, 0, stream>>>(d_w_iq3xxs, d_x_f16, d_y_f32, M, N, K);
      }
    }
  } else {
    dim3 grid((N + 63) / 64, (M + 31) / 32);
    if (repacked16) {
      if (nobank) {
        dispatch_iq3xxs_nobank<2, 1>(grid, stream, skew, wave_copy, false, d_w_iq3xxs, d_x_f16, d_y_f32, M, N, K);
      } else {
        gemm_wmma_iq3xxs_kernel<2, 1, true, false><<<grid, 128, 0, stream>>>(d_w_iq3xxs, d_x_f16, d_y_f32, M, N, K);
      }
    } else {
      gemm_wmma_iq3xxs_kernel<2, 1, false><<<grid, 128, 0, stream>>>(d_w_iq3xxs, d_x_f16, d_y_f32, M, N, K);
    }
  }
}

void launch_gemm_wmma_iq3xxs_pair(
    const uint8_t* d_w0_iq3xxs, const uint8_t* d_w1_iq3xxs,
    const uint16_t* d_x_f16, float* d_y0_f32, float* d_y1_f32,
    int M, int N, int K, hipStream_t stream, bool repacked16) {
  const bool nobank = repacked16 && glimmer_iq3_nobank_enabled();
  const bool skew = nobank && glimmer_iq3_skew_enabled();
  const bool wave_copy = glimmer_iq3_wave_copy_enabled();
  const bool direct_a = glimmer_iq3_direct_a_enabled();
  const int nb_n = (N + 63) / 64;
  if (M <= 16) {
    dim3 grid(nb_n * 2, 1);
    if (repacked16) {
      if (nobank) {
        dispatch_iq3xxs_pair_nobank<1>(grid, stream, skew, wave_copy, direct_a, d_w0_iq3xxs, d_w1_iq3xxs, d_x_f16, d_y0_f32, d_y1_f32, M, N, K);
      } else {
        gemm_wmma_iq3xxs_pair_kernel<1, true, false><<<grid, 128, 0, stream>>>(
          d_w0_iq3xxs, d_w1_iq3xxs, d_x_f16, d_y0_f32, d_y1_f32, M, N, K);
      }
    } else {
      gemm_wmma_iq3xxs_pair_kernel<1, false><<<grid, 128, 0, stream>>>(
          d_w0_iq3xxs, d_w1_iq3xxs, d_x_f16, d_y0_f32, d_y1_f32, M, N, K);
    }
  } else if (M >= 48) {
    if (repacked16 && pf64_w2::pf64_w2_enabled()) {
      pf64_w2::launch_gemm_wmma_iq3xxs_pair_pf64_w2(
          d_w0_iq3xxs, d_w1_iq3xxs, d_x_f16, d_y0_f32, d_y1_f32, M, N, K, stream, skew, wave_copy);
    } else {
      dim3 grid(nb_n, (M + 63) / 64);
      if (repacked16) {
        gemm_wmma_iq3xxs_pf64_kernel<true><<<grid, 128, 0, stream>>>(d_w0_iq3xxs, d_x_f16, d_y0_f32, M, N, K);
        gemm_wmma_iq3xxs_pf64_kernel<true><<<grid, 128, 0, stream>>>(d_w1_iq3xxs, d_x_f16, d_y1_f32, M, N, K);
      } else {
        gemm_wmma_iq3xxs_pf64_kernel<false><<<grid, 128, 0, stream>>>(d_w0_iq3xxs, d_x_f16, d_y0_f32, M, N, K);
        gemm_wmma_iq3xxs_pf64_kernel<false><<<grid, 128, 0, stream>>>(d_w1_iq3xxs, d_x_f16, d_y1_f32, M, N, K);
      }
    }
  } else {
    dim3 grid(nb_n * 2, (M + 31) / 32);
    if (repacked16) {
      if (nobank) {
        dispatch_iq3xxs_pair_nobank<2>(grid, stream, skew, wave_copy, false, d_w0_iq3xxs, d_w1_iq3xxs, d_x_f16, d_y0_f32, d_y1_f32, M, N, K);
      } else {
        gemm_wmma_iq3xxs_pair_kernel<2, true, false><<<grid, 128, 0, stream>>>(
          d_w0_iq3xxs, d_w1_iq3xxs, d_x_f16, d_y0_f32, d_y1_f32, M, N, K);
      }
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
  const bool nobank = repacked16 && glimmer_iq3_nobank_enabled();
  const bool skew = nobank && glimmer_iq3_skew_enabled();
  const bool wave_copy = glimmer_iq3_wave_copy_enabled();
  const bool direct_a = glimmer_iq3_direct_a_enabled();
  if (M <= 16) {
    dim3 grid((N + 63) / 64, 1);
    if (repacked16) {
      if (nobank) {
        dispatch_iq3xxs_fused_gu_silu_nobank<1>(grid, stream, skew, wave_copy, direct_a, d_w_gate_iq3xxs, d_w_up_iq3xxs, d_x_f16, d_out_f32, d_out_f16, M, N, K);
      } else {
        gemm_wmma_iq3xxs_fused_gu_silu_kernel<1, true, false><<<grid, 128, 0, stream>>>(
          d_w_gate_iq3xxs, d_w_up_iq3xxs, d_x_f16, d_out_f32, d_out_f16, M, N, K);
      }
    } else {
      gemm_wmma_iq3xxs_fused_gu_silu_kernel<1, false><<<grid, 128, 0, stream>>>(
          d_w_gate_iq3xxs, d_w_up_iq3xxs, d_x_f16, d_out_f32, d_out_f16, M, N, K);
    }
  } else if (M >= 48) {
    if (repacked16 && pf64_w2::pf64_w2_enabled()) {
      pf64_w2::launch_gemm_wmma_iq3xxs_fused_gu_silu_pf64_w2(
          d_w_gate_iq3xxs, d_w_up_iq3xxs, d_x_f16, d_out_f32, d_out_f16, M, N, K, stream, skew, wave_copy);
    } else {
      dim3 grid((N + 63) / 64, (M + 63) / 64);
      if (repacked16) {
        gemm_wmma_iq3xxs_fused_gu_silu_pf64_kernel<true><<<grid, 128, 0, stream>>>(
            d_w_gate_iq3xxs, d_w_up_iq3xxs, d_x_f16, d_out_f32, d_out_f16, M, N, K);
      } else {
        gemm_wmma_iq3xxs_fused_gu_silu_pf64_kernel<false><<<grid, 128, 0, stream>>>(
            d_w_gate_iq3xxs, d_w_up_iq3xxs, d_x_f16, d_out_f32, d_out_f16, M, N, K);
      }
    }
  } else {
    dim3 grid((N + 63) / 64, (M + 31) / 32);
    if (repacked16) {
      if (nobank) {
        dispatch_iq3xxs_fused_gu_silu_nobank<2>(grid, stream, skew, wave_copy, false, d_w_gate_iq3xxs, d_w_up_iq3xxs, d_x_f16, d_out_f32, d_out_f16, M, N, K);
      } else {
        gemm_wmma_iq3xxs_fused_gu_silu_kernel<2, true, false><<<grid, 128, 0, stream>>>(
          d_w_gate_iq3xxs, d_w_up_iq3xxs, d_x_f16, d_out_f32, d_out_f16, M, N, K);
      }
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
    if (df2_draft_fuse_enabled()) {
      launch_df2_gemm_wmma_q4k_m16_direct_a(
          d_w_q4k, d_x_f16, d_y_f32, M, N, K, output_mult, softcap, stream, repacked16);
      return;
    }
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

void launch_gemm_wmma_q8_0_kv_pair(
    const uint8_t* d_wk_q8_0, const uint8_t* d_wv_q8_0,
    const uint16_t* d_x_f16, float* d_yk_f32, float* d_yv_f32,
    int M, int N, int K, hipStream_t stream) {
  if (M <= 16 && N <= 512 && verify_w2::verify_w2_enabled()) {
    verify_w2::launch_gemm_wmma_q8_0_kv_pair(
        d_wk_q8_0, d_wv_q8_0, d_x_f16, d_yk_f32, d_yv_f32,
        M, N, K, verify_w2::kVerifyW2DefaultSplitK, stream);
  } else if (M >= 32 && pf64_kv_q8::is_pf64_kv_fuse_enabled()) {
    pf64_kv_q8::launch_gemm_wmma_q8_0_kv_pf64(
        d_wk_q8_0, d_wv_q8_0, d_x_f16, d_yk_f32, d_yv_f32, M, N, K, stream);
  } else {
    launch_gemm_wmma_q8_0(d_wk_q8_0, d_x_f16, d_yk_f32, M, N, K, stream);
    launch_gemm_wmma_q8_0(d_wv_q8_0, d_x_f16, d_yv_f32, M, N, K, stream);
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

void launch_rmsnorm_batched_f16_i8(
    const float* d_in, const float* d_w,
    float* d_out_f32, uint16_t* d_out_f16,
    int8_t* d_out_q8, float* d_out_scale,
    int M, int H, float eps, hipStream_t stream) {
  rmsnorm_batched_f16_i8_kernel<<<M, 256, 0, stream>>>(
      d_in, d_w, d_out_f32, d_out_f16, d_out_q8, d_out_scale, M, H, eps);
}

void launch_post_norm_res_next_norm_batched_f16_i8(
    float* d_res_f32, const float* d_sub_f32, const float* d_w_post, const float* d_w_next,
    float* d_norm_f32, uint16_t* d_norm_f16,
    int8_t* d_norm_q8, float* d_norm_scale,
    int M, int H, float eps_post, float eps_next, hipStream_t stream) {
  post_norm_res_next_norm_batched_f16_i8_kernel<<<M, 256, 0, stream>>>(
      d_res_f32, d_sub_f32, d_w_post, d_w_next, d_norm_f32, d_norm_f16, d_norm_q8, d_norm_scale,
      M, H, eps_post, eps_next);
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
  if (M <= 16 && verify_w2::verify_w2_enabled()) {
    verify_w2::launch_gqa16_swa_verify_vec4(
        d_q, d_gate, d_k_cache, d_v_cache, d_out_f32, d_out_f16,
        M, start_pos, is_swa, swa_window, kv_cap, stream, d_pos_ptr);
    return;
  }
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

// ----------------------------------------------------------------------------
// 9c. Tiled FlashAttention-2 Q8_0 Global KV Prefill
//     BM=16 Q tokens x BN=64 KV tokens, D=128, 4 Wave32 (128 threads)
//     Grid: (32 / 4 = 8, ceil(M / 16))
//     All 4 waves in a CTA share the same KV head (kvh = blockIdx.x >> 2)
//     and cooperatively load 64 K + 64 V Q8_0 heads (17,408 B) into LDS ONCE
//     per BN=64 tile, reusing them across all 16 Q tokens x 4 Q heads (64x).
void launch_gqa_attn_flash2_q8_prefill(
    const float* d_q, const float* d_gate,
    const uint8_t* d_k_cache_q8, const uint8_t* d_v_cache_q8,
    float* d_out_f32, uint16_t* d_out_f16,
    int M, int start_pos, int kv_cap, hipStream_t stream,
    const int32_t* d_pos_ptr) {
  dim3 grid(8, (M + 15) / 16);
  gqa_attn_flash2_q8_prefill_kernel<<<grid, 128, 0, stream>>>(
      d_q, d_gate, d_k_cache_q8, d_v_cache_q8, d_out_f32, d_out_f16,
      M, start_pos, kv_cap, d_pos_ptr);
}

void launch_gqa_attn_q8_splitk_decode(
    const float* d_q, const float* d_gate,
    const uint8_t* d_k_cache_q8, const uint8_t* d_v_cache_q8,
    float* d_part_m, float* d_part_l, float* d_part_o,
    float* d_out_f32, uint16_t* d_out_f16,
    int start_pos, int kv_cap, hipStream_t stream,
    const int32_t* d_pos_ptr) {
  constexpr int kSplits = kQ8SplitKDefaultSplits;
  if (!d_part_m || !d_part_l || !d_part_o) {
    // Caller must supply owned scratch (zero static pointer / zero lazy hipMalloc).
    return;
  }
  dim3 grid_p1(32, kSplits);
  gqa_attn_q8_splitk_decode_kernel<kSplits><<<grid_p1, 32, 0, stream>>>(
      d_q, d_k_cache_q8, d_v_cache_q8, d_part_m, d_part_l, d_part_o,
      start_pos, kv_cap, d_pos_ptr);
  gqa_attn_q8_splitk_reduce_kernel<kSplits><<<32, 32, 0, stream>>>(
      d_gate, d_part_m, d_part_l, d_part_o, d_out_f32, d_out_f16);
}

void launch_gqa_attn_causal_gated_q8_batched(
    const float* d_q, const float* d_gate,
    const uint8_t* d_k_cache_q8, const uint8_t* d_v_cache_q8,
    float* d_out_f32, uint16_t* d_out_f16,
    int M, int start_pos, int kv_cap, hipStream_t stream,
    const int32_t* d_pos_ptr,
    float* d_splitk_ws) {
  static const bool s_flash2_prefill = read_env_bool("STRATA_GLIMMER_Q8_FLASH2_PREFILL", true);
  static const bool s_splitk_decode = read_env_bool("STRATA_GLIMMER_Q8_SPLITK_DECODE", true);

  if (s_flash2_prefill && M >= 16 && (d_pos_ptr != nullptr || (start_pos + M - 1) >= 256)) {
    launch_gqa_attn_flash2_q8_prefill(
        d_q, d_gate, d_k_cache_q8, d_v_cache_q8, d_out_f32, d_out_f16,
        M, start_pos, kv_cap, stream, d_pos_ptr);
    return;
  }

  if (M == 1 && d_splitk_ws != nullptr &&
      global_sk16_w4::is_global_q8_w4_enabled()) {
    if (global_sk16_w4::launch_gqa16_global_q8_sk16_w4(
            d_q, d_gate, d_k_cache_q8, d_v_cache_q8,
            d_splitk_ws, global_sk16_w4::kQ8SplitKWsFloatsW4,
            d_out_f32, d_out_f16, nullptr,
            start_pos, kv_cap, stream, d_pos_ptr)) {
      return;
    }
  }
  if (M == 1 && d_splitk_ws != nullptr &&
      global_q8_w3::is_global_q8_w3_enabled()) {
    const int max_ws_splits =
        global_q8_w3::max_splits_for_ws_floats(kQ8SplitKWsFloats);
    if (global_q8_w3::launch_gqa16_global_q8_adaptive_w3(
            d_q, d_gate, d_k_cache_q8, d_v_cache_q8,
            d_splitk_ws, max_ws_splits, d_out_f32, d_out_f16,
            start_pos, kv_cap, stream, d_pos_ptr)) {
      return;
    }
  } else if (s_splitk_decode && M == 1 && start_pos >= 4096 && d_splitk_ws != nullptr) {
    float* d_part_m = d_splitk_ws;                              // [0..128)
    float* d_part_l = d_splitk_ws + kQ8SplitKMLFloats;          // [128..256)
    float* d_part_o = d_splitk_ws + 2ULL * kQ8SplitKMLFloats;   // [256..16640)
    launch_gqa_attn_q8_splitk_decode(
        d_q, d_gate, d_k_cache_q8, d_v_cache_q8,
        d_part_m, d_part_l, d_part_o, d_out_f32, d_out_f16,
        start_pos, kv_cap, stream, d_pos_ptr);
    return;
  }

  dim3 grid(32, M);
  gqa_attn_causal_gated_q8_batched_kernel<<<grid, 32, 0, stream>>>(
      d_q, d_gate, d_k_cache_q8, d_v_cache_q8, d_out_f32, d_out_f16,
      start_pos, kv_cap, d_pos_ptr);
}

void launch_qknorm_rope_tree_batched(
    float* d_q, float* d_k, const float* d_v,
    const float* d_q_norm, const float* d_k_norm,
    uint16_t* d_k_tree_cache, uint16_t* d_v_tree_cache,
    const int32_t* d_tree_depth,
    int M, int base_pos, int n_q_heads, int n_kv_heads, int tree_kv_base,
    int apply_rope, int is_neox, float rope_theta, float eps, hipStream_t stream,
    const int32_t* d_pos_ptr) {
  dim3 grid(n_q_heads + n_kv_heads, M);
  qknorm_rope_tree_batched_kernel<<<grid, 64, 0, stream>>>(
      d_q, d_k, d_v, d_q_norm, d_k_norm, d_k_tree_cache, d_v_tree_cache,
      d_tree_depth, base_pos, n_q_heads, n_kv_heads, tree_kv_base,
      apply_rope, is_neox, rope_theta, eps, d_pos_ptr);
}

void launch_qknorm_tree_kvstore_q8_batched(
    float* d_q, float* d_k, const float* d_v,
    const float* d_q_norm, const float* d_k_norm,
    uint8_t* d_k_tree_cache_q8, uint8_t* d_v_tree_cache_q8,
    int M, int n_q_heads, int n_kv_heads, int tree_kv_base,
    float eps, hipStream_t stream) {
  dim3 grid(n_q_heads + n_kv_heads, M);
  qknorm_tree_kvstore_q8_batched_kernel<<<grid, 32, 0, stream>>>(
      d_q, d_k, d_v, d_q_norm, d_k_norm, d_k_tree_cache_q8, d_v_tree_cache_q8,
      n_q_heads, n_kv_heads, tree_kv_base, eps);
}

void launch_gqa_attn_tree_gated_batched(
    const float* d_q, const float* d_gate,
    const uint16_t* d_k_cache, const uint16_t* d_v_cache,
    const uint16_t* d_k_tree_cache, const uint16_t* d_v_tree_cache,
    const int32_t* d_tree_depth, const uint16_t* d_tree_masks,
    float* d_out_f32, uint16_t* d_out_f16,
    int M, int base_pos, int is_swa, int swa_window, int kv_cap, int tree_kv_base,
    hipStream_t stream, const int32_t* d_pos_ptr) {
  dim3 grid(32, M);
  gqa_attn_tree_gated_batched_kernel<<<grid, 32, 0, stream>>>(
      d_q, d_gate, d_k_cache, d_v_cache, d_k_tree_cache, d_v_tree_cache,
      d_tree_depth, d_tree_masks, d_out_f32, d_out_f16,
      M, base_pos, is_swa, swa_window, kv_cap, tree_kv_base, d_pos_ptr);
}

void launch_gqa_attn_tree_gated_q8_batched(
    const float* d_q, const float* d_gate,
    const uint8_t* d_k_cache_q8, const uint8_t* d_v_cache_q8,
    const uint8_t* d_k_tree_q8, const uint8_t* d_v_tree_q8,
    const uint16_t* d_tree_masks,
    float* d_out_f32, uint16_t* d_out_f16,
    int M, int base_pos, int kv_cap, int tree_kv_base,
    hipStream_t stream, const int32_t* d_pos_ptr) {
  dim3 grid(32, M);
  gqa_attn_tree_gated_q8_batched_kernel<<<grid, 32, 0, stream>>>(
      d_q, d_gate, d_k_cache_q8, d_v_cache_q8, d_k_tree_q8, d_v_tree_q8,
      d_tree_masks, d_out_f32, d_out_f16,
      M, base_pos, kv_cap, tree_kv_base, d_pos_ptr);
}

void launch_tree_kv_compact_accepted(
    uint16_t* d_k_cache, uint16_t* d_v_cache,
    const uint16_t* d_k_tree_cache, const uint16_t* d_v_tree_cache,
    const int32_t* d_accepted_nodes, int accepted_len,
    int base_pos, int n_kv_heads, int is_swa, int kv_cap, int tree_kv_base,
    hipStream_t stream, const int32_t* d_pos_ptr, const int32_t* d_accepted_len) {
  const int l_grid = d_accepted_len ? 16 : accepted_len;
  if (l_grid <= 0) return;
  dim3 grid(n_kv_heads, l_grid);
  tree_kv_compact_accepted_kernel<<<grid, 32, 0, stream>>>(
      d_k_cache, d_v_cache, d_k_tree_cache, d_v_tree_cache,
      d_accepted_nodes, accepted_len, base_pos, n_kv_heads, is_swa, kv_cap, tree_kv_base,
      d_pos_ptr, d_accepted_len);
}

void launch_tree_kv_compact_accepted_q8(
    uint8_t* d_k_cache_q8, uint8_t* d_v_cache_q8,
    const uint8_t* d_k_tree_q8, const uint8_t* d_v_tree_q8,
    const int32_t* d_accepted_nodes, int accepted_len,
    int base_pos, int n_kv_heads, int kv_cap, int tree_kv_base,
    hipStream_t stream, const int32_t* d_pos_ptr, const int32_t* d_accepted_len) {
  const int l_grid = d_accepted_len ? 16 : accepted_len;
  if (l_grid <= 0) return;
  dim3 grid(n_kv_heads, l_grid);
  tree_kv_compact_accepted_q8_kernel<<<grid, 32, 0, stream>>>(
      d_k_cache_q8, d_v_cache_q8, d_k_tree_q8, d_v_tree_q8,
      d_accepted_nodes, accepted_len, base_pos, n_kv_heads, kv_cap, tree_kv_base,
      d_pos_ptr, d_accepted_len);
}


void launch_silu_mul_batched_f16(
    const float* d_gate, const float* d_up, float* d_out_f32, uint16_t* d_out_f16,
    int total_elems, hipStream_t stream) {
  silu_mul_batched_f16_kernel<<<(total_elems + 255) / 256, 256, 0, stream>>>(
      d_gate, d_up, d_out_f32, d_out_f16, total_elems);
}



// ============================================================================
// Session 11 Part 5: HIP-Graph-Safe Wave32 WMMA M=16, r<=16 LoRA Fast-Path
// (STRATA_GLIMMER_FUSED_LORA16=1/0, default 1; 16x less X read traffic,
//  coalesced uint4 B loads, zero raw dot4 asm, 0 B flat-scratch spill)
// ============================================================================
static inline bool glimmer_fused_lora16_enabled() {
  static const bool s_val = read_env_bool("STRATA_GLIMMER_FUSED_LORA16", true);
  return s_val;
}

__global__ void __launch_bounds__(128, 2) lora_a_wmma_r16_m16_kernel(
    const uint16_t* __restrict__ A,
    const float* __restrict__ X,
    float* __restrict__ d_tmp,
    int in_dim,
    int rank) {
  constexpr int K_TILE = 256;
  constexpr int X_STRIDE = K_TILE + 8;
  __shared__ _Float16 s_X[16][X_STRIDE];
  __shared__ _Float16 s_A[16][X_STRIDE];
  __shared__ float s_part[4][16][16];

  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int is_hi = lane >> 4;
  const int bid = blockIdx.x;
  const int grid = gridDim.x;
  const int num_ktiles = (in_dim + K_TILE - 1) / K_TILE;

  float8_t acc_a = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  for (int kt = bid; kt < num_ktiles; kt += grid) {
    const int k_base = kt * K_TILE;
    const int k_valid = (k_base + K_TILE <= in_dim) ? K_TILE : (in_dim - k_base);

    for (int idx = tid; idx < 16 * (K_TILE / 4); idx += 128) {
      const int mr = idx >> 6;
      const int kc = (idx & 63) << 2;
      if (((in_dim & 3) == 0) && (kc + 3 < k_valid)) {
        const float4 xv = *reinterpret_cast<const float4*>(
            X + static_cast<size_t>(mr) * in_dim + k_base + kc);
        s_X[mr][kc + 0] = static_cast<_Float16>(xv.x);
        s_X[mr][kc + 1] = static_cast<_Float16>(xv.y);
        s_X[mr][kc + 2] = static_cast<_Float16>(xv.z);
        s_X[mr][kc + 3] = static_cast<_Float16>(xv.w);
      } else {
        for (int j = 0; j < 4; ++j) {
          s_X[mr][kc + j] = (kc + j < k_valid)
              ? static_cast<_Float16>(X[static_cast<size_t>(mr) * in_dim + k_base + kc + j])
              : static_cast<_Float16>(0.0f);
        }
      }
    }

    for (int idx = tid; idx < 16 * (K_TILE / 8); idx += 128) {
      const int rr = idx >> 5;
      const int kc = (idx & 31) << 3;
      uint4 av = {0u, 0u, 0u, 0u};
      if (((in_dim & 7) == 0) && rr < rank && kc + 7 < k_valid) {
        av = *reinterpret_cast<const uint4*>(
            A + static_cast<size_t>(rr) * in_dim + k_base + kc);
        *reinterpret_cast<uint4*>(&s_A[rr][kc]) = av;
      } else {
        uint16_t* dst = reinterpret_cast<uint16_t*>(&s_A[rr][kc]);
        for (int j = 0; j < 8; ++j) {
          dst[j] = (rr < rank && kc + j < k_valid)
              ? A[static_cast<size_t>(rr) * in_dim + k_base + kc + j]
              : 0u;
        }
      }
    }
    __syncthreads();

    const int k_sub = wave * 64;
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int ko = k_sub + ks * 16;
      const half16_t af = load_a_frag_lds(&s_X[lane16][ko]);
      const half16_t bf = load_a_frag_lds(&s_A[lane16][ko]);
      acc_a = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, acc_a);
    }
    __syncthreads();
  }

#pragma unroll
  for (int vg = 0; vg < 8; ++vg) {
    const int gm = vg * 2 + is_hi;
    s_part[wave][gm][lane16] = acc_a[vg];
  }
  __syncthreads();

#pragma unroll
  for (int e = 0; e < 2; ++e) {
    const int idx = tid + e * 128;
    const int gm = idx >> 4;
    const int rr = idx & 15;
    if (rr < rank) {
      const float sum = s_part[0][gm][rr] + s_part[1][gm][rr]
                      + s_part[2][gm][rr] + s_part[3][gm][rr];
      atomicAdd(&d_tmp[gm * rank + rr], sum);
    }
  }
}

__global__ void __launch_bounds__(128, 2) lora_b_wmma_r16_m16_kernel(
    const uint16_t* __restrict__ B,
    const float* __restrict__ d_tmp,
    float* __restrict__ Y,
    int out_dim,
    int rank,
    float scale) {
  constexpr int B_TILE = 64;
  constexpr int B_STRIDE = 24;
  __shared__ _Float16 s_T_f16[16][24];
  __shared__ _Float16 s_B[B_TILE][B_STRIDE];

  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int is_hi = lane >> 4;
  const int o_base = blockIdx.x * B_TILE;

  for (int idx = tid; idx < 256; idx += 128) {
    const int gm = idx >> 4;
    const int rr = idx & 15;
    s_T_f16[gm][rr] = (rr < rank)
        ? static_cast<_Float16>(d_tmp[gm * rank + rr] * scale)
        : static_cast<_Float16>(0.0f);
  }

  const int br = tid >> 1;
  const int bc = (tid & 1) << 3;
  const int go = o_base + br;
  uint4 bv = {0u, 0u, 0u, 0u};
  if (go < out_dim) {
    if (rank == 16) {
      bv = *reinterpret_cast<const uint4*>(B + static_cast<size_t>(go) * 16ULL + bc);
    } else {
      uint16_t tmp_h[8] = {0};
      for (int j = 0; j < 8 && (bc + j) < rank; ++j) {
        tmp_h[j] = B[static_cast<size_t>(go) * rank + bc + j];
      }
      bv = *reinterpret_cast<const uint4*>(tmp_h);
    }
  }
  *reinterpret_cast<uint4*>(&s_B[br][bc]) = bv;
  __syncthreads();

  const half16_t tf = load_a_frag_lds(&s_T_f16[lane16][0]);
  const int w_o_off = wave * 16;
  const half16_t bf = load_a_frag_lds(&s_B[w_o_off + lane16][0]);
  float8_t acc_b = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  acc_b = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(tf, bf, acc_b);

  const int col = o_base + w_o_off + lane16;
  if (col < out_dim) {
#pragma unroll
    for (int vg = 0; vg < 8; ++vg) {
      const int gm = vg * 2 + is_hi;
      Y[static_cast<size_t>(gm) * out_dim + col] += acc_b[vg];
    }
  }
}

// ============================================================================
// Session 11 Part 6: FP32 Wave32 WMMA LoRA + Shared-X Q/K/V/Gate Phase-A
// ============================================================================
__global__ void __launch_bounds__(128, 2) lora_a_wmma_r16_m16_f32_kernel(
    const float* __restrict__ A,
    const float* __restrict__ X,
    float* __restrict__ d_tmp,
    int in_dim,
    int rank) {
  constexpr int K_TILE = 256;
  constexpr int X_STRIDE = K_TILE + 8;
  __shared__ _Float16 s_X[16][X_STRIDE];
  __shared__ _Float16 s_A[16][X_STRIDE];
  __shared__ float s_part[4][16][16];

  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int is_hi = lane >> 4;
  const int bid = blockIdx.x;
  const int grid = gridDim.x;
  const int num_ktiles = (in_dim + K_TILE - 1) / K_TILE;

  float8_t acc_a = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  for (int kt = bid; kt < num_ktiles; kt += grid) {
    const int k_base = kt * K_TILE;
    const int k_valid = (k_base + K_TILE <= in_dim) ? K_TILE : (in_dim - k_base);

    // Load X[16, K_TILE] FP32 -> cast to FP16 in registers -> LDS
    for (int idx = tid; idx < 16 * (K_TILE / 4); idx += 128) {
      const int mr = idx >> 6;
      const int kc = (idx & 63) << 2;
      if (((in_dim & 3) == 0) && (kc + 3 < k_valid)) {
        const float4 xv = *reinterpret_cast<const float4*>(
            X + static_cast<size_t>(mr) * in_dim + k_base + kc);
        s_X[mr][kc + 0] = static_cast<_Float16>(xv.x);
        s_X[mr][kc + 1] = static_cast<_Float16>(xv.y);
        s_X[mr][kc + 2] = static_cast<_Float16>(xv.z);
        s_X[mr][kc + 3] = static_cast<_Float16>(xv.w);
      } else {
        for (int j = 0; j < 4; ++j) {
          s_X[mr][kc + j] = (kc + j < k_valid)
              ? static_cast<_Float16>(X[static_cast<size_t>(mr) * in_dim + k_base + kc + j])
              : static_cast<_Float16>(0.0f);
        }
      }
    }

    // Load A[rank, K_TILE] FP32 -> cast to FP16 in registers -> LDS
    for (int idx = tid; idx < 16 * (K_TILE / 4); idx += 128) {
      const int rr = idx >> 6;
      const int kc = (idx & 63) << 2;
      if (((in_dim & 3) == 0) && rr < rank && kc + 3 < k_valid) {
        const float4 av = *reinterpret_cast<const float4*>(
            A + static_cast<size_t>(rr) * in_dim + k_base + kc);
        s_A[rr][kc + 0] = static_cast<_Float16>(av.x);
        s_A[rr][kc + 1] = static_cast<_Float16>(av.y);
        s_A[rr][kc + 2] = static_cast<_Float16>(av.z);
        s_A[rr][kc + 3] = static_cast<_Float16>(av.w);
      } else {
        for (int j = 0; j < 4; ++j) {
          s_A[rr][kc + j] = (rr < rank && kc + j < k_valid)
              ? static_cast<_Float16>(A[static_cast<size_t>(rr) * in_dim + k_base + kc + j])
              : static_cast<_Float16>(0.0f);
        }
      }
    }
    __syncthreads();

    const int k_sub = wave * 64;
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int ko = k_sub + ks * 16;
      const half16_t af = load_a_frag_lds(&s_X[lane16][ko]);
      const half16_t bf = load_a_frag_lds(&s_A[lane16][ko]);
      acc_a = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, acc_a);
    }
    __syncthreads();
  }

#pragma unroll
  for (int vg = 0; vg < 8; ++vg) {
    const int gm = vg * 2 + is_hi;
    s_part[wave][gm][lane16] = acc_a[vg];
  }
  __syncthreads();

#pragma unroll
  for (int e = 0; e < 2; ++e) {
    const int idx = tid + e * 128;
    const int gm = idx >> 4;
    const int rr = idx & 15;
    if (rr < rank) {
      const float sum = s_part[0][gm][rr] + s_part[1][gm][rr]
                      + s_part[2][gm][rr] + s_part[3][gm][rr];
      atomicAdd(&d_tmp[gm * rank + rr], sum);
    }
  }
}

__global__ void __launch_bounds__(128, 2) lora_b_wmma_r16_m16_f32_kernel(
    const float* __restrict__ B,
    const float* __restrict__ d_tmp,
    float* __restrict__ Y,
    int out_dim,
    int rank,
    float scale) {
  constexpr int B_TILE = 64;
  constexpr int B_STRIDE = 24;
  __shared__ _Float16 s_T_f16[16][24];
  __shared__ _Float16 s_B[B_TILE][B_STRIDE];

  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int is_hi = lane >> 4;
  const int o_base = blockIdx.x * B_TILE;

  for (int idx = tid; idx < 256; idx += 128) {
    const int gm = idx >> 4;
    const int rr = idx & 15;
    s_T_f16[gm][rr] = (rr < rank)
        ? static_cast<_Float16>(d_tmp[gm * rank + rr] * scale)
        : static_cast<_Float16>(0.0f);
  }

  // Load B[B_TILE, rank] FP32 -> cast to FP16 in registers -> LDS
  const int br = tid >> 1;          // 0..63
  const int bc = (tid & 1) << 3;    // 0 or 8
  const int go = o_base + br;
  if (go < out_dim && rank == 16) {
    const float* bp = B + static_cast<size_t>(go) * 16ULL + bc;
    const float4 b0 = *reinterpret_cast<const float4*>(bp);
    const float4 b1 = *reinterpret_cast<const float4*>(bp + 4);
    s_B[br][bc + 0] = static_cast<_Float16>(b0.x);
    s_B[br][bc + 1] = static_cast<_Float16>(b0.y);
    s_B[br][bc + 2] = static_cast<_Float16>(b0.z);
    s_B[br][bc + 3] = static_cast<_Float16>(b0.w);
    s_B[br][bc + 4] = static_cast<_Float16>(b1.x);
    s_B[br][bc + 5] = static_cast<_Float16>(b1.y);
    s_B[br][bc + 6] = static_cast<_Float16>(b1.z);
    s_B[br][bc + 7] = static_cast<_Float16>(b1.w);
  } else {
    for (int j = 0; j < 8; ++j) {
      s_B[br][bc + j] = (go < out_dim && (bc + j) < rank)
          ? static_cast<_Float16>(B[static_cast<size_t>(go) * rank + bc + j])
          : static_cast<_Float16>(0.0f);
    }
  }
  __syncthreads();

  const half16_t tf = load_a_frag_lds(&s_T_f16[lane16][0]);
  const int w_o_off = wave * 16;
  const half16_t bf = load_a_frag_lds(&s_B[w_o_off + lane16][0]);
  float8_t acc_b = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  acc_b = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(tf, bf, acc_b);

  const int col = o_base + w_o_off + lane16;
  if (col < out_dim) {
#pragma unroll
    for (int vg = 0; vg < 8; ++vg) {
      const int gm = vg * 2 + is_hi;
      Y[static_cast<size_t>(gm) * out_dim + col] += acc_b[vg];
    }
  }
}

template <bool ALL_F16>
__device__ __forceinline__ void load_lora_a_tile_to_lds(
    const LoraQkvgSlotA& slot, int k_base, int k_valid, int in_dim, int tid,
    _Float16 s_A[16][264]) {
  constexpr int K_TILE = 256;
  if (ALL_F16 || slot.is_f16) {
    const uint16_t* A16 = static_cast<const uint16_t*>(slot.d_a);
    for (int idx = tid; idx < 16 * (K_TILE / 8); idx += 128) {
      const int rr = idx >> 5;
      const int kc = (idx & 31) << 3;
      if (((in_dim & 7) == 0) && rr < slot.rank && kc + 7 < k_valid) {
        const uint4 av = *reinterpret_cast<const uint4*>(
            A16 + static_cast<size_t>(rr) * in_dim + k_base + kc);
        *reinterpret_cast<uint4*>(&s_A[rr][kc]) = av;
      } else {
        uint16_t* dst = reinterpret_cast<uint16_t*>(&s_A[rr][kc]);
        for (int j = 0; j < 8; ++j) {
          dst[j] = (rr < slot.rank && kc + j < k_valid)
              ? A16[static_cast<size_t>(rr) * in_dim + k_base + kc + j]
              : 0u;
        }
      }
    }
  } else {
    const float* A32 = static_cast<const float*>(slot.d_a);
    for (int idx = tid; idx < 16 * (K_TILE / 4); idx += 128) {
      const int rr = idx >> 6;
      const int kc = (idx & 63) << 2;
      if (((in_dim & 3) == 0) && rr < slot.rank && kc + 3 < k_valid) {
        const float4 av = *reinterpret_cast<const float4*>(
            A32 + static_cast<size_t>(rr) * in_dim + k_base + kc);
        s_A[rr][kc + 0] = static_cast<_Float16>(av.x);
        s_A[rr][kc + 1] = static_cast<_Float16>(av.y);
        s_A[rr][kc + 2] = static_cast<_Float16>(av.z);
        s_A[rr][kc + 3] = static_cast<_Float16>(av.w);
      } else {
        for (int j = 0; j < 4; ++j) {
          s_A[rr][kc + j] = (rr < slot.rank && kc + j < k_valid)
              ? static_cast<_Float16>(A32[static_cast<size_t>(rr) * in_dim + k_base + kc + j])
              : static_cast<_Float16>(0.0f);
        }
      }
    }
  }
}

template <bool ALL_F16>
__global__ void __launch_bounds__(128, 2) lora_qkvg_phase_a_shared_x_wmma_kernel(
    LoraQkvgSlotA s0,
    LoraQkvgSlotA s1,
    LoraQkvgSlotA s2,
    LoraQkvgSlotA s3,
    const float* __restrict__ X,
    int in_dim) {
  constexpr int K_TILE = 256;
  constexpr int X_STRIDE = K_TILE + 8;
  __shared__ _Float16 s_X[16][X_STRIDE];
  __shared__ _Float16 s_A[16][X_STRIDE];
  __shared__ float s_part[4][16][16];

  const LoraQkvgSlotA slots[4] = {s0, s1, s2, s3};
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int is_hi = lane >> 4;
  const int bid = blockIdx.x;
  const int grid = gridDim.x;
  const int num_ktiles = (in_dim + K_TILE - 1) / K_TILE;

  float8_t acc[4];
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    acc[s] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  }

  for (int kt = bid; kt < num_ktiles; kt += grid) {
    const int k_base = kt * K_TILE;
    const int k_valid = (k_base + K_TILE <= in_dim) ? K_TILE : (in_dim - k_base);

    // Load X[16, K_TILE] ONCE per K-tile!
    for (int idx = tid; idx < 16 * (K_TILE / 4); idx += 128) {
      const int mr = idx >> 6;
      const int kc = (idx & 63) << 2;
      if (((in_dim & 3) == 0) && (kc + 3 < k_valid)) {
        const float4 xv = *reinterpret_cast<const float4*>(
            X + static_cast<size_t>(mr) * in_dim + k_base + kc);
        s_X[mr][kc + 0] = static_cast<_Float16>(xv.x);
        s_X[mr][kc + 1] = static_cast<_Float16>(xv.y);
        s_X[mr][kc + 2] = static_cast<_Float16>(xv.z);
        s_X[mr][kc + 3] = static_cast<_Float16>(xv.w);
      } else {
        for (int j = 0; j < 4; ++j) {
          s_X[mr][kc + j] = (kc + j < k_valid)
              ? static_cast<_Float16>(X[static_cast<size_t>(mr) * in_dim + k_base + kc + j])
              : static_cast<_Float16>(0.0f);
        }
      }
    }

    const int k_sub = wave * 64;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      if (slots[s].d_a == nullptr || slots[s].rank <= 0) continue;
      load_lora_a_tile_to_lds<ALL_F16>(slots[s], k_base, k_valid, in_dim, tid, s_A);
      __syncthreads();

#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        const int ko = k_sub + ks * 16;
        const half16_t af = load_a_frag_lds(&s_X[lane16][ko]);
        const half16_t bf = load_a_frag_lds(&s_A[lane16][ko]);
        acc[s] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, acc[s]);
      }
      __syncthreads();
    }
  }

#pragma unroll
  for (int s = 0; s < 4; ++s) {
    if (slots[s].d_a == nullptr || slots[s].rank <= 0) continue;
#pragma unroll
    for (int vg = 0; vg < 8; ++vg) {
      const int gm = vg * 2 + is_hi;
      s_part[wave][gm][lane16] = acc[s][vg];
    }
    __syncthreads();
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int idx = tid + e * 128;
      const int gm = idx >> 4;
      const int rr = idx & 15;
      if (rr < slots[s].rank) {
        const float sum = s_part[0][gm][rr] + s_part[1][gm][rr]
                        + s_part[2][gm][rr] + s_part[3][gm][rr];
        atomicAdd(&slots[s].d_tmp[gm * slots[s].rank + rr], sum);
      }
    }
    __syncthreads();
  }
}

// ============================================================================
// Session 11 Part 5: DFlash-2 Wave32 Top-2 + Margin Extraction (0 B LDS)
// ============================================================================
__device__ __forceinline__ bool df2_top2_is_better(
    float av, int32_t ai, float bv, int32_t bi) {
  if (ai < 0 || isnan(av)) return false;
  if (bi < 0 || isnan(bv)) return true;
  return (av > bv) || (av == bv && ai < bi);
}

__device__ __forceinline__ void df2_top2_insert(
    float& v1, int32_t& i1,
    float& v2, int32_t& i2,
    float cv, int32_t ci) {
  if (df2_top2_is_better(cv, ci, v1, i1)) {
    v2 = v1; i2 = i1; v1 = cv; i1 = ci;
  } else if (ci != i1 && df2_top2_is_better(cv, ci, v2, i2)) {
    v2 = cv; i2 = ci;
  }
}

// ============================================================================
// Session 11 Part 5: Fused M<=16 Q4_K LM-Head + Argmax-Per-Tile
// (STRATA_GLIMMER_LMHEAD_SPLIT=1/0; avoids 12.93 MiB HBM logit dump)
// ============================================================================


template <bool REPACK16 = true, int BN_WAVES = 4>
__global__ void __launch_bounds__(BN_WAVES * 32) gemm_wmma_q4k_lmhead_argmax_kernel(
    const uint8_t* __restrict__ W,
    const uint16_t* __restrict__ X,
    float* __restrict__ part_val,
    int32_t* __restrict__ part_idx,
    int M, int V, int K,
    int num_tiles,
    float output_mult) {
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int is_hi = lane >> 4;

  const int tile_x = blockIdx.x;
  const int grp = tile_x * BN_WAVES + wave;
  const int n_row = grp * 16 + lane16;
  const int nb = K >> 8;

  float8_t acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  if (grp * 16 < V) {
    const int safe_row = (n_row < V) ? n_row : (V - 1);
    const uint8_t* w_base = REPACK16
        ? (W + static_cast<size_t>(grp) * nb * 2304ULL)
        : (W + static_cast<size_t>(safe_row) * nb * 144ULL);

    for (int kb = 0; kb < nb; ++kb) {
      const int k_base = kb * 256;
      if constexpr (REPACK16) {
        const uint8_t* tile = w_base + static_cast<size_t>(kb) * 2304ULL;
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
            const int k0_off = is_hi ? 16 : 0;
            const int k1_off = is_hi ? 0 : 16;
            const half16_t a0 = load_a_frag_global(X, lane16, M, K, k_base + j64 * 64 + k0_off);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b_own, acc);
            const half16_t a1 = load_a_frag_global(X, lane16, M, K, k_base + j64 * 64 + k1_off);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b_oth, acc);
          }
          {
            const half16_t b_own = dequant_q4k_16_u4(q16, d * sc1, dmin * m1, 1);
            const half16_t b_oth = shfl_xor16_half16(b_own);
            const int k0_off = is_hi ? 16 : 0;
            const int k1_off = is_hi ? 0 : 16;
            const half16_t a0 = load_a_frag_global(X, lane16, M, K, k_base + j64 * 64 + 32 + k0_off);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b_own, acc);
            const half16_t a1 = load_a_frag_global(X, lane16, M, K, k_base + j64 * 64 + 32 + k1_off);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b_oth, acc);
          }
        }
      } else {
        const uint8_t* blk = w_base + static_cast<size_t>(kb) * 144ULL;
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
            const int k0_off = is_hi ? 16 : 0;
            const int k1_off = is_hi ? 0 : 16;
            const half16_t a0 = load_a_frag_global(X, lane16, M, K, k_base + j64 * 64 + k0_off);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b_own, acc);
            const half16_t a1 = load_a_frag_global(X, lane16, M, K, k_base + j64 * 64 + k1_off);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b_oth, acc);
          }
          {
            const half16_t b_own = dequant_q4k_16(q32 + is_hi * 16, d * sc1, dmin * m1, 1);
            const half16_t b_oth = shfl_xor16_half16(b_own);
            const int k0_off = is_hi ? 16 : 0;
            const int k1_off = is_hi ? 0 : 16;
            const half16_t a0 = load_a_frag_global(X, lane16, M, K, k_base + j64 * 64 + 32 + k0_off);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b_own, acc);
            const half16_t a1 = load_a_frag_global(X, lane16, M, K, k_base + j64 * 64 + 32 + k1_off);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b_oth, acc);
          }
        }
      }
    }
  }

  __shared__ float s_wave_v[16][BN_WAVES];
  __shared__ int32_t s_wave_i[16][BN_WAVES];
  const float sign_mul = (output_mult < 0.0f) ? -1.0f : (output_mult > 0.0f ? 1.0f : 0.0f);

#pragma unroll
  for (int vg = 0; vg < 8; ++vg) {
    const int gm = vg * 2 + is_hi;
    float bv = (n_row < V && gm < M) ? (acc[vg] * sign_mul) : -INFINITY;
    int32_t bi = (n_row < V && gm < M) ? n_row : -1;
#pragma unroll
    for (int off = 8; off >= 1; off >>= 1) {
      const float ov = __shfl_xor(bv, off, 32);
      const int32_t oi = __shfl_xor(bi, off, 32);
      if (df2_top2_is_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    }
    if (lane16 == 0 && gm < M) {
      s_wave_v[gm][wave] = bv;
      s_wave_i[gm][wave] = bi;
    }
  }
  __syncthreads();

  if (tid < M) {
    float bv = s_wave_v[tid][0];
    int32_t bi = s_wave_i[tid][0];
#pragma unroll
    for (int w = 1; w < BN_WAVES; ++w) {
      const float cv = s_wave_v[tid][w];
      const int32_t ci = s_wave_i[tid][w];
      if (df2_top2_is_better(cv, ci, bv, bi)) { bv = cv; bi = ci; }
    }
    const size_t out_off = static_cast<size_t>(tid) * num_tiles + tile_x;
    part_val[out_off] = bv;
    part_idx[out_off] = bi;
  }
}

__global__ void __launch_bounds__(256) reduce_lmhead_argmax_tiles_kernel(
    const float* __restrict__ part_val,
    const int32_t* __restrict__ part_idx,
    int num_tiles,
    int32_t* __restrict__ out_ids) {
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  const float* rv = part_val + static_cast<size_t>(m) * num_tiles;
  const int32_t* ri = part_idx + static_cast<size_t>(m) * num_tiles;

  float bv = -INFINITY;
  int32_t bi = -1;
  for (int t = tid; t < num_tiles; t += 256) {
    const float cv = rv[t];
    const int32_t ci = ri[t];
    if (df2_top2_is_better(cv, ci, bv, bi)) { bv = cv; bi = ci; }
  }

  __shared__ float s_v[256];
  __shared__ int32_t s_i[256];
  s_v[tid] = bv;
  s_i[tid] = bi;
  __syncthreads();

  for (int stride = 128; stride >= 1; stride >>= 1) {
    if (tid < stride) {
      if (df2_top2_is_better(s_v[tid + stride], s_i[tid + stride], s_v[tid], s_i[tid])) {
        s_v[tid] = s_v[tid + stride];
        s_i[tid] = s_i[tid + stride];
      }
    }
    __syncthreads();
  }
  if (tid == 0) out_ids[m] = (s_i[0] >= 0) ? s_i[0] : 0;
}

// ============================================================================
// Session 11 Part 6: DFlash-2 M=15 Direct-A & Fused Top-2 Q4_K LM-Head
// ============================================================================
template <bool REPACK16 = true, bool HAS_SOFTCAP = false, int BN_WAVES = 4>
__global__ void __launch_bounds__(BN_WAVES * 32) gemm_wmma_q4k_direct_a_kernel(
    const uint8_t* __restrict__ W,
    const uint16_t* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K,
    float output_mult,
    float softcap) {
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int is_hi = lane >> 4;

  const int grp = blockIdx.x * BN_WAVES + wave;
  const int n_row = grp * 16 + lane16;
  const int nb = K >> 8;
  float8_t acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  if (grp * 16 < N) {
    const int safe_row = (n_row < N) ? n_row : (N - 1);
    const uint8_t* w_base = REPACK16
        ? (W + static_cast<size_t>(grp) * nb * 2304ULL)
        : (W + static_cast<size_t>(safe_row) * nb * 144ULL);

    for (int kb = 0; kb < nb; ++kb) {
      const int k_base = kb * 256;
      if constexpr (REPACK16) {
        const uint8_t* tile = w_base + static_cast<size_t>(kb) * 2304ULL;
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
            const int k0_off = is_hi ? 16 : 0;
            const int k1_off = is_hi ? 0 : 16;
            const half16_t a0 = load_a_frag_global(X, lane16, M, K, k_base + j64 * 64 + k0_off);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b_own, acc);
            const half16_t a1 = load_a_frag_global(X, lane16, M, K, k_base + j64 * 64 + k1_off);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b_oth, acc);
          }
          {
            const half16_t b_own = dequant_q4k_16_u4(q16, d * sc1, dmin * m1, 1);
            const half16_t b_oth = shfl_xor16_half16(b_own);
            const int k0_off = is_hi ? 16 : 0;
            const int k1_off = is_hi ? 0 : 16;
            const half16_t a0 = load_a_frag_global(X, lane16, M, K, k_base + j64 * 64 + 32 + k0_off);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b_own, acc);
            const half16_t a1 = load_a_frag_global(X, lane16, M, K, k_base + j64 * 64 + 32 + k1_off);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b_oth, acc);
          }
        }
      } else {
        const uint8_t* blk = w_base + static_cast<size_t>(kb) * 144ULL;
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
            const int k0_off = is_hi ? 16 : 0;
            const int k1_off = is_hi ? 0 : 16;
            const half16_t a0 = load_a_frag_global(X, lane16, M, K, k_base + j64 * 64 + k0_off);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b_own, acc);
            const half16_t a1 = load_a_frag_global(X, lane16, M, K, k_base + j64 * 64 + k1_off);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b_oth, acc);
          }
          {
            const half16_t b_own = dequant_q4k_16(q32 + is_hi * 16, d * sc1, dmin * m1, 1);
            const half16_t b_oth = shfl_xor16_half16(b_own);
            const int k0_off = is_hi ? 16 : 0;
            const int k1_off = is_hi ? 0 : 16;
            const half16_t a0 = load_a_frag_global(X, lane16, M, K, k_base + j64 * 64 + 32 + k0_off);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b_own, acc);
            const half16_t a1 = load_a_frag_global(X, lane16, M, K, k_base + j64 * 64 + 32 + k1_off);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b_oth, acc);
          }
        }
      }
    }

#pragma unroll
    for (int vg = 0; vg < 8; ++vg) {
      const int gm = vg * 2 + is_hi;
      if (gm < M && n_row < N) {
        float v = acc[vg] * output_mult;
        if constexpr (HAS_SOFTCAP) {
          v = softcap * tanhf(v / softcap);
        }
        Y[static_cast<size_t>(gm) * N + n_row] = v;
      }
    }
  }
}

template <bool REPACK16 = true, int BN_WAVES = 4>
__global__ void __launch_bounds__(BN_WAVES * 32) gemm_wmma_q4k_df2_top2_kernel(
    const uint8_t* __restrict__ W,
    const uint16_t* __restrict__ X,
    float* __restrict__ part_val,
    int32_t* __restrict__ part_idx,
    int M, int V, int K,
    int num_tiles,
    float output_mult) {
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int is_hi = lane >> 4;

  const int tile_x = blockIdx.x;
  const int grp = tile_x * BN_WAVES + wave;
  const int n_row = grp * 16 + lane16;
  const int nb = K >> 8;

  float8_t acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  if (grp * 16 < V) {
    const int safe_row = (n_row < V) ? n_row : (V - 1);
    const uint8_t* w_base = REPACK16
        ? (W + static_cast<size_t>(grp) * nb * 2304ULL)
        : (W + static_cast<size_t>(safe_row) * nb * 144ULL);

    for (int kb = 0; kb < nb; ++kb) {
      const int k_base = kb * 256;
      if constexpr (REPACK16) {
        const uint8_t* tile = w_base + static_cast<size_t>(kb) * 2304ULL;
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
            const int k0_off = is_hi ? 16 : 0;
            const int k1_off = is_hi ? 0 : 16;
            const half16_t a0 = load_a_frag_global(X, lane16, M, K, k_base + j64 * 64 + k0_off);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b_own, acc);
            const half16_t a1 = load_a_frag_global(X, lane16, M, K, k_base + j64 * 64 + k1_off);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b_oth, acc);
          }
          {
            const half16_t b_own = dequant_q4k_16_u4(q16, d * sc1, dmin * m1, 1);
            const half16_t b_oth = shfl_xor16_half16(b_own);
            const int k0_off = is_hi ? 16 : 0;
            const int k1_off = is_hi ? 0 : 16;
            const half16_t a0 = load_a_frag_global(X, lane16, M, K, k_base + j64 * 64 + 32 + k0_off);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b_own, acc);
            const half16_t a1 = load_a_frag_global(X, lane16, M, K, k_base + j64 * 64 + 32 + k1_off);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b_oth, acc);
          }
        }
      } else {
        const uint8_t* blk = w_base + static_cast<size_t>(kb) * 144ULL;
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
            const int k0_off = is_hi ? 16 : 0;
            const int k1_off = is_hi ? 0 : 16;
            const half16_t a0 = load_a_frag_global(X, lane16, M, K, k_base + j64 * 64 + k0_off);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b_own, acc);
            const half16_t a1 = load_a_frag_global(X, lane16, M, K, k_base + j64 * 64 + k1_off);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b_oth, acc);
          }
          {
            const half16_t b_own = dequant_q4k_16(q32 + is_hi * 16, d * sc1, dmin * m1, 1);
            const half16_t b_oth = shfl_xor16_half16(b_own);
            const int k0_off = is_hi ? 16 : 0;
            const int k1_off = is_hi ? 0 : 16;
            const half16_t a0 = load_a_frag_global(X, lane16, M, K, k_base + j64 * 64 + 32 + k0_off);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b_own, acc);
            const half16_t a1 = load_a_frag_global(X, lane16, M, K, k_base + j64 * 64 + 32 + k1_off);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b_oth, acc);
          }
        }
      }
    }
  }

  __shared__ float s_v1[16][BN_WAVES];
  __shared__ float s_v2[16][BN_WAVES];
  __shared__ int32_t s_i1[16][BN_WAVES];
  __shared__ int32_t s_i2[16][BN_WAVES];

#pragma unroll
  for (int vg = 0; vg < 8; ++vg) {
    const int gm = vg * 2 + is_hi;
    float v1 = (n_row < V && gm < M) ? (acc[vg] * output_mult) : -INFINITY;
    int32_t i1 = (n_row < V && gm < M) ? n_row : -1;
    float v2 = -INFINITY;
    int32_t i2 = -1;
#pragma unroll
    for (int off = 8; off >= 1; off >>= 1) {
      const float ov1 = __shfl_xor(v1, off, 32);
      const int32_t oi1 = __shfl_xor(i1, off, 32);
      const float ov2 = __shfl_xor(v2, off, 32);
      const int32_t oi2 = __shfl_xor(i2, off, 32);
      df2_top2_insert(v1, i1, v2, i2, ov1, oi1);
      df2_top2_insert(v1, i1, v2, i2, ov2, oi2);
    }
    if (lane16 == 0 && gm < M) {
      s_v1[gm][wave] = v1; s_i1[gm][wave] = i1;
      s_v2[gm][wave] = v2; s_i2[gm][wave] = i2;
    }
  }
  __syncthreads();

  if (tid < M) {
    float v1 = -INFINITY, v2 = -INFINITY;
    int32_t i1 = -1, i2 = -1;
#pragma unroll
    for (int w = 0; w < BN_WAVES; ++w) {
      df2_top2_insert(v1, i1, v2, i2, s_v1[tid][w], s_i1[tid][w]);
      df2_top2_insert(v1, i1, v2, i2, s_v2[tid][w], s_i2[tid][w]);
    }
    const size_t out_off = (static_cast<size_t>(tid) * num_tiles + tile_x) * 2ULL;
    part_val[out_off + 0] = v1; part_idx[out_off + 0] = i1;
    part_val[out_off + 1] = v2; part_idx[out_off + 1] = i2;
  }
}

__global__ void __launch_bounds__(256) reduce_df2_top2_tiles_kernel(
    const float* __restrict__ part_val,
    const int32_t* __restrict__ part_idx,
    int num_tiles,
    float* __restrict__ out_top16_val,
    int32_t* __restrict__ out_top16_idx) {
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  const float* rv = part_val + static_cast<size_t>(m) * num_tiles * 2ULL;
  const int32_t* ri = part_idx + static_cast<size_t>(m) * num_tiles * 2ULL;

  float v1 = -INFINITY, v2 = -INFINITY;
  int32_t i1 = -1, i2 = -1;
  for (int t = tid; t < num_tiles; t += 256) {
    df2_top2_insert(v1, i1, v2, i2, rv[t * 2 + 0], ri[t * 2 + 0]);
    df2_top2_insert(v1, i1, v2, i2, rv[t * 2 + 1], ri[t * 2 + 1]);
  }

  __shared__ float s_v1[256], s_v2[256];
  __shared__ int32_t s_i1[256], s_i2[256];
  s_v1[tid] = v1; s_i1[tid] = i1;
  s_v2[tid] = v2; s_i2[tid] = i2;
  __syncthreads();

  for (int stride = 128; stride >= 1; stride >>= 1) {
    if (tid < stride) {
      df2_top2_insert(s_v1[tid], s_i1[tid], s_v2[tid], s_i2[tid], s_v1[tid + stride], s_i1[tid + stride]);
      df2_top2_insert(s_v1[tid], s_i1[tid], s_v2[tid], s_i2[tid], s_v2[tid + stride], s_i2[tid + stride]);
    }
    __syncthreads();
  }
  if (tid < 16) {
    const size_t base = static_cast<size_t>(m) * 16ULL + tid;
    if (tid == 0) {
      out_top16_val[base] = s_v1[0];
      out_top16_idx[base] = s_i1[0];
    } else if (tid == 1) {
      out_top16_val[base] = s_v2[0];
      out_top16_idx[base] = s_i2[0];
    } else {
      out_top16_val[base] = -INFINITY;
      out_top16_idx[base] = -1;
    }
  }
}

void launch_lora_add_batched_f16(
    const uint16_t* d_a, const uint16_t* d_b, const float* d_x, float* d_tmp, float* d_y,
    int M, int in_dim, int out_dim, int rank, float scale, hipStream_t stream) {
  if (M <= 0 || in_dim <= 0 || out_dim <= 0 || rank <= 0 || scale == 0.0f) return;
  if (glimmer_fused_lora16_enabled() && M == 16 && rank <= 16) {
    const int num_ktiles = (in_dim + 255) / 256;
    const int grid_a = (num_ktiles < 60) ? num_ktiles : 60;
    const int grid_b = (out_dim + 63) / 64;
    (void)hipMemsetAsync(d_tmp, 0, static_cast<size_t>(M) * static_cast<size_t>(rank) * sizeof(float), stream);
    lora_a_wmma_r16_m16_kernel<<<grid_a, 128, 0, stream>>>(d_a, d_x, d_tmp, in_dim, rank);
    lora_b_wmma_r16_m16_kernel<<<grid_b, 128, 0, stream>>>(d_b, d_tmp, d_y, out_dim, rank, scale);
    return;
  }
  lora_a_batched_f16_kernel<<<dim3(rank, (M + 15) / 16), 256, 0, stream>>>(d_a, d_x, d_tmp, M, in_dim, rank);
  lora_b_batched_f16_kernel<<<dim3((out_dim + 255) / 256, (M + 63) / 64), 256, 0, stream>>>(d_b, d_tmp, d_y, M, out_dim, rank, scale);
}

void launch_lora_add_batched_f32(
    const float* d_a, const float* d_b, const float* d_x, float* d_tmp, float* d_y,
    int M, int in_dim, int out_dim, int rank, float scale, hipStream_t stream) {
  if (M <= 0 || in_dim <= 0 || out_dim <= 0 || rank <= 0 || scale == 0.0f) return;
  if (glimmer_fused_lora16_enabled() && M == 16 && rank <= 16) {
    const int num_ktiles = (in_dim + 255) / 256;
    const int grid_a = (num_ktiles < 60) ? num_ktiles : 60;
    const int grid_b = (out_dim + 63) / 64;
    (void)hipMemsetAsync(d_tmp, 0, static_cast<size_t>(M) * static_cast<size_t>(rank) * sizeof(float), stream);
    lora_a_wmma_r16_m16_f32_kernel<<<grid_a, 128, 0, stream>>>(d_a, d_x, d_tmp, in_dim, rank);
    lora_b_wmma_r16_m16_f32_kernel<<<grid_b, 128, 0, stream>>>(d_b, d_tmp, d_y, out_dim, rank, scale);
    return;
  }
  lora_a_batched_f32_kernel<<<dim3(rank, (M + 15) / 16), 256, 0, stream>>>(d_a, d_x, d_tmp, M, in_dim, rank);
  lora_b_batched_f32_kernel<<<dim3((out_dim + 255) / 256, (M + 63) / 64), 256, 0, stream>>>(d_b, d_tmp, d_y, M, out_dim, rank, scale);
}

void launch_lora_phase_b_wmma_f16(
    const uint16_t* d_b, const float* d_tmp, float* d_y,
    int out_dim, int rank, float scale, hipStream_t stream) {
  if (out_dim <= 0 || rank <= 0 || rank > 16 || scale == 0.0f) return;
  const int grid_b = (out_dim + 63) / 64;
  lora_b_wmma_r16_m16_kernel<<<grid_b, 128, 0, stream>>>(
      d_b, d_tmp, d_y, out_dim, rank, scale);
}

void launch_lora_phase_b_wmma_f32(
    const float* d_b, const float* d_tmp, float* d_y,
    int out_dim, int rank, float scale, hipStream_t stream) {
  if (out_dim <= 0 || rank <= 0 || rank > 16 || scale == 0.0f) return;
  const int grid_b = (out_dim + 63) / 64;
  lora_b_wmma_r16_m16_f32_kernel<<<grid_b, 128, 0, stream>>>(
      d_b, d_tmp, d_y, out_dim, rank, scale);
}

void launch_lora_qkvg_phase_a_shared_x_mixed(
    const LoraQkvgSlotA& s0,
    const LoraQkvgSlotA& s1,
    const LoraQkvgSlotA& s2,
    const LoraQkvgSlotA& s3,
    const float* d_x,
    int M, int in_dim,
    hipStream_t stream) {
  if (M != 16 || in_dim <= 0) return;
  auto valid_rank = [](const LoraQkvgSlotA& s) {
    return !s.d_a || (s.d_tmp != nullptr && s.rank > 0 && s.rank <= 16);
  };
  if (!valid_rank(s0) || !valid_rank(s1) || !valid_rank(s2) || !valid_rank(s3)) return;
  const int num_ktiles = (in_dim + 255) / 256;
  const int grid_a = (num_ktiles < 60) ? num_ktiles : 60;
  const bool all_f16 = (!s0.d_a || s0.is_f16) && (!s1.d_a || s1.is_f16)
                    && (!s2.d_a || s2.is_f16) && (!s3.d_a || s3.is_f16);
  if (all_f16) {
    lora_qkvg_phase_a_shared_x_wmma_kernel<true><<<grid_a, 128, 0, stream>>>(
        s0, s1, s2, s3, d_x, in_dim);
  } else {
    lora_qkvg_phase_a_shared_x_wmma_kernel<false><<<grid_a, 128, 0, stream>>>(
        s0, s1, s2, s3, d_x, in_dim);
  }
}

bool launch_lora_packed_group_gfx1101(
    const strata::glimmer::lora_packed::GlimmerPackedLoraGroup& group,
    const float* d_x,
    float* d_tmp,
    std::size_t tmp_cap_floats,
    hipStream_t stream) {
  return strata::glimmer::lora_packed::launch_packed_lora_group(
      group, d_x, d_tmp, tmp_cap_floats, stream);
}

static inline bool glimmer_lmhead_split_enabled() {
  static const bool s_val = read_env_bool("STRATA_GLIMMER_LMHEAD_SPLIT", true);
  return s_val;
}

static inline int glimmer_lmhead_bn_waves() {
  static const int s_waves = []() {
    const char* env = std::getenv("STRATA_GLIMMER_LMHEAD_BN");
    return (env != nullptr && env[0] == '3' && env[1] == '2' && env[2] == '\0') ? 2 : 4;
  }();
  return s_waves;
}

void launch_lmhead_wmma_q4k_argmax(
    const uint8_t* d_w_q4k, const uint16_t* d_x_f16,
    float* d_logits_fallback, float* d_part_val, int32_t* d_part_idx,
    int32_t* d_out_ids, int M, int V, int K,
    float output_mult, float softcap, hipStream_t stream, bool repacked16) {
  if (!glimmer_lmhead_split_enabled() || M > 16 || d_part_val == nullptr || d_part_idx == nullptr) {
    launch_gemm_wmma_q4k(d_w_q4k, d_x_f16, d_logits_fallback, M, V, K,
                         output_mult, softcap, stream, repacked16);
    launch_argmax_batched_f32(d_logits_fallback, M, V, d_out_ids, stream);
    return;
  }
  const int bn_waves = glimmer_lmhead_bn_waves();
  if (lmhead_w3::lmhead_w3_enabled()) {
    lmhead_w3::launch_lmhead_q4k_fused_softcap_argmax_w3(
        d_w_q4k, d_x_f16, d_part_val, d_part_idx, d_out_ids,
        M, V, K, output_mult, softcap, stream, repacked16, bn_waves);
    return;
  }
  const int num_tiles = (bn_waves == 2) ? ((V + 31) / 32) : ((V + 63) / 64);
  dispatch_bool2(bn_waves == 2, repacked16, [&](auto is_bn2, auto rep16) {
    constexpr int kWaves = is_bn2.value ? 2 : 4;
    gemm_wmma_q4k_lmhead_argmax_kernel<rep16.value, kWaves>
        <<<num_tiles, kWaves * 32, 0, stream>>>(
            d_w_q4k, d_x_f16, d_part_val, d_part_idx, M, V, K, num_tiles, output_mult);
  });
  reduce_lmhead_argmax_tiles_kernel<<<M, 256, 0, stream>>>(
      d_part_val, d_part_idx, num_tiles, d_out_ids);
}

void launch_gemm_wmma_q4k_direct_a(
    const uint8_t* d_w_q4k, const uint16_t* d_x_f16, float* d_y_f32,
    int M, int N, int K, float output_mult, float softcap,
    hipStream_t stream, bool repacked16) {
  if (M > 16) {
    launch_gemm_wmma_q4k(d_w_q4k, d_x_f16, d_y_f32, M, N, K,
                         output_mult, softcap, stream, repacked16);
    return;
  }
  const int bn_waves = glimmer_lmhead_bn_waves();
  const int num_tiles = (bn_waves == 2) ? ((N + 31) / 32) : ((N + 63) / 64);
  const int threads = bn_waves * 32;
  const bool has_sc = (softcap > 0.0f);
  dispatch_bool3(bn_waves == 2, repacked16, has_sc, [&](auto is_bn2, auto rep16, auto sc) {
    constexpr int kWaves = is_bn2.value ? 2 : 4;
    gemm_wmma_q4k_direct_a_kernel<rep16.value, sc.value, kWaves>
        <<<num_tiles, threads, 0, stream>>>(
            d_w_q4k, d_x_f16, d_y_f32, M, N, K, output_mult, softcap);
  });
}

void launch_df2_lmhead_q4k_top2_and_select(
    const uint8_t* d_w_q4k, const uint16_t* d_x_f16, float* d_scratch_logits,
    const float* d_gate_f32, const uint16_t* d_pred_cb_bf16, const uint16_t* d_succ_cb_bf16,
    int32_t anchor_tok, int M_slots, int V, int K, int rank, float output_mult,
    float* d_top16_val, int32_t* d_top16_idx, int32_t* d_out_draft_toks,
    int use_selector, hipStream_t stream, bool repacked16, const int32_t* d_anchor_ptr) {
  if (M_slots <= 0 || M_slots > 16 || V <= 0 || d_scratch_logits == nullptr) return;
  const int bn_waves = glimmer_lmhead_bn_waves();
  const int num_tiles = (bn_waves == 2) ? ((V + 31) / 32) : ((V + 63) / 64);
  if (static_cast<size_t>(num_tiles) * 4ULL > static_cast<size_t>(V)) return;
  const int threads = bn_waves * 32;
  float* top2_part_v = d_scratch_logits;
  int32_t* top2_part_i = reinterpret_cast<int32_t*>(
      d_scratch_logits + static_cast<size_t>(M_slots) * static_cast<size_t>(num_tiles) * 2ULL);
  dispatch_bool2(bn_waves == 2, repacked16, [&](auto is_bn2, auto rep16) {
    constexpr int kWaves = is_bn2.value ? 2 : 4;
    gemm_wmma_q4k_df2_top2_kernel<rep16.value, kWaves>
        <<<num_tiles, threads, 0, stream>>>(
            d_w_q4k, d_x_f16, top2_part_v, top2_part_i, M_slots, V, K, num_tiles, output_mult);
  });
  reduce_df2_top2_tiles_kernel<<<M_slots, 256, 0, stream>>>(
      top2_part_v, top2_part_i, num_tiles, d_top16_val, d_top16_idx);
  if (df2_draft_fuse_enabled()) {
    launch_df2_selector_walk_w32_vec8(
        d_top16_val, d_top16_idx, d_gate_f32, d_pred_cb_bf16, d_succ_cb_bf16,
        anchor_tok, M_slots, rank, use_selector, d_out_draft_toks, d_anchor_ptr, stream);
  } else {
    df2_selector_walk_kernel<<<1, 256, 0, stream>>>(
        d_top16_val, d_top16_idx, d_gate_f32, d_pred_cb_bf16, d_succ_cb_bf16,
        anchor_tok, M_slots, rank, use_selector, d_out_draft_toks, d_anchor_ptr);
  }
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
  if (side == 0 && d_out_f16 != nullptr && df2_draft_fuse_enabled()) {
    launch_df2_conv_s0_vec4_f16(d_x_f32, d_dyn_f32, d_base_f32, d_out_f16, M, H, stream);
    return;
  }
  dim3 grid((H + 255) / 256, M);
  df2_conv_kernel<<<grid, 256, 0, stream>>>(d_x_f32, d_dyn_f32, d_base_f32, d_res_f32, d_out_f16, M, H, side);
}

void launch_df2_inject_kv(
    const float* d_k_in, const float* d_v_in, const float* d_k_norm,
    uint16_t* d_k_ring, uint16_t* d_v_ring,
    int M, int start_pos, int kv_cap, float rope_theta, float eps, hipStream_t stream) {
  static const int s_neox = read_env_bool("STRATA_GLIMMER_DF2_ROPE_NORM", false) ? 0 : 1;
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
  const int chunk = (V + kTopKParts - 1) / kTopKParts;
  if (chunk > kTopKChunkMax) {
    // Reject unsupported vocab size cleanly without touching HIP state / capture stream.
    throw std::invalid_argument("launch_df2_topk16_and_select: V exceeds 64 * 4096 = 262144");
  }
  const dim3 part_grid(M_slots, kTopKParts);
  if (chunk <= 2048) {
    df2_topk16_part_kernel<8><<<part_grid, 256, 0, stream>>>(d_logits, V, d_part_val, d_part_idx);
  } else if (chunk <= 3328) {
    df2_topk16_part_kernel<13><<<part_grid, 256, 0, stream>>>(d_logits, V, d_part_val, d_part_idx);
  } else {
    df2_topk16_part_kernel<16><<<part_grid, 256, 0, stream>>>(d_logits, V, d_part_val, d_part_idx);
  }
  df2_topk16_merge_kernel<<<M_slots, 256, 0, stream>>>(d_part_val, d_part_idx, d_top16_val, d_top16_idx);
  if (df2_draft_fuse_enabled()) {
    launch_df2_selector_walk_w32_vec8(
        d_top16_val, d_top16_idx, d_gate_f32, d_pred_cb_bf16, d_succ_cb_bf16,
        anchor_tok, M_slots, rank, use_selector, d_out_draft_toks, d_anchor_ptr, stream);
  } else {
    df2_selector_walk_kernel<<<1, 256, 0, stream>>>(
        d_top16_val, d_top16_idx, d_gate_f32, d_pred_cb_bf16, d_succ_cb_bf16,
        anchor_tok, M_slots, rank, use_selector, d_out_draft_toks, d_anchor_ptr);
  }
}

// ============================================================================
// Track 2: 2-Stage INT4-G16 Draft Head (Wave32 DPP FWHT-128/64 + 0-LDS Compute)
// ============================================================================

namespace {

template <int MASK>
__device__ __forceinline__ float df2_shfl_xor_f32(float a) {
#if defined(__HIP_PLATFORM_AMD__) && defined(__gfx1101__)
  const int ai = __float_as_int(a);
  if constexpr (MASK == 16) {
    return __int_as_float(
        __builtin_amdgcn_permlanex16(0, ai, 0x76543210u, 0xfedcba98u, false, true));
  } else {
    static_assert(MASK == 1 || MASK == 2 || MASK == 4 || MASK == 8,
                  "df2_shfl_xor_f32 DPP supports row_xmask 1,2,4,8");
    return __int_as_float(__builtin_amdgcn_update_dpp(0, ai, 0x160 | MASK, 0xF, 0xF, true));
  }
#else
  return __shfl_xor_sync(0xFFFFFFFFFFFFFFFFULL, a, MASK, 32);
#endif
}

template <int MASK>
__device__ __forceinline__ int32_t df2_shfl_xor_i32(int32_t ai) {
#if defined(__HIP_PLATFORM_AMD__) && defined(__gfx1101__)
  if constexpr (MASK == 16) {
    return __builtin_amdgcn_permlanex16(0, ai, 0x76543210u, 0xfedcba98u, false, true);
  } else {
    static_assert(MASK == 1 || MASK == 2 || MASK == 4 || MASK == 8,
                  "df2_shfl_xor_i32 DPP supports row_xmask 1,2,4,8");
    return __builtin_amdgcn_update_dpp(0, ai, 0x160 | MASK, 0xF, 0xF, true);
  }
#else
  return __shfl_xor_sync(0xFFFFFFFFFFFFFFFFULL, ai, MASK, 32);
#endif
}

// In-register Sylvester FWHT-128 / FWHT-64 across Wave32 lanes (NJ = HAD_BLK / 32).
// Exact end-multiply ordering matches MistVVK/XeStrata int4_fwht_in_reg<32, HAD_BLK>.
// LDS = 0 B, barriers = 0.
template <int HAD_BLK>
__device__ __forceinline__ void df2_int4_fwht_in_reg_w32(float (&v)[HAD_BLK / 32], int lane) {
  static_assert(HAD_BLK == 64 || HAD_BLK == 128, "HAD_BLK must be 64 or 128");
  constexpr int NJ = HAD_BLK / 32;
#pragma unroll
  for (int j = 0; j < NJ; ++j) {
    const float o = df2_shfl_xor_f32<1>(v[j]);
    v[j] = ((lane & 1) != 0) ? (o - v[j]) : (v[j] + o);
  }
#pragma unroll
  for (int j = 0; j < NJ; ++j) {
    const float o = df2_shfl_xor_f32<2>(v[j]);
    v[j] = ((lane & 2) != 0) ? (o - v[j]) : (v[j] + o);
  }
#pragma unroll
  for (int j = 0; j < NJ; ++j) {
    const float o = df2_shfl_xor_f32<4>(v[j]);
    v[j] = ((lane & 4) != 0) ? (o - v[j]) : (v[j] + o);
  }
#pragma unroll
  for (int j = 0; j < NJ; ++j) {
    const float o = df2_shfl_xor_f32<8>(v[j]);
    v[j] = ((lane & 8) != 0) ? (o - v[j]) : (v[j] + o);
  }
#pragma unroll
  for (int j = 0; j < NJ; ++j) {
    const float o = df2_shfl_xor_f32<16>(v[j]);
    v[j] = ((lane & 16) != 0) ? (o - v[j]) : (v[j] + o);
  }
  constexpr float inv_s = (HAD_BLK == 128) ? 0.08838834764831845f : 0.125f;
  if constexpr (NJ == 2) {
    const float a = v[0], b = v[1];
    v[0] = (a + b) * inv_s;
    v[1] = (a - b) * inv_s;
  } else {
#pragma unroll
    for (int j = 0; j < 4; j += 2) {
      const float a = v[j], b = v[j + 1];
      v[j] = a + b;
      v[j + 1] = a - b;
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const float a = v[j], b = v[j + 2];
      v[j] = (a + b) * inv_s;
      v[j + 2] = (a - b) * inv_s;
    }
  }
}

}  // namespace

// Stage 1: Wave32 FWHT-128/64 + per-16-group INT8 quantization (0 LDS, 0 barriers).
// Writes g-major transposed outputs indexed by slot = g * n_batch + m:
//   xq_out   : [n_groups, n_batch, 4] packed 4xint8 (16 B aligned per slot)
//   xsum_out : [n_groups, n_batch]    sum(qi) for exact Stage 2 (dot - 8 * xsum)
//   sx_out   : [n_groups, n_batch]    amax / 127.0f
template <int HAD_BLK>
__global__ void __launch_bounds__(128) df2_draft_head_int4_prep_w32_kernel(
    const float* __restrict__ x,
    const int8_t* __restrict__ signs,
    int32_t* __restrict__ xq_out,
    int32_t* __restrict__ xsum_out,
    float* __restrict__ sx_out,
    int n_in,
    int n_batch) {
  static_assert(HAD_BLK == 64 || HAD_BLK == 128, "HAD_BLK must be 64 or 128");
  constexpr int NSG = 128 / 32;            // 4 waves per block
  constexpr int NJ = HAD_BLK / 32;         // 2 (FWHT-64) or 4 (FWHT-128)
  constexpr int NG = HAD_BLK / kDf2Int4Group;

  const int lane = threadIdx.x & 31;
  const int wave = threadIdx.x >> 5;
  const int n_blk = n_in / HAD_BLK;
  const int sg_id = blockIdx.x * NSG + wave;
  if (sg_id >= n_batch * n_blk) return;

  const int m = sg_id / n_blk;
  const int blk = sg_id - m * n_blk;
  const int base = blk * HAD_BLK;
  const int g0 = blk * NG;

  float v[NJ];
  const float* xm = x + static_cast<size_t>(m) * static_cast<size_t>(n_in) + static_cast<size_t>(base);
#pragma unroll
  for (int j = 0; j < NJ; ++j) {
    const int off = j * 32 + lane;
    v[j] = xm[off] * static_cast<float>(signs[base + off]);
  }
  df2_int4_fwht_in_reg_w32<HAD_BLK>(v, lane);

#pragma unroll
  for (int j = 0; j < NJ; ++j) {
    // 16-lane sub-group reduction (pure DPP row_xmask 1,2,4,8; no permlanex16 needed).
    float amax = fabsf(v[j]);
    amax = fmaxf(amax, df2_shfl_xor_f32<1>(amax));
    amax = fmaxf(amax, df2_shfl_xor_f32<2>(amax));
    amax = fmaxf(amax, df2_shfl_xor_f32<4>(amax));
    amax = fmaxf(amax, df2_shfl_xor_f32<8>(amax));

    const float sx = amax * (1.0f / 127.0f);
    const float inv_sx = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    float qf = rintf(v[j] * inv_sx);
    qf = fminf(fmaxf(qf, -127.0f), 127.0f);
    const int32_t qi = static_cast<int32_t>(qf);

    int32_t qsum = qi;
    qsum += df2_shfl_xor_i32<1>(qsum);
    qsum += df2_shfl_xor_i32<2>(qsum);
    qsum += df2_shfl_xor_i32<4>(qsum);
    qsum += df2_shfl_xor_i32<8>(qsum);

    const uint32_t b0 = static_cast<uint32_t>(qi) & 0xFFu;
    const uint32_t b1 = static_cast<uint32_t>(df2_shfl_xor_i32<1>(static_cast<int32_t>(b0)));
    const uint32_t b2 = static_cast<uint32_t>(df2_shfl_xor_i32<2>(static_cast<int32_t>(b0)));
    const uint32_t b3 = static_cast<uint32_t>(df2_shfl_xor_i32<2>(static_cast<int32_t>(b1)));

    const int g = g0 + j * 2 + (lane >> 4);
    const size_t slot = static_cast<size_t>(g) * static_cast<size_t>(n_batch) + static_cast<size_t>(m);
    if ((lane & 3) == 0) {
      const uint32_t pack4 = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
      xq_out[slot * 4ULL + static_cast<size_t>((lane & 15) >> 2)] = static_cast<int32_t>(pack4);
    }
    if ((lane & 15) == 0) {
      sx_out[slot] = sx;
      xsum_out[slot] = qsum;
    }
  }
}

// Stage 2: 0-LDS, 0-barrier, 2-column-per-thread INT4-G16 DP4a GEMM (Wave32, SCR = 0 B).
// Each thread computes (col0, col0 + 128) to halve activation load instructions.
// Uses existing sudot4_ss_df2 (which emits __builtin_amdgcn_sudot4 on __HIP_PLATFORM_AMD__).
template <int M_EXACT>
__global__ void __launch_bounds__(128) df2_draft_head_int4_prepped_w32_kernel(
    const uint32_t* __restrict__ q_pack,
    const uint16_t* __restrict__ u_pack,
    const float* __restrict__ d_row,
    const int32_t* __restrict__ xq_in,
    const int32_t* __restrict__ xsum_in,
    const float* __restrict__ sx_in,
    float* __restrict__ out,
    int n_in,
    int64_t n_out,
    int64_t stride_n) {
  static_assert(M_EXACT >= 2 && M_EXACT <= kDf2Int4MaxBatch, "M_EXACT must be in [2, 8]");
  constexpr int WG = 128;

  const int lid = threadIdx.x;
  const int64_t col0 = static_cast<int64_t>(blockIdx.x) * (2 * WG) + lid;
  const int64_t col1 = col0 + WG;
  const bool v0 = (col0 < n_out);
  const bool v1 = (col1 < n_out);
  if (!v0 && !v1) return;

  float acc0[M_EXACT];
  float acc1[M_EXACT];
#pragma unroll
  for (int m = 0; m < M_EXACT; ++m) {
    acc0[m] = 0.0f;
    acc1[m] = 0.0f;
  }

  const size_t stride = static_cast<size_t>(stride_n);
  const uint32_t* qp0 = v0 ? (q_pack + static_cast<size_t>(col0)) : q_pack;
  const uint32_t* qp1 = v1 ? (q_pack + static_cast<size_t>(col1)) : q_pack;
  const uint16_t* up0 = v0 ? (u_pack + static_cast<size_t>(col0)) : u_pack;
  const uint16_t* up1 = v1 ? (u_pack + static_cast<size_t>(col1)) : u_pack;
  const int4* xq4 = reinterpret_cast<const int4*>(xq_in);
  const int n_h = n_in / 64;

  for (int h = 0; h < n_h; ++h) {
    const uint32_t u4_0 = v0 ? static_cast<uint32_t>(*up0) : 0u;
    const uint32_t u4_1 = v1 ? static_cast<uint32_t>(*up1) : 0u;
    up0 += stride;
    up1 += stride;

#pragma unroll
    for (int g4 = 0; g4 < 4; ++g4) {
      const int g = h * 4 + g4;
      const float ug0 = static_cast<float>(((u4_0 >> (4 * g4)) & 0xFu) + 1u);
      const float ug1 = static_cast<float>(((u4_1 >> (4 * g4)) & 0xFu) + 1u);

      const uint32_t wa0 = v0 ? *qp0 : 0u;
      qp0 += stride;
      const uint32_t wb0 = v0 ? *qp0 : 0u;
      qp0 += stride;
      const uint32_t wa1 = v1 ? *qp1 : 0u;
      qp1 += stride;
      const uint32_t wb1 = v1 ? *qp1 : 0u;
      qp1 += stride;

      const int32_t qa0_0 = static_cast<int32_t>(wa0 & 0x0F0F0F0Fu);
      const int32_t qa1_0 = static_cast<int32_t>((wa0 >> 4) & 0x0F0F0F0Fu);
      const int32_t qb0_0 = static_cast<int32_t>(wb0 & 0x0F0F0F0Fu);
      const int32_t qb1_0 = static_cast<int32_t>((wb0 >> 4) & 0x0F0F0F0Fu);
      const int32_t qa0_1 = static_cast<int32_t>(wa1 & 0x0F0F0F0Fu);
      const int32_t qa1_1 = static_cast<int32_t>((wa1 >> 4) & 0x0F0F0F0Fu);
      const int32_t qb0_1 = static_cast<int32_t>(wb1 & 0x0F0F0F0Fu);
      const int32_t qb1_1 = static_cast<int32_t>((wb1 >> 4) & 0x0F0F0F0Fu);

      const size_t g_off = static_cast<size_t>(g) * static_cast<size_t>(M_EXACT);
#pragma unroll
      for (int m = 0; m < M_EXACT; ++m) {
        const size_t slot = g_off + static_cast<size_t>(m);
        const int4 xv = xq4[slot];
        const int32_t xsum = xsum_in[slot];
        const float sx = sx_in[slot];
        if (v0) {
          int32_t dot0 = 0;
          dot0 = sudot4_ss_df2(qa0_0, xv.x, dot0);
          dot0 = sudot4_ss_df2(qa1_0, xv.y, dot0);
          dot0 = sudot4_ss_df2(qb0_0, xv.z, dot0);
          dot0 = sudot4_ss_df2(qb1_0, xv.w, dot0);
          dot0 -= 8 * xsum;  // exact: sum((w_u4 - 8) * x_i8)
          acc0[m] = fmaf(static_cast<float>(dot0) * sx, ug0, acc0[m]);
        }
        if (v1) {
          int32_t dot1 = 0;
          dot1 = sudot4_ss_df2(qa0_1, xv.x, dot1);
          dot1 = sudot4_ss_df2(qa1_1, xv.y, dot1);
          dot1 = sudot4_ss_df2(qb0_1, xv.z, dot1);
          dot1 = sudot4_ss_df2(qb1_1, xv.w, dot1);
          dot1 -= 8 * xsum;  // exact: sum((w_u4 - 8) * x_i8)
          acc1[m] = fmaf(static_cast<float>(dot1) * sx, ug1, acc1[m]);
        }
      }
    }
  }

  if (v0) {
    const float d0 = d_row[col0];
#pragma unroll
    for (int m = 0; m < M_EXACT; ++m) {
      out[static_cast<size_t>(m) * static_cast<size_t>(n_out) + static_cast<size_t>(col0)] =
          acc0[m] * d0;
    }
  }
  if (v1) {
    const float d1 = d_row[col1];
#pragma unroll
    for (int m = 0; m < M_EXACT; ++m) {
      out[static_cast<size_t>(m) * static_cast<size_t>(n_out) + static_cast<size_t>(col1)] =
          acc1[m] * d1;
    }
  }
}

bool launch_df2_draft_head_int4_g16(
    const uint32_t* d_q_pack,
    const uint16_t* d_u_pack,
    const float* d_d_row,
    const int8_t* d_signs,
    const float* d_x,
    float* d_out,
    int n_in,
    int64_t n_out,
    int64_t stride_n,
    int n_batch,
    const Df2Int4G16Scratch& scratch,
    hipStream_t stream) {
  if (n_out <= 0 || stride_n < n_out || n_batch < 2 || n_batch > kDf2Int4MaxBatch) return false;
  const int had_blk = ((n_in % kDf2Int4HadBlock128) == 0) ? kDf2Int4HadBlock128
                    : ((n_in % kDf2Int4HadBlock64) == 0)  ? kDf2Int4HadBlock64
                                                          : 0;
  if (had_blk == 0 || !scratch.valid(n_in, n_batch)) return false;

  const int total_sg = n_batch * (n_in / had_blk);
  const int prep_groups = (total_sg + 3) / 4;  // 4 waves (128 threads) per WG
  if (had_blk == kDf2Int4HadBlock128) {
    df2_draft_head_int4_prep_w32_kernel<128><<<prep_groups, 128, 0, stream>>>(
        d_x, d_signs, scratch.d_xq, scratch.d_xsum, scratch.d_sx, n_in, n_batch);
  } else {
    df2_draft_head_int4_prep_w32_kernel<64><<<prep_groups, 128, 0, stream>>>(
        d_x, d_signs, scratch.d_xq, scratch.d_xsum, scratch.d_sx, n_in, n_batch);
  }

  const dim3 grid(static_cast<unsigned int>((n_out + 255) / 256));
  switch (n_batch) {
    case 2: df2_draft_head_int4_prepped_w32_kernel<2><<<grid, 128, 0, stream>>>(d_q_pack, d_u_pack, d_d_row, scratch.d_xq, scratch.d_xsum, scratch.d_sx, d_out, n_in, n_out, stride_n); return true;
    case 3: df2_draft_head_int4_prepped_w32_kernel<3><<<grid, 128, 0, stream>>>(d_q_pack, d_u_pack, d_d_row, scratch.d_xq, scratch.d_xsum, scratch.d_sx, d_out, n_in, n_out, stride_n); return true;
    case 4: df2_draft_head_int4_prepped_w32_kernel<4><<<grid, 128, 0, stream>>>(d_q_pack, d_u_pack, d_d_row, scratch.d_xq, scratch.d_xsum, scratch.d_sx, d_out, n_in, n_out, stride_n); return true;
    case 5: df2_draft_head_int4_prepped_w32_kernel<5><<<grid, 128, 0, stream>>>(d_q_pack, d_u_pack, d_d_row, scratch.d_xq, scratch.d_xsum, scratch.d_sx, d_out, n_in, n_out, stride_n); return true;
    case 6: df2_draft_head_int4_prepped_w32_kernel<6><<<grid, 128, 0, stream>>>(d_q_pack, d_u_pack, d_d_row, scratch.d_xq, scratch.d_xsum, scratch.d_sx, d_out, n_in, n_out, stride_n); return true;
    case 7: df2_draft_head_int4_prepped_w32_kernel<7><<<grid, 128, 0, stream>>>(d_q_pack, d_u_pack, d_d_row, scratch.d_xq, scratch.d_xsum, scratch.d_sx, d_out, n_in, n_out, stride_n); return true;
    case 8: df2_draft_head_int4_prepped_w32_kernel<8><<<grid, 128, 0, stream>>>(d_q_pack, d_u_pack, d_d_row, scratch.d_xq, scratch.d_xsum, scratch.d_sx, d_out, n_in, n_out, stride_n); return true;
    default: return false;
  }
}

// Active DFlash2 INT4-G16 dispatch hook (caller-owned scratch, zero capture alloc, SCR=0 B).
inline bool dispatch_df2_draft_head_int4_g16_runtime(
    const uint32_t* d_q_pack,
    const uint16_t* d_u_pack,
    const float* d_d_row,
    const int8_t* d_signs,
    const float* d_x,
    float* d_out,
    int n_in,
    int64_t n_out,
    int64_t stride_n,
    int n_batch,
    const Df2Int4G16Scratch& scratch,
    hipStream_t stream) {
  return launch_df2_draft_head_int4_g16_if_enabled(
      d_q_pack, d_u_pack, d_d_row, d_signs, d_x, d_out,
      n_in, n_out, stride_n, n_batch, scratch, stream);
}

[[nodiscard]] inline constexpr Df2OccupancyAudit df2_int4_occupancy_probe_gfx1101() noexcept {
  return df2_audit_gfx1101_occupancy(64, 8192, 0, 128);
}

[[nodiscard]] inline bool df2_w7_draft_route_enabled_gfx1101() noexcept {
  return strata::glimmer::w7_hotpath::route_enabled(
      strata::glimmer::w7_hotpath::W7RouteId::kDraftDf2Q4kSwigluW6);
}


// ============================================================================
// Experimental: IQ3_XXS signed-grid x Q8_1 int8 WMMA M<=16 fused gate+up+SiLU
// Opt-in STRATA_GLIMMER_IQ3_I8_WMMA=1.
// - Signed 4096-entry grid table (grid_index<<4 | sign_nibble) -> 4 int8 weights
//   LDS 16 KiB, 0 sign-mask instructions, 0 FP16 multiply instructions.
// - int8 WMMA (A=signed Q8_1 activations, B=signed grid weights); per-ib32
//   FP32 rescale by weight block scale * activation block scale.
// ============================================================================
__device__ uint32_t g_iq3_signed_grid[4096];

using iq3_i8x16_t  = int32_t __attribute__((ext_vector_type(4)));
using iq3_i32x8_t  = int32_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ iq3_i8x16_t iq3_i8_shfl_xor16(iq3_i8x16_t v) {
  union { iq3_i8x16_t f; int32_t u[4]; } src, dst;
  src.f = v;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    dst.u[i] = static_cast<int32_t>(__builtin_amdgcn_permlanex16(
        static_cast<int>(src.u[i]), static_cast<int>(src.u[i]),
        0x76543210u, 0xfedcba98u, false, false));
#else
    dst.u[i] = static_cast<int32_t>(__shfl_xor(static_cast<int>(src.u[i]), 16, 32));
#endif
  }
  return dst.f;
}

__device__ __forceinline__ iq3_i8x16_t iq3_i8_load_frag_lds(const int8_t* ptr) {
  union { uint4 u; iq3_i8x16_t f; } v;
  v.u = *reinterpret_cast<const uint4*>(ptr);
  return v.f;
}

__device__ __forceinline__ iq3_i8x16_t iq3_i8_decode_fragment(
    uint32_t q3_half, uint32_t aux32, int is_hi, const uint32_t* s_grid) {
  union { iq3_i8x16_t f; uint32_t u[4]; } out;
  const int l0 = is_hi * 2;
  const uint32_t s7_0 = (aux32 >> (7 * l0)) & 0x7FU;
  const uint32_t sg0 = s7_0 | ((static_cast<uint32_t>(__popc(s7_0)) & 1U) << 7);
  const uint32_t s7_1 = (aux32 >> (7 * (l0 + 1))) & 0x7FU;
  const uint32_t sg1 = s7_1 | ((static_cast<uint32_t>(__popc(s7_1)) & 1U) << 7);
  out.u[0] = s_grid[((((q3_half      ) & 0xFFU) << 4) | (sg0 & 0x0FU))];
  out.u[1] = s_grid[((((q3_half >>  8) & 0xFFU) << 4) | (sg0 >> 4))];
  out.u[2] = s_grid[((((q3_half >> 16) & 0xFFU) << 4) | (sg1 & 0x0FU))];
  out.u[3] = s_grid[((((q3_half >> 24) & 0xFFU) << 4) | (sg1 >> 4))];
  return out.f;
}

__device__ __forceinline__ iq3_i32x8_t iq3_i8_wmma(
    iq3_i8x16_t a, iq3_i8x16_t b, iq3_i32x8_t c) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
  return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
#else
  (void)a; (void)b; return c;
#endif
}

__global__ void __launch_bounds__(128)
glimmer_quantize_f16_to_i8_packed_kernel(
    const uint16_t* __restrict__ X,
    int8_t* __restrict__ Q,
    float* __restrict__ S,
    int M, int K) {
  const int blk = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.y) +
                  static_cast<int>(threadIdx.y);
  const int m = static_cast<int>(blockIdx.y);
  const int lane = static_cast<int>(threadIdx.x);
  const int nb32 = K >> 5;
  if (blk >= nb32 || m >= M) return;
  const float v = __half2float(__ushort_as_half(
      X[static_cast<size_t>(m) * K + blk * 32 + lane]));
  float amax = fabsf(v);
  amax = warp_max32(amax);
  const float d = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
  const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
  int q = __float2int_rn(v * id);
  q = q < -127 ? -127 : (q > 127 ? 127 : q);
  Q[static_cast<size_t>(m) * K + blk * 32 + lane] = static_cast<int8_t>(q);
  if (lane == 0) S[static_cast<size_t>(blk) * M + m] = d;
}

__global__ void __launch_bounds__(128, 3)
glimmer_wmma_iq3xxs_i8_fused_gu_silu_kernel(
    const uint8_t* __restrict__ Wg,
    const uint8_t* __restrict__ Wu,
    const int8_t* __restrict__ Xq,
    const float* __restrict__ Xs,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    int8_t* __restrict__ out_q8,
    float* __restrict__ out_scale,
    int M, int N, int K) {
  __shared__ __align__(16) uint32_t s_grid[4096];
  __shared__ __align__(16) int8_t s_X[16][272];
  __shared__ __align__(16) union {
    float dx[8][2][8];
    float amax[4][16];
  } s_aux;
  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int is_hi = lane >> 4;
  const int k0_off = is_hi ? 16 : 0;
  const int k1_off = is_hi ? 0 : 16;

  // Copy host-built signed grid table (16 KiB) into LDS.
  {
    const uint4* gsrc = reinterpret_cast<const uint4*>(g_iq3_signed_grid);
    uint4* gdst = reinterpret_cast<uint4*>(s_grid);
    for (int i = tid; i < 1024; i += 128) gdst[i] = gsrc[i];
  }

  const int grp = static_cast<int>(blockIdx.x) * 4 + wave;
  const int u_grp = __builtin_amdgcn_readfirstlane(grp);
  const bool grp_valid = (u_grp * 16 < N);
  const int n_row = u_grp * 16 + lane16;
  const int nb = K >> 8;
  const uint8_t* wg_grp = grp_valid ? (Wg + static_cast<size_t>(u_grp) * nb * 1568ULL) : nullptr;
  const uint8_t* wu_grp = grp_valid ? (Wu + static_cast<size_t>(u_grp) * nb * 1568ULL) : nullptr;

  float8_t acc_g = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float8_t acc_u = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  for (int kb = 0; kb < nb; ++kb) {
    const int k_base = kb * 256;
    // Load int8 activation rows for this 256-K block.
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = tid + it * 128;       // 0..255 uint4 chunks
      const int r = idx >> 4;               // 0..15 token row
      const int c = (idx & 15) << 4;        // byte column
      uint4 v = {0u, 0u, 0u, 0u};
      if (r < M) v = *reinterpret_cast<const uint4*>(Xq + static_cast<size_t>(r) * K + k_base + c);
      *reinterpret_cast<uint4*>(&s_X[r][c]) = v;
    }
    // Load transposed per-ib32 activation scales [ib][parity][vg].
    {
      const int ib = tid >> 4;    // 0..7
      const int m = tid & 15;     // 0..15
      float sc = 0.0f;
      if (m < M) sc = Xs[static_cast<size_t>(kb * 8 + ib) * M + m];
      s_aux.dx[ib][m & 1][m >> 1] = sc;
    }
    __syncthreads();

    if (grp_valid) {
      const uint8_t* tileg = wg_grp + static_cast<size_t>(kb) * 1568ULL;
      const uint8_t* tileu = wu_grp + static_cast<size_t>(kb) * 1568ULL;
      const float dg = __half2float(__ushort_as_half(
          reinterpret_cast<const uint16_t*>(tileg)[lane16]));
      const float du = __half2float(__ushort_as_half(
          reinterpret_cast<const uint16_t*>(tileu)[lane16]));
      const float dg_q = dg * 0.25f;
      const float dg_h = dg * 0.5f;
      const float du_q = du * 0.25f;
      const float du_h = du * 0.5f;
      const uint32_t* scg_arr = reinterpret_cast<const uint32_t*>(tileg + 32);
      const uint32_t* scu_arr = reinterpret_cast<const uint32_t*>(tileu + 32);
      const uint32_t* q3g_arr = reinterpret_cast<const uint32_t*>(tileg + 544);
      const uint32_t* q3u_arr = reinterpret_cast<const uint32_t*>(tileu + 544);

#pragma unroll
      for (int ib32 = 0; ib32 < 8; ++ib32) {
        const uint32_t auxg = scg_arr[ib32 * 16 + lane16];
        const uint32_t auxu = scu_arr[ib32 * 16 + lane16];
        const uint32_t qg_half = q3g_arr[ib32 * 32 + lane];
        const uint32_t qu_half = q3u_arr[ib32 * 32 + lane];
        const float dbg = fmaf(dg_h, static_cast<float>(auxg >> 28), dg_q);
        const float dbu = fmaf(du_h, static_cast<float>(auxu >> 28), du_q);

        const iq3_i8x16_t a0 = iq3_i8_load_frag_lds(&s_X[lane16][ib32 * 32 + k0_off]);
        const iq3_i8x16_t a1 = iq3_i8_load_frag_lds(&s_X[lane16][ib32 * 32 + k1_off]);
        const float4 dx0 = *reinterpret_cast<const float4*>(&s_aux.dx[ib32][is_hi][0]);
        const float4 dx1 = *reinterpret_cast<const float4*>(&s_aux.dx[ib32][is_hi][4]);
        const float dxv[8] = {dx0.x, dx0.y, dx0.z, dx0.w, dx1.x, dx1.y, dx1.z, dx1.w};

        // Serialize gate then up fragment lifetimes to cut peak VGPR pressure.
        {
          const iq3_i8x16_t bg_own = iq3_i8_decode_fragment(qg_half, auxg, is_hi, s_grid);
          iq3_i32x8_t ig = {0, 0, 0, 0, 0, 0, 0, 0};
          ig = iq3_i8_wmma(a0, bg_own, ig);
          const iq3_i8x16_t bg_oth = iq3_i8_shfl_xor16(bg_own);
          ig = iq3_i8_wmma(a1, bg_oth, ig);
#pragma unroll
          for (int vg = 0; vg < 8; ++vg) {
            acc_g[vg] = fmaf(static_cast<float>(ig[vg]), dbg * dxv[vg], acc_g[vg]);
          }
        }
        {
          const iq3_i8x16_t bu_own = iq3_i8_decode_fragment(qu_half, auxu, is_hi, s_grid);
          iq3_i32x8_t iu = {0, 0, 0, 0, 0, 0, 0, 0};
          iu = iq3_i8_wmma(a0, bu_own, iu);
          const iq3_i8x16_t bu_oth = iq3_i8_shfl_xor16(bu_own);
          iu = iq3_i8_wmma(a1, bu_oth, iu);
#pragma unroll
          for (int vg = 0; vg < 8; ++vg) {
            acc_u[vg] = fmaf(static_cast<float>(iu[vg]), dbu * dxv[vg], acc_u[vg]);
          }
        }
      }
    }
    if (kb + 1 < nb || out_q8 != nullptr) __syncthreads();
  }

  if (out_q8 != nullptr && out_scale != nullptr) {
    float v_buf[8];
#pragma unroll
    for (int vg = 0; vg < 8; ++vg) {
      const int gm = vg * 2 + is_hi;
      float v = 0.0f;
      if (n_row < N && gm < M) {
        const float g = acc_g[vg];
        const float u = acc_u[vg];
        v = (g / (1.0f + expf(-g))) * u;
        const size_t idx = static_cast<size_t>(gm) * N + n_row;
        if (out_f32) out_f32[idx] = v;
        if (out_f16) out_f16[idx] = __half_as_ushort(__float2half(v));
      }
      v_buf[vg] = v;
      float amax16 = fabsf(v);
      amax16 = fmaxf(amax16, __shfl_xor(amax16, 8, 32));
      amax16 = fmaxf(amax16, __shfl_xor(amax16, 4, 32));
      amax16 = fmaxf(amax16, __shfl_xor(amax16, 2, 32));
      amax16 = fmaxf(amax16, __shfl_xor(amax16, 1, 32));
      if (lane16 == 0 && gm < M) {
        s_aux.amax[wave][gm] = amax16;
      }
    }
    __syncthreads();
    const int blk = static_cast<int>(blockIdx.x) * 2 + (wave >> 1);
#pragma unroll
    for (int vg = 0; vg < 8; ++vg) {
      const int gm = vg * 2 + is_hi;
      if (gm < M) {
        const float amax32 = fmaxf(s_aux.amax[wave][gm], s_aux.amax[wave ^ 1][gm]);
        const float d = (amax32 > 0.0f) ? (amax32 / 127.0f) : 0.0f;
        const float id = (amax32 > 0.0f) ? (127.0f / amax32) : 0.0f;
        int q = __float2int_rn(v_buf[vg] * id);
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
        if (n_row < N) {
          out_q8[static_cast<size_t>(gm) * N + n_row] = static_cast<int8_t>(q);
        }
        if ((wave & 1) == 0 && lane16 == 0 && (blk * 32 < N)) {
          out_scale[static_cast<size_t>(blk) * M + gm] = d;
        }
      }
    }
  } else if (n_row < N) {
#pragma unroll
    for (int vg = 0; vg < 8; ++vg) {
      const int gm = vg * 2 + is_hi;
      if (gm < M) {
        const float g = acc_g[vg];
        const float u = acc_u[vg];
        const float v = (g / (1.0f + expf(-g))) * u;
        const size_t idx = static_cast<size_t>(gm) * N + n_row;
        if (out_f32) out_f32[idx] = v;
        if (out_f16) out_f16[idx] = __half_as_ushort(__float2half(v));
      }
    }
  }
}

__global__ void init_iq3_signed_grid_kernel() {
  const int base = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                   static_cast<int>(threadIdx.x);
  if (base >= 256) return;
  const uint32_t g = iq3xxs_grid[base];
#pragma unroll
  for (uint32_t s = 0; s < 16U; ++s) {
    const uint32_t ones = (s * 0x00204081U) & 0x01010101U;
    const uint32_t mask = ones * 0xFFU;
    g_iq3_signed_grid[(base << 4) | static_cast<int>(s)] = (g ^ mask) + ones;
  }
}

void init_iq3_signed_grid() {
  static bool done = false;
  if (done) return;
  done = true;
#if defined(__HIPCC__) || defined(STRATA_ENABLE_HIP)
  init_iq3_signed_grid_kernel<<<1, 256>>>();
  (void)hipDeviceSynchronize();
#endif
}

void launch_quantize_f16_to_i8_packed(
    const uint16_t* d_x_f16, int8_t* d_q, float* d_scale,
    int M, int K, hipStream_t stream) {
  const int nb32 = K >> 5;
  dim3 block(32, 4);
  dim3 grid((nb32 + 3) / 4, M);
  glimmer_quantize_f16_to_i8_packed_kernel<<<grid, block, 0, stream>>>(
      d_x_f16, d_q, d_scale, M, K);
}

void launch_gemm_wmma_iq3xxs_i8_fused_gate_up_silu(
    const uint8_t* d_w_gate, const uint8_t* d_w_up,
    const int8_t* d_xq8, const float* d_xscale,
    float* d_out_f32, uint16_t* d_out_f16,
    int M, int N, int K, hipStream_t stream,
    int8_t* d_out_q8, float* d_out_scale) {
  dim3 grid((N + 63) / 64, 1);
  glimmer_wmma_iq3xxs_i8_fused_gu_silu_kernel<<<grid, 128, 0, stream>>>(
      d_w_gate, d_w_up, d_xq8, d_xscale, d_out_f32, d_out_f16,
      d_out_q8, d_out_scale, M, N, K);
}


__global__ void __launch_bounds__(128, 2)
glimmer_wmma_iq3xxs_i8_kernel(
    const uint8_t* __restrict__ W,
    const int8_t* __restrict__ Xq,
    const float* __restrict__ Xs,
    float* __restrict__ Y,
    int M, int N, int K) {
  __shared__ __align__(16) uint32_t s_grid[4096];
  __shared__ __align__(16) int8_t s_X[2][16][272];
  __shared__ __align__(16) float s_dx[2][8][2][8];
  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int is_hi = lane >> 4;
  const int k0_off = is_hi ? 16 : 0;
  const int k1_off = is_hi ? 0 : 16;
  {
    const uint4* gsrc = reinterpret_cast<const uint4*>(g_iq3_signed_grid);
    uint4* gdst = reinterpret_cast<uint4*>(s_grid);
    for (int i = tid; i < 1024; i += 128) gdst[i] = gsrc[i];
  }
  const int grp = static_cast<int>(blockIdx.x) * 4 + wave;
  const int u_grp = __builtin_amdgcn_readfirstlane(grp);
  const bool grp_valid = (u_grp * 16 < N);
  const int n_row = u_grp * 16 + lane16;
  const int nb = K >> 8;
  const uint8_t* w_grp = grp_valid ? (W + static_cast<size_t>(u_grp) * nb * 1568ULL) : nullptr;
  float8_t acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float8_t acc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  const int nb_pairs = nb & ~1;
  for (int kbp = 0; kbp < nb_pairs; kbp += 2) {
#pragma unroll
    for (int sp = 0; sp < 2; ++sp) {
      const int kb_cur = kbp + sp;
      const int k_base = kb_cur * 256;
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int idx = tid + it * 128;
        const int r = idx >> 4;
        const int c = (idx & 15) << 4;
        uint4 v = {0u, 0u, 0u, 0u};
        if (r < M) v = *reinterpret_cast<const uint4*>(Xq + static_cast<size_t>(r) * K + k_base + c);
        *reinterpret_cast<uint4*>(&s_X[sp][r][c]) = v;
      }
      {
        const int ib = tid >> 4;
        const int m = tid & 15;
        float sc = 0.0f;
        if (m < M) sc = Xs[static_cast<size_t>(kb_cur * 8 + ib) * M + m];
        s_dx[sp][ib][m & 1][m >> 1] = sc;
      }
    }
    __syncthreads();

    if (grp_valid) {
      const uint8_t* tile0 = w_grp + static_cast<size_t>(kbp) * 1568ULL;
      const uint8_t* tile1 = tile0 + 1568ULL;
      const float d0 = __half2float(__ushort_as_half(
          reinterpret_cast<const uint16_t*>(tile0)[lane16]));
      const float d1 = __half2float(__ushort_as_half(
          reinterpret_cast<const uint16_t*>(tile1)[lane16]));
      const float d0_q = d0 * 0.25f;
      const float d0_h = d0 * 0.5f;
      const float d1_q = d1 * 0.25f;
      const float d1_h = d1 * 0.5f;
      const uint32_t* sc0 = reinterpret_cast<const uint32_t*>(tile0 + 32);
      const uint32_t* sc1 = reinterpret_cast<const uint32_t*>(tile1 + 32);
      const uint32_t* q30 = reinterpret_cast<const uint32_t*>(tile0 + 544);
      const uint32_t* q31 = reinterpret_cast<const uint32_t*>(tile1 + 544);
#pragma unroll
      for (int ib32 = 0; ib32 < 8; ++ib32) {
        const uint32_t aux0 = sc0[ib32 * 16 + lane16];
        const uint32_t aux1 = sc1[ib32 * 16 + lane16];
        const uint32_t q0 = q30[ib32 * 32 + lane];
        const uint32_t q1 = q31[ib32 * 32 + lane];
        const float db0 = fmaf(d0_h, static_cast<float>(aux0 >> 28), d0_q);
        const float db1 = fmaf(d1_h, static_cast<float>(aux1 >> 28), d1_q);
        {
          const iq3_i8x16_t b0_own = iq3_i8_decode_fragment(q0, aux0, is_hi, s_grid);
          const iq3_i8x16_t a00 = iq3_i8_load_frag_lds(&s_X[0][lane16][ib32 * 32 + k0_off]);
          iq3_i32x8_t iv0 = {0, 0, 0, 0, 0, 0, 0, 0};
          iv0 = iq3_i8_wmma(a00, b0_own, iv0);
          const iq3_i8x16_t b0_oth = iq3_i8_shfl_xor16(b0_own);
          const iq3_i8x16_t a01 = iq3_i8_load_frag_lds(&s_X[0][lane16][ib32 * 32 + k1_off]);
          iv0 = iq3_i8_wmma(a01, b0_oth, iv0);
          const float4 dx00 = *reinterpret_cast<const float4*>(&s_dx[0][ib32][is_hi][0]);
          const float4 dx01 = *reinterpret_cast<const float4*>(&s_dx[0][ib32][is_hi][4]);
          const float dxv0[8] = {dx00.x, dx00.y, dx00.z, dx00.w, dx01.x, dx01.y, dx01.z, dx01.w};
#pragma unroll
          for (int vg = 0; vg < 8; ++vg) {
            acc0[vg] = fmaf(static_cast<float>(iv0[vg]), db0 * dxv0[vg], acc0[vg]);
          }
        }
        {
          const iq3_i8x16_t b1_own = iq3_i8_decode_fragment(q1, aux1, is_hi, s_grid);
          const iq3_i8x16_t a10 = iq3_i8_load_frag_lds(&s_X[1][lane16][ib32 * 32 + k0_off]);
          iq3_i32x8_t iv1 = {0, 0, 0, 0, 0, 0, 0, 0};
          iv1 = iq3_i8_wmma(a10, b1_own, iv1);
          const iq3_i8x16_t b1_oth = iq3_i8_shfl_xor16(b1_own);
          const iq3_i8x16_t a11 = iq3_i8_load_frag_lds(&s_X[1][lane16][ib32 * 32 + k1_off]);
          iv1 = iq3_i8_wmma(a11, b1_oth, iv1);
          const float4 dx10 = *reinterpret_cast<const float4*>(&s_dx[1][ib32][is_hi][0]);
          const float4 dx11 = *reinterpret_cast<const float4*>(&s_dx[1][ib32][is_hi][4]);
          const float dxv1[8] = {dx10.x, dx10.y, dx10.z, dx10.w, dx11.x, dx11.y, dx11.z, dx11.w};
#pragma unroll
          for (int vg = 0; vg < 8; ++vg) {
            acc1[vg] = fmaf(static_cast<float>(iv1[vg]), db1 * dxv1[vg], acc1[vg]);
          }
        }
      }
    }
    if (kbp + 2 < nb_pairs || (nb & 1)) __syncthreads();
  }

  if (nb & 1) {
    const int kb = nb - 1;
    const int k_base = kb * 256;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = tid + it * 128;
      const int r = idx >> 4;
      const int c = (idx & 15) << 4;
      uint4 v = {0u, 0u, 0u, 0u};
      if (r < M) v = *reinterpret_cast<const uint4*>(Xq + static_cast<size_t>(r) * K + k_base + c);
      *reinterpret_cast<uint4*>(&s_X[0][r][c]) = v;
    }
    {
      const int ib = tid >> 4;
      const int m = tid & 15;
      float sc = 0.0f;
      if (m < M) sc = Xs[static_cast<size_t>(kb * 8 + ib) * M + m];
      s_dx[0][ib][m & 1][m >> 1] = sc;
    }
    __syncthreads();
    if (grp_valid) {
      const uint8_t* tile = w_grp + static_cast<size_t>(kb) * 1568ULL;
      const float d = __half2float(__ushort_as_half(
          reinterpret_cast<const uint16_t*>(tile)[lane16]));
      const float d_q = d * 0.25f;
      const float d_h = d * 0.5f;
      const uint32_t* sc_arr = reinterpret_cast<const uint32_t*>(tile + 32);
      const uint32_t* q3_arr = reinterpret_cast<const uint32_t*>(tile + 544);
#pragma unroll
      for (int ib32 = 0; ib32 < 8; ++ib32) {
        const uint32_t aux = sc_arr[ib32 * 16 + lane16];
        const uint32_t q3_half = q3_arr[ib32 * 32 + lane];
        const float db = fmaf(d_h, static_cast<float>(aux >> 28), d_q);
        const iq3_i8x16_t b_own = iq3_i8_decode_fragment(q3_half, aux, is_hi, s_grid);
        const iq3_i8x16_t a0 = iq3_i8_load_frag_lds(&s_X[0][lane16][ib32 * 32 + k0_off]);
        iq3_i32x8_t iv = {0, 0, 0, 0, 0, 0, 0, 0};
        iv = iq3_i8_wmma(a0, b_own, iv);
        const iq3_i8x16_t b_oth = iq3_i8_shfl_xor16(b_own);
        const iq3_i8x16_t a1 = iq3_i8_load_frag_lds(&s_X[0][lane16][ib32 * 32 + k1_off]);
        iv = iq3_i8_wmma(a1, b_oth, iv);
        const float4 dx0 = *reinterpret_cast<const float4*>(&s_dx[0][ib32][is_hi][0]);
        const float4 dx1 = *reinterpret_cast<const float4*>(&s_dx[0][ib32][is_hi][4]);
        const float dxv[8] = {dx0.x, dx0.y, dx0.z, dx0.w, dx1.x, dx1.y, dx1.z, dx1.w};
#pragma unroll
        for (int vg = 0; vg < 8; ++vg) {
          acc0[vg] = fmaf(static_cast<float>(iv[vg]), db * dxv[vg], acc0[vg]);
        }
      }
    }
  }

  if (n_row < N) {
#pragma unroll
    for (int vg = 0; vg < 8; ++vg) {
      const int gm = vg * 2 + is_hi;
      if (gm < M) Y[static_cast<size_t>(gm) * N + n_row] = acc0[vg] + acc1[vg];
    }
  }
}

__global__ void __launch_bounds__(128, 3)
glimmer_wmma_iq3xxs_i8_pair_kernel(
    const uint8_t* __restrict__ W0,
    const uint8_t* __restrict__ W1,
    const int8_t* __restrict__ Xq,
    const float* __restrict__ Xs,
    float* __restrict__ Y0,
    float* __restrict__ Y1,
    int M, int N, int K) {
  __shared__ __align__(16) uint32_t s_grid[4096];
  __shared__ __align__(16) int8_t s_X[16][272];
  __shared__ __align__(16) float s_dx[8][2][8];
  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int is_hi = lane >> 4;
  const int k0_off = is_hi ? 16 : 0;
  const int k1_off = is_hi ? 0 : 16;
  {
    const uint4* gsrc = reinterpret_cast<const uint4*>(g_iq3_signed_grid);
    uint4* gdst = reinterpret_cast<uint4*>(s_grid);
    for (int i = tid; i < 1024; i += 128) gdst[i] = gsrc[i];
  }
  const int nb_n = (N + 63) / 64;
  const int is_second = (static_cast<int>(blockIdx.x) >= nb_n) ? 1 : 0;
  const int bx = is_second ? (static_cast<int>(blockIdx.x) - nb_n) : static_cast<int>(blockIdx.x);
  const uint8_t* W = is_second ? W1 : W0;
  float* Y = is_second ? Y1 : Y0;
  const int grp = bx * 4 + wave;
  const int u_grp = __builtin_amdgcn_readfirstlane(grp);
  const bool grp_valid = (u_grp * 16 < N);
  const int n_row = u_grp * 16 + lane16;
  const int nb = K >> 8;
  const uint8_t* w_grp = grp_valid ? (W + static_cast<size_t>(u_grp) * nb * 1568ULL) : nullptr;
  float8_t acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  for (int kb = 0; kb < nb; ++kb) {
    const int k_base = kb * 256;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = tid + it * 128;
      const int r = idx >> 4;
      const int c = (idx & 15) << 4;
      uint4 v = {0u, 0u, 0u, 0u};
      if (r < M) v = *reinterpret_cast<const uint4*>(Xq + static_cast<size_t>(r) * K + k_base + c);
      *reinterpret_cast<uint4*>(&s_X[r][c]) = v;
    }
    {
      const int ib = tid >> 4;
      const int m = tid & 15;
      float sc = 0.0f;
      if (m < M) sc = Xs[static_cast<size_t>(kb * 8 + ib) * M + m];
      s_dx[ib][m & 1][m >> 1] = sc;
    }
    __syncthreads();
    if (grp_valid) {
      const uint8_t* tile = w_grp + static_cast<size_t>(kb) * 1568ULL;
      const float d = __half2float(__ushort_as_half(
          reinterpret_cast<const uint16_t*>(tile)[lane16]));
      const float d_q = d * 0.25f;
      const float d_h = d * 0.5f;
      const uint32_t* sc_arr = reinterpret_cast<const uint32_t*>(tile + 32);
      const uint32_t* q3_arr = reinterpret_cast<const uint32_t*>(tile + 544);
#pragma unroll
      for (int ib32 = 0; ib32 < 8; ++ib32) {
        const uint32_t aux = sc_arr[ib32 * 16 + lane16];
        const uint32_t q3_half = q3_arr[ib32 * 32 + lane];
        const float db = fmaf(d_h, static_cast<float>(aux >> 28), d_q);
        const iq3_i8x16_t b_own = iq3_i8_decode_fragment(q3_half, aux, is_hi, s_grid);
        const iq3_i8x16_t a0 = iq3_i8_load_frag_lds(&s_X[lane16][ib32 * 32 + k0_off]);
        iq3_i32x8_t iv = {0, 0, 0, 0, 0, 0, 0, 0};
        iv = iq3_i8_wmma(a0, b_own, iv);
        const iq3_i8x16_t b_oth = iq3_i8_shfl_xor16(b_own);
        const iq3_i8x16_t a1 = iq3_i8_load_frag_lds(&s_X[lane16][ib32 * 32 + k1_off]);
        iv = iq3_i8_wmma(a1, b_oth, iv);
        const float4 dx0 = *reinterpret_cast<const float4*>(&s_dx[ib32][is_hi][0]);
        const float4 dx1 = *reinterpret_cast<const float4*>(&s_dx[ib32][is_hi][4]);
        const float dxv[8] = {dx0.x, dx0.y, dx0.z, dx0.w, dx1.x, dx1.y, dx1.z, dx1.w};
#pragma unroll
        for (int vg = 0; vg < 8; ++vg) {
          acc[vg] = fmaf(static_cast<float>(iv[vg]), db * dxv[vg], acc[vg]);
        }
      }
    }
    if (kb + 1 < nb) __syncthreads();
  }
  if (n_row < N) {
#pragma unroll
    for (int vg = 0; vg < 8; ++vg) {
      const int gm = vg * 2 + is_hi;
      if (gm < M) Y[static_cast<size_t>(gm) * N + n_row] = acc[vg];
    }
  }
}

void launch_gemm_wmma_iq3xxs_i8(
    const uint8_t* d_w, const int8_t* d_xq8, const float* d_xscale,
    float* d_y_f32, int M, int N, int K, hipStream_t stream) {
  dim3 grid((N + 63) / 64, 1);
  glimmer_wmma_iq3xxs_i8_kernel<<<grid, 128, 0, stream>>>(
      d_w, d_xq8, d_xscale, d_y_f32, M, N, K);
}

void launch_gemm_wmma_iq3xxs_i8_pair(
    const uint8_t* d_w0, const uint8_t* d_w1,
    const int8_t* d_xq8, const float* d_xscale,
    float* d_y0, float* d_y1, int M, int N, int K, hipStream_t stream) {
  const int nb_n = (N + 63) / 64;
  dim3 grid(nb_n * 2, 1);
  glimmer_wmma_iq3xxs_i8_pair_kernel<<<grid, 128, 0, stream>>>(
      d_w0, d_w1, d_xq8, d_xscale, d_y0, d_y1, M, N, K);
}

}  // namespace strata::glimmer::df2_hip
