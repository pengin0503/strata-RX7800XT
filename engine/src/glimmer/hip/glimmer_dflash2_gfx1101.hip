// ============================================================================
// Muse Glimmer 1.5-30B — RDNA3 (gfx1101) Batched FP16 WMMA & DFlash-2 Kernels
//
// Lean 4 Verified Invariants: Theorems 72-102 in proofs/lean/StrataOptProofs.lean
// Zero flat-scratch spills (SCR = 0 B) verified via llvm-readelf --notes.
// ============================================================================

#include "glimmer_dflash2_gfx1101.hpp"
#include "glimmer_df2_topk.hpp"

#include <hip/hip_fp16.h>
#include <cmath>
#include <cstdlib>

static constexpr float kLog2E = 1.44269504088896340736f;

static inline bool read_env_bool(const char* name, bool default_val) {
  const char* env = std::getenv(name);
  if (env == nullptr || env[0] == '\0') return default_val;
  if (env[0] == '0') return false;
  if (env[0] == '1') return true;
  return default_val;
}
#include <hip/hip_runtime.h>
#include "glimmer_device_common.cuh"
#include "glimmer_rdna3_isa_asm_gfx1101.hpp"

#ifndef GGML_COMMON_DECL_HIP
#define GGML_COMMON_DECL_HIP
#endif
#ifndef GGML_COMMON_IMPL_HIP
#define GGML_COMMON_IMPL_HIP
#endif
#include "strata/quant/strata-quant-common.h"
#include "../glimmer_q6k_bytes.hpp"
#include "strata/gfx1101/quant_cvt.cuh"
#include "strata/gfx1101/rdna3_external_wave5_adapt.hpp"
#include "glimmer_pf64_wave2_gfx1101.hpp"
#include "glimmer_df2_draft_fused_gfx1101.hpp"
#include "glimmer_lora_packed_gfx1101.hpp"
#include "glimmer_verify_w2_gfx1101.hpp"
#include "glimmer_pf64_kv_q8_gfx1101.hpp"
#include "glimmer_verify_w3_iq3_gfx1101.hpp"
#include "glimmer_global_q8_w3_gfx1101.hpp"
#include "glimmer_lmhead_w3_gfx1101.hpp"
#include "glimmer_gsq_rco_mixed_gfx1101.hpp"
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
#include "glimmer_w12_wmma_prefill_gfx1101.hpp"
#include "glimmer_mx_q8k_gfx1101.hpp"
#include "glimmer_wmma_gqa16_verify_gfx1101.hpp"
#include "glimmer_tree32_lockstep_gfx1101.hpp"
#ifdef STRATA_NATIVE_KFD_ONLY
#include "glimmer_pf64_batch_gfx1101.hpp"
#endif

#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace strata::glimmer::df2_hip {

void launch_df2_conv_s1_res_rmsnorm_f16(
    const float* d_x_f32, const float* d_dyn_f32, const float* d_base_f32,
    float* d_res_f32, const float* d_w_next,
    float* d_out_f32, uint16_t* d_out_f16,
    int M, int H, float eps, hipStream_t stream) {
  if (M <= 0 || H < 16 || !d_x_f32 || !d_dyn_f32 || !d_base_f32 || !d_res_f32) return;
  df2_conv_s1_res_rmsnorm_f16_kernel<<<M, 256, 0, stream>>>(
      d_x_f32, d_dyn_f32, d_base_f32, d_res_f32, d_w_next, d_out_f32, d_out_f16, M, H, eps);
}

namespace {

using half16_t = _Float16 __attribute__((ext_vector_type(16)));
using float8_t = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ void store_head128_q8_i8_packed_w32(
    const float y[4], int qh, int m, int M, int lane, size_t q_off,
    int8_t* __restrict__ out_q8, float* __restrict__ out_scale);

// Wave s11p67: delegate Wave32 reductions, BF16 conv, and Q4_K scale/min to glimmer_device_common.cuh.
__device__ __forceinline__ float warp_sum32(float v) { return strata::glimmer::hip_common::wave32_sum(v); }
__device__ __forceinline__ float warp_max32(float v) { return strata::glimmer::hip_common::wave32_max(v); }
using strata::glimmer::hip_common::bf16_to_f32;
__device__ __forceinline__ void get_scale_min_k4(int j, const uint8_t* q, uint8_t& sc, uint8_t& m) {
  strata::glimmer::hip_common::get_scale_min_k4_dev(j, q, sc, m);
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
  return strata::glimmer::hip_common::load_half16_lds(s_row);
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

// Unpack four quant codes at once. Preserve the FP32 affine FMA and
// the single final round-to-nearest used by both target and draft.
template<bool Five>
__device__ __forceinline__ half16_t dequant_affine_16(
    uint4 q16, uint4 hi, float ds, float dm, unsigned plane) {
  const uint32_t words[4] = {q16.x, q16.y, q16.z, q16.w};
  const uint32_t highs[4] = {hi.x, hi.y, hi.z, hi.w};
  half16_t out;
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    uint32_t packed = verify_w2::affine_bytes<Five>(words[w], highs[w], plane);
    // Prevent LLVM from sinking the mask into four independent bit extracts.
    asm("" : "+v"(packed));
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float q = static_cast<float>(static_cast<uint8_t>(packed >> (8 * j)));
      out[4*w + j] = static_cast<_Float16>(fmaf(ds, q, -dm));
    }
  }
  return out;
}

__device__ __forceinline__ half16_t dequant_q4k_16_u4(
    uint4 q16, float d_sc, float dm_m, int hi_nibble) {
  return dequant_affine_16<false>(q16, {}, d_sc, dm_m, hi_nibble);
}

// S11P43 Track 4: Packed FP16x2 Q4_K dequant from preloaded uint4 (0 global loads).
// Exact nibble->f16 unpack via magic exponent 0x6400 (1024.0h) + 8x __hfma2 (v_pk_fma_f16).
__device__ __forceinline__ half16_t dequant_q4k_16_u4_h2(
    uint4 q16, __half2 d_sc2, __half2 neg_dm_m2, int hi_nibble) {
  const __half2 h2_1024 = __half2half2(__ushort_as_half(0x6400u));
  const uint32_t words[4] = {q16.x, q16.y, q16.z, q16.w};
  union {
    half16_t h;
    __half2 h2[8];
  } out;
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    uint32_t q4 = words[w];
    if (hi_nibble) q4 >>= 4;
    const uint32_t p01 = ((q4 & 0x0000000Fu) | ((q4 & 0x00000F00u) << 8)) | 0x64006400u;
    const uint32_t p23 = (((q4 >> 16) & 0x0000000Fu) | ((q4 >> 8) & 0x000F0000u)) | 0x64006400u;
    const __half2 qv01 = __hsub2(*reinterpret_cast<const __half2*>(&p01), h2_1024);
    const __half2 qv23 = __hsub2(*reinterpret_cast<const __half2*>(&p23), h2_1024);
    out.h2[w * 2 + 0] = __hfma2(qv01, d_sc2, neg_dm_m2);
    out.h2[w * 2 + 1] = __hfma2(qv23, d_sc2, neg_dm_m2);
  }
  return out.h;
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

// Wave s11p81: IQ3_S 16-row Tile-SOA repack (16 * 110 B = 1,760 B, 0 B extra VRAM, Lean Thm 199).
// Layout per (grp, kb) tile (all offsets multiples of 32 B):
//   [0..31]     : uint16_t d[16]
//   [32..95]    : uint32_t scales[16]
//   [96..223]   : uint32_t qh[2][16]       (0: ib32=0..3, 1: ib32=4..7)
//   [224..1247] : uint32_t qs[16][16]      (ib32*32 + is_hi*16 + lane16)
//   [1248..1759]: uint16_t signs[16][16]   (ib32*32 + is_hi*16 + lane16)
__global__ void repack_iq3s_tile16_soa_kernel(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    int N, int nb) {
  const int grp = blockIdx.x;
  const int kb = blockIdx.y;
  const int lane16 = threadIdx.x;  // 0..15
  const int row = grp * 16 + lane16;
  if (row >= N || kb >= nb) return;

  const uint8_t* blk = src + (static_cast<size_t>(row) * nb + kb) * 110ULL;
  uint8_t* tile = dst + (static_cast<size_t>(grp) * nb + kb) * 1760ULL;

  uint16_t d_bits;
  memcpy(&d_bits, blk, 2);
  reinterpret_cast<uint16_t*>(tile)[lane16] = d_bits;

  uint32_t sc32;
  memcpy(&sc32, blk + 106, 4);
  reinterpret_cast<uint32_t*>(tile + 32)[lane16] = sc32;

  uint32_t qh0, qh1;
  memcpy(&qh0, blk + 66, 4);
  memcpy(&qh1, blk + 70, 4);
  uint32_t* qh_dst = reinterpret_cast<uint32_t*>(tile + 96);
  qh_dst[lane16] = qh0;
  qh_dst[16 + lane16] = qh1;

  uint32_t* qs_dst = reinterpret_cast<uint32_t*>(tile + 224);
  uint16_t* sg_dst = reinterpret_cast<uint16_t*>(tile + 1248);
#pragma unroll
  for (int ib32 = 0; ib32 < 8; ++ib32) {
    uint32_t q_lo, q_hi;
    uint16_t s_lo, s_hi;
    memcpy(&q_lo, blk + 2 + ib32 * 8, 4);
    memcpy(&q_hi, blk + 2 + ib32 * 8 + 4, 4);
    memcpy(&s_lo, blk + 74 + ib32 * 4, 2);
    memcpy(&s_hi, blk + 74 + ib32 * 4 + 2, 2);
    qs_dst[ib32 * 32 + lane16] = q_lo;
    qs_dst[ib32 * 32 + 16 + lane16] = q_hi;
    sg_dst[ib32 * 32 + lane16] = s_lo;
    sg_dst[ib32 * 32 + 16 + lane16] = s_hi;
  }
}

// Wave s11p82: Q5_K 16-row Tile-SOA repack (16 * 176 B = 2,816 B, 0 B extra VRAM, Lean Thm 206).
// Layout per (grp, kb) tile (all offsets multiples of 64 B):
//   [0..63]     : uint32_t dm[16]
//   [64..255]   : uint32_t scales[3][16]
//   [256..767]  : uint4 qh[2][16]     (is_hi * 16 + lane16)
//   [768..2815] : uint4 qs[8][16]     (j64 * 32 + is_hi * 16 + lane16)
__global__ void repack_q5k_tile16_soa_kernel(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    int N, int nb) {
  const int grp = blockIdx.x;
  const int kb = blockIdx.y;
  const int lane16 = threadIdx.x;
  const int row = grp * 16 + lane16;
  if (row >= N || kb >= nb) return;

  const uint8_t* blk = src + (static_cast<size_t>(row) * nb + kb) * 176ULL;
  uint8_t* tile = dst + (static_cast<size_t>(grp) * nb + kb) * 2816ULL;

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

  uint4* qh_dst = reinterpret_cast<uint4*>(tile + 256);
  uint4 h_lo, h_hi;
  memcpy(&h_lo, blk + 16, 16);
  memcpy(&h_hi, blk + 32, 16);
  qh_dst[lane16] = h_lo;
  qh_dst[16 + lane16] = h_hi;

  uint4* qs_dst = reinterpret_cast<uint4*>(tile + 768);
#pragma unroll
  for (int j64 = 0; j64 < 4; ++j64) {
    uint4 q_lo, q_hi;
    memcpy(&q_lo, blk + 48 + j64 * 32, 16);
    memcpy(&q_hi, blk + 48 + j64 * 32 + 16, 16);
    qs_dst[j64 * 32 + lane16] = q_lo;
    qs_dst[j64 * 32 + 16 + lane16] = q_hi;
  }
}

// Wave s11p82: Q6_K 16-row Tile-SOA repack (16 * 210 B = 3,360 B, 0 B extra VRAM, Lean Thm 205).
// Layout per (grp, kb) tile (all offsets multiples of 32 B):
//   [0..31]      : uint16_t d[16]
//   [32..287]    : uint4 scales[16]     (int8_t[16] per lane16)
//   [288..1311]  : uint4 qh[4][16]      (n128 * 32 + is_hi * 16 + lane16)
//   [1312..3359] : uint4 ql[8][16]      ((n128 * 2 + half_ql) * 32 + is_hi * 16 + lane16)
__global__ void repack_q6k_tile16_soa_kernel(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    int N, int nb) {
  const int grp = blockIdx.x;
  const int kb = blockIdx.y;
  const int lane16 = threadIdx.x;
  const int row = grp * 16 + lane16;
  if (row >= N || kb >= nb) return;

  const uint8_t* blk = src + (static_cast<size_t>(row) * nb + kb) * 210ULL;
  uint8_t* tile = dst + (static_cast<size_t>(grp) * nb + kb) * 3360ULL;

  uint16_t d_bits;
  memcpy(&d_bits, blk + 208, 2);
  reinterpret_cast<uint16_t*>(tile)[lane16] = d_bits;

  uint4 sc_u4;
  memcpy(&sc_u4, blk + 192, 16);
  reinterpret_cast<uint4*>(tile + 32)[lane16] = sc_u4;

  uint4* qh_dst = reinterpret_cast<uint4*>(tile + 288);
#pragma unroll
  for (int n128 = 0; n128 < 2; ++n128) {
    uint4 h_lo, h_hi;
    memcpy(&h_lo, blk + 128 + n128 * 32, 16);
    memcpy(&h_hi, blk + 128 + n128 * 32 + 16, 16);
    qh_dst[n128 * 32 + lane16] = h_lo;
    qh_dst[n128 * 32 + 16 + lane16] = h_hi;
  }

  uint4* ql_dst = reinterpret_cast<uint4*>(tile + 1312);
#pragma unroll
  for (int qh_idx = 0; qh_idx < 4; ++qh_idx) {
    uint4 l_lo, l_hi;
    memcpy(&l_lo, blk + qh_idx * 32, 16);
    memcpy(&l_hi, blk + qh_idx * 32 + 16, 16);
    ql_dst[qh_idx * 32 + lane16] = l_lo;
    ql_dst[qh_idx * 32 + 16 + lane16] = l_hi;
  }
}

// Q8_0 Tile-16-SOA Repack (0 B extra VRAM: 16 rows x 8 sub-blocks x 34 B = 4,352 B = 8 x 544 B, 16 B aligned!)
// Each 544 B sub-tile s in [0..7] (32 cols):
//   [0..31]   : uint16_t d[16]     (lane16)
//   [32..543] : uint4 qs_soa[32]   (is_hi * 16 + lane16 -> 16 consecutive int8_t weights, 128-bit coalesced!)
__global__ void repack_q8_0_tile16_soa_kernel(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    int N, int nb) {
  const int grp = blockIdx.x;
  const int kb = blockIdx.y;
  const int lane16 = threadIdx.x;
  const int row = grp * 16 + lane16;
  if (row >= N || kb >= nb) return;

  const uint8_t* super_src = src + (static_cast<size_t>(row) * nb + kb) * 272ULL;
  uint8_t* super_dst = dst + (static_cast<size_t>(grp) * nb + kb) * 4352ULL;

#pragma unroll
  for (int s = 0; s < 8; ++s) {
    const uint8_t* blk = super_src + static_cast<size_t>(s) * 34ULL;
    uint8_t* sub = super_dst + static_cast<size_t>(s) * 544ULL;
    uint16_t d_bits;
    memcpy(&d_bits, blk, 2);
    reinterpret_cast<uint16_t*>(sub)[lane16] = d_bits;
    uint4 q_lo, q_hi;
    memcpy(&q_lo, blk + 2, 16);
    memcpy(&q_hi, blk + 18, 16);
    uint4* q_dst = reinterpret_cast<uint4*>(sub + 32);
    q_dst[lane16] = q_lo;
    q_dst[16 + lane16] = q_hi;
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

// Wave s11p48: Non-temporal global load helpers for cold IQ3_XXS REPACK16 weights (GLC/SLC bypass)
template <bool NT>
__device__ __forceinline__ uint16_t iq3_ld_u16(const uint16_t* p) {
  if constexpr (NT) {
    return __builtin_nontemporal_load(p);
  } else {
    return *p;
  }
}

template <bool NT>
__device__ __forceinline__ uint32_t iq3_ld_u32(const uint32_t* p) {
  if constexpr (NT) {
    return __builtin_nontemporal_load(p);
  } else {
    return *p;
  }
}

template <int M_TILES, int SPLIT_K = 1, bool REPACK16 = false, bool NOBANK = false, bool SKEW = true, bool WAVE_COPY = false, bool DIRECT_A = false, bool NT_STAGGER = false>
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
  const bool grp_valid = (grp * 16 < N) && (N > 0);
  const int safe_row = (n_row < N) ? n_row : (N > 0 ? N - 1 : 0);
  const uint8_t* w_row = (!REPACK16 && grp_valid) ? (W + static_cast<size_t>(safe_row) * nb * 98ULL) : nullptr;
  const uint8_t* w_grp = (REPACK16 && grp_valid) ? (W + static_cast<size_t>(grp) * nb * 1568ULL) : nullptr;

  float8_t acc[M_TILES];
#pragma unroll
  for (int mt = 0; mt < M_TILES; ++mt) {
    acc[mt] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  }

  const int seg_nb = kb_end - kb_beg;
  const int kb_phase = (NT_STAGGER && REPACK16 && seg_nb > 0)
      ? static_cast<int>((static_cast<uint32_t>(blockIdx.x) * 7u) % static_cast<uint32_t>(seg_nb))
      : 0;
  for (int kb_step = 0; kb_step < seg_nb; ++kb_step) {
    const int kb_rel = (NT_STAGGER && REPACK16)
        ? ((kb_step + kb_phase < seg_nb) ? (kb_step + kb_phase) : (kb_step + kb_phase - seg_nb))
        : kb_step;
    const int kb = kb_beg + kb_rel;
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
        const float d_raw = __half2float(__ushort_as_half(iq3_ld_u16<NT_STAGGER>(reinterpret_cast<const uint16_t*>(tile) + lane16)));
        const float d = isfinite(d_raw) ? d_raw : 0.0f;
        const uint32_t* sc_arr = reinterpret_cast<const uint32_t*>(tile + 32);
        const uint32_t* q3_arr = reinterpret_cast<const uint32_t*>(tile + 544);
#pragma unroll
        for (int ib32 = 0; ib32 < 8; ++ib32) {
          const uint32_t aux32 = iq3_ld_u32<NT_STAGGER>(sc_arr + ib32 * 16 + lane16);
          const uint32_t q3_half = iq3_ld_u32<NT_STAGGER>(q3_arr + ib32 * 32 + lane);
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
      const float d_raw = __half2float(__ushort_as_half(d_bits));
      const float d = isfinite(d_raw) ? d_raw : 0.0f;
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
// IQ3 and Q4_K bulk prefill share a 16 KiB X tile. The row-dependent XOR
// permutes eight adjacent 16-byte vectors without crossing a row boundary.
template<bool Xor, int Threads = 128, int Rows, int Stride>
__device__ __forceinline__ void stage_prefill_x(_Float16 (&tile)[Rows][Stride], const uint16_t* x,
    int tid, int m_base, int k_base, int M, int K) {
  static_assert(Threads == 128 || Threads == 256);
  constexpr int BK = Xor ? Stride : Stride - 8;
  static_assert(BK == 64 || BK == 128 || BK == 256);
  constexpr int vectors = Rows * (BK / 8);
  static_assert(vectors % Threads == 0);
  const auto copy_vector = [&](int idx) {
    const int row = idx / (BK / 8);
    const int col = idx % (BK / 8);
    const int gm = m_base + row;
    uint4 v = {};
    if (gm < M)
      v = *reinterpret_cast<const uint4*>(x + static_cast<size_t>(gm) * K + k_base + col * 8);
    *reinterpret_cast<uint4*>(&tile[row][(col ^ (Xor ? row & 7 : 0)) * 8]) = v;
  };
  // The padded 256-column fallback needs the compiler's scheduling freedom.
  // The packed XOR paths benefit from issuing all vector loads together.
  if constexpr (BK == 256 && !Xor) {
    for (int idx = tid; idx < vectors; idx += Threads) copy_vector(idx);
  } else {
#pragma unroll
    for (int idx = tid; idx < vectors; idx += Threads) copy_vector(idx);
  }
  __syncthreads();
}

template<bool Xor = true>
__device__ __forceinline__ half16_t load_prefill_x(const _Float16* row, int mr, int col) {
  if constexpr (!Xor) return load_a_frag_lds(row + col * 8);
  union { half16_t h; uint4 u[2]; } a;
#pragma unroll
  for (int v = 0; v < 2; ++v)
    a.u[v] = *reinterpret_cast<const uint4*>(&row[((col + v) ^ (mr & 7)) * 8]);
  return a.h;
}

template<int Threads>
__device__ __forceinline__ void stage_xxs_grid(uint2* grid, int tid) {
#pragma unroll
  for (int i = tid; i < 256; i += Threads)
    grid[i] = pack_grid_u32_to_h2(iq3xxs_grid[i]);
}

// Infinity Cache (64 MiB MALL) X-Group Swizzle for PF256/PF512 (R = gridDim.y > 1).
// Proven bijective for all X, R, G > 0 in proofs/lean/StrataCitriPortsProofs.lean
// (mall_swizzle_bounds, mall_unswizzle_swizzle_id, mall_swizzle_unswizzle_id).
#ifndef STRATA_MALL_GU_GROUP_X
#define STRATA_MALL_GU_GROUP_X 16u
#endif
#ifndef STRATA_MALL_DOWN_GROUP_X
#define STRATA_MALL_DOWN_GROUP_X 8u
#endif
template <uint32_t GroupX>
__device__ __forceinline__ void mall_swizzle_xy(uint32_t& bx, uint32_t& by) {
  if constexpr (GroupX == 0u) return;
  const uint32_t gy = gridDim.y;
  if (gy <= 1u) return;
  const uint32_t gx = gridDim.x;
  const uint32_t t = bx + gx * by;
  const uint32_t gr = GroupX * gy;
  const uint32_t j = t / gr;
  const uint32_t u = t - j * gr;
  const uint32_t rem = gx - j * GroupX;
  const uint32_t w = (rem < GroupX) ? rem : GroupX;
  if (w == GroupX) {
    bx = j * GroupX + (u % GroupX);
    by = u / GroupX;
  } else {
    bx = j * GroupX + (u % w);
    by = u / w;
  }
}

// 1c. IQ3_XXS prefill, BM x BK = 64 x 128 or 128 x 64.
template <bool REPACK16 = false, bool NT_STAGGER = false, int BM = 64, bool Xor = false, int Threads = 128>
__global__ void __launch_bounds__(Threads) gemm_wmma_iq3xxs_pf64_kernel(
    const uint8_t* __restrict__ W,
    const uint16_t* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K) {
  static_assert(BM == 64 || (BM == 128 && REPACK16));
  constexpr int BK = 8192 / BM;
  constexpr int X_STRIDE = BK + (Xor ? 0 : 8);
  constexpr int Subblocks = BK / 32;
  __shared__ __align__(16) _Float16 s_X[BM][X_STRIDE];
  __shared__ uint2 s_grid_h2[256];

  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int is_hi = lane >> 4;

  stage_xxs_grid<Threads>(s_grid_h2, tid);

  const int grp = blockIdx.x * (Threads / 32) + wave;
  const int n_row = grp * 16 + lane16;
  const int m_base = blockIdx.y * BM;
  const int nb = K >> 8;
  const bool grp_valid = (grp * 16 < N) && (N > 0);
  const int safe_row = (n_row < N) ? n_row : (N > 0 ? N - 1 : 0);
  const uint8_t* w_row = (!REPACK16 && grp_valid) ? (W + static_cast<size_t>(safe_row) * nb * 98ULL) : nullptr;
  const uint8_t* w_grp = (REPACK16 && grp_valid) ? (W + static_cast<size_t>(grp) * nb * 1568ULL) : nullptr;

  float8_t acc[BM / 16] = {};

  const int kb_phase = (NT_STAGGER && REPACK16 && nb > 0)
      ? static_cast<int>((static_cast<uint32_t>(blockIdx.x) * 7u) % static_cast<uint32_t>(nb))
      : 0;
  for (int kb_step = 0; kb_step < nb; ++kb_step) {
    const int kb = (NT_STAGGER && REPACK16)
        ? ((kb_step + kb_phase < nb) ? (kb_step + kb_phase) : (kb_step + kb_phase - nb))
        : kb_step;
    const uint8_t* blk = (!REPACK16 && w_row) ? (w_row + static_cast<size_t>(kb) * 98ULL) : nullptr;
    const uint8_t* tile = (REPACK16 && w_grp) ? (w_grp + static_cast<size_t>(kb) * 1568ULL) : nullptr;
    float d = 0.0f;
    if constexpr (REPACK16) {
      if (tile != nullptr) {
        const float d_raw = __half2float(__ushort_as_half(iq3_ld_u16<NT_STAGGER>(reinterpret_cast<const uint16_t*>(tile) + lane16)));
        d = isfinite(d_raw) ? d_raw : 0.0f;
      }
    } else if (blk != nullptr) {
      uint16_t d_bits;
      memcpy(&d_bits, blk, 2);
      const float d_raw = __half2float(__ushort_as_half(d_bits));
      d = isfinite(d_raw) ? d_raw : 0.0f;
    }

#pragma unroll
    for (int part = 0; part < 256 / BK; ++part) {
      const int k_base = kb * 256 + part * BK;
      stage_prefill_x<Xor, Threads>(s_X, X, tid, m_base, k_base, M, K);

      if constexpr (REPACK16) {
        if (tile != nullptr) {
          const uint32_t* sc_arr = reinterpret_cast<const uint32_t*>(tile + 32);
          const uint32_t* q3_arr = reinterpret_cast<const uint32_t*>(tile + 544);
          // Wave S11P80: Preload all sub-blocks of this K tile to hide HBM latency.
          uint32_t aux_p[Subblocks];
          uint32_t q3_p[Subblocks];
#pragma unroll
          for (int s = 0; s < Subblocks; ++s) {
            const int ib32 = part * Subblocks + s;
            aux_p[s] = iq3_ld_u32<NT_STAGGER>(sc_arr + ib32 * 16 + lane16);
            q3_p[s] = iq3_ld_u32<NT_STAGGER>(q3_arr + ib32 * 32 + lane);
          }
          constexpr int unroll_count = Xor ? Subblocks : 1;
#pragma unroll unroll_count
          for (int s = 0; s < Subblocks; ++s) {
            const uint32_t aux32 = aux_p[s];
            const uint32_t q3_half = q3_p[s];
            const float db = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
            const half16_t b_own = dequant_iq3xxs_16_h2_u32(q3_half, aux32, db, is_hi, s_grid_h2);
            const half16_t b_oth = shfl_xor16_half16(b_own);
            const int k0_off = is_hi ? 16 : 0;
            const int k1_off = is_hi ? 0 : 16;
#pragma unroll
            for (int mt = 0; mt < BM / 16; ++mt) {
              const half16_t a0 = load_prefill_x<Xor>(s_X[mt * 16 + lane16], lane16, (s * 32 + k0_off) / 8);
              acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b_own, acc[mt]);
              const half16_t a1 = load_prefill_x<Xor>(s_X[mt * 16 + lane16], lane16, (s * 32 + k1_off) / 8);
              acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b_oth, acc[mt]);
            }
            if constexpr (!Xor) __builtin_amdgcn_sched_barrier(0);
          }
        }
      } else if (blk != nullptr) {
        const uint8_t* q3 = blk + 2;
        const uint8_t* sc_ptr = blk + 66;
#pragma unroll 1
        for (int s = 0; s < Subblocks; ++s) {
          const int ib32 = part * Subblocks + s;
          uint32_t aux32;
          memcpy(&aux32, sc_ptr + ib32 * 4, 4);
          const float db = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
          const half16_t b_own = dequant_iq3xxs_16_h2(q3 + ib32 * 8, aux32, db, is_hi, s_grid_h2);
          const half16_t b_oth = shfl_xor16_half16(b_own);
          const int k0_off = is_hi ? 16 : 0;
          const int k1_off = is_hi ? 0 : 16;
#pragma unroll
          for (int mt = 0; mt < BM / 16; ++mt) {
            const half16_t a0 = load_prefill_x<Xor>(s_X[mt * 16 + lane16], lane16, (s * 32 + k0_off) / 8);
            acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b_own, acc[mt]);
            const half16_t a1 = load_prefill_x<Xor>(s_X[mt * 16 + lane16], lane16, (s * 32 + k1_off) / 8);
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
    for (int mt = 0; mt < BM / 16; ++mt) {
#pragma unroll
      for (int vg = 0; vg < 8; ++vg) {
        const int gm = m_base + mt * 16 + vg * 2 + is_hi;
        if (gm < M) Y[static_cast<size_t>(gm) * N + n_row] = acc[mt][vg];
      }
    }
  }
}

template <bool REPACK16 = false, bool NT_STAGGER = false, bool Xor = false>
__global__ void __launch_bounds__(128) gemm_wmma_iq3xxs_fused_gu_silu_pf64_kernel(
    const uint8_t* __restrict__ Wg,
    const uint8_t* __restrict__ Wu,
    const uint16_t* __restrict__ X,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    int M, int N, int K) {
  constexpr int BM = 64;
  constexpr int X_STRIDE = Xor ? 128 : 136;
  __shared__ __align__(16) _Float16 s_X[BM][X_STRIDE];
  __shared__ uint2 s_grid_h2[256];

  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int is_hi = lane >> 4;

  stage_xxs_grid<128>(s_grid_h2, tid);

  const int grp = blockIdx.x * 4 + wave;
  const int n_row = grp * 16 + lane16;
  const int m_base = blockIdx.y * BM;
  const int nb = K >> 8;
  const bool grp_valid = (grp * 16 < N) && (N > 0);
  const int safe_row = (n_row < N) ? n_row : (N > 0 ? N - 1 : 0);
  const uint8_t* wg_row = (!REPACK16 && grp_valid) ? (Wg + static_cast<size_t>(safe_row) * nb * 98ULL) : nullptr;
  const uint8_t* wu_row = (!REPACK16 && grp_valid) ? (Wu + static_cast<size_t>(safe_row) * nb * 98ULL) : nullptr;
  const uint8_t* wg_grp = (REPACK16 && grp_valid) ? (Wg + static_cast<size_t>(grp) * nb * 1568ULL) : nullptr;
  const uint8_t* wu_grp = (REPACK16 && grp_valid) ? (Wu + static_cast<size_t>(grp) * nb * 1568ULL) : nullptr;

  float8_t acc_g[4] = {
      {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f},
      {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}};
  float8_t acc_u[4] = {
      {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f},
      {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}};

  const int kb_phase = (NT_STAGGER && REPACK16 && nb > 0)
      ? static_cast<int>((static_cast<uint32_t>(blockIdx.x) * 7u) % static_cast<uint32_t>(nb))
      : 0;
  for (int kb_step = 0; kb_step < nb; ++kb_step) {
    const int kb = (NT_STAGGER && REPACK16)
        ? ((kb_step + kb_phase < nb) ? (kb_step + kb_phase) : (kb_step + kb_phase - nb))
        : kb_step;
    const uint8_t* blkg = (!REPACK16 && wg_row) ? (wg_row + static_cast<size_t>(kb) * 98ULL) : nullptr;
    const uint8_t* blku = (!REPACK16 && wu_row) ? (wu_row + static_cast<size_t>(kb) * 98ULL) : nullptr;
    const uint8_t* tileg = (REPACK16 && wg_grp) ? (wg_grp + static_cast<size_t>(kb) * 1568ULL) : nullptr;
    const uint8_t* tileu = (REPACK16 && wu_grp) ? (wu_grp + static_cast<size_t>(kb) * 1568ULL) : nullptr;
    float dg = 0.0f, du = 0.0f;
    if constexpr (REPACK16) {
      if (tileg != nullptr) {
        const float dg_raw = __half2float(__ushort_as_half(iq3_ld_u16<NT_STAGGER>(reinterpret_cast<const uint16_t*>(tileg) + lane16)));
        const float du_raw = __half2float(__ushort_as_half(iq3_ld_u16<NT_STAGGER>(reinterpret_cast<const uint16_t*>(tileu) + lane16)));
        dg = isfinite(dg_raw) ? dg_raw : 0.0f;
        du = isfinite(du_raw) ? du_raw : 0.0f;
      }
    } else if (blkg != nullptr) {
      uint16_t dg_b, du_b;
      memcpy(&dg_b, blkg, 2);
      memcpy(&du_b, blku, 2);
      const float dg_raw = __half2float(__ushort_as_half(dg_b));
      const float du_raw = __half2float(__ushort_as_half(du_b));
      dg = isfinite(dg_raw) ? dg_raw : 0.0f;
      du = isfinite(du_raw) ? du_raw : 0.0f;
    }

#pragma unroll
    for (int half_b = 0; half_b < 2; ++half_b) {
      const int k_base = kb * 256 + half_b * 128;
      stage_prefill_x<Xor>(s_X, X, tid, m_base, k_base, M, K);

      if constexpr (REPACK16) {
        if (tileg != nullptr) {
          const uint32_t* scg_arr = reinterpret_cast<const uint32_t*>(tileg + 32);
          const uint32_t* q3g_arr = reinterpret_cast<const uint32_t*>(tileg + 544);
          const uint32_t* scu_arr = reinterpret_cast<const uint32_t*>(tileu + 32);
          const uint32_t* q3u_arr = reinterpret_cast<const uint32_t*>(tileu + 544);
          // Wave S11P80: Preload all 4 Gate+Up sub-blocks to hide HBM latency across s=0..3.
          uint32_t auxg_p[4], auxu_p[4], qg_p[4], qu_p[4];
#pragma unroll
          for (int s = 0; s < 4; ++s) {
            const int ib32 = half_b * 4 + s;
            auxg_p[s] = iq3_ld_u32<NT_STAGGER>(scg_arr + ib32 * 16 + lane16);
            auxu_p[s] = iq3_ld_u32<NT_STAGGER>(scu_arr + ib32 * 16 + lane16);
            qg_p[s] = iq3_ld_u32<NT_STAGGER>(q3g_arr + ib32 * 32 + lane);
            qu_p[s] = iq3_ld_u32<NT_STAGGER>(q3u_arr + ib32 * 32 + lane);
          }
          constexpr int unroll_count = Xor ? 4 : 1;
#pragma unroll unroll_count
          for (int s = 0; s < 4; ++s) {
            const uint32_t auxg = auxg_p[s];
            const uint32_t auxu = auxu_p[s];
            const uint32_t qg_half = qg_p[s];
            const uint32_t qu_half = qu_p[s];
            const float dbg = dg * (0.5f + static_cast<float>(auxg >> 28)) * 0.5f;
            const float dbu = du * (0.5f + static_cast<float>(auxu >> 28)) * 0.5f;
            const int k0_off = is_hi ? 16 : 0;
            const int k1_off = is_hi ? 0 : 16;
            const half16_t bg_own = dequant_iq3xxs_16_h2_u32(qg_half, auxg, dbg, is_hi, s_grid_h2);
            const half16_t bg_oth = shfl_xor16_half16(bg_own);
            const half16_t bu_own = dequant_iq3xxs_16_h2_u32(qu_half, auxu, dbu, is_hi, s_grid_h2);
            const half16_t bu_oth = shfl_xor16_half16(bu_own);
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
              const half16_t a0 = load_prefill_x<Xor>(s_X[mt * 16 + lane16], lane16, (s * 32 + k0_off) / 8);
              acc_g[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bg_own, acc_g[mt]);
              acc_u[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bu_own, acc_u[mt]);
              const half16_t a1 = load_prefill_x<Xor>(s_X[mt * 16 + lane16], lane16, (s * 32 + k1_off) / 8);
              acc_g[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bg_oth, acc_g[mt]);
              acc_u[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bu_oth, acc_u[mt]);
            }
            if constexpr (!Xor) __builtin_amdgcn_sched_barrier(0);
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
          const int k0_off = is_hi ? 16 : 0;
          const int k1_off = is_hi ? 0 : 16;
          const half16_t bg_own = dequant_iq3xxs_16_h2(blkg + 2 + ib32 * 8, auxg, dbg, is_hi, s_grid_h2);
          const half16_t bg_oth = shfl_xor16_half16(bg_own);
          const half16_t bu_own = dequant_iq3xxs_16_h2(blku + 2 + ib32 * 8, auxu, dbu, is_hi, s_grid_h2);
          const half16_t bu_oth = shfl_xor16_half16(bu_own);

#pragma unroll
          for (int mt = 0; mt < 4; ++mt) {
            const half16_t a0 = load_a_frag_lds(&s_X[mt * 16 + lane16][s * 32 + k0_off]);
            acc_g[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bg_own, acc_g[mt]);
            acc_u[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bu_own, acc_u[mt]);
            const half16_t a1 = load_a_frag_lds(&s_X[mt * 16 + lane16][s * 32 + k1_off]);
            acc_g[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bg_oth, acc_g[mt]);
            acc_u[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bu_oth, acc_u[mt]);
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
          constexpr float kLog2E = 1.44269504088896340736f;
          const float v = (g / (1.0f + exp2f(-g * kLog2E))) * u;
          const size_t idx = static_cast<size_t>(gm) * N + n_row;
          if (out_f32) out_f32[idx] = v;
          if (out_f16) out_f16[idx] = __half_as_ushort(__float2half(v));
        }
      }
    }
  }
}

// Fused pair (W_q + W_gate): 1 launch, 128 blocks on 60 CUs (eliminates 4-block tail wave!)
template <int M_TILES, bool REPACK16 = false, bool NOBANK = false, bool SKEW = true, bool WAVE_COPY = false, bool DIRECT_A = false, bool NT_STAGGER = false>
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
  const bool grp_valid = (grp * 16 < N) && (N > 0);
  const int safe_row = (n_row < N) ? n_row : (N > 0 ? N - 1 : 0);
  const uint8_t* w_row = (!REPACK16 && grp_valid) ? (W + static_cast<size_t>(safe_row) * nb * 98ULL) : nullptr;
  const uint8_t* w_grp = (REPACK16 && grp_valid) ? (W + static_cast<size_t>(grp) * nb * 1568ULL) : nullptr;

  float8_t acc[M_TILES];
#pragma unroll
  for (int mt = 0; mt < M_TILES; ++mt) acc[mt] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  const int kb_phase = (NT_STAGGER && REPACK16 && nb > 0)
      ? static_cast<int>((static_cast<uint32_t>(blockIdx.x) * 7u) % static_cast<uint32_t>(nb))
      : 0;
  for (int kb_step = 0; kb_step < nb; ++kb_step) {
    const int kb = (NT_STAGGER && REPACK16)
        ? ((kb_step + kb_phase < nb) ? (kb_step + kb_phase) : (kb_step + kb_phase - nb))
        : kb_step;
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
        const float d_raw = __half2float(__ushort_as_half(iq3_ld_u16<NT_STAGGER>(reinterpret_cast<const uint16_t*>(tile) + lane16)));
        const float d = isfinite(d_raw) ? d_raw : 0.0f;
        const uint32_t* sc_arr = reinterpret_cast<const uint32_t*>(tile + 32);
        const uint32_t* q3_arr = reinterpret_cast<const uint32_t*>(tile + 544);
#pragma unroll
        for (int ib32 = 0; ib32 < 8; ++ib32) {
          const uint32_t aux32 = iq3_ld_u32<NT_STAGGER>(sc_arr + ib32 * 16 + lane16);
          const uint32_t q3_half = iq3_ld_u32<NT_STAGGER>(q3_arr + ib32 * 32 + lane);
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
      const float d_raw = __half2float(__ushort_as_half(d_bits));
      const float d = isfinite(d_raw) ? d_raw : 0.0f;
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
template <int M_TILES, bool REPACK16 = false, bool NOBANK = false, bool SKEW = true, bool WAVE_COPY = false, bool DIRECT_A = false, bool NT_STAGGER = false>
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
  const bool grp_valid = (grp * 16 < N) && (N > 0);
  const int safe_row = (n_row < N) ? n_row : (N > 0 ? N - 1 : 0);
  const uint8_t* wg_row = (!REPACK16 && grp_valid) ? (Wg + static_cast<size_t>(safe_row) * nb * 98ULL) : nullptr;
  const uint8_t* wu_row = (!REPACK16 && grp_valid) ? (Wu + static_cast<size_t>(safe_row) * nb * 98ULL) : nullptr;
  const uint8_t* wg_grp = (REPACK16 && grp_valid) ? (Wg + static_cast<size_t>(grp) * nb * 1568ULL) : nullptr;
  const uint8_t* wu_grp = (REPACK16 && grp_valid) ? (Wu + static_cast<size_t>(grp) * nb * 1568ULL) : nullptr;

  float8_t acc_g[M_TILES];
  float8_t acc_u[M_TILES];
#pragma unroll
  for (int mt = 0; mt < M_TILES; ++mt) {
    acc_g[mt] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    acc_u[mt] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  }

  const int kb_phase = (NT_STAGGER && REPACK16 && nb > 0)
      ? static_cast<int>((static_cast<uint32_t>(blockIdx.x) * 7u) % static_cast<uint32_t>(nb))
      : 0;
  for (int kb_step = 0; kb_step < nb; ++kb_step) {
    const int kb = (NT_STAGGER && REPACK16)
        ? ((kb_step + kb_phase < nb) ? (kb_step + kb_phase) : (kb_step + kb_phase - nb))
        : kb_step;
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
        const float dg = __half2float(__ushort_as_half(iq3_ld_u16<NT_STAGGER>(reinterpret_cast<const uint16_t*>(tileg) + lane16)));
        const float du = __half2float(__ushort_as_half(iq3_ld_u16<NT_STAGGER>(reinterpret_cast<const uint16_t*>(tileu) + lane16)));
        const uint32_t* scg_arr = reinterpret_cast<const uint32_t*>(tileg + 32);
        const uint32_t* q3g_arr = reinterpret_cast<const uint32_t*>(tileg + 544);
        const uint32_t* scu_arr = reinterpret_cast<const uint32_t*>(tileu + 32);
        const uint32_t* q3u_arr = reinterpret_cast<const uint32_t*>(tileu + 544);
#pragma unroll
        for (int ib32 = 0; ib32 < 8; ++ib32) {
          const uint32_t auxg = iq3_ld_u32<NT_STAGGER>(scg_arr + ib32 * 16 + lane16);
          const uint32_t auxu = iq3_ld_u32<NT_STAGGER>(scu_arr + ib32 * 16 + lane16);
          const uint32_t qg_half = iq3_ld_u32<NT_STAGGER>(q3g_arr + ib32 * 32 + lane);
          const uint32_t qu_half = iq3_ld_u32<NT_STAGGER>(q3u_arr + ib32 * 32 + lane);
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
          constexpr float kLog2E = 1.44269504088896340736f;
          const float v = (g / (1.0f + exp2f(-g * kLog2E))) * u;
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
  if (static_cast<int>(blockIdx.x) * 16 >= N || N <= 0) return;

  const int safe_row = (n_row < N) ? n_row : (N - 1);
  const int nb = K >> 8;
  const uint8_t* w_row = W + static_cast<size_t>(safe_row) * nb * 144ULL;
  float8_t acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  for (int kb = 0; kb < nb; ++kb) {
    const int k_base = kb * 256;
    const uint8_t* blk = w_row + static_cast<size_t>(kb) * 144ULL;
    const __half2 dm = *reinterpret_cast<const __half2*>(blk);
    const float d_raw = __half2float(__low2half(dm));
    const float dmin_raw = __half2float(__high2half(dm));
    const float d = isfinite(d_raw) ? d_raw : 0.0f;
    const float dmin = isfinite(dmin_raw) ? dmin_raw : 0.0f;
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

  if (n_row < N) {
#pragma unroll
    for (int vg = 0; vg < 8; ++vg) {
      const int gm = vg * 2 + is_hi;
      if (gm < M) {
        float v = acc[vg] * output_mult;
        if (isfinite(softcap) && softcap > 0.0f) {
          const float z = v / softcap;
          const float az = fabsf(z);
          const float t = exp2f(-2.8853900817779268f * az);
          v = softcap * ((az < 0.004f) ? z : copysignf((1.0f - t) / (1.0f + t), z));
        }
        Y[static_cast<size_t>(gm) * N + n_row] = v;
      }
    }
  }
}

// ============================================================================
// 3b. M<=16 & Prefill RDNA3 FP16 WMMA Q4_K GEMM (with 16-row Tile-SOA REPACK16!)
// ============================================================================
// Wave s11p47: Non-temporal global load helpers for Q4_K weights (GLC/SLC bypass)
template <bool NT>
__device__ __forceinline__ uint32_t q4k_ld_u32(const uint32_t* p) {
  if constexpr (NT) {
    return __builtin_nontemporal_load(p);
  } else {
    return *p;
  }
}

template <bool NT>
__device__ __forceinline__ uint4 q4k_ld_u4(const uint4* p) {
  if constexpr (NT) {
    const uint32_t* u = reinterpret_cast<const uint32_t*>(p);
    return make_uint4(__builtin_nontemporal_load(u + 0),
                      __builtin_nontemporal_load(u + 1),
                      __builtin_nontemporal_load(u + 2),
                      __builtin_nontemporal_load(u + 3));
  } else {
    return *p;
  }
}

template <int M_TILES, bool REPACK16 = false, bool NT_STAGGER = false, bool Xor = false, int Threads = 128>
__global__ void __launch_bounds__(Threads) gemm_wmma_q4k_kernel(
    const uint8_t* __restrict__ W,
    const uint16_t* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K,
    float output_mult,
    float softcap) {
  // Fixed low-K then high-K order on both half-waves. A verified token
  // can move between even and odd rows when a draft branches or is rejected.
  constexpr int BM = M_TILES * 16;
  constexpr int X_STRIDE = Xor ? 256 : 264;
  __shared__ __align__(16) _Float16 s_X[BM][X_STRIDE];

  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int is_hi = lane >> 4;

  const int grp = blockIdx.x * (Threads / 32) + wave;
  const int n_row = grp * 16 + lane16;
  const int m_base = blockIdx.y * BM;
  const int nb = K >> 8;
  const int sk = static_cast<int>(blockIdx.z);
  const int sk_n = static_cast<int>(gridDim.z);
  const int kb_beg = (sk_n > 1) ? ((nb * sk) / sk_n) : 0;
  const int kb_end = (sk_n > 1) ? ((nb * (sk + 1)) / sk_n) : nb;
  const int kb_cnt = kb_end - kb_beg;
  const bool grp_valid = (grp * 16 < N) && (N > 0);
  const int safe_row = (n_row < N) ? n_row : (N > 0 ? N - 1 : 0);
  const uint8_t* w_row = (!REPACK16 && grp_valid) ? (W + static_cast<size_t>(safe_row) * nb * 144ULL) : nullptr;
  const uint8_t* w_grp = (REPACK16 && grp_valid) ? (W + static_cast<size_t>(grp) * nb * 2304ULL) : nullptr;

  float8_t acc[M_TILES];
#pragma unroll
  for (int mt = 0; mt < M_TILES; ++mt) {
    acc[mt] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  }

  const int kb_phase = (NT_STAGGER && kb_cnt > 0) ? ((static_cast<int>(blockIdx.x) * 7) % kb_cnt) : 0;
  for (int kb_step = 0; kb_step < kb_cnt; ++kb_step) {
    const int kb_rel = NT_STAGGER ? ((kb_step + kb_phase < kb_cnt) ? (kb_step + kb_phase) : (kb_step + kb_phase - kb_cnt)) : kb_step;
    const int kb = kb_beg + kb_rel;
    const int k_base = kb * 256;
    stage_prefill_x<Xor, Threads>(s_X, X, tid, m_base, k_base, M, K);

    if constexpr (REPACK16) {
      if (w_grp != nullptr) {
        const uint8_t* tile = w_grp + static_cast<size_t>(kb) * 2304ULL;
        const uint32_t dm_u32 = q4k_ld_u32<NT_STAGGER>(reinterpret_cast<const uint32_t*>(tile) + lane16);
        const __half2 dm = *reinterpret_cast<const __half2*>(&dm_u32);
        const float d_raw = __half2float(__low2half(dm));
        const float dmin_raw = __half2float(__high2half(dm));
        const float d = isfinite(d_raw) ? d_raw : 0.0f;
        const float dmin = isfinite(dmin_raw) ? dmin_raw : 0.0f;
        const uint32_t* sc_arr = reinterpret_cast<const uint32_t*>(tile + 64);
        uint32_t sc_u32[3] = {
            q4k_ld_u32<NT_STAGGER>(sc_arr + lane16),
            q4k_ld_u32<NT_STAGGER>(sc_arr + 16 + lane16),
            q4k_ld_u32<NT_STAGGER>(sc_arr + 32 + lane16)};
        const uint8_t* sc_ptr = reinterpret_cast<const uint8_t*>(sc_u32);
        const uint4* qs_arr = reinterpret_cast<const uint4*>(tile + 256);
        uint4 q16_cur = q4k_ld_u4<NT_STAGGER>(qs_arr + lane);
#pragma unroll
        for (int j64 = 0; j64 < 4; ++j64) {
          uint8_t sc0, m0, sc1, m1;
          get_scale_min_k4(2 * j64, sc_ptr, sc0, m0);
          get_scale_min_k4(2 * j64 + 1, sc_ptr, sc1, m1);
          const uint4 q16 = q16_cur;
          if (j64 + 1 < 4) {
            q16_cur = q4k_ld_u4<NT_STAGGER>(qs_arr + (j64 + 1) * 32 + lane);
          }
          {
            const half16_t b_own = dequant_q4k_16_u4(q16, d * sc0, dmin * m0, 0);
            const half16_t b_oth = shfl_xor16_half16(b_own);
#pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
              const half16_t a0 = load_prefill_x<Xor>(s_X[mt * 16 + lane16], lane16, (j64 * 64) / 8);
              acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, is_hi ? b_oth : b_own, acc[mt]);
              const half16_t a1 = load_prefill_x<Xor>(s_X[mt * 16 + lane16], lane16, (j64 * 64 + 16) / 8);
              acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, is_hi ? b_own : b_oth, acc[mt]);
            }
          }
          {
            const half16_t b_own = dequant_q4k_16_u4(q16, d * sc1, dmin * m1, 1);
            const half16_t b_oth = shfl_xor16_half16(b_own);
#pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
              const half16_t a0 = load_prefill_x<Xor>(s_X[mt * 16 + lane16], lane16, (j64 * 64 + 32) / 8);
              acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, is_hi ? b_oth : b_own, acc[mt]);
              const half16_t a1 = load_prefill_x<Xor>(s_X[mt * 16 + lane16], lane16, (j64 * 64 + 32 + 16) / 8);
              acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, is_hi ? b_own : b_oth, acc[mt]);
            }
          }
        }
      }
    } else if (w_row != nullptr) {
      const uint8_t* blk = w_row + static_cast<size_t>(kb) * 144ULL;
      const __half2 dm = *reinterpret_cast<const __half2*>(blk);
      const float d_raw = __half2float(__low2half(dm));
      const float dmin_raw = __half2float(__high2half(dm));
      const float d = isfinite(d_raw) ? d_raw : 0.0f;
      const float dmin = isfinite(dmin_raw) ? dmin_raw : 0.0f;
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
#pragma unroll
          for (int mt = 0; mt < M_TILES; ++mt) {
            const half16_t a0 = load_prefill_x<Xor>(s_X[mt * 16 + lane16], lane16, (j64 * 64) / 8);
            acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, is_hi ? b_oth : b_own, acc[mt]);
            const half16_t a1 = load_prefill_x<Xor>(s_X[mt * 16 + lane16], lane16, (j64 * 64 + 16) / 8);
            acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, is_hi ? b_own : b_oth, acc[mt]);
          }
        }
        {
          const half16_t b_own = dequant_q4k_16(q32 + is_hi * 16, d * sc1, dmin * m1, 1);
          const half16_t b_oth = shfl_xor16_half16(b_own);
#pragma unroll
          for (int mt = 0; mt < M_TILES; ++mt) {
            const half16_t a0 = load_prefill_x<Xor>(s_X[mt * 16 + lane16], lane16, (j64 * 64 + 32) / 8);
            acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, is_hi ? b_oth : b_own, acc[mt]);
            const half16_t a1 = load_prefill_x<Xor>(s_X[mt * 16 + lane16], lane16, (j64 * 64 + 32 + 16) / 8);
            acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, is_hi ? b_own : b_oth, acc[mt]);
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
          if (isfinite(softcap) && softcap > 0.0f) {
            const float z = v / softcap;
            const float az = fabsf(z);
            const float t = exp2f(-2.8853900817779268f * az);
            v = softcap * ((az < 0.004f) ? z : copysignf((1.0f - t) / (1.0f + t), z));
          }
          Y[(static_cast<size_t>(sk) * static_cast<size_t>(M) + static_cast<size_t>(gm)) * N + n_row] = v;
        }
      }
    }
  }
}

// ============================================================================
// 4. M<=16 Fused Q4_K Gate + Up + SiLU WMMA (4 Waves/Block, s_X LDS, REPACK16!)
// ============================================================================

// ============================================================================
// 3c. M<=16 Fused Q+K+V RDNA3 FP16 WMMA Q4_K GEMM (S11P43 Track 3)
//     BN_WAVES=2 -> block=64, 32 rows/CTA, grid=192 (128 Q + 32 K + 32 V)
//     BN_WAVES=4 -> block=128, 64 rows/CTA, grid=96  (64 Q + 16 K + 16 V)
// ============================================================================
template <bool REPACK16 = false, int BN_WAVES = 2, bool DB_H2 = false, bool NT_STAGGER = false>
__global__ void __launch_bounds__(BN_WAVES * 32) gemm_wmma_q4k_qkv_m16_kernel(
    const uint8_t* __restrict__ Wq,
    const uint8_t* __restrict__ Wk,
    const uint8_t* __restrict__ Wv,
    const uint16_t* __restrict__ X,
    float* __restrict__ Yq,
    float* __restrict__ Yk,
    float* __restrict__ Yv,
    int M, int Nq, int Nk, int Nv, int K) {
  static_assert(BN_WAVES == 2 || BN_WAVES == 4, "BN_WAVES must be 2 or 4");
  constexpr int BLOCK_THREADS = BN_WAVES * 32;
  constexpr int BN_ROWS = BN_WAVES * 16;
  constexpr int X_STRIDE = 264;
  constexpr int X_BUFS = DB_H2 ? 2 : 1;
  __shared__ _Float16 s_X[X_BUFS][16][X_STRIDE];

  const int q_blocks = (Nq + BN_ROWS - 1) / BN_ROWS;
  const int k_blocks = (Nk + BN_ROWS - 1) / BN_ROWS;
  const int bx = static_cast<int>(blockIdx.x);

  const uint8_t* W;
  float* Y;
  int N;
  int local_blk;
  if (bx < q_blocks) {
    W = Wq; Y = Yq; N = Nq; local_blk = bx;
  } else if (bx < q_blocks + k_blocks) {
    W = Wk; Y = Yk; N = Nk; local_blk = bx - q_blocks;
  } else {
    W = Wv; Y = Yv; N = Nv; local_blk = bx - (q_blocks + k_blocks);
  }

  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int is_hi = lane >> 4;

  const int grp = local_blk * BN_WAVES + wave;
  const int n_row = grp * 16 + lane16;
  const int nb = K >> 8;
  const bool grp_valid = (grp * 16 < N) && (N > 0);
  const int safe_row = (n_row < N) ? n_row : (N > 0 ? N - 1 : 0);
  const uint8_t* w_row = (!REPACK16 && grp_valid) ? (W + static_cast<size_t>(safe_row) * nb * 144ULL) : nullptr;
  const uint8_t* w_grp = (REPACK16 && grp_valid) ? (W + static_cast<size_t>(grp) * nb * 2304ULL) : nullptr;

  float8_t acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  auto load_x_tile = [&](int kb_idx, int buf_idx) {
    const int k_base = kb_idx * 256;
    for (int idx = tid; idx < 16 * 32; idx += BLOCK_THREADS) {
      const int mr = idx >> 5;
      const int kc = (idx & 31) << 3;
      uint4 v = {0u, 0u, 0u, 0u};
      if (mr < M) {
        v = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(mr) * K + k_base + kc);
      }
      *reinterpret_cast<uint4*>(&s_X[buf_idx][mr][kc]) = v;
    }
  };

  const int kb_phase = (NT_STAGGER && REPACK16 && nb > 0)
      ? static_cast<int>((static_cast<uint32_t>(blockIdx.x) * 7u) % static_cast<uint32_t>(nb))
      : 0;
  auto wrap_kb = [&](int step) {
    if constexpr (NT_STAGGER && REPACK16) {
      const int idx = step + kb_phase;
      return (idx < nb) ? idx : (idx - nb);
    } else {
      return step;
    }
  };

  if constexpr (DB_H2) {
    if (nb > 0) {
      load_x_tile(wrap_kb(0), 0);
      __syncthreads();
    }
  }

  for (int kb_step = 0; kb_step < nb; ++kb_step) {
    const int kb = wrap_kb(kb_step);
    const int cur_buf = DB_H2 ? (kb_step & 1) : 0;
    if constexpr (!DB_H2) {
      load_x_tile(kb, 0);
      __syncthreads();
    }

    if constexpr (REPACK16) {
      if (w_grp != nullptr) {
        const uint8_t* tile = w_grp + static_cast<size_t>(kb) * 2304ULL;
        const uint32_t dm_u32 = q4k_ld_u32<NT_STAGGER>(reinterpret_cast<const uint32_t*>(tile) + lane16);
        const __half2 dm = *reinterpret_cast<const __half2*>(&dm_u32);
        const float d_raw = __half2float(__low2half(dm));
        const float dmin_raw = __half2float(__high2half(dm));
        const float d = isfinite(d_raw) ? d_raw : 0.0f;
        const float dmin = isfinite(dmin_raw) ? dmin_raw : 0.0f;
        const uint32_t* sc_arr = reinterpret_cast<const uint32_t*>(tile + 64);
        uint32_t sc_u32[3] = {
            q4k_ld_u32<NT_STAGGER>(sc_arr + lane16),
            q4k_ld_u32<NT_STAGGER>(sc_arr + 16 + lane16),
            q4k_ld_u32<NT_STAGGER>(sc_arr + 32 + lane16)};
        const uint8_t* sc_ptr = reinterpret_cast<const uint8_t*>(sc_u32);
        const uint4* qs_arr = reinterpret_cast<const uint4*>(tile + 256);
        uint4 q16_cur = q4k_ld_u4<NT_STAGGER>(qs_arr + lane);
#pragma unroll
        for (int j64 = 0; j64 < 4; ++j64) {
          uint8_t sc0, m0, sc1, m1;
          get_scale_min_k4(2 * j64, sc_ptr, sc0, m0);
          get_scale_min_k4(2 * j64 + 1, sc_ptr, sc1, m1);
          const uint4 q16 = q16_cur;
          if (j64 + 1 < 4) {
            q16_cur = q4k_ld_u4<NT_STAGGER>(qs_arr + (j64 + 1) * 32 + lane);
          }
          const int k0_off = is_hi ? 16 : 0;
          const int k1_off = is_hi ? 0 : 16;
          {
            const half16_t b_own = DB_H2
                ? dequant_q4k_16_u4_h2(q16, d * sc0, dmin * m0, 0)
                : dequant_q4k_16_u4(q16, d * sc0, dmin * m0, 0);
            const half16_t b_oth = shfl_xor16_half16(b_own);
            const half16_t a0 = load_a_frag_lds(&s_X[cur_buf][lane16][j64 * 64 + k0_off]);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b_own, acc);
            const half16_t a1 = load_a_frag_lds(&s_X[cur_buf][lane16][j64 * 64 + k1_off]);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b_oth, acc);
          }
          {
            const half16_t b_own = DB_H2
                ? dequant_q4k_16_u4_h2(q16, d * sc1, dmin * m1, 1)
                : dequant_q4k_16_u4(q16, d * sc1, dmin * m1, 1);
            const half16_t b_oth = shfl_xor16_half16(b_own);
            const half16_t a0 = load_a_frag_lds(&s_X[cur_buf][lane16][j64 * 64 + 32 + k0_off]);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b_own, acc);
            const half16_t a1 = load_a_frag_lds(&s_X[cur_buf][lane16][j64 * 64 + 32 + k1_off]);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b_oth, acc);
          }
        }
      }
    } else if (w_row != nullptr) {
      const uint8_t* blk = w_row + static_cast<size_t>(kb) * 144ULL;
      const __half2 dm = *reinterpret_cast<const __half2*>(blk);
      const float d_raw = __half2float(__low2half(dm));
      const float dmin_raw = __half2float(__high2half(dm));
      const float d = isfinite(d_raw) ? d_raw : 0.0f;
      const float dmin = isfinite(dmin_raw) ? dmin_raw : 0.0f;
      const uint8_t* sc_ptr = blk + 4;
      const uint8_t* qs = blk + 16;
#pragma unroll
      for (int j64 = 0; j64 < 4; ++j64) {
        uint8_t sc0, m0, sc1, m1;
        get_scale_min_k4(2 * j64, sc_ptr, sc0, m0);
        get_scale_min_k4(2 * j64 + 1, sc_ptr, sc1, m1);
        const uint8_t* q32 = qs + j64 * 32;
        const int k0_off = is_hi ? 16 : 0;
        const int k1_off = is_hi ? 0 : 16;
        {
          const half16_t b_own = dequant_q4k_16(q32 + is_hi * 16, d * sc0, dmin * m0, 0);
          const half16_t b_oth = shfl_xor16_half16(b_own);
          const half16_t a0 = load_a_frag_lds(&s_X[cur_buf][lane16][j64 * 64 + k0_off]);
          acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b_own, acc);
          const half16_t a1 = load_a_frag_lds(&s_X[cur_buf][lane16][j64 * 64 + k1_off]);
          acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b_oth, acc);
        }
        {
          const half16_t b_own = dequant_q4k_16(q32 + is_hi * 16, d * sc1, dmin * m1, 1);
          const half16_t b_oth = shfl_xor16_half16(b_own);
          const half16_t a0 = load_a_frag_lds(&s_X[cur_buf][lane16][j64 * 64 + 32 + k0_off]);
          acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b_own, acc);
          const half16_t a1 = load_a_frag_lds(&s_X[cur_buf][lane16][j64 * 64 + 32 + k1_off]);
          acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b_oth, acc);
        }
      }
    }
    if constexpr (DB_H2) {
      if (kb_step + 1 < nb) {
        load_x_tile(wrap_kb(kb_step + 1), (kb_step + 1) & 1);
        __syncthreads();
      }
    } else {
      if (kb_step + 1 < nb) __syncthreads();
    }
  }

  if (n_row < N) {
#pragma unroll
    for (int vg = 0; vg < 8; ++vg) {
      const int gm = vg * 2 + is_hi;
      if (gm < M) {
        Y[static_cast<size_t>(gm) * N + n_row] = acc[vg];
      }
    }
  }
}

template <bool REPACK16 = false, bool NT_STAGGER = false>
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
  const bool grp_valid = (grp * 16 < N) && (N > 0);
  const int safe_row = (n_row < N) ? n_row : (N > 0 ? N - 1 : 0);
  const uint8_t* wg_row = (!REPACK16 && grp_valid) ? (Wg + static_cast<size_t>(safe_row) * nb * 144ULL) : nullptr;
  const uint8_t* wu_row = (!REPACK16 && grp_valid) ? (Wu + static_cast<size_t>(safe_row) * nb * 144ULL) : nullptr;
  const uint8_t* wg_grp = (REPACK16 && grp_valid) ? (Wg + static_cast<size_t>(grp) * nb * 2304ULL) : nullptr;
  const uint8_t* wu_grp = (REPACK16 && grp_valid) ? (Wu + static_cast<size_t>(grp) * nb * 2304ULL) : nullptr;

  float8_t acc_g = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float8_t acc_u = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  const int kb_phase = (NT_STAGGER && REPACK16 && nb > 0)
      ? static_cast<int>((static_cast<uint32_t>(blockIdx.x) * 7u) % static_cast<uint32_t>(nb))
      : 0;
  for (int kb_step = 0; kb_step < nb; ++kb_step) {
    const int kb = (NT_STAGGER && REPACK16)
        ? ((kb_step + kb_phase < nb) ? (kb_step + kb_phase) : (kb_step + kb_phase - nb))
        : kb_step;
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
        const uint32_t dmg_u = q4k_ld_u32<NT_STAGGER>(reinterpret_cast<const uint32_t*>(tileg) + lane16);
        const uint32_t dmu_u = q4k_ld_u32<NT_STAGGER>(reinterpret_cast<const uint32_t*>(tileu) + lane16);
        const __half2 dmg = *reinterpret_cast<const __half2*>(&dmg_u);
        const __half2 dmu = *reinterpret_cast<const __half2*>(&dmu_u);
        const float dg = __half2float(__low2half(dmg)), dming = __half2float(__high2half(dmg));
        const float du = __half2float(__low2half(dmu)), dminu = __half2float(__high2half(dmu));
        const uint32_t* scg_arr = reinterpret_cast<const uint32_t*>(tileg + 64);
        const uint32_t* scu_arr = reinterpret_cast<const uint32_t*>(tileu + 64);
        uint32_t scg_u32[3] = {
            q4k_ld_u32<NT_STAGGER>(scg_arr + lane16),
            q4k_ld_u32<NT_STAGGER>(scg_arr + 16 + lane16),
            q4k_ld_u32<NT_STAGGER>(scg_arr + 32 + lane16)};
        uint32_t scu_u32[3] = {
            q4k_ld_u32<NT_STAGGER>(scu_arr + lane16),
            q4k_ld_u32<NT_STAGGER>(scu_arr + 16 + lane16),
            q4k_ld_u32<NT_STAGGER>(scu_arr + 32 + lane16)};
        const uint8_t* scg_p = reinterpret_cast<const uint8_t*>(scg_u32);
        const uint8_t* scu_p = reinterpret_cast<const uint8_t*>(scu_u32);
        const uint4* qsg_arr = reinterpret_cast<const uint4*>(tileg + 256);
        const uint4* qsu_arr = reinterpret_cast<const uint4*>(tileu + 256);
        uint4 qg16_cur = q4k_ld_u4<NT_STAGGER>(qsg_arr + lane);
        uint4 qu16_cur = q4k_ld_u4<NT_STAGGER>(qsu_arr + lane);
#pragma unroll
        for (int j64 = 0; j64 < 4; ++j64) {
          uint8_t scg0, mg0, scg1, mg1, scu0, mu0, scu1, mu1;
          get_scale_min_k4(2 * j64, scg_p, scg0, mg0);
          get_scale_min_k4(2 * j64 + 1, scg_p, scg1, mg1);
          get_scale_min_k4(2 * j64, scu_p, scu0, mu0);
          get_scale_min_k4(2 * j64 + 1, scu_p, scu1, mu1);
          const uint4 qg16 = qg16_cur;
          const uint4 qu16 = qu16_cur;
          if (j64 + 1 < 4) {
            qg16_cur = q4k_ld_u4<NT_STAGGER>(qsg_arr + (j64 + 1) * 32 + lane);
            qu16_cur = q4k_ld_u4<NT_STAGGER>(qsu_arr + (j64 + 1) * 32 + lane);
          }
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
        constexpr float kLog2E = 1.44269504088896340736f;
        const float v = (g / (1.0f + exp2f(-g * kLog2E))) * u;
        out_f16[static_cast<size_t>(gm) * N + n_row] = __half_as_ushort(__float2half(v));
      }
    }
  }
}

// Wave s11p46 Track 2 (opt-in STRATA_GLIMMER_DF2_GU_DIRECT_A=1, default OFF):
// 0-LDS, 0-barrier Direct-A fused Gate+Up+SiLU Q4_K WMMA kernel for M <= 16.
// Eliminates 8,448 B LDS/CTA and 260 __syncthreads() barriers/round across 5 DF2 layers.
template <bool REPACK16 = false, int BN_WAVES = 4, bool NT_STAGGER = false>
__global__ void __launch_bounds__(BN_WAVES * 32)
df2_gemm_wmma_q4k_fused_gu_silu_m16_direct_a_kernel(
    const uint8_t* __restrict__ Wg,
    const uint8_t* __restrict__ Wu,
    const uint16_t* __restrict__ X,
    uint16_t* __restrict__ out_f16,
    int M, int N, int K) {
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int is_hi = lane >> 4;

  const int grp = blockIdx.x * BN_WAVES + wave;
  const int n_row = grp * 16 + lane16;
  const int nb = K >> 8;
  if (grp * 16 >= N || N <= 0) return;

  const int safe_row = (n_row < N) ? n_row : (N - 1);
  const uint8_t* wg_base = REPACK16
      ? (Wg + static_cast<size_t>(grp) * nb * 2304ULL)
      : (Wg + static_cast<size_t>(safe_row) * nb * 144ULL);
  const uint8_t* wu_base = REPACK16
      ? (Wu + static_cast<size_t>(grp) * nb * 2304ULL)
      : (Wu + static_cast<size_t>(safe_row) * nb * 144ULL);

  float8_t acc_g = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float8_t acc_u = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  const int kb_phase = (NT_STAGGER && REPACK16 && nb > 0)
      ? static_cast<int>((static_cast<uint32_t>(blockIdx.x) * 7u) % static_cast<uint32_t>(nb))
      : 0;
  for (int kb_step = 0; kb_step < nb; ++kb_step) {
    const int kb = (NT_STAGGER && REPACK16)
        ? ((kb_step + kb_phase < nb) ? (kb_step + kb_phase) : (kb_step + kb_phase - nb))
        : kb_step;
    const int k_base = kb * 256;
    if constexpr (REPACK16) {
      const uint8_t* tileg = wg_base + static_cast<size_t>(kb) * 2304ULL;
      const uint8_t* tileu = wu_base + static_cast<size_t>(kb) * 2304ULL;
      const uint32_t dmg_u = q4k_ld_u32<NT_STAGGER>(reinterpret_cast<const uint32_t*>(tileg) + lane16);
      const uint32_t dmu_u = q4k_ld_u32<NT_STAGGER>(reinterpret_cast<const uint32_t*>(tileu) + lane16);
      const __half2 dmg = *reinterpret_cast<const __half2*>(&dmg_u);
      const __half2 dmu = *reinterpret_cast<const __half2*>(&dmu_u);
      const float dg_raw = __half2float(__low2half(dmg));
      const float dming_raw = __half2float(__high2half(dmg));
      const float du_raw = __half2float(__low2half(dmu));
      const float dminu_raw = __half2float(__high2half(dmu));
      const float dg = isfinite(dg_raw) ? dg_raw : 0.0f;
      const float dming = isfinite(dming_raw) ? dming_raw : 0.0f;
      const float du = isfinite(du_raw) ? du_raw : 0.0f;
      const float dminu = isfinite(dminu_raw) ? dminu_raw : 0.0f;

      const uint32_t* scg_arr = reinterpret_cast<const uint32_t*>(tileg + 64);
      const uint32_t* scu_arr = reinterpret_cast<const uint32_t*>(tileu + 64);
      uint32_t scg_u32[3] = {
          q4k_ld_u32<NT_STAGGER>(scg_arr + lane16),
          q4k_ld_u32<NT_STAGGER>(scg_arr + 16 + lane16),
          q4k_ld_u32<NT_STAGGER>(scg_arr + 32 + lane16)};
      uint32_t scu_u32[3] = {
          q4k_ld_u32<NT_STAGGER>(scu_arr + lane16),
          q4k_ld_u32<NT_STAGGER>(scu_arr + 16 + lane16),
          q4k_ld_u32<NT_STAGGER>(scu_arr + 32 + lane16)};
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

        const uint4 qg16 = q4k_ld_u4<NT_STAGGER>(qsg_arr + j64 * 32 + lane);
        const uint4 qu16 = q4k_ld_u4<NT_STAGGER>(qsu_arr + j64 * 32 + lane);

        {
          const half16_t a0 = load_a_frag_global(X, lane16, M, K, k_base + j64 * 64);
          const half16_t a1 = load_a_frag_global(X, lane16, M, K, k_base + j64 * 64 + 16);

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
          const half16_t a0 = load_a_frag_global(X, lane16, M, K, k_base + j64 * 64 + 32);
          const half16_t a1 = load_a_frag_global(X, lane16, M, K, k_base + j64 * 64 + 48);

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
    } else {
      const uint8_t* blkg = wg_base + static_cast<size_t>(kb) * 144ULL;
      const uint8_t* blku = wu_base + static_cast<size_t>(kb) * 144ULL;
      const __half2 dmg = *reinterpret_cast<const __half2*>(blkg);
      const __half2 dmu = *reinterpret_cast<const __half2*>(blku);
      const float dg_raw = __half2float(__low2half(dmg));
      const float dming_raw = __half2float(__high2half(dmg));
      const float du_raw = __half2float(__low2half(dmu));
      const float dminu_raw = __half2float(__high2half(dmu));
      const float dg = isfinite(dg_raw) ? dg_raw : 0.0f;
      const float dming = isfinite(dming_raw) ? dming_raw : 0.0f;
      const float du = isfinite(du_raw) ? du_raw : 0.0f;
      const float dminu = isfinite(dminu_raw) ? dminu_raw : 0.0f;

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
          const half16_t a0 = load_a_frag_global(X, lane16, M, K, k_base + j64 * 64);
          const half16_t a1 = load_a_frag_global(X, lane16, M, K, k_base + j64 * 64 + 16);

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
          const half16_t a0 = load_a_frag_global(X, lane16, M, K, k_base + j64 * 64 + 32);
          const half16_t a1 = load_a_frag_global(X, lane16, M, K, k_base + j64 * 64 + 48);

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
  }

  if (n_row < N) {
#pragma unroll
    for (int vg = 0; vg < 8; ++vg) {
      const int gm = vg * 2 + is_hi;
      if (gm < M) {
        const float g = acc_g[vg];
        const float u = acc_u[vg];
        constexpr float kLog2E = 1.44269504088896340736f;
        const float v = (g / (1.0f + exp2f(-g * kLog2E))) * u;
        out_f16[static_cast<size_t>(gm) * N + n_row] = __half_as_ushort(__float2half(v));
      }
    }
  }
}

// ============================================================================
// 5a. M<=16 Split-K Q8_0 WMMA (fixes 4-block 56-CU idle on N=256 W_k/W_v: 6.1ms -> <0.6ms!)
//     16 rows/block (1 Wave32), Split-K = 4 (blockIdx.y = 0..3) -> 64 blocks on 60 CUs!
// ============================================================================

// ============================================================================
// 5a-pair. Zero-Memset, Zero-Atomic Fused W_k + W_v Q8_0 WMMA Split-K (S11P43)
//          Grid: (ceil(N/16)=16, split_k=4), Block: 32 (1 Wave32), LDS: 0 B
// ============================================================================
__global__ void __launch_bounds__(32) gemm_wmma_q8_0_kv_pair_part_kernel(
    const uint8_t* __restrict__ W_k,
    const uint8_t* __restrict__ W_v,
    const uint16_t* __restrict__ X,
    float* __restrict__ Y_k_part,
    float* __restrict__ Y_v_part,
    int M, int N, int K, int split_k) {
  const int lane = static_cast<int>(threadIdx.x);
  const int lane16 = lane & 15;
  const int is_hi = lane >> 4;
  const int n_row = static_cast<int>(blockIdx.x) * 16 + lane16;
  if (static_cast<int>(blockIdx.x) * 16 >= N || N <= 0) return;

  const int safe_row = (n_row < N) ? n_row : (N - 1);
  const int nb32 = K >> 5;
  const int sk = static_cast<int>(blockIdx.y);
  const int b_beg = (nb32 * sk) / split_k;
  const int b_end = (nb32 * (sk + 1)) / split_k;

  const size_t row_off = static_cast<size_t>(safe_row) * static_cast<size_t>(nb32) * 34ULL;
  const uint8_t* wk_row = W_k + row_off;
  const uint8_t* wv_row = W_v + row_off;

  float8_t acc_k = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float8_t acc_v = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

#pragma unroll 1
  for (int ib = b_beg; ib < b_end; ++ib) {
    const half16_t a0 = load_a_frag_global(X, lane16, M, K, ib * 32);
    const half16_t a1 = load_a_frag_global(X, lane16, M, K, ib * 32 + 16);

    const uint8_t* blk_k = wk_row + static_cast<size_t>(ib) * 34ULL;
    uint16_t dk_bits;
    memcpy(&dk_bits, blk_k, 2);
    const float dk = __half2float(__ushort_as_half(dk_bits));
    const int8_t* qsk = reinterpret_cast<const int8_t*>(blk_k + 2 + is_hi * 16);
    half16_t bk_own;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      bk_own[j] = static_cast<_Float16>(dk * static_cast<float>(qsk[j]));
    }
    const half16_t bk_oth = shfl_xor16_half16(bk_own);
    acc_k = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, is_hi ? bk_oth : bk_own, acc_k);
    acc_k = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, is_hi ? bk_own : bk_oth, acc_k);

    const uint8_t* blk_v = wv_row + static_cast<size_t>(ib) * 34ULL;
    uint16_t dv_bits;
    memcpy(&dv_bits, blk_v, 2);
    const float dv = __half2float(__ushort_as_half(dv_bits));
    const int8_t* qsv = reinterpret_cast<const int8_t*>(blk_v + 2 + is_hi * 16);
    half16_t bv_own;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
      bv_own[j] = static_cast<_Float16>(dv * static_cast<float>(qsv[j]));
    }
    const half16_t bv_oth = shfl_xor16_half16(bv_own);
    acc_v = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, is_hi ? bv_oth : bv_own, acc_v);
    acc_v = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, is_hi ? bv_own : bv_oth, acc_v);
  }

  if (n_row < N) {
    const size_t sk_base = static_cast<size_t>(sk) * static_cast<size_t>(M) * static_cast<size_t>(N);
#pragma unroll
    for (int vg = 0; vg < 8; ++vg) {
      const int gm = vg * 2 + is_hi;
      if (gm < M) {
        const size_t idx = sk_base + static_cast<size_t>(gm) * static_cast<size_t>(N) + static_cast<size_t>(n_row);
        Y_k_part[idx] = acc_k[vg];
        Y_v_part[idx] = acc_v[vg];
      }
    }
  }
}

__global__ void __launch_bounds__(32) gemm_wmma_q8_0_m16_splitk_kernel(
    const uint8_t* __restrict__ W,
    const uint16_t* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K, int split_k) {
  const int lane = threadIdx.x;
  const int lane16 = lane & 15;
  const int is_hi = lane >> 4;
  const int n_row = blockIdx.x * 16 + lane16;
  if (static_cast<int>(blockIdx.x) * 16 >= N || N <= 0) return;

  const int safe_row = (n_row < N) ? n_row : (N - 1);
  const int nb32 = K >> 5;
  const int sk = blockIdx.y;
  const int b_beg = (nb32 * sk) / split_k;
  const int b_end = (nb32 * (sk + 1)) / split_k;
  const uint8_t* w_row = W + static_cast<size_t>(safe_row) * nb32 * 34ULL;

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

  if (n_row < N) {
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

  const int grp = blockIdx.x * 4 + wave;
  const int n_row = grp * 16 + lane16;
  const int m_base = blockIdx.y * BM;
  const int nb32 = K >> 5;
  const bool grp_valid = (grp * 16 < N) && (N > 0);
  const int safe_row = (n_row < N) ? n_row : (N > 0 ? N - 1 : 0);
  const uint8_t* w_row = grp_valid ? (W + static_cast<size_t>(safe_row) * nb32 * 34ULL) : nullptr;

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
        const float d_raw = __half2float(__ushort_as_half(d_bits));
      const float d = isfinite(d_raw) ? d_raw : 0.0f;
        int8_t q16[16];
        memcpy(q16, blk + 2 + is_hi * 16, 16);
        half16_t b_own;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
          b_own[j] = static_cast<_Float16>(d * static_cast<float>(q16[j]));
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
    if (k_base + 128 < K) __syncthreads();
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

  const int grp = blockIdx.x * 4 + wave;
  const int n_row = grp * 16 + lane16;
  const int m_base = blockIdx.y * 16;
  const int sk = static_cast<int>(blockIdx.z);
  const int sk_n = static_cast<int>(gridDim.z);
  const int n_kblk = K >> 7;
  const int k_beg = (sk_n > 1) ? (((n_kblk * sk) / sk_n) << 7) : 0;
  const int k_end = (sk_n > 1) ? (((n_kblk * (sk + 1)) / sk_n) << 7) : K;
  const bool grp_valid = (grp * 16 < N) && (N > 0);
  const int safe_row = (n_row < N) ? n_row : (N > 0 ? N - 1 : 0);
  const uint16_t* w_row = grp_valid ? (W + static_cast<size_t>(safe_row) * K) : nullptr;

  float8_t acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  for (int k_base = k_beg; k_base < k_end; k_base += 128) {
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
        const uint4 w0 = *reinterpret_cast<const uint4*>(wp);
        const uint4 w1 = *reinterpret_cast<const uint4*>(wp + 8);
        const uint32_t ws[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
        half16_t b_own;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          b_own[j * 2 + 0] = static_cast<_Float16>(__uint_as_float(ws[j] << 16));
          b_own[j * 2 + 1] = static_cast<_Float16>(__uint_as_float(ws[j] & 0xFFFF0000u));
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
    if (k_base + 128 < k_end) __syncthreads();
  }

  if (n_row < N) {
#pragma unroll
    for (int vg = 0; vg < 8; ++vg) {
      const int gm = m_base + vg * 2 + is_hi;
      if (gm < M) {
        Y[(static_cast<size_t>(sk) * static_cast<size_t>(M) + static_cast<size_t>(gm)) * N + n_row] = acc[vg];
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
    const float d_raw = __half2float(__low2half(dm));
    const float dmin_raw = __half2float(__high2half(dm));
    const float d = isfinite(d_raw) ? d_raw : 0.0f;
    const float dmin = isfinite(dmin_raw) ? dmin_raw : 0.0f;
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

// Wave s11p62: Batched GPU-resident BF16 token_embd + optional weightless RMSNorm (HIP-Graph safe)
__global__ __launch_bounds__(256)
void embd_bf16_batched_kernel(
    const uint16_t* __restrict__ w_bf16,
    const int32_t* __restrict__ tokens,
    float* __restrict__ out,
    int M, int H,
    int apply_embd_norm,
    float eps) {
  const int m = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  if (m >= M || w_bf16 == nullptr || tokens == nullptr || out == nullptr || H <= 0) return;
  float* dst = out + static_cast<size_t>(m) * static_cast<size_t>(H);
  const int32_t tok = tokens[m];
  if (tok < 0) {
    for (int i = tid; i < H; i += static_cast<int>(blockDim.x)) dst[i] = 0.0f;
    return;
  }
  const uint16_t* row = w_bf16 + static_cast<size_t>(tok) * static_cast<size_t>(H);
  const bool aligned16 =
      ((H & 7) == 0) &&
      ((reinterpret_cast<uintptr_t>(row) & 15U) == 0U) &&
      ((reinterpret_cast<uintptr_t>(dst) & 15U) == 0U);
  float ss = 0.0f;
  if (aligned16) {
    const int nvec = H >> 3;
    const uint4* row4 = reinterpret_cast<const uint4*>(row);
    float4* dst4 = reinterpret_cast<float4*>(dst);
    for (int i = tid; i < nvec; i += static_cast<int>(blockDim.x)) {
      const uint4 v = row4[i];
      const float4 lo = make_float4(
          __uint_as_float((v.x & 0xFFFFU) << 16U),
          __uint_as_float(v.x & 0xFFFF0000U),
          __uint_as_float((v.y & 0xFFFFU) << 16U),
          __uint_as_float(v.y & 0xFFFF0000U));
      const float4 hi = make_float4(
          __uint_as_float((v.z & 0xFFFFU) << 16U),
          __uint_as_float(v.z & 0xFFFF0000U),
          __uint_as_float((v.w & 0xFFFFU) << 16U),
          __uint_as_float(v.w & 0xFFFF0000U));
      dst4[i * 2 + 0] = lo;
      dst4[i * 2 + 1] = hi;
      ss += lo.x * lo.x + lo.y * lo.y + lo.z * lo.z + lo.w * lo.w +
            hi.x * hi.x + hi.y * hi.y + hi.z * hi.z + hi.w * hi.w;
    }
  } else {
    for (int i = tid; i < H; i += static_cast<int>(blockDim.x)) {
      const float fv = __uint_as_float(static_cast<uint32_t>(row[i]) << 16U);
      dst[i] = fv;
      ss += fv * fv;
    }
  }
  if (apply_embd_norm) {
    __shared__ float s_red[32];
    ss = warp_sum32(ss);
    if ((tid & 31) == 0) s_red[tid >> 5] = ss;
    __syncthreads();
    const int nwarps = static_cast<int>(blockDim.x) >> 5;
    float tot = (tid < nwarps) ? s_red[tid] : 0.0f;
    if (tid < 32) tot = warp_sum32(tot);
    if (tid == 0) s_red[0] = rsqrtf(tot / static_cast<float>(H) + eps);
    __syncthreads();
    const float inv = s_red[0];
    if (aligned16) {
      const int nvec4 = H >> 2;
      float4* dst4 = reinterpret_cast<float4*>(dst);
      for (int i = tid; i < nvec4; i += static_cast<int>(blockDim.x)) {
        float4 v = dst4[i];
        v.x *= inv; v.y *= inv; v.z *= inv; v.w *= inv;
        dst4[i] = v;
      }
    } else {
      for (int i = tid; i < H; i += static_cast<int>(blockDim.x)) {
        dst[i] *= inv;
      }
    }
  }
}

__device__ __forceinline__ float embd_ld_f16_unaligned(const uint8_t* p) {
  const uint16_t bits =
      static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8U);
  __half h;
  __builtin_memcpy(&h, &bits, sizeof(bits));
  return __half2float(h);
}

// Wave S11P80: Batched IQ3_S (110 B / 256 elems) token_embd + optional weightless RMSNorm.
__global__ __launch_bounds__(256)
void embd_iq3s_batched_kernel(
    const uint8_t* __restrict__ w_iq3s,
    const int32_t* __restrict__ tokens,
    int32_t single_tok,
    float* __restrict__ out,
    int M, int H,
    int apply_embd_norm,
    float eps) {
  const int m = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  if (m >= M) return;
  const int32_t tok = (tokens != nullptr) ? tokens[m] : single_tok;
  const int nb = H >> 8;
  const uint8_t* row = w_iq3s + static_cast<size_t>(tok) * static_cast<size_t>(nb) * 110ULL;
  float* dst = out + static_cast<size_t>(m) * static_cast<size_t>(H);

  float ss = 0.0f;
  for (int b = 0; b < nb; ++b) {
    const uint8_t* blk = row + static_cast<size_t>(b) * 110ULL;
    const float d = embd_ld_f16_unaligned(blk);
    const uint8_t* qs = blk + 2;
    const uint8_t* qh = blk + 66;
    const uint8_t* signs = blk + 74;
    const uint8_t* scales = blk + 106;
    const int ib32 = tid >> 5;
    const int lane32 = tid & 31;
    const int q_idx = lane32 >> 2;
    const int elem = lane32 & 3;
    const int ib64 = ib32 >> 1;
    const uint8_t sc_byte = scales[ib64];
    const uint32_t sc4 = (ib32 & 1) ? (static_cast<uint32_t>(sc_byte) >> 4)
                                    : (static_cast<uint32_t>(sc_byte) & 0x0FU);
    const float db = d * static_cast<float>(1U + 2U * sc4);
    const int pair = ib32 * 8 + q_idx;
    const uint32_t qh_bit = (static_cast<uint32_t>(qh[ib32]) >> q_idx) & 1U;
    const uint32_t gidx = static_cast<uint32_t>(qs[pair]) | (qh_bit << 8);
    const uint32_t g4 = iq3s_grid[gidx & 511U];
    const float mag = static_cast<float>((g4 >> (8 * elem)) & 0xFFU);
    const uint8_t sbyte = signs[ib32 * 4 + (lane32 >> 3)];
    const bool neg = ((sbyte >> (lane32 & 7)) & 1U) != 0U;
    const float val = neg ? (-db * mag) : (db * mag);
    dst[b * 256 + tid] = val;
    ss += val * val;
  }
  if (apply_embd_norm) {
    __shared__ float s_red[32];
    ss = warp_sum32(ss);
    if ((tid & 31) == 0) s_red[tid >> 5] = ss;
    __syncthreads();
    const int nwarps = static_cast<int>(blockDim.x) >> 5;
    float tot = (tid < nwarps) ? s_red[tid] : 0.0f;
    if (tid < 32) tot = warp_sum32(tot);
    if (tid == 0) s_red[0] = rsqrtf(tot / static_cast<float>(H) + eps);
    __syncthreads();
    const float inv = s_red[0];
    for (int i = tid; i < H; i += static_cast<int>(blockDim.x)) {
      dst[i] *= inv;
    }
  }
}

// Wave s11p63: Batched Q6_K (210 B / 256 elems) token_embd + optional weightless RMSNorm.
__global__ __launch_bounds__(256)
void embd_q6k_batched_kernel(
    const uint8_t* __restrict__ w_q6k,
    const int32_t* __restrict__ tokens,
    float* __restrict__ out,
    int M, int H,
    int apply_embd_norm,
    float eps) {
  const int m = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  if (m >= M || w_q6k == nullptr || tokens == nullptr || out == nullptr ||
      H <= 0 || ((H & 255) != 0)) return;
  float* dst = out + static_cast<uint64_t>(m) * static_cast<uint64_t>(H);
  const int32_t tok = tokens[m];
  if (tok < 0) {
    for (int i = tid; i < H; i += static_cast<int>(blockDim.x)) dst[i] = 0.0f;
    return;
  }
  const int nb = H >> 8;
  const uint8_t* row = w_q6k +
      static_cast<uint64_t>(tok) * static_cast<uint64_t>(nb) * 210ULL;
  const int n128     = tid >> 7;
  const int quarter  = (tid >> 5) & 3;
  const int l        = tid & 31;
  const int is       = l >> 4;
  const int ql_idx   = n128 * 64 + ((quarter & 1) << 5) + l;
  const int ql_shift = (quarter >> 1) << 2;
  const int qh_idx   = 128 + n128 * 32 + l;
  const int qh_shift = quarter << 1;
  const int sc_idx   = 192 + n128 * 8 + quarter * 2 + is;
  float ss = 0.0f;
  for (int b = 0; b < nb; ++b) {
    const uint8_t* blk = row + static_cast<uint64_t>(b) * 210ULL;
    const float d_raw = embd_ld_f16_unaligned(blk + 208);
    const float d = isfinite(d_raw) ? d_raw : 0.0f;
    const uint32_t low = (static_cast<uint32_t>(blk[ql_idx]) >> ql_shift) & 0x0FU;
    const uint32_t hi  = (static_cast<uint32_t>(blk[qh_idx]) >> qh_shift) & 0x03U;
    const int32_t  q   = static_cast<int32_t>(low | (hi << 4U)) - 32;
    const int8_t   sc  = static_cast<int8_t>(blk[sc_idx]);
    const float    val = d * static_cast<float>(sc) * static_cast<float>(q);
    dst[b * 256 + tid] = val;
    ss += val * val;
  }
  if (apply_embd_norm) {
    __shared__ float s_red[32];
    ss = warp_sum32(ss);
    if ((tid & 31) == 0) s_red[tid >> 5] = ss;
    __syncthreads();
    const int nwarps = static_cast<int>(blockDim.x) >> 5;
    float tot = (tid < nwarps) ? s_red[tid] : 0.0f;
    if (tid < 32) tot = warp_sum32(tot);
    if (tid == 0) {
      const float rms_raw = tot / static_cast<float>(H) + eps;
      s_red[0] = isfinite(rms_raw) ? rsqrtf(fmaxf(rms_raw, 1.0e-12f)) : 0.0f;
    }
    __syncthreads();
    const float inv = s_red[0];
    for (int i = tid; i < H; i += static_cast<int>(blockDim.x)) {
      dst[i] *= inv;
    }
  }
}

// Wave s11p63: Batched Q8_0 (34 B / 32 elems, align-safe) token_embd + optional weightless RMSNorm.
__global__ __launch_bounds__(256)
void embd_q8_0_batched_kernel(
    const uint8_t* __restrict__ w_q8_0,
    const int32_t* __restrict__ tokens,
    float* __restrict__ out,
    int M, int H,
    int apply_embd_norm,
    float eps) {
  const int m = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  if (m >= M || w_q8_0 == nullptr || tokens == nullptr || out == nullptr || H <= 0) return;
  float* dst = out + static_cast<uint64_t>(m) * static_cast<uint64_t>(H);
  const int32_t tok = tokens[m];
  if (tok < 0) {
    for (int i = tid; i < H; i += static_cast<int>(blockDim.x)) dst[i] = 0.0f;
    return;
  }
  const int nb = (H + 31) >> 5;
  const uint8_t* row = w_q8_0 +
      static_cast<uint64_t>(tok) * static_cast<uint64_t>(nb) * 34ULL;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int nwarps = static_cast<int>(blockDim.x) >> 5;
  float ss = 0.0f;
  for (int b = warp; b < nb; b += nwarps) {
    const uint8_t* blk = row + static_cast<uint64_t>(b) * 34ULL;
    const float d_raw = embd_ld_f16_unaligned(blk);
    const float d = isfinite(d_raw) ? d_raw : 0.0f;
    const int8_t q = static_cast<int8_t>(blk[2 + lane]);
    const int out_idx = (b << 5) + lane;
    if (out_idx < H) {
      const float val = d * static_cast<float>(q);
      dst[out_idx] = val;
      ss += val * val;
    }
  }
  if (apply_embd_norm) {
    __shared__ float s_red[32];
    ss = warp_sum32(ss);
    if (lane == 0) s_red[warp] = ss;
    __syncthreads();
    float tot = (tid < nwarps) ? s_red[tid] : 0.0f;
    if (tid < 32) tot = warp_sum32(tot);
    if (tid == 0) {
      const float rms_raw = tot / static_cast<float>(H) + eps;
      s_red[0] = isfinite(rms_raw) ? rsqrtf(fmaxf(rms_raw, 1.0e-12f)) : 0.0f;
    }
    __syncthreads();
    const float inv = s_red[0];
    if (((H & 3) == 0) && ((reinterpret_cast<uintptr_t>(dst) & 15U) == 0U)) {
      const int nvec4 = H >> 2;
      float4* dst4 = reinterpret_cast<float4*>(dst);
      for (int i = tid; i < nvec4; i += static_cast<int>(blockDim.x)) {
        float4 v = dst4[i];
        v.x *= inv; v.y *= inv; v.z *= inv; v.w *= inv;
        dst4[i] = v;
      }
    } else {
      for (int i = tid; i < H; i += static_cast<int>(blockDim.x)) {
        dst[i] *= inv;
      }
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
  if (H <= 0) return;
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  const float* src = in + static_cast<size_t>(m) * H;
  float* dst32 = out_f32 ? (out_f32 + static_cast<size_t>(m) * H) : nullptr;
  uint16_t* dst16 = out_f16 ? (out_f16 + static_cast<size_t>(m) * H) : nullptr;

  float ss = 0.0f;
  const bool vec4_ok = ((H & 3) == 0);
  if (vec4_ok) {
    const int H4 = H >> 2;
    const float4* src4 = reinterpret_cast<const float4*>(src);
    for (int i = tid; i < H4; i += blockDim.x) {
      const float4 v = src4[i];
      ss = fmaf(v.x, v.x, ss);
      ss = fmaf(v.y, v.y, ss);
      ss = fmaf(v.z, v.z, ss);
      ss = fmaf(v.w, v.w, ss);
    }
  } else {
    for (int i = tid; i < H; i += blockDim.x) {
      const float v = src[i];
      ss = fmaf(v, v, ss);
    }
  }
  __shared__ float s_red[32];
  ss = warp_sum32(ss);
  if ((tid & 31) == 0) s_red[tid >> 5] = ss;
  __syncthreads();
  const int nwarps = blockDim.x >> 5;
  float tot = (tid < nwarps) ? s_red[tid] : 0.0f;
  if (tid < 32) tot = warp_sum32(tot);
  if (tid == 0) {
    const float ms = tot / static_cast<float>(H) + eps;
    const float r = (isfinite(ms) && ms > 0.0f) ? rsqrtf(fmaxf(ms, 1.0e-12f)) : 0.0f;
    s_red[0] = isfinite(r) ? r : 0.0f;
  }
  __syncthreads();
  const float inv = s_red[0];

  if (vec4_ok) {
    const int H4 = H >> 2;
    const float4* src4 = reinterpret_cast<const float4*>(src);
    const float4* w4 = w ? reinterpret_cast<const float4*>(w) : nullptr;
    float4* dst32_4 = dst32 ? reinterpret_cast<float4*>(dst32) : nullptr;
    uint2* dst16_2 = dst16 ? reinterpret_cast<uint2*>(dst16) : nullptr;
    for (int i = tid; i < H4; i += blockDim.x) {
      const float4 x = src4[i];
      const float4 wi = w4 ? w4[i] : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
      const float4 y = make_float4(x.x * inv * wi.x, x.y * inv * wi.y,
                                   x.z * inv * wi.z, x.w * inv * wi.w);
      if (dst32_4) dst32_4[i] = y;
      if (dst16_2) {
        const __half2 h0 = __floats2half2_rn(y.x, y.y);
        const __half2 h1 = __floats2half2_rn(y.z, y.w);
        uint2 u;
        u.x = *reinterpret_cast<const uint32_t*>(&h0);
        u.y = *reinterpret_cast<const uint32_t*>(&h1);
        dst16_2[i] = u;
      }
    }
  } else {
    for (int i = tid; i < H; i += blockDim.x) {
      const float y = src[i] * inv * (w ? w[i] : 1.0f);
      if (dst32) dst32[i] = y;
      if (dst16) dst16[i] = __half_as_ushort(__float2half(y));
    }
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
  if (H <= 0) return;
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  float* r_row = res + static_cast<size_t>(m) * H;
  const float* s_row = sub + static_cast<size_t>(m) * H;
  float* n32 = norm_f32 ? (norm_f32 + static_cast<size_t>(m) * H) : nullptr;
  uint16_t* n16 = norm_f16 ? (norm_f16 + static_cast<size_t>(m) * H) : nullptr;

  __shared__ float s_red[32];
  const int nwarps = blockDim.x >> 5;
  const bool vec4_ok = ((H & 3) == 0);
  const int H4 = H >> 2;
  // Wave 25 fast path: for H <= 8192 and 256 threads (e.g. Glimmer H=6656 -> 7 float4/thread),
  // keep sub/res values in 32 VGPRs across all 3 stages -> eliminates 2 full HBM read passes (bit-exact!).
  if (vec4_ok && blockDim.x == 256 && H4 <= 2048) {
    float4 reg[8];
    const float4* s4 = reinterpret_cast<const float4*>(s_row);
    float ss1 = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int i = tid + k * 256;
      if (i < H4) {
        const float4 v = s4[i];
        reg[k] = v;
        ss1 = fmaf(v.x, v.x, ss1);
        ss1 = fmaf(v.y, v.y, ss1);
        ss1 = fmaf(v.z, v.z, ss1);
        ss1 = fmaf(v.w, v.w, ss1);
      }
    }
    ss1 = warp_sum32(ss1);
    if ((tid & 31) == 0) s_red[tid >> 5] = ss1;
    __syncthreads();
    float tot1 = (tid < nwarps) ? s_red[tid] : 0.0f;
    if (tid < 32) tot1 = warp_sum32(tot1);
    if (tid == 0) {
      const float ms = tot1 / static_cast<float>(H) + eps_post;
      const float r = (isfinite(ms) && ms > 0.0f) ? rsqrtf(fmaxf(ms, 1.0e-12f)) : 0.0f;
      s_red[0] = isfinite(r) ? r : 0.0f;
    }
    __syncthreads();
    const float inv1 = s_red[0];
    __syncthreads();

    float4* r4 = reinterpret_cast<float4*>(r_row);
    const float4* wp4 = w_post ? reinterpret_cast<const float4*>(w_post) : nullptr;
    float ss2 = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int i = tid + k * 256;
      if (i < H4) {
        const float4 rv = r4[i];
        const float4 sv = reg[k];
        const float4 wp = wp4 ? wp4[i] : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        const float4 nr = make_float4(
            fmaf(sv.x * inv1, wp.x, rv.x),
            fmaf(sv.y * inv1, wp.y, rv.y),
            fmaf(sv.z * inv1, wp.z, rv.z),
            fmaf(sv.w * inv1, wp.w, rv.w));
        r4[i] = nr;
        reg[k] = nr;
        ss2 = fmaf(nr.x, nr.x, ss2);
        ss2 = fmaf(nr.y, nr.y, ss2);
        ss2 = fmaf(nr.z, nr.z, ss2);
        ss2 = fmaf(nr.w, nr.w, ss2);
      }
    }
    ss2 = warp_sum32(ss2);
    if ((tid & 31) == 0) s_red[tid >> 5] = ss2;
    __syncthreads();
    float tot2 = (tid < nwarps) ? s_red[tid] : 0.0f;
    if (tid < 32) tot2 = warp_sum32(tot2);
    if (tid == 0) {
      const float ms = tot2 / static_cast<float>(H) + eps_next;
      const float r = (isfinite(ms) && ms > 0.0f) ? rsqrtf(fmaxf(ms, 1.0e-12f)) : 0.0f;
      s_red[0] = isfinite(r) ? r : 0.0f;
    }
    __syncthreads();
    const float inv2 = s_red[0];

    const float4* wn4 = w_next ? reinterpret_cast<const float4*>(w_next) : nullptr;
    float4* n32_4 = n32 ? reinterpret_cast<float4*>(n32) : nullptr;
    uint2* n16_2 = n16 ? reinterpret_cast<uint2*>(n16) : nullptr;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int i = tid + k * 256;
      if (i < H4) {
        const float4 rv = reg[k];
        const float4 wn = wn4 ? wn4[i] : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        const float4 y = make_float4(rv.x * inv2 * wn.x, rv.y * inv2 * wn.y,
                                     rv.z * inv2 * wn.z, rv.w * inv2 * wn.w);
        if (n32_4) n32_4[i] = y;
        if (n16_2) {
          const __half2 h0 = __floats2half2_rn(y.x, y.y);
          const __half2 h1 = __floats2half2_rn(y.z, y.w);
          uint2 u;
          u.x = *reinterpret_cast<const uint32_t*>(&h0);
          u.y = *reinterpret_cast<const uint32_t*>(&h1);
          n16_2[i] = u;
        }
      }
    }
    return;
  }

  float ss1 = 0.0f;
  if (vec4_ok) {
    const float4* s4 = reinterpret_cast<const float4*>(s_row);
    for (int i = tid; i < H4; i += blockDim.x) {
      const float4 v = s4[i];
      ss1 = fmaf(v.x, v.x, ss1);
      ss1 = fmaf(v.y, v.y, ss1);
      ss1 = fmaf(v.z, v.z, ss1);
      ss1 = fmaf(v.w, v.w, ss1);
    }
  } else {
    for (int i = tid; i < H; i += blockDim.x) {
      const float v = s_row[i];
      ss1 = fmaf(v, v, ss1);
    }
  }
  ss1 = warp_sum32(ss1);
  if ((tid & 31) == 0) s_red[tid >> 5] = ss1;
  __syncthreads();
  float tot1 = (tid < nwarps) ? s_red[tid] : 0.0f;
  if (tid < 32) tot1 = warp_sum32(tot1);
  if (tid == 0) {
    const float ms = tot1 / static_cast<float>(H) + eps_post;
    const float r = (isfinite(ms) && ms > 0.0f) ? rsqrtf(fmaxf(ms, 1.0e-12f)) : 0.0f;
    s_red[0] = isfinite(r) ? r : 0.0f;
  }
  __syncthreads();
  const float inv1 = s_red[0];
  __syncthreads();  // S11P42: guard WAR race before warp 0 overwrites s_red[0]

  float ss2 = 0.0f;
  if (vec4_ok) {
    const int H4 = H >> 2;
    float4* r4 = reinterpret_cast<float4*>(r_row);
    const float4* s4 = reinterpret_cast<const float4*>(s_row);
    const float4* wp4 = w_post ? reinterpret_cast<const float4*>(w_post) : nullptr;
    for (int i = tid; i < H4; i += blockDim.x) {
      const float4 rv = r4[i];
      const float4 sv = s4[i];
      const float4 wp = wp4 ? wp4[i] : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
      const float4 nr = make_float4(
          fmaf(sv.x * inv1, wp.x, rv.x),
          fmaf(sv.y * inv1, wp.y, rv.y),
          fmaf(sv.z * inv1, wp.z, rv.z),
          fmaf(sv.w * inv1, wp.w, rv.w));
      r4[i] = nr;
      ss2 = fmaf(nr.x, nr.x, ss2);
      ss2 = fmaf(nr.y, nr.y, ss2);
      ss2 = fmaf(nr.z, nr.z, ss2);
      ss2 = fmaf(nr.w, nr.w, ss2);
    }
  } else {
    for (int i = tid; i < H; i += blockDim.x) {
      const float nr = r_row[i] + s_row[i] * inv1 * (w_post ? w_post[i] : 1.0f);
      r_row[i] = nr;
      ss2 = fmaf(nr, nr, ss2);
    }
  }
  ss2 = warp_sum32(ss2);
  if ((tid & 31) == 0) s_red[tid >> 5] = ss2;
  __syncthreads();
  float tot2 = (tid < nwarps) ? s_red[tid] : 0.0f;
  if (tid < 32) tot2 = warp_sum32(tot2);
  if (tid == 0) {
    const float ms = tot2 / static_cast<float>(H) + eps_next;
    const float r = (isfinite(ms) && ms > 0.0f) ? rsqrtf(fmaxf(ms, 1.0e-12f)) : 0.0f;
    s_red[0] = isfinite(r) ? r : 0.0f;
  }
  __syncthreads();
  const float inv2 = s_red[0];

  if (vec4_ok) {
    const int H4 = H >> 2;
    const float4* r4 = reinterpret_cast<const float4*>(r_row);
    const float4* wn4 = w_next ? reinterpret_cast<const float4*>(w_next) : nullptr;
    float4* n32_4 = n32 ? reinterpret_cast<float4*>(n32) : nullptr;
    uint2* n16_2 = n16 ? reinterpret_cast<uint2*>(n16) : nullptr;
    for (int i = tid; i < H4; i += blockDim.x) {
      const float4 rv = r4[i];
      const float4 wn = wn4 ? wn4[i] : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
      const float4 y = make_float4(rv.x * inv2 * wn.x, rv.y * inv2 * wn.y,
                                   rv.z * inv2 * wn.z, rv.w * inv2 * wn.w);
      if (n32_4) n32_4[i] = y;
      if (n16_2) {
        const __half2 h0 = __floats2half2_rn(y.x, y.y);
        const __half2 h1 = __floats2half2_rn(y.z, y.w);
        uint2 u;
        u.x = *reinterpret_cast<const uint32_t*>(&h0);
        u.y = *reinterpret_cast<const uint32_t*>(&h1);
        n16_2[i] = u;
      }
    }
  } else {
    for (int i = tid; i < H; i += blockDim.x) {
      const float y = r_row[i] * inv2 * (w_next ? w_next[i] : 1.0f);
      if (n32) n32[i] = y;
      if (n16) n16[i] = __half_as_ushort(__float2half(y));
    }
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
  __syncthreads();  // S11P42: guard WAR race before warp 0 overwrites s_red[0]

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
  if (tid == 0) {
    const float ms = tot2 / static_cast<float>(H) + eps_next;
    const float r = (isfinite(ms) && ms > 0.0f) ? rsqrtf(fmaxf(ms, 1.0e-12f)) : 0.0f;
    s_red[0] = isfinite(r) ? r : 0.0f;
  }
  __syncthreads();
  const float inv2 = s_red[0];

  const int nb32 = H >> 5;
  for (int blk = warp; blk < nb32; blk += nwarps) {
    const int idx = blk * 32 + lane;
    const float y = r_row[idx] * inv2 * (w_next ? w_next[idx] : 1.0f);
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

// Wave s11p45: Vectorized float4 RMSNorm -> optional F32/F16 + packed symmetric int8
// Inspired by ROCm/aiter rmsnorm_quant_kernels.cu & sglang PR #59887. Opt-in via STRATA_GLIMMER_NORM_I8_VEC4=1.
__global__ void rmsnorm_batched_f16_i8_vec4_kernel(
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
  const float4* src4 = reinterpret_cast<const float4*>(src);
  float* dst32 = out_f32 ? (out_f32 + static_cast<size_t>(m) * H) : nullptr;
  uint16_t* dst16 = out_f16 ? (out_f16 + static_cast<size_t>(m) * H) : nullptr;
  int8_t* dst_q8 = out_q8 + static_cast<size_t>(m) * H;

  const int H4 = H >> 2;
  float ss = 0.0f;
  for (int i = tid; i < H4; i += blockDim.x) {
    const float4 v = src4[i];
    ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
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
    float yf = y;
    if (dst16) {
      const __half yh = __float2half(y);
      dst16[idx] = __half_as_ushort(yh);
      yf = __half2float(yh);
    }
    const float amax = warp_max32(fabsf(yf));
    const float d = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(yf * id);
    q = q < -127 ? -127 : (q > 127 ? 127 : q);
    dst_q8[idx] = static_cast<int8_t>(q);
    if (lane == 0) out_scale[static_cast<size_t>(blk) * M + m] = d;
  }
}

__global__ void __launch_bounds__(1024, 1)
post_norm_res_next_norm_batched_f16_i8_vec4_1024_kernel(
    float* __restrict__ res,
    const float* __restrict__ sub,
    const float* __restrict__ w_post,
    const float* __restrict__ w_next,
    float* __restrict__ norm_f32,
    uint16_t* __restrict__ norm_f16,
    int8_t* __restrict__ norm_q8,
    float* __restrict__ norm_scale,
    int M, int H, float eps_post, float eps_next) {
  if (H <= 0 || H > 8160) return;
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  float* r_row = res + static_cast<size_t>(m) * H;
  const float* s_row = sub + static_cast<size_t>(m) * H;
  float4* r4 = reinterpret_cast<float4*>(r_row);
  const float4* s4 = reinterpret_cast<const float4*>(s_row);
  const float4* wp4 = w_post ? reinterpret_cast<const float4*>(w_post) : nullptr;
  float* n32 = norm_f32 ? (norm_f32 + static_cast<size_t>(m) * H) : nullptr;
  uint16_t* n16 = norm_f16 ? (norm_f16 + static_cast<size_t>(m) * H) : nullptr;
  int8_t* nq8 = norm_q8 + static_cast<size_t>(m) * H;

  const int H4 = H >> 2;  // <= 2040 -> at most 2 float4 per thread for 1024 threads!
  __shared__ float s_red[32];
  alignas(16) __shared__ float s_nr[8160];
  float4* s_nr4 = reinterpret_cast<float4*>(s_nr);

  // Pass 1: Read sub once into registers (2 float4/thread max) and compute sum-of-squares.
  float4 sv0 = {0.f, 0.f, 0.f, 0.f};
  float4 sv1 = {0.f, 0.f, 0.f, 0.f};
  float ss1 = 0.0f;
  if (tid < H4) {
    sv0 = s4[tid];
    ss1 += sv0.x * sv0.x + sv0.y * sv0.y + sv0.z * sv0.z + sv0.w * sv0.w;
  }
  const int i1 = tid + 1024;
  if (i1 < H4) {
    sv1 = s4[i1];
    ss1 += sv1.x * sv1.x + sv1.y * sv1.y + sv1.z * sv1.z + sv1.w * sv1.w;
  }
  ss1 = warp_sum32(ss1);
  if (lane == 0) s_red[warp] = ss1;
  __syncthreads();
  float tot1 = (tid < 32) ? s_red[tid] : 0.0f;
  if (tid < 32) tot1 = warp_sum32(tot1);
  if (tid == 0) {
    const float ms = tot1 / static_cast<float>(H) + eps_post;
    const float r = (isfinite(ms) && ms > 0.0f) ? rsqrtf(fmaxf(ms, 1.0e-12f)) : 0.0f;
    s_red[0] = isfinite(r) ? r : 0.0f;
  }
  __syncthreads();
  const float inv1 = s_red[0];
  __syncthreads();

  // Pass 2: Read res once, apply post-norm residual using cached sv0/sv1, store to global & LDS s_nr.
  float ss2 = 0.0f;
  if (tid < H4) {
    const float4 rv = r4[tid];
    const float4 wv = wp4 ? wp4[tid] : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    const float4 nr = make_float4(
        rv.x + sv0.x * inv1 * wv.x, rv.y + sv0.y * inv1 * wv.y,
        rv.z + sv0.z * inv1 * wv.z, rv.w + sv0.w * inv1 * wv.w);
    r4[tid] = nr;
    s_nr4[tid] = nr;
    ss2 += nr.x * nr.x + nr.y * nr.y + nr.z * nr.z + nr.w * nr.w;
  }
  if (i1 < H4) {
    const float4 rv = r4[i1];
    const float4 wv = wp4 ? wp4[i1] : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    const float4 nr = make_float4(
        rv.x + sv1.x * inv1 * wv.x, rv.y + sv1.y * inv1 * wv.y,
        rv.z + sv1.z * inv1 * wv.z, rv.w + sv1.w * inv1 * wv.w);
    r4[i1] = nr;
    s_nr4[i1] = nr;
    ss2 += nr.x * nr.x + nr.y * nr.y + nr.z * nr.z + nr.w * nr.w;
  }
  ss2 = warp_sum32(ss2);
  if (lane == 0) s_red[warp] = ss2;
  __syncthreads();
  float tot2 = (tid < 32) ? s_red[tid] : 0.0f;
  if (tid < 32) tot2 = warp_sum32(tot2);
  if (tid == 0) {
    const float ms = tot2 / static_cast<float>(H) + eps_next;
    const float r = (isfinite(ms) && ms > 0.0f) ? rsqrtf(fmaxf(ms, 1.0e-12f)) : 0.0f;
    s_red[0] = isfinite(r) ? r : 0.0f;
  }
  __syncthreads();
  const float inv2 = s_red[0];

  // Pass 3: Read cached nr from LDS (0 global res reads!), quantize 32-elem blocks across 32 warps.
  const int nb32 = H >> 5;
  for (int blk = warp; blk < nb32; blk += 32) {
    const int idx = blk * 32 + lane;
    const float y = s_nr[idx] * inv2 * (w_next ? w_next[idx] : 1.0f);
    if (n32) n32[idx] = y;
    float yf = y;
    if (n16) {
      const __half yh = __float2half(y);
      n16[idx] = __half_as_ushort(yh);
      yf = __half2float(yh);
    }
    const float amax = warp_max32(fabsf(yf));
    const float d = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(yf * id);
    q = q < -127 ? -127 : (q > 127 ? 127 : q);
    nq8[idx] = static_cast<int8_t>(q);
    if (lane == 0) norm_scale[static_cast<size_t>(blk) * M + m] = d;
  }
}

// Keep the same reduction tree for K-quant consumers. Compiling out the
// packed epilogue removes the warp max, conversion and both output stores.
template <int SplitK, bool Pack>
__global__ void __launch_bounds__(1024, 1)
post_norm_res_next_norm_batched_f16_i8_splitk_kernel(
    float* __restrict__ res,
    const float* __restrict__ sub,
    const float* __restrict__ w_post,
    const float* __restrict__ w_next,
    float* __restrict__ norm_f32,
    uint16_t* __restrict__ norm_f16,
    int8_t* __restrict__ norm_q8,
    float* __restrict__ norm_scale,
    int M, int H, float eps_post, float eps_next) {
  if (H <= 0 || H > 8160) return;
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  float* r_row = res + static_cast<size_t>(m) * H;
  const float* s_row = sub + static_cast<size_t>(m) * H;
  float4* r4 = reinterpret_cast<float4*>(r_row);
  const float4* s4 = reinterpret_cast<const float4*>(s_row);
  const float4* wp4 = w_post ? reinterpret_cast<const float4*>(w_post) : nullptr;
  float* n32 = norm_f32 ? (norm_f32 + static_cast<size_t>(m) * H) : nullptr;
  uint16_t* n16 = norm_f16 ? (norm_f16 + static_cast<size_t>(m) * H) : nullptr;
  int8_t* nq8 = norm_q8 + static_cast<size_t>(m) * H;

  const int H4 = H >> 2;
  const size_t split_stride4 = (static_cast<size_t>(M) * static_cast<size_t>(H)) >> 2;
  __shared__ float s_red[32];
  alignas(16) __shared__ float s_nr[8160];
  float4* s_nr4 = reinterpret_cast<float4*>(s_nr);

  float4 sv0 = {0.f, 0.f, 0.f, 0.f};
  float4 sv1 = {0.f, 0.f, 0.f, 0.f};
  float ss1 = 0.0f;
  if (tid < H4) {
    sv0 = s4[tid];
#pragma unroll
    for (int sk = 1; sk < SplitK; ++sk) {
      const float4 a = s4[static_cast<size_t>(sk) * split_stride4 + tid];
      sv0.x += a.x; sv0.y += a.y; sv0.z += a.z; sv0.w += a.w;
    }
    ss1 += sv0.x * sv0.x + sv0.y * sv0.y + sv0.z * sv0.z + sv0.w * sv0.w;
  }
  const int i1 = tid + 1024;
  if (i1 < H4) {
    sv1 = s4[i1];
#pragma unroll
    for (int sk = 1; sk < SplitK; ++sk) {
      const float4 a = s4[static_cast<size_t>(sk) * split_stride4 + i1];
      sv1.x += a.x; sv1.y += a.y; sv1.z += a.z; sv1.w += a.w;
    }
    ss1 += sv1.x * sv1.x + sv1.y * sv1.y + sv1.z * sv1.z + sv1.w * sv1.w;
  }
  ss1 = warp_sum32(ss1);
  if (lane == 0) s_red[warp] = ss1;
  __syncthreads();
  float tot1 = (tid < 32) ? s_red[tid] : 0.0f;
  if (tid < 32) tot1 = warp_sum32(tot1);
  if (tid == 0) {
    const float ms = tot1 / static_cast<float>(H) + eps_post;
    const float r = (isfinite(ms) && ms > 0.0f) ? rsqrtf(fmaxf(ms, 1.0e-12f)) : 0.0f;
    s_red[0] = isfinite(r) ? r : 0.0f;
  }
  __syncthreads();
  const float inv1 = s_red[0];
  __syncthreads();

  float ss2 = 0.0f;
  if (tid < H4) {
    const float4 rv = r4[tid];
    const float4 wv = wp4 ? wp4[tid] : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    const float4 nr = make_float4(
        rv.x + sv0.x * inv1 * wv.x, rv.y + sv0.y * inv1 * wv.y,
        rv.z + sv0.z * inv1 * wv.z, rv.w + sv0.w * inv1 * wv.w);
    r4[tid] = nr;
    s_nr4[tid] = nr;
    ss2 += nr.x * nr.x + nr.y * nr.y + nr.z * nr.z + nr.w * nr.w;
  }
  if (i1 < H4) {
    const float4 rv = r4[i1];
    const float4 wv = wp4 ? wp4[i1] : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    const float4 nr = make_float4(
        rv.x + sv1.x * inv1 * wv.x, rv.y + sv1.y * inv1 * wv.y,
        rv.z + sv1.z * inv1 * wv.z, rv.w + sv1.w * inv1 * wv.w);
    r4[i1] = nr;
    s_nr4[i1] = nr;
    ss2 += nr.x * nr.x + nr.y * nr.y + nr.z * nr.z + nr.w * nr.w;
  }
  ss2 = warp_sum32(ss2);
  if (lane == 0) s_red[warp] = ss2;
  __syncthreads();
  float tot2 = (tid < 32) ? s_red[tid] : 0.0f;
  if (tid < 32) tot2 = warp_sum32(tot2);
  if (tid == 0) {
    const float ms = tot2 / static_cast<float>(H) + eps_next;
    const float r = (isfinite(ms) && ms > 0.0f) ? rsqrtf(fmaxf(ms, 1.0e-12f)) : 0.0f;
    s_red[0] = isfinite(r) ? r : 0.0f;
  }
  __syncthreads();
  const float inv2 = s_red[0];

  const int nb32 = H >> 5;
  for (int blk = warp; blk < nb32; blk += 32) {
    const int idx = blk * 32 + lane;
    const float y = s_nr[idx] * inv2 * (w_next ? w_next[idx] : 1.0f);
    if (n32) n32[idx] = y;
    float yf = y;
    if (n16) {
      const __half yh = __float2half(y);
      n16[idx] = __half_as_ushort(yh);
      yf = __half2float(yh);
    }
    if constexpr (!Pack) continue;
    const float amax = warp_max32(fabsf(yf));
    const float d = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(yf * id);
    q = q < -127 ? -127 : (q > 127 ? 127 : q);
    nq8[idx] = static_cast<int8_t>(q);
    if (lane == 0) norm_scale[static_cast<size_t>(blk) * M + m] = d;
  }
}

template __global__ void post_norm_res_next_norm_batched_f16_i8_splitk_kernel<2, true>(
    float*, const float*, const float*, const float*, float*, uint16_t*, int8_t*, float*,
    int, int, float, float);
template __global__ void post_norm_res_next_norm_batched_f16_i8_splitk_kernel<4, true>(
    float*, const float*, const float*, const float*, float*, uint16_t*, int8_t*, float*,
    int, int, float, float);
template __global__ void post_norm_res_next_norm_batched_f16_i8_splitk_kernel<1, false>(
    float*, const float*, const float*, const float*, float*, uint16_t*, int8_t*, float*,
    int, int, float, float);
template __global__ void post_norm_res_next_norm_batched_f16_i8_splitk_kernel<2, false>(
    float*, const float*, const float*, const float*, float*, uint16_t*, int8_t*, float*,
    int, int, float, float);
template __global__ void post_norm_res_next_norm_batched_f16_i8_splitk_kernel<4, false>(
    float*, const float*, const float*, const float*, float*, uint16_t*, int8_t*, float*,
    int, int, float, float);

// Heterogeneous 2-GPU (RX 7800 XT + RTX 3060) fused post-norm + next-norm kernel:
//   - Optional ext_sub_f32 / ext_sub_f16: adds RTX 3060 FFN partial sum from GttCoherent in registers.
//   - Optional mirror_q8 / mirror_scale: mirrors quantized next-layer FFN input to GttCoherent in-pass.
//   - Zero extra kernel launches, zero extra barriers, 0 B flat-scratch.
// PackLocal controls only the RX consumer. The RTX mirror still uses the
// original FP16 round trip, per-block quantization and coalesced writes.
template <int SplitK, bool PackLocal>
__global__ void __launch_bounds__(1024, 1)
post_norm_res_next_norm_batched_f16_i8_splitk_hetero_kernel(
    float* __restrict__ res,
    const float* __restrict__ sub,
    const float* __restrict__ ext_sub_f32,
    const uint16_t* __restrict__ ext_sub_f16,
    const float* __restrict__ w_post,
    const float* __restrict__ w_next,
    float* __restrict__ norm_f32,
    uint16_t* __restrict__ norm_f16,
    int8_t* __restrict__ norm_q8,
    float* __restrict__ norm_scale,
    int8_t* __restrict__ mirror_q8,
    float* __restrict__ mirror_scale,
    int M, int H, float eps_post, float eps_next) {
  if (H <= 0 || H > 7904 || (H & 31) != 0) return;
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const size_t row_off = static_cast<size_t>(m) * H;
  float* r_row = res + row_off;
  const float* s_row = sub + row_off;
  float4* r4 = reinterpret_cast<float4*>(r_row);
  const float4* s4 = reinterpret_cast<const float4*>(s_row);
  const float4* ext32_4 = ext_sub_f32 ? reinterpret_cast<const float4*>(ext_sub_f32 + row_off) : nullptr;
  const uint2*  ext16_2 = ext_sub_f16 ? reinterpret_cast<const uint2*>(ext_sub_f16 + row_off) : nullptr;
  const float4* wp4 = w_post ? reinterpret_cast<const float4*>(w_post) : nullptr;
  float* n32 = norm_f32 ? (norm_f32 + row_off) : nullptr;
  uint16_t* n16 = norm_f16 ? (norm_f16 + row_off) : nullptr;
  int8_t* nq8 = norm_q8 + row_off;
  int8_t* mq8 = mirror_q8 ? (mirror_q8 + row_off) : nullptr;

  const int H4 = H >> 2;
  const size_t split_stride4 = (static_cast<size_t>(M) * static_cast<size_t>(H)) >> 2;
  __shared__ float s_red[32];
  alignas(16) __shared__ float s_nr[8160];
  float4* s_nr4 = reinterpret_cast<float4*>(s_nr);

  auto add_ext = [&](float4& sv, int i4) {
    if (ext32_4) {
      const float4 e = ext32_4[i4];
      sv.x += e.x; sv.y += e.y; sv.z += e.z; sv.w += e.w;
    } else if (ext16_2) {
      const uint2 u = ext16_2[i4];
      const __half2 h0 = *reinterpret_cast<const __half2*>(&u.x);
      const __half2 h1 = *reinterpret_cast<const __half2*>(&u.y);
      sv.x += __half2float(__low2half(h0));
      sv.y += __half2float(__high2half(h0));
      sv.z += __half2float(__low2half(h1));
      sv.w += __half2float(__high2half(h1));
    }
  };

  float4 sv0 = {0.f, 0.f, 0.f, 0.f};
  float4 sv1 = {0.f, 0.f, 0.f, 0.f};
  float ss1 = 0.0f;
  if (tid < H4) {
    sv0 = s4[tid];
#pragma unroll
    for (int sk = 1; sk < SplitK; ++sk) {
      const float4 a = s4[static_cast<size_t>(sk) * split_stride4 + tid];
      sv0.x += a.x; sv0.y += a.y; sv0.z += a.z; sv0.w += a.w;
    }
    add_ext(sv0, tid);
    ss1 += sv0.x * sv0.x + sv0.y * sv0.y + sv0.z * sv0.z + sv0.w * sv0.w;
  }
  const int i1 = tid + 1024;
  if (i1 < H4) {
    sv1 = s4[i1];
#pragma unroll
    for (int sk = 1; sk < SplitK; ++sk) {
      const float4 a = s4[static_cast<size_t>(sk) * split_stride4 + i1];
      sv1.x += a.x; sv1.y += a.y; sv1.z += a.z; sv1.w += a.w;
    }
    add_ext(sv1, i1);
    ss1 += sv1.x * sv1.x + sv1.y * sv1.y + sv1.z * sv1.z + sv1.w * sv1.w;
  }
  ss1 = warp_sum32(ss1);
  if (lane == 0) s_red[warp] = ss1;
  __syncthreads();
  float tot1 = (tid < 32) ? s_red[tid] : 0.0f;
  if (tid < 32) tot1 = warp_sum32(tot1);
  if (tid == 0) {
    const float ms = tot1 / static_cast<float>(H) + eps_post;
    const float r = (isfinite(ms) && ms > 0.0f) ? rsqrtf(fmaxf(ms, 1.0e-12f)) : 0.0f;
    s_red[0] = isfinite(r) ? r : 0.0f;
  }
  __syncthreads();
  const float inv1 = s_red[0];
  __syncthreads();

  float ss2 = 0.0f;
  if (tid < H4) {
    const float4 rv = r4[tid];
    const float4 wv = wp4 ? wp4[tid] : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    const float4 nr = make_float4(
        rv.x + sv0.x * inv1 * wv.x, rv.y + sv0.y * inv1 * wv.y,
        rv.z + sv0.z * inv1 * wv.z, rv.w + sv0.w * inv1 * wv.w);
    r4[tid] = nr;
    s_nr4[tid] = nr;
    ss2 += nr.x * nr.x + nr.y * nr.y + nr.z * nr.z + nr.w * nr.w;
  }
  if (i1 < H4) {
    const float4 rv = r4[i1];
    const float4 wv = wp4 ? wp4[i1] : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    const float4 nr = make_float4(
        rv.x + sv1.x * inv1 * wv.x, rv.y + sv1.y * inv1 * wv.y,
        rv.z + sv1.z * inv1 * wv.z, rv.w + sv1.w * inv1 * wv.w);
    r4[i1] = nr;
    s_nr4[i1] = nr;
    ss2 += nr.x * nr.x + nr.y * nr.y + nr.z * nr.z + nr.w * nr.w;
  }
  ss2 = warp_sum32(ss2);
  if (lane == 0) s_red[warp] = ss2;
  __syncthreads();
  float tot2 = (tid < 32) ? s_red[tid] : 0.0f;
  if (tid < 32) tot2 = warp_sum32(tot2);
  if (tid == 0) {
    const float ms = tot2 / static_cast<float>(H) + eps_next;
    const float r = (isfinite(ms) && ms > 0.0f) ? rsqrtf(fmaxf(ms, 1.0e-12f)) : 0.0f;
    s_red[0] = isfinite(r) ? r : 0.0f;
  }
  __syncthreads();
  const float inv2 = s_red[0];

  const int nb32 = H >> 5;
  uint8_t my_q[8];
  int it_q = 0;
  for (int blk = warp; blk < nb32; blk += 32, ++it_q) {
    const int idx = blk * 32 + lane;
    const float y = s_nr[idx] * inv2 * (w_next ? w_next[idx] : 1.0f);
    if (n32) n32[idx] = y;
    float yf = y;
    if (n16) {
      const __half yh = __float2half(y);
      n16[idx] = __half_as_ushort(yh);
      yf = __half2float(yh);
    }
    if constexpr (!PackLocal) {
      if (!mq8 && !mirror_scale) continue;
    }
    const float amax = warp_max32(fabsf(yf));
    const float d = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(yf * id);
    q = q < -127 ? -127 : (q > 127 ? 127 : q);
    const int8_t q8 = static_cast<int8_t>(q);
    if constexpr (PackLocal) nq8[idx] = q8;
    if (mq8) my_q[it_q] = static_cast<uint8_t>(q8);
    if (lane == 0) {
      if constexpr (PackLocal) norm_scale[static_cast<size_t>(blk) * M + m] = d;
      if (mirror_scale) s_nr[H + blk] = d;
    }
  }
  // Zero-extra-LDS (32,768 B exact) coalesced 128 B/wave GTT PCIe write-combining bursts:
  //   - Reuse dead s_nr bytes [0..H) for s_q8 (strictly disjoint from scales at bytes [4H..4(H+nb32))).
  //   - Burst-write mirror_q8[m, 0..H-1] as uint32_t and mirror_scale[m, 0..nb32-1] row-major.
  if (mq8 || mirror_scale) {
    __syncthreads();
    if (mq8) {
      uint8_t* s_q8 = reinterpret_cast<uint8_t*>(s_nr);
      int it_w = 0;
      for (int blk = warp; blk < nb32; blk += 32, ++it_w) {
        s_q8[blk * 32 + lane] = my_q[it_w];
      }
      __syncthreads();
      const uint32_t* sq4 = reinterpret_cast<const uint32_t*>(s_q8);
      uint32_t* mq4 = reinterpret_cast<uint32_t*>(mq8);
      if (tid < H4) mq4[tid] = sq4[tid];
      if (i1 < H4)  mq4[i1]  = sq4[i1];
    }
    if (mirror_scale && tid < nb32) {
      mirror_scale[static_cast<size_t>(m) * nb32 + tid] = s_nr[H + tid];
    }
  }
}

template __global__ void post_norm_res_next_norm_batched_f16_i8_splitk_hetero_kernel<1, true>(
    float*, const float*, const float*, const uint16_t*, const float*, const float*,
    float*, uint16_t*, int8_t*, float*, int8_t*, float*, int, int, float, float);
template __global__ void post_norm_res_next_norm_batched_f16_i8_splitk_hetero_kernel<2, true>(
    float*, const float*, const float*, const uint16_t*, const float*, const float*,
    float*, uint16_t*, int8_t*, float*, int8_t*, float*, int, int, float, float);
template __global__ void post_norm_res_next_norm_batched_f16_i8_splitk_hetero_kernel<4, true>(
    float*, const float*, const float*, const uint16_t*, const float*, const float*,
    float*, uint16_t*, int8_t*, float*, int8_t*, float*, int, int, float, float);

template __global__ void post_norm_res_next_norm_batched_f16_i8_splitk_hetero_kernel<1, false>(
    float*, const float*, const float*, const uint16_t*, const float*, const float*,
    float*, uint16_t*, int8_t*, float*, int8_t*, float*, int, int, float, float);
template __global__ void post_norm_res_next_norm_batched_f16_i8_splitk_hetero_kernel<2, false>(
    float*, const float*, const float*, const uint16_t*, const float*, const float*,
    float*, uint16_t*, int8_t*, float*, int8_t*, float*, int, int, float, float);
template __global__ void post_norm_res_next_norm_batched_f16_i8_splitk_hetero_kernel<4, false>(
    float*, const float*, const float*, const uint16_t*, const float*, const float*,
    float*, uint16_t*, int8_t*, float*, int8_t*, float*, int, int, float, float);

// Heterogeneous 2-GPU Batched Prefill FP16 post-norm + next-norm (256 threads, 0 B scratch)
// Supports FP32 or FP16 RTX 3060 FFN partial reduction (ext_sub_f32 / ext_sub_f16)
// and coalesced INT8 + row-major [M, H/32] scale GTT mirror (mirror_q8 / mirror_scale)
// to cut PCIe Gen3 x4 H2D+D2H traffic in half during M=64..512 batched prefill.
__global__ void __launch_bounds__(256)
post_norm_res_next_norm_batched_f16_hetero_kernel(
    float* __restrict__ res,
    const float* __restrict__ sub,
    const float* __restrict__ ext_sub_f32,
    const uint16_t* __restrict__ ext_sub_f16,
    const float* __restrict__ w_post,
    const float* __restrict__ w_next,
    float* __restrict__ norm_f32,
    uint16_t* __restrict__ norm_f16,
    uint16_t* __restrict__ mirror_f16,
    int8_t* __restrict__ mirror_q8,
    float* __restrict__ mirror_scale,
    int H, float eps_post, float eps_next) {
  if (H <= 0 || (H & 31) != 0 || (H >> 2) > 2048) return;
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  const size_t row_off = static_cast<size_t>(m) * H;
  float* r_row = res + row_off;
  const float* s_row = sub + row_off;
  const float4* s4 = reinterpret_cast<const float4*>(s_row);
  const float4* ext32_4 = ext_sub_f32 ? reinterpret_cast<const float4*>(ext_sub_f32 + row_off) : nullptr;
  const uint2*  ext16_2 = ext_sub_f16 ? reinterpret_cast<const uint2*>(ext_sub_f16 + row_off) : nullptr;
  float4* n32_4 = norm_f32 ? reinterpret_cast<float4*>(norm_f32 + row_off) : nullptr;
  uint2*  n16_2 = norm_f16 ? reinterpret_cast<uint2*>(norm_f16 + row_off) : nullptr;
  uint2*  m16_2 = mirror_f16 ? reinterpret_cast<uint2*>(mirror_f16 + row_off) : nullptr;
  uint32_t* mq8_4 = mirror_q8 ? reinterpret_cast<uint32_t*>(mirror_q8 + row_off) : nullptr;
  const int nb32 = H >> 5;
  float* ms_row = mirror_scale ? (mirror_scale + static_cast<size_t>(m) * nb32) : nullptr;

  __shared__ float s_red[32];
  const int H4 = H >> 2;
  float4 reg[8];
  float ss1 = 0.0f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int i = tid + k * 256;
    if (i < H4) {
      float4 v = s4[i];
      if (ext32_4) {
        const float4 e = ext32_4[i];
        v.x += e.x; v.y += e.y; v.z += e.z; v.w += e.w;
      } else if (ext16_2) {
        const uint2 u = ext16_2[i];
        const __half2 h0 = *reinterpret_cast<const __half2*>(&u.x);
        const __half2 h1 = *reinterpret_cast<const __half2*>(&u.y);
        v.x += __half2float(__low2half(h0));
        v.y += __half2float(__high2half(h0));
        v.z += __half2float(__low2half(h1));
        v.w += __half2float(__high2half(h1));
      }
      reg[k] = v;
      ss1 = fmaf(v.x, v.x, ss1);
      ss1 = fmaf(v.y, v.y, ss1);
      ss1 = fmaf(v.z, v.z, ss1);
      ss1 = fmaf(v.w, v.w, ss1);
    }
  }
  ss1 = warp_sum32(ss1);
  if ((tid & 31) == 0) s_red[tid >> 5] = ss1;
  __syncthreads();
  float tot1 = (tid < 8) ? s_red[tid] : 0.0f;
  if (tid < 32) tot1 = warp_sum32(tot1);
  if (tid == 0) {
    const float ms = tot1 / static_cast<float>(H) + eps_post;
    const float r = (isfinite(ms) && ms > 0.0f) ? rsqrtf(fmaxf(ms, 1.0e-12f)) : 0.0f;
    s_red[0] = isfinite(r) ? r : 0.0f;
  }
  __syncthreads();
  const float inv1 = s_red[0];
  __syncthreads();

  float4* r4 = reinterpret_cast<float4*>(r_row);
  const float4* wp4 = w_post ? reinterpret_cast<const float4*>(w_post) : nullptr;
  float ss2 = 0.0f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int i = tid + k * 256;
    if (i < H4) {
      const float4 rv = r4[i];
      const float4 sv = reg[k];
      const float4 wp = wp4 ? wp4[i] : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
      const float4 nr = make_float4(
          fmaf(sv.x * inv1, wp.x, rv.x),
          fmaf(sv.y * inv1, wp.y, rv.y),
          fmaf(sv.z * inv1, wp.z, rv.z),
          fmaf(sv.w * inv1, wp.w, rv.w));
      r4[i] = nr;
      reg[k] = nr;
      ss2 = fmaf(nr.x, nr.x, ss2);
      ss2 = fmaf(nr.y, nr.y, ss2);
      ss2 = fmaf(nr.z, nr.z, ss2);
      ss2 = fmaf(nr.w, nr.w, ss2);
    }
  }
  ss2 = warp_sum32(ss2);
  if ((tid & 31) == 0) s_red[tid >> 5] = ss2;
  __syncthreads();
  float tot2 = (tid < 8) ? s_red[tid] : 0.0f;
  if (tid < 32) tot2 = warp_sum32(tot2);
  if (tid == 0) {
    const float ms = tot2 / static_cast<float>(H) + eps_next;
    const float r = (isfinite(ms) && ms > 0.0f) ? rsqrtf(fmaxf(ms, 1.0e-12f)) : 0.0f;
    s_red[0] = isfinite(r) ? r : 0.0f;
  }
  __syncthreads();
  const float inv2 = s_red[0];

  const float4* wn4 = w_next ? reinterpret_cast<const float4*>(w_next) : nullptr;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int i = tid + k * 256;
    if (i < H4) {
      const float4 rv = reg[k];
      const float4 wn = wn4 ? wn4[i] : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
      const float4 y = make_float4(rv.x * inv2 * wn.x, rv.y * inv2 * wn.y,
                                   rv.z * inv2 * wn.z, rv.w * inv2 * wn.w);
      if (n32_4) n32_4[i] = y;
      if (n16_2 || m16_2 || mq8_4) {
        const __half2 h0 = __floats2half2_rn(y.x, y.y);
        const __half2 h1 = __floats2half2_rn(y.z, y.w);
        if (n16_2 || m16_2) {
          uint2 u;
          u.x = *reinterpret_cast<const uint32_t*>(&h0);
          u.y = *reinterpret_cast<const uint32_t*>(&h1);
          if (n16_2) n16_2[i] = u;
          if (m16_2) m16_2[i] = u;
        }
        if (mq8_4) {
          const float fx = __half2float(__low2half(h0));
          const float fy = __half2float(__high2half(h0));
          const float fz = __half2float(__low2half(h1));
          const float fw = __half2float(__high2half(h1));
          float amax = fmaxf(fmaxf(fabsf(fx), fabsf(fy)), fmaxf(fabsf(fz), fabsf(fw)));
          amax = fmaxf(amax, __shfl_xor(amax, 4, 8));
          amax = fmaxf(amax, __shfl_xor(amax, 2, 8));
          amax = fmaxf(amax, __shfl_xor(amax, 1, 8));
          const float d  = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
          const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
          auto qclamp = [&](float v) -> uint32_t {
            int q = __float2int_rn(v * id);
            q = q < -127 ? -127 : (q > 127 ? 127 : q);
            return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q)));
          };
          mq8_4[i] = qclamp(fx) | (qclamp(fy) << 8) | (qclamp(fz) << 16) | (qclamp(fw) << 24);
          if ((tid & 7) == 0 && ms_row) {
            ms_row[i >> 3] = d;
          }
        }
      }
    }
  }
}

__global__ void post_norm_res_next_norm_batched_f16_i8_vec4_kernel(
    float* __restrict__ res,
    const float* __restrict__ sub,
    const float* __restrict__ w_post,
    const float* __restrict__ w_next,
    float* __restrict__ norm_f32,
    uint16_t* __restrict__ norm_f16,
    int8_t* __restrict__ norm_q8,
    float* __restrict__ norm_scale,
    int M, int H, float eps_post, float eps_next) {
  if (H <= 0) return;
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int nwarps = blockDim.x >> 5;
  float* r_row = res + static_cast<size_t>(m) * H;
  const float* s_row = sub + static_cast<size_t>(m) * H;
  float4* r4 = reinterpret_cast<float4*>(r_row);
  const float4* s4 = reinterpret_cast<const float4*>(s_row);
  const float4* wp4 = w_post ? reinterpret_cast<const float4*>(w_post) : nullptr;
  float* n32 = norm_f32 ? (norm_f32 + static_cast<size_t>(m) * H) : nullptr;
  uint16_t* n16 = norm_f16 ? (norm_f16 + static_cast<size_t>(m) * H) : nullptr;
  int8_t* nq8 = norm_q8 + static_cast<size_t>(m) * H;

  const int H4 = H >> 2;
  __shared__ float s_red[32];
  float ss1 = 0.0f;
  for (int i = tid; i < H4; i += blockDim.x) {
    const float4 v = s4[i];
    ss1 += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
  }
  ss1 = warp_sum32(ss1);
  if (lane == 0) s_red[warp] = ss1;
  __syncthreads();
  float tot1 = (tid < nwarps) ? s_red[tid] : 0.0f;
  if (tid < 32) tot1 = warp_sum32(tot1);
  if (tid == 0) {
    const float ms = tot1 / static_cast<float>(H) + eps_post;
    const float r = (isfinite(ms) && ms > 0.0f) ? rsqrtf(fmaxf(ms, 1.0e-12f)) : 0.0f;
    s_red[0] = isfinite(r) ? r : 0.0f;
  }
  __syncthreads();
  const float inv1 = s_red[0];
  __syncthreads();

  float ss2 = 0.0f;
  for (int i = tid; i < H4; i += blockDim.x) {
    const float4 rv = r4[i];
    const float4 sv = s4[i];
    const float4 wv = wp4 ? wp4[i] : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    float4 nr;
    nr.x = rv.x + sv.x * inv1 * wv.x;
    nr.y = rv.y + sv.y * inv1 * wv.y;
    nr.z = rv.z + sv.z * inv1 * wv.z;
    nr.w = rv.w + sv.w * inv1 * wv.w;
    r4[i] = nr;
    ss2 += nr.x * nr.x + nr.y * nr.y + nr.z * nr.z + nr.w * nr.w;
  }
  ss2 = warp_sum32(ss2);
  if (lane == 0) s_red[warp] = ss2;
  __syncthreads();
  float tot2 = (tid < nwarps) ? s_red[tid] : 0.0f;
  if (tid < 32) tot2 = warp_sum32(tot2);
  if (tid == 0) {
    const float ms = tot2 / static_cast<float>(H) + eps_next;
    const float r = (isfinite(ms) && ms > 0.0f) ? rsqrtf(fmaxf(ms, 1.0e-12f)) : 0.0f;
    s_red[0] = isfinite(r) ? r : 0.0f;
  }
  __syncthreads();
  const float inv2 = s_red[0];

  const int nb32 = H >> 5;
  for (int blk = warp; blk < nb32; blk += nwarps) {
    const int idx = blk * 32 + lane;
    const float y = r_row[idx] * inv2 * (w_next ? w_next[idx] : 1.0f);
    if (n32) n32[idx] = y;
    float yf = y;
    if (n16) {
      const __half yh = __float2half(y);
      n16[idx] = __half_as_ushort(yh);
      yf = __half2float(yh);
    }
    const float amax = warp_max32(fabsf(yf));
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
  if (H <= 0) return;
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
  if (tid == 0) {
    const float ms = tot / static_cast<float>(H) + eps_post;
    const float r = (isfinite(ms) && ms > 0.0f) ? rsqrtf(fmaxf(ms, 1.0e-12f)) : 0.0f;
    s_red[0] = isfinite(r) ? r : 0.0f;
  }
  __syncthreads();
  const float inv = s_red[0];
  for (int i = tid; i < H; i += blockDim.x) {
    r_row[i] += s_row[i] * inv * (w_post ? w_post[i] : 1.0f);
  }
}

// ============================================================================
// 8. Batched QK-Norm + RoPE (Interleaved or NeoX) + Optional KV Store
//    Grid: (n_q_heads + n_kv_heads, M), Block: 64 threads (1 thread per pair!)
// ============================================================================
// S11P43 Track 1: Strictly deterministic left-associated 4-way FP32 split-K reduce
__device__ __forceinline__ float reduce4_det_f32(
    const float* __restrict__ part, size_t elem_off, size_t stride) {
  const float p0 = part[elem_off];
  const float p1 = part[elem_off + stride];
  const float p2 = part[elem_off + 2ULL * stride];
  const float p3 = part[elem_off + 3ULL * stride];
  return ((p0 + p1) + p2) + p3;
}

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
    float neg_log2_theta_div64,
    float eps,
    const int32_t* __restrict__ d_pos_ptr,
    const float* __restrict__ k_part,
    const float* __restrict__ v_part,
    int part_stride) {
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

  const size_t kv_elem_base = (static_cast<size_t>(m) * static_cast<size_t>(n_kv_heads) + static_cast<size_t>(hd)) * 128ULL;
  const size_t ps = static_cast<size_t>(part_stride);
  const bool use_k_part = (!is_q && k_part != nullptr && part_stride > 0);
  float x0 = use_k_part ? reduce4_det_f32(k_part, kv_elem_base + static_cast<size_t>(i0), ps) : vec[i0];
  float x1 = use_k_part ? reduce4_det_f32(k_part, kv_elem_base + static_cast<size_t>(i1), ps) : vec[i1];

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
    const float freq = exp2f(neg_log2_theta_div64 * static_cast<float>(pair));
    const float ang = static_cast<float>(pos) * freq;
    float s, c;
    sincosf(ang, &s, &c);
    const float r0 = x0 * c - x1 * s;
    const float r1 = x0 * s + x1 * c;
    x0 = r0;
    x1 = r1;
  }

  if (is_q || k_cache == nullptr) {
    vec[i0] = x0;
    vec[i1] = x1;
  }

  if (!is_q && k_cache != nullptr && v_cache != nullptr) {
    const int slot = pos % kv_cap;
    const size_t base = (static_cast<size_t>(slot) * n_kv_heads + hd) * 128ULL;
    k_cache[base + i0] = __half_as_ushort(__float2half(x0));
    k_cache[base + i1] = __half_as_ushort(__float2half(x1));
    const bool use_v_part = (v_part != nullptr && part_stride > 0);
    const float v0 = use_v_part ? reduce4_det_f32(v_part, kv_elem_base + static_cast<size_t>(i0), ps)
                                : V[kv_elem_base + static_cast<size_t>(i0)];
    const float v1 = use_v_part ? reduce4_det_f32(v_part, kv_elem_base + static_cast<size_t>(i1), ps)
                                : V[kv_elem_base + static_cast<size_t>(i1)];
    v_cache[base + i0] = __half_as_ushort(__float2half(v0));
    v_cache[base + i1] = __half_as_ushort(__float2half(v1));
  }
}

// ============================================================================
// 9. Batched Causal GQA-16 Attention + Sigmoid Gate (Target M=1..512)
//    Grid: (32, M), Block: 32 threads (1 Wave32 per (head, token), 4 dims/lane)
// ============================================================================
// Four channels per lane, shared by target verification and draft GQA.
// Each wave uses the ordered recurrence over a disjoint prefix range.
template<int Heads, bool Draft, bool CanSplit>
__device__ __forceinline__ void ordered_attention4(
    const uint16_t* keys, const uint16_t* values, int kvh, int lane,
    int start, int count, int capacity, float q0, float q1, float q2, float q3,
    float& m_max, float& l_sum, float& o0, float& o1, float& o2, float& o3,
    const uint16_t* tree_k = nullptr, const uint16_t* tree_v = nullptr,
    unsigned active = 0, int tree_base = 0) {
  auto read = [&](const uint16_t* cache, int slot) {
    const size_t offset = (static_cast<size_t>(slot) * Heads + kvh) * 128 + lane * 4;
    return *reinterpret_cast<const uint2*>(cache + offset);
  };
  auto score = [&](uint2 k4) {
    const __half2 kh0 = *reinterpret_cast<const __half2*>(&k4.x);
    const __half2 kh1 = *reinterpret_cast<const __half2*>(&k4.y);
    float dot = q0 * __half2float(__low2half(kh0)) + q1 * __half2float(__high2half(kh0)) +
                q2 * __half2float(__low2half(kh1)) + q3 * __half2float(__high2half(kh1));
    return warp_sum32(dot);
  };
  auto update = [&](float dot, uint2 v4) {
    if (!isfinite(dot)) return;
    const float new_max = fmaxf(m_max, dot);
    // One of exp2(old - max) and exp2(dot - max) is always one.
    const float gap = -fabsf(dot - m_max);
    const float weight = gap > -126.0f ? exp2f(gap) : 0.0f;
    const float alpha = dot > m_max ? weight : 1.0f;
    const float p = dot > m_max ? 1.0f : weight;
    l_sum = l_sum * alpha + p;
    o0 *= alpha; o1 *= alpha; o2 *= alpha; o3 *= alpha;
    m_max = new_max;

    if constexpr (Draft) {
      if (!(p > 0.0f)) return;
    }
    const __half2 vh0 = *reinterpret_cast<const __half2*>(&v4.x);
    const __half2 vh1 = *reinterpret_cast<const __half2*>(&v4.y);
    o0 = fmaf(p, __half2float(__low2half(vh0)), o0);
    o1 = fmaf(p, __half2float(__high2half(vh0)), o1);
    o2 = fmaf(p, __half2float(__low2half(vh1)), o2);
    o3 = fmaf(p, __half2float(__high2half(vh1)), o3);
  };
  const int suffix = Draft ? 0 : __builtin_popcount(active);
  const bool split = CanSplit && count + suffix >= verify_w2::kSplitMinKeys;
  const int wave = CanSplit ? threadIdx.x >> 5 : 0;
  if (!split && wave) return;
  const int waves = split ? verify_w2::kAttentionWaves : 1;
  const auto part = verify_w2::attention_prefix_partition(count, suffix, wave, waves);
  verify_w2::ordered_kv_prefix<8, uint2>(start + part.begin, part.count, capacity,
      [&](int slot) { return score(read(keys, slot)); },
      [&](int slot) { return read(values, slot); }, update);
  if (wave != waves - 1) active = 0;
  while (active) {
    const int node = tree_base + __ffs(active) - 1;
    active &= active - 1;
    update(score(read(tree_k, node)), read(tree_v, node));
  }
  if (split) {
    float out[4] = {o0, o1, o2, o3};
    if (!verify_w2::merge_attention(m_max, l_sum, out)) return;
    o0 = out[0]; o1 = out[1]; o2 = out[2]; o3 = out[3];
  }
}

template<bool Tree, bool CanSplit = false>
__device__ __forceinline__ void verify_gated_attention(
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
    const int32_t* __restrict__ d_pos_ptr,
    int8_t* __restrict__ out_q8,
    float* __restrict__ out_q8_scale,
    const uint16_t* tree_k, const uint16_t* tree_v,
    const int32_t* depth, const uint16_t* masks, int tree_base, int nodes) {
  const int qh = blockIdx.x;  // 0..31
  const int m = blockIdx.y;   // 0..M-1
  const int lane = threadIdx.x & 31;  // 0..31
  const int kvh = qh >> 4;    // 32Q / 2KV = 16:1
  int base = d_pos_ptr ? *d_pos_ptr : start_pos;
  if constexpr (Tree) {
    if (base < 0 || kv_cap <= 0) base = 0;
    else if (!is_swa && base > kv_cap) base = kv_cap;
  }
  const int pos = base + (Tree ? depth[m] : m);
  const int k_start = (is_swa && pos >= swa_window) ? (pos - swa_window + 1) : 0;

  const size_t q_off = (static_cast<size_t>(m) * 32 + qh) * 128ULL + lane * 4;
  float q0 = Q[q_off + 0], q1 = Q[q_off + 1], q2 = Q[q_off + 2], q3 = Q[q_off + 3];
  const float scale = 0.08838834764831845f * strata::gfx1101::ext_wave5::kRcpLn2;  // (1 / sqrt(128)) * log2(e)
  q0 *= scale; q1 *= scale; q2 *= scale; q3 *= scale;

  float m_max = -1e30f;
  float l_sum = 0.0f;
  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
  unsigned active = 0;
  if constexpr (Tree) active = masks[m] & ((1u << nodes) - 1u);
  ordered_attention4<2, false, CanSplit>(k_cache, v_cache, kvh, lane, k_start,
      (Tree ? base : pos + 1) - k_start, is_swa ? kv_cap : 0,
      q0, q1, q2, q3, m_max, l_sum, o0, o1, o2, o3, tree_k, tree_v, active, tree_base);
  if (CanSplit && threadIdx.x >= 32) return;

  const float inv_l = (l_sum > 0.0f && isfinite(l_sum)) ? (1.0f / l_sum) : 0.0f;
  const float vals[4] = {o0 * inv_l, o1 * inv_l, o2 * inv_l, o3 * inv_l};
  float y_vec[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float g = Gate[q_off + j];
    const float sig = 1.0f / (1.0f + exp2f(-g * kLog2E));
    const float y = vals[j] * sig;
    y_vec[j] = y;
    if (out_f32) out_f32[q_off + j] = y;
    if (out_f16) out_f16[q_off + j] = __half_as_ushort(__float2half(y));
  }
  if (out_q8 && out_q8_scale) {
    store_head128_q8_i8_packed_w32(y_vec, qh, m, static_cast<int>(gridDim.y), lane, q_off, out_q8, out_q8_scale);
  }
}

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
    const int32_t* __restrict__ d_pos_ptr,
    int8_t* __restrict__ out_q8 = nullptr,
    float* __restrict__ out_q8_scale = nullptr) {
  verify_gated_attention<false>(Q, Gate, k_cache, v_cache, out_f32, out_f16,
      start_pos, is_swa, swa_window, kv_cap, d_pos_ptr, out_q8, out_q8_scale,
      nullptr, nullptr, nullptr, nullptr, 0, 0);
}

// ============================================================================
// 9a-SplitK. Shared-K/V GQA-4x Split-K=4 Causal SWA/FP16 Attention (Lean Thm 209)
//   Grid: (8, M, 4) = 512 CTAs at M=16 (2,048 waves across 60 CUs), 0 B extra VRAM
//   Uses disjoint d_logits_ (540,672 B <= 808,192 B) for part_o/part_m/part_l.
// ============================================================================
__global__ void __launch_bounds__(128, 4) gqa_attn_swa_shared_kv_gqa8x_splitk_kernel(
    const float* __restrict__ Q,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    uint16_t* __restrict__ part_o,   // [4][M][32][128] FP16
    float* __restrict__ part_m,      // [4][M][32] FP32
    float* __restrict__ part_l,      // [4][M][32] FP32
    int M,
    int start_pos,
    int is_swa,
    int swa_window,
    int kv_cap,
    const int32_t* __restrict__ d_pos_ptr) {
  __shared__ __align__(16) uint16_t s_K[32][128];
  __shared__ __align__(16) uint16_t s_V[32][128];

  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int cta_x = static_cast<int>(blockIdx.x);  // 0..7
  const int kvh = cta_x >> 2;
  const int qh = cta_x * 4 + wave;
  const int m = static_cast<int>(blockIdx.y);
  const int sk = static_cast<int>(blockIdx.z);     // 0..3
  const int pos = (d_pos_ptr ? *d_pos_ptr : start_pos) + m;
  const int k_start = (is_swa && pos >= swa_window) ? (pos - swa_window + 1) : 0;
  const int total_kv = pos - k_start + 1;

  const int chunk = (total_kv + 3) >> 2;
  const int t_beg = sk * chunk;
  const int t_end = (t_beg + chunk < total_kv) ? (t_beg + chunk) : total_kv;

  const float scale = 0.08838834764831845f * strata::gfx1101::ext_wave5::kRcpLn2;
  const size_t q_off = (static_cast<size_t>(m) * 32 + qh) * 128ULL + lane * 4;
  const float4 qv = *reinterpret_cast<const float4*>(Q + q_off);
  const float q0 = qv.x * scale, q1 = qv.y * scale, q2 = qv.z * scale, q3 = qv.w * scale;

  float m_max = -1e30f, l_sum = 0.0f;
  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

  for (int tile_base = t_beg; tile_base < t_end; tile_base += 32) {
    const int tile_len = (t_end - tile_base < 32) ? (t_end - tile_base) : 32;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int idx = tid + it * 128;
      const int r = idx >> 4;
      const int c8 = (idx & 15) << 3;
      if (r < tile_len) {
        const int kp = k_start + tile_base + r;
        const int slot = is_swa ? ((kv_cap > 0) ? (kp % kv_cap) : 0) : kp;
        const size_t kv_off = (static_cast<size_t>(slot) * 2 + kvh) * 128ULL + c8;
        *reinterpret_cast<uint4*>(&s_K[r][c8]) = *reinterpret_cast<const uint4*>(k_cache + kv_off);
        *reinterpret_cast<uint4*>(&s_V[r][c8]) = *reinterpret_cast<const uint4*>(v_cache + kv_off);
      }
    }
    __syncthreads();

    for (int t0 = 0; t0 < tile_len; t0 += 8) {
      const int n8 = (tile_len - t0 < 8) ? (tile_len - t0) : 8;
      float sc[8];
      float sub_max = m_max;
      for (int j = 0; j < n8; ++j) {
        const uint2 k4 = *reinterpret_cast<const uint2*>(&s_K[t0 + j][lane * 4]);
        const __half2 kh0 = *reinterpret_cast<const __half2*>(&k4.x);
        const __half2 kh1 = *reinterpret_cast<const __half2*>(&k4.y);
        float dot = warp_sum32(
            q0 * __half2float(__low2half(kh0)) + q1 * __half2float(__high2half(kh0)) +
            q2 * __half2float(__low2half(kh1)) + q3 * __half2float(__high2half(kh1)));
        sc[j] = isfinite(dot) ? dot : -1e30f;
        if (sc[j] > sub_max) sub_max = sc[j];
      }
      const float d_old = m_max - sub_max;
      const float alpha = (isfinite(d_old) && d_old > -126.0f) ? exp2f(d_old) : 0.0f;
      l_sum *= alpha;
      o0 *= alpha; o1 *= alpha; o2 *= alpha; o3 *= alpha;
      m_max = sub_max;
      for (int j = 0; j < n8; ++j) {
        const float d_cur = sc[j] - m_max;
        const float p = (isfinite(d_cur) && d_cur > -126.0f) ? exp2f(d_cur) : 0.0f;
        l_sum += p;
        const uint2 v4 = *reinterpret_cast<const uint2*>(&s_V[t0 + j][lane * 4]);
        const __half2 vh0 = *reinterpret_cast<const __half2*>(&v4.x);
        const __half2 vh1 = *reinterpret_cast<const __half2*>(&v4.y);
        o0 = fmaf(p, __half2float(__low2half(vh0)), o0);
        o1 = fmaf(p, __half2float(__high2half(vh0)), o1);
        o2 = fmaf(p, __half2float(__low2half(vh1)), o2);
        o3 = fmaf(p, __half2float(__high2half(vh1)), o3);
      }
    }
    __syncthreads();
  }

  const size_t head_idx = (static_cast<size_t>(sk) * static_cast<size_t>(M) + static_cast<size_t>(m)) * 32ULL + static_cast<size_t>(qh);
  const float inv_l = (l_sum > 0.0f && isfinite(l_sum)) ? (1.0f / l_sum) : 0.0f;
  uint16_t* dst_o = part_o + head_idx * 128ULL + lane * 4;
  dst_o[0] = __half_as_ushort(__float2half(o0 * inv_l));
  dst_o[1] = __half_as_ushort(__float2half(o1 * inv_l));
  dst_o[2] = __half_as_ushort(__float2half(o2 * inv_l));
  dst_o[3] = __half_as_ushort(__float2half(o3 * inv_l));
  if (lane == 0) {
    part_m[head_idx] = m_max;
    part_l[head_idx] = l_sum;
  }
}

struct SplitScratch {
  uint16_t* o;
  float* m;
  float* l;
  explicit SplitScratch(void* base) : o(static_cast<uint16_t*>(base)),
      m(reinterpret_cast<float*>(o + kSplitHeads * 128)), l(m + kSplitHeads) {}
};

template <bool ApplyGate>
__global__ void __launch_bounds__(32) gqa_attn_swa_splitk_reduce_kernel(
    const uint16_t* __restrict__ part_o,
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const float* __restrict__ Gate,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    int M,
    int8_t* __restrict__ out_q8 = nullptr,
    float* __restrict__ out_q8_scale = nullptr) {
  const int qh = static_cast<int>(blockIdx.x);   // 0..31
  const int m = static_cast<int>(blockIdx.y);    // 0..M-1
  const int lane = static_cast<int>(threadIdx.x); // 0..31

  float ms[4], ls[4];
  float gmax = -1e30f;
#pragma unroll
  for (int sk = 0; sk < 4; ++sk) {
    const size_t hidx = (static_cast<size_t>(sk) * static_cast<size_t>(M) + static_cast<size_t>(m)) * 32ULL + static_cast<size_t>(qh);
    ms[sk] = part_m[hidx];
    ls[sk] = part_l[hidx];
    if (ls[sk] > 0.0f && ms[sk] > gmax) gmax = ms[sk];
  }

  float denom = 0.0f;
  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
#pragma unroll
  for (int sk = 0; sk < 4; ++sk) {
    if (ls[sk] <= 0.0f) continue;
    const float dm = ms[sk] - gmax;
    const float w = (isfinite(dm) && dm > -126.0f) ? (ls[sk] * exp2f(dm)) : 0.0f;
    denom += w;
    const size_t hidx = (static_cast<size_t>(sk) * static_cast<size_t>(M) + static_cast<size_t>(m)) * 32ULL + static_cast<size_t>(qh);
    const uint2 ov = *reinterpret_cast<const uint2*>(part_o + hidx * 128ULL + lane * 4);
    const __half2 h0 = *reinterpret_cast<const __half2*>(&ov.x);
    const __half2 h1 = *reinterpret_cast<const __half2*>(&ov.y);
    o0 = fmaf(w, __half2float(__low2half(h0)), o0);
    o1 = fmaf(w, __half2float(__high2half(h0)), o1);
    o2 = fmaf(w, __half2float(__low2half(h1)), o2);
    o3 = fmaf(w, __half2float(__high2half(h1)), o3);
  }

  const float inv_d = (denom > 0.0f && isfinite(denom)) ? (1.0f / denom) : 0.0f;
  const float vals[4] = {o0 * inv_d, o1 * inv_d, o2 * inv_d, o3 * inv_d};
  const size_t q_off = (static_cast<size_t>(m) * 32ULL + static_cast<size_t>(qh)) * 128ULL + lane * 4;
  float y_vec[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    float y = vals[j];
    if constexpr (ApplyGate) {
      const float g = Gate[q_off + j];
      y *= 1.0f / (1.0f + exp2f(-g * kLog2E));
    }
    y_vec[j] = y;
    if (out_f32) out_f32[q_off + j] = y;
    if (out_f16) out_f16[q_off + j] = __half_as_ushort(__float2half(y));
  }
  if (out_q8 && out_q8_scale) {
    store_head128_q8_i8_packed_w32(y_vec, qh, m, M, lane, q_off, out_q8, out_q8_scale);
  }
}

// ============================================================================
// 9a. Shared-K/V GQA-4x Causal SWA Attention + Sigmoid Gate (Lean 4 Thm 204)
//     Grid: (8, M), Block: 128 threads (4 Wave32 x 1 Q-head = 4 Q-heads/CTA)
//     LDS: 16,384 B (s_K[32][128] + s_V[32][128] FP16) -> 4 CTAs/CU = 240 slots
//     At M=16: 128 CTAs <= 240 concurrent slots (zero Wave-2 tail, 2 MiB in MALL)
// ============================================================================
template<int Rows>
__global__ void __launch_bounds__(128, 4) gqa_attn_swa_shared_kv_gqa8x_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ Gate,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    int M, int start_pos,
    int is_swa,
    int swa_window,
    int kv_cap,
    const int32_t* __restrict__ d_pos_ptr,
    int8_t* __restrict__ out_q8 = nullptr,
    float* __restrict__ out_q8_scale = nullptr) {
  __shared__ __align__(16) uint16_t s_K[32][128];
  __shared__ __align__(16) uint16_t s_V[32][128];

  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;   // 0..3
  const int lane = tid & 31;   // 0..31
  const int cta_x = static_cast<int>(blockIdx.x);  // 0..7
  const int kvh = cta_x >> 2;  // 0 or 1 (16 Q-heads per KV-head = 4 CTAs/KV-head)
  const int qh = cta_x * 4 + wave;
  const int first = static_cast<int>(blockIdx.y) * Rows;
  const int count = min(Rows, M - first);
  const int pos = (d_pos_ptr ? *d_pos_ptr : start_pos) + first;
  const int k_start = (is_swa && pos >= swa_window) ? (pos - swa_window + 1) : 0;
  const int total_kv = pos - k_start + count;
  const float scale = 0.08838834764831845f * strata::gfx1101::ext_wave5::kRcpLn2;
  const size_t first_off = (static_cast<size_t>(first) * 32 + qh) * 128ULL + lane * 4;
  constexpr size_t stride = 32 * 128;
  struct Row {
    float q0, q1, q2, q3;
    float m_max, l_sum, o0, o1, o2, o3;
  };
  Row rows[Rows];
#pragma unroll
  for (int r = 0; r < Rows; ++r) {
    const float4 qv = *reinterpret_cast<const float4*>(Q + first_off + (r < count ? r : 0) * stride);
    rows[r] = {qv.x * scale, qv.y * scale, qv.z * scale, qv.w * scale,
               -1e30f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  }

  for (int tile_base = 0; tile_base < total_kv; tile_base += 32) {
    const int tile_len = (total_kv - tile_base < 32) ? (total_kv - tile_base) : 32;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int idx = tid + it * 128;  // 0..511 (32 rows x 16 uint4/row)
      const int r = idx >> 4;          // 0..31
      const int c8 = (idx & 15) << 3;  // 0..120 step 8
      if (r < tile_len) {
        const int kp = k_start + tile_base + r;
        const int slot = is_swa ? ((kv_cap > 0) ? (kp % kv_cap) : 0) : kp;
        const size_t kv_off = (static_cast<size_t>(slot) * 2 + kvh) * 128ULL + c8;
        *reinterpret_cast<uint4*>(&s_K[r][c8]) = *reinterpret_cast<const uint4*>(k_cache + kv_off);
        *reinterpret_cast<uint4*>(&s_V[r][c8]) = *reinterpret_cast<const uint4*>(v_cache + kv_off);
      }
    }
    __syncthreads();

    for (int t = 0; t < tile_len; ++t) {
      const uint2 k4 = *reinterpret_cast<const uint2*>(&s_K[t][lane * 4]);
      const __half2 kh0 = *reinterpret_cast<const __half2*>(&k4.x);
      const __half2 kh1 = *reinterpret_cast<const __half2*>(&k4.y);
      const uint2 v4 = *reinterpret_cast<const uint2*>(&s_V[t][lane * 4]);
      const __half2 vh0 = *reinterpret_cast<const __half2*>(&v4.x);
      const __half2 vh1 = *reinterpret_cast<const __half2*>(&v4.y);
      // Each wave consumes the same K/V for adjacent causal queries.
      const int distance = pos - (k_start + tile_base + t);
#pragma unroll
      for (int r = 0; r < Rows; ++r) {
        if constexpr (Rows > 1) {
          if (r >= count || distance + r < 0 || (is_swa && distance + r >= swa_window)) continue;
        }
        auto& x = rows[r];
        const float dot = warp_sum32(
            x.q0 * __half2float(__low2half(kh0)) + x.q1 * __half2float(__high2half(kh0)) +
            x.q2 * __half2float(__low2half(kh1)) + x.q3 * __half2float(__high2half(kh1)));
        if (!isfinite(dot)) continue;
        const float new_max = fmaxf(x.m_max, dot);
        const float d_old = x.m_max - new_max;
        const float d_cur = dot - new_max;
        const float alpha = (isfinite(d_old) && d_old > -126.0f) ? exp2f(d_old) : 0.0f;
        const float p = (isfinite(d_cur) && d_cur > -126.0f) ? exp2f(d_cur) : 0.0f;
        x.l_sum = x.l_sum * alpha + p;
        x.o0 = fmaf(p, __half2float(__low2half(vh0)), x.o0 * alpha);
        x.o1 = fmaf(p, __half2float(__high2half(vh0)), x.o1 * alpha);
        x.o2 = fmaf(p, __half2float(__low2half(vh1)), x.o2 * alpha);
        x.o3 = fmaf(p, __half2float(__high2half(vh1)), x.o3 * alpha);
        x.m_max = new_max;
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int r = 0; r < Rows; ++r) {
    if (r >= count) break;
    const size_t q_off = first_off + r * stride;
    const auto& x = rows[r];
    const float inv_l = (x.l_sum > 0.0f && isfinite(x.l_sum)) ? (1.0f / x.l_sum) : 0.0f;
    const float vals[4] = {x.o0 * inv_l, x.o1 * inv_l, x.o2 * inv_l, x.o3 * inv_l};
    float y_vec[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float g = Gate[q_off + j];
      const float sig = 1.0f / (1.0f + exp2f(-g * kLog2E));
      const float y = vals[j] * sig;
      y_vec[j] = y;
      if (out_f32) out_f32[q_off + j] = y;
      if (out_f16) out_f16[q_off + j] = __half_as_ushort(__float2half(y));
    }
    if (out_q8 && out_q8_scale) {
      store_head128_q8_i8_packed_w32(y_vec, qh, first + r, M, lane, q_off, out_q8, out_q8_scale);
    }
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
    const int32_t* __restrict__ d_pos_ptr,
    const float* __restrict__ k_part,
    const float* __restrict__ v_part,
    int part_stride) {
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
  const size_t kv_elem_base = (static_cast<size_t>(m) * static_cast<size_t>(n_kv_heads) + static_cast<size_t>(hd)) * 128ULL;
  const size_t ps = static_cast<size_t>(part_stride);
  const bool use_k_part = (!is_q && k_part != nullptr && part_stride > 0);
  float x0 = use_k_part ? reduce4_det_f32(k_part, kv_elem_base + static_cast<size_t>(i0), ps) : vec[i0];
  float x1 = use_k_part ? reduce4_det_f32(k_part, kv_elem_base + static_cast<size_t>(i1), ps) : vec[i1];

  __shared__ float s_sum[2];
  float ss = warp_sum32(x0 * x0 + x1 * x1);
  if ((tid & 31) == 0) s_sum[tid >> 5] = ss;
  __syncthreads();
  const float inv = rsqrtf((s_sum[0] + s_sum[1]) * (1.0f / 128.0f) + eps);
  x0 *= inv * (nw ? nw[i0] : 1.0f);
  x1 *= inv * (nw ? nw[i1] : 1.0f);

  if (is_q || k_cache_q8 == nullptr) {
    vec[i0] = x0;
    vec[i1] = x1;
  }

  if (!is_q && k_cache_q8 != nullptr && v_cache_q8 != nullptr && pos < kv_cap) {
    const size_t head_off = (static_cast<size_t>(pos) * n_kv_heads + hd) * 136ULL;
    quantize_store_head128_q8(x0, x1, tid, i0, i1, k_cache_q8 + head_off);
    const bool use_v_part = (v_part != nullptr && part_stride > 0);
    const float v0 = use_v_part ? reduce4_det_f32(v_part, kv_elem_base + static_cast<size_t>(i0), ps)
                                : V[kv_elem_base + static_cast<size_t>(i0)];
    const float v1 = use_v_part ? reduce4_det_f32(v_part, kv_elem_base + static_cast<size_t>(i1), ps)
                                : V[kv_elem_base + static_cast<size_t>(i1)];
    quantize_store_head128_q8(v0, v1, tid, i0, i1, v_cache_q8 + head_off);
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
    const int32_t* __restrict__ d_pos_ptr,
    int8_t* __restrict__ out_q8 = nullptr,
    float* __restrict__ out_q8_scale = nullptr) {
  const int qh = blockIdx.x;    // 0..31
  const int m = blockIdx.y;     // 0..M-1
  const int lane = threadIdx.x; // 0..31
  const int grp = lane >> 3;    // 0..3 (which 32-elem Q8_0 sub-block)
  const int kvh = qh >> 4;      // 32Q / 2KV = 16:1
  int pos = (d_pos_ptr ? *d_pos_ptr : start_pos) + m;
  if (pos >= kv_cap) pos = kv_cap - 1;

  const size_t q_off = (static_cast<size_t>(m) * 32 + qh) * 128ULL + lane * 4;
  const float scale = 0.08838834764831845f * strata::gfx1101::ext_wave5::kRcpLn2;  // (1 / sqrt(128)) * log2(e)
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
    const float alpha = (isfinite(d_old) && d_old > -126.0f) ? exp2f(d_old) : 0.0f;
    const float p = (isfinite(d_cur) && d_cur > -126.0f) ? exp2f(d_cur) : 0.0f;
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
  const float vals[4] = {o0 * inv_l, o1 * inv_l, o2 * inv_l, o3 * inv_l};
  float y_vec[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float g = Gate[q_off + j];
    const float sig = 1.0f / (1.0f + exp2f(-g * kLog2E));
    const float y = vals[j] * sig;
    y_vec[j] = y;
    if (out_f32) out_f32[q_off + j] = y;
    if (out_f16) out_f16[q_off + j] = __half_as_ushort(__float2half(y));
  }
  if (out_q8 && out_q8_scale) {
    store_head128_q8_i8_packed_w32(y_vec, qh, m, static_cast<int>(gridDim.y), lane, q_off, out_q8, out_q8_scale);
  }
}

__device__ __forceinline__ float glimmer_silu_mul_exp2(float g, float up) {
  const float silu = (g < -88.0f) ? 0.0f : ((g > 88.0f) ? g : (g / (1.0f + exp2f(-g * kLog2E))));
  return silu * up;
}

__global__ void silu_mul_batched_f16_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    int total) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < total) {
    const float v = glimmer_silu_mul_exp2(gate[i], up[i]);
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
    const int32_t* __restrict__ d_pos_ptr,
    int8_t* __restrict__ out_q8 = nullptr,
    float* __restrict__ out_q8_scale = nullptr) {
  constexpr int kBM = 16;
  constexpr int kBN = 64;
  constexpr int kHeadU32 = 34;  // 136 bytes / 4
  constexpr int kTileU32 = kBN * kHeadU32;  // 2176 uint32_t = 8,704 bytes
  constexpr float kScale = 0.08838834764831845f * 1.44269504088896340736f;  // (1 / sqrt(128)) * log2(e)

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

    // Cooperative 2D zero-division load of tile_len K and V Q8_0 heads (34 u32 each).
    // Each of the 4 waves loads 1 head per iteration: lane 0..31 loads words 2..33,
    // lane 0..1 additionally loads words 0..1 (scales). Zero integer division!
    for (int local_t = wave_id; local_t < tile_len; local_t += 4) {
      const int kp = k_base + local_t;
      const size_t head_off = (static_cast<size_t>(kp) * 2ULL + static_cast<size_t>(kvh)) * 136ULL;
      const uint32_t* k_src = reinterpret_cast<const uint32_t*>(k_cache_q8 + head_off);
      const uint32_t* v_src = reinterpret_cast<const uint32_t*>(v_cache_q8 + head_off);
      uint32_t* k_dst = s_K + local_t * kHeadU32;
      uint32_t* v_dst = s_V + local_t * kHeadU32;
      k_dst[2 + lane] = k_src[2 + lane];
      v_dst[2 + lane] = v_src[2 + lane];
      if (lane < 2) {
        k_dst[lane] = k_src[lane];
        v_dst[lane] = v_src[lane];
      }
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
      const float4 qv = *reinterpret_cast<const float4*>(Q + q_off);
      const float q0 = qv.x * kScale;
      const float q1 = qv.y * kScale;
      const float q2 = qv.z * kScale;
      const float q3 = qv.w * kScale;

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

        if (!isfinite(dot)) continue;
        const float new_max = fmaxf(rm, dot);
        const float d_old = rm - new_max;
        const float d_cur = dot - new_max;
        const float alpha = (isfinite(d_old) && d_old > -126.0f) ? exp2f(d_old) : 0.0f;
        const float p     = (isfinite(d_cur) && d_cur > -126.0f) ? exp2f(d_cur) : 0.0f;
        rl = rl * alpha + p;
        ro0 *= alpha;
        ro1 *= alpha;
        ro2 *= alpha;
        ro3 *= alpha;
        rm = new_max;

        if (p > 0.0f) {
          const uint32_t* v_w = s_V + t * kHeadU32;
          const uint16_t* v_d = reinterpret_cast<const uint16_t*>(v_w);
          const float p_dv = p * __half2float(__ushort_as_half(v_d[grp]));
          const uint32_t v4 = v_w[2 + lane];
          ro0 = fmaf(p_dv, static_cast<float>(static_cast<int8_t>(v4 & 0xFFU)), ro0);
          ro1 = fmaf(p_dv, static_cast<float>(static_cast<int8_t>((v4 >> 8) & 0xFFU)), ro1);
          ro2 = fmaf(p_dv, static_cast<float>(static_cast<int8_t>((v4 >> 16) & 0xFFU)), ro2);
          ro3 = fmaf(p_dv, static_cast<float>(static_cast<int8_t>((v4 >> 24) & 0xFFU)), ro3);
        }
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

  // Fused epilogue: normalize + sigmoid gate + optional fused INT8 + scale
  constexpr float kLog2E = 1.44269504088896340736f;
  for (int r = 0; r < cur_m; ++r) {
    const float inv_l = (l_sum[r] > 0.0f) ? (1.0f / l_sum[r]) : 0.0f;
    const size_t q_off = (static_cast<size_t>(m_base + r) * 32ULL + static_cast<size_t>(qh)) * 128ULL
                       + static_cast<size_t>(lane * 4);
    const float4 gv = *reinterpret_cast<const float4*>(Gate + q_off);
    const float g_arr[4] = {gv.x, gv.y, gv.z, gv.w};
    const float vals[4] = {o0[r] * inv_l, o1[r] * inv_l, o2[r] * inv_l, o3[r] * inv_l};
    float y_vec[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float sig = 1.0f / (1.0f + exp2f(-g_arr[j] * kLog2E));
      y_vec[j] = vals[j] * sig;
    }
    if (out_f32) {
      *reinterpret_cast<float4*>(out_f32 + q_off) = make_float4(y_vec[0], y_vec[1], y_vec[2], y_vec[3]);
    }
    if (out_f16) {
      const __half2 h0 = __floats2half2_rn(y_vec[0], y_vec[1]);
      const __half2 h1 = __floats2half2_rn(y_vec[2], y_vec[3]);
      uint2 u;
      u.x = *reinterpret_cast<const uint32_t*>(&h0);
      u.y = *reinterpret_cast<const uint32_t*>(&h1);
      *reinterpret_cast<uint2*>(out_f16 + q_off) = u;
    }
    if (out_q8 && out_q8_scale) {
      store_head128_q8_i8_packed_w32(y_vec, qh, m_base + r, M, lane, q_off, out_q8, out_q8_scale);
    }
  }
}

// ============================================================================
// S11P43 Track 6: Reusable 0-LDS, 0-barrier fused INT8 + scale epilogue helper
// ============================================================================
__device__ __forceinline__ void store_head128_q8_i8_packed_w32(
    const float y[4],
    int qh, int m, int M, int lane, size_t q_off,
    int8_t* __restrict__ out_q8,
    float* __restrict__ out_scale) {
  float amax = fmaxf(fmaxf(fabsf(y[0]), fabsf(y[1])),
                     fmaxf(fabsf(y[2]), fabsf(y[3])));
#pragma unroll
  for (int o = 4; o >= 1; o >>= 1) {
    amax = fmaxf(amax, __shfl_xor(amax, o, 8));
  }
  const float d  = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
  const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    int q = __float2int_rn(y[j] * id);
    q = q < -127 ? -127 : (q > 127 ? 127 : q);
    out_q8[q_off + j] = static_cast<int8_t>(q);
  }
  if ((lane & 7) == 0) {
    const int blk = qh * 4 + (lane >> 3);
    out_scale[static_cast<size_t>(blk) * static_cast<size_t>(M) + static_cast<size_t>(m)] = d;
  }
}

// ============================================================================
// 9e. Tiled Shared-KV FlashAttention-2 SWA FP16 Attention + Gate (S11P43 Tr 2)
//     kBN=32 -> 16,384 B LDS (4 CTAs/CU on gfx1101); kBN=64 -> 32,768 B LDS.
// ============================================================================
template <int kBN = 32>
__global__ void __launch_bounds__(128) gqa_attn_flash2_swa_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ Gate,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    int M,
    int start_pos,
    int swa_window,
    int kv_cap,
    const int32_t* __restrict__ d_pos_ptr,
    int8_t* __restrict__ out_q8 = nullptr,
    float* __restrict__ out_q8_scale = nullptr) {
  static_assert(kBN == 32 || kBN == 64, "kBN must be 32 or 64");
  constexpr int kBM = 16;
  constexpr int kHeadU4 = 16;
  constexpr int kTileU4 = kBN * kHeadU4;
  constexpr float kLog2E = 1.44269504088896340736f;
  constexpr float kScale = 0.08838834764831845f * kLog2E;

  if (kv_cap <= 0 || swa_window <= 0) return;

  const int qh_group = static_cast<int>(blockIdx.x);
  const int m_base = static_cast<int>(blockIdx.y) * kBM;
  const int cur_m = (m_base + kBM <= M) ? kBM : (M - m_base);
  if (cur_m <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int wave_id = tid >> 5;
  const int lane = tid & 31;
  const int qh = qh_group * 4 + wave_id;
  const int kvh = qh >> 4;

  const int base_pos = d_pos_ptr ? *d_pos_ptr : start_pos;
  const int min_q_pos = base_pos + m_base;
  const int max_q_pos = base_pos + m_base + cur_m - 1;
  if (max_q_pos < 0) return;

  const int k_min = (min_q_pos >= swa_window) ? (min_q_pos - swa_window + 1) : 0;

  __shared__ __align__(16) uint4 s_K[kTileU4];
  __shared__ __align__(16) uint4 s_V[kTileU4];

  float m_max[kBM];
  float l_sum[kBM];
  float o0[kBM], o1[kBM], o2[kBM], o3[kBM];
#pragma unroll
  for (int r = 0; r < kBM; ++r) {
    m_max[r] = -1e30f;
    l_sum[r] = 0.0f;
    o0[r] = o1[r] = o2[r] = o3[r] = 0.0f;
  }

  int tile_slot = k_min % kv_cap;

  for (int k_base = k_min; k_base <= max_q_pos; k_base += kBN) {
    const int tile_len = (k_base + kBN <= max_q_pos + 1) ? kBN : (max_q_pos - k_base + 1);
    const int tile_u4 = tile_len * kHeadU4;

    for (int idx = tid; idx < tile_u4; idx += 128) {
      const int local_t = idx >> 4;
      const int u = idx & 15;
      int slot = tile_slot + local_t;
      if (slot >= kv_cap) slot -= kv_cap;
      const size_t head_off = (static_cast<size_t>(slot) * 2ULL + static_cast<size_t>(kvh)) * 128ULL;
      s_K[idx] = reinterpret_cast<const uint4*>(k_cache + head_off)[u];
      s_V[idx] = reinterpret_cast<const uint4*>(v_cache + head_off)[u];
    }
    __syncthreads();

    const uint2* s_K_u2 = reinterpret_cast<const uint2*>(s_K);
    const uint2* s_V_u2 = reinterpret_cast<const uint2*>(s_V);

    for (int r = 0; r < cur_m; ++r) {
      const int q_pos = base_pos + m_base + r;
      if (q_pos < 0) continue;
      const int q_k_start = (q_pos >= swa_window) ? (q_pos - swa_window + 1) : 0;

      const int t_beg = (q_k_start > k_base) ? (q_k_start - k_base) : 0;
      const int t_end = (q_pos < k_base + tile_len) ? (q_pos - k_base + 1) : tile_len;
      if (t_beg >= t_end) continue;

      const size_t q_off =
          (static_cast<size_t>(m_base + r) * 32ULL + static_cast<size_t>(qh)) * 128ULL +
          static_cast<size_t>(lane * 4);
      const float4 qv = *reinterpret_cast<const float4*>(Q + q_off);
      const float q0 = qv.x * kScale;
      const float q1 = qv.y * kScale;
      const float q2 = qv.z * kScale;
      const float q3 = qv.w * kScale;

      float rm = m_max[r];
      float rl = l_sum[r];
      float ro0 = o0[r], ro1 = o1[r], ro2 = o2[r], ro3 = o3[r];

      for (int t = t_beg; t < t_end; ++t) {
        const uint2 k4 = s_K_u2[t * 32 + lane];
        const __half2 kh0 = *reinterpret_cast<const __half2*>(&k4.x);
        const __half2 kh1 = *reinterpret_cast<const __half2*>(&k4.y);
        float dot = q0 * __half2float(__low2half(kh0)) + q1 * __half2float(__high2half(kh0)) +
                    q2 * __half2float(__low2half(kh1)) + q3 * __half2float(__high2half(kh1));
        dot = warp_sum32(dot);

        if (!isfinite(dot)) continue;
        const float new_max = fmaxf(rm, dot);
        const float d_old = rm - new_max;
        const float d_cur = dot - new_max;
        const float alpha = (isfinite(d_old) && d_old > -126.0f) ? exp2f(d_old) : 0.0f;
        const float p     = (isfinite(d_cur) && d_cur > -126.0f) ? exp2f(d_cur) : 0.0f;
        rl = rl * alpha + p;
        ro0 *= alpha; ro1 *= alpha; ro2 *= alpha; ro3 *= alpha;
        rm = new_max;

        if (p > 0.0f) {
          const uint2 v4 = s_V_u2[t * 32 + lane];
          const __half2 vh0 = *reinterpret_cast<const __half2*>(&v4.x);
          const __half2 vh1 = *reinterpret_cast<const __half2*>(&v4.y);
          ro0 = fmaf(p, __half2float(__low2half(vh0)), ro0);
          ro1 = fmaf(p, __half2float(__high2half(vh0)), ro1);
          ro2 = fmaf(p, __half2float(__low2half(vh1)), ro2);
          ro3 = fmaf(p, __half2float(__high2half(vh1)), ro3);
        }
      }

      m_max[r] = rm;
      l_sum[r] = rl;
      o0[r] = ro0; o1[r] = ro1; o2[r] = ro2; o3[r] = ro3;
    }

    tile_slot += tile_len;
    if (tile_slot >= kv_cap) tile_slot -= kv_cap;
    __syncthreads();
  }

  for (int r = 0; r < cur_m; ++r) {
    const float inv_l = (l_sum[r] > 0.0f && isfinite(l_sum[r])) ? (1.0f / l_sum[r]) : 0.0f;
    const size_t q_off =
        (static_cast<size_t>(m_base + r) * 32ULL + static_cast<size_t>(qh)) * 128ULL +
        static_cast<size_t>(lane * 4);
    const float4 gv = *reinterpret_cast<const float4*>(Gate + q_off);
    const float g_arr[4] = {gv.x, gv.y, gv.z, gv.w};
    const float vals[4] = {o0[r] * inv_l, o1[r] * inv_l, o2[r] * inv_l, o3[r] * inv_l};
    float y_vec[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float sig = 1.0f / (1.0f + exp2f(-g_arr[j] * kLog2E));
      y_vec[j] = vals[j] * sig;
    }
    if (out_f32) {
      *reinterpret_cast<float4*>(out_f32 + q_off) =
          make_float4(y_vec[0], y_vec[1], y_vec[2], y_vec[3]);
    }
    if (out_f16) {
      const __half2 h0 = __floats2half2_rn(y_vec[0], y_vec[1]);
      const __half2 h1 = __floats2half2_rn(y_vec[2], y_vec[3]);
      uint2 u;
      u.x = *reinterpret_cast<const uint32_t*>(&h0);
      u.y = *reinterpret_cast<const uint32_t*>(&h1);
      *reinterpret_cast<uint2*>(out_f16 + q_off) = u;
    }
    if (out_q8 && out_q8_scale) {
      store_head128_q8_i8_packed_w32(y_vec, qh, m_base + r, M, lane, q_off, out_q8, out_q8_scale);
    }
  }
}

// ============================================================================
// 9c-sk. Split-K=4 Tiled FlashAttention-2 Q8_0 Global Verify (S11P43 Track 8A)
//        Partials live inside idle d_logits_ (540,672 B <= 808,192 B).
// ============================================================================
template <int kSplits = 4>
__global__ void __launch_bounds__(128) gqa_attn_flash2_q8_verify_splitk_kernel(
    const float* __restrict__ Q,
    const uint8_t* __restrict__ k_cache_q8,
    const uint8_t* __restrict__ v_cache_q8,
    uint16_t* __restrict__ part_o,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    int M,
    int start_pos,
    int kv_cap,
    const int32_t* __restrict__ d_pos_ptr) {
  constexpr int kBM = 16;
  constexpr int kBN = 64;
  constexpr int kHeadU32 = 34;
  constexpr int kTileU32 = kBN * kHeadU32;
  constexpr float kScale = 0.08838834764831845f * 1.44269504088896340736f;

  const int qh_group = static_cast<int>(blockIdx.x);
  const int m_base   = static_cast<int>(blockIdx.y) * kBM;
  const int split    = static_cast<int>(blockIdx.z);
  const int cur_m    = (m_base + kBM <= M) ? kBM : (M - m_base);
  if (cur_m <= 0) return;

  const int tid     = static_cast<int>(threadIdx.x);
  const int wave_id = tid >> 5;
  const int lane    = tid & 31;
  const int grp     = lane >> 3;
  const int qh      = qh_group * 4 + wave_id;
  const int kvh     = qh >> 4;

  const int base_pos = d_pos_ptr ? *d_pos_ptr : start_pos;
  int max_pos = base_pos + m_base + cur_m - 1;
  if (max_pos >= kv_cap) max_pos = kv_cap - 1;

  const int num_tiles       = (max_pos >= 0) ? ((max_pos + kBN) / kBN) : 0;
  const int tiles_per_split = (num_tiles + kSplits - 1) / kSplits;
  const int t_start         = split * tiles_per_split;
  const int t_end           = (t_start + tiles_per_split < num_tiles)
                                  ? (t_start + tiles_per_split)
                                  : num_tiles;

  if (t_start >= t_end) {
    for (int r = 0; r < cur_m; ++r) {
      const size_t ml_idx = (static_cast<size_t>(split) * static_cast<size_t>(M) +
                             static_cast<size_t>(m_base + r)) * 32ULL +
                            static_cast<size_t>(qh);
      if (lane == 0) {
        part_m[ml_idx] = -1e30f;
        part_l[ml_idx] = 0.0f;
      }
      const size_t po_off = ml_idx * 128ULL + static_cast<size_t>(lane * 4);
      part_o[po_off + 0] = 0u;
      part_o[po_off + 1] = 0u;
      part_o[po_off + 2] = 0u;
      part_o[po_off + 3] = 0u;
    }
    return;
  }

  __shared__ uint32_t s_K[kTileU32];
  __shared__ uint32_t s_V[kTileU32];

  float m_max[kBM];
  float l_sum[kBM];
  float o0[kBM], o1[kBM], o2[kBM], o3[kBM];
#pragma unroll
  for (int r = 0; r < kBM; ++r) {
    m_max[r] = -1e30f;
    l_sum[r] = 0.0f;
    o0[r] = o1[r] = o2[r] = o3[r] = 0.0f;
  }

  for (int tb = t_start; tb < t_end; ++tb) {
    const int k_base   = tb * kBN;
    const int tile_len = (k_base + kBN <= max_pos + 1) ? kBN : (max_pos - k_base + 1);
    const int tile_words = tile_len * kHeadU32;

    for (int idx = tid; idx < tile_words; idx += 128) {
      const int local_t = idx / kHeadU32;
      const int w       = idx - local_t * kHeadU32;
      const int kp      = k_base + local_t;
      const size_t head_off =
          (static_cast<size_t>(kp) * 2ULL + static_cast<size_t>(kvh)) * 136ULL;
      s_K[idx] = reinterpret_cast<const uint32_t*>(k_cache_q8 + head_off)[w];
      s_V[idx] = reinterpret_cast<const uint32_t*>(v_cache_q8 + head_off)[w];
    }
    __syncthreads();

    for (int r = 0; r < cur_m; ++r) {
      int q_pos = base_pos + m_base + r;
      if (q_pos >= kv_cap) q_pos = kv_cap - 1;
      const int t_max = (k_base + tile_len - 1 <= q_pos)
                            ? tile_len
                            : (q_pos - k_base + 1);
      if (t_max <= 0) continue;

      const size_t q_off = (static_cast<size_t>(m_base + r) * 32ULL +
                            static_cast<size_t>(qh)) * 128ULL +
                           static_cast<size_t>(lane * 4);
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
        const float dk_raw  = __half2float(__ushort_as_half(k_d[grp]));
        const float dk      = isfinite(dk_raw) ? dk_raw : 0.0f;
        const uint32_t k4   = k_w[2 + lane];
        float dot = dk * (q0 * static_cast<float>(static_cast<int8_t>(k4 & 0xFFU)) +
                          q1 * static_cast<float>(static_cast<int8_t>((k4 >> 8) & 0xFFU)) +
                          q2 * static_cast<float>(static_cast<int8_t>((k4 >> 16) & 0xFFU)) +
                          q3 * static_cast<float>(static_cast<int8_t>((k4 >> 24) & 0xFFU)));
        dot = warp_sum32(dot);

        const float safe_dot = isfinite(dot) ? dot : -1.0e30f;
        const float new_max = fmaxf(rm, safe_dot);
        const float alpha   = exp2f(fmaxf(rm - new_max, -126.9f));
        const float p       = exp2f(fmaxf(safe_dot - new_max, -126.9f));
        rl = rl * alpha + p;
        ro0 *= alpha; ro1 *= alpha; ro2 *= alpha; ro3 *= alpha;
        rm = new_max;

        const uint32_t* v_w = s_V + t * kHeadU32;
        const uint16_t* v_d = reinterpret_cast<const uint16_t*>(v_w);
        const float dv_raw  = __half2float(__ushort_as_half(v_d[grp]));
        const float p_dv    = p * (isfinite(dv_raw) ? dv_raw : 0.0f);
        const uint32_t v4   = v_w[2 + lane];
        ro0 = fmaf(p_dv, static_cast<float>(static_cast<int8_t>(v4 & 0xFFU)), ro0);
        ro1 = fmaf(p_dv, static_cast<float>(static_cast<int8_t>((v4 >> 8) & 0xFFU)), ro1);
        ro2 = fmaf(p_dv, static_cast<float>(static_cast<int8_t>((v4 >> 16) & 0xFFU)), ro2);
        ro3 = fmaf(p_dv, static_cast<float>(static_cast<int8_t>((v4 >> 24) & 0xFFU)), ro3);
      }

      m_max[r] = rm;
      l_sum[r] = rl;
      o0[r] = ro0; o1[r] = ro1; o2[r] = ro2; o3[r] = ro3;
    }

    __syncthreads();
  }

  for (int r = 0; r < cur_m; ++r) {
    const size_t ml_idx = (static_cast<size_t>(split) * static_cast<size_t>(M) +
                           static_cast<size_t>(m_base + r)) * 32ULL +
                          static_cast<size_t>(qh);
    const float inv_l = (l_sum[r] > 0.0f) ? (1.0f / l_sum[r]) : 0.0f;
    if (lane == 0) {
      part_m[ml_idx] = m_max[r];
      part_l[ml_idx] = l_sum[r];
    }
    const size_t po_off = ml_idx * 128ULL + static_cast<size_t>(lane * 4);
    part_o[po_off + 0] = __half_as_ushort(__float2half(o0[r] * inv_l));
    part_o[po_off + 1] = __half_as_ushort(__float2half(o1[r] * inv_l));
    part_o[po_off + 2] = __half_as_ushort(__float2half(o2[r] * inv_l));
    part_o[po_off + 3] = __half_as_ushort(__float2half(o3[r] * inv_l));
  }
}

template <int kSplits = 4>
__global__ void __launch_bounds__(32) gqa_attn_flash2_q8_verify_splitk_reduce_kernel(
    const float* __restrict__ Gate,
    const uint16_t* __restrict__ part_o,
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    int M,
    int8_t* __restrict__ out_q8 = nullptr,
    float* __restrict__ out_q8_scale = nullptr) {
  const int qh   = static_cast<int>(blockIdx.x);
  const int m    = static_cast<int>(blockIdx.y);
  const int lane = static_cast<int>(threadIdx.x);

  float global_max = -1e30f;
#pragma unroll
  for (int s = 0; s < kSplits; ++s) {
    const size_t idx = (static_cast<size_t>(s) * static_cast<size_t>(M) +
                        static_cast<size_t>(m)) * 32ULL + static_cast<size_t>(qh);
    const float pl = part_l[idx];
    const float pm = part_m[idx];
    if (pl > 0.0f && isfinite(pm)) {
      global_max = fmaxf(global_max, pm);
    }
  }

  float global_l = 0.0f;
  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
#pragma unroll
  for (int s = 0; s < kSplits; ++s) {
    const size_t idx = (static_cast<size_t>(s) * static_cast<size_t>(M) +
                        static_cast<size_t>(m)) * 32ULL + static_cast<size_t>(qh);
    const float pl = part_l[idx];
    const float pm = part_m[idx];
    if (pl <= 0.0f || !isfinite(pm)) continue;
    const float w = pl * exp2f(fmaxf(pm - global_max, -126.9f));
    global_l += w;
    const size_t po_off = idx * 128ULL + static_cast<size_t>(lane * 4);
    o0 = fmaf(w, __half2float(__ushort_as_half(part_o[po_off + 0])), o0);
    o1 = fmaf(w, __half2float(__ushort_as_half(part_o[po_off + 1])), o1);
    o2 = fmaf(w, __half2float(__ushort_as_half(part_o[po_off + 2])), o2);
    o3 = fmaf(w, __half2float(__ushort_as_half(part_o[po_off + 3])), o3);
  }

  const float inv_l = (global_l > 0.0f) ? (1.0f / global_l) : 0.0f;
  const size_t q_off = (static_cast<size_t>(m) * 32ULL + static_cast<size_t>(qh)) * 128ULL +
                       static_cast<size_t>(lane * 4);
  const float vals[4] = {o0 * inv_l, o1 * inv_l, o2 * inv_l, o3 * inv_l};
  constexpr float kLog2E = 1.44269504088896340736f;
  float y_vec[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float g   = Gate[q_off + j];
    const float sig = 1.0f / (1.0f + exp2f(-g * kLog2E));
    const float y   = vals[j] * sig;
    y_vec[j] = y;
    if (out_f32) out_f32[q_off + j] = y;
    if (out_f16) out_f16[q_off + j] = __half_as_ushort(__float2half(y));
  }
  if (out_q8 && out_q8_scale) {
    store_head128_q8_i8_packed_w32(y_vec, qh, m, M, lane, q_off, out_q8, out_q8_scale);
  }
}

// Wave s11p47 Track 7: Single-launch FlashAttention-2 Q8_0 Verify Split-K (M<=16)
// Eliminates second kernel launch via per-(m, qh) self-rearming atomic tickets.
template <int kSplits = 4>
__global__ void __launch_bounds__(128) gqa_attn_flash2_q8_verify_splitk_single_launch_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ Gate,
    const uint8_t* __restrict__ k_cache_q8,
    const uint8_t* __restrict__ v_cache_q8,
    uint16_t* __restrict__ part_o,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    uint32_t* __restrict__ tickets,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    int M,
    int start_pos,
    int kv_cap,
    const int32_t* __restrict__ d_pos_ptr,
    int8_t* __restrict__ out_q8 = nullptr,
    float* __restrict__ out_q8_scale = nullptr) {
  constexpr int kBM = 16;
  constexpr int kBN = 64;
  constexpr int kHeadU32 = 34;
  constexpr int kTileU32 = kBN * kHeadU32;
  constexpr float kLog2E = 1.44269504088896340736f;
  constexpr float kScale = 0.08838834764831845f * kLog2E;

  const int qh_group = static_cast<int>(blockIdx.x);
  const int m_base   = static_cast<int>(blockIdx.y) * kBM;
  const int split    = static_cast<int>(blockIdx.z);
  const int cur_m    = (m_base + kBM <= M) ? kBM : (M - m_base);
  if (cur_m <= 0) return;

  const int tid     = static_cast<int>(threadIdx.x);
  const int wave_id = tid >> 5;
  const int lane    = tid & 31;
  const int grp     = lane >> 3;
  const int qh      = qh_group * 4 + wave_id;
  const int kvh     = qh >> 4;

  const int base_pos = d_pos_ptr ? *d_pos_ptr : start_pos;
  int max_pos = base_pos + m_base + cur_m - 1;
  if (max_pos >= kv_cap) max_pos = kv_cap - 1;

  const int num_tiles       = (max_pos >= 0) ? ((max_pos + kBN) / kBN) : 0;
  const int tiles_per_split = (num_tiles + kSplits - 1) / kSplits;
  const int t_start         = split * tiles_per_split;
  const int t_end           = (t_start + tiles_per_split < num_tiles)
                                  ? (t_start + tiles_per_split)
                                  : num_tiles;

  __shared__ uint32_t s_K[kTileU32];
  __shared__ uint32_t s_V[kTileU32];

  float m_max[kBM];
  float l_sum[kBM];
  float o0[kBM], o1[kBM], o2[kBM], o3[kBM];
#pragma unroll
  for (int r = 0; r < kBM; ++r) {
    m_max[r] = -1e30f;
    l_sum[r] = 0.0f;
    o0[r] = 0.0f; o1[r] = 0.0f; o2[r] = 0.0f; o3[r] = 0.0f;
  }

  for (int tile = t_start; tile < t_end; ++tile) {
    const int k_tile_start = tile * kBN;
    int tile_len = max_pos + 1 - k_tile_start;
    if (tile_len > kBN) tile_len = kBN;
    if (tile_len <= 0) break;

    for (int idx = tid; idx < tile_len * kHeadU32; idx += 128) {
      const int t_off = idx / kHeadU32;
      const int u_off = idx - t_off * kHeadU32;
      const size_t head_off = (static_cast<size_t>(k_tile_start + t_off) * 2ULL +
                               static_cast<size_t>(kvh)) * 136ULL;
      s_K[idx] = reinterpret_cast<const uint32_t*>(k_cache_q8 + head_off)[u_off];
      s_V[idx] = reinterpret_cast<const uint32_t*>(v_cache_q8 + head_off)[u_off];
    }
    __syncthreads();

    for (int r = 0; r < cur_m; ++r) {
      int q_pos = base_pos + m_base + r;
      if (q_pos >= kv_cap) q_pos = kv_cap - 1;
      int t_limit = q_pos + 1 - k_tile_start;
      if (t_limit <= 0) continue;
      if (t_limit > tile_len) t_limit = tile_len;

      const size_t q_off = (static_cast<size_t>(m_base + r) * 32ULL +
                            static_cast<size_t>(qh)) * 128ULL + static_cast<size_t>(lane * 4);
      const float4 qv = *reinterpret_cast<const float4*>(Q + q_off);
      const float q0 = qv.x * kScale;
      const float q1 = qv.y * kScale;
      const float q2 = qv.z * kScale;
      const float q3 = qv.w * kScale;

      float rm = m_max[r], rl = l_sum[r];
      float ro0 = o0[r], ro1 = o1[r], ro2 = o2[r], ro3 = o3[r];

      for (int t = 0; t < t_limit; ++t) {
        const uint32_t* k_w = s_K + t * kHeadU32;
        const uint16_t* k_d = reinterpret_cast<const uint16_t*>(k_w);
        const float dk_raw  = __half2float(__ushort_as_half(k_d[grp]));
        const float dk      = isfinite(dk_raw) ? dk_raw : 0.0f;
        const uint32_t k4   = k_w[2 + lane];
        float dot = dk * (q0 * static_cast<float>(static_cast<int8_t>(k4 & 0xFFU)) +
                          q1 * static_cast<float>(static_cast<int8_t>((k4 >> 8) & 0xFFU)) +
                          q2 * static_cast<float>(static_cast<int8_t>((k4 >> 16) & 0xFFU)) +
                          q3 * static_cast<float>(static_cast<int8_t>((k4 >> 24) & 0xFFU)));
        dot = warp_sum32(dot);

        const float safe_dot = isfinite(dot) ? dot : -1.0e30f;
        const float new_max = fmaxf(rm, safe_dot);
        const float alpha   = exp2f(fmaxf(rm - new_max, -126.9f));
        const float p       = exp2f(fmaxf(safe_dot - new_max, -126.9f));
        rl = rl * alpha + p;
        ro0 *= alpha; ro1 *= alpha; ro2 *= alpha; ro3 *= alpha;
        rm = new_max;

        const uint32_t* v_w = s_V + t * kHeadU32;
        const uint16_t* v_d = reinterpret_cast<const uint16_t*>(v_w);
        const float dv_raw  = __half2float(__ushort_as_half(v_d[grp]));
        const float p_dv    = p * (isfinite(dv_raw) ? dv_raw : 0.0f);
        const uint32_t v4   = v_w[2 + lane];
        ro0 = fmaf(p_dv, static_cast<float>(static_cast<int8_t>(v4 & 0xFFU)), ro0);
        ro1 = fmaf(p_dv, static_cast<float>(static_cast<int8_t>((v4 >> 8) & 0xFFU)), ro1);
        ro2 = fmaf(p_dv, static_cast<float>(static_cast<int8_t>((v4 >> 16) & 0xFFU)), ro2);
        ro3 = fmaf(p_dv, static_cast<float>(static_cast<int8_t>((v4 >> 24) & 0xFFU)), ro3);
      }

      m_max[r] = rm;
      l_sum[r] = rl;
      o0[r] = ro0; o1[r] = ro1; o2[r] = ro2; o3[r] = ro3;
    }

    __syncthreads();
  }

  for (int r = 0; r < cur_m; ++r) {
    const int m = m_base + r;
    const size_t ml_idx = (static_cast<size_t>(split) * static_cast<size_t>(M) +
                           static_cast<size_t>(m)) * 32ULL + static_cast<size_t>(qh);
    const float inv_l = (l_sum[r] > 0.0f && isfinite(l_sum[r])) ? (1.0f / l_sum[r]) : 0.0f;
    if (lane == 0) {
      part_m[ml_idx] = m_max[r];
      part_l[ml_idx] = l_sum[r];
    }
    const size_t po_off = ml_idx * 128ULL + static_cast<size_t>(lane * 4);
    part_o[po_off + 0] = __half_as_ushort(__float2half(o0[r] * inv_l));
    part_o[po_off + 1] = __half_as_ushort(__float2half(o1[r] * inv_l));
    part_o[po_off + 2] = __half_as_ushort(__float2half(o2[r] * inv_l));
    part_o[po_off + 3] = __half_as_ushort(__float2half(o3[r] * inv_l));
  }

  __threadfence();
  const volatile float* v_part_m = part_m;
  const volatile float* v_part_l = part_l;
  const volatile uint16_t* v_part_o = part_o;

  for (int r = 0; r < cur_m; ++r) {
    const int m = m_base + r;
    const size_t ticket_idx = static_cast<size_t>(m) * 32ULL + static_cast<size_t>(qh);
    uint32_t is_last = 0u;
    if (lane == 0) {
      const uint32_t old = __hip_atomic_fetch_add(
          &tickets[ticket_idx], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
      if (old == static_cast<uint32_t>(kSplits - 1)) {
        __hip_atomic_store(&tickets[ticket_idx], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        is_last = 1u;
      }
    }
    is_last = __shfl(is_last, 0, 32);
    if (!is_last) continue;
    __threadfence();

    float global_max = -1e30f;
#pragma unroll
    for (int s = 0; s < kSplits; ++s) {
      const size_t idx = (static_cast<size_t>(s) * static_cast<size_t>(M) +
                          static_cast<size_t>(m)) * 32ULL + static_cast<size_t>(qh);
      const float pl = v_part_l[idx];
      const float pm = v_part_m[idx];
      if (pl > 0.0f && isfinite(pm)) {
        global_max = fmaxf(global_max, pm);
      }
    }

    float global_l = 0.0f;
    float ro0 = 0.0f, ro1 = 0.0f, ro2 = 0.0f, ro3 = 0.0f;
#pragma unroll
    for (int s = 0; s < kSplits; ++s) {
      const size_t idx = (static_cast<size_t>(s) * static_cast<size_t>(M) +
                          static_cast<size_t>(m)) * 32ULL + static_cast<size_t>(qh);
      const float pl = v_part_l[idx];
      const float pm = v_part_m[idx];
      if (pl <= 0.0f || !isfinite(pm)) continue;
      const float w = pl * exp2f(fmaxf(pm - global_max, -126.9f));
      global_l += w;
      const size_t po_off = idx * 128ULL + static_cast<size_t>(lane * 4);
      ro0 = fmaf(w, __half2float(__ushort_as_half(v_part_o[po_off + 0])), ro0);
      ro1 = fmaf(w, __half2float(__ushort_as_half(v_part_o[po_off + 1])), ro1);
      ro2 = fmaf(w, __half2float(__ushort_as_half(v_part_o[po_off + 2])), ro2);
      ro3 = fmaf(w, __half2float(__ushort_as_half(v_part_o[po_off + 3])), ro3);
    }

    const float inv_gl = (global_l > 0.0f) ? (1.0f / global_l) : 0.0f;
    const size_t q_off = (static_cast<size_t>(m) * 32ULL + static_cast<size_t>(qh)) * 128ULL +
                         static_cast<size_t>(lane * 4);
    const float vals[4] = {ro0 * inv_gl, ro1 * inv_gl, ro2 * inv_gl, ro3 * inv_gl};
    float y_vec[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float g   = Gate[q_off + j];
      const float sig = 1.0f / (1.0f + exp2f(-g * kLog2E));
      const float y   = vals[j] * sig;
      y_vec[j] = y;
      if (out_f32) out_f32[q_off + j] = y;
      if (out_f16) out_f16[q_off + j] = __half_as_ushort(__float2half(y));
    }
    if (out_q8 && out_q8_scale) {
      store_head128_q8_i8_packed_w32(y_vec, qh, m, M, lane, q_off, out_q8, out_q8_scale);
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
  constexpr float kLog2E = 1.44269504088896340736f;
  constexpr float kScale = 0.08838834764831845f * kLog2E;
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
    const float alpha = (isfinite(d_old) && d_old > -126.9f) ? exp2f(d_old) : 0.0f;
    const float p = (isfinite(d_cur) && d_cur > -126.9f) ? exp2f(d_cur) : 0.0f;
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
    uint16_t* __restrict__ out_f16,
    int8_t* __restrict__ out_q8 = nullptr,
    float* __restrict__ out_q8_scale = nullptr) {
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
    const float d_m = part_m[ml_idx] - global_max;
    const float w = (isfinite(d_m) && d_m > -126.9f) ? exp2f(d_m) : 0.0f;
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
  constexpr float kLog2E = 1.44269504088896340736f;
  float y_vec[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float g = Gate[q_off + j];
    const float sig = 1.0f / (1.0f + exp2f(-g * kLog2E));
    const float y = vals[j] * sig;
    y_vec[j] = y;
    if (out_f32) out_f32[q_off + j] = y;
    if (out_f16) out_f16[q_off + j] = __half_as_ushort(__float2half(y));
  }
  if (out_q8 && out_q8_scale) {
    store_head128_q8_i8_packed_w32(y_vec, qh, 0, 1, lane, q_off, out_q8, out_q8_scale);
  }
}

// Wave s11p46 Track 1 (opt-in STRATA_GLIMMER_SPLITK_SINGLE_LAUNCH=1, default OFF):
// Single-launch self-rearming atomic-counter Split-K decode merge for Q8_0 Global KV.
template <int kSplits = 4>
__global__ void __launch_bounds__(32) gqa_attn_q8_splitk_decode_single_launch_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ Gate,
    const uint8_t* __restrict__ k_cache_q8,
    const uint8_t* __restrict__ v_cache_q8,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    uint16_t* __restrict__ part_o,
    uint32_t* __restrict__ tickets,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    int start_pos,
    int kv_cap,
    const int32_t* __restrict__ d_pos_ptr,
    int8_t* __restrict__ out_q8 = nullptr,
    float* __restrict__ out_q8_scale = nullptr) {
  const int qh = static_cast<int>(blockIdx.x);
  const int split = static_cast<int>(blockIdx.y);
  const int lane = static_cast<int>(threadIdx.x);
  const int grp = lane >> 3;
  const int kvh = qh >> 4;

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
    part_o[po_off + 0] = 0u;
    part_o[po_off + 1] = 0u;
    part_o[po_off + 2] = 0u;
    part_o[po_off + 3] = 0u;
  } else {
    const size_t q_off = static_cast<size_t>(qh) * 128ULL + static_cast<size_t>(lane * 4);
    constexpr float kLog2E = 1.44269504088896340736f;
    constexpr float kScale = 0.08838834764831845f * kLog2E;
    const float4 qv = *reinterpret_cast<const float4*>(Q + q_off);
    const float q0 = qv.x * kScale;
    const float q1 = qv.y * kScale;
    const float q2 = qv.z * kScale;
    const float q3 = qv.w * kScale;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (int kp = k_start; kp < k_end; ++kp) {
      const size_t head_off = (static_cast<size_t>(kp) * 2ULL + static_cast<size_t>(kvh)) * 136ULL;
      const uint8_t* k_ptr = k_cache_q8 + head_off;
      const float dk = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(k_ptr)[grp]));
      const uint32_t k4 = reinterpret_cast<const uint32_t*>(k_ptr + 8)[lane];
      float dot = dk * (q0 * static_cast<float>(static_cast<int8_t>(k4 & 0xFFU)) +
                        q1 * static_cast<float>(static_cast<int8_t>((k4 >> 8) & 0xFFU)) +
                        q2 * static_cast<float>(static_cast<int8_t>((k4 >> 16) & 0xFFU)) +
                        q3 * static_cast<float>(static_cast<int8_t>((k4 >> 24) & 0xFFU)));
      dot = warp_sum32(dot);

      if (!isfinite(dot)) continue;
      const float new_max = fmaxf(m_max, dot);
      const float d_old = m_max - new_max;
      const float d_cur = dot - new_max;
      const float alpha = (isfinite(d_old) && d_old > -126.9f) ? exp2f(d_old) : 0.0f;
      const float p = (isfinite(d_cur) && d_cur > -126.9f) ? exp2f(d_cur) : 0.0f;
      l_sum = l_sum * alpha + p;
      o0 *= alpha; o1 *= alpha; o2 *= alpha; o3 *= alpha;
      m_max = new_max;

      if (p > 0.0f) {
        const uint8_t* v_ptr = v_cache_q8 + head_off;
        const float p_dv = p * __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(v_ptr)[grp]));
        const uint32_t v4 = reinterpret_cast<const uint32_t*>(v_ptr + 8)[lane];
        o0 = fmaf(p_dv, static_cast<float>(static_cast<int8_t>(v4 & 0xFFU)), o0);
        o1 = fmaf(p_dv, static_cast<float>(static_cast<int8_t>((v4 >> 8) & 0xFFU)), o1);
        o2 = fmaf(p_dv, static_cast<float>(static_cast<int8_t>((v4 >> 16) & 0xFFU)), o2);
        o3 = fmaf(p_dv, static_cast<float>(static_cast<int8_t>((v4 >> 24) & 0xFFU)), o3);
      }
    }

    const float inv_l = (l_sum > 0.0f && isfinite(l_sum)) ? (1.0f / l_sum) : 0.0f;
    if (lane == 0) {
      part_m[ml_idx] = m_max;
      part_l[ml_idx] = l_sum;
    }
    part_o[po_off + 0] = __half_as_ushort(__float2half(o0 * inv_l));
    part_o[po_off + 1] = __half_as_ushort(__float2half(o1 * inv_l));
    part_o[po_off + 2] = __half_as_ushort(__float2half(o2 * inv_l));
    part_o[po_off + 3] = __half_as_ushort(__float2half(o3 * inv_l));
  }

  __threadfence();
  uint32_t is_last = 0u;
  if (lane == 0) {
    const uint32_t old = __hip_atomic_fetch_add(
        &tickets[qh], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    if (old == static_cast<uint32_t>(kSplits - 1)) {
      __hip_atomic_store(&tickets[qh], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
      is_last = 1u;
    }
  }
  is_last = __shfl(is_last, 0, 32);
  if (!is_last) return;

  const volatile float* v_part_m = part_m;
  const volatile float* v_part_l = part_l;
  const volatile uint16_t* v_part_o = part_o;

  float global_max = -1e30f;
#pragma unroll
  for (int s = 0; s < kSplits; ++s) {
    const size_t idx = static_cast<size_t>(s) * 32ULL + static_cast<size_t>(qh);
    const float pl = v_part_l[idx];
    const float pm = v_part_m[idx];
    if (pl > 0.0f && isfinite(pm)) {
      global_max = fmaxf(global_max, pm);
    }
  }

  float global_l = 0.0f;
  float ro0 = 0.0f, ro1 = 0.0f, ro2 = 0.0f, ro3 = 0.0f;
#pragma unroll
  for (int s = 0; s < kSplits; ++s) {
    const size_t idx = static_cast<size_t>(s) * 32ULL + static_cast<size_t>(qh);
    const float pl = v_part_l[idx];
    const float pm = v_part_m[idx];
    if (pl <= 0.0f || !isfinite(pm)) continue;
    const float d_m = pm - global_max;
    const float w = pl * ((isfinite(d_m) && d_m > -126.9f) ? exp2f(d_m) : 0.0f);
    global_l += w;
    const size_t rpo_off = idx * 128ULL + static_cast<size_t>(lane * 4);
    ro0 = fmaf(w, __half2float(__ushort_as_half(v_part_o[rpo_off + 0])), ro0);
    ro1 = fmaf(w, __half2float(__ushort_as_half(v_part_o[rpo_off + 1])), ro1);
    ro2 = fmaf(w, __half2float(__ushort_as_half(v_part_o[rpo_off + 2])), ro2);
    ro3 = fmaf(w, __half2float(__ushort_as_half(v_part_o[rpo_off + 3])), ro3);
  }

  const float inv_gl = (global_l > 0.0f) ? (1.0f / global_l) : 0.0f;
  const size_t out_off = static_cast<size_t>(qh) * 128ULL + static_cast<size_t>(lane * 4);
  const float vals[4] = {ro0 * inv_gl, ro1 * inv_gl, ro2 * inv_gl, ro3 * inv_gl};
  constexpr float kLog2E = 1.44269504088896340736f;
  float y_vec[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float g = Gate[out_off + j];
    const float sig = 1.0f / (1.0f + exp2f(-g * kLog2E));
    const float y = vals[j] * sig;
    y_vec[j] = y;
    if (out_f32) out_f32[out_off + j] = y;
    if (out_f16) out_f16[out_off + j] = __half_as_ushort(__float2half(y));
  }
  if (out_q8 && out_q8_scale) {
    store_head128_q8_i8_packed_w32(y_vec, qh, 0, 1, lane, out_off, out_q8, out_q8_scale);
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
    float neg_log2_theta_div64,
    float eps,
    const int32_t* __restrict__ d_pos_ptr,
    const float* __restrict__ k_part,
    const float* __restrict__ v_part,
    int part_stride) {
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
  const size_t kv_elem_base = (static_cast<size_t>(m) * static_cast<size_t>(n_kv_heads) + static_cast<size_t>(hd)) * 128ULL;
  const size_t ps = static_cast<size_t>(part_stride);
  const bool use_k_part = (!is_q && k_part != nullptr && part_stride > 0);
  float x0 = use_k_part ? reduce4_det_f32(k_part, kv_elem_base + static_cast<size_t>(i0), ps) : vec[i0];
  float x1 = use_k_part ? reduce4_det_f32(k_part, kv_elem_base + static_cast<size_t>(i1), ps) : vec[i1];
  __shared__ float s_ss[2];
  float ss = warp_sum32(x0 * x0 + x1 * x1);
  if ((pair & 31) == 0) s_ss[pair >> 5] = ss;
  __syncthreads();
  const float inv = rsqrtf((s_ss[0] + s_ss[1]) * (1.0f / 128.0f) + eps);
  x0 *= inv * (nw ? nw[i0] : 1.0f);
  x1 *= inv * (nw ? nw[i1] : 1.0f);
  if (apply_rope) {
    const float freq = exp2f(neg_log2_theta_div64 * static_cast<float>(pair));
    const float ang = static_cast<float>(pos) * freq;
    float sn, cs;
    sincosf(ang, &sn, &cs);
    const float r0 = x0 * cs - x1 * sn;
    const float r1 = x0 * sn + x1 * cs;
    x0 = r0;
    x1 = r1;
  }
  if (is_q || k_tree_cache == nullptr) {
    vec[i0] = x0;
    vec[i1] = x1;
  }
  if (!is_q && k_tree_cache != nullptr && v_tree_cache != nullptr) {
    const int slot = tree_kv_base + m;
    const size_t base = (static_cast<size_t>(slot) * n_kv_heads + hd) * 128ULL;
    k_tree_cache[base + i0] = __half_as_ushort(__float2half(x0));
    k_tree_cache[base + i1] = __half_as_ushort(__float2half(x1));
    const bool use_v_part = (v_part != nullptr && part_stride > 0);
    const float v0 = use_v_part ? reduce4_det_f32(v_part, kv_elem_base + static_cast<size_t>(i0), ps)
                                : V[kv_elem_base + static_cast<size_t>(i0)];
    const float v1 = use_v_part ? reduce4_det_f32(v_part, kv_elem_base + static_cast<size_t>(i1), ps)
                                : V[kv_elem_base + static_cast<size_t>(i1)];
    v_tree_cache[base + i0] = __half_as_ushort(__float2half(v0));
    v_tree_cache[base + i1] = __half_as_ushort(__float2half(v1));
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
    float eps,
    const float* __restrict__ k_part,
    const float* __restrict__ v_part,
    int part_stride) {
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
  const size_t kv_elem_base = (static_cast<size_t>(m) * static_cast<size_t>(n_kv_heads) + static_cast<size_t>(hd)) * 128ULL;
  const size_t ps = static_cast<size_t>(part_stride);
  const bool use_k_part = (!is_q && k_part != nullptr && part_stride > 0);

  float x0 = use_k_part ? reduce4_det_f32(k_part, kv_elem_base + static_cast<size_t>(off + 0), ps) : vec[off + 0];
  float x1 = use_k_part ? reduce4_det_f32(k_part, kv_elem_base + static_cast<size_t>(off + 1), ps) : vec[off + 1];
  float x2 = use_k_part ? reduce4_det_f32(k_part, kv_elem_base + static_cast<size_t>(off + 2), ps) : vec[off + 2];
  float x3 = use_k_part ? reduce4_det_f32(k_part, kv_elem_base + static_cast<size_t>(off + 3), ps) : vec[off + 3];

  float ss = warp_sum32(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3);
  const float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);
  x0 *= inv * (nw ? nw[off + 0] : 1.0f);
  x1 *= inv * (nw ? nw[off + 1] : 1.0f);
  x2 *= inv * (nw ? nw[off + 2] : 1.0f);
  x3 *= inv * (nw ? nw[off + 3] : 1.0f);

  if (is_q || k_tree_cache_q8 == nullptr) {
    vec[off + 0] = x0;
    vec[off + 1] = x1;
    vec[off + 2] = x2;
    vec[off + 3] = x3;
  }

  if (!is_q && k_tree_cache_q8 != nullptr && v_tree_cache_q8 != nullptr) {
    const int slot = tree_kv_base + m;
    const size_t head_off = (static_cast<size_t>(slot) * n_kv_heads + hd) * 136ULL;
    quantize_store_head128_q8_w32(x0, x1, x2, x3, lane, k_tree_cache_q8 + head_off);
    const bool use_v_part = (v_part != nullptr && part_stride > 0);
    const float v0 = use_v_part ? reduce4_det_f32(v_part, kv_elem_base + static_cast<size_t>(off + 0), ps)
                                : V[kv_elem_base + static_cast<size_t>(off + 0)];
    const float v1 = use_v_part ? reduce4_det_f32(v_part, kv_elem_base + static_cast<size_t>(off + 1), ps)
                                : V[kv_elem_base + static_cast<size_t>(off + 1)];
    const float v2 = use_v_part ? reduce4_det_f32(v_part, kv_elem_base + static_cast<size_t>(off + 2), ps)
                                : V[kv_elem_base + static_cast<size_t>(off + 2)];
    const float v3 = use_v_part ? reduce4_det_f32(v_part, kv_elem_base + static_cast<size_t>(off + 3), ps)
                                : V[kv_elem_base + static_cast<size_t>(off + 3)];
    quantize_store_head128_q8_w32(v0, v1, v2, v3, lane, v_tree_cache_q8 + head_off);
  }
}

// FP16 SWA Tree-Masked GQA-16 Attention + Sigmoid Gate (M <= 16)
// One wave for short requests or a workgroup splitting the committed prefix.
template<int Waves = 1>
__global__ void __launch_bounds__(32 * Waves) gqa_attn_tree_gated_batched_kernel(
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
    const int32_t* __restrict__ d_pos_ptr,
    int8_t* __restrict__ out_q8 = nullptr, float* __restrict__ out_q8_scale = nullptr,
    int use_vec4 = 0) {
  if (use_vec4) {
    verify_w2::verify_vec4_attention<true, (Waves > 1)>(Q, Gate, k_cache, v_cache, out_f32, out_f16,
        base_pos_arg, is_swa, swa_window, kv_cap, d_pos_ptr,
        k_tree_cache, v_tree_cache, d_tree_depth, d_tree_masks);
    return;
  }
  verify_gated_attention<true, (Waves > 1)>(Q, Gate, k_cache, v_cache, out_f32, out_f16,
      base_pos_arg, is_swa, swa_window, kv_cap, d_pos_ptr, out_q8, out_q8_scale,
      k_tree_cache, v_tree_cache, d_tree_depth, d_tree_masks, tree_kv_base, M);
}

#ifdef STRATA_NATIVE_KFD_ONLY
template __global__ void gqa_attn_tree_gated_batched_kernel<1>(
    const float*, const float*, const uint16_t*, const uint16_t*, const uint16_t*, const uint16_t*,
    const int32_t*, const uint16_t*, float*, uint16_t*, int, int, int, int, int, int,
    const int32_t*, int8_t*, float*, int);
template __global__ void gqa_attn_tree_gated_batched_kernel<verify_w2::kAttentionWaves>(
    const float*, const float*, const uint16_t*, const uint16_t*, const uint16_t*, const uint16_t*,
    const int32_t*, const uint16_t*, float*, uint16_t*, int, int, int, int, int, int,
    const int32_t*, int8_t*, float*, int);
#endif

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
  if (base_pos < 0 || kv_cap <= 0) base_pos = 0;
  else if (base_pos > kv_cap) base_pos = kv_cap;

  constexpr float kLog2E = 1.44269504088896340736f;
  const size_t q_off = (static_cast<size_t>(m) * 32 + qh) * 128ULL + lane * 4;
  const float scale = 0.08838834764831845f * kLog2E;  // (1 / sqrt(128)) * log2(e)
  const float4 qv = *reinterpret_cast<const float4*>(Q + q_off);
  const float q0 = qv.x * scale;
  const float q1 = qv.y * scale;
  const float q2 = qv.z * scale;
  const float q3 = qv.w * scale;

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
    const float alpha = (isfinite(d_old) && d_old > -126.0f) ? exp2f(d_old) : 0.0f;
    const float p = (isfinite(d_cur) && d_cur > -126.0f) ? exp2f(d_cur) : 0.0f;
    l_sum = l_sum * alpha + p;
    o0 *= alpha; o1 *= alpha; o2 *= alpha; o3 *= alpha;
    m_max = new_max;

    if (p > 0.0f) {
      const uint8_t* v_ptr = v_cache_q8 + head_off;
      const float p_dv = p * __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(v_ptr)[grp]));
      const uint32_t v4 = reinterpret_cast<const uint32_t*>(v_ptr + 8)[lane];
      o0 = fmaf(p_dv, static_cast<float>(static_cast<int8_t>(v4 & 0xFFU)), o0);
      o1 = fmaf(p_dv, static_cast<float>(static_cast<int8_t>((v4 >> 8) & 0xFFU)), o1);
      o2 = fmaf(p_dv, static_cast<float>(static_cast<int8_t>((v4 >> 16) & 0xFFU)), o2);
      o3 = fmaf(p_dv, static_cast<float>(static_cast<int8_t>((v4 >> 24) & 0xFFU)), o3);
    }
  }

  // Phase 2: Masked tree nodes [0 .. M - 1]
  uint32_t active_mask = static_cast<uint32_t>(d_tree_masks[m]);
  if (M < 32) active_mask &= (M > 0) ? ((1u << M) - 1u) : 0u;
  while (active_mask != 0u) {
    const int c = __ffs(active_mask) - 1;
    active_mask &= active_mask - 1u;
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
    const float alpha = (isfinite(d_old) && d_old > -126.0f) ? exp2f(d_old) : 0.0f;
    const float p = (isfinite(d_cur) && d_cur > -126.0f) ? exp2f(d_cur) : 0.0f;
    l_sum = l_sum * alpha + p;
    o0 *= alpha; o1 *= alpha; o2 *= alpha; o3 *= alpha;
    m_max = new_max;

    if (p > 0.0f) {
      const uint8_t* v_ptr = v_tree_q8 + head_off;
      const float p_dv = p * __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(v_ptr)[grp]));
      const uint32_t v4 = reinterpret_cast<const uint32_t*>(v_ptr + 8)[lane];
      o0 = fmaf(p_dv, static_cast<float>(static_cast<int8_t>(v4 & 0xFFU)), o0);
      o1 = fmaf(p_dv, static_cast<float>(static_cast<int8_t>((v4 >> 8) & 0xFFU)), o1);
      o2 = fmaf(p_dv, static_cast<float>(static_cast<int8_t>((v4 >> 16) & 0xFFU)), o2);
      o3 = fmaf(p_dv, static_cast<float>(static_cast<int8_t>((v4 >> 24) & 0xFFU)), o3);
    }
  }

  const float inv_l = (l_sum > 0.0f && isfinite(l_sum)) ? (1.0f / l_sum) : 0.0f;
  const float4 gv = *reinterpret_cast<const float4*>(Gate + q_off);
  const float y0 = (o0 * inv_l) / (1.0f + exp2f(-gv.x * kLog2E));
  const float y1 = (o1 * inv_l) / (1.0f + exp2f(-gv.y * kLog2E));
  const float y2 = (o2 * inv_l) / (1.0f + exp2f(-gv.z * kLog2E));
  const float y3 = (o3 * inv_l) / (1.0f + exp2f(-gv.w * kLog2E));
  if (out_f32) {
    *reinterpret_cast<float4*>(out_f32 + q_off) = make_float4(y0, y1, y2, y3);
  }
  if (out_f16) {
    const __half2 h0 = __floats2half2_rn(y0, y1);
    const __half2 h1 = __floats2half2_rn(y2, y3);
    uint2 out_u2;
    out_u2.x = *reinterpret_cast<const uint32_t*>(&h0);
    out_u2.y = *reinterpret_cast<const uint32_t*>(&h1);
    *reinterpret_cast<uint2*>(out_f16 + q_off) = out_u2;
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
  const int dst_slot = glimmer_tree_store_slot(dst_pos, is_swa, kv_cap);
  if (dst_slot < 0) return;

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
  float best_v = -INFINITY;
  int32_t best_i = -1;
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
// 9d. Wave s11p45: Opt-in 256K Global Q4_0 KV Cache (72 B/head = 4x f16 scales + 64 B nibbles)
//     Inspired by vLLM PR #76050 (Muse-Glimmer-1.5-30B 13 Global layers with 4-bit KV = 18 KiB/64-tok/L).
//     1.889x smaller VRAM & bandwidth than Q8_0 (936 MiB vs 1,768 MiB at 256K).
// ============================================================================
__device__ __forceinline__ void quantize_store_head128_q4_w32(
    float x0, float x1, float x2, float x3, int lane, uint8_t* dst) {
  const int grp = lane >> 3;  // 0..3 (8 lanes = 32 contiguous elements)
  float amax = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
#pragma unroll
  for (int o = 4; o >= 1; o >>= 1) {
    amax = fmaxf(amax, __shfl_xor(amax, o, 8));
  }
  const float d = amax * (1.0f / 7.0f);
  const float inv_d = (amax > 0.0f) ? (7.0f / amax) : 0.0f;
  if ((lane & 7) == 0) {
    reinterpret_cast<uint16_t*>(dst)[grp] = __half_as_ushort(__float2half(d));
  }
  const uint32_t q0 = static_cast<uint32_t>(
      __float2int_rn(fminf(fmaxf(x0 * inv_d, -7.0f), 7.0f)) + 8);
  const uint32_t q1 = static_cast<uint32_t>(
      __float2int_rn(fminf(fmaxf(x1 * inv_d, -7.0f), 7.0f)) + 8);
  const uint32_t q2 = static_cast<uint32_t>(
      __float2int_rn(fminf(fmaxf(x2 * inv_d, -7.0f), 7.0f)) + 8);
  const uint32_t q3 = static_cast<uint32_t>(
      __float2int_rn(fminf(fmaxf(x3 * inv_d, -7.0f), 7.0f)) + 8);
  const uint16_t packed = static_cast<uint16_t>(
      (q0 & 0x0Fu) | ((q1 & 0x0Fu) << 4) | ((q2 & 0x0Fu) << 8) | ((q3 & 0x0Fu) << 12));
  reinterpret_cast<uint16_t*>(dst + 8)[lane] = packed;
}

__global__ void __launch_bounds__(32) qknorm_kvstore_q4_batched_kernel(
    float* __restrict__ Q,
    float* __restrict__ K,
    const float* __restrict__ V,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    uint8_t* __restrict__ k_cache_q4,
    uint8_t* __restrict__ v_cache_q4,
    int start_pos,
    int n_q_heads,
    int n_kv_heads,
    int kv_cap,
    float eps,
    const int32_t* __restrict__ d_pos_ptr,
    const float* __restrict__ k_part,
    const float* __restrict__ v_part,
    int part_stride) {
  const int h_idx = blockIdx.x;
  const int m = blockIdx.y;
  const int lane = threadIdx.x;  // 0..31 (4 contiguous elems per lane)
  const bool is_q = (h_idx < n_q_heads);
  const int hd = is_q ? h_idx : (h_idx - n_q_heads);
  const int pos = (d_pos_ptr ? *d_pos_ptr : start_pos) + m;

  float* vec = is_q
      ? (Q + (static_cast<size_t>(m) * n_q_heads + hd) * 128ULL)
      : (K + (static_cast<size_t>(m) * n_kv_heads + hd) * 128ULL);
  const float* nw = is_q ? q_norm : k_norm;
  const int d0 = lane * 4;
  const size_t kv_elem_base =
      (static_cast<size_t>(m) * static_cast<size_t>(n_kv_heads) + static_cast<size_t>(hd)) * 128ULL;
  const size_t ps = static_cast<size_t>(part_stride);
  const bool use_k_part = (!is_q && k_part != nullptr && part_stride > 0);
  float x0, x1, x2, x3;
  if (use_k_part) {
    x0 = reduce4_det_f32(k_part, kv_elem_base + static_cast<size_t>(d0 + 0), ps);
    x1 = reduce4_det_f32(k_part, kv_elem_base + static_cast<size_t>(d0 + 1), ps);
    x2 = reduce4_det_f32(k_part, kv_elem_base + static_cast<size_t>(d0 + 2), ps);
    x3 = reduce4_det_f32(k_part, kv_elem_base + static_cast<size_t>(d0 + 3), ps);
  } else {
    const float4 xv = *reinterpret_cast<const float4*>(vec + d0);
    x0 = xv.x; x1 = xv.y; x2 = xv.z; x3 = xv.w;
  }

  const float ss = warp_sum32(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3);
  const float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);
  if (nw) {
    const float4 wv = *reinterpret_cast<const float4*>(nw + d0);
    x0 *= inv * wv.x; x1 *= inv * wv.y; x2 *= inv * wv.z; x3 *= inv * wv.w;
  } else {
    x0 *= inv; x1 *= inv; x2 *= inv; x3 *= inv;
  }

  if (is_q || k_cache_q4 == nullptr) {
    *reinterpret_cast<float4*>(vec + d0) = make_float4(x0, x1, x2, x3);
  }

  if (!is_q && k_cache_q4 != nullptr && v_cache_q4 != nullptr && pos >= 0 && pos < kv_cap) {
    const size_t head_off = (static_cast<size_t>(pos) * n_kv_heads + hd) * 72ULL;
    quantize_store_head128_q4_w32(x0, x1, x2, x3, lane, k_cache_q4 + head_off);
    const bool use_v_part = (v_part != nullptr && part_stride > 0);
    float v0, v1, v2, v3;
    if (use_v_part) {
      v0 = reduce4_det_f32(v_part, kv_elem_base + static_cast<size_t>(d0 + 0), ps);
      v1 = reduce4_det_f32(v_part, kv_elem_base + static_cast<size_t>(d0 + 1), ps);
      v2 = reduce4_det_f32(v_part, kv_elem_base + static_cast<size_t>(d0 + 2), ps);
      v3 = reduce4_det_f32(v_part, kv_elem_base + static_cast<size_t>(d0 + 3), ps);
    } else {
      const float4 vv = *reinterpret_cast<const float4*>(V + kv_elem_base + static_cast<size_t>(d0));
      v0 = vv.x; v1 = vv.y; v2 = vv.z; v3 = vv.w;
    }
    quantize_store_head128_q4_w32(v0, v1, v2, v3, lane, v_cache_q4 + head_off);
  }
}

__global__ void __launch_bounds__(32) gqa_attn_causal_gated_q4_batched_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ Gate,
    const uint8_t* __restrict__ k_cache_q4,
    const uint8_t* __restrict__ v_cache_q4,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    int start_pos,
    int kv_cap,
    const int32_t* __restrict__ d_pos_ptr,
    int8_t* __restrict__ out_q8 = nullptr,
    float* __restrict__ out_q8_scale = nullptr) {
  const int qh = blockIdx.x;
  const int m = blockIdx.y;
  const int lane = threadIdx.x;
  const int grp = lane >> 3;
  const int kvh = qh >> 4;
  const int M_grid = gridDim.y;

  int pos = (d_pos_ptr ? *d_pos_ptr : start_pos) + m;
  if (pos >= kv_cap) pos = kv_cap - 1;
  const size_t q_off = (static_cast<size_t>(m) * 32 + qh) * 128ULL + lane * 4;
  const float scale = 0.08838834764831845f * strata::gfx1101::ext_wave5::kRcpLn2;
  const float4 qv = *reinterpret_cast<const float4*>(Q + q_off);
  const float q0 = qv.x * scale, q1 = qv.y * scale, q2 = qv.z * scale, q3 = qv.w * scale;

  float m_max = -1e30f, l_sum = 0.0f;
  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

  for (int kp = 0; kp <= pos; ++kp) {
    const size_t head_off = (static_cast<size_t>(kp) * 2 + kvh) * 72ULL;
    const uint8_t* k_ptr = k_cache_q4 + head_off;
    const float dk = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(k_ptr)[grp]));
    const uint32_t k4 = static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(k_ptr + 8)[lane]);
    const float k0 = static_cast<float>(static_cast<int>(k4 & 0x0Fu) - 8);
    const float k1 = static_cast<float>(static_cast<int>((k4 >> 4) & 0x0Fu) - 8);
    const float k2 = static_cast<float>(static_cast<int>((k4 >> 8) & 0x0Fu) - 8);
    const float k3 = static_cast<float>(static_cast<int>((k4 >> 12) & 0x0Fu) - 8);
    float dot = warp_sum32(dk * (q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3));

    if (!isfinite(dot)) continue;
    const float new_max = fmaxf(m_max, dot);
    const float d_old = m_max - new_max;
    const float d_cur = dot - new_max;
    const float alpha = (isfinite(d_old) && d_old > -126.0f) ? exp2f(d_old) : 0.0f;
    const float p = (isfinite(d_cur) && d_cur > -126.0f) ? exp2f(d_cur) : 0.0f;
    l_sum = l_sum * alpha + p;
    o0 *= alpha; o1 *= alpha; o2 *= alpha; o3 *= alpha;
    m_max = new_max;

    const uint8_t* v_ptr = v_cache_q4 + head_off;
    const float p_dv = p * __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(v_ptr)[grp]));
    const uint32_t v4 = static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(v_ptr + 8)[lane]);
    o0 = fmaf(p_dv, static_cast<float>(static_cast<int>(v4 & 0x0Fu) - 8), o0);
    o1 = fmaf(p_dv, static_cast<float>(static_cast<int>((v4 >> 4) & 0x0Fu) - 8), o1);
    o2 = fmaf(p_dv, static_cast<float>(static_cast<int>((v4 >> 8) & 0x0Fu) - 8), o2);
    o3 = fmaf(p_dv, static_cast<float>(static_cast<int>((v4 >> 12) & 0x0Fu) - 8), o3);
  }

  const float inv_l = (l_sum > 0.0f && isfinite(l_sum)) ? (1.0f / l_sum) : 0.0f;
  const float4 gv = *reinterpret_cast<const float4*>(Gate + q_off);
  const float r0 = (o0 * inv_l) / (1.0f + exp2f(-gv.x * kLog2E));
  const float r1 = (o1 * inv_l) / (1.0f + exp2f(-gv.y * kLog2E));
  const float r2 = (o2 * inv_l) / (1.0f + exp2f(-gv.z * kLog2E));
  const float r3 = (o3 * inv_l) / (1.0f + exp2f(-gv.w * kLog2E));
  if (out_f32) *reinterpret_cast<float4*>(out_f32 + q_off) = make_float4(r0, r1, r2, r3);
  if (out_f16) {
    const __half2 h0 = __floats2half2_rn(r0, r1);
    const __half2 h1 = __floats2half2_rn(r2, r3);
    uint2 u2;
    u2.x = *reinterpret_cast<const uint32_t*>(&h0);
    u2.y = *reinterpret_cast<const uint32_t*>(&h1);
    *reinterpret_cast<uint2*>(out_f16 + q_off) = u2;
  }
  if (out_q8 && out_q8_scale) {
    const float y_vec[4] = {r0, r1, r2, r3};
    store_head128_q8_i8_packed_w32(y_vec, qh, m, M_grid, lane, q_off, out_q8, out_q8_scale);
  }
}

#ifndef STRATA_NATIVE_KFD_ONLY
__global__ void __launch_bounds__(128) gqa_attn_flash2_q4_prefill_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ Gate,
    const uint8_t* __restrict__ k_cache_q4,
    const uint8_t* __restrict__ v_cache_q4,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    int M, int start_pos, int kv_cap,
    const int32_t* __restrict__ d_pos_ptr,
    int8_t* __restrict__ out_q8 = nullptr,
    float* __restrict__ out_q8_scale = nullptr) {
  constexpr int kBM = 16;
  constexpr int kBN = 64;
  constexpr int kHeadU32 = 18;  // 72 B / 4
  constexpr int kTileU32 = kBN * kHeadU32;
  __shared__ uint32_t s_k_u32[kTileU32];  // 4,608 B
  __shared__ uint32_t s_v_u32[kTileU32];  // 4,608 B (Total 9,216 B LDS -> 4+ CTAs/CU)

  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int grp = lane >> 3;
  const int qh = blockIdx.x * 4 + wave;
  const int kvh = blockIdx.x >> 2;
  const int m0 = blockIdx.y * kBM;
  const int m_cnt = (m0 + kBM <= M) ? kBM : (M - m0);
  if (m_cnt <= 0) return;

  const int base_pos = d_pos_ptr ? *d_pos_ptr : start_pos;
  int max_pos = base_pos + m0 + m_cnt - 1;
  if (max_pos >= kv_cap) max_pos = kv_cap - 1;
  const int total_kv = (max_pos >= 0) ? (max_pos + 1) : 0;

  const float scale = 0.08838834764831845f * strata::gfx1101::ext_wave5::kRcpLn2;

  float q0[kBM], q1[kBM], q2[kBM], q3[kBM];
  float m_max[kBM], l_sum[kBM];
  float o0[kBM], o1[kBM], o2[kBM], o3[kBM];
#pragma unroll
  for (int mi = 0; mi < kBM; ++mi) {
    if (mi < m_cnt) {
      const size_t q_off = (static_cast<size_t>(m0 + mi) * 32 + qh) * 128ULL + lane * 4;
      const float4 qv = *reinterpret_cast<const float4*>(Q + q_off);
      q0[mi] = qv.x * scale; q1[mi] = qv.y * scale; q2[mi] = qv.z * scale; q3[mi] = qv.w * scale;
    } else {
      q0[mi] = q1[mi] = q2[mi] = q3[mi] = 0.0f;
    }
    m_max[mi] = -1e30f; l_sum[mi] = 0.0f;
    o0[mi] = o1[mi] = o2[mi] = o3[mi] = 0.0f;
  }

  for (int kb = 0; kb < total_kv; kb += kBN) {
    const int k_tile_len = (kb + kBN <= total_kv) ? kBN : (total_kv - kb);
    for (int t = wave; t < k_tile_len; t += 4) {
      const int kp = kb + t;
      const size_t head_off = (static_cast<size_t>(kp) * 2 + kvh) * 72ULL;
      const uint32_t* k_src = reinterpret_cast<const uint32_t*>(k_cache_q4 + head_off);
      const uint32_t* v_src = reinterpret_cast<const uint32_t*>(v_cache_q4 + head_off);
      uint32_t* k_dst = s_k_u32 + t * kHeadU32;
      uint32_t* v_dst = s_v_u32 + t * kHeadU32;
      if (lane < kHeadU32) {
        k_dst[lane] = k_src[lane];
        v_dst[lane] = v_src[lane];
      }
    }
    __syncthreads();

    for (int t = 0; t < k_tile_len; ++t) {
      const int kp = kb + t;
      const uint8_t* k_ptr = reinterpret_cast<const uint8_t*>(s_k_u32 + t * kHeadU32);
      const uint8_t* v_ptr = reinterpret_cast<const uint8_t*>(s_v_u32 + t * kHeadU32);
      const float dk = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(k_ptr)[grp]));
      const uint32_t k4 = static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(k_ptr + 8)[lane]);
      const float k0 = dk * static_cast<float>(static_cast<int>(k4 & 0x0Fu) - 8);
      const float k1 = dk * static_cast<float>(static_cast<int>((k4 >> 4) & 0x0Fu) - 8);
      const float k2 = dk * static_cast<float>(static_cast<int>((k4 >> 8) & 0x0Fu) - 8);
      const float k3 = dk * static_cast<float>(static_cast<int>((k4 >> 12) & 0x0Fu) - 8);

      const float dv = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(v_ptr)[grp]));
      const uint32_t v4 = static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(v_ptr + 8)[lane]);
      const float v0 = dv * static_cast<float>(static_cast<int>(v4 & 0x0Fu) - 8);
      const float v1 = dv * static_cast<float>(static_cast<int>((v4 >> 4) & 0x0Fu) - 8);
      const float v2 = dv * static_cast<float>(static_cast<int>((v4 >> 8) & 0x0Fu) - 8);
      const float v3 = dv * static_cast<float>(static_cast<int>((v4 >> 12) & 0x0Fu) - 8);

#pragma unroll
      for (int mi = 0; mi < kBM; ++mi) {
        if (mi >= m_cnt) break;
        const int pos_m = base_pos + m0 + mi;
        if (kp > pos_m) continue;
        float dot = warp_sum32(q0[mi] * k0 + q1[mi] * k1 + q2[mi] * k2 + q3[mi] * k3);
        if (!isfinite(dot)) continue;
        const float new_max = fmaxf(m_max[mi], dot);
        const float alpha = strata::gfx1101::ext_wave5::safe_exp2_decay(
            m_max[mi], new_max, isfinite(m_max[mi]) && (m_max[mi] - new_max) > -126.0f);
        const float p = strata::gfx1101::ext_wave5::safe_exp2_decay(
            dot, new_max, (dot - new_max) > -126.0f);
        l_sum[mi] = l_sum[mi] * alpha + p;
        o0[mi] *= alpha;
        o1[mi] *= alpha;
        o2[mi] *= alpha;
        o3[mi] *= alpha;
        if (p > 0.0f) {
          o0[mi] = fmaf(p, v0, o0[mi]);
          o1[mi] = fmaf(p, v1, o1[mi]);
          o2[mi] = fmaf(p, v2, o2[mi]);
          o3[mi] = fmaf(p, v3, o3[mi]);
        }
        m_max[mi] = new_max;
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int mi = 0; mi < kBM; ++mi) {
    if (mi >= m_cnt) break;
    const size_t q_off = (static_cast<size_t>(m0 + mi) * 32 + qh) * 128ULL + lane * 4;
    const float inv_l = (l_sum[mi] > 0.0f && isfinite(l_sum[mi])) ? (1.0f / l_sum[mi]) : 0.0f;
    const float4 gv = *reinterpret_cast<const float4*>(Gate + q_off);
    const float r0 = (o0[mi] * inv_l) / (1.0f + exp2f(-gv.x * kLog2E));
    const float r1 = (o1[mi] * inv_l) / (1.0f + exp2f(-gv.y * kLog2E));
    const float r2 = (o2[mi] * inv_l) / (1.0f + exp2f(-gv.z * kLog2E));
    const float r3 = (o3[mi] * inv_l) / (1.0f + exp2f(-gv.w * kLog2E));
    if (out_f32) *reinterpret_cast<float4*>(out_f32 + q_off) = make_float4(r0, r1, r2, r3);
    if (out_f16) {
      const __half2 h0 = __floats2half2_rn(r0, r1);
      const __half2 h1 = __floats2half2_rn(r2, r3);
      uint2 u2;
      u2.x = *reinterpret_cast<const uint32_t*>(&h0);
      u2.y = *reinterpret_cast<const uint32_t*>(&h1);
      *reinterpret_cast<uint2*>(out_f16 + q_off) = u2;
    }
    if (out_q8 && out_q8_scale) {
      const float y_vec[4] = {r0, r1, r2, r3};
      store_head128_q8_i8_packed_w32(y_vec, qh, m0 + mi, M, lane, q_off, out_q8, out_q8_scale);
    }
  }
}

template <int kSplits = 4>
__global__ void __launch_bounds__(128) gqa_attn_flash2_q4_verify_splitk_kernel(
    const float* __restrict__ Q,
    const uint8_t* __restrict__ k_cache_q4,
    const uint8_t* __restrict__ v_cache_q4,
    uint16_t* __restrict__ part_o,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    int M, int start_pos, int kv_cap,
    const int32_t* __restrict__ d_pos_ptr) {
  constexpr int kBM = 16;
  constexpr int kBN = 64;
  constexpr int kHeadU32 = 18;
  constexpr int kTileU32 = kBN * kHeadU32;
  __shared__ uint32_t s_k_u32[kTileU32];
  __shared__ uint32_t s_v_u32[kTileU32];

  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int grp = lane >> 3;
  const int qh = blockIdx.x * 4 + wave;
  const int kvh = blockIdx.x >> 2;
  const int split = blockIdx.z;

  const int base_pos = d_pos_ptr ? *d_pos_ptr : start_pos;
  int max_pos = base_pos + M - 1;
  if (max_pos >= kv_cap) max_pos = kv_cap - 1;
  const int total_kv = (max_pos >= 0) ? (max_pos + 1) : 0;
  const int total_tiles = (total_kv + kBN - 1) / kBN;
  const int tiles_per_split = (total_tiles + kSplits - 1) / kSplits;
  const int tile_start = split * tiles_per_split;
  const int tile_end = (tile_start + tiles_per_split < total_tiles) ? (tile_start + tiles_per_split) : total_tiles;

  const float scale = 0.08838834764831845f * strata::gfx1101::ext_wave5::kRcpLn2;

  float q0[kBM], q1[kBM], q2[kBM], q3[kBM];
  float m_max[kBM], l_sum[kBM];
  float o0[kBM], o1[kBM], o2[kBM], o3[kBM];
#pragma unroll
  for (int mi = 0; mi < kBM; ++mi) {
    if (mi < M) {
      const size_t q_off = (static_cast<size_t>(mi) * 32 + qh) * 128ULL + lane * 4;
      const float4 qv = *reinterpret_cast<const float4*>(Q + q_off);
      q0[mi] = qv.x * scale; q1[mi] = qv.y * scale; q2[mi] = qv.z * scale; q3[mi] = qv.w * scale;
    } else {
      q0[mi] = q1[mi] = q2[mi] = q3[mi] = 0.0f;
    }
    m_max[mi] = -1e30f; l_sum[mi] = 0.0f;
    o0[mi] = o1[mi] = o2[mi] = o3[mi] = 0.0f;
  }

  for (int ti = tile_start; ti < tile_end; ++ti) {
    const int kb = ti * kBN;
    const int k_tile_len = (kb + kBN <= total_kv) ? kBN : (total_kv - kb);
    for (int t = wave; t < k_tile_len; t += 4) {
      const int kp = kb + t;
      const size_t head_off = (static_cast<size_t>(kp) * 2 + kvh) * 72ULL;
      const uint32_t* k_src = reinterpret_cast<const uint32_t*>(k_cache_q4 + head_off);
      const uint32_t* v_src = reinterpret_cast<const uint32_t*>(v_cache_q4 + head_off);
      uint32_t* k_dst = s_k_u32 + t * kHeadU32;
      uint32_t* v_dst = s_v_u32 + t * kHeadU32;
      if (lane < kHeadU32) {
        k_dst[lane] = k_src[lane];
        v_dst[lane] = v_src[lane];
      }
    }
    __syncthreads();

    for (int t = 0; t < k_tile_len; ++t) {
      const int kp = kb + t;
      const uint8_t* k_ptr = reinterpret_cast<const uint8_t*>(s_k_u32 + t * kHeadU32);
      const uint8_t* v_ptr = reinterpret_cast<const uint8_t*>(s_v_u32 + t * kHeadU32);
      const float dk = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(k_ptr)[grp]));
      const uint32_t k4 = static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(k_ptr + 8)[lane]);
      const float k0 = dk * static_cast<float>(static_cast<int>(k4 & 0x0Fu) - 8);
      const float k1 = dk * static_cast<float>(static_cast<int>((k4 >> 4) & 0x0Fu) - 8);
      const float k2 = dk * static_cast<float>(static_cast<int>((k4 >> 8) & 0x0Fu) - 8);
      const float k3 = dk * static_cast<float>(static_cast<int>((k4 >> 12) & 0x0Fu) - 8);

      const float dv = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(v_ptr)[grp]));
      const uint32_t v4 = static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(v_ptr + 8)[lane]);
      const float v0 = dv * static_cast<float>(static_cast<int>(v4 & 0x0Fu) - 8);
      const float v1 = dv * static_cast<float>(static_cast<int>((v4 >> 4) & 0x0Fu) - 8);
      const float v2 = dv * static_cast<float>(static_cast<int>((v4 >> 8) & 0x0Fu) - 8);
      const float v3 = dv * static_cast<float>(static_cast<int>((v4 >> 12) & 0x0Fu) - 8);

#pragma unroll
      for (int mi = 0; mi < kBM; ++mi) {
        if (mi >= M) break;
        const int pos_m = base_pos + mi;
        if (kp > pos_m) continue;
        float dot = warp_sum32(q0[mi] * k0 + q1[mi] * k1 + q2[mi] * k2 + q3[mi] * k3);
        if (!isfinite(dot)) continue;
        const float new_max = fmaxf(m_max[mi], dot);
        const float alpha = strata::gfx1101::ext_wave5::safe_exp2_decay(
            m_max[mi], new_max, isfinite(m_max[mi]) && (m_max[mi] - new_max) > -126.0f);
        const float p = strata::gfx1101::ext_wave5::safe_exp2_decay(
            dot, new_max, (dot - new_max) > -126.0f);
        l_sum[mi] = l_sum[mi] * alpha + p;
        o0[mi] *= alpha;
        o1[mi] *= alpha;
        o2[mi] *= alpha;
        o3[mi] *= alpha;
        if (p > 0.0f) {
          o0[mi] = fmaf(p, v0, o0[mi]);
          o1[mi] = fmaf(p, v1, o1[mi]);
          o2[mi] = fmaf(p, v2, o2[mi]);
          o3[mi] = fmaf(p, v3, o3[mi]);
        }
        m_max[mi] = new_max;
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int mi = 0; mi < kBM; ++mi) {
    if (mi >= M) break;
    const size_t ml_idx = (static_cast<size_t>(split) * 16ULL + static_cast<size_t>(mi)) * 32ULL + qh;
    if (lane == 0) {
      part_m[ml_idx] = m_max[mi];
      part_l[ml_idx] = l_sum[mi];
    }
    const float inv_l = (l_sum[mi] > 0.0f && isfinite(l_sum[mi])) ? (1.0f / l_sum[mi]) : 0.0f;
    const size_t po_off = ml_idx * 128ULL + static_cast<size_t>(lane * 4);
    const __half2 h0 = __floats2half2_rn(o0[mi] * inv_l, o1[mi] * inv_l);
    const __half2 h1 = __floats2half2_rn(o2[mi] * inv_l, o3[mi] * inv_l);
    uint2 u2;
    u2.x = *reinterpret_cast<const uint32_t*>(&h0);
    u2.y = *reinterpret_cast<const uint32_t*>(&h1);
    *reinterpret_cast<uint2*>(part_o + po_off) = u2;
  }
}

// Wave s11p47 Track 7: Single-launch FlashAttention-2 Q4_0 Verify Split-K (M<=16)
template <int kSplits = 4>
__global__ void __launch_bounds__(128) gqa_attn_flash2_q4_verify_splitk_single_launch_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ Gate,
    const uint8_t* __restrict__ k_cache_q4,
    const uint8_t* __restrict__ v_cache_q4,
    uint16_t* __restrict__ part_o,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    uint32_t* __restrict__ tickets,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    int M, int start_pos, int kv_cap,
    const int32_t* __restrict__ d_pos_ptr,
    int8_t* __restrict__ out_q8 = nullptr,
    float* __restrict__ out_q8_scale = nullptr) {
  constexpr int kBM = 16;
  constexpr int kBN = 64;
  constexpr int kHeadU32 = 18;
  constexpr int kTileU32 = kBN * kHeadU32;
  __shared__ uint32_t s_k_u32[kTileU32];
  __shared__ uint32_t s_v_u32[kTileU32];

  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int grp = lane >> 3;
  const int qh = blockIdx.x * 4 + wave;
  const int kvh = blockIdx.x >> 2;
  const int split = blockIdx.z;

  const int base_pos = d_pos_ptr ? *d_pos_ptr : start_pos;
  int max_pos = base_pos + M - 1;
  if (max_pos >= kv_cap) max_pos = kv_cap - 1;
  const int total_kv = (max_pos >= 0) ? (max_pos + 1) : 0;
  const int total_tiles = (total_kv + kBN - 1) / kBN;
  const int tiles_per_split = (total_tiles + kSplits - 1) / kSplits;
  const int tile_start = split * tiles_per_split;
  const int tile_end = (tile_start + tiles_per_split < total_tiles) ? (tile_start + tiles_per_split) : total_tiles;

  const float scale = 0.08838834764831845f * strata::gfx1101::ext_wave5::kRcpLn2;

  float q0[kBM], q1[kBM], q2[kBM], q3[kBM];
  float m_max[kBM], l_sum[kBM];
  float o0[kBM], o1[kBM], o2[kBM], o3[kBM];
#pragma unroll
  for (int mi = 0; mi < kBM; ++mi) {
    if (mi < M) {
      const size_t q_off = (static_cast<size_t>(mi) * 32 + qh) * 128ULL + lane * 4;
      const float4 qv = *reinterpret_cast<const float4*>(Q + q_off);
      q0[mi] = qv.x * scale; q1[mi] = qv.y * scale; q2[mi] = qv.z * scale; q3[mi] = qv.w * scale;
    } else {
      q0[mi] = q1[mi] = q2[mi] = q3[mi] = 0.0f;
    }
    m_max[mi] = -1e30f; l_sum[mi] = 0.0f;
    o0[mi] = o1[mi] = o2[mi] = o3[mi] = 0.0f;
  }

  for (int ti = tile_start; ti < tile_end; ++ti) {
    const int k_base = ti * kBN;
    const int tile_len = (k_base + kBN <= total_kv) ? kBN : (total_kv - k_base);
    for (int idx = tid; idx < tile_len * kHeadU32; idx += 128) {
      const int tk = idx / kHeadU32;
      const int u = idx - tk * kHeadU32;
      const size_t head_off = (static_cast<size_t>(k_base + tk) * 2 + kvh) * 72ULL;
      s_k_u32[idx] = reinterpret_cast<const uint32_t*>(k_cache_q4 + head_off)[u];
      s_v_u32[idx] = reinterpret_cast<const uint32_t*>(v_cache_q4 + head_off)[u];
    }
    __syncthreads();

    for (int tk = 0; tk < tile_len; ++tk) {
      const int kp = k_base + tk;
      const uint32_t* k_w = s_k_u32 + tk * kHeadU32;
      const float dk = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(k_w)[grp]));
      const uint16_t k16 = reinterpret_cast<const uint16_t*>(k_w + 2)[lane];
      const float k0 = dk * static_cast<float>(static_cast<int>(k16 & 0xFU) - 8);
      const float k1 = dk * static_cast<float>(static_cast<int>((k16 >> 4) & 0xFU) - 8);
      const float k2 = dk * static_cast<float>(static_cast<int>((k16 >> 8) & 0xFU) - 8);
      const float k3 = dk * static_cast<float>(static_cast<int>((k16 >> 12) & 0xFU) - 8);

      const uint32_t* v_w = s_v_u32 + tk * kHeadU32;
      const float dv = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(v_w)[grp]));
      const uint16_t v16 = reinterpret_cast<const uint16_t*>(v_w + 2)[lane];
      const float v0 = dv * static_cast<float>(static_cast<int>(v16 & 0xFU) - 8);
      const float v1 = dv * static_cast<float>(static_cast<int>((v16 >> 4) & 0xFU) - 8);
      const float v2 = dv * static_cast<float>(static_cast<int>((v16 >> 8) & 0xFU) - 8);
      const float v3 = dv * static_cast<float>(static_cast<int>((v16 >> 12) & 0xFU) - 8);

#pragma unroll
      for (int mi = 0; mi < kBM; ++mi) {
        if (mi >= M) break;
        const int q_pos = base_pos + mi;
        if (kp > q_pos) continue;
        float dot = warp_sum32(q0[mi] * k0 + q1[mi] * k1 + q2[mi] * k2 + q3[mi] * k3);
        if (!isfinite(dot)) continue;
        const float new_max = fmaxf(m_max[mi], dot);
        const float alpha = strata::gfx1101::ext_wave5::safe_exp2_decay(
            m_max[mi], new_max, isfinite(m_max[mi]) && (m_max[mi] - new_max) > -126.0f);
        const float p = strata::gfx1101::ext_wave5::safe_exp2_decay(
            dot, new_max, (dot - new_max) > -126.0f);
        l_sum[mi] = l_sum[mi] * alpha + p;
        o0[mi] *= alpha; o1[mi] *= alpha; o2[mi] *= alpha; o3[mi] *= alpha;
        if (p > 0.0f) {
          o0[mi] = fmaf(p, v0, o0[mi]);
          o1[mi] = fmaf(p, v1, o1[mi]);
          o2[mi] = fmaf(p, v2, o2[mi]);
          o3[mi] = fmaf(p, v3, o3[mi]);
        }
        m_max[mi] = new_max;
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int mi = 0; mi < kBM; ++mi) {
    if (mi >= M) break;
    const size_t ml_idx = (static_cast<size_t>(split) * static_cast<size_t>(M) + static_cast<size_t>(mi)) * 32ULL + qh;
    if (lane == 0) {
      part_m[ml_idx] = m_max[mi];
      part_l[ml_idx] = l_sum[mi];
    }
    const float inv_l = (l_sum[mi] > 0.0f && isfinite(l_sum[mi])) ? (1.0f / l_sum[mi]) : 0.0f;
    const size_t po_off = ml_idx * 128ULL + static_cast<size_t>(lane * 4);
    const __half2 h0 = __floats2half2_rn(o0[mi] * inv_l, o1[mi] * inv_l);
    const __half2 h1 = __floats2half2_rn(o2[mi] * inv_l, o3[mi] * inv_l);
    uint2 u2;
    u2.x = *reinterpret_cast<const uint32_t*>(&h0);
    u2.y = *reinterpret_cast<const uint32_t*>(&h1);
    *reinterpret_cast<uint2*>(part_o + po_off) = u2;
  }

  __threadfence();
  const volatile float* v_part_m = part_m;
  const volatile float* v_part_l = part_l;
  const volatile uint16_t* v_part_o = part_o;

#pragma unroll
  for (int mi = 0; mi < kBM; ++mi) {
    if (mi >= M) break;
    const size_t ticket_idx = static_cast<size_t>(mi) * 32ULL + static_cast<size_t>(qh);
    uint32_t is_last = 0u;
    if (lane == 0) {
      const uint32_t old = __hip_atomic_fetch_add(
          &tickets[ticket_idx], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
      if (old == static_cast<uint32_t>(kSplits - 1)) {
        __hip_atomic_store(&tickets[ticket_idx], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        is_last = 1u;
      }
    }
    is_last = __shfl(is_last, 0, 32);
    if (!is_last) continue;
    __threadfence();

    float global_max = -1e30f;
#pragma unroll
    for (int s = 0; s < kSplits; ++s) {
      const size_t idx = (static_cast<size_t>(s) * static_cast<size_t>(M) +
                          static_cast<size_t>(mi)) * 32ULL + static_cast<size_t>(qh);
      const float pl = v_part_l[idx];
      const float pm = v_part_m[idx];
      if (pl > 0.0f && isfinite(pm)) {
        global_max = fmaxf(global_max, pm);
      }
    }

    float global_l = 0.0f;
    float ro0 = 0.0f, ro1 = 0.0f, ro2 = 0.0f, ro3 = 0.0f;
#pragma unroll
    for (int s = 0; s < kSplits; ++s) {
      const size_t idx = (static_cast<size_t>(s) * static_cast<size_t>(M) +
                          static_cast<size_t>(mi)) * 32ULL + static_cast<size_t>(qh);
      const float pl = v_part_l[idx];
      const float pm = v_part_m[idx];
      if (pl <= 0.0f || !isfinite(pm)) continue;
      const float w = pl * exp2f(fmaxf(pm - global_max, -126.9f));
      global_l += w;
      const size_t po_off = idx * 128ULL + static_cast<size_t>(lane * 4);
      ro0 = fmaf(w, __half2float(__ushort_as_half(v_part_o[po_off + 0])), ro0);
      ro1 = fmaf(w, __half2float(__ushort_as_half(v_part_o[po_off + 1])), ro1);
      ro2 = fmaf(w, __half2float(__ushort_as_half(v_part_o[po_off + 2])), ro2);
      ro3 = fmaf(w, __half2float(__ushort_as_half(v_part_o[po_off + 3])), ro3);
    }

    const float inv_gl = (global_l > 0.0f) ? (1.0f / global_l) : 0.0f;
    const size_t q_off = (static_cast<size_t>(mi) * 32ULL + static_cast<size_t>(qh)) * 128ULL +
                         static_cast<size_t>(lane * 4);
    const float vals[4] = {ro0 * inv_gl, ro1 * inv_gl, ro2 * inv_gl, ro3 * inv_gl};
    float y_vec[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float g   = Gate[q_off + j];
      const float sig = 1.0f / (1.0f + exp2f(-g * kLog2E));
      const float y   = vals[j] * sig;
      y_vec[j] = y;
      if (out_f32) out_f32[q_off + j] = y;
      if (out_f16) out_f16[q_off + j] = __half_as_ushort(__float2half(y));
    }
    if (out_q8 && out_q8_scale) {
      store_head128_q8_i8_packed_w32(y_vec, qh, mi, M, lane, q_off, out_q8, out_q8_scale);
    }
  }
}
#endif  // !STRATA_NATIVE_KFD_ONLY

template <int kSplits = 4>
__global__ void __launch_bounds__(32) gqa_attn_q4_splitk_decode_kernel(
    const float* __restrict__ Q,
    const uint8_t* __restrict__ k_cache_q4,
    const uint8_t* __restrict__ v_cache_q4,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int start_pos,
    int kv_cap,
    const int32_t* __restrict__ d_pos_ptr) {
  const int qh = blockIdx.x;
  const int split = blockIdx.y;
  const int lane = threadIdx.x;
  const int grp = lane >> 3;
  const int kvh = qh >> 4;

  int pos = d_pos_ptr ? *d_pos_ptr : start_pos;
  if (pos >= kv_cap) pos = kv_cap - 1;
  const int total_len = (pos >= 0) ? (pos + 1) : 0;
  const int chunk = (total_len + kSplits - 1) / kSplits;
  const int k_start = split * chunk;
  const int k_end = (k_start + chunk < total_len) ? (k_start + chunk) : total_len;

  const size_t ml_idx = static_cast<size_t>(split) * 32ULL + static_cast<size_t>(qh);
  const size_t po_off = ml_idx * 128ULL + static_cast<size_t>(lane * 4);
  if (k_start >= k_end) {
    if (lane == 0) { part_m[ml_idx] = -1e30f; part_l[ml_idx] = 0.0f; }
    *reinterpret_cast<float4*>(part_o + po_off) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    return;
  }

  const size_t q_off = static_cast<size_t>(qh) * 128ULL + static_cast<size_t>(lane * 4);
  constexpr float kLog2E = 1.44269504088896340736f;
  constexpr float kScale = 0.08838834764831845f * kLog2E;
  const float4 qv = *reinterpret_cast<const float4*>(Q + q_off);
  const float q0 = qv.x * kScale, q1 = qv.y * kScale, q2 = qv.z * kScale, q3 = qv.w * kScale;

  float m_max = -1e30f, l_sum = 0.0f;
  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

  for (int kp = k_start; kp < k_end; ++kp) {
    const size_t head_off = (static_cast<size_t>(kp) * 2ULL + static_cast<size_t>(kvh)) * 72ULL;
    const uint8_t* k_ptr = k_cache_q4 + head_off;
    const float dk = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(k_ptr)[grp]));
    const uint32_t k4 = static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(k_ptr + 8)[lane]);
    const float k0 = static_cast<float>(static_cast<int>(k4 & 0x0Fu) - 8);
    const float k1 = static_cast<float>(static_cast<int>((k4 >> 4) & 0x0Fu) - 8);
    const float k2 = static_cast<float>(static_cast<int>((k4 >> 8) & 0x0Fu) - 8);
    const float k3 = static_cast<float>(static_cast<int>((k4 >> 12) & 0x0Fu) - 8);
    float dot = warp_sum32(dk * (q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3));

    if (!isfinite(dot)) continue;
    const float new_max = fmaxf(m_max, dot);
    const float d_old = m_max - new_max;
    const float d_cur = dot - new_max;
    const float alpha = (isfinite(d_old) && d_old > -126.9f) ? exp2f(d_old) : 0.0f;
    const float p = (isfinite(d_cur) && d_cur > -126.9f) ? exp2f(d_cur) : 0.0f;
    l_sum = l_sum * alpha + p;
    o0 *= alpha; o1 *= alpha; o2 *= alpha; o3 *= alpha;
    m_max = new_max;

    const uint8_t* v_ptr = v_cache_q4 + head_off;
    const float p_dv = p * __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(v_ptr)[grp]));
    const uint32_t v4 = static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(v_ptr + 8)[lane]);
    o0 = fmaf(p_dv, static_cast<float>(static_cast<int>(v4 & 0x0Fu) - 8), o0);
    o1 = fmaf(p_dv, static_cast<float>(static_cast<int>((v4 >> 4) & 0x0Fu) - 8), o1);
    o2 = fmaf(p_dv, static_cast<float>(static_cast<int>((v4 >> 8) & 0x0Fu) - 8), o2);
    o3 = fmaf(p_dv, static_cast<float>(static_cast<int>((v4 >> 12) & 0x0Fu) - 8), o3);
  }

  if (lane == 0) { part_m[ml_idx] = m_max; part_l[ml_idx] = l_sum; }
  *reinterpret_cast<float4*>(part_o + po_off) = make_float4(o0, o1, o2, o3);
}

// Wave s11p46 Track 1 (opt-in STRATA_GLIMMER_SPLITK_SINGLE_LAUNCH=1, default OFF):
// Single-launch self-rearming atomic-counter Split-K decode merge for Q4_0 Global KV.
template <int kSplits = 4>
__global__ void __launch_bounds__(32) gqa_attn_q4_splitk_decode_single_launch_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ Gate,
    const uint8_t* __restrict__ k_cache_q4,
    const uint8_t* __restrict__ v_cache_q4,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    uint16_t* __restrict__ part_o,
    uint32_t* __restrict__ tickets,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    int start_pos,
    int kv_cap,
    const int32_t* __restrict__ d_pos_ptr,
    int8_t* __restrict__ out_q8 = nullptr,
    float* __restrict__ out_q8_scale = nullptr) {
  const int qh = static_cast<int>(blockIdx.x);
  const int split = static_cast<int>(blockIdx.y);
  const int lane = static_cast<int>(threadIdx.x);
  const int grp = lane >> 3;
  const int kvh = qh >> 4;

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
    part_o[po_off + 0] = 0u;
    part_o[po_off + 1] = 0u;
    part_o[po_off + 2] = 0u;
    part_o[po_off + 3] = 0u;
  } else {
    const size_t q_off = static_cast<size_t>(qh) * 128ULL + static_cast<size_t>(lane * 4);
    constexpr float kLog2E = 1.44269504088896340736f;
    constexpr float kScale = 0.08838834764831845f * kLog2E;
    const float4 qv = *reinterpret_cast<const float4*>(Q + q_off);
    const float q0 = qv.x * kScale;
    const float q1 = qv.y * kScale;
    const float q2 = qv.z * kScale;
    const float q3 = qv.w * kScale;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (int kp = k_start; kp < k_end; ++kp) {
      const size_t head_off = (static_cast<size_t>(kp) * 2ULL + static_cast<size_t>(kvh)) * 72ULL;
      const uint8_t* k_ptr = k_cache_q4 + head_off;
      const float dk = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(k_ptr)[grp]));
      const uint32_t k4 = static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(k_ptr + 8)[lane]);
      const float k0 = static_cast<float>(static_cast<int>(k4 & 0x0Fu) - 8);
      const float k1 = static_cast<float>(static_cast<int>((k4 >> 4) & 0x0Fu) - 8);
      const float k2 = static_cast<float>(static_cast<int>((k4 >> 8) & 0x0Fu) - 8);
      const float k3 = static_cast<float>(static_cast<int>((k4 >> 12) & 0x0Fu) - 8);
      float dot = warp_sum32(dk * (q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3));

      if (!isfinite(dot)) continue;
      const float new_max = fmaxf(m_max, dot);
      const float d_old = m_max - new_max;
      const float d_cur = dot - new_max;
      const float alpha = (isfinite(d_old) && d_old > -126.9f) ? exp2f(d_old) : 0.0f;
      const float p = (isfinite(d_cur) && d_cur > -126.9f) ? exp2f(d_cur) : 0.0f;
      l_sum = l_sum * alpha + p;
      o0 *= alpha; o1 *= alpha; o2 *= alpha; o3 *= alpha;
      m_max = new_max;

      if (p > 0.0f) {
        const uint8_t* v_ptr = v_cache_q4 + head_off;
        const float p_dv = p * __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(v_ptr)[grp]));
        const uint32_t v4 = static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(v_ptr + 8)[lane]);
        o0 = fmaf(p_dv, static_cast<float>(static_cast<int>(v4 & 0x0Fu) - 8), o0);
        o1 = fmaf(p_dv, static_cast<float>(static_cast<int>((v4 >> 4) & 0x0Fu) - 8), o1);
        o2 = fmaf(p_dv, static_cast<float>(static_cast<int>((v4 >> 8) & 0x0Fu) - 8), o2);
        o3 = fmaf(p_dv, static_cast<float>(static_cast<int>((v4 >> 12) & 0x0Fu) - 8), o3);
      }
    }

    const float inv_l = (l_sum > 0.0f && isfinite(l_sum)) ? (1.0f / l_sum) : 0.0f;
    if (lane == 0) {
      part_m[ml_idx] = m_max;
      part_l[ml_idx] = l_sum;
    }
    part_o[po_off + 0] = __half_as_ushort(__float2half(o0 * inv_l));
    part_o[po_off + 1] = __half_as_ushort(__float2half(o1 * inv_l));
    part_o[po_off + 2] = __half_as_ushort(__float2half(o2 * inv_l));
    part_o[po_off + 3] = __half_as_ushort(__float2half(o3 * inv_l));
  }

  __threadfence();
  uint32_t is_last = 0u;
  if (lane == 0) {
    const uint32_t old = __hip_atomic_fetch_add(
        &tickets[qh], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    if (old == static_cast<uint32_t>(kSplits - 1)) {
      __hip_atomic_store(&tickets[qh], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
      is_last = 1u;
    }
  }
  is_last = __shfl(is_last, 0, 32);
  if (!is_last) return;

  const volatile float* v_part_m = part_m;
  const volatile float* v_part_l = part_l;
  const volatile uint16_t* v_part_o = part_o;

  float global_max = -1e30f;
#pragma unroll
  for (int s = 0; s < kSplits; ++s) {
    const size_t idx = static_cast<size_t>(s) * 32ULL + static_cast<size_t>(qh);
    const float pl = v_part_l[idx];
    const float pm = v_part_m[idx];
    if (pl > 0.0f && isfinite(pm)) {
      global_max = fmaxf(global_max, pm);
    }
  }

  float global_l = 0.0f;
  float ro0 = 0.0f, ro1 = 0.0f, ro2 = 0.0f, ro3 = 0.0f;
#pragma unroll
  for (int s = 0; s < kSplits; ++s) {
    const size_t idx = static_cast<size_t>(s) * 32ULL + static_cast<size_t>(qh);
    const float pl = v_part_l[idx];
    const float pm = v_part_m[idx];
    if (pl <= 0.0f || !isfinite(pm)) continue;
    const float d_m = pm - global_max;
    const float w = pl * ((isfinite(d_m) && d_m > -126.9f) ? exp2f(d_m) : 0.0f);
    global_l += w;
    const size_t rpo_off = idx * 128ULL + static_cast<size_t>(lane * 4);
    ro0 = fmaf(w, __half2float(__ushort_as_half(v_part_o[rpo_off + 0])), ro0);
    ro1 = fmaf(w, __half2float(__ushort_as_half(v_part_o[rpo_off + 1])), ro1);
    ro2 = fmaf(w, __half2float(__ushort_as_half(v_part_o[rpo_off + 2])), ro2);
    ro3 = fmaf(w, __half2float(__ushort_as_half(v_part_o[rpo_off + 3])), ro3);
  }

  const float inv_gl = (global_l > 0.0f) ? (1.0f / global_l) : 0.0f;
  const size_t out_off = static_cast<size_t>(qh) * 128ULL + static_cast<size_t>(lane * 4);
  const float vals[4] = {ro0 * inv_gl, ro1 * inv_gl, ro2 * inv_gl, ro3 * inv_gl};
  constexpr float kLog2E = 1.44269504088896340736f;
  float y_vec[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float g = Gate[out_off + j];
    const float sig = 1.0f / (1.0f + exp2f(-g * kLog2E));
    const float y = vals[j] * sig;
    y_vec[j] = y;
    if (out_f32) out_f32[out_off + j] = y;
    if (out_f16) out_f16[out_off + j] = __half_as_ushort(__float2half(y));
  }
  if (out_q8 && out_q8_scale) {
    store_head128_q8_i8_packed_w32(y_vec, qh, 0, 1, lane, out_off, out_q8, out_q8_scale);
  }
}

__global__ void __launch_bounds__(32) qknorm_tree_kvstore_q4_batched_kernel(
    float* __restrict__ Q,
    float* __restrict__ K,
    const float* __restrict__ V,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    uint8_t* __restrict__ k_tree_q4,
    uint8_t* __restrict__ v_tree_q4,
    int n_q_heads,
    int n_kv_heads,
    int tree_kv_base,
    float eps,
    const float* __restrict__ k_part,
    const float* __restrict__ v_part,
    int part_stride) {
  const int h_idx = blockIdx.x;
  const int m = blockIdx.y;
  const int lane = threadIdx.x;
  const bool is_q = (h_idx < n_q_heads);
  const int hd = is_q ? h_idx : (h_idx - n_q_heads);
  float* vec = is_q
      ? (Q + (static_cast<size_t>(m) * n_q_heads + hd) * 128ULL)
      : (K + (static_cast<size_t>(m) * n_kv_heads + hd) * 128ULL);
  const float* nw = is_q ? q_norm : k_norm;
  const int d0 = lane * 4;
  const size_t kv_elem_base =
      (static_cast<size_t>(m) * static_cast<size_t>(n_kv_heads) + static_cast<size_t>(hd)) * 128ULL;
  const size_t ps = static_cast<size_t>(part_stride);
  const bool use_k_part = (!is_q && k_part != nullptr && part_stride > 0);
  float x0, x1, x2, x3;
  if (use_k_part) {
    x0 = reduce4_det_f32(k_part, kv_elem_base + static_cast<size_t>(d0 + 0), ps);
    x1 = reduce4_det_f32(k_part, kv_elem_base + static_cast<size_t>(d0 + 1), ps);
    x2 = reduce4_det_f32(k_part, kv_elem_base + static_cast<size_t>(d0 + 2), ps);
    x3 = reduce4_det_f32(k_part, kv_elem_base + static_cast<size_t>(d0 + 3), ps);
  } else {
    const float4 xv = *reinterpret_cast<const float4*>(vec + d0);
    x0 = xv.x; x1 = xv.y; x2 = xv.z; x3 = xv.w;
  }

  const float ss = warp_sum32(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3);
  const float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);
  if (nw) {
    const float4 wv = *reinterpret_cast<const float4*>(nw + d0);
    x0 *= inv * wv.x; x1 *= inv * wv.y; x2 *= inv * wv.z; x3 *= inv * wv.w;
  } else {
    x0 *= inv; x1 *= inv; x2 *= inv; x3 *= inv;
  }

  if (is_q || k_tree_q4 == nullptr) {
    *reinterpret_cast<float4*>(vec + d0) = make_float4(x0, x1, x2, x3);
  }
  if (!is_q && k_tree_q4 != nullptr && v_tree_q4 != nullptr) {
    const int slot = tree_kv_base + m;
    const size_t head_off = (static_cast<size_t>(slot) * n_kv_heads + hd) * 72ULL;
    quantize_store_head128_q4_w32(x0, x1, x2, x3, lane, k_tree_q4 + head_off);
    const bool use_v_part = (v_part != nullptr && part_stride > 0);
    float v0, v1, v2, v3;
    if (use_v_part) {
      v0 = reduce4_det_f32(v_part, kv_elem_base + static_cast<size_t>(d0 + 0), ps);
      v1 = reduce4_det_f32(v_part, kv_elem_base + static_cast<size_t>(d0 + 1), ps);
      v2 = reduce4_det_f32(v_part, kv_elem_base + static_cast<size_t>(d0 + 2), ps);
      v3 = reduce4_det_f32(v_part, kv_elem_base + static_cast<size_t>(d0 + 3), ps);
    } else {
      const float4 vv = *reinterpret_cast<const float4*>(V + kv_elem_base + static_cast<size_t>(d0));
      v0 = vv.x; v1 = vv.y; v2 = vv.z; v3 = vv.w;
    }
    quantize_store_head128_q4_w32(v0, v1, v2, v3, lane, v_tree_q4 + head_off);
  }
}

__global__ void __launch_bounds__(32) gqa_attn_tree_gated_q4_batched_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ Gate,
    const uint8_t* __restrict__ k_cache_q4,
    const uint8_t* __restrict__ v_cache_q4,
    const uint8_t* __restrict__ k_tree_q4,
    const uint8_t* __restrict__ v_tree_q4,
    const uint16_t* __restrict__ tree_masks,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    int M,
    int base_pos,
    int kv_cap,
    int tree_kv_base,
    const int32_t* __restrict__ d_pos_ptr) {
  const int qh = blockIdx.x;
  const int m = blockIdx.y;
  const int lane = threadIdx.x;
  const int grp = lane >> 3;
  const int kvh = qh >> 4;
  int prefix_len = d_pos_ptr ? *d_pos_ptr : base_pos;
  if (prefix_len < 0 || kv_cap <= 0) prefix_len = 0;
  if (prefix_len > kv_cap) prefix_len = kv_cap;

  const size_t q_off = (static_cast<size_t>(m) * 32 + qh) * 128ULL + lane * 4;
  const float scale = 0.08838834764831845f * strata::gfx1101::ext_wave5::kRcpLn2;
  const float4 qv = *reinterpret_cast<const float4*>(Q + q_off);
  const float q0 = qv.x * scale, q1 = qv.y * scale, q2 = qv.z * scale, q3 = qv.w * scale;

  float m_max = -1e30f, l_sum = 0.0f;
  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

  auto attend_q4_slot = [&](const uint8_t* k_ptr, const uint8_t* v_ptr) {
    const float dk = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(k_ptr)[grp]));
    const uint32_t k4 = static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(k_ptr + 8)[lane]);
    const float k0 = static_cast<float>(static_cast<int>(k4 & 0x0Fu) - 8);
    const float k1 = static_cast<float>(static_cast<int>((k4 >> 4) & 0x0Fu) - 8);
    const float k2 = static_cast<float>(static_cast<int>((k4 >> 8) & 0x0Fu) - 8);
    const float k3 = static_cast<float>(static_cast<int>((k4 >> 12) & 0x0Fu) - 8);
    float dot = warp_sum32(dk * (q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3));
    if (!isfinite(dot)) return;
    const float new_max = fmaxf(m_max, dot);
    const float d_old = m_max - new_max;
    const float d_cur = dot - new_max;
    const float alpha = (isfinite(d_old) && d_old > -126.0f) ? exp2f(d_old) : 0.0f;
    const float p = (isfinite(d_cur) && d_cur > -126.0f) ? exp2f(d_cur) : 0.0f;
    l_sum = l_sum * alpha + p;
    o0 *= alpha; o1 *= alpha; o2 *= alpha; o3 *= alpha;
    m_max = new_max;
    const float p_dv = p * __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(v_ptr)[grp]));
    const uint32_t v4 = static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(v_ptr + 8)[lane]);
    o0 = fmaf(p_dv, static_cast<float>(static_cast<int>(v4 & 0x0Fu) - 8), o0);
    o1 = fmaf(p_dv, static_cast<float>(static_cast<int>((v4 >> 4) & 0x0Fu) - 8), o1);
    o2 = fmaf(p_dv, static_cast<float>(static_cast<int>((v4 >> 8) & 0x0Fu) - 8), o2);
    o3 = fmaf(p_dv, static_cast<float>(static_cast<int>((v4 >> 12) & 0x0Fu) - 8), o3);
  };

  for (int kp = 0; kp < prefix_len; ++kp) {
    const size_t head_off = (static_cast<size_t>(kp) * 2 + kvh) * 72ULL;
    attend_q4_slot(k_cache_q4 + head_off, v_cache_q4 + head_off);
  }
  const uint16_t mask = tree_masks[m];
  for (int c = 0; c < M; ++c) {
    if (((mask >> c) & 1U) == 0U) continue;
    const size_t head_off = (static_cast<size_t>(tree_kv_base + c) * 2 + kvh) * 72ULL;
    attend_q4_slot(k_tree_q4 + head_off, v_tree_q4 + head_off);
  }

  const float inv_l = (l_sum > 0.0f && isfinite(l_sum)) ? (1.0f / l_sum) : 0.0f;
  const float4 gv = *reinterpret_cast<const float4*>(Gate + q_off);
  const float r0 = (o0 * inv_l) / (1.0f + exp2f(-gv.x * kLog2E));
  const float r1 = (o1 * inv_l) / (1.0f + exp2f(-gv.y * kLog2E));
  const float r2 = (o2 * inv_l) / (1.0f + exp2f(-gv.z * kLog2E));
  const float r3 = (o3 * inv_l) / (1.0f + exp2f(-gv.w * kLog2E));
  if (out_f32) *reinterpret_cast<float4*>(out_f32 + q_off) = make_float4(r0, r1, r2, r3);
  if (out_f16) {
    const __half2 h0 = __floats2half2_rn(r0, r1);
    const __half2 h1 = __floats2half2_rn(r2, r3);
    uint2 u2;
    u2.x = *reinterpret_cast<const uint32_t*>(&h0);
    u2.y = *reinterpret_cast<const uint32_t*>(&h1);
    *reinterpret_cast<uint2*>(out_f16 + q_off) = u2;
  }
}

__global__ void __launch_bounds__(32) tree_kv_compact_accepted_q4_kernel(
    uint8_t* __restrict__ k_cache_q4,
    uint8_t* __restrict__ v_cache_q4,
    const uint8_t* __restrict__ k_tree_q4,
    const uint8_t* __restrict__ v_tree_q4,
    const int32_t* __restrict__ accepted_nodes,
    int accepted_len,
    int base_pos,
    int n_kv_heads,
    int kv_cap,
    int tree_kv_base,
    const int32_t* __restrict__ d_pos_ptr,
    const int32_t* __restrict__ d_accepted_len) {
  const int kvh = blockIdx.x;
  const int i = blockIdx.y;
  const int lane = threadIdx.x;  // 0..31; lane < 9 copies 9 x uint2 = 72 B
  const int len = d_accepted_len ? *d_accepted_len : accepted_len;
  if (i >= len || lane >= 9) return;
  const int src_node = accepted_nodes[i];
  const int dst_pos = (d_pos_ptr ? *d_pos_ptr : base_pos) + i;
  if (dst_pos < 0 || dst_pos >= kv_cap) return;
  const size_t src_off = (static_cast<size_t>(tree_kv_base + src_node) * n_kv_heads + kvh) * 72ULL;
  const size_t dst_off = (static_cast<size_t>(dst_pos) * n_kv_heads + kvh) * 72ULL;
  reinterpret_cast<uint2*>(k_cache_q4 + dst_off)[lane] =
      reinterpret_cast<const uint2*>(k_tree_q4 + src_off)[lane];
  reinterpret_cast<uint2*>(v_cache_q4 + dst_off)[lane] =
      reinterpret_cast<const uint2*>(v_tree_q4 + src_off)[lane];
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

// Wave s11p45: 2D float4->ushort4 vectorized tap packer (zero integer div/mod)
__global__ void df2_pack_tap_f16_vec4_kernel(
    const float* __restrict__ layer_inp,
    uint16_t* __restrict__ taps_f16,
    int tap_slot, int H) {
  const int c4 = blockIdx.x * blockDim.x + threadIdx.x;
  const int m = blockIdx.y;
  const int H4 = H >> 2;
  if (c4 < H4) {
    const float4 v = reinterpret_cast<const float4*>(layer_inp + static_cast<size_t>(m) * H)[c4];
    const __half2 h0 = __floats2half2_rn(v.x, v.y);
    const __half2 h1 = __floats2half2_rn(v.z, v.w);
    uint2 u2;
    u2.x = *reinterpret_cast<const uint32_t*>(&h0);
    u2.y = *reinterpret_cast<const uint32_t*>(&h1);
    reinterpret_cast<uint2*>(
        taps_f16 + static_cast<size_t>(m) * (5 * H) + static_cast<size_t>(tap_slot) * H)[c4] = u2;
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
    int start_pos, int kv_cap, int is_neox, float neg_log2_theta_div64, float eps) {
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

  const float freq = exp2f(neg_log2_theta_div64 * static_cast<float>(pair));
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

// Wave s11p46 Track 6 (opt-in STRATA_GLIMMER_DF2_CTX_KV_BATCH5=1, default OFF):
// Single-launch batched 5-layer DFlash-2 context KV injection (HIP-graph-safe, 0 device alloc).
__device__ __forceinline__ void df2_inject_kv_row(
    Df2KvInject5Args args,
    int start_pos, int kv_cap, int is_neox, float neg_log2_theta_div64, float eps, int src_row) {
  const int l = blockIdx.z;      // 0..num_layers-1 (<= 4)
  const int hd = blockIdx.x;     // 0..7
  const int m = blockIdx.y;      // 0..M-1
  const int pair = threadIdx.x;  // 0..63
  const int pos = start_pos + m;
  const int slot = pos % kv_cap;

  const float* __restrict__ K_in = args.k_in[l];
  const float* __restrict__ V_in = args.v_in[l];
  const float* __restrict__ k_norm = args.k_norm[l];
  uint16_t* __restrict__ k_ring = args.k_ring[l];
  uint16_t* __restrict__ v_ring = args.v_ring[l];

  const int i0 = is_neox ? pair : (pair * 2);
  const int i1 = is_neox ? (pair + 64) : (pair * 2 + 1);
  const size_t src_base = (static_cast<size_t>(src_row) * 8 + hd) * 128ULL;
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

  const float freq = exp2f(neg_log2_theta_div64 * static_cast<float>(pair));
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

__global__ void __launch_bounds__(64) df2_inject_kv_5layers_kernel(
    Df2KvInject5Args args,
    int start_pos, int kv_cap, int is_neox, float neg_log2_theta_div64, float eps) {
  df2_inject_kv_row(args, start_pos, kv_cap, is_neox, neg_log2_theta_div64, eps, blockIdx.y);
}

// Project all taps on ACE, then inject only the accepted path in depth order.
// RoPE and the destination slot use path depth, not the original node number.
__global__ void __launch_bounds__(64) df2_inject_tree_path_kernel(
    Df2KvInject5Args args, const int32_t* pos, const int32_t* nodes, const int32_t* count,
    int kv_cap, float neg_log2_theta_div64, float eps) {
  const int depth = blockIdx.y;
  if (depth >= *count) return;
  df2_inject_kv_row(args, *pos, kv_cap, 1, neg_log2_theta_div64, eps, nodes[depth]);
}

// DFlash-2 Non-Causal Bidirectional GQA-4 (32Q / 8KV) Attention over [ring, block]
// One wave for short requests or a workgroup splitting the committed prefix.
template<int Waves = 1>
__global__ void __launch_bounds__(32 * Waves) df2_bidir_attn_gqa4_kernel(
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
  const int lane = threadIdx.x & 31;  // 0..31
  const int kvh = qh >> 2;     // 32Q / 8KV = 4:1

  const size_t q_off = (static_cast<size_t>(m) * 32 + qh) * 128ULL + lane * 4;
  const float scale = 0.08838834764831845f * strata::gfx1101::ext_wave5::kRcpLn2;
  const float4 qv = *reinterpret_cast<const float4*>(Q + q_off);
  const float q0 = qv.x * scale;
  const float q1 = qv.y * scale;
  const float q2 = qv.z * scale;
  const float q3 = qv.w * scale;

  float m_max = -1e30f;
  float l_sum = 0.0f;
  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

  // 1. Attend over committed context KV ring within SWA window
  const int k_start = (ctx_len > swa_window) ? (ctx_len - swa_window) : 0;
  if (kv_cap > 0)
    ordered_attention4<8, true, (Waves > 1)>(k_ring, v_ring, kvh, lane, k_start, ctx_len - k_start,
        kv_cap, q0, q1, q2, q3, m_max, l_sum, o0, o1, o2, o3);
  if (Waves > 1 && threadIdx.x >= 32) return;

  // 2. Attend non-causally over ALL M block positions (0..M-1)
  for (int mb = 0; mb < M; ++mb) {
    const size_t bk_off = (static_cast<size_t>(mb) * 8 + kvh) * 128ULL + lane * 4;
    const float4 kv = *reinterpret_cast<const float4*>(K_blk + bk_off);
    float dot = q0 * kv.x + q1 * kv.y + q2 * kv.z + q3 * kv.w;
    dot = warp_sum32(dot);

    if (!isfinite(dot)) continue;
    const float new_max = fmaxf(m_max, dot);
    const float d_old = m_max - new_max;
    const float d_cur = dot - new_max;
    const float alpha = (isfinite(d_old) && d_old > -126.0f) ? exp2f(d_old) : 0.0f;
    const float p = (isfinite(d_cur) && d_cur > -126.0f) ? exp2f(d_cur) : 0.0f;
    l_sum = l_sum * alpha + p;
    o0 *= alpha; o1 *= alpha; o2 *= alpha; o3 *= alpha;
    m_max = new_max;

    const float4 vv = *reinterpret_cast<const float4*>(V_blk + bk_off);
    o0 = fmaf(p, vv.x, o0);
    o1 = fmaf(p, vv.y, o1);
    o2 = fmaf(p, vv.z, o2);
    o3 = fmaf(p, vv.w, o3);
  }

  const float inv_l = (l_sum > 0.0f && isfinite(l_sum)) ? (1.0f / l_sum) : 0.0f;
  const __half2 h0 = __floats2half2_rn(o0 * inv_l, o1 * inv_l);
  const __half2 h1 = __floats2half2_rn(o2 * inv_l, o3 * inv_l);
  uint2 out_u2;
  out_u2.x = *reinterpret_cast<const uint32_t*>(&h0);
  out_u2.y = *reinterpret_cast<const uint32_t*>(&h1);
  *reinterpret_cast<uint2*>(out_f16 + q_off) = out_u2;
}

#ifdef STRATA_NATIVE_KFD_ONLY
template __global__ void df2_bidir_attn_gqa4_kernel<1>(
    const float*, const float*, const float*, const uint16_t*, const uint16_t*,
    uint16_t*, int, int, int, int, const int32_t*);
template __global__ void df2_bidir_attn_gqa4_kernel<verify_w2::kAttentionWaves>(
    const float*, const float*, const float*, const uint16_t*, const uint16_t*,
    uint16_t*, int, int, int, int, const int32_t*);
#endif

// Wave s11p45: DFlash-2 Shared-KV GQA-4 Bidirectional Flash2 Attention
// Inspired by vllm.ai/blog/2026-12-14-radeon-attention (1.76x GQA KV sharing) & llama.cpp PR #35041.
// Grid: (8 KV heads, ceil(M/4)), Block: 128 threads (4 Wave32s sharing 1 KV head, 16 KiB LDS).
template <int kBN, bool Split = false>
__global__ void __launch_bounds__(128) df2_bidir_attn_flash2_gqa4_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K_blk,
    const float* __restrict__ V_blk,
    const uint16_t* __restrict__ k_ring,
    const uint16_t* __restrict__ v_ring,
    uint16_t* __restrict__ out_f16,
    int M, int ctx_len_arg, int swa_window, int kv_cap,
    const int32_t* __restrict__ d_ctx_len_ptr,
    float* __restrict__ part_m = nullptr, float* __restrict__ part_l = nullptr) {
  constexpr int kBM = 4;
  __shared__ uint16_t s_k[kBN][128];  // 8,192 B
  __shared__ uint16_t s_v[kBN][128];  // 8,192 B (Total 16,384 B LDS -> 4 CTAs/CU)

  const int ctx_len = d_ctx_len_ptr ? *d_ctx_len_ptr : ctx_len_arg;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;   // 0..3 -> 4 Q heads sharing kvh
  const int lane = tid & 31;   // 0..31 -> 4 dims/lane
  const int kvh = blockIdx.x;  // 0..7
  const int qh = kvh * 4 + wave;
  const int m0 = blockIdx.y * kBM;
  const int m_cnt = (m0 + kBM <= M) ? kBM : (M - m0);
  if (m_cnt <= 0) return;

  const float scale = 0.08838834764831845f * strata::gfx1101::ext_wave5::kRcpLn2;

  float q0[kBM], q1[kBM], q2[kBM], q3[kBM];
  float m_max[kBM], l_sum[kBM];
  float o0[kBM], o1[kBM], o2[kBM], o3[kBM];
#pragma unroll
  for (int mi = 0; mi < kBM; ++mi) {
    if (mi < m_cnt) {
      const size_t q_off = (static_cast<size_t>(m0 + mi) * 32 + qh) * 128ULL + lane * 4;
      const float4 qv = *reinterpret_cast<const float4*>(Q + q_off);
      q0[mi] = qv.x * scale; q1[mi] = qv.y * scale; q2[mi] = qv.z * scale; q3[mi] = qv.w * scale;
    } else {
      q0[mi] = q1[mi] = q2[mi] = q3[mi] = 0.0f;
    }
    m_max[mi] = -1e30f; l_sum[mi] = 0.0f;
    o0[mi] = o1[mi] = o2[mi] = o3[mi] = 0.0f;
  }

  // 1. Tiled context KV ring (shared across all 4 Q heads x kBM Q tokens = up to 16x reuse)
  const int window_start = (ctx_len > swa_window) ? (ctx_len - swa_window) : 0;
  const int sk = Split ? static_cast<int>(blockIdx.z) : 0;
  const int span = ctx_len - window_start;
  const int k_start = Split ? window_start + span * sk / 4 : window_start;
  const int k_end = Split ? window_start + span * (sk + 1) / 4 : ctx_len;
  int tile_slot_base = (kv_cap > 0) ? (k_start % kv_cap) : 0;
  for (int kb = k_start; kv_cap > 0 && kb < k_end; kb += kBN) {
    const int tile_len = (kb + kBN <= k_end) ? kBN : (k_end - kb);
    for (int t = wave; t < tile_len; t += 4) {
      int slot = (kv_cap > 0) ? (tile_slot_base + t) : 0;
      if (kv_cap > 0 && slot >= kv_cap) slot -= kv_cap;
      const size_t kv_off = (static_cast<size_t>(slot) * 8 + kvh) * 128ULL + lane * 4;
      *reinterpret_cast<uint2*>(&s_k[t][lane * 4]) = *reinterpret_cast<const uint2*>(k_ring + kv_off);
      *reinterpret_cast<uint2*>(&s_v[t][lane * 4]) = *reinterpret_cast<const uint2*>(v_ring + kv_off);
    }
    __syncthreads();

    for (int t = 0; t < tile_len; ++t) {
      const uint2 k4 = *reinterpret_cast<const uint2*>(&s_k[t][lane * 4]);
      const __half2 kh0 = *reinterpret_cast<const __half2*>(&k4.x);
      const __half2 kh1 = *reinterpret_cast<const __half2*>(&k4.y);
      const float k0 = __half2float(__low2half(kh0));
      const float k1 = __half2float(__high2half(kh0));
      const float k2 = __half2float(__low2half(kh1));
      const float k3 = __half2float(__high2half(kh1));

      const uint2 v4 = *reinterpret_cast<const uint2*>(&s_v[t][lane * 4]);
      const __half2 vh0 = *reinterpret_cast<const __half2*>(&v4.x);
      const __half2 vh1 = *reinterpret_cast<const __half2*>(&v4.y);
      const float v0 = __half2float(__low2half(vh0));
      const float v1 = __half2float(__high2half(vh0));
      const float v2 = __half2float(__low2half(vh1));
      const float v3 = __half2float(__high2half(vh1));

      float dots[kBM];
#pragma unroll
      for (int mi = 0; mi < kBM; ++mi) {
        dots[mi] = (mi < m_cnt) ? (q0[mi] * k0 + q1[mi] * k1 + q2[mi] * k2 + q3[mi] * k3) : 0.0f;
      }
#pragma unroll
      for (int mi = 0; mi < kBM; ++mi) {
        if (mi >= m_cnt) break;
        float dot = warp_sum32(dots[mi]);
        if (!isfinite(dot)) continue;
        const float new_max = fmaxf(m_max[mi], dot);
        const float alpha = strata::gfx1101::ext_wave5::safe_exp2_decay(
            m_max[mi], new_max, isfinite(m_max[mi]) && (m_max[mi] - new_max) > -126.0f);
        const float p = strata::gfx1101::ext_wave5::safe_exp2_decay(
            dot, new_max, (dot - new_max) > -126.0f);
        l_sum[mi] = l_sum[mi] * alpha + p;
        o0[mi] *= alpha;
        o1[mi] *= alpha;
        o2[mi] *= alpha;
        o3[mi] *= alpha;
        if (p > 0.0f) {
          o0[mi] = fmaf(p, v0, o0[mi]);
          o1[mi] = fmaf(p, v1, o1[mi]);
          o2[mi] = fmaf(p, v2, o2[mi]);
          o3[mi] = fmaf(p, v3, o3[mi]);
        }
        m_max[mi] = new_max;
      }
    }
    if (kv_cap > 0) {
      tile_slot_base += tile_len;
      while (tile_slot_base >= kv_cap) tile_slot_base -= kv_cap;
    }
    __syncthreads();
  }

  // 2. Non-causal block attention over all M block positions
  for (int mb = 0; mb < (sk == 0 ? M : 0); ++mb) {
    const size_t bk_off = (static_cast<size_t>(mb) * 8 + kvh) * 128ULL + lane * 4;
    const float4 kv = *reinterpret_cast<const float4*>(K_blk + bk_off);
    const float4 vv = *reinterpret_cast<const float4*>(V_blk + bk_off);
    float dots[kBM];
#pragma unroll
    for (int mi = 0; mi < kBM; ++mi) {
      dots[mi] = (mi < m_cnt) ? (q0[mi] * kv.x + q1[mi] * kv.y + q2[mi] * kv.z + q3[mi] * kv.w) : 0.0f;
    }
#pragma unroll
    for (int mi = 0; mi < kBM; ++mi) {
      if (mi >= m_cnt) break;
      float dot = warp_sum32(dots[mi]);
      if (!isfinite(dot)) continue;
      const float new_max = fmaxf(m_max[mi], dot);
      const float alpha = strata::gfx1101::ext_wave5::safe_exp2_decay(
          m_max[mi], new_max, isfinite(m_max[mi]) && (m_max[mi] - new_max) > -126.0f);
      const float p = strata::gfx1101::ext_wave5::safe_exp2_decay(
          dot, new_max, (dot - new_max) > -126.0f);
      l_sum[mi] = l_sum[mi] * alpha + p;
      o0[mi] = fmaf(p, vv.x, o0[mi] * alpha);
      o1[mi] = fmaf(p, vv.y, o1[mi] * alpha);
      o2[mi] = fmaf(p, vv.z, o2[mi] * alpha);
      o3[mi] = fmaf(p, vv.w, o3[mi] * alpha);
      m_max[mi] = new_max;
    }
  }

#pragma unroll
  for (int mi = 0; mi < kBM; ++mi) {
    if (mi >= m_cnt) break;
    const size_t head = (static_cast<size_t>(sk * M + m0 + mi) * 32 + qh);
    if constexpr (Split) {
      if (lane == 0) {
        part_m[head] = m_max[mi];
        part_l[head] = l_sum[mi];
      }
    }
    const size_t q_off = head * 128ULL + lane * 4;
    const float inv_l = (l_sum[mi] > 0.0f && isfinite(l_sum[mi])) ? (1.0f / l_sum[mi]) : 0.0f;
    const __half2 h0 = __floats2half2_rn(o0[mi] * inv_l, o1[mi] * inv_l);
    const __half2 h1 = __floats2half2_rn(o2[mi] * inv_l, o3[mi] * inv_l);
    uint2 out_u2;
    out_u2.x = *reinterpret_cast<const uint32_t*>(&h0);
    out_u2.y = *reinterpret_cast<const uint32_t*>(&h1);
    *reinterpret_cast<uint2*>(out_f16 + q_off) = out_u2;
  }
}

// ============================================================================
// 12. Exact Top-16 Per Slot + BF16 Candidate Selector Markov Walk
// ============================================================================
static constexpr int kTopKParts = 64;
static constexpr int kTopKChunkMax = 4096;  // supports V <= 64 * 4096 = 262,144

__device__ __forceinline__ bool df2_better(float va, int32_t ia, float vb, int32_t ib) {
  return draft_topk::better({va, ia}, {vb, ib});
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

// Alternate buffers so the next round cannot overwrite unread winners.
__device__ __forceinline__ draft_topk::Candidate df2_topk_block_best(
    float tbv, int32_t tbi, int k, int wave, int lane,
    float (&s_wv)[2][8], int32_t (&s_wi)[2][8]) {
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
  __syncthreads();

  // Every wave reduces the 8 wave-winners locally via Wave32 shuffle (0 extra barriers).
  float wv = (lane < 8) ? s_wv[buf][lane] : -INFINITY;
  int32_t wi = (lane < 8) ? s_wi[buf][lane] : 0x7fffffff;
#pragma unroll
  for (int o = 4; o > 0; o >>= 1) {
    const float ov = __shfl_xor(wv, o, 32);
    const int32_t oi = __shfl_xor(wi, o, 32);
    if (df2_better(ov, oi, wv, wi)) {
      wv = ov;
      wi = oi;
    }
  }
  const float v = __shfl(wv, 0, 32);
  const int32_t ix = __shfl(wi, 0, 32);
  return {v, ix};
}

// Coalesced float4 (128-bit) loads across [beg, end] with uniform head alignment
// (`lead` in 0..3 so all 64 partitions vectorize even when chunk % 4 != 0, e.g.
// V = 202048 -> chunk = 3157), and one barrier per round.
template <int kPerThread>
__global__ void __launch_bounds__(256) df2_topk16_part_vec4_kernel(
    const float* __restrict__ logits,
    int V,
    float* __restrict__ part_val,
    int32_t* __restrict__ part_idx) {
  constexpr int kVecGroups = (kPerThread + 3) / 4;
  constexpr int kRegCount = kVecGroups * 4;

  const int slot = blockIdx.x;
  const int blk = blockIdx.y;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const float* row = logits + static_cast<size_t>(slot) * V;

  const int chunk = (V + kTopKParts - 1) / kTopKParts;
  const int beg = blk * chunk;
  const int len = (beg + chunk < V) ? chunk : (V - beg);

  const uintptr_t beg_addr = reinterpret_cast<uintptr_t>(row + beg);
  const int lead = static_cast<int>((beg_addr & 15u) >> 2);  // 0..3, CTA-uniform
  const float4* row_v4 = reinterpret_cast<const float4*>(beg_addr & ~static_cast<uintptr_t>(15u));
  const float* row_f = row + beg;

  __shared__ __align__(16) float s_wv[2][8];
  __shared__ __align__(16) int32_t s_wi[2][8];

  float rv[kRegCount];
  float tbv = -INFINITY;
  int32_t tbi = 0x7fffffff;

#pragma unroll
  for (int g = 0; g < kVecGroups; ++g) {
    const int v = g * 256 + tid;
    const int i0 = v * 4 - lead;

    float4 x4;
    if (i0 >= 0 && (i0 + 3) < len) {
      x4 = row_v4[v];
    } else if (i0 < len && (i0 + 3) >= 0) {
      x4.x = (i0 + 0 >= 0 && i0 + 0 < len) ? row_f[i0 + 0] : -INFINITY;
      x4.y = (i0 + 1 >= 0 && i0 + 1 < len) ? row_f[i0 + 1] : -INFINITY;
      x4.z = (i0 + 2 >= 0 && i0 + 2 < len) ? row_f[i0 + 2] : -INFINITY;
      x4.w = (i0 + 3 >= 0 && i0 + 3 < len) ? row_f[i0 + 3] : -INFINITY;
    } else {
      x4 = make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
    }

    rv[g * 4 + 0] = x4.x;
    rv[g * 4 + 1] = x4.y;
    rv[g * 4 + 2] = x4.z;
    rv[g * 4 + 3] = x4.w;

    if (i0 + 0 >= 0 && i0 + 0 < len && df2_better(x4.x, i0 + 0, tbv, tbi)) { tbv = x4.x; tbi = i0 + 0; }
    if (i0 + 1 >= 0 && i0 + 1 < len && df2_better(x4.y, i0 + 1, tbv, tbi)) { tbv = x4.y; tbi = i0 + 1; }
    if (i0 + 2 >= 0 && i0 + 2 < len && df2_better(x4.z, i0 + 2, tbv, tbi)) { tbv = x4.z; tbi = i0 + 2; }
    if (i0 + 3 >= 0 && i0 + 3 < len && df2_better(x4.w, i0 + 3, tbv, tbi)) { tbv = x4.w; tbi = i0 + 3; }
  }

  draft_topk::Candidate selected{-INFINITY, -1};
  for (int k = 0; k < 16; ++k) {
    const auto winner = df2_topk_block_best(tbv, tbi, k, wave, lane, s_wv, s_wi);
    const float v = winner.value;
    const int32_t ix = winner.index;
    if (tid == k) selected = winner;

    if (k + 1 < 16) {
      const int32_t pos = ix + lead;
      if (v != -INFINITY && ((pos >> 2) & 255) == tid) {
        const int reg_idx = ((pos >> 10) << 2) | (pos & 3);
        rv[reg_idx] = -INFINITY;
        tbv = -INFINITY;
        tbi = 0x7fffffff;
#pragma unroll
        for (int g = 0; g < kVecGroups; ++g) {
          const int i0 = (g * 256 + tid) * 4 - lead;
          const float x0 = rv[g * 4 + 0];
          const float x1 = rv[g * 4 + 1];
          const float x2 = rv[g * 4 + 2];
          const float x3 = rv[g * 4 + 3];
          if (i0 + 0 >= 0 && i0 + 0 < len && df2_better(x0, i0 + 0, tbv, tbi)) { tbv = x0; tbi = i0 + 0; }
          if (i0 + 1 >= 0 && i0 + 1 < len && df2_better(x1, i0 + 1, tbv, tbi)) { tbv = x1; tbi = i0 + 1; }
          if (i0 + 2 >= 0 && i0 + 2 < len && df2_better(x2, i0 + 2, tbv, tbi)) { tbv = x2; tbi = i0 + 2; }
          if (i0 + 3 >= 0 && i0 + 3 < len && df2_better(x3, i0 + 3, tbv, tbi)) { tbv = x3; tbi = i0 + 3; }
        }
      }
    }
  }
  // The first half-wave writes all ranks in score order in one pass.
  if (tid < 16) {
    const size_t out = (static_cast<size_t>(slot) * kTopKParts + blk) * 16ULL + tid;
    part_val[out] = selected.value;
    part_idx[out] = selected.value == -INFINITY ? -1 : beg + selected.index;
  }
}

// Pass 2: merge 64 * 16 candidates. Only the score and ID cross waves.
__global__ void __launch_bounds__(256) df2_topk16_merge_tiles_kernel(
    const float* __restrict__ part_val,
    const int32_t* __restrict__ part_idx,
    float* __restrict__ top16_val,
    int32_t* __restrict__ top16_idx,
    const int32_t* __restrict__ tiles) {
  const int slot = blockIdx.x;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const size_t base = static_cast<size_t>(slot) * kTopKParts * 16ULL;

  __shared__ __align__(16) float s_wv[2][8];
  __shared__ __align__(16) int32_t s_wi[2][8];

  draft_topk::MergeLane candidates;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const size_t idx = base + tid + j * 256;
    candidates.items[j] = {part_val[idx], part_idx[idx]};
  }

  auto local = candidates.best();
  draft_topk::Candidate selected{-INFINITY, -1};
  for (int k = 0; k < 16; ++k) {
    const auto winner = df2_topk_block_best(local.value, local.index, k, wave, lane, s_wv, s_wi);
    if (tid == k) selected = winner;
    if (k + 1 < 16 && winner.index >= 0 && local.index == winner.index) {
      candidates.remove(winner.index);
      local = candidates.best();
    }
  }

  if (tid < 16) {
    const int32_t ix = selected.index;
    top16_val[slot * 16 + tid] = selected.value;
    // Sorted tiles preserve the original ID tie-break. Map only valid winners.
    top16_idx[slot * 16 + tid] = ix < 0 || !tiles ? ix : tiles[ix >> 4] * 16 + (ix & 15);
  }
}

// Opt-in on gfx1101: pass 1 already produces sorted, disjoint lists with
// invalid IDs at the end. Merge only the 64 heads, advancing the winning
// list in its own lane. Single wave, no shared-memory rounds.
__global__ void __launch_bounds__(32) df2_topk16_sorted_head_wave_kernel(
    const float* __restrict__ part_val,
    const int32_t* __restrict__ part_idx,
    float* __restrict__ top16_val,
    int32_t* __restrict__ top16_idx,
    const int32_t* __restrict__ tiles) {
    static_assert(kTopKParts==64);
    const uint32_t lane=threadIdx.x;
    const size_t base=static_cast<size_t>(blockIdx.x)*64u*16u;
    const auto read=[&](uint32_t part,uint32_t rank) {
        const auto offset=base+part*16u+rank;
        return draft_topk::Candidate{part_val[offset],part_idx[offset]};
    };
    draft_topk::SortedHeadPair<16> lists;
    lists.initialize(lane,read);
    draft_topk::Candidate selected{-INFINITY,-1};
#pragma unroll 1
    for(uint32_t rank=0;rank<16;rank++){
        auto best=lists.best();
#pragma unroll
        for(int d=16;d>0;d>>=1){
            const draft_topk::Candidate other{__shfl_xor(best.value,d,32),__shfl_xor(best.index,d,32)};
            if(draft_topk::better(other,best))best=other;
        }
        if(lane==rank)selected=best;
        if(rank!=15)lists.advance(best,read);
    }
    if(lane<16){
        const auto dest=static_cast<size_t>(blockIdx.x)*16u+lane;
        const auto id=selected.index;
        top16_val[dest]=selected.value;
        top16_idx[dest]=id<0||!tiles?id:tiles[id>>4]*16+(id&15);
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

  if (!use_selector) {
    if (tid == 0) {
      for (int slot = 0; slot < M_slots; ++slot) {
        out_draft_toks[slot + 1] = top16_idx[slot * 16 + 0];
      }
    }
    return;
  }
  for (int slot = 0; slot < M_slots; ++slot) {

    const int32_t pred = s_pred;
    // All 256 threads compute ph[tid] = pred_cb[pred, tid] * gate[slot, tid] (guarded for pred < 0 or rank < 256)
    s_ph[tid] = (pred >= 0 && tid < rank)
                    ? (bf16_to_f32(pred_cb[static_cast<size_t>(pred) * rank + tid]) *
                       gate[static_cast<size_t>(slot) * rank + tid])
                    : 0.0f;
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
        if (r < rank) {
          acc = fmaf(s_ph[r], bf16_to_f32(sc_row[r]), acc);
        }
      }
      acc = warp_sum32(acc);
      if (lane == 0) {
        const float sc_val = top16_val[slot * 16 + k] + acc;
        s_scores[k] = isfinite(sc_val) ? sc_val : -INFINITY;
      }
    }
    __syncthreads();

    if (tid == 0) {
      int best_k = 0;
      float best_s = isfinite(s_scores[0]) ? s_scores[0] : -INFINITY;
      for (int k = 1; k < 16; ++k) {
        const float sc = s_scores[k];
        if (isfinite(sc) && sc > best_s) {
          best_s = sc;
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

// Wave s11p67: delegate RDNA3 sudot4_ss and SWAR sign-negate to glimmer_device_common.cuh.
__device__ __forceinline__ int32_t sudot4_ss_df2(int32_t a, int32_t b, int32_t c) {
  return strata::glimmer::hip_common::rdna3_sudot4_ss(a, b, c);
}
__device__ __forceinline__ int32_t swar_negate_4bytes_df2(uint32_t g, uint32_t s4) {
  return strata::glimmer::hip_common::swar_sign_negate_i8x4(g, s4);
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
      const float d_raw = __half2float(__ushort_as_half(d_bits));
      const float d = isfinite(d_raw) ? d_raw : 0.0f;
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
      constexpr float kLog2E = 1.44269504088896340736f;
      const float silu_g = (g < -88.0f) ? 0.0f : ((g > 88.0f) ? g : (g / (1.0f + exp2f(-g * kLog2E))));
      const float v = silu_g * u;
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

void launch_repack_iq3s_tile16_soa(
    const uint8_t* d_src_iq3s, uint8_t* d_dst_repack16, int N, int K, hipStream_t stream) {
  const int n_groups = (N + 15) / 16;
  const int nb = K >> 8;
  dim3 grid(n_groups, nb);
  repack_iq3s_tile16_soa_kernel<<<grid, 16, 0, stream>>>(d_src_iq3s, d_dst_repack16, N, nb);
}

void launch_repack_q5k_tile16_soa(
    const uint8_t* d_src_q5k, uint8_t* d_dst_repack16, int N, int K, hipStream_t stream) {
  const int n_groups = (N + 15) / 16;
  const int nb = K >> 8;
  dim3 grid(n_groups, nb);
  repack_q5k_tile16_soa_kernel<<<grid, 16, 0, stream>>>(d_src_q5k, d_dst_repack16, N, nb);
}

void launch_repack_q6k_tile16_soa(
    const uint8_t* d_src_q6k, uint8_t* d_dst_repack16, int N, int K, hipStream_t stream) {
  const int n_groups = (N + 15) / 16;
  const int nb = K >> 8;
  dim3 grid(n_groups, nb);
  repack_q6k_tile16_soa_kernel<<<grid, 16, 0, stream>>>(d_src_q6k, d_dst_repack16, N, nb);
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
  const bool s_wave_copy = []() {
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

static inline bool glimmer_iq3_nt_stagger_enabled() {
  // Wave s11p48: Default 0 for safe RX 7800 XT silicon A/B
  static const bool s_nt_stagger = read_env_bool("STRATA_GLIMMER_IQ3_NT_STAGGER", false);
  return s_nt_stagger;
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
    dim3 grid, hipStream_t stream, bool skew, bool wave_copy, bool direct_a, bool nt_stagger,
    const uint8_t* w, const uint16_t* x, float* y, int M, int N, int K) {
  dispatch_iq3xxs_nobank_flags<M_TILES>(skew, wave_copy, direct_a, [&](auto sk, auto wc, auto da) {
    dispatch_bool1(nt_stagger, [&](auto nt) {
      gemm_wmma_iq3xxs_kernel<M_TILES, SPLIT_K, true, true, sk.value, wc.value, da.value, nt.value>
          <<<grid, 128, 0, stream>>>(w, x, y, M, N, K);
    });
  });
}

template <int M_TILES>
static inline void dispatch_iq3xxs_pair_nobank(
    dim3 grid, hipStream_t stream, bool skew, bool wave_copy, bool direct_a, bool nt_stagger,
    const uint8_t* w0, const uint8_t* w1, const uint16_t* x, float* y0, float* y1, int M, int N, int K) {
  dispatch_iq3xxs_nobank_flags<M_TILES>(skew, wave_copy, direct_a, [&](auto sk, auto wc, auto da) {
    dispatch_bool1(nt_stagger, [&](auto nt) {
      gemm_wmma_iq3xxs_pair_kernel<M_TILES, true, true, sk.value, wc.value, da.value, nt.value>
          <<<grid, 128, 0, stream>>>(w0, w1, x, y0, y1, M, N, K);
    });
  });
}

template <int M_TILES>
static inline void dispatch_iq3xxs_fused_gu_silu_nobank(
    dim3 grid, hipStream_t stream, bool skew, bool wave_copy, bool direct_a, bool nt_stagger,
    const uint8_t* wg, const uint8_t* wu, const uint16_t* x, float* o32, uint16_t* o16, int M, int N, int K) {
  dispatch_iq3xxs_nobank_flags<M_TILES>(skew, wave_copy, direct_a, [&](auto sk, auto wc, auto da) {
    dispatch_bool1(nt_stagger, [&](auto nt) {
      gemm_wmma_iq3xxs_fused_gu_silu_kernel<M_TILES, true, true, sk.value, wc.value, da.value, nt.value>
          <<<grid, 128, 0, stream>>>(wg, wu, x, o32, o16, M, N, K);
    });
  });
}

// A 256-thread group covers 128 columns with the same 16 KiB X tile.
template<class Launch>
static inline void dispatch_prefill_tile(int M, int N, int rows, Launch launch) {
  static const bool enabled = read_env_bool("STRATA_GLIMMER_PREFILL_BN128", true);
  // Avoid starving CUs on short grids. On 256-row batches, only large
  // projections consistently benefited in both packed formats.
  const bool enough_work = M >= 512 || (N >= 16384 && M >= 128);
  dispatch_bool1(enabled && enough_work, [&](auto share) {
    constexpr int threads = share.value ? 256 : 128;
    constexpr int cols = threads / 2;
    launch(std::integral_constant<int, threads>{}, dim3((N + cols - 1) / cols, (M + rows - 1) / rows));
  });
}

// Share dispatch between single projections and paired Q/K or gate/up.
static void launch_iq3xxs_prefill(const uint8_t* w, const uint16_t* x, float* y,
    int M, int N, int K, hipStream_t stream, bool repacked, bool stagger) {
  const int gx = (N + 63) / 64;
  static const bool swizzled = read_env_bool("STRATA_GLIMMER_XXS_XOR", true);
  dim3 grid(gx, (M + 63) / 64);
  if (swizzled && repacked && !stagger && N >= 4096) {
    // Uniform full tiles only. Narrow N and small grids lose too many waves.
    const bool wide = M % 128 == 0 && M >= 256 &&
        ((M == 256) || (M >= 512 && N >= 6656) || N >= 19968);
    dispatch_prefill_tile(M, N, wide ? 128 : 64, [&](auto size, dim3 tiles) {
      constexpr int threads = size.value;
      if (wide)
        gemm_wmma_iq3xxs_pf64_kernel<true, false, 128, true, threads><<<tiles, threads, 0, stream>>>(
            w, x, y, M, N, K);
      else
        gemm_wmma_iq3xxs_pf64_kernel<true, false, 64, true, threads><<<tiles, threads, 0, stream>>>(
            w, x, y, M, N, K);
    });
    return;
  }
  if (!repacked)
    gemm_wmma_iq3xxs_pf64_kernel<false, false><<<grid, 128, 0, stream>>>(w, x, y, M, N, K);
  else if (stagger)
    gemm_wmma_iq3xxs_pf64_kernel<true, true><<<grid, 128, 0, stream>>>(w, x, y, M, N, K);
  else
    gemm_wmma_iq3xxs_pf64_kernel<true, false><<<grid, 128, 0, stream>>>(w, x, y, M, N, K);
}

void launch_gemm_wmma_iq3xxs(
    const uint8_t* d_w_iq3xxs, const uint16_t* d_x_f16, float* d_y_f32,
    int M, int N, int K, hipStream_t stream, bool repacked16) {
  const bool nobank = repacked16 && glimmer_iq3_nobank_enabled();
  const bool skew = nobank && glimmer_iq3_skew_enabled();
  const bool wave_copy = glimmer_iq3_wave_copy_enabled();
  const bool direct_a = glimmer_iq3_direct_a_enabled();
  const bool nt_stagger = repacked16 && glimmer_iq3_nt_stagger_enabled();
  if (M <= 16) {
    if (K >= 16384 && N <= 8192) {
      (void)hipMemsetAsync(d_y_f32, 0, static_cast<size_t>(M) * N * sizeof(float), stream);
      dim3 grid((N + 63) / 64, 1, 2);
      if (repacked16) {
        if (nobank) {
          dispatch_iq3xxs_nobank<1, 2>(grid, stream, skew, wave_copy, direct_a, nt_stagger, d_w_iq3xxs, d_x_f16, d_y_f32, M, N, K);
        } else if (nt_stagger) {
          gemm_wmma_iq3xxs_kernel<1, 2, true, false, true, false, false, true><<<grid, 128, 0, stream>>>(d_w_iq3xxs, d_x_f16, d_y_f32, M, N, K);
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
          dispatch_iq3xxs_nobank<1, 1>(grid, stream, skew, wave_copy, direct_a, nt_stagger, d_w_iq3xxs, d_x_f16, d_y_f32, M, N, K);
        } else if (nt_stagger) {
          gemm_wmma_iq3xxs_kernel<1, 1, true, false, true, false, false, true><<<grid, 128, 0, stream>>>(d_w_iq3xxs, d_x_f16, d_y_f32, M, N, K);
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
          d_w_iq3xxs, d_x_f16, d_y_f32, M, N, K, stream, skew, wave_copy, /*bn=*/0, nt_stagger);
    } else {
      launch_iq3xxs_prefill(d_w_iq3xxs, d_x_f16, d_y_f32, M, N, K, stream, repacked16, nt_stagger);
    }
  } else {
    dim3 grid((N + 63) / 64, (M + 31) / 32);
    if (repacked16) {
      if (nobank) {
        dispatch_iq3xxs_nobank<2, 1>(grid, stream, skew, wave_copy, false, nt_stagger, d_w_iq3xxs, d_x_f16, d_y_f32, M, N, K);
      } else if (nt_stagger) {
        gemm_wmma_iq3xxs_kernel<2, 1, true, false, true, false, false, true><<<grid, 128, 0, stream>>>(d_w_iq3xxs, d_x_f16, d_y_f32, M, N, K);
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
  const bool nt_stagger = repacked16 && glimmer_iq3_nt_stagger_enabled();
  const int nb_n = (N + 63) / 64;
  if (M <= 16) {
    dim3 grid(nb_n * 2, 1);
    if (repacked16) {
      if (nobank) {
        dispatch_iq3xxs_pair_nobank<1>(grid, stream, skew, wave_copy, direct_a, nt_stagger, d_w0_iq3xxs, d_w1_iq3xxs, d_x_f16, d_y0_f32, d_y1_f32, M, N, K);
      } else if (nt_stagger) {
        gemm_wmma_iq3xxs_pair_kernel<1, true, false, true, false, false, true><<<grid, 128, 0, stream>>>(
          d_w0_iq3xxs, d_w1_iq3xxs, d_x_f16, d_y0_f32, d_y1_f32, M, N, K);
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
          d_w0_iq3xxs, d_w1_iq3xxs, d_x_f16, d_y0_f32, d_y1_f32, M, N, K, stream, skew, wave_copy, /*bn=*/0, nt_stagger);
    } else {
      launch_iq3xxs_prefill(d_w0_iq3xxs, d_x_f16, d_y0_f32, M, N, K, stream, repacked16, nt_stagger);
      launch_iq3xxs_prefill(d_w1_iq3xxs, d_x_f16, d_y1_f32, M, N, K, stream, repacked16, nt_stagger);
    }
  } else {
    dim3 grid(nb_n * 2, (M + 31) / 32);
    if (repacked16) {
      if (nobank) {
        dispatch_iq3xxs_pair_nobank<2>(grid, stream, skew, wave_copy, false, nt_stagger, d_w0_iq3xxs, d_w1_iq3xxs, d_x_f16, d_y0_f32, d_y1_f32, M, N, K);
      } else if (nt_stagger) {
        gemm_wmma_iq3xxs_pair_kernel<2, true, false, true, false, false, true><<<grid, 128, 0, stream>>>(
          d_w0_iq3xxs, d_w1_iq3xxs, d_x_f16, d_y0_f32, d_y1_f32, M, N, K);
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
  const bool nt_stagger = repacked16 && glimmer_iq3_nt_stagger_enabled();
  if (M <= 16) {
    dim3 grid((N + 63) / 64, 1);
    if (repacked16) {
      if (nobank) {
        dispatch_iq3xxs_fused_gu_silu_nobank<1>(grid, stream, skew, wave_copy, direct_a, nt_stagger, d_w_gate_iq3xxs, d_w_up_iq3xxs, d_x_f16, d_out_f32, d_out_f16, M, N, K);
      } else if (nt_stagger) {
        gemm_wmma_iq3xxs_fused_gu_silu_kernel<1, true, false, true, false, false, true><<<grid, 128, 0, stream>>>(
          d_w_gate_iq3xxs, d_w_up_iq3xxs, d_x_f16, d_out_f32, d_out_f16, M, N, K);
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
          d_w_gate_iq3xxs, d_w_up_iq3xxs, d_x_f16, d_out_f32, d_out_f16, M, N, K, stream, skew, wave_copy, /*bn=*/0, nt_stagger);
    } else {
      dim3 grid((N + 63) / 64, (M + 63) / 64);
      static const bool swizzled = read_env_bool("STRATA_GLIMMER_XXS_GU_XOR", true);
      if (swizzled && repacked16 && !nt_stagger) {
        gemm_wmma_iq3xxs_fused_gu_silu_pf64_kernel<true, false, true><<<grid, 128, 0, stream>>>(
            d_w_gate_iq3xxs, d_w_up_iq3xxs, d_x_f16, d_out_f32, d_out_f16, M, N, K);
      } else if (repacked16) {
        if (nt_stagger) {
          gemm_wmma_iq3xxs_fused_gu_silu_pf64_kernel<true, true><<<grid, 128, 0, stream>>>(
              d_w_gate_iq3xxs, d_w_up_iq3xxs, d_x_f16, d_out_f32, d_out_f16, M, N, K);
        } else {
          gemm_wmma_iq3xxs_fused_gu_silu_pf64_kernel<true, false><<<grid, 128, 0, stream>>>(
              d_w_gate_iq3xxs, d_w_up_iq3xxs, d_x_f16, d_out_f32, d_out_f16, M, N, K);
        }
      } else {
        gemm_wmma_iq3xxs_fused_gu_silu_pf64_kernel<false, false><<<grid, 128, 0, stream>>>(
            d_w_gate_iq3xxs, d_w_up_iq3xxs, d_x_f16, d_out_f32, d_out_f16, M, N, K);
      }
    }
  } else {
    dim3 grid((N + 63) / 64, (M + 31) / 32);
    if (repacked16) {
      if (nobank) {
        dispatch_iq3xxs_fused_gu_silu_nobank<2>(grid, stream, skew, wave_copy, false, nt_stagger, d_w_gate_iq3xxs, d_w_up_iq3xxs, d_x_f16, d_out_f32, d_out_f16, M, N, K);
      } else if (nt_stagger) {
        gemm_wmma_iq3xxs_fused_gu_silu_kernel<2, true, false, true, false, false, true><<<grid, 128, 0, stream>>>(
          d_w_gate_iq3xxs, d_w_up_iq3xxs, d_x_f16, d_out_f32, d_out_f16, M, N, K);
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

static inline bool glimmer_m1_tile16_gemv_enabled() noexcept;
template <int QType, int Rows = 1>
__global__ void __launch_bounds__(64, 8)
glimmer_gemv_tile16_kquant_f16_kernel(
    const uint8_t* __restrict__ W, const uint16_t* __restrict__ X,
    float* __restrict__ Y, int N, int K, float output_mult, float softcap);

void launch_gemm_wmma_q4k(
    const uint8_t* d_w_q4k, const uint16_t* d_x_f16, float* d_y_f32,
    int M, int N, int K, float output_mult, float softcap, hipStream_t stream, bool repacked16) {
  if (M == 1 && repacked16 && glimmer_m1_tile16_gemv_enabled()) {
    dim3 grid((N + 31) / 32, 1);
    glimmer_gemv_tile16_kquant_f16_kernel<12><<<grid, 64, 0, stream>>>(
        d_w_q4k, d_x_f16, d_y_f32, N, K, output_mult, softcap);
    return;
  }
  if (M <= 16) {
    if (df2_draft_fuse_enabled()) {
      launch_df2_gemm_wmma_q4k_m16_direct_a(
          d_w_q4k, d_x_f16, d_y_f32, M, N, K, output_mult, softcap, stream, repacked16);
      return;
    }
    static const bool s_q4k_nt_stagger = read_env_bool("STRATA_GLIMMER_Q4K_NT_STAGGER", false);
    static const bool s_q4k_m16_xor = read_env_bool("STRATA_GLIMMER_Q4K_M16_XOR", true);
    dim3 grid((N + 63) / 64, 1);
    if (repacked16) {
      if (s_q4k_nt_stagger) {
        gemm_wmma_q4k_kernel<1, true, true><<<grid, 128, 0, stream>>>(d_w_q4k, d_x_f16, d_y_f32, M, N, K, output_mult, softcap);
      } else if (s_q4k_m16_xor) {
        gemm_wmma_q4k_kernel<1, true, false, true, 128><<<grid, 128, 0, stream>>>(d_w_q4k, d_x_f16, d_y_f32, M, N, K, output_mult, softcap);
      } else {
        gemm_wmma_q4k_kernel<1, true, false><<<grid, 128, 0, stream>>>(d_w_q4k, d_x_f16, d_y_f32, M, N, K, output_mult, softcap);
      }
    } else {
      gemm_wmma_q4k_kernel<1, false, false><<<grid, 128, 0, stream>>>(d_w_q4k, d_x_f16, d_y_f32, M, N, K, output_mult, softcap);
    }
  } else {
    static const bool s_q4k_nt_stagger = read_env_bool("STRATA_GLIMMER_Q4K_NT_STAGGER", false);
    dim3 grid((N + 63) / 64, (M + 31) / 32);
    static const bool swizzle = read_env_bool("STRATA_GLIMMER_Q4K_XOR", true);
    if (swizzle && repacked16 && !s_q4k_nt_stagger && M >= 128 && N >= 4096) {
      dispatch_prefill_tile(M, N, 32, [&](auto size, dim3 tiles) {
        constexpr int threads = size.value;
        gemm_wmma_q4k_kernel<2, true, false, true, threads><<<tiles, threads, 0, stream>>>(
            d_w_q4k, d_x_f16, d_y_f32, M, N, K, output_mult, softcap);
      });
      return;
    }
    if (repacked16) {
      if (s_q4k_nt_stagger) {
        gemm_wmma_q4k_kernel<2, true, true><<<grid, 128, 0, stream>>>(d_w_q4k, d_x_f16, d_y_f32, M, N, K, output_mult, softcap);
      } else {
        gemm_wmma_q4k_kernel<2, true, false><<<grid, 128, 0, stream>>>(d_w_q4k, d_x_f16, d_y_f32, M, N, K, output_mult, softcap);
      }
    } else {
      gemm_wmma_q4k_kernel<2, false, false><<<grid, 128, 0, stream>>>(d_w_q4k, d_x_f16, d_y_f32, M, N, K, output_mult, softcap);
    }
  }
}

void launch_gemm_wmma_q4k_qkv_m16(
    const uint8_t* d_wq_q4k, const uint8_t* d_wk_q4k, const uint8_t* d_wv_q4k,
    const uint16_t* d_x_f16,
    float* d_yq_f32, float* d_yk_f32, float* d_yv_f32,
    int M, int Nq, int Nk, int Nv, int K,
    hipStream_t stream, bool repacked16, bool use_bn4) {
  if (M > 16) {
    if (Nq > 0) launch_gemm_wmma_q4k(d_wq_q4k, d_x_f16, d_yq_f32, M, Nq, K, 1.0f, 0.0f, stream, repacked16);
    if (Nk > 0) launch_gemm_wmma_q4k(d_wk_q4k, d_x_f16, d_yk_f32, M, Nk, K, 1.0f, 0.0f, stream, repacked16);
    if (Nv > 0) launch_gemm_wmma_q4k(d_wv_q4k, d_x_f16, d_yv_f32, M, Nv, K, 1.0f, 0.0f, stream, repacked16);
    return;
  }
  static const bool s_q4k_db_h2 = read_env_bool("STRATA_GLIMMER_Q4K_DB_H2", false);
  static const bool s_q4k_nt_stagger = read_env_bool("STRATA_GLIMMER_Q4K_NT_STAGGER", false);
  if (use_bn4) {
    const int grid = ((Nq + 63) / 64) + ((Nk + 63) / 64) + ((Nv + 63) / 64);
    if (repacked16) {
      if (s_q4k_db_h2 && s_q4k_nt_stagger) {
        gemm_wmma_q4k_qkv_m16_kernel<true, 4, true, true><<<grid, 128, 0, stream>>>(
            d_wq_q4k, d_wk_q4k, d_wv_q4k, d_x_f16, d_yq_f32, d_yk_f32, d_yv_f32, M, Nq, Nk, Nv, K);
      } else if (s_q4k_db_h2) {
        gemm_wmma_q4k_qkv_m16_kernel<true, 4, true, false><<<grid, 128, 0, stream>>>(
            d_wq_q4k, d_wk_q4k, d_wv_q4k, d_x_f16, d_yq_f32, d_yk_f32, d_yv_f32, M, Nq, Nk, Nv, K);
      } else if (s_q4k_nt_stagger) {
        gemm_wmma_q4k_qkv_m16_kernel<true, 4, false, true><<<grid, 128, 0, stream>>>(
            d_wq_q4k, d_wk_q4k, d_wv_q4k, d_x_f16, d_yq_f32, d_yk_f32, d_yv_f32, M, Nq, Nk, Nv, K);
      } else {
        gemm_wmma_q4k_qkv_m16_kernel<true, 4, false, false><<<grid, 128, 0, stream>>>(
            d_wq_q4k, d_wk_q4k, d_wv_q4k, d_x_f16, d_yq_f32, d_yk_f32, d_yv_f32, M, Nq, Nk, Nv, K);
      }
    } else {
      gemm_wmma_q4k_qkv_m16_kernel<false, 4, false, false><<<grid, 128, 0, stream>>>(
          d_wq_q4k, d_wk_q4k, d_wv_q4k, d_x_f16, d_yq_f32, d_yk_f32, d_yv_f32, M, Nq, Nk, Nv, K);
    }
  } else {
    const int grid = ((Nq + 31) / 32) + ((Nk + 31) / 32) + ((Nv + 31) / 32);
    if (repacked16) {
      if (s_q4k_db_h2 && s_q4k_nt_stagger) {
        gemm_wmma_q4k_qkv_m16_kernel<true, 2, true, true><<<grid, 64, 0, stream>>>(
            d_wq_q4k, d_wk_q4k, d_wv_q4k, d_x_f16, d_yq_f32, d_yk_f32, d_yv_f32, M, Nq, Nk, Nv, K);
      } else if (s_q4k_db_h2) {
        gemm_wmma_q4k_qkv_m16_kernel<true, 2, true, false><<<grid, 64, 0, stream>>>(
            d_wq_q4k, d_wk_q4k, d_wv_q4k, d_x_f16, d_yq_f32, d_yk_f32, d_yv_f32, M, Nq, Nk, Nv, K);
      } else if (s_q4k_nt_stagger) {
        gemm_wmma_q4k_qkv_m16_kernel<true, 2, false, true><<<grid, 64, 0, stream>>>(
            d_wq_q4k, d_wk_q4k, d_wv_q4k, d_x_f16, d_yq_f32, d_yk_f32, d_yv_f32, M, Nq, Nk, Nv, K);
      } else {
        gemm_wmma_q4k_qkv_m16_kernel<true, 2, false, false><<<grid, 64, 0, stream>>>(
            d_wq_q4k, d_wk_q4k, d_wv_q4k, d_x_f16, d_yq_f32, d_yk_f32, d_yv_f32, M, Nq, Nk, Nv, K);
      }
    } else {
      gemm_wmma_q4k_qkv_m16_kernel<false, 2, false, false><<<grid, 64, 0, stream>>>(
          d_wq_q4k, d_wk_q4k, d_wv_q4k, d_x_f16, d_yq_f32, d_yk_f32, d_yv_f32, M, Nq, Nk, Nv, K);
    }
  }
}

void launch_gemm_wmma_q4k_fused_gate_up_silu(
    const uint8_t* d_w_gate_q4k, const uint8_t* d_w_up_q4k,
    const uint16_t* d_x_f16, uint16_t* d_out_f16,
    int M, int N, int K, hipStream_t stream, bool repacked16) {
  static const bool s_gu_direct_a = read_env_bool("STRATA_GLIMMER_DF2_GU_DIRECT_A", false);
  static const bool s_q4k_nt_stagger = read_env_bool("STRATA_GLIMMER_Q4K_NT_STAGGER", false);
  if (s_gu_direct_a && M > 0 && M <= 16 && (K & 255) == 0) {
    dim3 grid((N + 63) / 64, 1);
    if (repacked16) {
      if (s_q4k_nt_stagger) {
        df2_gemm_wmma_q4k_fused_gu_silu_m16_direct_a_kernel<true, 4, true><<<grid, 128, 0, stream>>>(
            d_w_gate_q4k, d_w_up_q4k, d_x_f16, d_out_f16, M, N, K);
      } else {
        df2_gemm_wmma_q4k_fused_gu_silu_m16_direct_a_kernel<true, 4, false><<<grid, 128, 0, stream>>>(
            d_w_gate_q4k, d_w_up_q4k, d_x_f16, d_out_f16, M, N, K);
      }
    } else {
      df2_gemm_wmma_q4k_fused_gu_silu_m16_direct_a_kernel<false, 4, false><<<grid, 128, 0, stream>>>(
          d_w_gate_q4k, d_w_up_q4k, d_x_f16, d_out_f16, M, N, K);
    }
    return;
  }
  dim3 grid((N + 63) / 64, (M + 15) / 16);
  if (repacked16) {
    if (s_q4k_nt_stagger) {
      gemm_wmma_q4k_fused_gu_silu_kernel<true, true><<<grid, 128, 0, stream>>>(
          d_w_gate_q4k, d_w_up_q4k, d_x_f16, d_out_f16, M, N, K);
    } else {
      gemm_wmma_q4k_fused_gu_silu_kernel<true, false><<<grid, 128, 0, stream>>>(
          d_w_gate_q4k, d_w_up_q4k, d_x_f16, d_out_f16, M, N, K);
    }
  } else {
    gemm_wmma_q4k_fused_gu_silu_kernel<false, false><<<grid, 128, 0, stream>>>(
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

void launch_gemm_wmma_q8_0_kv_pair_part(
    const uint8_t* d_wk_q8_0, const uint8_t* d_wv_q8_0,
    const uint16_t* d_x_f16, float* d_yk_part_f32, float* d_yv_part_f32,
    int M, int N, int K, hipStream_t stream) {
  dim3 grid(static_cast<unsigned int>((N + 15) / 16),
            static_cast<unsigned int>(kKvPairPartSplitK));
  gemm_wmma_q8_0_kv_pair_part_kernel<<<grid, 32, 0, stream>>>(
      d_wk_q8_0, d_wv_q8_0, d_x_f16, d_yk_part_f32, d_yv_part_f32,
      M, N, K, kKvPairPartSplitK);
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

void launch_embd_bf16_batched(
    const uint16_t* d_tok_embd_bf16, const int32_t* d_tokens, float* d_out_f32,
    int M, int H, int apply_embd_norm, float eps, hipStream_t stream) {
  if (d_tok_embd_bf16 == nullptr || d_tokens == nullptr || d_out_f32 == nullptr || M <= 0 || H <= 0) return;
  embd_bf16_batched_kernel<<<M, 256, 0, stream>>>(
      d_tok_embd_bf16, d_tokens, d_out_f32, M, H, apply_embd_norm, eps);
}

void launch_embd_q6k_batched(
    const uint8_t* d_tok_embd_q6k, const int32_t* d_tokens, float* d_out_f32,
    int M, int H, int apply_embd_norm, float eps, hipStream_t stream) {
  if (d_tok_embd_q6k == nullptr || d_tokens == nullptr || d_out_f32 == nullptr ||
      M <= 0 || H <= 0 || ((H & 255) != 0)) return;
  embd_q6k_batched_kernel<<<M, 256, 0, stream>>>(
      d_tok_embd_q6k, d_tokens, d_out_f32, M, H, apply_embd_norm, eps);
}

void launch_embd_iq3s_batched(
    const uint8_t* d_tok_embd_iq3s, const int32_t* d_tokens, float* d_out_f32,
    int M, int H, int apply_embd_norm, float eps, hipStream_t stream) {
  if (d_tok_embd_iq3s == nullptr || d_tokens == nullptr || d_out_f32 == nullptr ||
      M <= 0 || H <= 0 || ((H & 255) != 0)) return;
  embd_iq3s_batched_kernel<<<M, 256, 0, stream>>>(
      d_tok_embd_iq3s, d_tokens, 0, d_out_f32, M, H, apply_embd_norm, eps);
}

void launch_embd_iq3s_single(
    const uint8_t* d_tok_embd_iq3s, int32_t token_id, float* d_out_f32,
    int H, hipStream_t stream) {
  if (d_tok_embd_iq3s == nullptr || d_out_f32 == nullptr || H <= 0 || ((H & 255) != 0)) return;
  embd_iq3s_batched_kernel<<<1, 256, 0, stream>>>(
      d_tok_embd_iq3s, nullptr, token_id, d_out_f32, 1, H, 0, 1.0e-5f);
}

void launch_embd_q8_0_batched(
    const uint8_t* d_tok_embd_q8_0, const int32_t* d_tokens, float* d_out_f32,
    int M, int H, int apply_embd_norm, float eps, hipStream_t stream) {
  if (d_tok_embd_q8_0 == nullptr || d_tokens == nullptr || d_out_f32 == nullptr ||
      M <= 0 || H <= 0) return;
  embd_q8_0_batched_kernel<<<M, 256, 0, stream>>>(
      d_tok_embd_q8_0, d_tokens, d_out_f32, M, H, apply_embd_norm, eps);
}

void launch_f32_to_f16_batched(const float* d_in, uint16_t* d_out, int total_elems, hipStream_t stream) {
  f32_to_f16_batched_kernel<<<(total_elems + 255) / 256, 256, 0, stream>>>(d_in, d_out, total_elems);
}

void launch_rmsnorm_batched_f16(
    const float* d_in_f32, const float* d_w_f32, float* d_out_f32, uint16_t* d_out_f16,
    int M, int H, float eps, hipStream_t stream) {
  const auto plan = strata::gfx1101::ext_wave5::plan_fused_norm_or_swiglu_w32(
      static_cast<uint32_t>(H > 0 ? H : 1));
  rmsnorm_batched_f16_kernel<<<M, plan.threads_per_wg, 0, stream>>>(
      d_in_f32, d_w_f32, d_out_f32, d_out_f16, H, eps);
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
  static const bool s_norm_i8_vec4 = read_env_bool("STRATA_GLIMMER_NORM_I8_VEC4", false);
  if (s_norm_i8_vec4 && (H & 31) == 0) {
    rmsnorm_batched_f16_i8_vec4_kernel<<<M, 256, 0, stream>>>(
        d_in, d_w, d_out_f32, d_out_f16, d_out_q8, d_out_scale, M, H, eps);
    return;
  }
  rmsnorm_batched_f16_i8_kernel<<<M, 256, 0, stream>>>(
      d_in, d_w, d_out_f32, d_out_f16, d_out_q8, d_out_scale, M, H, eps);
}

void launch_post_norm_res_next_norm_batched_f16_i8(
    float* d_res_f32, const float* d_sub_f32, const float* d_w_post, const float* d_w_next,
    float* d_norm_f32, uint16_t* d_norm_f16,
    int8_t* d_norm_q8, float* d_norm_scale,
    int M, int H, float eps_post, float eps_next, hipStream_t stream) {
  static const bool s_norm_i8_vec4 = read_env_bool("STRATA_GLIMMER_NORM_I8_VEC4", false);
  if (M <= 0 || H <= 0) return;
  if (s_norm_i8_vec4 && (H & 31) == 0) {
    if (H <= 8160) {
      post_norm_res_next_norm_batched_f16_i8_vec4_1024_kernel<<<M, 1024, 0, stream>>>(
          d_res_f32, d_sub_f32, d_w_post, d_w_next, d_norm_f32, d_norm_f16, d_norm_q8, d_norm_scale,
          M, H, eps_post, eps_next);
      return;
    }
    post_norm_res_next_norm_batched_f16_i8_vec4_kernel<<<M, 256, 0, stream>>>(
        d_res_f32, d_sub_f32, d_w_post, d_w_next, d_norm_f32, d_norm_f16, d_norm_q8, d_norm_scale,
        M, H, eps_post, eps_next);
    return;
  }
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
    const int32_t* d_pos_ptr,
    const float* d_k_part, const float* d_v_part, int part_stride) {
  if (M <= 0 || n_q_heads <= 0 || n_kv_heads <= 0 || kv_cap <= 0 ||
      !d_q || !d_k || !d_v || (!d_k_cache != !d_v_cache)) return;
  const float safe_theta = (std::isfinite(rope_theta) && rope_theta > 0.0f) ? rope_theta : 10000.0f;
  const float neg_log2_theta_div64 = apply_rope ? (-log2f(safe_theta) * (2.0f / 128.0f)) : 0.0f;
  dim3 grid(n_q_heads + n_kv_heads, M);
  qknorm_rope_kvstore_batched_kernel<<<grid, 64, 0, stream>>>(
      d_q, d_k, d_v, d_q_norm, d_k_norm, d_k_cache, d_v_cache,
      start_pos, n_q_heads, n_kv_heads, kv_cap, apply_rope, is_neox, neg_log2_theta_div64, eps, d_pos_ptr,
      d_k_part, d_v_part, part_stride);
}

void launch_gqa_attn_wmma_prefill_f16(
    const float* d_q, const float* d_gate,
    const uint16_t* d_k_cache, const uint16_t* d_v_cache,
    float* d_out_f32, uint16_t* d_out_f16,
    int M, int start_pos, int is_swa, int swa_window, int kv_cap, hipStream_t stream,
    const int32_t* d_pos_ptr,
    int8_t* d_out_q8, float* d_out_q8_scale) {
  if (M <= 0 || kv_cap <= 0) return;
  dim3 grid(8, static_cast<unsigned int>((M + 15) / 16));
  w12::w12_gqa_attn_prefill_kernel<false><<<grid, 128, 0, stream>>>(
      d_q, d_gate, d_k_cache, d_v_cache, nullptr, nullptr,
      d_out_f32, d_out_f16, M, start_pos, is_swa, swa_window, kv_cap,
      d_pos_ptr, d_out_q8, d_out_q8_scale);
}

void launch_gqa_attn_wmma_prefill_q8(
    const float* d_q, const float* d_gate,
    const uint8_t* d_k_cache, const uint8_t* d_v_cache,
    float* d_out_f32, uint16_t* d_out_f16,
    int M, int start_pos, int kv_cap, hipStream_t stream,
    const int32_t* d_pos_ptr,
    int8_t* d_out_q8, float* d_out_q8_scale) {
  if (M <= 0 || kv_cap <= 0) return;
  dim3 grid(8, static_cast<unsigned int>((M + 15) / 16));
  w12::w12_gqa_attn_prefill_kernel<true><<<grid, 128, 0, stream>>>(
      d_q, d_gate, nullptr, nullptr, d_k_cache, d_v_cache,
      d_out_f32, d_out_f16, M, start_pos, 0, 0, kv_cap,
      d_pos_ptr, d_out_q8, d_out_q8_scale);
}

void launch_gqa_attn_causal_gated_batched(
    const float* d_q, const float* d_gate,
    const uint16_t* d_k_cache, const uint16_t* d_v_cache,
    float* d_out_f32, uint16_t* d_out_f16,
    int M, int start_pos, int is_swa, int swa_window, int kv_cap, hipStream_t stream,
    const int32_t* d_pos_ptr,
    int8_t* d_out_q8, float* d_out_q8_scale,
    void* d_splitk_scratch_540k) {
  static const bool s_wmma_f16 = read_env_bool("STRATA_GLIMMER_SWA_WMMA_PREFILL", true);
  if (s_wmma_f16 && M >= 32 && kv_cap > 0) {
    launch_gqa_attn_wmma_prefill_f16(
        d_q, d_gate, d_k_cache, d_v_cache, d_out_f32, d_out_f16,
        M, start_pos, is_swa, swa_window, kv_cap, stream, d_pos_ptr,
        d_out_q8, d_out_q8_scale);
    return;
  }
  static const bool s_swa_flash2 = read_env_bool("STRATA_GLIMMER_SWA_FLASH2", false);
  constexpr int kBN = 32;  // 16,384 B LDS -> 4 CTAs/CU on gfx1101
  // Wave s11p83: Flash2 tiled attention for M>=128 prefill (both SWA and Global FP16 KV).
  if (s_swa_flash2 && M >= 128 && kv_cap >= kBN) {
    const int eff_win = is_swa ? swa_window : (start_pos + M + 1);
    if (eff_win > 0 && (is_swa || kv_cap >= start_pos + M)) {
      dim3 grid(8, static_cast<unsigned int>((M + 15) / 16));
      gqa_attn_flash2_swa_kernel<kBN><<<grid, 128, 0, stream>>>(
          d_q, d_gate, d_k_cache, d_v_cache, d_out_f32, d_out_f16,
          M, start_pos, eff_win, kv_cap, d_pos_ptr, d_out_q8, d_out_q8_scale);
      return;
    }
  }
  static const bool s_swa_splitk = read_env_bool("STRATA_GLIMMER_SWA_SPLITK", true);
  if (s_swa_splitk && d_splitk_scratch_540k != nullptr && M <= 16 && M >= 1 &&
      (d_pos_ptr != nullptr || (start_pos + M) >= 512)) {
    const SplitScratch parts(d_splitk_scratch_540k);
    dim3 grid_sk(8, static_cast<unsigned int>(M), 4);
    gqa_attn_swa_shared_kv_gqa8x_splitk_kernel<<<grid_sk, 128, 0, stream>>>(
        d_q, d_k_cache, d_v_cache, parts.o, parts.m, parts.l,
        M, start_pos, is_swa, swa_window, kv_cap, d_pos_ptr);
    dim3 grid_red(32, static_cast<unsigned int>(M));
    gqa_attn_swa_splitk_reduce_kernel<true><<<grid_red, 32, 0, stream>>>(
        parts.o, parts.m, parts.l, d_gate, d_out_f32, d_out_f16,
        M, d_out_q8, d_out_q8_scale);
    return;
  }
  static const bool s_swa_gqa8x = read_env_bool("STRATA_GLIMMER_SWA_GQA8X", true);
  if (s_swa_gqa8x && M >= 16) {
    static const bool share = read_env_bool("STRATA_GLIMMER_SWA_PREFILL_SHARE", false);
    auto launch = [&]<int Rows>() {
      dim3 grid(8, static_cast<unsigned int>((M + Rows - 1) / Rows));
      gqa_attn_swa_shared_kv_gqa8x_kernel<Rows><<<grid, 128, 0, stream>>>(
          d_q, d_gate, d_k_cache, d_v_cache, d_out_f32, d_out_f16,
          M, start_pos, is_swa, swa_window, kv_cap, d_pos_ptr, d_out_q8, d_out_q8_scale);
    };
    if (share && M >= 64 && is_swa) launch.template operator()<4>();
    else launch.template operator()<1>();
    return;
  }
  if (d_out_q8 == nullptr && M <= 16 && verify_w2::verify_w2_enabled()) {
    verify_w2::launch_gqa16_swa_verify_vec4(
        d_q, d_gate, d_k_cache, d_v_cache, d_out_f32, d_out_f16,
        M, start_pos, is_swa, swa_window, kv_cap, stream, d_pos_ptr);
    return;
  }
  dim3 grid(32, M);
  gqa_attn_causal_gated_batched_kernel<<<grid, 32, 0, stream>>>(
      d_q, d_gate, d_k_cache, d_v_cache, d_out_f32, d_out_f16, start_pos, is_swa, swa_window, kv_cap,
      d_pos_ptr, d_out_q8, d_out_q8_scale);
}

void launch_qknorm_kvstore_q8_batched(
    float* d_q, float* d_k, const float* d_v,
    const float* d_q_norm, const float* d_k_norm,
    uint8_t* d_k_cache_q8, uint8_t* d_v_cache_q8,
    int M, int start_pos, int n_q_heads, int n_kv_heads, int kv_cap,
    float eps, hipStream_t stream, const int32_t* d_pos_ptr,
    const float* d_k_part, const float* d_v_part, int part_stride) {
  dim3 grid(n_q_heads + n_kv_heads, M);
  qknorm_kvstore_q8_batched_kernel<<<grid, 64, 0, stream>>>(
      d_q, d_k, d_v, d_q_norm, d_k_norm, d_k_cache_q8, d_v_cache_q8,
      start_pos, n_q_heads, n_kv_heads, kv_cap, eps, d_pos_ptr,
      d_k_part, d_v_part, part_stride);
}

void launch_gqa_attn_flash2_q8_prefill_splitk(
    const float* d_q, const float* d_gate,
    const uint8_t* d_k_cache_q8, const uint8_t* d_v_cache_q8,
    void* d_scratch_540k,
    float* d_out_f32, uint16_t* d_out_f16,
    int M, int start_pos, int kv_cap, hipStream_t stream,
    const int32_t* d_pos_ptr,
    int8_t* d_out_q8, float* d_out_q8_scale,
    uint32_t* d_tickets) {
  constexpr int kSplits = kFlash2SplitKDefaultSplits;
  if (d_scratch_540k == nullptr || M != kFlash2SplitKMaxM) {
    dim3 grid(8, (M + 15) / 16);
    gqa_attn_flash2_q8_prefill_kernel<<<grid, 128, 0, stream>>>(
        d_q, d_gate, d_k_cache_q8, d_v_cache_q8, d_out_f32, d_out_f16,
        M, start_pos, kv_cap, d_pos_ptr, d_out_q8, d_out_q8_scale);
    return;
  }
  const auto [d_part_o, d_part_m, d_part_l] = SplitScratch(d_scratch_540k);

  static const bool s_single_launch =
      read_env_bool("STRATA_GLIMMER_SPLITK_SINGLE_LAUNCH", false);
  dim3 grid_p1(8, 1, kSplits);
  if (s_single_launch && d_tickets != nullptr) {
    gqa_attn_flash2_q8_verify_splitk_single_launch_kernel<kSplits><<<grid_p1, 128, 0, stream>>>(
        d_q, d_gate, d_k_cache_q8, d_v_cache_q8, d_part_o, d_part_m, d_part_l,
        d_tickets, d_out_f32, d_out_f16, M, start_pos, kv_cap, d_pos_ptr,
        d_out_q8, d_out_q8_scale);
    return;
  }
  gqa_attn_flash2_q8_verify_splitk_kernel<kSplits><<<grid_p1, 128, 0, stream>>>(
      d_q, d_k_cache_q8, d_v_cache_q8, d_part_o, d_part_m, d_part_l,
      M, start_pos, kv_cap, d_pos_ptr);

  dim3 grid_p2(32, static_cast<unsigned int>(M));
  gqa_attn_flash2_q8_verify_splitk_reduce_kernel<kSplits><<<grid_p2, 32, 0, stream>>>(
      d_gate, d_part_o, d_part_m, d_part_l, d_out_f32, d_out_f16, M,
      d_out_q8, d_out_q8_scale);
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
  static const bool s_wmma_q8 = read_env_bool("STRATA_GLIMMER_GLOBAL_Q8_WMMA", true);
  if (s_wmma_q8 && M >= 32 && kv_cap > 0) {
    launch_gqa_attn_wmma_prefill_q8(
        d_q, d_gate, d_k_cache_q8, d_v_cache_q8, d_out_f32, d_out_f16,
        M, start_pos, kv_cap, stream, d_pos_ptr, nullptr, nullptr);
    return;
  }
  dim3 grid(8, (M + 15) / 16);
  gqa_attn_flash2_q8_prefill_kernel<<<grid, 128, 0, stream>>>(
      d_q, d_gate, d_k_cache_q8, d_v_cache_q8, d_out_f32, d_out_f16,
      M, start_pos, kv_cap, d_pos_ptr);
}
void launch_qknorm_kvstore_q4_batched(
    float* d_q, float* d_k, const float* d_v,
    const float* d_q_norm, const float* d_k_norm,
    uint8_t* d_k_cache_q4, uint8_t* d_v_cache_q4,
    int M, int start_pos, int n_q_heads, int n_kv_heads, int kv_cap,
    float eps, hipStream_t stream, const int32_t* d_pos_ptr,
    const float* d_k_part, const float* d_v_part, int part_stride) {
  dim3 grid(n_q_heads + n_kv_heads, M);
  qknorm_kvstore_q4_batched_kernel<<<grid, 32, 0, stream>>>(
      d_q, d_k, d_v, d_q_norm, d_k_norm, d_k_cache_q4, d_v_cache_q4,
      start_pos, n_q_heads, n_kv_heads, kv_cap, eps, d_pos_ptr,
      d_k_part, d_v_part, part_stride);
}

#ifndef STRATA_NATIVE_KFD_ONLY
void launch_gqa_attn_flash2_q4_prefill_splitk(
    const float* d_q, const float* d_gate,
    const uint8_t* d_k_cache_q4, const uint8_t* d_v_cache_q4,
    void* d_scratch_540k,
    float* d_out_f32, uint16_t* d_out_f16,
    int M, int start_pos, int kv_cap, hipStream_t stream,
    const int32_t* d_pos_ptr,
    int8_t* d_out_q8, float* d_out_q8_scale,
    uint32_t* d_tickets) {
  constexpr int kSplits = kFlash2SplitKDefaultSplits;
  if (d_scratch_540k == nullptr || M != kFlash2SplitKMaxM) {
    dim3 grid(8, (M + 15) / 16);
    gqa_attn_flash2_q4_prefill_kernel<<<grid, 128, 0, stream>>>(
        d_q, d_gate, d_k_cache_q4, d_v_cache_q4, d_out_f32, d_out_f16,
        M, start_pos, kv_cap, d_pos_ptr, d_out_q8, d_out_q8_scale);
    return;
  }
  const auto [d_part_o, d_part_m, d_part_l] = SplitScratch(d_scratch_540k);

  static const bool s_single_launch =
      read_env_bool("STRATA_GLIMMER_SPLITK_SINGLE_LAUNCH", false);
  dim3 grid_p1(8, 1, kSplits);
  if (s_single_launch && d_tickets != nullptr) {
    gqa_attn_flash2_q4_verify_splitk_single_launch_kernel<kSplits><<<grid_p1, 128, 0, stream>>>(
        d_q, d_gate, d_k_cache_q4, d_v_cache_q4, d_part_o, d_part_m, d_part_l,
        d_tickets, d_out_f32, d_out_f16, M, start_pos, kv_cap, d_pos_ptr,
        d_out_q8, d_out_q8_scale);
    return;
  }
  gqa_attn_flash2_q4_verify_splitk_kernel<kSplits><<<grid_p1, 128, 0, stream>>>(
      d_q, d_k_cache_q4, d_v_cache_q4, d_part_o, d_part_m, d_part_l,
      M, start_pos, kv_cap, d_pos_ptr);

  dim3 grid_p2(32, static_cast<unsigned int>(M));
  gqa_attn_flash2_q8_verify_splitk_reduce_kernel<kSplits><<<grid_p2, 32, 0, stream>>>(
      d_gate, d_part_o, d_part_m, d_part_l, d_out_f32, d_out_f16, M,
      d_out_q8, d_out_q8_scale);
}

void launch_gqa_attn_flash2_q4_prefill(
    const float* d_q, const float* d_gate,
    const uint8_t* d_k_cache_q4, const uint8_t* d_v_cache_q4,
    float* d_out_f32, uint16_t* d_out_f16,
    int M, int start_pos, int kv_cap, hipStream_t stream,
    const int32_t* d_pos_ptr,
    int8_t* d_out_q8, float* d_out_q8_scale) {
  dim3 grid(8, (M + 15) / 16);
  gqa_attn_flash2_q4_prefill_kernel<<<grid, 128, 0, stream>>>(
      d_q, d_gate, d_k_cache_q4, d_v_cache_q4, d_out_f32, d_out_f16,
      M, start_pos, kv_cap, d_pos_ptr, d_out_q8, d_out_q8_scale);
}
#endif  // !STRATA_NATIVE_KFD_ONLY

void launch_gqa_attn_causal_gated_q4_batched(
    const float* d_q, const float* d_gate,
    const uint8_t* d_k_cache_q4, const uint8_t* d_v_cache_q4,
    float* d_out_f32, uint16_t* d_out_f16,
    int M, int start_pos, int kv_cap, hipStream_t stream,
    const int32_t* d_pos_ptr,
    float* d_splitk_ws,
    int8_t* d_out_q8, float* d_out_q8_scale) {
  if (M == 1 && d_splitk_ws != nullptr && d_out_q8 == nullptr) {
    static const bool s_single_launch =
        read_env_bool("STRATA_GLIMMER_SPLITK_SINGLE_LAUNCH", false);
    constexpr int kSplits = kQ8SplitKDefaultSplits;
    if (s_single_launch) {
      float* d_part_m = d_splitk_ws;
      float* d_part_l = d_splitk_ws + kQ8SplitKMLFloats;
      auto* d_part_o = reinterpret_cast<uint16_t*>(d_splitk_ws + 2ULL * kQ8SplitKMLFloats);
      auto* d_tickets = reinterpret_cast<uint32_t*>(d_splitk_ws + 16608ULL);
      dim3 grid_p1(32, kSplits);
      gqa_attn_q4_splitk_decode_single_launch_kernel<kSplits><<<grid_p1, 32, 0, stream>>>(
          d_q, d_gate, d_k_cache_q4, d_v_cache_q4,
          d_part_m, d_part_l, d_part_o, d_tickets,
          d_out_f32, d_out_f16, start_pos, kv_cap, d_pos_ptr);
      return;
    }
    float* d_part_m = d_splitk_ws;
    float* d_part_l = d_splitk_ws + kSplits * 32;
    float* d_part_o = d_splitk_ws + kSplits * 64;
    dim3 grid_p1(32, kSplits);
    gqa_attn_q4_splitk_decode_kernel<kSplits><<<grid_p1, 32, 0, stream>>>(
        d_q, d_k_cache_q4, d_v_cache_q4, d_part_m, d_part_l, d_part_o,
        start_pos, kv_cap, d_pos_ptr);
    gqa_attn_q8_splitk_reduce_kernel<kSplits><<<32, 32, 0, stream>>>(
        d_gate, d_part_m, d_part_l, d_part_o, d_out_f32, d_out_f16);
    return;
  }
  dim3 grid(32, M);
  gqa_attn_causal_gated_q4_batched_kernel<<<grid, 32, 0, stream>>>(
      d_q, d_gate, d_k_cache_q4, d_v_cache_q4, d_out_f32, d_out_f16,
      start_pos, kv_cap, d_pos_ptr, d_out_q8, d_out_q8_scale);
}

void launch_qknorm_tree_kvstore_q4_batched(
    float* d_q, float* d_k, const float* d_v,
    const float* d_q_norm, const float* d_k_norm,
    uint8_t* d_k_tree_cache_q4, uint8_t* d_v_tree_cache_q4,
    int M, int n_q_heads, int n_kv_heads, int tree_kv_base,
    float eps, hipStream_t stream,
    const float* d_k_part, const float* d_v_part, int part_stride) {
  dim3 grid(n_q_heads + n_kv_heads, M);
  qknorm_tree_kvstore_q4_batched_kernel<<<grid, 32, 0, stream>>>(
      d_q, d_k, d_v, d_q_norm, d_k_norm, d_k_tree_cache_q4, d_v_tree_cache_q4,
      n_q_heads, n_kv_heads, tree_kv_base, eps, d_k_part, d_v_part, part_stride);
}

void launch_gqa_attn_tree_gated_q4_batched(
    const float* d_q, const float* d_gate,
    const uint8_t* d_k_cache_q4, const uint8_t* d_v_cache_q4,
    const uint8_t* d_k_tree_q4, const uint8_t* d_v_tree_q4,
    const uint16_t* d_tree_masks,
    float* d_out_f32, uint16_t* d_out_f16,
    int M, int base_pos, int kv_cap, int tree_kv_base,
    hipStream_t stream, const int32_t* d_pos_ptr) {
  dim3 grid(32, M);
  gqa_attn_tree_gated_q4_batched_kernel<<<grid, 32, 0, stream>>>(
      d_q, d_gate, d_k_cache_q4, d_v_cache_q4, d_k_tree_q4, d_v_tree_q4,
      d_tree_masks, d_out_f32, d_out_f16, M, base_pos, kv_cap, tree_kv_base, d_pos_ptr);
}

void launch_tree_kv_compact_accepted_q4(
    uint8_t* d_k_cache_q4, uint8_t* d_v_cache_q4,
    const uint8_t* d_k_tree_q4, const uint8_t* d_v_tree_q4,
    const int32_t* d_accepted_nodes, int accepted_len,
    int base_pos, int n_kv_heads, int kv_cap, int tree_kv_base,
    hipStream_t stream,
    const int32_t* d_pos_ptr,
    const int32_t* d_accepted_len) {
  const int max_len = (d_accepted_len != nullptr) ? 16 : accepted_len;
  if (max_len <= 0) return;
  dim3 grid(n_kv_heads, max_len);
  tree_kv_compact_accepted_q4_kernel<<<grid, 32, 0, stream>>>(
      d_k_cache_q4, d_v_cache_q4, d_k_tree_q4, d_v_tree_q4,
      d_accepted_nodes, accepted_len, base_pos, n_kv_heads, kv_cap, tree_kv_base,
      d_pos_ptr, d_accepted_len);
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
    float* d_splitk_ws,
    int8_t* d_out_q8, float* d_out_q8_scale) {
  static const bool s_flash2_prefill = read_env_bool("STRATA_GLIMMER_Q8_FLASH2_PREFILL", true);
  static const bool s_splitk_decode = read_env_bool("STRATA_GLIMMER_Q8_SPLITK_DECODE", true);

  if (s_flash2_prefill && M >= 16 && (d_pos_ptr != nullptr || (start_pos + M - 1) >= 256)) {
    dim3 grid(8, (M + 15) / 16);
    gqa_attn_flash2_q8_prefill_kernel<<<grid, 128, 0, stream>>>(
        d_q, d_gate, d_k_cache_q8, d_v_cache_q8, d_out_f32, d_out_f16,
        M, start_pos, kv_cap, d_pos_ptr, d_out_q8, d_out_q8_scale);
    return;
  }

  if (d_out_q8 == nullptr && M == 1 && d_splitk_ws != nullptr &&
      global_sk16_w4::is_global_q8_w4_enabled()) {
    if (global_sk16_w4::launch_gqa16_global_q8_sk16_w4(
            d_q, d_gate, d_k_cache_q8, d_v_cache_q8,
            d_splitk_ws, global_sk16_w4::kQ8SplitKWsFloatsW4,
            d_out_f32, d_out_f16, nullptr,
            start_pos, kv_cap, stream, d_pos_ptr)) {
      return;
    }
  }
  if (d_out_q8 == nullptr && M == 1 && d_splitk_ws != nullptr &&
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
    static const bool s_single_launch =
        read_env_bool("STRATA_GLIMMER_SPLITK_SINGLE_LAUNCH", false);
    constexpr int kSplits = kQ8SplitKDefaultSplits;
    if (s_single_launch) {
      float* d_part_m = d_splitk_ws;
      float* d_part_l = d_splitk_ws + kQ8SplitKMLFloats;
      auto* d_part_o = reinterpret_cast<uint16_t*>(d_splitk_ws + 2ULL * kQ8SplitKMLFloats);
      auto* d_tickets = reinterpret_cast<uint32_t*>(d_splitk_ws + 16608ULL);
      dim3 grid_p1(32, kSplits);
      gqa_attn_q8_splitk_decode_single_launch_kernel<kSplits><<<grid_p1, 32, 0, stream>>>(
          d_q, d_gate, d_k_cache_q8, d_v_cache_q8,
          d_part_m, d_part_l, d_part_o, d_tickets,
          d_out_f32, d_out_f16, start_pos, kv_cap, d_pos_ptr,
          d_out_q8, d_out_q8_scale);
      return;
    }
    float* d_part_m = d_splitk_ws;                              // [0..128)
    float* d_part_l = d_splitk_ws + kQ8SplitKMLFloats;          // [128..256)
    float* d_part_o = d_splitk_ws + 2ULL * kQ8SplitKMLFloats;   // [256..16640)
    dim3 grid_p1(32, kSplits);
    gqa_attn_q8_splitk_decode_kernel<kSplits><<<grid_p1, 32, 0, stream>>>(
        d_q, d_k_cache_q8, d_v_cache_q8, d_part_m, d_part_l, d_part_o,
        start_pos, kv_cap, d_pos_ptr);
    gqa_attn_q8_splitk_reduce_kernel<kSplits><<<32, 32, 0, stream>>>(
        d_gate, d_part_m, d_part_l, d_part_o, d_out_f32, d_out_f16, d_out_q8, d_out_q8_scale);
    return;
  }

  dim3 grid(32, M);
  gqa_attn_causal_gated_q8_batched_kernel<<<grid, 32, 0, stream>>>(
      d_q, d_gate, d_k_cache_q8, d_v_cache_q8, d_out_f32, d_out_f16,
      start_pos, kv_cap, d_pos_ptr, d_out_q8, d_out_q8_scale);
}

void launch_qknorm_rope_tree_batched(
    float* d_q, float* d_k, const float* d_v,
    const float* d_q_norm, const float* d_k_norm,
    uint16_t* d_k_tree_cache, uint16_t* d_v_tree_cache,
    const int32_t* d_tree_depth,
    int M, int base_pos, int n_q_heads, int n_kv_heads, int tree_kv_base,
    int apply_rope, int is_neox, float rope_theta, float eps, hipStream_t stream,
    const int32_t* d_pos_ptr,
    const float* d_k_part, const float* d_v_part, int part_stride) {
  const float neg_log2_theta_div64 = apply_rope ? (-log2f(rope_theta) * (1.0f / 64.0f)) : 0.0f;
  dim3 grid(n_q_heads + n_kv_heads, M);
  qknorm_rope_tree_batched_kernel<<<grid, 64, 0, stream>>>(
      d_q, d_k, d_v, d_q_norm, d_k_norm, d_k_tree_cache, d_v_tree_cache,
      d_tree_depth, base_pos, n_q_heads, n_kv_heads, tree_kv_base,
      apply_rope, is_neox, neg_log2_theta_div64, eps, d_pos_ptr,
      d_k_part, d_v_part, part_stride);
}

void launch_qknorm_tree_kvstore_q8_batched(
    float* d_q, float* d_k, const float* d_v,
    const float* d_q_norm, const float* d_k_norm,
    uint8_t* d_k_tree_cache_q8, uint8_t* d_v_tree_cache_q8,
    int M, int n_q_heads, int n_kv_heads, int tree_kv_base,
    float eps, hipStream_t stream,
    const float* d_k_part, const float* d_v_part, int part_stride) {
  dim3 grid(n_q_heads + n_kv_heads, M);
  qknorm_tree_kvstore_q8_batched_kernel<<<grid, 32, 0, stream>>>(
      d_q, d_k, d_v, d_q_norm, d_k_norm, d_k_tree_cache_q8, d_v_tree_cache_q8,
      n_q_heads, n_kv_heads, tree_kv_base, eps,
      d_k_part, d_v_part, part_stride);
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

    const int k0_off = is_hi ? 16 : 0;
    const int k1_off = is_hi ? 0 : 16;
    if constexpr (REPACK16) {
      if (nb > 0) {
        const uint8_t* tile = w_base;
        uint32_t dm_u32 = reinterpret_cast<const uint32_t*>(tile)[lane16];
        const uint32_t* sc_arr = reinterpret_cast<const uint32_t*>(tile + 64);
        uint32_t sc_u32[3] = {sc_arr[lane16], sc_arr[16 + lane16], sc_arr[32 + lane16]};
        const uint4* qs_arr = reinterpret_cast<const uint4*>(tile + 256);
        uint4 q16_cur = qs_arr[lane];

        for (int kb = 0; kb < nb; ++kb) {
          const int k_base = kb * 256;
          const __half2 dm = *reinterpret_cast<const __half2*>(&dm_u32);
          const float d = __half2float(__low2half(dm));
          const float dmin = __half2float(__high2half(dm));
          const uint8_t* sc_ptr = reinterpret_cast<const uint8_t*>(sc_u32);

          uint32_t next_dm_u32 = 0u;
          uint32_t next_sc_u32[3] = {0u, 0u, 0u};
          const uint4* next_qs_arr = nullptr;
          if (kb + 1 < nb) {
            const uint8_t* next_tile = w_base + static_cast<size_t>(kb + 1) * 2304ULL;
            next_dm_u32 = reinterpret_cast<const uint32_t*>(next_tile)[lane16];
            const uint32_t* next_sc_arr = reinterpret_cast<const uint32_t*>(next_tile + 64);
            next_sc_u32[0] = next_sc_arr[lane16];
            next_sc_u32[1] = next_sc_arr[16 + lane16];
            next_sc_u32[2] = next_sc_arr[32 + lane16];
            next_qs_arr = reinterpret_cast<const uint4*>(next_tile + 256);
          }

#pragma unroll
          for (int j64 = 0; j64 < 4; ++j64) {
            const uint4 q16 = q16_cur;
            if (j64 + 1 < 4) {
              q16_cur = qs_arr[(j64 + 1) * 32 + lane];
            } else if (next_qs_arr != nullptr) {
              q16_cur = next_qs_arr[lane];
            }

            uint8_t sc0, m0, sc1, m1;
            get_scale_min_k4(2 * j64, sc_ptr, sc0, m0);
            get_scale_min_k4(2 * j64 + 1, sc_ptr, sc1, m1);

            {
              const int k_sub = k_base + j64 * 64;
              const half16_t a0 = load_a_frag_global(X, lane16, M, K, k_sub + k0_off);
              const half16_t a1 = load_a_frag_global(X, lane16, M, K, k_sub + k1_off);
              const half16_t b_own = dequant_q4k_16_u4(q16, d * sc0, dmin * m0, 0);
              const half16_t b_oth = shfl_xor16_half16(b_own);
              acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b_own, acc);
              acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b_oth, acc);
            }
            {
              const int k_sub = k_base + j64 * 64 + 32;
              const half16_t a0 = load_a_frag_global(X, lane16, M, K, k_sub + k0_off);
              const half16_t a1 = load_a_frag_global(X, lane16, M, K, k_sub + k1_off);
              const half16_t b_own = dequant_q4k_16_u4(q16, d * sc1, dmin * m1, 1);
              const half16_t b_oth = shfl_xor16_half16(b_own);
              acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b_own, acc);
              acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b_oth, acc);
            }
          }

          if (kb + 1 < nb) {
            dm_u32 = next_dm_u32;
            sc_u32[0] = next_sc_u32[0];
            sc_u32[1] = next_sc_u32[1];
            sc_u32[2] = next_sc_u32[2];
            qs_arr = next_qs_arr;
          }
        }
      }
    } else {
      for (int kb = 0; kb < nb; ++kb) {
        const int k_base = kb * 256;
        const uint8_t* blk = w_base + static_cast<size_t>(kb) * 144ULL;
        const __half2 dm = *reinterpret_cast<const __half2*>(blk);
        const float d_raw = __half2float(__low2half(dm));
        const float dmin_raw = __half2float(__high2half(dm));
        const float d = isfinite(d_raw) ? d_raw : 0.0f;
        const float dmin = isfinite(dmin_raw) ? dmin_raw : 0.0f;
        const uint8_t* sc_ptr = blk + 4;
        const uint8_t* qs = blk + 16;

#pragma unroll
        for (int j64 = 0; j64 < 4; ++j64) {
          uint8_t sc0, m0, sc1, m1;
          get_scale_min_k4(2 * j64, sc_ptr, sc0, m0);
          get_scale_min_k4(2 * j64 + 1, sc_ptr, sc1, m1);
          const uint8_t* q32 = qs + j64 * 32;
          {
            const int k_sub = k_base + j64 * 64;
            const half16_t a0 = load_a_frag_global(X, lane16, M, K, k_sub + k0_off);
            const half16_t a1 = load_a_frag_global(X, lane16, M, K, k_sub + k1_off);
            const half16_t b_own = dequant_q4k_16(q32 + is_hi * 16, d * sc0, dmin * m0, 0);
            const half16_t b_oth = shfl_xor16_half16(b_own);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b_own, acc);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b_oth, acc);
          }
          {
            const int k_sub = k_base + j64 * 64 + 32;
            const half16_t a0 = load_a_frag_global(X, lane16, M, K, k_sub + k0_off);
            const half16_t a1 = load_a_frag_global(X, lane16, M, K, k_sub + k1_off);
            const half16_t b_own = dequant_q4k_16(q32 + is_hi * 16, d * sc1, dmin * m1, 1);
            const half16_t b_oth = shfl_xor16_half16(b_own);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b_own, acc);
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
  const int m = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const float* rv = part_val + static_cast<size_t>(m) * static_cast<size_t>(num_tiles);
  const int32_t* ri = part_idx + static_cast<size_t>(m) * static_cast<size_t>(num_tiles);

  float bv = -INFINITY;
  int32_t bi = -1;
  for (int t = tid; t < num_tiles; t += 256) {
    const float cv = rv[t];
    const int32_t ci = ri[t];
    if (df2_top2_is_better(cv, ci, bv, bi)) { bv = cv; bi = ci; }
  }

#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    const float ov = __shfl_xor(bv, offset, 32);
    const int32_t oi = __shfl_xor(bi, offset, 32);
    if (df2_top2_is_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
  }
  __shared__ float s_v[8];
  __shared__ int32_t s_i[8];
  const int lane = tid & 31;
  const int warp = tid >> 5;
  if (lane == 0) {
    s_v[warp] = bv;
    s_i[warp] = bi;
  }
  __syncthreads();
  if (warp == 0) {
    bv = (lane < 8) ? s_v[lane] : -INFINITY;
    bi = (lane < 8) ? s_i[lane] : -1;
#pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) {
      const float ov = __shfl_xor(bv, offset, 32);
      const int32_t oi = __shfl_xor(bi, offset, 32);
      if (df2_top2_is_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) out_ids[m] = (bi >= 0) ? bi : 0;
  }
}

// ============================================================================
// Session 11 Part 6: DFlash-2 M=15 Direct-A & Fused Top-2 Q4_K LM-Head
// ============================================================================
template <bool REPACK16 = true, bool HAS_SOFTCAP = false, int BN_WAVES = 4, bool NT_STAGGER = false>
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

    const int kb_phase = (NT_STAGGER && nb > 0) ? ((static_cast<int>(blockIdx.x) * 7 + wave) % nb) : 0;
    for (int kb_step = 0; kb_step < nb; ++kb_step) {
      const int kb = NT_STAGGER ? ((kb_step + kb_phase < nb) ? (kb_step + kb_phase) : (kb_step + kb_phase - nb)) : kb_step;
      const int k_base = kb * 256;
      if constexpr (REPACK16) {
        const uint8_t* tile = w_base + static_cast<size_t>(kb) * 2304ULL;
        const uint32_t dm_u32 = q4k_ld_u32<NT_STAGGER>(reinterpret_cast<const uint32_t*>(tile) + lane16);
        const __half2 dm = *reinterpret_cast<const __half2*>(&dm_u32);
        const float d_raw = __half2float(__low2half(dm));
        const float dmin_raw = __half2float(__high2half(dm));
        const float d = isfinite(d_raw) ? d_raw : 0.0f;
        const float dmin = isfinite(dmin_raw) ? dmin_raw : 0.0f;
        const uint32_t* sc_arr = reinterpret_cast<const uint32_t*>(tile + 64);
        uint32_t sc_u32[3] = {
            q4k_ld_u32<NT_STAGGER>(sc_arr + lane16),
            q4k_ld_u32<NT_STAGGER>(sc_arr + 16 + lane16),
            q4k_ld_u32<NT_STAGGER>(sc_arr + 32 + lane16)};
        const uint8_t* sc_ptr = reinterpret_cast<const uint8_t*>(sc_u32);
        const uint4* qs_arr = reinterpret_cast<const uint4*>(tile + 256);

#pragma unroll
        for (int j64 = 0; j64 < 4; ++j64) {
          uint8_t sc0, m0, sc1, m1;
          get_scale_min_k4(2 * j64, sc_ptr, sc0, m0);
          get_scale_min_k4(2 * j64 + 1, sc_ptr, sc1, m1);
          const uint4 q16 = q4k_ld_u4<NT_STAGGER>(qs_arr + j64 * 32 + lane);
          {
            const __half2 d_sc2 = __half2half2(__float2half(d * sc0));
            const __half2 neg_dm2 = __half2half2(__float2half(-(dmin * m0)));
            const half16_t b_own = dequant_q4k_16_u4_h2(q16, d_sc2, neg_dm2, 0);
            const half16_t b_oth = shfl_xor16_half16(b_own);
            const int k0_off = is_hi ? 16 : 0;
            const int k1_off = is_hi ? 0 : 16;
            const half16_t a0 = load_a_frag_global(X, lane16, M, K, k_base + j64 * 64 + k0_off);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b_own, acc);
            const half16_t a1 = load_a_frag_global(X, lane16, M, K, k_base + j64 * 64 + k1_off);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b_oth, acc);
          }
          {
            const __half2 d_sc2 = __half2half2(__float2half(d * sc1));
            const __half2 neg_dm2 = __half2half2(__float2half(-(dmin * m1)));
            const half16_t b_own = dequant_q4k_16_u4_h2(q16, d_sc2, neg_dm2, 1);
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
        const float d_raw = __half2float(__low2half(dm));
        const float dmin_raw = __half2float(__high2half(dm));
        const float d = isfinite(d_raw) ? d_raw : 0.0f;
        const float dmin = isfinite(dmin_raw) ? dmin_raw : 0.0f;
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
          if (isfinite(softcap) && softcap > 0.0f) {
            const float z = v / softcap;
            const float az = fabsf(z);
            const float t = exp2f(-2.8853900817779268f * az);
            v = softcap * ((az < 0.004f) ? z : copysignf((1.0f - t) / (1.0f + t), z));
          }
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
        const float d_raw = __half2float(__low2half(dm));
        const float dmin_raw = __half2float(__high2half(dm));
        const float d = isfinite(d_raw) ? d_raw : 0.0f;
        const float dmin = isfinite(dmin_raw) ? dmin_raw : 0.0f;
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
            const __half2 d_sc2 = __half2half2(__float2half(d * sc0));
            const __half2 neg_dm2 = __half2half2(__float2half(-(dmin * m0)));
            const half16_t b_own = dequant_q4k_16_u4_h2(q16, d_sc2, neg_dm2, 0);
            const half16_t b_oth = shfl_xor16_half16(b_own);
            const int k0_off = is_hi ? 16 : 0;
            const int k1_off = is_hi ? 0 : 16;
            const half16_t a0 = load_a_frag_global(X, lane16, M, K, k_base + j64 * 64 + k0_off);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b_own, acc);
            const half16_t a1 = load_a_frag_global(X, lane16, M, K, k_base + j64 * 64 + k1_off);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b_oth, acc);
          }
          {
            const __half2 d_sc2 = __half2half2(__float2half(d * sc1));
            const __half2 neg_dm2 = __half2half2(__float2half(-(dmin * m1)));
            const half16_t b_own = dequant_q4k_16_u4_h2(q16, d_sc2, neg_dm2, 1);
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
        const float d_raw = __half2float(__low2half(dm));
        const float dmin_raw = __half2float(__high2half(dm));
        const float d = isfinite(d_raw) ? d_raw : 0.0f;
        const float dmin = isfinite(dmin_raw) ? dmin_raw : 0.0f;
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
  const int s_waves = []() {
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
  static const bool s_q4k_nt_stagger = read_env_bool("STRATA_GLIMMER_Q4K_NT_STAGGER", false);
  const bool has_sc = (softcap > 0.0f);
  dispatch_bool3(bn_waves == 2, repacked16, has_sc, [&](auto is_bn2, auto rep16, auto sc) {
    constexpr int kWaves = is_bn2.value ? 2 : 4;
    if (s_q4k_nt_stagger && rep16.value) {
      gemm_wmma_q4k_direct_a_kernel<rep16.value, sc.value, kWaves, true>
          <<<num_tiles, threads, 0, stream>>>(
              d_w_q4k, d_x_f16, d_y_f32, M, N, K, output_mult, softcap);
    } else {
      gemm_wmma_q4k_direct_a_kernel<rep16.value, sc.value, kWaves, false>
          <<<num_tiles, threads, 0, stream>>>(
              d_w_q4k, d_x_f16, d_y_f32, M, N, K, output_mult, softcap);
    }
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
  if (M <= 0 || H <= 0 || !d_layer_inp || !d_taps_f16) return;
  if ((H & 3) == 0) {
    dim3 grid(((H >> 2) + 255) / 256, M);
    df2_pack_tap_f16_vec4_kernel<<<grid, 256, 0, stream>>>(d_layer_inp, d_taps_f16, tap_slot, H);
    return;
  }
  const int64_t total = static_cast<int64_t>(M) * static_cast<int64_t>(H);
  const unsigned int blocks = static_cast<unsigned int>((total + 255LL) / 256LL);
  df2_pack_tap_f16_kernel<<<blocks, 256, 0, stream>>>(d_layer_inp, d_taps_f16, tap_slot, M, H);
}

void launch_df2_conv(
    const float* d_x_f32, const float* d_dyn_f32, const float* d_base_f32,
    float* d_res_f32, uint16_t* d_out_f16, int M, int H, int side, hipStream_t stream) {
  if (side == 0 && d_res_f32 == nullptr && d_out_f16 != nullptr && (H & 3) == 0) {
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
  if (M <= 0 || kv_cap <= 0 || !d_k_in || !d_v_in || !d_k_ring || !d_v_ring) return;
  static const int s_neox = read_env_bool("STRATA_GLIMMER_DF2_ROPE_NORM", false) ? 0 : 1;
  const float safe_theta = (std::isfinite(rope_theta) && rope_theta > 0.0f) ? rope_theta : 10000.0f;
  const float neg_log2_theta_div64 = -log2f(safe_theta) * (1.0f / 64.0f);
  dim3 grid(8, M);
  df2_inject_kv_kernel<<<grid, 64, 0, stream>>>(
      d_k_in, d_v_in, d_k_norm, d_k_ring, d_v_ring, start_pos, kv_cap, s_neox, neg_log2_theta_div64, eps);
}

void launch_df2_inject_kv_5layers(
    const Df2KvInject5Args& args,
    int num_layers, int M, int start_pos, int kv_cap,
    float rope_theta, float eps, hipStream_t stream) {
  if (num_layers <= 0 || M <= 0 || kv_cap <= 0) return;
  static const int s_neox = read_env_bool("STRATA_GLIMMER_DF2_ROPE_NORM", false) ? 0 : 1;
  const float safe_theta = (std::isfinite(rope_theta) && rope_theta > 0.0f) ? rope_theta : 10000.0f;
  const float neg_log2_theta_div64 = -log2f(safe_theta) * (2.0f / 128.0f);
  dim3 grid(8, M, num_layers);
  df2_inject_kv_5layers_kernel<<<grid, 64, 0, stream>>>(
      args, start_pos, kv_cap, s_neox, neg_log2_theta_div64, eps);
}

void launch_df2_bidir_attn_gqa4(
    const float* d_q, const float* d_k_blk, const float* d_v_blk,
    const uint16_t* d_k_ring, const uint16_t* d_v_ring,
    uint16_t* d_out_f16, int M, int ctx_len, int swa_window, int kv_cap, hipStream_t stream,
    const int32_t* d_ctx_len_ptr, void* split_scratch) {
  static const bool s_df2_attn_flash2 = read_env_bool("STRATA_GLIMMER_DF2_ATTN_FLASH2", false);
  if (s_df2_attn_flash2 && M > 0 && kv_cap > 0) {
    static const bool split = read_env_bool("STRATA_GLIMMER_DF2_ATTN_SPLITK", true);
    if (split && split_scratch && M <= 16 && (d_ctx_len_ptr || ctx_len >= 512)) {
      const SplitScratch parts(split_scratch);
      dim3 grid_sk(8, (M + 3) / 4, 4);
      df2_bidir_attn_flash2_gqa4_kernel<32, true><<<grid_sk, 128, 0, stream>>>(
          d_q, d_k_blk, d_v_blk, d_k_ring, d_v_ring, parts.o, M, ctx_len, swa_window, kv_cap,
          d_ctx_len_ptr, parts.m, parts.l);
      dim3 grid_red(32, M);
      gqa_attn_swa_splitk_reduce_kernel<false><<<grid_red, 32, 0, stream>>>(
          parts.o, parts.m, parts.l, nullptr, nullptr, d_out_f16, M);
      return;
    }
    dim3 grid(8, (M + 3) / 4);
    df2_bidir_attn_flash2_gqa4_kernel<32><<<grid, 128, 0, stream>>>(
        d_q, d_k_blk, d_v_blk, d_k_ring, d_v_ring, d_out_f16, M, ctx_len, swa_window, kv_cap, d_ctx_len_ptr);
    return;
  }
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
  static const bool s_topk_vec4 = read_env_bool("STRATA_GLIMMER_DF2_TOPK_VEC4", false);
  const bool use_vec4 = s_topk_vec4 && ((reinterpret_cast<uintptr_t>(d_logits) & 15u) == 0);
  const dim3 part_grid(M_slots, kTopKParts);
  if (use_vec4) {
    if (chunk <= 2048) {
      df2_topk16_part_vec4_kernel<8><<<part_grid, 256, 0, stream>>>(d_logits, V, d_part_val, d_part_idx);
    } else if (chunk <= 3328) {
      df2_topk16_part_vec4_kernel<13><<<part_grid, 256, 0, stream>>>(d_logits, V, d_part_val, d_part_idx);
    } else {
      df2_topk16_part_vec4_kernel<16><<<part_grid, 256, 0, stream>>>(d_logits, V, d_part_val, d_part_idx);
    }
  } else {
    if (chunk <= 2048) {
      df2_topk16_part_kernel<8><<<part_grid, 256, 0, stream>>>(d_logits, V, d_part_val, d_part_idx);
    } else if (chunk <= 3328) {
      df2_topk16_part_kernel<13><<<part_grid, 256, 0, stream>>>(d_logits, V, d_part_val, d_part_idx);
    } else {
      df2_topk16_part_kernel<16><<<part_grid, 256, 0, stream>>>(d_logits, V, d_part_val, d_part_idx);
    }
  }
  static const bool s_sorted_merge = read_env_bool("STRATA_GLIMMER_DF2_SORTED_MERGE", false);
  if(s_sorted_merge) {
    df2_topk16_sorted_head_wave_kernel<<<M_slots, 32, 0, stream>>>(
        d_part_val, d_part_idx, d_top16_val, d_top16_idx, nullptr);
  } else {
    df2_topk16_merge_tiles_kernel<<<M_slots, 256, 0, stream>>>(
        d_part_val, d_part_idx, d_top16_val, d_top16_idx, nullptr);
  }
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
  return __shfl_xor_sync(0xFFFFFFFFull, a, MASK, 32);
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
  return __shfl_xor_sync(0xFFFFFFFFull, ai, MASK, 32);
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
__device__ __align__(16) uint32_t g_iq3_signed_grid[4096];

// All callers use four Wave32s and synchronize before the first lookup.
inline constexpr size_t kGlimmerGfx1101MaxLdsBytes = 32768ULL;
inline constexpr size_t kGlimmerIq3SignedGridLdsBytes = 4096ULL * sizeof(uint32_t);

__device__ __forceinline__ void stage_iq3_signed_grid(void* dst, int tid) {
  const auto* src = reinterpret_cast<const uint4*>(g_iq3_signed_grid);
  auto* out = static_cast<uint4*>(dst);
  for (int i = tid; i < 1024; i += 128) out[i] = src[i];
}

// Wave s11p46 Track 8 (opt-in STRATA_GLIMMER_IQ3_I8_GRID_CONST=1, default OFF):
// Eliminates 16 KiB per-CTA LDS grid copy (21,248 B -> 4,864 B LDS/CTA, >526 MiB/round saved).
static inline bool glimmer_iq3_i8_grid_const_enabled() {
  static const bool s_grid_const =
      read_env_bool("STRATA_GLIMMER_IQ3_I8_GRID_CONST", false);
  return s_grid_const;
}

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

// Lean 4 proved (w19e_iq3_sx_xor_swizzle_bank_free): 0-bank-conflict 16-byte XOR swizzle on s_X[16][256].
__device__ __forceinline__ void iq3_i8_stage_x_xor(
    int8_t (&s_X)[16][256], const int8_t* __restrict__ Xq,
    int tid, int M, int K, int k_base) noexcept {
#pragma unroll
  for (int it = 0; it < 2; ++it) {
    const int idx = tid + it * 128;
    const int r = idx >> 4;
    const int c_u4 = idx & 15;
    uint4 v = {0u, 0u, 0u, 0u};
    if (r < M) v = *reinterpret_cast<const uint4*>(Xq + static_cast<size_t>(r) * K + k_base + (c_u4 << 4));
    *reinterpret_cast<uint4*>(&s_X[r][(c_u4 ^ r) << 4]) = v;
  }
}

__device__ __forceinline__ void iq3_i8_load_x_xor(
    const int8_t (&s_X)[16][256], int lane16, int ib32, int is_hi,
    iq3_i8x16_t& a0, iq3_i8x16_t& a1) noexcept {
  a0 = iq3_i8_load_frag_lds(&s_X[lane16][((ib32 * 2 + is_hi) ^ lane16) << 4]);
  a1 = iq3_i8_load_frag_lds(&s_X[lane16][((ib32 * 2 + (is_hi ^ 1)) ^ lane16) << 4]);
}

__device__ __forceinline__ iq3_i8x16_t iq3_i8_decode_fragment(
    uint32_t q3_half, uint32_t aux32, int is_hi, const uint32_t* __restrict__ s_grid) {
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

template <bool GRID_LDS = true>
__global__ void __launch_bounds__(128, 3)
glimmer_wmma_iq3xxs_i8_fused_gu_silu_kernel(
    const uint8_t* __restrict__ Wg,
    const uint8_t* __restrict__ Wu,
    const int8_t* __restrict__ Xq,
    const float* __restrict__ Xs,
    const uint32_t* __restrict__ g_grid,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    int8_t* __restrict__ out_q8,
    float* __restrict__ out_scale,
    int M, int N, int K) {
  extern __shared__ __align__(16) uint8_t s_grid_dyn[];
  __shared__ __align__(16) int8_t s_X[16][256];
  __shared__ __align__(16) union {
    float dx[8][2][8];
    float amax[4][16];
  } s_aux;
  static_assert((sizeof(s_X) + sizeof(s_aux) + (GRID_LDS ? kGlimmerIq3SignedGridLdsBytes : 0ULL)) <=
                    kGlimmerGfx1101MaxLdsBytes,
                "glimmer_wmma_iq3xxs_i8_fused_gu_silu_kernel exceeds 32,768 B LDS limit");
  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int is_hi = lane >> 4;

  const uint32_t* __restrict__ grid_ptr =
      GRID_LDS ? reinterpret_cast<const uint32_t*>(s_grid_dyn) : g_grid;
  if constexpr (GRID_LDS) {
    // Copy host-built signed grid table (16 KiB) into LDS.
    stage_iq3_signed_grid(s_grid_dyn, tid);
  }

  const int grp = static_cast<int>(blockIdx.x) * 4 + wave;
  const int u_grp = __builtin_amdgcn_readfirstlane(grp);
  const bool grp_valid = (u_grp * 16 < N);
  const int n_row = u_grp * 16 + lane16;
  const int m_base = static_cast<int>(blockIdx.y) * 16;
  const int m_rem = (M > m_base) ? ((M - m_base < 16) ? (M - m_base) : 16) : 0;
  const int nb = K >> 8;
  const uint8_t* wg_grp = grp_valid ? (Wg + static_cast<size_t>(u_grp) * nb * 1568ULL) : nullptr;
  const uint8_t* wu_grp = grp_valid ? (Wu + static_cast<size_t>(u_grp) * nb * 1568ULL) : nullptr;

  float8_t acc_g = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float8_t acc_u = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  for (int kb = 0; kb < nb; ++kb) {
    const int k_base = kb * 256;
    // Load int8 activation rows for this 256-K block.
    iq3_i8_stage_x_xor(s_X, Xq + static_cast<size_t>(m_base) * K, tid, m_rem, K, k_base);
    {
      const int ib = tid >> 4;
      const int m = tid & 15;
      float sc = 0.0f;
      if (m < m_rem) sc = Xs[static_cast<size_t>(kb * 8 + ib) * M + (m_base + m)];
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
        iq3_i8x16_t a0, a1;
        iq3_i8_load_x_xor(s_X, lane16, ib32, is_hi, a0, a1);
        const float4 dx0 = *reinterpret_cast<const float4*>(&s_aux.dx[ib32][is_hi][0]);
        const float4 dx1 = *reinterpret_cast<const float4*>(&s_aux.dx[ib32][is_hi][4]);
        const float dxv[8] = {dx0.x, dx0.y, dx0.z, dx0.w, dx1.x, dx1.y, dx1.z, dx1.w};

        // Wave S11P80: Preload both gate and up weights together to overlap Up HBM load with Gate WMMA.
        const uint32_t auxg = scg_arr[ib32 * 16 + lane16];
        const uint32_t qg_half = q3g_arr[ib32 * 32 + lane];
        const uint32_t auxu = scu_arr[ib32 * 16 + lane16];
        const uint32_t qu_half = q3u_arr[ib32 * 32 + lane];
        {
          const float dbg = fmaf(dg_h, static_cast<float>(auxg >> 28), dg_q);
          const iq3_i8x16_t bg_own = iq3_i8_decode_fragment(qg_half, auxg, is_hi, grid_ptr);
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
          const float dbu = fmaf(du_h, static_cast<float>(auxu >> 28), du_q);
          const iq3_i8x16_t bu_own = iq3_i8_decode_fragment(qu_half, auxu, is_hi, grid_ptr);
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
    if (kb + 1 < nb || (out_q8 != nullptr && out_scale != nullptr)) __syncthreads();
  }

  if (out_q8 != nullptr && out_scale != nullptr) {
    float v_buf[8];
#pragma unroll
    for (int vg = 0; vg < 8; ++vg) {
      const int lm = vg * 2 + is_hi;
      const int gm = m_base + lm;
      float v = 0.0f;
      if (n_row < N && gm < M) {
        const float g = acc_g[vg];
        const float u = acc_u[vg];
        v = (g / (1.0f + exp2f(-g * 1.44269504088896340736f))) * u;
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
      if (lane16 == 0 && lm < m_rem) {
        s_aux.amax[wave][lm] = amax16;
      }
    }
    __syncthreads();
    const int blk = static_cast<int>(blockIdx.x) * 2 + (wave >> 1);
#pragma unroll
    for (int vg = 0; vg < 8; ++vg) {
      const int lm = vg * 2 + is_hi;
      const int gm = m_base + lm;
      if (gm < M) {
        const float amax32 = fmaxf(s_aux.amax[wave & ~1][lm], s_aux.amax[(wave & ~1) | 1][lm]);
        const float id = (amax32 > 0.0f) ? (127.0f / amax32) : 0.0f;
        int q = __float2int_rn(v_buf[vg] * id);
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
        if (n_row < N) {
          out_q8[static_cast<size_t>(gm) * static_cast<size_t>(N) + static_cast<size_t>(n_row)] =
              static_cast<int8_t>(q);
        }
        if ((wave & 1) == 0 && lane16 == 0 && (blk * 32 < N)) {
          out_scale[static_cast<size_t>(blk) * static_cast<size_t>(M) + static_cast<size_t>(gm)] =
              (amax32 > 0.0f) ? (amax32 * (1.0f / 127.0f)) : 0.0f;
        }
      }
    }
  } else if (n_row < N) {
#pragma unroll
    for (int vg = 0; vg < 8; ++vg) {
      const int gm = m_base + vg * 2 + is_hi;
      if (gm < M) {
        const float g = acc_g[vg];
        const float u = acc_u[vg];
        const float v = (g / (1.0f + exp2f(-g * 1.44269504088896340736f))) * u;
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
    // Wave s11p68: delegate to canonical swar_sign_negate_i8x4 (glimmer_device_common.cuh).
    g_iq3_signed_grid[(base << 4) | static_cast<int>(s)] =
        static_cast<uint32_t>(strata::glimmer::hip_common::swar_sign_negate_i8x4(g, s));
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

static inline const uint32_t* iq3_signed_grid_device_ptr() {
  static const uint32_t* s_ptr = []() -> const uint32_t* {
#if defined(__HIPCC__) || defined(STRATA_ENABLE_HIP)
    void* p = nullptr;
    if (hipGetSymbolAddress(&p, HIP_SYMBOL(g_iq3_signed_grid)) == hipSuccess) {
      return reinterpret_cast<const uint32_t*>(p);
    }
#endif
    return nullptr;
  }();
  return s_ptr;
}

// ============================================================================
// Wave S11P80 (Lean 4 Thm 196): PF64 IQ3_XXS INT8-WMMA Prefill Kernels
// BM=64, BN=64, BK=128 -> s_X[64][136] (8,704 B) + s_dx (1,024 B) + grid (16,384 B)
// = 26,112 B LDS (2 CTAs/CU on gfx1101), 4x weight reuse, 50% fragment VGPRs.
// ============================================================================
template <bool GRID_LDS = true>
__global__ void __launch_bounds__(128, 2)
glimmer_wmma_iq3xxs_i8_pf64_kernel(
    const uint8_t* __restrict__ W,
    const int8_t* __restrict__ Xq,
    const float* __restrict__ Xs,
    const uint32_t* __restrict__ g_grid,
    float* __restrict__ Y,
    int M, int N, int K) {
  extern __shared__ __align__(16) uint8_t s_grid_dyn[];
  __shared__ __align__(16) int8_t s_X[64][136];
  __shared__ __align__(16) float s_dx[4][4][2][8];
  static_assert((sizeof(s_X) + sizeof(s_dx) + (GRID_LDS ? kGlimmerIq3SignedGridLdsBytes : 0ULL)) <=
                    kGlimmerGfx1101MaxLdsBytes,
                "glimmer_wmma_iq3xxs_i8_pf64_kernel exceeds 32,768 B LDS limit");

  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int is_hi = lane >> 4;
  const int k0_off = is_hi ? 16 : 0;
  const int k1_off = is_hi ? 0 : 16;

  const uint32_t* __restrict__ grid_ptr =
      GRID_LDS ? reinterpret_cast<const uint32_t*>(s_grid_dyn) : g_grid;
  if constexpr (GRID_LDS) {
    stage_iq3_signed_grid(s_grid_dyn, tid);
  }

  const int grp = static_cast<int>(blockIdx.x) * 4 + wave;
  const int u_grp = __builtin_amdgcn_readfirstlane(grp);
  const bool grp_valid = (u_grp * 16 < N);
  const int n_row = u_grp * 16 + lane16;
  const int m_base = static_cast<int>(blockIdx.y) * 64;
  const int nb = K >> 8;
  const uint8_t* w_grp = grp_valid ? (W + static_cast<size_t>(u_grp) * nb * 1568ULL) : nullptr;

  float8_t acc[4] = {
      {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f},
      {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f},
      {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f},
      {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f},
  };

  for (int kb = 0; kb < nb; ++kb) {
    const uint8_t* tile = grp_valid ? (w_grp + static_cast<size_t>(kb) * 1568ULL) : nullptr;
    float d_q = 0.0f, d_h = 0.0f;
    if (tile != nullptr) {
      const float d = __half2float(__ushort_as_half(
          reinterpret_cast<const uint16_t*>(tile)[lane16]));
      d_q = d * 0.25f;
      d_h = d * 0.5f;
    }
    const uint32_t* sc_arr = tile ? reinterpret_cast<const uint32_t*>(tile + 32) : nullptr;
    const uint32_t* q3_arr = tile ? reinterpret_cast<const uint32_t*>(tile + 544) : nullptr;

#pragma unroll 1
    for (int half_b = 0; half_b < 2; ++half_b) {
      const int k_base = kb * 256 + half_b * 128;
      // 64 rows x 8 uint4 (128 B) = 512 uint4 / 128 threads = 4 loads/thread
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        const int idx = tid + it * 128;
        const int mr = idx >> 3;
        const int c = (idx & 7) << 4;
        const int gm = m_base + mr;
        uint4 v = {0u, 0u, 0u, 0u};
        if (gm < M) v = *reinterpret_cast<const uint4*>(Xq + static_cast<size_t>(gm) * K + k_base + c);
        *reinterpret_cast<uint4*>(&s_X[mr][c]) = v;
      }
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int idx = tid + it * 128;
        const int s = idx >> 6;
        const int m = idx & 63;
        const int gm = m_base + m;
        const int mt = m >> 4;
        const int ml = m & 15;
        float sc = 0.0f;
        if (gm < M) sc = Xs[static_cast<size_t>(kb * 8 + half_b * 4 + s) * M + gm];
        s_dx[s][mt][ml & 1][ml >> 1] = sc;
      }
      __syncthreads();

      if (tile != nullptr) {
#pragma unroll 1
        for (int s = 0; s < 4; ++s) {
          const int ib32 = half_b * 4 + s;
          const uint32_t aux = sc_arr[ib32 * 16 + lane16];
          const uint32_t q3_half = q3_arr[ib32 * 32 + lane];
          const float db = fmaf(d_h, static_cast<float>(aux >> 28), d_q);
          const iq3_i8x16_t b_own = iq3_i8_decode_fragment(q3_half, aux, is_hi, grid_ptr);
          const iq3_i8x16_t b_oth = iq3_i8_shfl_xor16(b_own);
#pragma unroll
          for (int mt = 0; mt < 4; ++mt) {
            const iq3_i8x16_t a0 = iq3_i8_load_frag_lds(&s_X[mt * 16 + lane16][s * 32 + k0_off]);
            iq3_i32x8_t iv = {0, 0, 0, 0, 0, 0, 0, 0};
            iv = iq3_i8_wmma(a0, b_own, iv);
            const iq3_i8x16_t a1 = iq3_i8_load_frag_lds(&s_X[mt * 16 + lane16][s * 32 + k1_off]);
            iv = iq3_i8_wmma(a1, b_oth, iv);
            const float4 dx0 = *reinterpret_cast<const float4*>(&s_dx[s][mt][is_hi][0]);
            const float4 dx1 = *reinterpret_cast<const float4*>(&s_dx[s][mt][is_hi][4]);
            const float dxv[8] = {dx0.x, dx0.y, dx0.z, dx0.w, dx1.x, dx1.y, dx1.z, dx1.w};
#pragma unroll
            for (int vg = 0; vg < 8; ++vg) {
              acc[mt][vg] = fmaf(static_cast<float>(iv[vg]), db * dxv[vg], acc[mt][vg]);
            }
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
        if (gm < M) Y[static_cast<size_t>(gm) * static_cast<size_t>(N) + static_cast<size_t>(n_row)] = acc[mt][vg];
      }
    }
  }
}

template <bool GRID_LDS = true>
__global__ void __launch_bounds__(128, 2)
glimmer_wmma_iq3xxs_i8_fused_gu_silu_pf64_kernel(
    const uint8_t* __restrict__ Wg,
    const uint8_t* __restrict__ Wu,
    const int8_t* __restrict__ Xq,
    const float* __restrict__ Xs,
    const uint32_t* __restrict__ g_grid,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    int8_t* __restrict__ out_q8,
    float* __restrict__ out_scale,
    int M, int N, int K) {
  extern __shared__ __align__(16) uint8_t s_grid_dyn[];
  __shared__ __align__(16) union {
    int8_t X[64][136];
    float amax[4][64];
  } s_buf;
  __shared__ __align__(16) float s_dx[4][4][2][8];
  static_assert((sizeof(s_buf) + sizeof(s_dx) + (GRID_LDS ? kGlimmerIq3SignedGridLdsBytes : 0ULL)) <=
                    kGlimmerGfx1101MaxLdsBytes,
                "glimmer_wmma_iq3xxs_i8_fused_gu_silu_pf64_kernel exceeds 32,768 B LDS limit");

  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int is_hi = lane >> 4;
  const int k0_off = is_hi ? 16 : 0;
  const int k1_off = is_hi ? 0 : 16;

  const uint32_t* __restrict__ grid_ptr =
      GRID_LDS ? reinterpret_cast<const uint32_t*>(s_grid_dyn) : g_grid;
  if constexpr (GRID_LDS) {
    stage_iq3_signed_grid(s_grid_dyn, tid);
  }

  const int grp = static_cast<int>(blockIdx.x) * 4 + wave;
  const int u_grp = __builtin_amdgcn_readfirstlane(grp);
  const bool grp_valid = (u_grp * 16 < N);
  const int n_row = u_grp * 16 + lane16;
  const int m_base = static_cast<int>(blockIdx.y) * 64;
  const int nb = K >> 8;
  const uint8_t* wg_grp = grp_valid ? (Wg + static_cast<size_t>(u_grp) * nb * 1568ULL) : nullptr;
  const uint8_t* wu_grp = grp_valid ? (Wu + static_cast<size_t>(u_grp) * nb * 1568ULL) : nullptr;

  float8_t acc_g[4] = {
      {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f},
      {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f},
      {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f},
      {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f},
  };
  float8_t acc_u[4] = {
      {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f},
      {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f},
      {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f},
      {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f},
  };

  for (int kb = 0; kb < nb; ++kb) {
    const uint8_t* tileg = grp_valid ? (wg_grp + static_cast<size_t>(kb) * 1568ULL) : nullptr;
    const uint8_t* tileu = grp_valid ? (wu_grp + static_cast<size_t>(kb) * 1568ULL) : nullptr;
    float dg_q = 0.0f, dg_h = 0.0f, du_q = 0.0f, du_h = 0.0f;
    if (tileg != nullptr) {
      const float dg = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(tileg)[lane16]));
      const float du = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(tileu)[lane16]));
      dg_q = dg * 0.25f; dg_h = dg * 0.5f;
      du_q = du * 0.25f; du_h = du * 0.5f;
    }
    const uint32_t* scg_arr = tileg ? reinterpret_cast<const uint32_t*>(tileg + 32) : nullptr;
    const uint32_t* scu_arr = tileu ? reinterpret_cast<const uint32_t*>(tileu + 32) : nullptr;
    const uint32_t* q3g_arr = tileg ? reinterpret_cast<const uint32_t*>(tileg + 544) : nullptr;
    const uint32_t* q3u_arr = tileu ? reinterpret_cast<const uint32_t*>(tileu + 544) : nullptr;

#pragma unroll 1
    for (int half_b = 0; half_b < 2; ++half_b) {
      const int k_base = kb * 256 + half_b * 128;
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        const int idx = tid + it * 128;
        const int mr = idx >> 3;
        const int c = (idx & 7) << 4;
        const int gm = m_base + mr;
        uint4 v = {0u, 0u, 0u, 0u};
        if (gm < M) v = *reinterpret_cast<const uint4*>(Xq + static_cast<size_t>(gm) * K + k_base + c);
        *reinterpret_cast<uint4*>(&s_buf.X[mr][c]) = v;
      }
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int idx = tid + it * 128;
        const int s = idx >> 6;
        const int m = idx & 63;
        const int gm = m_base + m;
        const int mt = m >> 4;
        const int ml = m & 15;
        float sc = 0.0f;
        if (gm < M) sc = Xs[static_cast<size_t>(kb * 8 + half_b * 4 + s) * M + gm];
        s_dx[s][mt][ml & 1][ml >> 1] = sc;
      }
      __syncthreads();

      if (tileg != nullptr) {
#pragma unroll 1
        for (int s = 0; s < 4; ++s) {
          const int ib32 = half_b * 4 + s;
          {
            const uint32_t auxg = scg_arr[ib32 * 16 + lane16];
            const uint32_t qg_half = q3g_arr[ib32 * 32 + lane];
            const float dbg = fmaf(dg_h, static_cast<float>(auxg >> 28), dg_q);
            const iq3_i8x16_t bg_own = iq3_i8_decode_fragment(qg_half, auxg, is_hi, grid_ptr);
            const iq3_i8x16_t bg_oth = iq3_i8_shfl_xor16(bg_own);
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
              const iq3_i8x16_t a0 = iq3_i8_load_frag_lds(&s_buf.X[mt * 16 + lane16][s * 32 + k0_off]);
              iq3_i32x8_t ig = {0, 0, 0, 0, 0, 0, 0, 0};
              ig = iq3_i8_wmma(a0, bg_own, ig);
              const iq3_i8x16_t a1 = iq3_i8_load_frag_lds(&s_buf.X[mt * 16 + lane16][s * 32 + k1_off]);
              ig = iq3_i8_wmma(a1, bg_oth, ig);
              const float4 dx0 = *reinterpret_cast<const float4*>(&s_dx[s][mt][is_hi][0]);
              const float4 dx1 = *reinterpret_cast<const float4*>(&s_dx[s][mt][is_hi][4]);
              const float dxv[8] = {dx0.x, dx0.y, dx0.z, dx0.w, dx1.x, dx1.y, dx1.z, dx1.w};
#pragma unroll
              for (int vg = 0; vg < 8; ++vg) {
                acc_g[mt][vg] = fmaf(static_cast<float>(ig[vg]), dbg * dxv[vg], acc_g[mt][vg]);
              }
            }
          }
          __builtin_amdgcn_sched_barrier(0);
          {
            const uint32_t auxu = scu_arr[ib32 * 16 + lane16];
            const uint32_t qu_half = q3u_arr[ib32 * 32 + lane];
            const float dbu = fmaf(du_h, static_cast<float>(auxu >> 28), du_q);
            const iq3_i8x16_t bu_own = iq3_i8_decode_fragment(qu_half, auxu, is_hi, grid_ptr);
            const iq3_i8x16_t bu_oth = iq3_i8_shfl_xor16(bu_own);
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
              const iq3_i8x16_t a0 = iq3_i8_load_frag_lds(&s_buf.X[mt * 16 + lane16][s * 32 + k0_off]);
              iq3_i32x8_t iu = {0, 0, 0, 0, 0, 0, 0, 0};
              iu = iq3_i8_wmma(a0, bu_own, iu);
              const iq3_i8x16_t a1 = iq3_i8_load_frag_lds(&s_buf.X[mt * 16 + lane16][s * 32 + k1_off]);
              iu = iq3_i8_wmma(a1, bu_oth, iu);
              const float4 dx0 = *reinterpret_cast<const float4*>(&s_dx[s][mt][is_hi][0]);
              const float4 dx1 = *reinterpret_cast<const float4*>(&s_dx[s][mt][is_hi][4]);
              const float dxv[8] = {dx0.x, dx0.y, dx0.z, dx0.w, dx1.x, dx1.y, dx1.z, dx1.w};
#pragma unroll
              for (int vg = 0; vg < 8; ++vg) {
                acc_u[mt][vg] = fmaf(static_cast<float>(iu[vg]), dbu * dxv[vg], acc_u[mt][vg]);
              }
            }
          }
          __builtin_amdgcn_sched_barrier(0);
        }
      }
      __syncthreads();
    }
  }

  if (out_q8 != nullptr && out_scale != nullptr) {
    const int blk = static_cast<int>(blockIdx.x) * 2 + (wave >> 1);
#pragma unroll 1
    for (int mt = 0; mt < 4; ++mt) {
      float v_buf[8];
#pragma unroll
      for (int vg = 0; vg < 8; ++vg) {
        const int lm = mt * 16 + vg * 2 + is_hi;
        const int gm = m_base + lm;
        float v = 0.0f;
        if (n_row < N && gm < M) {
          const float g = acc_g[mt][vg];
          const float u = acc_u[mt][vg];
          v = (g / (1.0f + exp2f(-g * 1.44269504088896340736f))) * u;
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
        if (lane16 == 0) s_buf.amax[wave][vg * 2 + is_hi] = amax16;
      }
      __syncthreads();
#pragma unroll
      for (int vg = 0; vg < 8; ++vg) {
        const int ml = vg * 2 + is_hi;
        const int gm = m_base + mt * 16 + ml;
        if (gm < M) {
          const float amax32 = fmaxf(s_buf.amax[wave][ml], s_buf.amax[wave ^ 1][ml]);
          const float id = (amax32 > 0.0f) ? (127.0f / amax32) : 0.0f;
          int q = __float2int_rn(v_buf[vg] * id);
          q = q < -127 ? -127 : (q > 127 ? 127 : q);
          if (n_row < N) {
            out_q8[static_cast<size_t>(gm) * static_cast<size_t>(N) + static_cast<size_t>(n_row)] =
                static_cast<int8_t>(q);
          }
          if ((wave & 1) == 0 && lane16 == 0 && (blk * 32 < N)) {
            out_scale[static_cast<size_t>(blk) * static_cast<size_t>(M) + static_cast<size_t>(gm)] =
                (amax32 > 0.0f) ? (amax32 * (1.0f / 127.0f)) : 0.0f;
          }
        }
      }
      __syncthreads();
    }
  } else if (n_row < N) {
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
      for (int vg = 0; vg < 8; ++vg) {
        const int gm = m_base + mt * 16 + vg * 2 + is_hi;
        if (gm < M) {
          const float g = acc_g[mt][vg];
          const float u = acc_u[mt][vg];
          const float v = (g / (1.0f + exp2f(-g * 1.44269504088896340736f))) * u;
          const size_t idx = static_cast<size_t>(gm) * N + n_row;
          if (out_f32) out_f32[idx] = v;
          if (out_f16) out_f16[idx] = __half_as_ushort(__float2half(v));
        }
      }
    }
  }
}

static inline bool glimmer_m1_tile16_gemv_enabled() noexcept;
template <bool IsXxs, bool IsPair, int Rows = 1, int Pack = 1>
__global__ void __launch_bounds__(64, 8)
glimmer_gemv_tile16_iq3_i8_kernel(
    const uint8_t* __restrict__ W0, const uint8_t* __restrict__ W1,
    const int8_t* __restrict__ Xq, const float* __restrict__ Xs,
    float* __restrict__ Y0, float* __restrict__ Y1, int N, int K);
template <bool GateXxs, bool UpXxs, int Rows = 1, int Pack = 1>
__global__ void __launch_bounds__(64, 6)
glimmer_gemv_tile16_iq3_i8_fused_gu_silu_kernel(
    const uint8_t* __restrict__ Wg, const uint8_t* __restrict__ Wu,
    const int8_t* __restrict__ Xq, const float* __restrict__ Xs,
    float* __restrict__ out_f32, uint16_t* __restrict__ out_f16,
    int8_t* __restrict__ out_q8, float* __restrict__ out_scale, int N, int K);

void launch_gemm_wmma_iq3xxs_i8_fused_gate_up_silu(
    const uint8_t* d_w_gate, const uint8_t* d_w_up,
    const int8_t* d_xq8, const float* d_xscale,
    float* d_out_f32, uint16_t* d_out_f16,
    int M, int N, int K, hipStream_t stream,
    int8_t* d_out_q8, float* d_out_scale) {
  if (d_w_gate == nullptr || d_w_up == nullptr || d_xq8 == nullptr || d_xscale == nullptr ||
      M <= 0 || N <= 0 || K <= 0 || (K & 255) != 0) {
    return;
  }
  if (M == 1 && glimmer_m1_tile16_gemv_enabled()) {
    dim3 grid((N + 31) / 32, 1);
    glimmer_gemv_tile16_iq3_i8_fused_gu_silu_kernel<true, true><<<grid, 64, 0, stream>>>(
        d_w_gate, d_w_up, d_xq8, d_xscale, d_out_f32, d_out_f16,
        d_out_q8, d_out_scale, N, K);
    return;
  }
  const uint32_t* g_grid = iq3_signed_grid_device_ptr();
  if (M > 16) {
    dim3 grid((N + 63) / 64, (M + 63) / 64);
    if (glimmer_iq3_i8_grid_const_enabled() && g_grid != nullptr) {
      glimmer_wmma_iq3xxs_i8_fused_gu_silu_pf64_kernel<false><<<grid, 128, 0, stream>>>(
          d_w_gate, d_w_up, d_xq8, d_xscale, g_grid, d_out_f32, d_out_f16,
          d_out_q8, d_out_scale, M, N, K);
    } else {
      glimmer_wmma_iq3xxs_i8_fused_gu_silu_pf64_kernel<true><<<grid, 128, kGlimmerIq3SignedGridLdsBytes, stream>>>(
          d_w_gate, d_w_up, d_xq8, d_xscale, g_grid, d_out_f32, d_out_f16,
          d_out_q8, d_out_scale, M, N, K);
    }
    return;
  }
  dim3 grid((N + 63) / 64, 1);
#ifndef STRATA_NATIVE_KFD_ONLY
  if (glimmer_iq3_i8_grid_const_enabled() && g_grid != nullptr) {
    glimmer_wmma_iq3xxs_i8_fused_gu_silu_kernel<false><<<grid, 128, 0, stream>>>(
        d_w_gate, d_w_up, d_xq8, d_xscale, g_grid, d_out_f32, d_out_f16,
        d_out_q8, d_out_scale, M, N, K);
  } else {
    glimmer_wmma_iq3xxs_i8_fused_gu_silu_kernel<true><<<grid, 128, kGlimmerIq3SignedGridLdsBytes, stream>>>(
        d_w_gate, d_w_up, d_xq8, d_xscale, g_grid, d_out_f32, d_out_f16,
        d_out_q8, d_out_scale, M, N, K);
  }
#else
  glimmer_wmma_iq3xxs_i8_fused_gu_silu_kernel<true><<<grid, 128, kGlimmerIq3SignedGridLdsBytes, stream>>>(
      d_w_gate, d_w_up, d_xq8, d_xscale, g_grid, d_out_f32, d_out_f16,
      d_out_q8, d_out_scale, M, N, K);
#endif
}


template <bool GRID_LDS = true>
__global__ void __launch_bounds__(128, 3)
glimmer_wmma_iq3xxs_i8_kernel(
    const uint8_t* __restrict__ W,
    const int8_t* __restrict__ Xq,
    const float* __restrict__ Xs,
    const uint32_t* __restrict__ g_grid,
    float* __restrict__ Y,
    int M, int N, int K) {
  // S11P42: single-buffered LDS (21,248 B/CTA -> 3 CTAs/CU = 63,744 B <= 65,536 B)
  // S11P46: when GRID_LDS=false (STRATA_GLIMMER_IQ3_I8_GRID_CONST=1), drops to 4,864 B/CTA.
  extern __shared__ __align__(16) uint8_t s_grid_dyn[];
  __shared__ __align__(16) int8_t s_X[16][256];
  __shared__ __align__(16) float s_dx[8][2][8];
  static_assert(
      (GRID_LDS ? kGlimmerIq3SignedGridLdsBytes : 0ULL) + sizeof(s_X) + sizeof(s_dx) <= kGlimmerGfx1101MaxLdsBytes,
      "glimmer_wmma_iq3xxs_i8_kernel LDS exceeds gfx1101 32 KiB cap");
  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int is_hi = lane >> 4;
  const uint32_t* __restrict__ grid_ptr =
      GRID_LDS ? reinterpret_cast<const uint32_t*>(s_grid_dyn) : g_grid;
  if constexpr (GRID_LDS) {
    stage_iq3_signed_grid(s_grid_dyn, tid);
  }
  const int grp = static_cast<int>(blockIdx.x) * 4 + wave;
  const int u_grp = __builtin_amdgcn_readfirstlane(grp);
  const bool grp_valid = (u_grp * 16 < N);
  const int n_row = u_grp * 16 + lane16;
  const int m_base = static_cast<int>(blockIdx.y) * 16;
  const int m_rem = (M > m_base) ? ((M - m_base < 16) ? (M - m_base) : 16) : 0;
  const int nb = K >> 8;
  const int sk = static_cast<int>(blockIdx.z);
  const int sk_n = static_cast<int>(gridDim.z);
  const int kb_beg = (sk_n > 1) ? ((nb * sk) / sk_n) : 0;
  const int kb_end = (sk_n > 1) ? ((nb * (sk + 1)) / sk_n) : nb;
  const uint8_t* w_grp = grp_valid ? (W + static_cast<size_t>(u_grp) * nb * 1568ULL) : nullptr;
  float8_t acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  for (int kb = kb_beg; kb < kb_end; ++kb) {
    const int k_base = kb * 256;
    iq3_i8_stage_x_xor(s_X, Xq + static_cast<size_t>(m_base) * K, tid, m_rem, K, k_base);
    {
      const int ib = tid >> 4;
      const int m = tid & 15;
      float sc = 0.0f;
      if (m < m_rem) sc = Xs[static_cast<size_t>(kb * 8 + ib) * M + (m_base + m)];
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
      uint32_t aux_next = sc_arr[lane16];
      uint32_t q3_next = q3_arr[lane];
#pragma unroll
      for (int ib32 = 0; ib32 < 8; ++ib32) {
        const uint32_t aux = aux_next;
        const uint32_t q3_half = q3_next;
        if (ib32 + 1 < 8) {
          aux_next = sc_arr[(ib32 + 1) * 16 + lane16];
          q3_next = q3_arr[(ib32 + 1) * 32 + lane];
        }
        const float db = fmaf(d_h, static_cast<float>(aux >> 28), d_q);
        const iq3_i8x16_t b_own = iq3_i8_decode_fragment(q3_half, aux, is_hi, grid_ptr);
        iq3_i8x16_t a0, a1;
        iq3_i8_load_x_xor(s_X, lane16, ib32, is_hi, a0, a1);
        iq3_i32x8_t iv = {0, 0, 0, 0, 0, 0, 0, 0};
        iv = iq3_i8_wmma(a0, b_own, iv);
        const iq3_i8x16_t b_oth = iq3_i8_shfl_xor16(b_own);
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
    if (kb + 1 < kb_end) __syncthreads();
  }

  if (n_row < N) {
#pragma unroll
    for (int vg = 0; vg < 8; ++vg) {
      const int gm = m_base + vg * 2 + is_hi;
      if (gm < M) {
        Y[(static_cast<size_t>(sk) * static_cast<size_t>(M) + static_cast<size_t>(gm)) * static_cast<size_t>(N) + static_cast<size_t>(n_row)] = acc[vg];
      }
    }
  }
}

template <bool GRID_LDS = true>
__global__ void __launch_bounds__(128, 3)
glimmer_wmma_iq3xxs_i8_pair_kernel(
    const uint8_t* __restrict__ W0,
    const uint8_t* __restrict__ W1,
    const int8_t* __restrict__ Xq,
    const float* __restrict__ Xs,
    const uint32_t* __restrict__ g_grid,
    float* __restrict__ Y0,
    float* __restrict__ Y1,
    int M, int N, int K) {
  extern __shared__ __align__(16) uint8_t s_grid_dyn[];
  __shared__ __align__(16) int8_t s_X[16][256];
  __shared__ __align__(16) float s_dx[8][2][8];
  static_assert(
      (GRID_LDS ? kGlimmerIq3SignedGridLdsBytes : 0ULL) + sizeof(s_X) + sizeof(s_dx) <= kGlimmerGfx1101MaxLdsBytes,
      "glimmer_wmma_iq3xxs_i8_pair_kernel LDS exceeds gfx1101 32 KiB cap");
  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int is_hi = lane >> 4;
  const uint32_t* __restrict__ grid_ptr =
      GRID_LDS ? reinterpret_cast<const uint32_t*>(s_grid_dyn) : g_grid;
  if constexpr (GRID_LDS) {
    stage_iq3_signed_grid(s_grid_dyn, tid);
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
  const int m_base = static_cast<int>(blockIdx.y) * 16;
  const int m_rem = (M > m_base) ? ((M - m_base < 16) ? (M - m_base) : 16) : 0;
  const int nb = K >> 8;
  const uint8_t* w_grp = grp_valid ? (W + static_cast<size_t>(u_grp) * nb * 1568ULL) : nullptr;
  float8_t acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  for (int kb = 0; kb < nb; ++kb) {
    const int k_base = kb * 256;
    iq3_i8_stage_x_xor(s_X, Xq + static_cast<size_t>(m_base) * K, tid, m_rem, K, k_base);
    {
      const int ib = tid >> 4;
      const int m = tid & 15;
      float sc = 0.0f;
      if (m < m_rem) sc = Xs[static_cast<size_t>(kb * 8 + ib) * M + (m_base + m)];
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
      uint32_t aux_next = sc_arr[lane16];
      uint32_t q3_next = q3_arr[lane];
#pragma unroll
      for (int ib32 = 0; ib32 < 8; ++ib32) {
        const uint32_t aux = aux_next;
        const uint32_t q3_half = q3_next;
        if (ib32 + 1 < 8) {
          aux_next = sc_arr[(ib32 + 1) * 16 + lane16];
          q3_next = q3_arr[(ib32 + 1) * 32 + lane];
        }
        const float db = fmaf(d_h, static_cast<float>(aux >> 28), d_q);
        const iq3_i8x16_t b_own = iq3_i8_decode_fragment(q3_half, aux, is_hi, grid_ptr);
        iq3_i8x16_t a0, a1;
        iq3_i8_load_x_xor(s_X, lane16, ib32, is_hi, a0, a1);
        iq3_i32x8_t iv = {0, 0, 0, 0, 0, 0, 0, 0};
        iv = iq3_i8_wmma(a0, b_own, iv);
        const iq3_i8x16_t b_oth = iq3_i8_shfl_xor16(b_own);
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
      const int gm = m_base + vg * 2 + is_hi;
      if (gm < M) Y[static_cast<size_t>(gm) * N + n_row] = acc[vg];
    }
  }
}

void launch_gemm_wmma_iq3xxs_i8(
    const uint8_t* d_w, const int8_t* d_xq8, const float* d_xscale,
    float* d_y_f32, int M, int N, int K, hipStream_t stream) {
  if (d_w == nullptr || d_xq8 == nullptr || d_xscale == nullptr || d_y_f32 == nullptr ||
      M <= 0 || N <= 0 || K <= 0 || (K & 255) != 0) {
    return;
  }
  if (M == 1 && glimmer_m1_tile16_gemv_enabled()) {
    dim3 grid((N + 31) / 32, 1);
    glimmer_gemv_tile16_iq3_i8_kernel<true, false><<<grid, 64, 0, stream>>>(
        d_w, nullptr, d_xq8, d_xscale, d_y_f32, nullptr, N, K);
    return;
  }
  const uint32_t* g_grid = iq3_signed_grid_device_ptr();
  if (M > 16) {
    dim3 grid((N + 63) / 64, (M + 63) / 64);
    if (glimmer_iq3_i8_grid_const_enabled() && g_grid != nullptr) {
      glimmer_wmma_iq3xxs_i8_pf64_kernel<false><<<grid, 128, 0, stream>>>(
          d_w, d_xq8, d_xscale, g_grid, d_y_f32, M, N, K);
    } else {
      glimmer_wmma_iq3xxs_i8_pf64_kernel<true><<<grid, 128, kGlimmerIq3SignedGridLdsBytes, stream>>>(
          d_w, d_xq8, d_xscale, g_grid, d_y_f32, M, N, K);
    }
    return;
  }
  dim3 grid((N + 63) / 64, 1);
  if (glimmer_iq3_i8_grid_const_enabled() && g_grid != nullptr) {
    glimmer_wmma_iq3xxs_i8_kernel<false><<<grid, 128, 0, stream>>>(
        d_w, d_xq8, d_xscale, g_grid, d_y_f32, M, N, K);
  } else {
    glimmer_wmma_iq3xxs_i8_kernel<true><<<grid, 128, kGlimmerIq3SignedGridLdsBytes, stream>>>(
        d_w, d_xq8, d_xscale, g_grid, d_y_f32, M, N, K);
  }
}

void launch_gemm_wmma_iq3xxs_i8_pair(
    const uint8_t* d_w0, const uint8_t* d_w1,
    const int8_t* d_xq8, const float* d_xscale,
    float* d_y0, float* d_y1, int M, int N, int K, hipStream_t stream) {
  if (d_w0 == nullptr || d_w1 == nullptr || d_xq8 == nullptr || d_xscale == nullptr ||
      d_y0 == nullptr || d_y1 == nullptr || M <= 0 || N <= 0 || K <= 0 || (K & 255) != 0) {
    return;
  }
  if (M == 1 && glimmer_m1_tile16_gemv_enabled()) {
    const int nb_n = (N + 31) / 32;
    dim3 grid(nb_n * 2, 1);
    glimmer_gemv_tile16_iq3_i8_kernel<true, true><<<grid, 64, 0, stream>>>(
        d_w0, d_w1, d_xq8, d_xscale, d_y0, d_y1, N, K);
    return;
  }
  if (M > 16) {
    launch_gemm_wmma_iq3xxs_i8(d_w0, d_xq8, d_xscale, d_y0, M, N, K, stream);
    launch_gemm_wmma_iq3xxs_i8(d_w1, d_xq8, d_xscale, d_y1, M, N, K, stream);
    return;
  }
  const int nb_n = (N + 63) / 64;
  dim3 grid(nb_n * 2, 1);
  const uint32_t* g_grid = iq3_signed_grid_device_ptr();
  if (glimmer_iq3_i8_grid_const_enabled() && g_grid != nullptr) {
    glimmer_wmma_iq3xxs_i8_pair_kernel<false><<<grid, 128, 0, stream>>>(
        d_w0, d_w1, d_xq8, d_xscale, g_grid, d_y0, d_y1, M, N, K);
  } else {
    glimmer_wmma_iq3xxs_i8_pair_kernel<true><<<grid, 128, kGlimmerIq3SignedGridLdsBytes, stream>>>(
        d_w0, d_w1, d_xq8, d_xscale, g_grid, d_y0, d_y1, M, N, K);
  }
}

// ============================================================================
// Wave s11p81: IQ3_S 16-Row Tile-SOA Exact SWAR Signed-INT8 WMMA & FP16 WMMA
// (Lean 4 Theorems 199-201: 0 B extra VRAM, carry-free SWAR neg, 6,912 B LDS)
// ============================================================================
__device__ __forceinline__ uint32_t iq3s_swar_neg4_fast(uint32_t g, uint32_t sb4) noexcept {
  // Force full-rate v_lshlrev_b32 + v_sub_nc_u32 so LLVM cannot fold to quarter-rate v_mul_lo_u32.
  const uint32_t b = (sb4 * 0x00204081u) & 0x01010101u;
  const uint32_t m = strata::glimmer::rdna3_isa::expand_byte_flags(b);
  return (g ^ m) + b;
}

__device__ __forceinline__ iq3_i8x16_t iq3s_i8_decode_fragment_fast(
    uint32_t qw, uint16_t sgw, uint32_t qh_b, int is_hi,
    const uint32_t* __restrict__ s_grid) noexcept {
  const uint32_t qh4 = is_hi ? (qh_b >> 4) : qh_b;
  const uint32_t idx0 = (qw & 0xFFu) | ((qh4 & 1u) << 8);
  const uint32_t idx1 = ((qw >> 8) & 0xFFu) | ((qh4 & 2u) << 7);
  const uint32_t idx2 = ((qw >> 16) & 0xFFu) | ((qh4 & 4u) << 6);
  const uint32_t idx3 = ((qw >> 24) & 0xFFu) | ((qh4 & 8u) << 5);
  union { iq3_i8x16_t v; uint32_t u[4]; } out;
  out.u[0] = iq3s_swar_neg4_fast(s_grid[idx0], sgw & 0xFu);
  out.u[1] = iq3s_swar_neg4_fast(s_grid[idx1], (sgw >> 4) & 0xFu);
  out.u[2] = iq3s_swar_neg4_fast(s_grid[idx2], (sgw >> 8) & 0xFu);
  out.u[3] = iq3s_swar_neg4_fast(s_grid[idx3], (sgw >> 12) & 0xFu);
  return out.v;
}

__device__ __forceinline__ uint32_t iq3s_swar_neg4(uint32_t g, uint32_t sb4) noexcept {
  // Lean 4 proved (w19b_iq3s_swar_magic_mul_exact): 2-instruction sign scatter for sb4 in [0,15].
  const uint32_t b = (sb4 * 0x00204081u) & 0x01010101u;
  const uint32_t m = b * 0xFFu;
  return (g ^ m) + b;
}

__device__ __forceinline__ iq3_i8x16_t iq3s_i8_decode_fragment(
    uint32_t qw, uint16_t sgw, uint32_t qh_b, int is_hi,
    const uint32_t* __restrict__ s_grid) noexcept {
  const int bit0 = is_hi << 2;
  const uint32_t idx0 = (qw & 0xFFu) | (((qh_b >> (bit0 + 0)) & 1u) << 8);
  const uint32_t idx1 = ((qw >> 8) & 0xFFu) | (((qh_b >> (bit0 + 1)) & 1u) << 8);
  const uint32_t idx2 = ((qw >> 16) & 0xFFu) | (((qh_b >> (bit0 + 2)) & 1u) << 8);
  const uint32_t idx3 = ((qw >> 24) & 0xFFu) | (((qh_b >> (bit0 + 3)) & 1u) << 8);
  union { iq3_i8x16_t v; uint32_t u[4]; } out;
  out.u[0] = iq3s_swar_neg4(s_grid[idx0], sgw & 0xFu);
  out.u[1] = iq3s_swar_neg4(s_grid[idx1], (sgw >> 4) & 0xFu);
  out.u[2] = iq3s_swar_neg4(s_grid[idx2], (sgw >> 8) & 0xFu);
  out.u[3] = iq3s_swar_neg4(s_grid[idx3], (sgw >> 12) & 0xFu);
  return out.v;
}

__global__ void __launch_bounds__(128, 3)
glimmer_wmma_iq3s_i8_kernel(
    const uint8_t* __restrict__ W,
    const int8_t* __restrict__ Xq,
    const float* __restrict__ Xs,
    float* __restrict__ Y,
    int M, int N, int K) {
  __shared__ __align__(16) uint32_t s_grid[512];
  __shared__ __align__(16) int8_t s_X[16][256];
  __shared__ __align__(16) float s_dx[8][2][8];
  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int is_hi = lane >> 4;

  // Load 2 KiB iq3s_grid[512] into LDS (128 threads x 4 uint32 = 16 B/thread)
#pragma unroll
  for (int i = tid; i < 512; i += 128) s_grid[i] = iq3s_grid[i];

  const int grp = static_cast<int>(blockIdx.x) * 4 + wave;
  const int u_grp = __builtin_amdgcn_readfirstlane(grp);
  const bool grp_valid = (u_grp * 16 < N);
  const int n_row = u_grp * 16 + lane16;
  const int m_base = static_cast<int>(blockIdx.y) * 16;
  const int m_rem = (M > m_base) ? ((M - m_base < 16) ? (M - m_base) : 16) : 0;
  const int nb = K >> 8;
  const int sk = static_cast<int>(blockIdx.z);
  const int sk_n = static_cast<int>(gridDim.z);
  const int kb_beg = (sk_n > 1) ? ((nb * sk) / sk_n) : 0;
  const int kb_end = (sk_n > 1) ? ((nb * (sk + 1)) / sk_n) : nb;
  const uint8_t* w_grp = grp_valid ? (W + static_cast<size_t>(u_grp) * nb * 1760ULL) : nullptr;
  float8_t acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  for (int kb = kb_beg; kb < kb_end; ++kb) {
    const int k_base = kb * 256;
    iq3_i8_stage_x_xor(s_X, Xq + static_cast<size_t>(m_base) * K, tid, m_rem, K, k_base);
    {
      const int ib = tid >> 4;
      const int m = tid & 15;
      float sc = 0.0f;
      if (m < m_rem) sc = Xs[static_cast<size_t>(kb * 8 + ib) * M + (m_base + m)];
      s_dx[ib][m & 1][m >> 1] = sc;
    }
    __syncthreads();

    if (grp_valid) {
      const uint8_t* tile = w_grp + static_cast<size_t>(kb) * 1760ULL;
      const float d = __half2float(__ushort_as_half(
          reinterpret_cast<const uint16_t*>(tile)[lane16]));
      const uint32_t sc32 = reinterpret_cast<const uint32_t*>(tile + 32)[lane16];
      const uint32_t* qh_arr = reinterpret_cast<const uint32_t*>(tile + 96);
      const uint32_t qh_lo = qh_arr[lane16];
      const uint32_t qh_hi = qh_arr[16 + lane16];
      const uint32_t* qs_arr = reinterpret_cast<const uint32_t*>(tile + 224);
      const uint16_t* sg_arr = reinterpret_cast<const uint16_t*>(tile + 1248);
      uint32_t qw_next = qs_arr[lane];
      uint16_t sg_next = sg_arr[lane];
#pragma unroll
      for (int ib32 = 0; ib32 < 8; ++ib32) {
        const uint32_t qw = qw_next;
        const uint16_t sgw = sg_next;
        if (ib32 + 1 < 8) {
          qw_next = qs_arr[(ib32 + 1) * 32 + lane];
          sg_next = sg_arr[(ib32 + 1) * 32 + lane];
        }
        const uint32_t qh_b = ((ib32 < 4) ? (qh_lo >> (ib32 * 8)) : (qh_hi >> ((ib32 - 4) * 8))) & 0xFFu;
        const int sc_nib = static_cast<int>((sc32 >> (ib32 * 4)) & 0xFu);
        const float db = d * static_cast<float>(1 + 2 * sc_nib);
        const iq3_i8x16_t b_own = iq3s_i8_decode_fragment(qw, sgw, qh_b, is_hi, s_grid);
        const iq3_i8x16_t a0 = iq3_i8_load_frag_lds(&s_X[lane16][((ib32 * 2 + is_hi) ^ lane16) << 4]);
        const iq3_i8x16_t a1 = iq3_i8_load_frag_lds(&s_X[lane16][((ib32 * 2 + (is_hi ^ 1)) ^ lane16) << 4]);
        iq3_i32x8_t iv = {0, 0, 0, 0, 0, 0, 0, 0};
        iv = iq3_i8_wmma(a0, b_own, iv);
        const iq3_i8x16_t b_oth = iq3_i8_shfl_xor16(b_own);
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
    if (kb + 1 < kb_end) __syncthreads();
  }

  if (n_row < N) {
#pragma unroll
    for (int vg = 0; vg < 8; ++vg) {
      const int gm = m_base + vg * 2 + is_hi;
      if (gm < M) {
        Y[(static_cast<size_t>(sk) * static_cast<size_t>(M) + static_cast<size_t>(gm)) * static_cast<size_t>(N) + static_cast<size_t>(n_row)] = acc[vg];
      }
    }
  }
}

template <bool XxsGate>
__global__ void __launch_bounds__(128, XxsGate ? 2 : 3)
glimmer_wmma_iq3s_i8_fused_gu_silu_kernel(
    const uint8_t* __restrict__ Wg,
    const uint8_t* __restrict__ Wu,
    const int8_t* __restrict__ Xq,
    const float* __restrict__ Xs,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    int8_t* __restrict__ out_q8,
    float* __restrict__ out_scale,
    int M, int N, int K) {
  __shared__ __align__(16) uint32_t s_grid[XxsGate ? (512 + 4096) : 512];
  __shared__ __align__(16) int8_t s_X[16][256];
  __shared__ __align__(16) float s_dx[8][2][8];
  __shared__ __align__(16) float s_amax[4][16];
  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int is_hi = lane >> 4;

#pragma unroll
  for (int i = tid; i < 512; i += 128) s_grid[i] = iq3s_grid[i];

  if constexpr (XxsGate) stage_iq3_signed_grid(s_grid + 512, tid);
  constexpr size_t gate_stride = XxsGate ? 1568ULL : 1760ULL;
  const int grp = static_cast<int>(blockIdx.x) * 4 + wave;
  const int u_grp = __builtin_amdgcn_readfirstlane(grp);
  const bool grp_valid = (u_grp * 16 < N);
  const int n_row = u_grp * 16 + lane16;
  const int m_base = static_cast<int>(blockIdx.y) * 16;
  const int m_rem = (M > m_base) ? ((M - m_base < 16) ? (M - m_base) : 16) : 0;
  const int nb = K >> 8;
  const uint8_t* wg_grp = grp_valid ? (Wg + static_cast<size_t>(u_grp) * nb * gate_stride) : nullptr;
  const uint8_t* wu_grp = grp_valid ? (Wu + static_cast<size_t>(u_grp) * nb * 1760ULL) : nullptr;
  float8_t acc_g = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float8_t acc_u = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  for (int kb = 0; kb < nb; ++kb) {
    const int k_base = kb * 256;
    iq3_i8_stage_x_xor(s_X, Xq + static_cast<size_t>(m_base) * K, tid, m_rem, K, k_base);
    {
      const int ib = tid >> 4;
      const int m = tid & 15;
      float sc = 0.0f;
      if (m < m_rem) sc = Xs[static_cast<size_t>(kb * 8 + ib) * M + (m_base + m)];
      s_dx[ib][m & 1][m >> 1] = sc;
    }
    __syncthreads();

    if (grp_valid) {
      const uint8_t* tg = wg_grp + static_cast<size_t>(kb) * gate_stride;
      const uint8_t* tu = wu_grp + static_cast<size_t>(kb) * 1760ULL;
      const float dg = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(tg)[lane16]));
      const float du = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(tu)[lane16]));
      const auto* gate_scales = reinterpret_cast<const uint32_t*>(tg + 32);
      const uint32_t scg = XxsGate ? 0u : gate_scales[lane16];
      const uint32_t scu = reinterpret_cast<const uint32_t*>(tu + 32)[lane16];
      const uint32_t* qhg_arr = reinterpret_cast<const uint32_t*>(tg + 96);
      const uint32_t* qhu_arr = reinterpret_cast<const uint32_t*>(tu + 96);
      const uint32_t* qsg_arr = reinterpret_cast<const uint32_t*>(tg + (XxsGate ? 544 : 224));
      const uint16_t* sgg_arr = reinterpret_cast<const uint16_t*>(tg + 1248);
      const uint32_t* qsu_arr = reinterpret_cast<const uint32_t*>(tu + 224);
      const uint16_t* sgu_arr = reinterpret_cast<const uint16_t*>(tu + 1248);
      uint32_t qhg_word = XxsGate ? 0 : qhg_arr[lane16];
      uint32_t qhu_word = qhu_arr[lane16];
      uint32_t qwg_next = qsg_arr[lane];
      uint16_t sgwg_next = XxsGate ? 0 : sgg_arr[lane];
      uint32_t qwu_next = qsu_arr[lane];
      uint16_t sgwu_next = sgu_arr[lane];
      constexpr int kUnroll = XxsGate ? 8 : 4;
#pragma unroll kUnroll
      for (int ib32 = 0; ib32 < 8; ++ib32) {
        if (ib32 == 4) {
          if constexpr (!XxsGate) qhg_word = qhg_arr[16 + lane16];
          qhu_word = qhu_arr[16 + lane16];
        }
        const uint32_t qwg = qwg_next;
        const uint16_t sgwg = sgwg_next;
        const uint32_t qwu = qwu_next;
        const uint16_t sgwu = sgwu_next;
        if (ib32 + 1 < 8) {
          qwg_next = qsg_arr[(ib32 + 1) * 32 + lane];
          if constexpr (!XxsGate) sgwg_next = sgg_arr[(ib32 + 1) * 32 + lane];
          qwu_next = qsu_arr[(ib32 + 1) * 32 + lane];
          sgwu_next = sgu_arr[(ib32 + 1) * 32 + lane];
        }
        const iq3_i8x16_t a0 = iq3_i8_load_frag_lds(&s_X[lane16][((ib32 * 2 + is_hi) ^ lane16) << 4]);
        const iq3_i8x16_t a1 = iq3_i8_load_frag_lds(&s_X[lane16][((ib32 * 2 + (is_hi ^ 1)) ^ lane16) << 4]);
        const float4 dx0 = *reinterpret_cast<const float4*>(&s_dx[ib32][is_hi][0]);
        const float4 dx1 = *reinterpret_cast<const float4*>(&s_dx[ib32][is_hi][4]);
        const float dxv[8] = {dx0.x, dx0.y, dx0.z, dx0.w, dx1.x, dx1.y, dx1.z, dx1.w};
        const int qh_shift = (ib32 & 3) * 8;
        const uint32_t qhg_b = (qhg_word >> qh_shift) & 0xFFu;
        const uint32_t qhu_b = (qhu_word >> qh_shift) & 0xFFu;
        {
          float dbg;
          iq3_i8x16_t bg_own;
          if constexpr (XxsGate) {
            const uint32_t aux = gate_scales[ib32 * 16 + lane16];
            dbg = fmaf(dg * 0.5f, static_cast<float>(aux >> 28), dg * 0.25f);
            bg_own = iq3_i8_decode_fragment(qwg, aux, is_hi, s_grid + 512);
          } else {
            dbg = dg * static_cast<float>(1 + 2 * static_cast<int>((scg >> (ib32 * 4)) & 0xFu));
            bg_own = iq3s_i8_decode_fragment_fast(qwg, sgwg, qhg_b, is_hi, s_grid);
          }
          iq3_i32x8_t ivg = {0, 0, 0, 0, 0, 0, 0, 0};
          ivg = iq3_i8_wmma(a0, bg_own, ivg);
          ivg = iq3_i8_wmma(a1, iq3_i8_shfl_xor16(bg_own), ivg);
#pragma unroll
          for (int vg = 0; vg < 8; ++vg) {
            acc_g[vg] = fmaf(static_cast<float>(ivg[vg]), dbg * dxv[vg], acc_g[vg]);
          }
        }
        {
          const float dbu = du * static_cast<float>(1 + 2 * static_cast<int>((scu >> (ib32 * 4)) & 0xFu));
          const iq3_i8x16_t bu_own = iq3s_i8_decode_fragment_fast(qwu, sgwu, qhu_b, is_hi, s_grid);
          iq3_i32x8_t ivu = {0, 0, 0, 0, 0, 0, 0, 0};
          ivu = iq3_i8_wmma(a0, bu_own, ivu);
          ivu = iq3_i8_wmma(a1, iq3_i8_shfl_xor16(bu_own), ivu);
#pragma unroll
          for (int vg = 0; vg < 8; ++vg) {
            acc_u[vg] = fmaf(static_cast<float>(ivu[vg]), dbu * dxv[vg], acc_u[vg]);
          }
        }
      }
    }
    if (kb + 1 < nb) __syncthreads();
  }

  if (out_q8 != nullptr && out_scale != nullptr) {
    const int blk = (static_cast<int>(blockIdx.x) * 2) + (wave >> 1);
    float v_buf[8];
#pragma unroll
    for (int vg = 0; vg < 8; ++vg) {
      const int lm = vg * 2 + is_hi;
      const int gm = m_base + lm;
      float v = 0.0f;
      if (gm < M && n_row < N) {
        const float g = acc_g[vg];
        v = XxsGate ? glimmer_silu_mul_exp2(g, acc_u[vg])
                    : (g / (1.0f + exp2f(-g * kLog2E))) * acc_u[vg];
        const size_t idx = static_cast<size_t>(gm) * N + n_row;
        if (out_f32) out_f32[idx] = v;
        if (out_f16) out_f16[idx] = __half_as_ushort(__float2half(v));
      }
      // Match the separate FP16 SiLU store and packed down-input quantizer.
      if constexpr (XxsGate) v = __half2float(__float2half(v));
      v_buf[vg] = v;
      float amax16 = fabsf(v);
      amax16 = fmaxf(amax16, __shfl_xor(amax16, 8, 32));
      amax16 = fmaxf(amax16, __shfl_xor(amax16, 4, 32));
      amax16 = fmaxf(amax16, __shfl_xor(amax16, 2, 32));
      amax16 = fmaxf(amax16, __shfl_xor(amax16, 1, 32));
      if (lane16 == 0) s_amax[wave][lm] = amax16;
    }
    __syncthreads();
#pragma unroll
    for (int vg = 0; vg < 8; ++vg) {
      const int lm = vg * 2 + is_hi;
      const int gm = m_base + lm;
      if (gm < M) {
        const float amax32 = fmaxf(s_amax[wave & ~1][lm], s_amax[(wave & ~1) | 1][lm]);
        const float id = (amax32 > 0.0f) ? (127.0f / amax32) : 0.0f;
        int q = __float2int_rn(v_buf[vg] * id);
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
        if (n_row < N) {
          out_q8[static_cast<size_t>(gm) * static_cast<size_t>(N) + static_cast<size_t>(n_row)] =
              static_cast<int8_t>(q);
        }
        if ((wave & 1) == 0 && lane16 == 0 && (blk * 32 < N)) {
          out_scale[static_cast<size_t>(blk) * static_cast<size_t>(M) + static_cast<size_t>(gm)] =
              (amax32 > 0.0f) ? (XxsGate ? amax32 / 127.0f : amax32 * (1.0f / 127.0f)) : 0.0f;
        }
      }
    }
  } else if (n_row < N) {
#pragma unroll
    for (int vg = 0; vg < 8; ++vg) {
      const int gm = m_base + vg * 2 + is_hi;
      if (gm < M) {
        const float g = acc_g[vg];
        const float v = XxsGate ? glimmer_silu_mul_exp2(g, acc_u[vg])
                                : (g / (1.0f + exp2f(-g * kLog2E))) * acc_u[vg];
        const size_t idx = static_cast<size_t>(gm) * N + n_row;
        if (out_f32) out_f32[idx] = v;
        if (out_f16) out_f16[idx] = __half_as_ushort(__float2half(v));
      }
    }
  }
}

template <int MTILE>
__global__ void __launch_bounds__(128)
gemm_wmma_iq3s_tile16_f16_kernel(
    const uint8_t* __restrict__ W,
    const uint16_t* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K) {
  __shared__ __align__(16) uint32_t s_grid[512];
  __shared__ __align__(16) _Float16 s_X[16 * MTILE][256];
  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int is_hi = lane >> 4;
  const int m_base = static_cast<int>(blockIdx.y) * (16 * MTILE);
  const int grp = static_cast<int>(blockIdx.x) * 4 + wave;
  const int u_grp = __builtin_amdgcn_readfirstlane(grp);
  const bool grp_valid = (u_grp * 16 < N);
  const int n_row = u_grp * 16 + lane16;
  const int nb = K >> 8;

#pragma unroll
  for (int i = tid; i < 512; i += 128) s_grid[i] = iq3s_grid[i];

  const uint8_t* w_grp = grp_valid ? (W + static_cast<size_t>(u_grp) * nb * 1760ULL) : nullptr;
  float8_t acc[MTILE];
#pragma unroll
  for (int mt = 0; mt < MTILE; ++mt) {
    acc[mt] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  }

  for (int kb = 0; kb < nb; ++kb) {
    const int k_base = kb * 256;
    for (int i = tid; i < 16 * MTILE * 32; i += 128) {
      const int mr = i >> 5;
      const int c8_idx = i & 31;
      const int sw_c8 = (c8_idx ^ (mr & 7)) << 3;
      const int gm = m_base + mr;
      uint4 v = {0u, 0u, 0u, 0u};
      if (gm < M) {
        v = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(gm) * K + k_base + c8_idx * 8);
      }
      *reinterpret_cast<uint4*>(&s_X[mr][sw_c8]) = v;
    }
    __syncthreads();

    if (grp_valid) {
      const uint8_t* tile = w_grp + static_cast<size_t>(kb) * 1760ULL;
      const float d = __half2float(__ushort_as_half(
          reinterpret_cast<const uint16_t*>(tile)[lane16]));
      const uint32_t sc32 = reinterpret_cast<const uint32_t*>(tile + 32)[lane16];
      const uint32_t* qh_arr = reinterpret_cast<const uint32_t*>(tile + 96);
      const uint32_t qh_lo = qh_arr[lane16];
      const uint32_t qh_hi = qh_arr[16 + lane16];
      const uint32_t* qs_arr = reinterpret_cast<const uint32_t*>(tile + 224);
      const uint16_t* sg_arr = reinterpret_cast<const uint16_t*>(tile + 1248);
#pragma unroll
      for (int ib32 = 0; ib32 < 8; ++ib32) {
        const uint32_t qw = qs_arr[ib32 * 32 + lane];
        const uint16_t sgw = sg_arr[ib32 * 32 + lane];
        const uint32_t qh_b = ((ib32 < 4) ? (qh_lo >> (ib32 * 8)) : (qh_hi >> ((ib32 - 4) * 8))) & 0xFFu;
        const int sc_nib = static_cast<int>((sc32 >> (ib32 * 4)) & 0xFu);
        const float db = d * static_cast<float>(1 + 2 * sc_nib);
        union { iq3_i8x16_t v; int8_t b[16]; } bu;
        bu.v = iq3s_i8_decode_fragment(qw, sgw, qh_b, is_hi, s_grid);
        half16_t b_own;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
          b_own[j] = static_cast<_Float16>(db * static_cast<float>(bu.b[j]));
        }
        const half16_t b_oth = shfl_xor16_half16(b_own);
        const int k0_local = ib32 * 32 + (is_hi ? 16 : 0);
        const int k1_local = ib32 * 32 + (is_hi ? 0 : 16);
#pragma unroll
        for (int mt = 0; mt < MTILE; ++mt) {
          const int mr = mt * 16 + lane16;
          const int kc0 = k0_local >> 3;
          const int kc1 = k1_local >> 3;
          union { half16_t h; uint4 u[2]; } a0, a1;
          a0.u[0] = *reinterpret_cast<const uint4*>(&s_X[mr][(kc0 ^ (mr & 7)) << 3]);
          a0.u[1] = *reinterpret_cast<const uint4*>(&s_X[mr][((kc0 + 1) ^ (mr & 7)) << 3]);
          acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0.h, b_own, acc[mt]);
          a1.u[0] = *reinterpret_cast<const uint4*>(&s_X[mr][(kc1 ^ (mr & 7)) << 3]);
          a1.u[1] = *reinterpret_cast<const uint4*>(&s_X[mr][((kc1 + 1) ^ (mr & 7)) << 3]);
          acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1.h, b_oth, acc[mt]);
        }
      }
    }
    if (kb + 1 < nb) __syncthreads();
  }

  if (n_row < N) {
#pragma unroll
    for (int mt = 0; mt < MTILE; ++mt) {
#pragma unroll
      for (int vg = 0; vg < 8; ++vg) {
        const int gm = m_base + mt * 16 + vg * 2 + is_hi;
        if (gm < M) {
          const float out_v = acc[mt][vg];
          Y[static_cast<size_t>(gm) * N + n_row] = isfinite(out_v) ? out_v : 0.0f;
        }
      }
    }
  }
}

// Wave s11p82: IQ3_S i8-WMMA Pair Kernel (Q+Gate / K+V single launch, Lean Thm 208).
__global__ void __launch_bounds__(128, 3)
glimmer_wmma_iq3s_i8_pair_kernel(
    const uint8_t* __restrict__ W0,
    const uint8_t* __restrict__ W1,
    const int8_t* __restrict__ Xq,
    const float* __restrict__ Xs,
    float* __restrict__ Y0,
    float* __restrict__ Y1,
    int M, int N, int K) {
  __shared__ __align__(16) uint32_t s_grid[512];
  __shared__ __align__(16) int8_t s_X[16][272];
  __shared__ __align__(16) float s_dx[8][2][8];
  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int is_hi = lane >> 4;
  const int k0_off = is_hi ? 16 : 0;
  const int k1_off = is_hi ? 0 : 16;

#pragma unroll
  for (int i = tid; i < 512; i += 128) s_grid[i] = iq3s_grid[i];

  const int nb_n = (N + 63) / 64;
  const int bx = static_cast<int>(blockIdx.x);
  const bool is_second = (bx >= nb_n);
  const int local_bx = is_second ? (bx - nb_n) : bx;
  const uint8_t* W = is_second ? W1 : W0;
  float* Y = is_second ? Y1 : Y0;

  const int grp = local_bx * 4 + wave;
  const int u_grp = __builtin_amdgcn_readfirstlane(grp);
  const bool grp_valid = (u_grp * 16 < N);
  const int n_row = u_grp * 16 + lane16;
  const int nb = K >> 8;
  const uint8_t* w_grp = grp_valid ? (W + static_cast<size_t>(u_grp) * nb * 1760ULL) : nullptr;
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
      const uint8_t* tile = w_grp + static_cast<size_t>(kb) * 1760ULL;
      const float d = __half2float(__ushort_as_half(
          reinterpret_cast<const uint16_t*>(tile)[lane16]));
      const uint32_t sc32 = reinterpret_cast<const uint32_t*>(tile + 32)[lane16];
      const uint32_t* qh_arr = reinterpret_cast<const uint32_t*>(tile + 96);
      const uint32_t qh_lo = qh_arr[lane16];
      const uint32_t qh_hi = qh_arr[16 + lane16];
      const uint32_t* qs_arr = reinterpret_cast<const uint32_t*>(tile + 224);
      const uint16_t* sg_arr = reinterpret_cast<const uint16_t*>(tile + 1248);
      uint32_t qw_next = qs_arr[lane];
      uint16_t sg_next = sg_arr[lane];
#pragma unroll
      for (int ib32 = 0; ib32 < 8; ++ib32) {
        const uint32_t qw = qw_next;
        const uint16_t sgw = sg_next;
        if (ib32 + 1 < 8) {
          qw_next = qs_arr[(ib32 + 1) * 32 + lane];
          sg_next = sg_arr[(ib32 + 1) * 32 + lane];
        }
        const uint32_t qh_b = ((ib32 < 4) ? (qh_lo >> (ib32 * 8)) : (qh_hi >> ((ib32 - 4) * 8))) & 0xFFu;
        const int sc_nib = static_cast<int>((sc32 >> (ib32 * 4)) & 0xFu);
        const float db = d * static_cast<float>(1 + 2 * sc_nib);
        const iq3_i8x16_t b_own = iq3s_i8_decode_fragment_fast(qw, sgw, qh_b, is_hi, s_grid);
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
      if (gm < M) {
        Y[static_cast<size_t>(gm) * static_cast<size_t>(N) + static_cast<size_t>(n_row)] = acc[vg];
      }
    }
  }
}

// ============================================================================
// W20A: Dedicated M=1 Tile16 `rdna3_sudot4_ss` GEMV for IQ3_S / IQ3_XXS / GU
// (Lean 4 `w20a_m1_tile16_gemv_exact_and_grid`: 64 threads = 2 waves = 32 rows,
//  0 s_X LDS, 0 K-loop barriers, 0 B extra VRAM, 100% model-agnostic by qtype)
// ============================================================================
static inline bool glimmer_m1_tile16_gemv_enabled() noexcept {
  static const bool enabled = read_env_bool("STRATA_GLIMMER_M1_TILE16_GEMV", true);
  return enabled;
}

__device__ __forceinline__ int32_t iq3_m1_dot16_u4(
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, uint4 xq) noexcept {
  int32_t d = 0;
  d = strata::glimmer::hip_common::rdna3_sudot4_ss(static_cast<int32_t>(w0), static_cast<int32_t>(xq.x), d);
  d = strata::glimmer::hip_common::rdna3_sudot4_ss(static_cast<int32_t>(w1), static_cast<int32_t>(xq.y), d);
  d = strata::glimmer::hip_common::rdna3_sudot4_ss(static_cast<int32_t>(w2), static_cast<int32_t>(xq.z), d);
  d = strata::glimmer::hip_common::rdna3_sudot4_ss(static_cast<int32_t>(w3), static_cast<int32_t>(xq.w), d);
  return d;
}

__device__ __forceinline__ int32_t iq3s_m1_dot16(
    uint32_t qw, uint16_t sgw, uint32_t qh_b, int is_hi,
    const uint32_t* __restrict__ s_grid, uint4 xq) noexcept {
  const int bit0 = is_hi << 2;
  const uint32_t w0 = iq3s_swar_neg4(s_grid[(qw & 0xFFu) | (((qh_b >> (bit0 + 0)) & 1u) << 8)], sgw & 0xFu);
  const uint32_t w1 = iq3s_swar_neg4(s_grid[((qw >> 8) & 0xFFu) | (((qh_b >> (bit0 + 1)) & 1u) << 8)], (sgw >> 4) & 0xFu);
  const uint32_t w2 = iq3s_swar_neg4(s_grid[((qw >> 16) & 0xFFu) | (((qh_b >> (bit0 + 2)) & 1u) << 8)], (sgw >> 8) & 0xFu);
  const uint32_t w3 = iq3s_swar_neg4(s_grid[((qw >> 24) & 0xFFu) | (((qh_b >> (bit0 + 3)) & 1u) << 8)], (sgw >> 12) & 0xFu);
  return iq3_m1_dot16_u4(w0, w1, w2, w3, xq);
}

__device__ __forceinline__ int32_t iq3xxs_m1_dot16(
    uint32_t q3_half, uint32_t aux32, int is_hi,
    const uint32_t* __restrict__ s_grid256, uint4 xq) noexcept {
  const int l0 = is_hi * 2;
  const uint32_t s7_0 = (aux32 >> (7 * l0)) & 0x7FU;
  const uint32_t sg0 = s7_0 | ((static_cast<uint32_t>(__popc(s7_0)) & 1U) << 7);
  const uint32_t s7_1 = (aux32 >> (7 * (l0 + 1))) & 0x7FU;
  const uint32_t sg1 = s7_1 | ((static_cast<uint32_t>(__popc(s7_1)) & 1U) << 7);
  const uint32_t w0 = iq3s_swar_neg4(s_grid256[(q3_half      ) & 0xFFU], sg0 & 0x0FU);
  const uint32_t w1 = iq3s_swar_neg4(s_grid256[(q3_half >>  8) & 0xFFU], sg0 >> 4);
  const uint32_t w2 = iq3s_swar_neg4(s_grid256[(q3_half >> 16) & 0xFFU], sg1 & 0x0FU);
  const uint32_t w3 = iq3s_swar_neg4(s_grid256[(q3_half >> 24) & 0xFFU], sg1 >> 4);
  return iq3_m1_dot16_u4(w0, w1, w2, w3, xq);
}

// Pack independent rows per weight tile. The inner row loop reuses decoded
// weights while each accumulator follows the exact M=1 half-wave order.
// Q8 values are row-major and their scales are [K/32, Rows].
template <bool IsXxs, bool IsPair, int Rows, int Pack>
__global__ void __launch_bounds__(64, 8)
glimmer_gemv_tile16_iq3_i8_kernel(
    const uint8_t* __restrict__ W0,
    const uint8_t* __restrict__ W1,
    const int8_t* __restrict__ Xq,
    const float* __restrict__ Xs,
    float* __restrict__ Y0,
    float* __restrict__ Y1,
    int N, int K) {
  static_assert(Pack > 0 && Rows % Pack == 0);
  const int row = (static_cast<int>(blockIdx.x) % (Rows / Pack)) * Pack;
  const int tile = static_cast<int>(blockIdx.x) / (Rows / Pack);
  Xq += row * K;
  Y0 += row * N;
  if constexpr (IsPair) Y1 += row * N;
  __shared__ __align__(16) uint32_t s_grid[IsXxs ? 256 : 512];
  const int tid = static_cast<int>(threadIdx.x);
  if constexpr (IsXxs) {
#pragma unroll
    for (int i = tid; i < 256; i += 64) s_grid[i] = iq3xxs_grid[i];
  } else {
#pragma unroll
    for (int i = tid; i < 512; i += 64) s_grid[i] = iq3s_grid[i];
  }
  __syncthreads();

  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int is_hi = lane >> 4;
  int bx = tile;
  const uint8_t* W = W0;
  float* Y = Y0;
  if constexpr (IsPair) {
    const int nb_n = (N + 31) / 32;
    if (bx >= nb_n) {
      bx -= nb_n;
      W = W1;
      Y = Y1;
    }
  }
  const int grp = bx * 2 + wave;
  const int u_grp = __builtin_amdgcn_readfirstlane(grp);
  if (u_grp * 16 >= N) return;
  const int n_row = u_grp * 16 + lane16;
  const int nb = K >> 8;
  constexpr size_t kTileBytes = IsXxs ? 1568ULL : 1760ULL;
  const uint8_t* w_grp = W + static_cast<size_t>(u_grp) * nb * kTileBytes;
  float acc[Pack]{};

  for (int kb = 0; kb < nb; ++kb) {
    const uint8_t* tile = w_grp + static_cast<size_t>(kb) * kTileBytes;
    const float d = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(tile)[lane16]));
    const uint4* xq_kb = reinterpret_cast<const uint4*>(Xq + static_cast<size_t>(kb) * 256ULL);
    if constexpr (IsXxs) {
      const float d_q = d * 0.25f;
      const float d_h = d * 0.5f;
      const uint32_t* sc_arr = reinterpret_cast<const uint32_t*>(tile + 32);
      const uint32_t* q3_arr = reinterpret_cast<const uint32_t*>(tile + 544);
#pragma clang loop unroll_count(Rows == 1 ? 8 : 2)
      for (int ib32 = 0; ib32 < 8; ++ib32) {
#pragma unroll
        for (int j = 0; j < Pack; ++j) {
          const uint4 xq = xq_kb[j * (K / 16) + ib32 * 2 + is_hi];
          const float xs = Xs[(kb * 8 + ib32) * Rows + row + j];
          const uint32_t aux = sc_arr[ib32 * 16 + lane16];
          const uint32_t q3 = q3_arr[ib32 * 32 + lane];
          const float db = fmaf(d_h, static_cast<float>(aux >> 28), d_q);
          const int32_t dot = iq3xxs_m1_dot16(q3, aux, is_hi, s_grid, xq);
          acc[j] = fmaf(static_cast<float>(dot), db * xs, acc[j]);
        }
      }
    } else {
      const uint32_t sc32 = reinterpret_cast<const uint32_t*>(tile + 32)[lane16];
      const uint32_t* qh_arr = reinterpret_cast<const uint32_t*>(tile + 96);
      const uint32_t qh_lo = qh_arr[lane16];
      const uint32_t qh_hi = qh_arr[16 + lane16];
      const uint32_t* qs_arr = reinterpret_cast<const uint32_t*>(tile + 224);
      const uint16_t* sg_arr = reinterpret_cast<const uint16_t*>(tile + 1248);
#pragma clang loop unroll_count(Rows == 1 ? 8 : 2)
      for (int ib32 = 0; ib32 < 8; ++ib32) {
#pragma unroll
        for (int j = 0; j < Pack; ++j) {
          const uint4 xq = xq_kb[j * (K / 16) + ib32 * 2 + is_hi];
          const float xs = Xs[(kb * 8 + ib32) * Rows + row + j];
          const uint32_t qw = qs_arr[ib32 * 32 + lane];
          const uint16_t sgw = sg_arr[ib32 * 32 + lane];
          const uint32_t qh_b = ((ib32 < 4) ? (qh_lo >> (ib32 * 8)) : (qh_hi >> ((ib32 - 4) * 8))) & 0xFFu;
          const float db = d * static_cast<float>(1 + 2 * static_cast<int>((sc32 >> (ib32 * 4)) & 0xFu));
          const int32_t dot = iq3s_m1_dot16(qw, sgw, qh_b, is_hi, s_grid, xq);
          acc[j] = fmaf(static_cast<float>(dot), db * xs, acc[j]);
        }
      }
    }
  }
#pragma unroll
  for (int j = 0; j < Pack; ++j) {
    acc[j] += __shfl_xor(acc[j], 16, 32);
    if (is_hi == 0 && n_row < N) Y[j * N + n_row] = acc[j];
  }
}

#if defined(STRATA_NATIVE_KFD_ONLY)
template __global__ void glimmer_gemv_tile16_iq3_i8_kernel<true, false, 8, 8>(
    const uint8_t* W0, const uint8_t* W1, const int8_t* Xq, const float* Xs, float* Y0, float* Y1, int N, int K);
template __global__ void glimmer_gemv_tile16_iq3_i8_kernel<true, false, 16, 8>(
    const uint8_t* W0, const uint8_t* W1, const int8_t* Xq, const float* Xs, float* Y0, float* Y1, int N, int K);
template __global__ void glimmer_gemv_tile16_iq3_i8_kernel<true, true, 8, 8>(
    const uint8_t* W0, const uint8_t* W1, const int8_t* Xq, const float* Xs, float* Y0, float* Y1, int N, int K);
template __global__ void glimmer_gemv_tile16_iq3_i8_kernel<true, true, 16, 8>(
    const uint8_t* W0, const uint8_t* W1, const int8_t* Xq, const float* Xs, float* Y0, float* Y1, int N, int K);
template __global__ void glimmer_gemv_tile16_iq3_i8_kernel<false, false, 8, 8>(
    const uint8_t* W0, const uint8_t* W1, const int8_t* Xq, const float* Xs, float* Y0, float* Y1, int N, int K);
template __global__ void glimmer_gemv_tile16_iq3_i8_kernel<false, false, 16, 8>(
    const uint8_t* W0, const uint8_t* W1, const int8_t* Xq, const float* Xs, float* Y0, float* Y1, int N, int K);
template __global__ void glimmer_gemv_tile16_iq3_i8_kernel<true, false, 32, 8>(
    const uint8_t* W0, const uint8_t* W1, const int8_t* Xq, const float* Xs, float* Y0, float* Y1, int N, int K);
template __global__ void glimmer_gemv_tile16_iq3_i8_kernel<true, false, 64, 8>(
    const uint8_t* W0, const uint8_t* W1, const int8_t* Xq, const float* Xs, float* Y0, float* Y1, int N, int K);
template __global__ void glimmer_gemv_tile16_iq3_i8_kernel<true, true, 32, 8>(
    const uint8_t* W0, const uint8_t* W1, const int8_t* Xq, const float* Xs, float* Y0, float* Y1, int N, int K);
template __global__ void glimmer_gemv_tile16_iq3_i8_kernel<true, true, 64, 8>(
    const uint8_t* W0, const uint8_t* W1, const int8_t* Xq, const float* Xs, float* Y0, float* Y1, int N, int K);
template __global__ void glimmer_gemv_tile16_iq3_i8_kernel<false, false, 32, 8>(
    const uint8_t* W0, const uint8_t* W1, const int8_t* Xq, const float* Xs, float* Y0, float* Y1, int N, int K);
template __global__ void glimmer_gemv_tile16_iq3_i8_kernel<false, false, 64, 8>(
    const uint8_t* W0, const uint8_t* W1, const int8_t* Xq, const float* Xs, float* Y0, float* Y1, int N, int K);
#endif

template <bool GateXxs, bool UpXxs, int Rows, int Pack>
__global__ void __launch_bounds__(64, 6)
glimmer_gemv_tile16_iq3_i8_fused_gu_silu_kernel(
    const uint8_t* __restrict__ Wg,
    const uint8_t* __restrict__ Wu,
    const int8_t* __restrict__ Xq,
    const float* __restrict__ Xs,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    int8_t* __restrict__ out_q8,
    float* __restrict__ out_scale,
    int N, int K) {
  static_assert(Pack > 0 && Rows % Pack == 0);
  const int row = (static_cast<int>(blockIdx.x) % (Rows / Pack)) * Pack;
  const int tile = static_cast<int>(blockIdx.x) / (Rows / Pack);
  Xq += row * K;
  if (out_f32) out_f32 += row * N;
  if (out_f16) out_f16 += row * N;
  if (out_q8) out_q8 += row * N;
  constexpr int kGridWords = (GateXxs && UpXxs) ? 256 : ((!GateXxs && !UpXxs) ? 512 : 768);
  __shared__ __align__(16) uint32_t s_grid[kGridWords];
  __shared__ __align__(16) float s_amax[Pack][2];
  const int tid = static_cast<int>(threadIdx.x);
  if constexpr (GateXxs && UpXxs) {
#pragma unroll
    for (int i = tid; i < 256; i += 64) s_grid[i] = iq3xxs_grid[i];
  } else if constexpr (!GateXxs && !UpXxs) {
#pragma unroll
    for (int i = tid; i < 512; i += 64) s_grid[i] = iq3s_grid[i];
  } else {
#pragma unroll
    for (int i = tid; i < 512; i += 64) s_grid[i] = iq3s_grid[i];
#pragma unroll
    for (int i = tid; i < 256; i += 64) s_grid[512 + i] = iq3xxs_grid[i];
  }
  __syncthreads();

  const uint32_t* s_grid_g = (GateXxs && !UpXxs) ? (s_grid + 512) : s_grid;
  const uint32_t* s_grid_u = (!GateXxs && UpXxs) ? (s_grid + 512) : s_grid;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int is_hi = lane >> 4;
  const int grp = tile * 2 + wave;
  const int u_grp = __builtin_amdgcn_readfirstlane(grp);
  const bool grp_valid = (u_grp * 16 < N);
  const int n_row = u_grp * 16 + lane16;
  const int nb = K >> 8;
  constexpr size_t kGateBytes = GateXxs ? 1568ULL : 1760ULL;
  constexpr size_t kUpBytes = UpXxs ? 1568ULL : 1760ULL;
  const uint8_t* wg_grp = grp_valid ? (Wg + static_cast<size_t>(u_grp) * nb * kGateBytes) : nullptr;
  const uint8_t* wu_grp = grp_valid ? (Wu + static_cast<size_t>(u_grp) * nb * kUpBytes) : nullptr;
  float acc_g[Pack]{};
  float acc_u[Pack]{};

  if (grp_valid) {
    for (int kb = 0; kb < nb; ++kb) {
      const uint8_t* tg = wg_grp + static_cast<size_t>(kb) * kGateBytes;
      const uint8_t* tu = wu_grp + static_cast<size_t>(kb) * kUpBytes;
      const float dg = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(tg)[lane16]));
      const float du = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(tu)[lane16]));
      const uint4* xq_kb = reinterpret_cast<const uint4*>(Xq + static_cast<size_t>(kb) * 256ULL);
      const uint32_t* scg_arr = reinterpret_cast<const uint32_t*>(tg + 32);
      const uint32_t* scu_arr = reinterpret_cast<const uint32_t*>(tu + 32);
      const uint32_t scg32 = GateXxs ? 0u : scg_arr[lane16];
      const uint32_t scu32 = UpXxs ? 0u : scu_arr[lane16];
      const uint32_t* qhg_arr = reinterpret_cast<const uint32_t*>(tg + 96);
      const uint32_t* qhu_arr = reinterpret_cast<const uint32_t*>(tu + 96);
      const uint32_t qhg_lo = GateXxs ? 0u : qhg_arr[lane16];
      const uint32_t qhg_hi = GateXxs ? 0u : qhg_arr[16 + lane16];
      const uint32_t qhu_lo = UpXxs ? 0u : qhu_arr[lane16];
      const uint32_t qhu_hi = UpXxs ? 0u : qhu_arr[16 + lane16];
      const uint32_t* qsg_arr = reinterpret_cast<const uint32_t*>(tg + (GateXxs ? 544 : 224));
      const uint16_t* sgg_arr = reinterpret_cast<const uint16_t*>(tg + 1248);
      const uint32_t* qsu_arr = reinterpret_cast<const uint32_t*>(tu + (UpXxs ? 544 : 224));
      const uint16_t* sgu_arr = reinterpret_cast<const uint16_t*>(tu + 1248);
#pragma clang loop unroll_count(Rows == 1 ? 8 : 2)
      for (int ib32 = 0; ib32 < 8; ++ib32) {
#pragma unroll
        for (int j = 0; j < Pack; ++j) {
          const uint4 xq = xq_kb[j * (K / 16) + ib32 * 2 + is_hi];
          const float xs = Xs[(kb * 8 + ib32) * Rows + row + j];
          if constexpr (GateXxs) {
            const uint32_t auxg = scg_arr[ib32 * 16 + lane16];
            const uint32_t qg = qsg_arr[ib32 * 32 + lane];
            const float dbg = fmaf(dg * 0.5f, static_cast<float>(auxg >> 28), dg * 0.25f);
            acc_g[j] = fmaf(static_cast<float>(iq3xxs_m1_dot16(qg, auxg, is_hi, s_grid_g, xq)), dbg * xs, acc_g[j]);
          } else {
            const uint32_t qg = qsg_arr[ib32 * 32 + lane];
            const uint16_t sg = sgg_arr[ib32 * 32 + lane];
            const uint32_t qhg_b = ((ib32 < 4) ? (qhg_lo >> (ib32 * 8)) : (qhg_hi >> ((ib32 - 4) * 8))) & 0xFFu;
            const float dbg = dg * static_cast<float>(1 + 2 * static_cast<int>((scg32 >> (ib32 * 4)) & 0xFu));
            acc_g[j] = fmaf(static_cast<float>(iq3s_m1_dot16(qg, sg, qhg_b, is_hi, s_grid_g, xq)), dbg * xs, acc_g[j]);
          }
          if constexpr (UpXxs) {
            const uint32_t auxu = scu_arr[ib32 * 16 + lane16];
            const uint32_t qu = qsu_arr[ib32 * 32 + lane];
            const float dbu = fmaf(du * 0.5f, static_cast<float>(auxu >> 28), du * 0.25f);
            acc_u[j] = fmaf(static_cast<float>(iq3xxs_m1_dot16(qu, auxu, is_hi, s_grid_u, xq)), dbu * xs, acc_u[j]);
          } else {
            const uint32_t qu = qsu_arr[ib32 * 32 + lane];
            const uint16_t su = sgu_arr[ib32 * 32 + lane];
            const uint32_t qhu_b = ((ib32 < 4) ? (qhu_lo >> (ib32 * 8)) : (qhu_hi >> ((ib32 - 4) * 8))) & 0xFFu;
            const float dbu = du * static_cast<float>(1 + 2 * static_cast<int>((scu32 >> (ib32 * 4)) & 0xFu));
            acc_u[j] = fmaf(static_cast<float>(iq3s_m1_dot16(qu, su, qhu_b, is_hi, s_grid_u, xq)), dbu * xs, acc_u[j]);
          }
        }
      }
    }
  }
#pragma unroll
  for (int j = 0; j < Pack; ++j) {
    acc_g[j] += __shfl_xor(acc_g[j], 16, 32);
    acc_u[j] += __shfl_xor(acc_u[j], 16, 32);
    float v = 0.0f;
    if (is_hi == 0 && n_row < N) {
      v = glimmer_silu_mul_exp2(acc_g[j], acc_u[j]);
      if (out_f32) out_f32[j * N + n_row] = v;
      if (out_f16) out_f16[j * N + n_row] = __half_as_ushort(__float2half(v));
    }
    if (out_q8 != nullptr && out_scale != nullptr) {
      if (is_hi == 0) {
        if constexpr (GateXxs && !UpXxs) v = __half2float(__float2half(v));
        float amax16 = fabsf(v);
        amax16 = fmaxf(amax16, __shfl_xor(amax16, 8, 32));
        amax16 = fmaxf(amax16, __shfl_xor(amax16, 4, 32));
        amax16 = fmaxf(amax16, __shfl_xor(amax16, 2, 32));
        amax16 = fmaxf(amax16, __shfl_xor(amax16, 1, 32));
        if (lane16 == 0) s_amax[j][wave] = amax16;
      }
      __syncthreads();
      if (is_hi == 0) {
        const float amax32 = fmaxf(s_amax[j][0], s_amax[j][1]);
        const float id = (amax32 > 0.0f) ? (127.0f / amax32) : 0.0f;
        int q = __float2int_rn(v * id);
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
        if (n_row < N) out_q8[j * N + n_row] = static_cast<int8_t>(q);
        if (wave == 0 && lane16 == 0) out_scale[tile * Rows + row + j] = amax32 / 127.0f;
      }
    }
  }
}

#if defined(STRATA_NATIVE_KFD_ONLY)
template __global__ void glimmer_gemv_tile16_iq3_i8_fused_gu_silu_kernel<true, true, 8, 8>(
    const uint8_t* Wg, const uint8_t* Wu, const int8_t* Xq, const float* Xs, float* out_f32, uint16_t* out_f16, int8_t* out_q8, float* out_scale, int N, int K);
template __global__ void glimmer_gemv_tile16_iq3_i8_fused_gu_silu_kernel<true, true, 16, 8>(
    const uint8_t* Wg, const uint8_t* Wu, const int8_t* Xq, const float* Xs, float* out_f32, uint16_t* out_f16, int8_t* out_q8, float* out_scale, int N, int K);
template __global__ void glimmer_gemv_tile16_iq3_i8_fused_gu_silu_kernel<true, false, 8, 8>(
    const uint8_t* Wg, const uint8_t* Wu, const int8_t* Xq, const float* Xs, float* out_f32, uint16_t* out_f16, int8_t* out_q8, float* out_scale, int N, int K);
template __global__ void glimmer_gemv_tile16_iq3_i8_fused_gu_silu_kernel<true, false, 16, 8>(
    const uint8_t* Wg, const uint8_t* Wu, const int8_t* Xq, const float* Xs, float* out_f32, uint16_t* out_f16, int8_t* out_q8, float* out_scale, int N, int K);
template __global__ void glimmer_gemv_tile16_iq3_i8_fused_gu_silu_kernel<false, false, 8, 8>(
    const uint8_t* Wg, const uint8_t* Wu, const int8_t* Xq, const float* Xs, float* out_f32, uint16_t* out_f16, int8_t* out_q8, float* out_scale, int N, int K);
template __global__ void glimmer_gemv_tile16_iq3_i8_fused_gu_silu_kernel<false, false, 16, 8>(
    const uint8_t* Wg, const uint8_t* Wu, const int8_t* Xq, const float* Xs, float* out_f32, uint16_t* out_f16, int8_t* out_q8, float* out_scale, int N, int K);
template __global__ void glimmer_gemv_tile16_iq3_i8_fused_gu_silu_kernel<true, true, 32, 8>(
    const uint8_t* Wg, const uint8_t* Wu, const int8_t* Xq, const float* Xs, float* out_f32, uint16_t* out_f16, int8_t* out_q8, float* out_scale, int N, int K);
template __global__ void glimmer_gemv_tile16_iq3_i8_fused_gu_silu_kernel<true, true, 64, 8>(
    const uint8_t* Wg, const uint8_t* Wu, const int8_t* Xq, const float* Xs, float* out_f32, uint16_t* out_f16, int8_t* out_q8, float* out_scale, int N, int K);
template __global__ void glimmer_gemv_tile16_iq3_i8_fused_gu_silu_kernel<true, false, 32, 8>(
    const uint8_t* Wg, const uint8_t* Wu, const int8_t* Xq, const float* Xs, float* out_f32, uint16_t* out_f16, int8_t* out_q8, float* out_scale, int N, int K);
template __global__ void glimmer_gemv_tile16_iq3_i8_fused_gu_silu_kernel<true, false, 64, 8>(
    const uint8_t* Wg, const uint8_t* Wu, const int8_t* Xq, const float* Xs, float* out_f32, uint16_t* out_f16, int8_t* out_q8, float* out_scale, int N, int K);
template __global__ void glimmer_gemv_tile16_iq3_i8_fused_gu_silu_kernel<false, false, 32, 8>(
    const uint8_t* Wg, const uint8_t* Wu, const int8_t* Xq, const float* Xs, float* out_f32, uint16_t* out_f16, int8_t* out_q8, float* out_scale, int N, int K);
template __global__ void glimmer_gemv_tile16_iq3_i8_fused_gu_silu_kernel<false, false, 64, 8>(
    const uint8_t* Wg, const uint8_t* Wu, const int8_t* Xq, const float* Xs, float* out_f32, uint16_t* out_f16, int8_t* out_q8, float* out_scale, int N, int K);
#endif

void launch_gemm_wmma_iq3s_i8(
    const uint8_t* d_w, const int8_t* d_xq8, const float* d_xscale,
    float* d_y_f32, int M, int N, int K, hipStream_t stream) {
  if (M == 1 && glimmer_m1_tile16_gemv_enabled()) {
    dim3 grid((N + 31) / 32, 1);
    glimmer_gemv_tile16_iq3_i8_kernel<false, false><<<grid, 64, 0, stream>>>(
        d_w, nullptr, d_xq8, d_xscale, d_y_f32, nullptr, N, K);
    return;
  }
  dim3 grid((N + 63) / 64, 1);
  glimmer_wmma_iq3s_i8_kernel<<<grid, 128, 0, stream>>>(
      d_w, d_xq8, d_xscale, d_y_f32, M, N, K);
}

void launch_gemm_wmma_iq3s_i8_pair(
    const uint8_t* d_w0, const uint8_t* d_w1,
    const int8_t* d_xq8, const float* d_xscale,
    float* d_y0, float* d_y1, int M, int N, int K, hipStream_t stream) {
  if (M == 1 && glimmer_m1_tile16_gemv_enabled()) {
    const int nb_n = (N + 31) / 32;
    dim3 grid(nb_n * 2, 1);
    glimmer_gemv_tile16_iq3_i8_kernel<false, true><<<grid, 64, 0, stream>>>(
        d_w0, d_w1, d_xq8, d_xscale, d_y0, d_y1, N, K);
    return;
  }
  const int nb_n = (N + 63) / 64;
  dim3 grid(nb_n * 2, 1);
  glimmer_wmma_iq3s_i8_pair_kernel<<<grid, 128, 0, stream>>>(
      d_w0, d_w1, d_xq8, d_xscale, d_y0, d_y1, M, N, K);
}

void launch_gemm_wmma_iq3s_i8_fused_gate_up_silu(
    const uint8_t* d_w_gate, const uint8_t* d_w_up,
    const int8_t* d_xq8, const float* d_xscale,
    float* d_out_f32, uint16_t* d_out_f16,
    int M, int N, int K, hipStream_t stream,
    int8_t* d_out_q8, float* d_out_scale, bool xxs_gate) {
  if (M == 1 && glimmer_m1_tile16_gemv_enabled()) {
    dim3 grid((N + 31) / 32, 1);
    if (xxs_gate) {
      glimmer_gemv_tile16_iq3_i8_fused_gu_silu_kernel<true, false><<<grid, 64, 0, stream>>>(
          d_w_gate, d_w_up, d_xq8, d_xscale, d_out_f32, d_out_f16,
          d_out_q8, d_out_scale, N, K);
    } else {
      glimmer_gemv_tile16_iq3_i8_fused_gu_silu_kernel<false, false><<<grid, 64, 0, stream>>>(
          d_w_gate, d_w_up, d_xq8, d_xscale, d_out_f32, d_out_f16,
          d_out_q8, d_out_scale, N, K);
    }
    return;
  }
  dim3 grid((N + 63) / 64, 1);
  if (xxs_gate) {
    glimmer_wmma_iq3s_i8_fused_gu_silu_kernel<true><<<grid, 128, 0, stream>>>(
        d_w_gate, d_w_up, d_xq8, d_xscale, d_out_f32, d_out_f16,
        d_out_q8, d_out_scale, M, N, K);
    return;
  }
  glimmer_wmma_iq3s_i8_fused_gu_silu_kernel<false><<<grid, 128, 0, stream>>>(
      d_w_gate, d_w_up, d_xq8, d_xscale, d_out_f32, d_out_f16,
      d_out_q8, d_out_scale, M, N, K);
}

// Bit-exact FP32-scaled IQ3_S 8-weight dequant from 4 KiB s_grid_h2[512]:
// Branchless FP16 sign-XOR (0 rounding error on odd integers {1..15}), exact float(db * g),
// and packed v_cvt_pk_f16_f32 -> 100% bit-exact with scalar static_cast<_Float16>(db * float(b)).
__device__ __forceinline__ void dequant_iq3s_8_h2_exact(
    uint2 g1, uint2 g2, uint32_t sg, float db, __half2* __restrict__ out_h2) noexcept {
  const uint32_t m0 = ((sg & 0x01U) << 15) | ((sg & 0x02U) << 30);
  const uint32_t m1 = ((sg & 0x04U) << 13) | ((sg & 0x08U) << 28);
  const uint32_t m2 = ((sg & 0x10U) << 11) | ((sg & 0x20U) << 26);
  const uint32_t m3 = ((sg & 0x40U) <<  9) | ((sg & 0x80U) << 24);
  const uint32_t x0 = g1.x ^ m0;
  const uint32_t x1 = g1.y ^ m1;
  const uint32_t x2 = g2.x ^ m2;
  const uint32_t x3 = g2.y ^ m3;
  const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&x0));
  const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&x1));
  const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&x2));
  const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&x3));
  out_h2[0] = __floats2half2_rn(db * f0.x, db * f0.y);
  out_h2[1] = __floats2half2_rn(db * f1.x, db * f1.y);
  out_h2[2] = __floats2half2_rn(db * f2.x, db * f2.y);
  out_h2[3] = __floats2half2_rn(db * f3.x, db * f3.y);
}

// Wave 25: Bit-exact packed FP16 IQ3_S 16-weight dequant via 4 KiB s_grid_h2[512] + branchless sign-XOR.
__device__ __forceinline__ half16_t dequant_iq3s_16_h2(
    uint32_t qw, uint16_t sgw, uint32_t qh_b, float db, int is_hi,
    const uint2* __restrict__ s_grid_h2) noexcept {
  const uint32_t qh4 = is_hi ? (qh_b >> 4) : qh_b;
  const uint32_t idx0 = (qw & 0xFFu) | ((qh4 & 1u) << 8);
  const uint32_t idx1 = ((qw >> 8) & 0xFFu) | ((qh4 & 2u) << 7);
  const uint32_t idx2 = ((qw >> 16) & 0xFFu) | ((qh4 & 4u) << 6);
  const uint32_t idx3 = ((qw >> 24) & 0xFFu) | ((qh4 & 8u) << 5);
  union {
    half16_t h;
    __half2 h2[8];
  } out;
  dequant_iq3s_8_h2_exact(
      s_grid_h2[idx0], s_grid_h2[idx1], static_cast<uint32_t>(sgw) & 0xFFu, db, &out.h2[0]);
  dequant_iq3s_8_h2_exact(
      s_grid_h2[idx2], s_grid_h2[idx3], (static_cast<uint32_t>(sgw) >> 8) & 0xFFu, db, &out.h2[4]);
  return out.h;
}

// Wave s11p83: IQ3_S Prefill MTILE=4/8 s_X + 4 KiB s_grid_h2[512] packed FP16 dequant (20 KiB LDS, 0 B scratch)
template<int Rows, int Threads = 128>
__global__ void __launch_bounds__(Threads, Threads == 256 ? 1 : 2) gemm_wmma_iq3s_tile16_f16_prefill_kernel(
    const uint8_t* __restrict__ W,
    const uint16_t* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K) {
  // Keep 16 KiB of staged X for either shape. A wider M tile shares
  // each weight fragment twice as far, at the cost of more barriers.
  static_assert(Rows == 64 || Rows == 128);
  constexpr int MT = Rows / 16;
  constexpr int KT = 16384 / (2 * Rows);
  constexpr int Subblocks = KT / 32;
  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int is_hi = lane >> 4;
  const int m_base = static_cast<int>(blockIdx.y) * Rows;
  const int grp = static_cast<int>(blockIdx.x) * (Threads / 32) + wave;
  const int n_row = grp * 16 + lane16;
  const bool grp_valid = (grp * 16 < N);
  const int nb = K >> 8;

  __shared__ __align__(16) uint2 s_grid_h2[512];
  __shared__ __align__(16) _Float16 s_X[Rows][KT];
#pragma unroll
  for (int i = tid; i < 512; i += Threads) s_grid_h2[i] = pack_grid_u32_to_h2(iq3s_grid[i]);

  float8_t acc[MT];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) acc[mt] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  const uint8_t* w_grp = grp_valid ? (W + static_cast<size_t>(grp) * nb * 1760ULL) : nullptr;

  for (int kb = 0; kb < nb; ++kb) {
    const uint8_t* tile = grp_valid ? (w_grp + static_cast<size_t>(kb) * 1760ULL) : nullptr;
    float d = 0.0f;
    uint32_t sc32 = 0u, qh_lo = 0u, qh_hi = 0u;
    const uint32_t* qs_arr = nullptr;
    const uint16_t* sg_arr = nullptr;
    if (grp_valid) {
      d = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(tile)[lane16]));
      sc32 = reinterpret_cast<const uint32_t*>(tile + 32)[lane16];
      const uint32_t* qh_arr = reinterpret_cast<const uint32_t*>(tile + 96);
      qh_lo = qh_arr[lane16];
      qh_hi = qh_arr[16 + lane16];
      qs_arr = reinterpret_cast<const uint32_t*>(tile + 224);
      sg_arr = reinterpret_cast<const uint16_t*>(tile + 1248);
    }

#pragma unroll
    for (int part = 0; part < 256 / KT; ++part) {
      const int k_part_base = kb * 256 + part * KT;
      stage_prefill_x<true, Threads>(s_X, X, tid, m_base, k_part_base, M, K);

      if (grp_valid) {
        uint32_t qw_p[Subblocks];
        uint16_t sg_p[Subblocks];
#pragma unroll
        for (int ib_sub = 0; ib_sub < Subblocks; ++ib_sub) {
          const int ib32 = part * Subblocks + ib_sub;
          qw_p[ib_sub] = qs_arr[ib32 * 32 + lane];
          sg_p[ib_sub] = sg_arr[ib32 * 32 + lane];
        }
#pragma unroll
        for (int ib_sub = 0; ib_sub < Subblocks; ++ib_sub) {
          const int ib32 = part * Subblocks + ib_sub;
          const uint32_t qh_w = ib32 < 4 ? qh_lo : qh_hi;
          const uint32_t qh_b = (qh_w >> ((ib32 % 4) * 8)) & 0xFFu;
          const int sc_nib = static_cast<int>((sc32 >> (ib32 * 4)) & 0xFu);
          const float db = d * static_cast<float>(1 + 2 * sc_nib);
          const half16_t b_own = dequant_iq3s_16_h2(qw_p[ib_sub], sg_p[ib_sub], qh_b, db, is_hi, s_grid_h2);
          const half16_t b_oth = shfl_xor16_half16(b_own);
          const int kc0 = (ib_sub * 32 + (is_hi ? 16 : 0)) >> 3;
          const int kc1 = (ib_sub * 32 + (is_hi ? 0 : 16)) >> 3;
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            const int mr = mt * 16 + lane16;
            const half16_t a0 = load_prefill_x(s_X[mr], mr, kc0);
            acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b_own, acc[mt]);
            const half16_t a1 = load_prefill_x(s_X[mr], mr, kc1);
            acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b_oth, acc[mt]);
          }
        }
      }
      if (part + 1 < 256 / KT || kb + 1 < nb) __syncthreads();
    }
  }

  if (n_row < N) {
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
      for (int vg = 0; vg < 8; ++vg) {
        const int gm = m_base + mt * 16 + vg * 2 + is_hi;
        if (gm < M) {
          const float out_v = acc[mt][vg];
          Y[static_cast<size_t>(gm) * N + n_row] = isfinite(out_v) ? out_v : 0.0f;
        }
      }
    }
  }
}

// Fused IQ3_S Gate + Up + SiLU -> FP16 WMMA Prefill (Rows=64, 18,432 B LDS, 0 B scratch):
// Shares s_X[64][128] once across both Wg and Wu and eliminates 160 MiB/layer of FP32 HBM traffic.
template<int Rows = 64, int Threads = 128>
__global__ void __launch_bounds__(Threads, 1) gemm_wmma_iq3s_fused_gu_silu_pf64_kernel(
    const uint8_t* __restrict__ Wg,
    const uint8_t* __restrict__ Wu,
    const uint16_t* __restrict__ X,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    int M, int N, int K) {
  static_assert(Rows == 64);
  constexpr int MT = Rows / 16;
  constexpr int KT = 16384 / (2 * Rows); // 128
  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int is_hi = lane >> 4;
  const int m_base = static_cast<int>(blockIdx.y) * Rows;
  const int grp = static_cast<int>(blockIdx.x) * (Threads / 32) + wave;
  const int n_row = grp * 16 + lane16;
  const bool grp_valid = (grp * 16 < N);
  const int nb = K >> 8;

  __shared__ __align__(16) uint32_t s_grid[512];
  __shared__ __align__(16) _Float16 s_X[Rows][KT];
#pragma unroll
  for (int i = tid; i < 512; i += Threads) s_grid[i] = iq3s_grid[i];

  float8_t acc_g[MT];
  float8_t acc_u[MT];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    acc_g[mt] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    acc_u[mt] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  }

  const uint8_t* wg_grp = grp_valid ? (Wg + static_cast<size_t>(grp) * nb * 1760ULL) : nullptr;
  const uint8_t* wu_grp = grp_valid ? (Wu + static_cast<size_t>(grp) * nb * 1760ULL) : nullptr;

  for (int kb = 0; kb < nb; ++kb) {
    const uint8_t* tg = grp_valid ? (wg_grp + static_cast<size_t>(kb) * 1760ULL) : nullptr;
    const uint8_t* tu = grp_valid ? (wu_grp + static_cast<size_t>(kb) * 1760ULL) : nullptr;
    float dg = 0.0f, du = 0.0f;
    uint32_t scg = 0u, qhg_lo = 0u, qhg_hi = 0u;
    uint32_t scu = 0u, qhu_lo = 0u, qhu_hi = 0u;
    const uint32_t* qsg_arr = nullptr;
    const uint16_t* sgg_arr = nullptr;
    const uint32_t* qsu_arr = nullptr;
    const uint16_t* sgu_arr = nullptr;
    if (grp_valid) {
      dg = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(tg)[lane16]));
      scg = reinterpret_cast<const uint32_t*>(tg + 32)[lane16];
      const uint32_t* qhg = reinterpret_cast<const uint32_t*>(tg + 96);
      qhg_lo = qhg[lane16]; qhg_hi = qhg[16 + lane16];
      qsg_arr = reinterpret_cast<const uint32_t*>(tg + 224);
      sgg_arr = reinterpret_cast<const uint16_t*>(tg + 1248);

      du = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(tu)[lane16]));
      scu = reinterpret_cast<const uint32_t*>(tu + 32)[lane16];
      const uint32_t* qhu = reinterpret_cast<const uint32_t*>(tu + 96);
      qhu_lo = qhu[lane16]; qhu_hi = qhu[16 + lane16];
      qsu_arr = reinterpret_cast<const uint32_t*>(tu + 224);
      sgu_arr = reinterpret_cast<const uint16_t*>(tu + 1248);
    }

#pragma unroll
    for (int part = 0; part < 256 / KT; ++part) {
      const int k_part_base = kb * 256 + part * KT;
      stage_prefill_x<true, Threads>(s_X, X, tid, m_base, k_part_base, M, K);

      if (grp_valid) {
#pragma unroll
        for (int ib_sub = 0; ib_sub < KT / 32; ++ib_sub) {
          const int ib32 = part * (KT / 32) + ib_sub;
          const int kc0 = (ib_sub * 32 + (is_hi ? 16 : 0)) >> 3;
          const int kc1 = (ib_sub * 32 + (is_hi ? 0 : 16)) >> 3;
          // Gate projection
          {
            const uint32_t qh_w = ib32 < 4 ? qhg_lo : qhg_hi;
            const uint32_t qw = qsg_arr[ib32 * 32 + lane];
            const uint16_t sgw = sgg_arr[ib32 * 32 + lane];
            const uint32_t qh_b = (qh_w >> ((ib32 % 4) * 8)) & 0xFFu;
            const int sc_nib = static_cast<int>((scg >> (ib32 * 4)) & 0xFu);
            const float db = dg * static_cast<float>(1 + 2 * sc_nib);
            union { iq3_i8x16_t v; int8_t b[16]; } bu;
            bu.v = iq3s_i8_decode_fragment(qw, sgw, qh_b, is_hi, s_grid);
            half16_t b_own;
#pragma unroll
            for (int j = 0; j < 16; ++j) b_own[j] = static_cast<_Float16>(db * static_cast<float>(bu.b[j]));
            const half16_t b_oth = shfl_xor16_half16(b_own);
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
              const int mr = mt * 16 + lane16;
              const half16_t a0 = load_prefill_x(s_X[mr], mr, kc0);
              acc_g[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b_own, acc_g[mt]);
              const half16_t a1 = load_prefill_x(s_X[mr], mr, kc1);
              acc_g[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b_oth, acc_g[mt]);
            }
          }
          // Up projection (reuses staged s_X!)
          {
            const uint32_t qh_w = ib32 < 4 ? qhu_lo : qhu_hi;
            const uint32_t qw = qsu_arr[ib32 * 32 + lane];
            const uint16_t sgw = sgu_arr[ib32 * 32 + lane];
            const uint32_t qh_b = (qh_w >> ((ib32 % 4) * 8)) & 0xFFu;
            const int sc_nib = static_cast<int>((scu >> (ib32 * 4)) & 0xFu);
            const float db = du * static_cast<float>(1 + 2 * sc_nib);
            union { iq3_i8x16_t v; int8_t b[16]; } bu;
            bu.v = iq3s_i8_decode_fragment(qw, sgw, qh_b, is_hi, s_grid);
            half16_t b_own;
#pragma unroll
            for (int j = 0; j < 16; ++j) b_own[j] = static_cast<_Float16>(db * static_cast<float>(bu.b[j]));
            const half16_t b_oth = shfl_xor16_half16(b_own);
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
              const int mr = mt * 16 + lane16;
              const half16_t a0 = load_prefill_x(s_X[mr], mr, kc0);
              acc_u[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b_own, acc_u[mt]);
              const half16_t a1 = load_prefill_x(s_X[mr], mr, kc1);
              acc_u[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b_oth, acc_u[mt]);
            }
          }
        }
      }
      if (part + 1 < 256 / KT || kb + 1 < nb) __syncthreads();
    }
  }

  if (n_row < N) {
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
      for (int vg = 0; vg < 8; ++vg) {
        const int gm = m_base + mt * 16 + vg * 2 + is_hi;
        if (gm < M) {
          constexpr float kLog2E = 1.44269504088896340736f;
          const float g = acc_g[mt][vg];
          const float u = acc_u[mt][vg];
          const float sg = (g < -88.0f) ? 0.0f
                         : ((g > 88.0f) ? g : (g / (1.0f + exp2f(-g * kLog2E))));
          const float v = sg * u;
          const float clean = isfinite(v) ? v : 0.0f;
          const size_t idx = static_cast<size_t>(gm) * N + n_row;
          if (out_f32) out_f32[idx] = clean;
          if (out_f16) out_f16[idx] = __half_as_ushort(__float2half(fminf(fmaxf(clean, -65504.0f), 65504.0f)));
        }
      }
    }
  }
}

template __global__ void gemm_wmma_iq3s_fused_gu_silu_pf64_kernel<64, 128>(
    const uint8_t*, const uint8_t*, const uint16_t*, float*, uint16_t*, int, int, int);
template __global__ void gemm_wmma_iq3s_fused_gu_silu_pf64_kernel<64, 256>(
    const uint8_t*, const uint8_t*, const uint16_t*, float*, uint16_t*, int, int, int);

// Wave 25: 128-row Fused IQ3 Gate+Up+SiLU -> FP16 WMMA Prefill (Rows=128, BK=64, 18-20 KiB LDS, 0 B scratch)
// Covers all 52 layers: (XXS,XXS), (IQ3_S,IQ3_S), and mixed (XXS,IQ3_S).
// Reuses each weight tile across 128 rows, halves s_X reads/barriers, eliminates 160 MiB/layer FP32 HBM traffic + silu launch.
template <bool GateXxs, bool UpXxs, int Threads = 128>
__global__ void __launch_bounds__(Threads, 1) gemm_wmma_iq3_fused_gu_silu_pf128_kernel(
    const uint8_t* __restrict__ Wg,
    const uint8_t* __restrict__ Wu,
    const uint16_t* __restrict__ X,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    int M, int N, int K) {
  static_assert(Threads == 128 || Threads == 256);
  constexpr int Rows = 128;
  constexpr int MT = Rows / 16;  // 8
  constexpr int BK = 64;
  constexpr int Subblocks = BK / 32;  // 2
  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int is_hi = lane >> 4;
  uint32_t sw_bx = blockIdx.x;
  uint32_t sw_by = blockIdx.y;
  mall_swizzle_xy<STRATA_MALL_GU_GROUP_X>(sw_bx, sw_by);
  const int m_base = static_cast<int>(sw_by) * Rows;
  const int grp = static_cast<int>(sw_bx) * (Threads / 32) + wave;
  const int n_row = grp * 16 + lane16;
  const bool grp_valid = (grp * 16 < N) && (N > 0);
  const int nb = K >> 8;

  __shared__ __align__(16) _Float16 s_X[Rows][BK];
  __shared__ __align__(16) uint2 s_grid_xxs[(GateXxs || UpXxs) ? 256 : 1];
  __shared__ __align__(16) uint2 s_grid_iq3s_h2[(!GateXxs || !UpXxs) ? 512 : 1];

  if constexpr (GateXxs || UpXxs) {
    stage_xxs_grid<Threads>(s_grid_xxs, tid);
  }
  if constexpr (!GateXxs || !UpXxs) {
#pragma unroll
    for (int i = tid; i < 512; i += Threads) s_grid_iq3s_h2[i] = pack_grid_u32_to_h2(iq3s_grid[i]);
  }

  float8_t acc_g[MT];
  float8_t acc_u[MT];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    acc_g[mt] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    acc_u[mt] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  }

  constexpr size_t kTileBytesG = GateXxs ? 1568ULL : 1760ULL;
  constexpr size_t kTileBytesU = UpXxs ? 1568ULL : 1760ULL;
  const uint8_t* wg_grp = grp_valid ? (Wg + static_cast<size_t>(grp) * nb * kTileBytesG) : nullptr;
  const uint8_t* wu_grp = grp_valid ? (Wu + static_cast<size_t>(grp) * nb * kTileBytesU) : nullptr;

  for (int kb = 0; kb < nb; ++kb) {
    const uint8_t* tg = grp_valid ? (wg_grp + static_cast<size_t>(kb) * kTileBytesG) : nullptr;
    const uint8_t* tu = grp_valid ? (wu_grp + static_cast<size_t>(kb) * kTileBytesU) : nullptr;
    float dg = 0.0f, du = 0.0f;
    uint32_t scg = 0u, qhg_lo = 0u, qhg_hi = 0u;
    uint32_t scu = 0u, qhu_lo = 0u, qhu_hi = 0u;
    if (grp_valid) {
      const float dg_raw = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(tg)[lane16]));
      dg = isfinite(dg_raw) ? dg_raw : 0.0f;
      if constexpr (!GateXxs) {
        scg = reinterpret_cast<const uint32_t*>(tg + 32)[lane16];
        const uint32_t* qhg = reinterpret_cast<const uint32_t*>(tg + 96);
        qhg_lo = qhg[lane16];
        qhg_hi = qhg[16 + lane16];
      }
      const float du_raw = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(tu)[lane16]));
      du = isfinite(du_raw) ? du_raw : 0.0f;
      if constexpr (!UpXxs) {
        scu = reinterpret_cast<const uint32_t*>(tu + 32)[lane16];
        const uint32_t* qhu = reinterpret_cast<const uint32_t*>(tu + 96);
        qhu_lo = qhu[lane16];
        qhu_hi = qhu[16 + lane16];
      }
    }

#pragma unroll 1
    for (int part = 0; part < 256 / BK; ++part) {
      stage_prefill_x<true, Threads>(s_X, X, tid, m_base, kb * 256 + part * BK, M, K);

      if (grp_valid) {
        if constexpr (Threads == 256) {
          uint32_t g0_p[Subblocks], g1_p[Subblocks];
          uint32_t u0_p[Subblocks], u1_p[Subblocks];
#pragma unroll
          for (int s = 0; s < Subblocks; ++s) {
            const int ib32 = part * Subblocks + s;
            if constexpr (GateXxs) {
              g0_p[s] = reinterpret_cast<const uint32_t*>(tg + 32)[ib32 * 16 + lane16];
              g1_p[s] = reinterpret_cast<const uint32_t*>(tg + 544)[ib32 * 32 + lane];
            } else {
              g0_p[s] = reinterpret_cast<const uint32_t*>(tg + 224)[ib32 * 32 + lane];
              g1_p[s] = static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(tg + 1248)[ib32 * 32 + lane]);
            }
            if constexpr (UpXxs) {
              u0_p[s] = reinterpret_cast<const uint32_t*>(tu + 32)[ib32 * 16 + lane16];
              u1_p[s] = reinterpret_cast<const uint32_t*>(tu + 544)[ib32 * 32 + lane];
            } else {
              u0_p[s] = reinterpret_cast<const uint32_t*>(tu + 224)[ib32 * 32 + lane];
              u1_p[s] = static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(tu + 1248)[ib32 * 32 + lane]);
            }
          }
#pragma unroll
          for (int s = 0; s < Subblocks; ++s) {
            const int ib32 = part * Subblocks + s;
            const int kc0 = (s * 32 + (is_hi ? 16 : 0)) >> 3;
            const int kc1 = (s * 32 + (is_hi ? 0 : 16)) >> 3;

            half16_t bg_own;
            if constexpr (GateXxs) {
              const uint32_t auxg = g0_p[s];
              const float dbg = dg * (0.5f + static_cast<float>(auxg >> 28)) * 0.5f;
              bg_own = dequant_iq3xxs_16_h2_u32(g1_p[s], auxg, dbg, is_hi, s_grid_xxs);
            } else {
              const uint32_t qh_w = (ib32 < 4) ? qhg_lo : qhg_hi;
              const uint32_t qh_b = (qh_w >> ((ib32 & 3) * 8)) & 0xFFu;
              const int sc_nib = static_cast<int>((scg >> (ib32 * 4)) & 0xFu);
              const float db = dg * static_cast<float>(1 + 2 * sc_nib);
              bg_own = dequant_iq3s_16_h2(g0_p[s], static_cast<uint16_t>(g1_p[s]), qh_b, db, is_hi, s_grid_iq3s_h2);
            }
            const half16_t bg_oth = shfl_xor16_half16(bg_own);

            half16_t bu_own;
            if constexpr (UpXxs) {
              const uint32_t auxu = u0_p[s];
              const float dbu = du * (0.5f + static_cast<float>(auxu >> 28)) * 0.5f;
              bu_own = dequant_iq3xxs_16_h2_u32(u1_p[s], auxu, dbu, is_hi, s_grid_xxs);
            } else {
              const uint32_t qh_w = (ib32 < 4) ? qhu_lo : qhu_hi;
              const uint32_t qh_b = (qh_w >> ((ib32 & 3) * 8)) & 0xFFu;
              const int sc_nib = static_cast<int>((scu >> (ib32 * 4)) & 0xFu);
              const float db = du * static_cast<float>(1 + 2 * sc_nib);
              bu_own = dequant_iq3s_16_h2(u0_p[s], static_cast<uint16_t>(u1_p[s]), qh_b, db, is_hi, s_grid_iq3s_h2);
            }
            const half16_t bu_oth = shfl_xor16_half16(bu_own);

#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
              const int mr = mt * 16 + lane16;
              const half16_t a0 = load_prefill_x<true>(s_X[mr], mr, kc0);
              acc_g[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bg_own, acc_g[mt]);
              acc_u[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bu_own, acc_u[mt]);
              const half16_t a1 = load_prefill_x<true>(s_X[mr], mr, kc1);
              acc_g[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bg_oth, acc_g[mt]);
              acc_u[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bu_oth, acc_u[mt]);
            }
          }
        } else {
#pragma unroll 1
          for (int s = 0; s < Subblocks; ++s) {
            const int ib32 = part * Subblocks + s;
            const int kc0 = (s * 32 + (is_hi ? 16 : 0)) >> 3;
            const int kc1 = (s * 32 + (is_hi ? 0 : 16)) >> 3;

            half16_t bg_own;
            if constexpr (GateXxs) {
              const uint32_t auxg = reinterpret_cast<const uint32_t*>(tg + 32)[ib32 * 16 + lane16];
              const uint32_t qg_h = reinterpret_cast<const uint32_t*>(tg + 544)[ib32 * 32 + lane];
              const float dbg = dg * (0.5f + static_cast<float>(auxg >> 28)) * 0.5f;
              bg_own = dequant_iq3xxs_16_h2_u32(qg_h, auxg, dbg, is_hi, s_grid_xxs);
            } else {
              const uint32_t qh_w = (ib32 < 4) ? qhg_lo : qhg_hi;
              const uint32_t qw = reinterpret_cast<const uint32_t*>(tg + 224)[ib32 * 32 + lane];
              const uint16_t sgw = reinterpret_cast<const uint16_t*>(tg + 1248)[ib32 * 32 + lane];
              const uint32_t qh_b = (qh_w >> ((ib32 & 3) * 8)) & 0xFFu;
              const int sc_nib = static_cast<int>((scg >> (ib32 * 4)) & 0xFu);
              const float db = dg * static_cast<float>(1 + 2 * sc_nib);
              bg_own = dequant_iq3s_16_h2(qw, sgw, qh_b, db, is_hi, s_grid_iq3s_h2);
            }
            const half16_t bg_oth = shfl_xor16_half16(bg_own);
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
              const int mr = mt * 16 + lane16;
              const half16_t a0 = load_prefill_x<true>(s_X[mr], mr, kc0);
              acc_g[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bg_own, acc_g[mt]);
              const half16_t a1 = load_prefill_x<true>(s_X[mr], mr, kc1);
              acc_g[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bg_oth, acc_g[mt]);
            }

            half16_t bu_own;
            if constexpr (UpXxs) {
              const uint32_t auxu = reinterpret_cast<const uint32_t*>(tu + 32)[ib32 * 16 + lane16];
              const uint32_t qu_h = reinterpret_cast<const uint32_t*>(tu + 544)[ib32 * 32 + lane];
              const float dbu = du * (0.5f + static_cast<float>(auxu >> 28)) * 0.5f;
              bu_own = dequant_iq3xxs_16_h2_u32(qu_h, auxu, dbu, is_hi, s_grid_xxs);
            } else {
              const uint32_t qh_w = (ib32 < 4) ? qhu_lo : qhu_hi;
              const uint32_t qw = reinterpret_cast<const uint32_t*>(tu + 224)[ib32 * 32 + lane];
              const uint16_t sgw = reinterpret_cast<const uint16_t*>(tu + 1248)[ib32 * 32 + lane];
              const uint32_t qh_b = (qh_w >> ((ib32 & 3) * 8)) & 0xFFu;
              const int sc_nib = static_cast<int>((scu >> (ib32 * 4)) & 0xFu);
              const float db = du * static_cast<float>(1 + 2 * sc_nib);
              bu_own = dequant_iq3s_16_h2(qw, sgw, qh_b, db, is_hi, s_grid_iq3s_h2);
            }
            const half16_t bu_oth = shfl_xor16_half16(bu_own);
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
              const int mr = mt * 16 + lane16;
              const half16_t a0 = load_prefill_x<true>(s_X[mr], mr, kc0);
              acc_u[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bu_own, acc_u[mt]);
              const half16_t a1 = load_prefill_x<true>(s_X[mr], mr, kc1);
              acc_u[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bu_oth, acc_u[mt]);
            }
          }
        }
      }
      if (part + 1 < 256 / BK || kb + 1 < nb) __syncthreads();
    }
  }

  if (n_row < N) {
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
      for (int vg = 0; vg < 8; ++vg) {
        const int gm = m_base + mt * 16 + vg * 2 + is_hi;
        if (gm < M) {
          const float g = isfinite(acc_g[mt][vg]) ? acc_g[mt][vg] : 0.0f;
          const float u = isfinite(acc_u[mt][vg]) ? acc_u[mt][vg] : 0.0f;
          const float v = glimmer_silu_mul_exp2(g, u);
          const size_t idx = static_cast<size_t>(gm) * N + n_row;
          if (out_f32) out_f32[idx] = v;
          if (out_f16) out_f16[idx] = __half_as_ushort(__float2half(v));
        }
      }
    }
  }
}

template __global__ void gemm_wmma_iq3_fused_gu_silu_pf128_kernel<true, true, 256>(
    const uint8_t*, const uint8_t*, const uint16_t*, float*, uint16_t*, int, int, int);
template __global__ void gemm_wmma_iq3_fused_gu_silu_pf128_kernel<false, false, 256>(
    const uint8_t*, const uint8_t*, const uint16_t*, float*, uint16_t*, int, int, int);
template __global__ void gemm_wmma_iq3_fused_gu_silu_pf128_kernel<true, false, 256>(
    const uint8_t*, const uint8_t*, const uint16_t*, float*, uint16_t*, int, int, int);

void launch_gemm_wmma_iq3s_tile16_f16(
    const uint8_t* d_w, const uint16_t* d_x_f16,
    float* d_y_f32, int M, int N, int K, hipStream_t stream) {
  const unsigned int gx = static_cast<unsigned int>((N + 63) / 64);
  if (M <= 16) {
    gemm_wmma_iq3s_tile16_f16_kernel<1><<<dim3(gx, 1u), 128, 0, stream>>>(
        d_w, d_x_f16, d_y_f32, M, N, K);
  } else if (M <= 32) {
    gemm_wmma_iq3s_tile16_f16_kernel<2><<<dim3(gx, 1u), 128, 0, stream>>>(
        d_w, d_x_f16, d_y_f32, M, N, K);
  } else {
    const unsigned int gy = static_cast<unsigned int>((M + 63) / 64);
    static const bool wide = read_env_bool("STRATA_GLIMMER_IQ3S_PF128", true);
    // Keep narrow projections and underfilled grids on PF64. For a
    // partial batch use PF128 only on whole tiles and retain the tail path.
    const unsigned int groups = M / 128;
    if (wide && gx >= 64 && gx * groups >= 104) {
      const int rows = groups * 128;
      dispatch_prefill_tile(rows, N, 128, [&](auto size, dim3 tiles) {
        constexpr int threads = size.value;
        gemm_wmma_iq3s_tile16_f16_prefill_kernel<128, threads><<<tiles, threads, 0, stream>>>(
            d_w, d_x_f16, d_y_f32, rows, N, K);
      });
      if (rows < M) {
        launch_gemm_wmma_iq3s_tile16_f16(d_w, d_x_f16 + size_t(rows) * K,
            d_y_f32 + size_t(rows) * N, M - rows, N, K, stream);
      }
      return;
    }
    gemm_wmma_iq3s_tile16_f16_prefill_kernel<64><<<dim3(gx, gy), 128, 0, stream>>>(
        d_w, d_x_f16, d_y_f32, M, N, K);
  }
}

// ============================================================================
// Wave s11p82: Q5_K & Q6_K 16-Row Tile-SOA FP16 WMMA + Q6_K Fused LM-Head Argmax
// (Lean Theorems 205, 206, 207 — 0 B extra VRAM, 100% coalesced uint4 loads)
// ============================================================================

__device__ __forceinline__ half16_t dequant_q6k_16_u4(
    uint4 ql16, uint4 qh16, float ds, int ql_shift, int qh_shift) {
  union { uint4 u; uint8_t b[16]; } lu, hu;
  lu.u = ql16;
  hu.u = qh16;
  half16_t out;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    const int q6 = static_cast<int>(((lu.b[i] >> ql_shift) & 0x0FU) |
                                    (((hu.b[i] >> qh_shift) & 0x03U) << 4)) - 32;
    out[i] = static_cast<_Float16>(ds * static_cast<float>(q6));
  }
  return out;
}

// PF128 has runtime plane shifts. Unpack four codes per shift here, but
// keep the scalar form for unrolled groups where the shifts fold away.
__device__ __forceinline__ half16_t dequant_q6k_pf128_u4(
    uint4 ql16, uint4 qh16, float ds, int ql_shift, int qh_shift) {
  const uint32_t lo[4] = {ql16.x, ql16.y, ql16.z, ql16.w};
  const uint32_t hi[4] = {qh16.x, qh16.y, qh16.z, qh16.w};
  half16_t out;
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    uint32_t codes = strata::glimmer::unpack_q6k_bytes(lo[w], hi[w], ql_shift, qh_shift);
    asm("" : "+v"(codes));
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const auto q = static_cast<int8_t>(codes >> (8 * j));
      out[4 * w + j] = static_cast<_Float16>(ds * static_cast<float>(q));
    }
  }
  return out;
}

template <int MTILE = 1>
__global__ void __launch_bounds__(128) gemm_wmma_q5k_tile16_f16_kernel(
    const uint8_t* __restrict__ W,
    const uint16_t* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K) {
  // Fixed low-K then high-K order on both half-waves. A verified token
  // can move between even and odd rows when a draft branches or is rejected.
  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int is_hi = lane >> 4;
  const int m_base = static_cast<int>(blockIdx.y) * (16 * MTILE);
  const int grp = static_cast<int>(blockIdx.x) * 4 + wave;
  const int n_row = grp * 16 + lane16;
  const bool grp_valid = (grp * 16 < N);
  const int nb = K >> 8;
  const int sk = static_cast<int>(blockIdx.z);
  const int sk_n = static_cast<int>(gridDim.z);
  const int kb_beg = (sk_n > 1) ? ((nb * sk) / sk_n) : 0;
  const int kb_end = (sk_n > 1) ? ((nb * (sk + 1)) / sk_n) : nb;
  const int kb_cnt = kb_end - kb_beg;

  constexpr bool kStageX = true;
  constexpr bool kNtStagger = (MTILE == 1);
  __shared__ __align__(16) _Float16 s_X[16 * MTILE][256];

  float8_t acc[MTILE];
#pragma unroll
  for (int mt = 0; mt < MTILE; ++mt) {
    acc[mt] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  }

  const uint8_t* w_grp = grp_valid ? (W + static_cast<size_t>(grp) * nb * 2816ULL) : nullptr;
  const int kb_phase = (kNtStagger && kb_cnt > 0) ? ((static_cast<int>(blockIdx.x) * 7) % kb_cnt) : 0;

  for (int kb_step = 0; kb_step < kb_cnt; ++kb_step) {
    const int kb_rel = kNtStagger ? ((kb_step + kb_phase < kb_cnt) ? (kb_step + kb_phase) : (kb_step + kb_phase - kb_cnt)) : kb_step;
    const int kb = kb_beg + kb_rel;
    const int k_base = kb * 256;
    if constexpr (kStageX) {
      for (int i = tid; i < 16 * MTILE * 32; i += 128) {
        const int mr = i >> 5;
        const int c8_idx = i & 31;
        const int sw_c8 = (c8_idx ^ (mr & 7)) << 3;
        const int gm = m_base + mr;
        uint4 v = {0u, 0u, 0u, 0u};
        if (gm < M) {
          v = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(gm) * K + k_base + c8_idx * 8);
        }
        *reinterpret_cast<uint4*>(&s_X[mr][sw_c8]) = v;
      }
      __syncthreads();
    }

    if (grp_valid) {
      const uint8_t* tile = w_grp + static_cast<size_t>(kb) * 2816ULL;
      const uint32_t dm_u32 = q4k_ld_u32<kNtStagger>(reinterpret_cast<const uint32_t*>(tile) + lane16);
      const __half2 dm_h2 = *reinterpret_cast<const __half2*>(&dm_u32);
      const float d_raw = __half2float(__low2half(dm_h2));
      const float dmin_raw = __half2float(__high2half(dm_h2));
      const float d = isfinite(d_raw) ? d_raw : 0.0f;
      const float dmin = isfinite(dmin_raw) ? dmin_raw : 0.0f;

      const uint32_t* sc_arr = reinterpret_cast<const uint32_t*>(tile + 64);
      uint32_t sc_u32[3] = {
          q4k_ld_u32<kNtStagger>(sc_arr + lane16),
          q4k_ld_u32<kNtStagger>(sc_arr + 16 + lane16),
          q4k_ld_u32<kNtStagger>(sc_arr + 32 + lane16)};
      const uint8_t* sc_ptr = reinterpret_cast<const uint8_t*>(sc_u32);

      const uint4 qh_u4 = q4k_ld_u4<kNtStagger>(reinterpret_cast<const uint4*>(tile + 256) + lane);
      const uint4* qs_arr = reinterpret_cast<const uint4*>(tile + 768);
      uint4 q16_cur = q4k_ld_u4<kNtStagger>(qs_arr + lane);

#pragma unroll
      for (int j64 = 0; j64 < 4; ++j64) {
        const uint4 q16 = q16_cur;
        if (j64 + 1 < 4) {
          q16_cur = q4k_ld_u4<kNtStagger>(qs_arr + (j64 + 1) * 32 + lane);
        }
        uint8_t sc0, m0, sc1, m1;
        get_scale_min_k4(2 * j64, sc_ptr, sc0, m0);
        get_scale_min_k4(2 * j64 + 1, sc_ptr, sc1, m1);

        {
          const half16_t b_own = dequant_affine_16<true>(
              q16, qh_u4, d * sc0, dmin * m0, 2 * j64);
          const half16_t b_oth = shfl_xor16_half16(b_own);
          if constexpr (kStageX) {
            const int kc0 = (j64 * 64) >> 3;
            const int kc1 = (j64 * 64 + 16) >> 3;
#pragma unroll
            for (int mt = 0; mt < MTILE; ++mt) {
              const int mr = mt * 16 + lane16;
              union { half16_t h; uint4 u[2]; } a0, a1;
              a0.u[0] = *reinterpret_cast<const uint4*>(&s_X[mr][(kc0 ^ (mr & 7)) << 3]);
              a0.u[1] = *reinterpret_cast<const uint4*>(&s_X[mr][((kc0 + 1) ^ (mr & 7)) << 3]);
              acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0.h, is_hi ? b_oth : b_own, acc[mt]);
              a1.u[0] = *reinterpret_cast<const uint4*>(&s_X[mr][(kc1 ^ (mr & 7)) << 3]);
              a1.u[1] = *reinterpret_cast<const uint4*>(&s_X[mr][((kc1 + 1) ^ (mr & 7)) << 3]);
              acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1.h, is_hi ? b_own : b_oth, acc[mt]);
            }
          } else {
            const int k_sub = k_base + j64 * 64;
            const half16_t a0 = load_a_frag_global(X, lane16, M, K, k_sub);
            const half16_t a1 = load_a_frag_global(X, lane16, M, K, k_sub + 16);
            acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, is_hi ? b_oth : b_own, acc[0]);
            acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, is_hi ? b_own : b_oth, acc[0]);
          }
        }
        {
          const half16_t b_own = dequant_affine_16<true>(
              q16, qh_u4, d * sc1, dmin * m1, 2 * j64 + 1);
          const half16_t b_oth = shfl_xor16_half16(b_own);
          if constexpr (kStageX) {
            const int kc0 = (j64 * 64 + 32) >> 3;
            const int kc1 = (j64 * 64 + 32 + 16) >> 3;
#pragma unroll
            for (int mt = 0; mt < MTILE; ++mt) {
              const int mr = mt * 16 + lane16;
              union { half16_t h; uint4 u[2]; } a0, a1;
              a0.u[0] = *reinterpret_cast<const uint4*>(&s_X[mr][(kc0 ^ (mr & 7)) << 3]);
              a0.u[1] = *reinterpret_cast<const uint4*>(&s_X[mr][((kc0 + 1) ^ (mr & 7)) << 3]);
              acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0.h, is_hi ? b_oth : b_own, acc[mt]);
              a1.u[0] = *reinterpret_cast<const uint4*>(&s_X[mr][(kc1 ^ (mr & 7)) << 3]);
              a1.u[1] = *reinterpret_cast<const uint4*>(&s_X[mr][((kc1 + 1) ^ (mr & 7)) << 3]);
              acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1.h, is_hi ? b_own : b_oth, acc[mt]);
            }
          } else {
            const int k_sub = k_base + j64 * 64 + 32;
            const half16_t a0 = load_a_frag_global(X, lane16, M, K, k_sub);
            const half16_t a1 = load_a_frag_global(X, lane16, M, K, k_sub + 16);
            acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, is_hi ? b_oth : b_own, acc[0]);
            acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, is_hi ? b_own : b_oth, acc[0]);
          }
        }
      }
    }
    if constexpr (kStageX) {
      if (kb_step + 1 < kb_cnt) __syncthreads();
    }
  }

  if (n_row < N) {
#pragma unroll
    for (int mt = 0; mt < MTILE; ++mt) {
#pragma unroll
      for (int vg = 0; vg < 8; ++vg) {
        const int gm = m_base + mt * 16 + vg * 2 + is_hi;
        if (gm < M) {
          const float out_v = acc[mt][vg];
          Y[(static_cast<size_t>(sk) * static_cast<size_t>(M) + static_cast<size_t>(gm)) * N + n_row] = isfinite(out_v) ? out_v : 0.0f;
        }
      }
    }
  }
}

// Q4_K/Q5_K/Q6_K PF128: both block sizes use BK=64 and 16 KiB LDS.
// Limit scheduling to two row tiles at a time so eight sets of LDS
// fragments do not overlap in registers. These are compiler fences only.
template <int Threads = 128>
__global__ void __launch_bounds__(Threads, Threads == 256 ? 1 : 2) gemm_wmma_q4k_tile16_pf128_kernel(
    const uint8_t* __restrict__ W,
    const uint16_t* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K) {
  static_assert(Threads == 128 || Threads == 256);
  constexpr int Rows = 128;
  constexpr int MT = Rows / 16;  // 8
  constexpr int BK = 64;
  constexpr int JPerPart = 1;
  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int is_hi = lane >> 4;
  uint32_t sw_bx = blockIdx.x;
  uint32_t sw_by = blockIdx.y;
  mall_swizzle_xy<STRATA_MALL_DOWN_GROUP_X>(sw_bx, sw_by);
  const int m_base = static_cast<int>(sw_by) * Rows;
  const int grp = static_cast<int>(sw_bx) * (Threads / 32) + wave;
  const int n_row = grp * 16 + lane16;
  const bool grp_valid = (grp * 16 < N);
  const int nb = K >> 8;

  __shared__ __align__(16) _Float16 s_X[Rows][BK];

  float8_t acc[MT];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) acc[mt] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  const uint8_t* w_grp = grp_valid ? (W + static_cast<size_t>(grp) * nb * 2304ULL) : nullptr;

  for (int kb = 0; kb < nb; ++kb) {
    const uint8_t* tile = grp_valid ? (w_grp + static_cast<size_t>(kb) * 2304ULL) : nullptr;
    float d = 0.0f, dmin = 0.0f;
    strata::gfx1101::cvt::QkScaleMinWords meta{};
    const uint4* qs_arr = nullptr;
    if (grp_valid) {
      const uint32_t dm_u32 = reinterpret_cast<const uint32_t*>(tile)[lane16];
      const __half2 dm_h2 = *reinterpret_cast<const __half2*>(&dm_u32);
      const float d_raw = __half2float(__low2half(dm_h2));
      const float dmin_raw = __half2float(__high2half(dm_h2));
      d = isfinite(d_raw) ? d_raw : 0.0f;
      dmin = isfinite(dmin_raw) ? dmin_raw : 0.0f;
      const uint32_t* sc_arr = reinterpret_cast<const uint32_t*>(tile + 64);
      meta = strata::gfx1101::cvt::qk_unpack_scale_min_words(
          sc_arr[lane16], sc_arr[16 + lane16], sc_arr[32 + lane16]);
      qs_arr = reinterpret_cast<const uint4*>(tile + 256);
    }

#pragma unroll 1
    for (int part = 0; part < 256 / BK; ++part) {
      stage_prefill_x<true, Threads>(s_X, X, tid, m_base, kb * 256 + part * BK, M, K);
      if (grp_valid) {
#pragma unroll 1
        for (int js = 0; js < JPerPart; ++js) {
          const int j64 = part * JPerPart + js;
          const int k_col = js * 8;
          const uint4 q16 = qs_arr[j64 * 32 + lane];
          const uint32_t sc_w = (j64 < 2) ? meta.sc_lo : meta.sc_hi;
          const uint32_t m_w  = (j64 < 2) ? meta.m_lo  : meta.m_hi;
          const int sh = (j64 & 1) * 16;
          const uint8_t sc0 = static_cast<uint8_t>((sc_w >> sh) & 0xFFu);
          const uint8_t sc1 = static_cast<uint8_t>((sc_w >> (sh + 8)) & 0xFFu);
          const uint8_t m0  = static_cast<uint8_t>((m_w >> sh) & 0xFFu);
          const uint8_t m1  = static_cast<uint8_t>((m_w >> (sh + 8)) & 0xFFu);
          {
            const half16_t b_own = dequant_q4k_16_u4(q16, d * sc0, dmin * m0, 0);
            const half16_t b_oth = shfl_xor16_half16(b_own);
            const half16_t b0 = is_hi ? b_oth : b_own;
            const half16_t b1 = is_hi ? b_own : b_oth;
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
              const int mr = mt * 16 + lane16;
              const half16_t a0 = load_prefill_x<true>(s_X[mr], mr, k_col + 0);
              acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, acc[mt]);
              const half16_t a1 = load_prefill_x<true>(s_X[mr], mr, k_col + 2);
              acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, acc[mt]);
              if ((mt & 1) == 1) __builtin_amdgcn_sched_barrier(0);
            }
          }
          {
            const half16_t b_own = dequant_q4k_16_u4(q16, d * sc1, dmin * m1, 1);
            const half16_t b_oth = shfl_xor16_half16(b_own);
            const half16_t b0 = is_hi ? b_oth : b_own;
            const half16_t b1 = is_hi ? b_own : b_oth;
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
              const int mr = mt * 16 + lane16;
              const half16_t a0 = load_prefill_x<true>(s_X[mr], mr, k_col + 4);
              acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, acc[mt]);
              const half16_t a1 = load_prefill_x<true>(s_X[mr], mr, k_col + 6);
              acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, acc[mt]);
              if ((mt & 1) == 1) __builtin_amdgcn_sched_barrier(0);
            }
          }
        }
      }
      if (part + 1 < 256 / BK || kb + 1 < nb) __syncthreads();
    }
  }

  if (n_row < N) {
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
      for (int vg = 0; vg < 8; ++vg) {
        const int gm = m_base + mt * 16 + vg * 2 + is_hi;
        if (gm < M) {
          const float out_v = acc[mt][vg];
          Y[static_cast<size_t>(gm) * N + n_row] = isfinite(out_v) ? out_v : 0.0f;
        }
      }
    }
  }
}

template <int Threads = 128>
__global__ void __launch_bounds__(Threads, Threads == 256 ? 1 : 2) gemm_wmma_q5k_tile16_pf128_kernel(
    const uint8_t* __restrict__ W,
    const uint16_t* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K) {
  static_assert(Threads == 128 || Threads == 256);
  constexpr int Rows = 128;
  constexpr int MT = Rows / 16;  // 8
  constexpr int BK = 64;
  constexpr int JPerPart = 1;
  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int is_hi = lane >> 4;
  uint32_t sw_bx = blockIdx.x;
  uint32_t sw_by = blockIdx.y;
  mall_swizzle_xy<STRATA_MALL_DOWN_GROUP_X>(sw_bx, sw_by);
  const int m_base = static_cast<int>(sw_by) * Rows;
  const int grp = static_cast<int>(sw_bx) * (Threads / 32) + wave;
  const int n_row = grp * 16 + lane16;
  const bool grp_valid = (grp * 16 < N);
  const int nb = K >> 8;

  __shared__ __align__(16) _Float16 s_X[Rows][BK];

  float8_t acc[MT];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) acc[mt] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  const uint8_t* w_grp = grp_valid ? (W + static_cast<size_t>(grp) * nb * 2816ULL) : nullptr;

  for (int kb = 0; kb < nb; ++kb) {
    const uint8_t* tile = grp_valid ? (w_grp + static_cast<size_t>(kb) * 2816ULL) : nullptr;
    float d = 0.0f, dmin = 0.0f;
    strata::gfx1101::cvt::QkScaleMinWords meta{};
    uint4 qh_u4 = {0u, 0u, 0u, 0u};
    const uint4* qs_arr = nullptr;
    if (grp_valid) {
      const uint32_t dm_u32 = reinterpret_cast<const uint32_t*>(tile)[lane16];
      const __half2 dm_h2 = *reinterpret_cast<const __half2*>(&dm_u32);
      const float d_raw = __half2float(__low2half(dm_h2));
      const float dmin_raw = __half2float(__high2half(dm_h2));
      d = isfinite(d_raw) ? d_raw : 0.0f;
      dmin = isfinite(dmin_raw) ? dmin_raw : 0.0f;
      const uint32_t* sc_arr = reinterpret_cast<const uint32_t*>(tile + 64);
      meta = strata::gfx1101::cvt::qk_unpack_scale_min_words(
          sc_arr[lane16], sc_arr[16 + lane16], sc_arr[32 + lane16]);
      qh_u4 = reinterpret_cast<const uint4*>(tile + 256)[lane];
      qs_arr = reinterpret_cast<const uint4*>(tile + 768);
    }

#pragma unroll 1
    for (int part = 0; part < 256 / BK; ++part) {
      stage_prefill_x<true, Threads>(s_X, X, tid, m_base, kb * 256 + part * BK, M, K);
      if (grp_valid) {
#pragma unroll 1
        for (int js = 0; js < JPerPart; ++js) {
          const int j64 = part * JPerPart + js;
          const int k_col = js * 8;
          const uint4 q16 = qs_arr[j64 * 32 + lane];
          const uint32_t sc_w = (j64 < 2) ? meta.sc_lo : meta.sc_hi;
          const uint32_t m_w  = (j64 < 2) ? meta.m_lo  : meta.m_hi;
          const int sh = (j64 & 1) * 16;
          const uint8_t sc0 = static_cast<uint8_t>((sc_w >> sh) & 0xFFu);
          const uint8_t sc1 = static_cast<uint8_t>((sc_w >> (sh + 8)) & 0xFFu);
          const uint8_t m0  = static_cast<uint8_t>((m_w >> sh) & 0xFFu);
          const uint8_t m1  = static_cast<uint8_t>((m_w >> (sh + 8)) & 0xFFu);
          {
            const half16_t b_own = dequant_affine_16<true>(
                q16, qh_u4, d * sc0, dmin * m0, 2 * j64);
            const half16_t b_oth = shfl_xor16_half16(b_own);
            const half16_t b0 = is_hi ? b_oth : b_own;
            const half16_t b1 = is_hi ? b_own : b_oth;
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
              const int mr = mt * 16 + lane16;
              const half16_t a0 = load_prefill_x<true>(s_X[mr], mr, k_col + 0);
              acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, acc[mt]);
              const half16_t a1 = load_prefill_x<true>(s_X[mr], mr, k_col + 2);
              acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, acc[mt]);
              if ((mt & 1) == 1) __builtin_amdgcn_sched_barrier(0);
            }
          }
          {
            const half16_t b_own = dequant_affine_16<true>(
                q16, qh_u4, d * sc1, dmin * m1, 2 * j64 + 1);
            const half16_t b_oth = shfl_xor16_half16(b_own);
            const half16_t b0 = is_hi ? b_oth : b_own;
            const half16_t b1 = is_hi ? b_own : b_oth;
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
              const int mr = mt * 16 + lane16;
              const half16_t a0 = load_prefill_x<true>(s_X[mr], mr, k_col + 4);
              acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, acc[mt]);
              const half16_t a1 = load_prefill_x<true>(s_X[mr], mr, k_col + 6);
              acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, acc[mt]);
              if ((mt & 1) == 1) __builtin_amdgcn_sched_barrier(0);
            }
          }
        }
      }
      if (part + 1 < 256 / BK || kb + 1 < nb) __syncthreads();
    }
  }

  if (n_row < N) {
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
      for (int vg = 0; vg < 8; ++vg) {
        const int gm = m_base + mt * 16 + vg * 2 + is_hi;
        if (gm < M) {
          const float out_v = acc[mt][vg];
          Y[static_cast<size_t>(gm) * N + n_row] = isfinite(out_v) ? out_v : 0.0f;
        }
      }
    }
  }
}

template __global__ void gemm_wmma_q4k_tile16_pf128_kernel<128>(
    const uint8_t*, const uint16_t*, float*, int, int, int);
template __global__ void gemm_wmma_q4k_tile16_pf128_kernel<256>(
    const uint8_t*, const uint16_t*, float*, int, int, int);
template __global__ void gemm_wmma_q5k_tile16_pf128_kernel<128>(
    const uint8_t*, const uint16_t*, float*, int, int, int);
template __global__ void gemm_wmma_q5k_tile16_pf128_kernel<256>(
    const uint8_t*, const uint16_t*, float*, int, int, int);

// Wave 27 (2-GPU Q4_K_M Prefill): 128-row PF128 Q6_K Tile-16-SOA WMMA
// 16,384 B LDS (s_X[128][64] <= 32 KiB), 0 B scratch, 4x weight HBM reuse vs MTILE=2,
// loads qh/ql0/ql1 once per n128 and reuses them across both BK=64 sub-tiles.
template <int Threads = 128>
__global__ void __launch_bounds__(Threads, Threads == 256 ? 1 : 2) gemm_wmma_q6k_tile16_pf128_kernel(
    const uint8_t* __restrict__ W,
    const uint16_t* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K) {
  static_assert(Threads == 128 || Threads == 256);
  constexpr int Rows = 128;
  constexpr int MT = Rows / 16;  // 8
  constexpr int BK = 64;
  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int is_hi = lane >> 4;
  uint32_t sw_bx = blockIdx.x;
  uint32_t sw_by = blockIdx.y;
  mall_swizzle_xy<STRATA_MALL_DOWN_GROUP_X>(sw_bx, sw_by);
  const int m_base = static_cast<int>(sw_by) * Rows;
  const int grp = static_cast<int>(sw_bx) * (Threads / 32) + wave;
  const int n_row = grp * 16 + lane16;
  const bool grp_valid = (grp * 16 < N);
  const int nb = K >> 8;

  __shared__ __align__(16) _Float16 s_X[Rows][BK];

  float8_t acc[MT];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) acc[mt] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  const uint8_t* w_grp = grp_valid ? (W + static_cast<size_t>(grp) * nb * 3360ULL) : nullptr;

  for (int kb = 0; kb < nb; ++kb) {
    const uint8_t* tile = grp_valid ? (w_grp + static_cast<size_t>(kb) * 3360ULL) : nullptr;
    float d = 0.0f;
    uint4 scu = {0u, 0u, 0u, 0u};
    const uint4* qh_arr = nullptr;
    const uint4* ql_arr = nullptr;
    if (grp_valid) {
      const float d_raw = __half2float(__ushort_as_half(
          reinterpret_cast<const uint16_t*>(tile)[lane16]));
      d = isfinite(d_raw) ? d_raw : 0.0f;
      scu = reinterpret_cast<const uint4*>(tile + 32)[lane16];
      qh_arr = reinterpret_cast<const uint4*>(tile + 288);
      ql_arr = reinterpret_cast<const uint4*>(tile + 1312);
    }

#pragma unroll 1
    for (int n128 = 0; n128 < 2; ++n128) {
      uint4 qh_u4 = {0u, 0u, 0u, 0u};
      uint4 ql0_u4 = {0u, 0u, 0u, 0u};
      uint4 ql1_u4 = {0u, 0u, 0u, 0u};
      if (grp_valid) {
        qh_u4 = qh_arr[n128 * 32 + lane];
        ql0_u4 = ql_arr[(n128 * 2 + 0) * 32 + lane];
        ql1_u4 = ql_arr[(n128 * 2 + 1) * 32 + lane];
      }
#pragma unroll 1
      for (int sub64 = 0; sub64 < 2; ++sub64) {
        const int part = n128 * 2 + sub64;
        stage_prefill_x<true, Threads>(s_X, X, tid, m_base, kb * 256 + part * BK, M, K);
        if (grp_valid) {
          const int ql_shift = sub64 ? 4 : 0;
          const uint32_t sc_w = (n128 == 0) ? (sub64 ? scu.y : scu.x)
                                            : (sub64 ? scu.w : scu.z);
          {
            const int qh_shift = sub64 ? 4 : 0;
            const int8_t sc_b = static_cast<int8_t>((sc_w >> (is_hi * 8)) & 0xFFu);
            const half16_t b_own = dequant_q6k_pf128_u4(
                ql0_u4, qh_u4, d * static_cast<float>(sc_b), ql_shift, qh_shift);
            const half16_t b_oth = shfl_xor16_half16(b_own);
            const half16_t b0 = is_hi ? b_oth : b_own;
            const half16_t b1 = is_hi ? b_own : b_oth;
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
              const int mr = mt * 16 + lane16;
              const half16_t a0 = load_prefill_x<true>(s_X[mr], mr, 0);
              acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, acc[mt]);
              const half16_t a1 = load_prefill_x<true>(s_X[mr], mr, 2);
              acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, acc[mt]);
              if ((mt & 1) == 1) __builtin_amdgcn_sched_barrier(0);
            }
          }
          {
            const int qh_shift = sub64 ? 6 : 2;
            const int8_t sc_b = static_cast<int8_t>((sc_w >> (16 + is_hi * 8)) & 0xFFu);
            const half16_t b_own = dequant_q6k_pf128_u4(
                ql1_u4, qh_u4, d * static_cast<float>(sc_b), ql_shift, qh_shift);
            const half16_t b_oth = shfl_xor16_half16(b_own);
            const half16_t b0 = is_hi ? b_oth : b_own;
            const half16_t b1 = is_hi ? b_own : b_oth;
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
              const int mr = mt * 16 + lane16;
              const half16_t a0 = load_prefill_x<true>(s_X[mr], mr, 4);
              acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, acc[mt]);
              const half16_t a1 = load_prefill_x<true>(s_X[mr], mr, 6);
              acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, acc[mt]);
              if ((mt & 1) == 1) __builtin_amdgcn_sched_barrier(0);
            }
          }
        }
        if (part + 1 < 4 || kb + 1 < nb) __syncthreads();
      }
    }
  }

  if (n_row < N) {
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
      for (int vg = 0; vg < 8; ++vg) {
        const int gm = m_base + mt * 16 + vg * 2 + is_hi;
        if (gm < M) {
          const float out_v = acc[mt][vg];
          Y[static_cast<size_t>(gm) * N + n_row] = isfinite(out_v) ? out_v : 0.0f;
        }
      }
    }
  }
}

template __global__ void gemm_wmma_q6k_tile16_pf128_kernel<128>(
    const uint8_t*, const uint16_t*, float*, int, int, int);
template __global__ void gemm_wmma_q6k_tile16_pf128_kernel<256>(
    const uint8_t*, const uint16_t*, float*, int, int, int);

// Wave 26 (2-GPU Q4_K_M Prefill): 128-row PF128 Fused Q4_K/Q5_K Gate + Up + SiLU WMMA
// 16,384 B LDS (s_X[128][64] only, zero grid LUTs), single X staging shared by Gate and Up,
// eliminates d_ffn_gate/d_ffn_up FP32 HBM round-trips and separate silu_mul launch.
// Separate the two weight decodes, then schedule four row tiles per
// group. The shared X fragment feeds both accumulators in this variant.
template <bool GateQ5, bool UpQ5, int Threads = 256>
__global__ void __launch_bounds__(Threads, 1) gemm_wmma_qk_fused_gu_silu_pf128_kernel(
    const uint8_t* __restrict__ Wg,
    const uint8_t* __restrict__ Wu,
    const uint16_t* __restrict__ X,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    int M, int N, int K) {
  static_assert(Threads == 128 || Threads == 256);
  constexpr int Rows = 128;
  constexpr int MT = Rows / 16;  // 8
  constexpr int BK = 64;
  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int is_hi = lane >> 4;
  uint32_t sw_bx = blockIdx.x;
  uint32_t sw_by = blockIdx.y;
  mall_swizzle_xy<STRATA_MALL_GU_GROUP_X>(sw_bx, sw_by);
  const int m_base = static_cast<int>(sw_by) * Rows;
  const int grp = static_cast<int>(sw_bx) * (Threads / 32) + wave;
  const int n_row = grp * 16 + lane16;
  const bool grp_valid = (grp * 16 < N) && (N > 0);
  const int nb = K >> 8;

  __shared__ __align__(16) _Float16 s_X[Rows][BK];

  float8_t acc_g[MT];
  float8_t acc_u[MT];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    acc_g[mt] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    acc_u[mt] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  }

  constexpr size_t kTileBytesG = GateQ5 ? 2816ULL : 2304ULL;
  constexpr size_t kTileBytesU = UpQ5   ? 2816ULL : 2304ULL;
  const uint8_t* wg_grp = grp_valid ? (Wg + static_cast<size_t>(grp) * nb * kTileBytesG) : nullptr;
  const uint8_t* wu_grp = grp_valid ? (Wu + static_cast<size_t>(grp) * nb * kTileBytesU) : nullptr;

  for (int kb = 0; kb < nb; ++kb) {
    const uint8_t* tg = grp_valid ? (wg_grp + static_cast<size_t>(kb) * kTileBytesG) : nullptr;
    const uint8_t* tu = grp_valid ? (wu_grp + static_cast<size_t>(kb) * kTileBytesU) : nullptr;
    float dg = 0.0f, dming = 0.0f, du = 0.0f, dminu = 0.0f;
    strata::gfx1101::cvt::QkScaleMinWords gate_meta{};
    strata::gfx1101::cvt::QkScaleMinWords up_meta{};
    uint4 qhg_u4 = {0u, 0u, 0u, 0u};
    uint4 qhu_u4 = {0u, 0u, 0u, 0u};
    const uint4* qsg_arr = nullptr;
    const uint4* qsu_arr = nullptr;

    if (grp_valid) {
      {
        const uint32_t dm_u32 = reinterpret_cast<const uint32_t*>(tg)[lane16];
        const __half2 dm_h2 = *reinterpret_cast<const __half2*>(&dm_u32);
        const float d_raw = __half2float(__low2half(dm_h2));
        const float dmin_raw = __half2float(__high2half(dm_h2));
        dg = isfinite(d_raw) ? d_raw : 0.0f;
        dming = isfinite(dmin_raw) ? dmin_raw : 0.0f;
        const uint32_t* sc_arr = reinterpret_cast<const uint32_t*>(tg + 64);
        gate_meta = strata::gfx1101::cvt::qk_unpack_scale_min_words(
            sc_arr[lane16], sc_arr[16 + lane16], sc_arr[32 + lane16]);
        if constexpr (GateQ5) {
          qhg_u4 = reinterpret_cast<const uint4*>(tg + 256)[lane];
          qsg_arr = reinterpret_cast<const uint4*>(tg + 768);
        } else {
          qsg_arr = reinterpret_cast<const uint4*>(tg + 256);
        }
      }
      {
        const uint32_t dm_u32 = reinterpret_cast<const uint32_t*>(tu)[lane16];
        const __half2 dm_h2 = *reinterpret_cast<const __half2*>(&dm_u32);
        const float d_raw = __half2float(__low2half(dm_h2));
        const float dmin_raw = __half2float(__high2half(dm_h2));
        du = isfinite(d_raw) ? d_raw : 0.0f;
        dminu = isfinite(dmin_raw) ? dmin_raw : 0.0f;
        const uint32_t* sc_arr = reinterpret_cast<const uint32_t*>(tu + 64);
        up_meta = strata::gfx1101::cvt::qk_unpack_scale_min_words(
            sc_arr[lane16], sc_arr[16 + lane16], sc_arr[32 + lane16]);
        if constexpr (UpQ5) {
          qhu_u4 = reinterpret_cast<const uint4*>(tu + 256)[lane];
          qsu_arr = reinterpret_cast<const uint4*>(tu + 768);
        } else {
          qsu_arr = reinterpret_cast<const uint4*>(tu + 256);
        }
      }
    }

#pragma unroll 1
    for (int part = 0; part < 256 / BK; ++part) {
      stage_prefill_x<true, Threads>(s_X, X, tid, m_base, kb * 256 + part * BK, M, K);
      if (grp_valid) {
        const int j64 = part;
        const uint4 qg16 = qsg_arr[j64 * 32 + lane];
        const uint4 qu16 = qsu_arr[j64 * 32 + lane];
        const uint32_t scg_w = (j64 < 2) ? gate_meta.sc_lo : gate_meta.sc_hi;
        const uint32_t mg_w  = (j64 < 2) ? gate_meta.m_lo  : gate_meta.m_hi;
        const uint32_t scu_w = (j64 < 2) ? up_meta.sc_lo : up_meta.sc_hi;
        const uint32_t mu_w  = (j64 < 2) ? up_meta.m_lo  : up_meta.m_hi;
        const int sh = (j64 & 1) * 16;
        const uint8_t scg0 = static_cast<uint8_t>((scg_w >> sh) & 0xFFu);
        const uint8_t scg1 = static_cast<uint8_t>((scg_w >> (sh + 8)) & 0xFFu);
        const uint8_t mg0  = static_cast<uint8_t>((mg_w >> sh) & 0xFFu);
        const uint8_t mg1  = static_cast<uint8_t>((mg_w >> (sh + 8)) & 0xFFu);
        const uint8_t scu0 = static_cast<uint8_t>((scu_w >> sh) & 0xFFu);
        const uint8_t scu1 = static_cast<uint8_t>((scu_w >> (sh + 8)) & 0xFFu);
        const uint8_t mu0  = static_cast<uint8_t>((mu_w >> sh) & 0xFFu);
        const uint8_t mu1  = static_cast<uint8_t>((mu_w >> (sh + 8)) & 0xFFu);

        {
          const half16_t bg_own = GateQ5
              ? dequant_affine_16<true>(qg16, qhg_u4, dg * scg0, dming * mg0, 2 * j64)
              : dequant_q4k_16_u4(qg16, dg * scg0, dming * mg0, 0);
          const half16_t bg_oth = shfl_xor16_half16(bg_own);
          const half16_t bg0 = is_hi ? bg_oth : bg_own;
          const half16_t bg1 = is_hi ? bg_own : bg_oth;

          __builtin_amdgcn_sched_barrier(0);
          const half16_t bu_own = UpQ5
              ? dequant_affine_16<true>(qu16, qhu_u4, du * scu0, dminu * mu0, 2 * j64)
              : dequant_q4k_16_u4(qu16, du * scu0, dminu * mu0, 0);
          const half16_t bu_oth = shfl_xor16_half16(bu_own);
          const half16_t bu0 = is_hi ? bu_oth : bu_own;
          const half16_t bu1 = is_hi ? bu_own : bu_oth;
          __builtin_amdgcn_sched_barrier(0);
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            const int mr = mt * 16 + lane16;
            const half16_t a0 = load_prefill_x<true>(s_X[mr], mr, 0);
            acc_g[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bg0, acc_g[mt]);
            acc_u[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bu0, acc_u[mt]);
            const half16_t a1 = load_prefill_x<true>(s_X[mr], mr, 2);
            acc_g[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bg1, acc_g[mt]);
            acc_u[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bu1, acc_u[mt]);
            if ((mt & 3) == 3) __builtin_amdgcn_sched_barrier(0);
          }
        }
        {
          const half16_t bg_own = GateQ5
              ? dequant_affine_16<true>(qg16, qhg_u4, dg * scg1, dming * mg1, 2 * j64 + 1)
              : dequant_q4k_16_u4(qg16, dg * scg1, dming * mg1, 1);
          const half16_t bg_oth = shfl_xor16_half16(bg_own);
          const half16_t bg0 = is_hi ? bg_oth : bg_own;
          const half16_t bg1 = is_hi ? bg_own : bg_oth;

          __builtin_amdgcn_sched_barrier(0);
          const half16_t bu_own = UpQ5
              ? dequant_affine_16<true>(qu16, qhu_u4, du * scu1, dminu * mu1, 2 * j64 + 1)
              : dequant_q4k_16_u4(qu16, du * scu1, dminu * mu1, 1);
          const half16_t bu_oth = shfl_xor16_half16(bu_own);
          const half16_t bu0 = is_hi ? bu_oth : bu_own;
          const half16_t bu1 = is_hi ? bu_own : bu_oth;
          __builtin_amdgcn_sched_barrier(0);
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            const int mr = mt * 16 + lane16;
            const half16_t a0 = load_prefill_x<true>(s_X[mr], mr, 4);
            acc_g[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bg0, acc_g[mt]);
            acc_u[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bu0, acc_u[mt]);
            const half16_t a1 = load_prefill_x<true>(s_X[mr], mr, 6);
            acc_g[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bg1, acc_g[mt]);
            acc_u[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bu1, acc_u[mt]);
            if ((mt & 3) == 3) __builtin_amdgcn_sched_barrier(0);
          }
        }
      }
      if (part + 1 < 256 / BK || kb + 1 < nb) __syncthreads();
    }
  }

  if (n_row < N) {
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
      for (int vg = 0; vg < 8; ++vg) {
        const int gm = m_base + mt * 16 + vg * 2 + is_hi;
        if (gm < M) {
          const float g = isfinite(acc_g[mt][vg]) ? acc_g[mt][vg] : 0.0f;
          const float u = isfinite(acc_u[mt][vg]) ? acc_u[mt][vg] : 0.0f;
          const float v = glimmer_silu_mul_exp2(g, u);
          const size_t idx = static_cast<size_t>(gm) * N + n_row;
          if (out_f32) out_f32[idx] = v;
          if (out_f16) out_f16[idx] = __half_as_ushort(__float2half(v));
        }
      }
    }
  }
}

template __global__ void gemm_wmma_qk_fused_gu_silu_pf128_kernel<false, false, 256>(
    const uint8_t*, const uint8_t*, const uint16_t*, float*, uint16_t*, int, int, int);
template __global__ void gemm_wmma_qk_fused_gu_silu_pf128_kernel<true, true, 256>(
    const uint8_t*, const uint8_t*, const uint16_t*, float*, uint16_t*, int, int, int);
template __global__ void gemm_wmma_qk_fused_gu_silu_pf128_kernel<false, true, 256>(
    const uint8_t*, const uint8_t*, const uint16_t*, float*, uint16_t*, int, int, int);
template __global__ void gemm_wmma_qk_fused_gu_silu_pf128_kernel<true, false, 256>(
    const uint8_t*, const uint8_t*, const uint16_t*, float*, uint16_t*, int, int, int);

// ============================================================================
// Wave 26 (DFlash-2 Q8_0 Drafter): Tile-16-SOA Q8_0 M<=16 WMMA Suite (0 B extra VRAM, 0 B scratch)
// Layout per 256-col super-block x 16 rows = 4,352 B = 8 x 544 B sub-tiles (16 B aligned).
// Each 544 B sub-tile s in [0..7]: uint16_t d[16] (32 B) + uint4 qs_soa[32] (512 B, coalesced 128-bit load).
// ============================================================================
__device__ __forceinline__ half16_t dequant_q8_0_16_u4(uint4 q16, float d) {
  half16_t out;
  const uint32_t w[4] = {q16.x, q16.y, q16.z, q16.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t u = w[i];
    out[i * 4 + 0] = static_cast<_Float16>(d * static_cast<float>(static_cast<int8_t>(u & 0xFFu)));
    out[i * 4 + 1] = static_cast<_Float16>(d * static_cast<float>(static_cast<int8_t>((u >> 8) & 0xFFu)));
    out[i * 4 + 2] = static_cast<_Float16>(d * static_cast<float>(static_cast<int8_t>((u >> 16) & 0xFFu)));
    out[i * 4 + 3] = static_cast<_Float16>(d * static_cast<float>(static_cast<int8_t>((u >> 24) & 0xFFu)));
  }
  return out;
}

extern "C" __global__ void __launch_bounds__(128) df2_gemm_wmma_q8_0_tile16_kernel(
    const uint8_t* __restrict__ W,
    const uint16_t* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K,
    float output_mult,
    float softcap) {
  constexpr int X_STRIDE = 264;
  __shared__ _Float16 s_X[16][X_STRIDE];

  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int is_hi = lane >> 4;
  const int grp = static_cast<int>(blockIdx.x) * 4 + wave;
  const int n_row = grp * 16 + lane16;
  const bool grp_valid = (grp * 16 < N) && (N > 0);

  const int nb = K >> 8;
  const int sk = static_cast<int>(blockIdx.z);
  const int split_k = static_cast<int>(gridDim.z);
  const int kb_beg = (nb * sk) / split_k;
  const int kb_end = (nb * (sk + 1)) / split_k;

  const uint8_t* w_grp = grp_valid ? (W + static_cast<size_t>(grp) * nb * 4352ULL) : nullptr;
  float8_t acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  for (int kb = kb_beg; kb < kb_end; ++kb) {
    const int k_base = kb * 256;
    for (int idx = tid; idx < 16 * 32; idx += 128) {
      const int mr = idx >> 5;
      const int kc = (idx & 31) << 3;
      uint4 v = {0u, 0u, 0u, 0u};
      if (mr < M) v = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(mr) * K + k_base + kc);
      *reinterpret_cast<uint4*>(&s_X[mr][kc]) = v;
    }
    __syncthreads();

    if (w_grp != nullptr) {
      const uint8_t* super = w_grp + static_cast<size_t>(kb) * 4352ULL;
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        const uint8_t* sub = super + static_cast<size_t>(s) * 544ULL;
        const float d_raw = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(sub)[lane16]));
        const float d = isfinite(d_raw) ? d_raw : 0.0f;
        const uint4 q16 = reinterpret_cast<const uint4*>(sub + 32)[lane];
        const half16_t b_own = dequant_q8_0_16_u4(q16, d);
        const half16_t b_oth = shfl_xor16_half16(b_own);
        const int k0_off = is_hi ? 16 : 0;
        const int k1_off = is_hi ? 0 : 16;
        const half16_t a0 = load_a_frag_lds(&s_X[lane16][s * 32 + k0_off]);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b_own, acc);
        const half16_t a1 = load_a_frag_lds(&s_X[lane16][s * 32 + k1_off]);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b_oth, acc);
      }
    }
    __syncthreads();
  }

  if (n_row < N) {
#pragma unroll
    for (int vg = 0; vg < 8; ++vg) {
      const int gm = vg * 2 + is_hi;
      if (gm < M) {
        float v = acc[vg] * output_mult;
        if (isfinite(softcap) && softcap > 0.0f) {
          const float z = v / softcap;
          const float az = fabsf(z);
          const float t = exp2f(-2.8853900817779268f * az);
          v = softcap * ((az < 0.004f) ? z : copysignf((1.0f - t) / (1.0f + t), z));
        }
        Y[(static_cast<size_t>(sk) * static_cast<size_t>(M) + static_cast<size_t>(gm)) * N + n_row] = v;
      }
    }
  }
}

template <int BN_WAVES>
__device__ __forceinline__ void df2_gemm_wmma_q8_0_tile16_qkv_body(
    const uint8_t* __restrict__ Wq,
    const uint8_t* __restrict__ Wk,
    const uint8_t* __restrict__ Wv,
    const uint16_t* __restrict__ X,
    float* __restrict__ Yq,
    float* __restrict__ Yk,
    float* __restrict__ Yv,
    int M, int Nq, int Nk, int Nv, int K) {
  constexpr int BLOCK_THREADS = BN_WAVES * 32;
  constexpr int BN_ROWS = BN_WAVES * 16;
  constexpr int X_STRIDE = 264;
  __shared__ _Float16 s_X[16][X_STRIDE];

  const int q_blocks = (Nq + BN_ROWS - 1) / BN_ROWS;
  const int k_blocks = (Nk + BN_ROWS - 1) / BN_ROWS;
  const int bx = static_cast<int>(blockIdx.x);

  const uint8_t* W;
  float* Y;
  int N;
  int local_blk;
  if (bx < q_blocks) {
    W = Wq; Y = Yq; N = Nq; local_blk = bx;
  } else if (bx < q_blocks + k_blocks) {
    W = Wk; Y = Yk; N = Nk; local_blk = bx - q_blocks;
  } else {
    W = Wv; Y = Yv; N = Nv; local_blk = bx - (q_blocks + k_blocks);
  }

  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int is_hi = lane >> 4;
  const int grp = local_blk * BN_WAVES + wave;
  const int n_row = grp * 16 + lane16;
  const bool grp_valid = (W != nullptr) && (grp * 16 < N) && (N > 0);
  const int nb = K >> 8;
  const uint8_t* w_grp = grp_valid ? (W + static_cast<size_t>(grp) * nb * 4352ULL) : nullptr;

  float8_t acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  for (int kb = 0; kb < nb; ++kb) {
    const int k_base = kb * 256;
    for (int idx = tid; idx < 16 * 32; idx += BLOCK_THREADS) {
      const int mr = idx >> 5;
      const int kc = (idx & 31) << 3;
      uint4 v = {0u, 0u, 0u, 0u};
      if (mr < M) v = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(mr) * K + k_base + kc);
      *reinterpret_cast<uint4*>(&s_X[mr][kc]) = v;
    }
    __syncthreads();

    if (w_grp != nullptr) {
      const uint8_t* super = w_grp + static_cast<size_t>(kb) * 4352ULL;
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        const uint8_t* sub = super + static_cast<size_t>(s) * 544ULL;
        const float d_raw = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(sub)[lane16]));
        const float d = isfinite(d_raw) ? d_raw : 0.0f;
        const uint4 q16 = reinterpret_cast<const uint4*>(sub + 32)[lane];
        const half16_t b_own = dequant_q8_0_16_u4(q16, d);
        const half16_t b_oth = shfl_xor16_half16(b_own);
        const int k0_off = is_hi ? 16 : 0;
        const int k1_off = is_hi ? 0 : 16;
        const half16_t a0 = load_a_frag_lds(&s_X[lane16][s * 32 + k0_off]);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b_own, acc);
        const half16_t a1 = load_a_frag_lds(&s_X[lane16][s * 32 + k1_off]);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b_oth, acc);
      }
    }
    __syncthreads();
  }

  if (Y != nullptr && n_row < N) {
#pragma unroll
    for (int vg = 0; vg < 8; ++vg) {
      const int gm = vg * 2 + is_hi;
      if (gm < M) Y[static_cast<size_t>(gm) * N + n_row] = acc[vg];
    }
  }
}

extern "C" __global__ void __launch_bounds__(64) df2_gemm_wmma_q8_0_tile16_kv_m16_kernel(
    const uint8_t* __restrict__ Wq, const uint8_t* __restrict__ Wk, const uint8_t* __restrict__ Wv,
    const uint16_t* __restrict__ X, float* __restrict__ Yq, float* __restrict__ Yk, float* __restrict__ Yv,
    int M, int Nq, int Nk, int Nv, int K) {
  df2_gemm_wmma_q8_0_tile16_qkv_body<2>(Wq, Wk, Wv, X, Yq, Yk, Yv, M, Nq, Nk, Nv, K);
}

extern "C" __global__ void __launch_bounds__(128) df2_gemm_wmma_q8_0_tile16_qkv_m16_kernel(
    const uint8_t* __restrict__ Wq, const uint8_t* __restrict__ Wk, const uint8_t* __restrict__ Wv,
    const uint16_t* __restrict__ X, float* __restrict__ Yq, float* __restrict__ Yk, float* __restrict__ Yv,
    int M, int Nq, int Nk, int Nv, int K) {
  df2_gemm_wmma_q8_0_tile16_qkv_body<4>(Wq, Wk, Wv, X, Yq, Yk, Yv, M, Nq, Nk, Nv, K);
}

extern "C" __global__ void __launch_bounds__(128) df2_gemm_wmma_q8_0_tile16_fused_gu_silu_kernel(
    const uint8_t* __restrict__ Wg,
    const uint8_t* __restrict__ Wu,
    const uint16_t* __restrict__ X,
    uint16_t* __restrict__ out_f16,
    int M, int N, int K) {
  constexpr int X_STRIDE = 264;
  __shared__ _Float16 s_X[16][X_STRIDE];

  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int is_hi = lane >> 4;
  const int grp = static_cast<int>(blockIdx.x) * 4 + wave;
  const int n_row = grp * 16 + lane16;
  const bool grp_valid = (grp * 16 < N) && (N > 0);
  const int nb = K >> 8;

  const uint8_t* wg_grp = grp_valid ? (Wg + static_cast<size_t>(grp) * nb * 4352ULL) : nullptr;
  const uint8_t* wu_grp = grp_valid ? (Wu + static_cast<size_t>(grp) * nb * 4352ULL) : nullptr;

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

    if (wg_grp != nullptr) {
      const uint8_t* super_g = wg_grp + static_cast<size_t>(kb) * 4352ULL;
      const uint8_t* super_u = wu_grp + static_cast<size_t>(kb) * 4352ULL;
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        const uint8_t* sub_g = super_g + static_cast<size_t>(s) * 544ULL;
        const uint8_t* sub_u = super_u + static_cast<size_t>(s) * 544ULL;
        const int k0_off = is_hi ? 16 : 0;
        const int k1_off = is_hi ? 0 : 16;
        const half16_t a0 = load_a_frag_lds(&s_X[lane16][s * 32 + k0_off]);
        const half16_t a1 = load_a_frag_lds(&s_X[lane16][s * 32 + k1_off]);

        const float dg_raw = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(sub_g)[lane16]));
        const float dg = isfinite(dg_raw) ? dg_raw : 0.0f;
        const half16_t bg_own = dequant_q8_0_16_u4(reinterpret_cast<const uint4*>(sub_g + 32)[lane], dg);
        const half16_t bg_oth = shfl_xor16_half16(bg_own);
        acc_g = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bg_own, acc_g);
        acc_g = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bg_oth, acc_g);

        const float du_raw = __half2float(__ushort_as_half(reinterpret_cast<const uint16_t*>(sub_u)[lane16]));
        const float du = isfinite(du_raw) ? du_raw : 0.0f;
        const half16_t bu_own = dequant_q8_0_16_u4(reinterpret_cast<const uint4*>(sub_u + 32)[lane], du);
        const half16_t bu_oth = shfl_xor16_half16(bu_own);
        acc_u = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, bu_own, acc_u);
        acc_u = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, bu_oth, acc_u);
      }
    }
    __syncthreads();
  }

  if (n_row < N) {
#pragma unroll
    for (int vg = 0; vg < 8; ++vg) {
      const int gm = vg * 2 + is_hi;
      if (gm < M) {
        const float g = isfinite(acc_g[vg]) ? acc_g[vg] : 0.0f;
        const float u = isfinite(acc_u[vg]) ? acc_u[vg] : 0.0f;
        out_f16[static_cast<size_t>(gm) * N + n_row] = __half_as_ushort(__float2half(glimmer_silu_mul_exp2(g, u)));
      }
    }
  }
}

template <int MTILE>
__device__ __forceinline__ void gemm_wmma_q6k_tile16_f16_body(
    const uint8_t* __restrict__ W,
    const uint16_t* __restrict__ X,
    float* __restrict__ Y,
    int M, int N, int K, const int32_t* __restrict__ tiles) {
  // Fixed low-K then high-K order on both half-waves. A verified token
  // can move between even and odd rows when a draft branches or is rejected.
  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int is_hi = lane >> 4;
  const int m_base = static_cast<int>(blockIdx.y) * (16 * MTILE);
  const int grp = static_cast<int>(blockIdx.x) * 4 + wave;
  const int n_row = grp * 16 + lane16;
  const bool grp_valid = (grp * 16 < N);
  const int nb = K >> 8;
  const int sk = static_cast<int>(blockIdx.z);
  const int sk_n = static_cast<int>(gridDim.z);
  const int kb_beg = (sk_n > 1) ? ((nb * sk) / sk_n) : 0;
  const int kb_end = (sk_n > 1) ? ((nb * (sk + 1)) / sk_n) : nb;
  const int kb_cnt = kb_end - kb_beg;

  constexpr bool kStageX = true;
  constexpr bool kNtStagger = (MTILE == 1);
  __shared__ __align__(16) _Float16 s_X[16 * MTILE][256];

  float8_t acc[MTILE];
#pragma unroll
  for (int mt = 0; mt < MTILE; ++mt) {
    acc[mt] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  }

  const int source = grp_valid && tiles ? tiles[grp] : grp;
  const uint8_t* w_grp = grp_valid ? (W + static_cast<size_t>(source) * nb * 3360ULL) : nullptr;
  const int kb_phase = (kNtStagger && kb_cnt > 0) ? ((static_cast<int>(blockIdx.x) * 7) % kb_cnt) : 0;

  for (int kb_step = 0; kb_step < kb_cnt; ++kb_step) {
    const int kb_rel = kNtStagger ? ((kb_step + kb_phase < kb_cnt) ? (kb_step + kb_phase) : (kb_step + kb_phase - kb_cnt)) : kb_step;
    const int kb = kb_beg + kb_rel;
    const int k_base = kb * 256;
    if constexpr (kStageX) {
      for (int i = tid; i < 16 * MTILE * 32; i += 128) {
        const int mr = i >> 5;
        const int c8_idx = i & 31;
        const int sw_c8 = (c8_idx ^ (mr & 7)) << 3;
        const int gm = m_base + mr;
        uint4 v = {0u, 0u, 0u, 0u};
        if (gm < M) {
          v = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(gm) * K + k_base + c8_idx * 8);
        }
        *reinterpret_cast<uint4*>(&s_X[mr][sw_c8]) = v;
      }
      __syncthreads();
    }

    if (grp_valid) {
      const uint8_t* tile = w_grp + static_cast<size_t>(kb) * 3360ULL;
      const float d_raw = __half2float(__ushort_as_half(
          reinterpret_cast<const uint16_t*>(tile)[lane16]));
      const float d = isfinite(d_raw) ? d_raw : 0.0f;
      const uint4 scu = q4k_ld_u4<kNtStagger>(reinterpret_cast<const uint4*>(tile + 32) + lane16);
      const uint4* qh_arr = reinterpret_cast<const uint4*>(tile + 288);
      const uint4* ql_arr = reinterpret_cast<const uint4*>(tile + 1312);

#pragma unroll
      for (int n128 = 0; n128 < 2; ++n128) {
        const uint4 qh_u4 = q4k_ld_u4<kNtStagger>(qh_arr + n128 * 32 + lane);
        const uint4 ql0_u4 = q4k_ld_u4<kNtStagger>(ql_arr + (n128 * 2 + 0) * 32 + lane);
        const uint4 ql1_u4 = q4k_ld_u4<kNtStagger>(ql_arr + (n128 * 2 + 1) * 32 + lane);
#pragma unroll
        for (int q_grp = 0; q_grp < 4; ++q_grp) {
          const uint4 ql_u4 = (q_grp & 1) ? ql1_u4 : ql0_u4;
          const int ql_shift = (q_grp >= 2) ? 4 : 0;
          const int qh_shift = 2 * q_grp;
          const uint32_t sc_w = (n128 == 0) ? ((q_grp < 2) ? scu.x : scu.y)
                                            : ((q_grp < 2) ? scu.z : scu.w);
          const int8_t sc_b = static_cast<int8_t>((sc_w >> (((q_grp & 1) * 16) + (is_hi * 8))) & 0xFFu);
          const float ds = d * static_cast<float>(sc_b);
          const half16_t b_own = dequant_q6k_16_u4(ql_u4, qh_u4, ds, ql_shift, qh_shift);
          const half16_t b_oth = shfl_xor16_half16(b_own);
          if constexpr (kStageX) {
            const int kc0 = (n128 * 128 + q_grp * 32) >> 3;
            const int kc1 = (n128 * 128 + q_grp * 32 + 16) >> 3;
#pragma unroll
            for (int mt = 0; mt < MTILE; ++mt) {
              const int mr = mt * 16 + lane16;
              union { half16_t h; uint4 u[2]; } a0, a1;
              a0.u[0] = *reinterpret_cast<const uint4*>(&s_X[mr][(kc0 ^ (mr & 7)) << 3]);
              a0.u[1] = *reinterpret_cast<const uint4*>(&s_X[mr][((kc0 + 1) ^ (mr & 7)) << 3]);
              acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0.h, is_hi ? b_oth : b_own, acc[mt]);
              a1.u[0] = *reinterpret_cast<const uint4*>(&s_X[mr][(kc1 ^ (mr & 7)) << 3]);
              a1.u[1] = *reinterpret_cast<const uint4*>(&s_X[mr][((kc1 + 1) ^ (mr & 7)) << 3]);
              acc[mt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1.h, is_hi ? b_own : b_oth, acc[mt]);
            }
          } else {
            const int k_sub = k_base + n128 * 128 + q_grp * 32;
            const half16_t a0 = load_a_frag_global(X, lane16, M, K, k_sub);
            const half16_t a1 = load_a_frag_global(X, lane16, M, K, k_sub + 16);
            acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, is_hi ? b_oth : b_own, acc[0]);
            acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, is_hi ? b_own : b_oth, acc[0]);
          }
        }
      }
    }
    if constexpr (kStageX) {
      if (kb_step + 1 < kb_cnt) __syncthreads();
    }
  }

  if (n_row < N) {
#pragma unroll
    for (int mt = 0; mt < MTILE; ++mt) {
#pragma unroll
      for (int vg = 0; vg < 8; ++vg) {
        const int gm = m_base + mt * 16 + vg * 2 + is_hi;
        if (gm < M) {
          const float out_v = acc[mt][vg];
          Y[(static_cast<size_t>(sk) * static_cast<size_t>(M) + static_cast<size_t>(gm)) * N + n_row] =
              isfinite(out_v) ? out_v : 0.0f;
        }
      }
    }
  }
}

template <int MTILE = 1>
__global__ void __launch_bounds__(128) gemm_wmma_q6k_tile16_f16_kernel(
    const uint8_t* W, const uint16_t* X, float* Y, int M, int N, int K) {
  gemm_wmma_q6k_tile16_f16_body<MTILE>(W, X, Y, M, N, K, nullptr);
}

__global__ void __launch_bounds__(128) df2_q6k_sliced_kernel(
    const uint8_t* W, const uint16_t* X, float* Y, int M, int N, int K,
    const int32_t* tiles) {
  gemm_wmma_q6k_tile16_f16_body<1>(W, X, Y, M, N, K, tiles);
}

template <int BN_WAVES = 4>
__global__ void __launch_bounds__(BN_WAVES * 32) gemm_wmma_q6k_lmhead_argmax_kernel(
    const uint8_t* __restrict__ W,
    const uint16_t* __restrict__ X,
    float* __restrict__ part_val,
    int32_t* __restrict__ part_idx,
    int M, int V, int K,
    int num_tiles,
    float output_mult) {
  // Fixed low-K then high-K order on both half-waves. A verified token
  // can move between even and odd rows when a draft branches or is rejected.
  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int is_hi = lane >> 4;

  const int tile_x = static_cast<int>(blockIdx.x);
  const int m_base = static_cast<int>(blockIdx.y) * 16;
  const int m_rem = (M > m_base) ? ((M - m_base < 16) ? (M - m_base) : 16) : 0;
  const uint16_t* X_tile = X + static_cast<size_t>(m_base) * K;
  const int grp = tile_x * BN_WAVES + wave;
  const int n_row = grp * 16 + lane16;
  const int nb = K >> 8;
  const bool grp_valid = (grp * 16 < V);

  constexpr bool kStageX = (BN_WAVES == 4);
  constexpr bool kNtStagger = (BN_WAVES == 4);
  __shared__ __align__(16) _Float16 s_X[kStageX ? 16 : 1][kStageX ? 256 : 1];

  float8_t acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  const uint8_t* w_base = grp_valid ? (W + static_cast<size_t>(grp) * nb * 3360ULL) : nullptr;
  const int kb_phase = (kNtStagger && nb > 0) ? ((tile_x * 7) % nb) : 0;

  for (int kb_step = 0; kb_step < nb; ++kb_step) {
    const int kb = kNtStagger
        ? ((kb_step + kb_phase < nb) ? (kb_step + kb_phase) : (kb_step + kb_phase - nb))
        : kb_step;
    const int k_base = kb * 256;
    if constexpr (kStageX) {
      // Cooperative 128-thread load of 16x256 FP16 tile (512 x uint4) into XOR-swizzled 8 KiB LDS.
#pragma unroll
      for (int i = tid; i < 512; i += 128) {
        const int mr = i >> 5;
        const int c8_idx = i & 31;
        const int sw_c8 = (c8_idx ^ (mr & 7)) << 3;
        uint4 v = {0u, 0u, 0u, 0u};
        if (mr < m_rem) {
          v = *reinterpret_cast<const uint4*>(X_tile + static_cast<size_t>(mr) * K + k_base + c8_idx * 8);
        }
        *reinterpret_cast<uint4*>(&s_X[mr][sw_c8]) = v;
      }
      __syncthreads();
    }

    if (grp_valid) {
      const uint8_t* tile = w_base + static_cast<size_t>(kb) * 3360ULL;
      const float d_raw = __half2float(__ushort_as_half(
          iq3_ld_u16<kNtStagger>(reinterpret_cast<const uint16_t*>(tile) + lane16)));
      const float d = isfinite(d_raw) ? d_raw : 0.0f;
      const uint4 scu = q4k_ld_u4<kNtStagger>(reinterpret_cast<const uint4*>(tile + 32) + lane16);
      const uint4* qh_arr = reinterpret_cast<const uint4*>(tile + 288);
      const uint4* ql_arr = reinterpret_cast<const uint4*>(tile + 1312);

#pragma unroll
      for (int n128 = 0; n128 < 2; ++n128) {
        const uint4 qh_u4 = q4k_ld_u4<kNtStagger>(qh_arr + n128 * 32 + lane);
        const uint4 ql0_u4 = q4k_ld_u4<kNtStagger>(ql_arr + (n128 * 2 + 0) * 32 + lane);
        const uint4 ql1_u4 = q4k_ld_u4<kNtStagger>(ql_arr + (n128 * 2 + 1) * 32 + lane);
#pragma unroll
        for (int q_grp = 0; q_grp < 4; ++q_grp) {
          const uint4 ql_u4 = (q_grp & 1) ? ql1_u4 : ql0_u4;
          const int ql_shift = (q_grp >= 2) ? 4 : 0;
          const int qh_shift = 2 * q_grp;
          const uint32_t sc_w = (n128 == 0) ? ((q_grp < 2) ? scu.x : scu.y)
                                            : ((q_grp < 2) ? scu.z : scu.w);
          const int8_t sc_b = static_cast<int8_t>((sc_w >> (((q_grp & 1) * 16) + (is_hi * 8))) & 0xFFu);
          const float ds = d * static_cast<float>(sc_b);
          const half16_t b_own = dequant_q6k_16_u4(ql_u4, qh_u4, ds, ql_shift, qh_shift);
          const half16_t b_oth = shfl_xor16_half16(b_own);
          if constexpr (kStageX) {
            const int kc0 = (n128 * 128 + q_grp * 32) >> 3;
            const int kc1 = (n128 * 128 + q_grp * 32 + 16) >> 3;
            union { half16_t h; uint4 u[2]; } a;
            a.u[0] = *reinterpret_cast<const uint4*>(&s_X[lane16][(kc0 ^ (lane16 & 7)) << 3]);
            a.u[1] = *reinterpret_cast<const uint4*>(&s_X[lane16][((kc0 + 1) ^ (lane16 & 7)) << 3]);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a.h, is_hi ? b_oth : b_own, acc);
            a.u[0] = *reinterpret_cast<const uint4*>(&s_X[lane16][(kc1 ^ (lane16 & 7)) << 3]);
            a.u[1] = *reinterpret_cast<const uint4*>(&s_X[lane16][((kc1 + 1) ^ (lane16 & 7)) << 3]);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a.h, is_hi ? b_own : b_oth, acc);
            __builtin_amdgcn_sched_barrier(0);
          } else {
            const int k_sub = k_base + n128 * 128 + q_grp * 32;
            const half16_t a0 = load_a_frag_global(X_tile, lane16, m_rem, K, k_sub);
            const half16_t a1 = load_a_frag_global(X_tile, lane16, m_rem, K, k_sub + 16);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, is_hi ? b_oth : b_own, acc);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, is_hi ? b_own : b_oth, acc);
          }
        }
      }
    }
    if constexpr (kStageX) {
      if (kb_step + 1 < nb) __syncthreads();
    }
  }

  __shared__ float s_wave_v[16][BN_WAVES];
  __shared__ int32_t s_wave_i[16][BN_WAVES];
  const float sign_mul = (output_mult < 0.0f) ? -1.0f : (output_mult > 0.0f ? 1.0f : 0.0f);

#pragma unroll
  for (int vg = 0; vg < 8; ++vg) {
    const int lm = vg * 2 + is_hi;
    const int gm = m_base + lm;
    float bv = (n_row < V && gm < M) ? (acc[vg] * sign_mul) : -INFINITY;
    int32_t bi = (n_row < V && gm < M) ? n_row : -1;
#pragma unroll
    for (int off = 8; off >= 1; off >>= 1) {
      const float ov = __shfl_xor(bv, off, 32);
      const int32_t oi = __shfl_xor(bi, off, 32);
      if (df2_top2_is_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    }
    if (lane16 == 0 && lm < m_rem) {
      s_wave_v[lm][wave] = bv;
      s_wave_i[lm][wave] = bi;
    }
  }
  __syncthreads();

  if (tid < m_rem) {
    float bv = s_wave_v[tid][0];
    int32_t bi = s_wave_i[tid][0];
#pragma unroll
    for (int w = 1; w < BN_WAVES; ++w) {
      const float cv = s_wave_v[tid][w];
      const int32_t ci = s_wave_i[tid][w];
      if (df2_top2_is_better(cv, ci, bv, bi)) { bv = cv; bi = ci; }
    }
    const size_t out_off = static_cast<size_t>(m_base + tid) * num_tiles + tile_x;
    part_val[out_off] = bv;
    part_idx[out_off] = bi;
  }
}

// ============================================================================
// W20B: Dedicated M=1 Tile16 `rdna3_fdot2_u32` GEMV for Q4_K (12) / Q5_K (13)
// (Lean 4 `w20b_m1_kquant_fdot2_and_hip_graph`: 64 threads = 2 waves = 32 rows,
//  0 B LDS, 0 barriers, 0 B extra VRAM, 100% model-agnostic by qtype)
// ============================================================================
__device__ __forceinline__ float fdot2_h16_ptr(half16_t w, const uint16_t* __restrict__ x16, float acc) noexcept {
  union { half16_t h; uint32_t u[8]; } wu;
  wu.h = w;
  const uint4 x0 = *reinterpret_cast<const uint4*>(x16);
  const uint4 x1 = *reinterpret_cast<const uint4*>(x16 + 8);
  acc = strata::glimmer::hip_common::rdna3_fdot2_u32(wu.u[0], x0.x, acc);
  acc = strata::glimmer::hip_common::rdna3_fdot2_u32(wu.u[1], x0.y, acc);
  acc = strata::glimmer::hip_common::rdna3_fdot2_u32(wu.u[2], x0.z, acc);
  acc = strata::glimmer::hip_common::rdna3_fdot2_u32(wu.u[3], x0.w, acc);
  acc = strata::glimmer::hip_common::rdna3_fdot2_u32(wu.u[4], x1.x, acc);
  acc = strata::glimmer::hip_common::rdna3_fdot2_u32(wu.u[5], x1.y, acc);
  acc = strata::glimmer::hip_common::rdna3_fdot2_u32(wu.u[6], x1.z, acc);
  acc = strata::glimmer::hip_common::rdna3_fdot2_u32(wu.u[7], x1.w, acc);
  return acc;
}

template <int QType, int Rows>
__global__ void __launch_bounds__(64, 8)
glimmer_gemv_tile16_kquant_f16_kernel(
    const uint8_t* __restrict__ W,
    const uint16_t* __restrict__ X,
    float* __restrict__ Y,
    int N, int K, float output_mult, float softcap) {
  const int row = static_cast<int>(blockIdx.x) % Rows;
  const int tile = static_cast<int>(blockIdx.x) / Rows;
  X += row * K;
  Y += row * N;
  const int tid = static_cast<int>(threadIdx.x);
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int is_hi = lane >> 4;
  const int grp = tile * 2 + wave;
  const int u_grp = __builtin_amdgcn_readfirstlane(grp);
  if (u_grp * 16 >= N) return;
  const int n_row = u_grp * 16 + lane16;
  const int nb = K >> 8;
  const int k_off = is_hi ? 16 : 0;
  float acc = 0.0f;

  if constexpr (QType == 12) {
    const uint8_t* w_grp = W + static_cast<size_t>(u_grp) * nb * 2304ULL;
    for (int kb = 0; kb < nb; ++kb) {
      const int k_base = kb * 256;
      const uint8_t* tile = w_grp + static_cast<size_t>(kb) * 2304ULL;
      const uint32_t dm_u32 = reinterpret_cast<const uint32_t*>(tile)[lane16];
      const __half2 dm_h2 = *reinterpret_cast<const __half2*>(&dm_u32);
      const float d_raw = __half2float(__low2half(dm_h2));
      const float dmin_raw = __half2float(__high2half(dm_h2));
      const float d = isfinite(d_raw) ? d_raw : 0.0f;
      const float dmin = isfinite(dmin_raw) ? dmin_raw : 0.0f;
      const uint32_t* sc_arr = reinterpret_cast<const uint32_t*>(tile + 64);
      uint32_t sc_u32[3] = {sc_arr[lane16], sc_arr[16 + lane16], sc_arr[32 + lane16]};
      const uint8_t* sc_ptr = reinterpret_cast<const uint8_t*>(sc_u32);
      const uint4* qs_arr = reinterpret_cast<const uint4*>(tile + 256);
#pragma unroll
      for (int j64 = 0; j64 < 4; ++j64) {
        const uint4 q16 = qs_arr[j64 * 32 + lane];
        uint8_t sc0, m0, sc1, m1;
        get_scale_min_k4(2 * j64, sc_ptr, sc0, m0);
        get_scale_min_k4(2 * j64 + 1, sc_ptr, sc1, m1);
        const half16_t w0 = dequant_q4k_16_u4(q16, d * sc0, dmin * m0, 0);
        acc = fdot2_h16_ptr(w0, X + k_base + j64 * 64 + k_off, acc);
        const half16_t w1 = dequant_q4k_16_u4(q16, d * sc1, dmin * m1, 1);
        acc = fdot2_h16_ptr(w1, X + k_base + j64 * 64 + 32 + k_off, acc);
      }
    }
  } else if constexpr (QType == 13) {
    const uint8_t* w_grp = W + static_cast<size_t>(u_grp) * nb * 2816ULL;
    for (int kb = 0; kb < nb; ++kb) {
      const int k_base = kb * 256;
      const uint8_t* tile = w_grp + static_cast<size_t>(kb) * 2816ULL;
      const uint32_t dm_u32 = reinterpret_cast<const uint32_t*>(tile)[lane16];
      const __half2 dm_h2 = *reinterpret_cast<const __half2*>(&dm_u32);
      const float d_raw = __half2float(__low2half(dm_h2));
      const float dmin_raw = __half2float(__high2half(dm_h2));
      const float d = isfinite(d_raw) ? d_raw : 0.0f;
      const float dmin = isfinite(dmin_raw) ? dmin_raw : 0.0f;
      const uint32_t* sc_arr = reinterpret_cast<const uint32_t*>(tile + 64);
      uint32_t sc_u32[3] = {sc_arr[lane16], sc_arr[16 + lane16], sc_arr[32 + lane16]};
      const uint8_t* sc_ptr = reinterpret_cast<const uint8_t*>(sc_u32);
      const uint4 qh_u4 = reinterpret_cast<const uint4*>(tile + 256)[lane];
      const uint4* qs_arr = reinterpret_cast<const uint4*>(tile + 768);
#pragma unroll
      for (int j64 = 0; j64 < 4; ++j64) {
        const uint4 q16 = qs_arr[j64 * 32 + lane];
        uint8_t sc0, m0, sc1, m1;
        get_scale_min_k4(2 * j64, sc_ptr, sc0, m0);
        get_scale_min_k4(2 * j64 + 1, sc_ptr, sc1, m1);
        const half16_t w0 = dequant_affine_16<true>(
            q16, qh_u4, d * sc0, dmin * m0, 2 * j64);
        acc = fdot2_h16_ptr(w0, X + k_base + j64 * 64 + k_off, acc);
        const half16_t w1 = dequant_affine_16<true>(
            q16, qh_u4, d * sc1, dmin * m1, 2 * j64 + 1);
        acc = fdot2_h16_ptr(w1, X + k_base + j64 * 64 + 32 + k_off, acc);
      }
    }
  }
  acc += __shfl_xor(acc, 16, 32);
  if (is_hi == 0 && n_row < N) {
    float v = acc * output_mult;
    if (isfinite(softcap) && softcap > 0.0f) {
      const float z = v / softcap;
      const float az = fabsf(z);
      const float t = exp2f(-2.8853900817779268f * az);
      v = softcap * ((az < 0.004f) ? z : copysignf((1.0f - t) / (1.0f + t), z));
    }
    Y[n_row] = v;
  }
}

#if defined(STRATA_NATIVE_KFD_ONLY)
template __global__ void glimmer_gemv_tile16_kquant_f16_kernel<12, 8>(
    const uint8_t* W, const uint16_t* X, float* Y, int N, int K, float output_mult, float softcap);
template __global__ void glimmer_gemv_tile16_kquant_f16_kernel<12, 16>(
    const uint8_t* W, const uint16_t* X, float* Y, int N, int K, float output_mult, float softcap);
template __global__ void glimmer_gemv_tile16_kquant_f16_kernel<13, 8>(
    const uint8_t* W, const uint16_t* X, float* Y, int N, int K, float output_mult, float softcap);
template __global__ void glimmer_gemv_tile16_kquant_f16_kernel<13, 16>(
    const uint8_t* W, const uint16_t* X, float* Y, int N, int K, float output_mult, float softcap);
template __global__ void glimmer_gemv_tile16_kquant_f16_kernel<12, 32>(
    const uint8_t* W, const uint16_t* X, float* Y, int N, int K, float output_mult, float softcap);
template __global__ void glimmer_gemv_tile16_kquant_f16_kernel<12, 64>(
    const uint8_t* W, const uint16_t* X, float* Y, int N, int K, float output_mult, float softcap);
template __global__ void glimmer_gemv_tile16_kquant_f16_kernel<13, 32>(
    const uint8_t* W, const uint16_t* X, float* Y, int N, int K, float output_mult, float softcap);
template __global__ void glimmer_gemv_tile16_kquant_f16_kernel<13, 64>(
    const uint8_t* W, const uint16_t* X, float* Y, int N, int K, float output_mult, float softcap);
#endif

void launch_gemm_wmma_q5k_tile16_f16(
    const uint8_t* d_w, const uint16_t* d_x_f16,
    float* d_y_f32, int M, int N, int K, hipStream_t stream) {
  if (M == 1 && glimmer_m1_tile16_gemv_enabled()) {
    dim3 grid((N + 31) / 32, 1);
    glimmer_gemv_tile16_kquant_f16_kernel<13><<<grid, 64, 0, stream>>>(
        d_w, d_x_f16, d_y_f32, N, K, 1.0f, 0.0f);
    return;
  }
  const unsigned int gx = static_cast<unsigned int>((N + 63) / 64);
  if (M <= 16) {
    gemm_wmma_q5k_tile16_f16_kernel<1><<<dim3(gx, 1u), 128, 0, stream>>>(
        d_w, d_x_f16, d_y_f32, M, N, K);
  } else {
    const unsigned int gy = static_cast<unsigned int>((M + 31) / 32);
    gemm_wmma_q5k_tile16_f16_kernel<2><<<dim3(gx, gy), 128, 0, stream>>>(
        d_w, d_x_f16, d_y_f32, M, N, K);
  }
}

void launch_gemm_wmma_q6k_tile16_f16(
    const uint8_t* d_w, const uint16_t* d_x_f16,
    float* d_y_f32, int M, int N, int K, hipStream_t stream) {
  const unsigned int gx = static_cast<unsigned int>((N + 63) / 64);
  if (M <= 16) {
    gemm_wmma_q6k_tile16_f16_kernel<1><<<dim3(gx, 1u), 128, 0, stream>>>(
        d_w, d_x_f16, d_y_f32, M, N, K);
  } else {
    const unsigned int gy = static_cast<unsigned int>((M + 31) / 32);
    gemm_wmma_q6k_tile16_f16_kernel<2><<<dim3(gx, gy), 128, 0, stream>>>(
        d_w, d_x_f16, d_y_f32, M, N, K);
  }
}

void launch_lmhead_wmma_q6k_argmax(
    const uint8_t* d_w_q6k_rep16, const uint16_t* d_x_f16,
    float* d_logits_fallback, float* d_part_val, int32_t* d_part_idx,
    int32_t* d_out_ids, int M, int V, int K,
    float output_mult, float softcap, hipStream_t stream) {
  (void)softcap;
  if (!glimmer_lmhead_split_enabled() || M > 16 || d_part_val == nullptr || d_part_idx == nullptr) {
    launch_gemm_wmma_q6k_tile16_f16(d_w_q6k_rep16, d_x_f16, d_logits_fallback, M, V, K, stream);
    launch_argmax_batched_f32(d_logits_fallback, M, V, d_out_ids, stream);
    return;
  }
  const int bn_waves = glimmer_lmhead_bn_waves();
  const int num_tiles = (bn_waves == 2) ? ((V + 31) / 32) : ((V + 63) / 64);
  if (bn_waves == 2) {
    gemm_wmma_q6k_lmhead_argmax_kernel<2><<<num_tiles, 64, 0, stream>>>(
        d_w_q6k_rep16, d_x_f16, d_part_val, d_part_idx, M, V, K, num_tiles, output_mult);
  } else {
    gemm_wmma_q6k_lmhead_argmax_kernel<4><<<num_tiles, 128, 0, stream>>>(
        d_w_q6k_rep16, d_x_f16, d_part_val, d_part_idx, M, V, K, num_tiles, output_mult);
  }
  reduce_lmhead_argmax_tiles_kernel<<<M, 256, 0, stream>>>(
      d_part_val, d_part_idx, num_tiles, d_out_ids);
}

// Wave s11p59: Host C++ -> HIP ABI Bridge Definitions (GSQ-RCO Mixed & Quantized LM-Head W3).
bool launch_gsq_rco_gemv_wave32(
    int32_t ggml_type_id,
    const uint8_t* d_w_bytes,
    const float* d_x,
    float* d_y,
    int32_t n_out,
    int32_t k_dim,
    hipStream_t stream) noexcept {
  return gsq_rco_mixed::launch_gsq_rco_gemv_wave32(
      static_cast<strata::glimmer::mckp::GgmlType>(ggml_type_id),
      d_w_bytes, d_x, d_y, n_out, k_dim, stream);
}

bool launch_gsq_rco_gemm_wave32(
    int32_t ggml_type_id,
    const uint8_t* d_w_bytes,
    const float* d_x,
    float* d_y,
    int32_t m_batch,
    int32_t n_out,
    int32_t k_dim,
    hipStream_t stream) noexcept {
  return gsq_rco_mixed::launch_gsq_rco_gemm_wave32(
      static_cast<strata::glimmer::mckp::GgmlType>(ggml_type_id),
      d_w_bytes, d_x, d_y, m_batch, n_out, k_dim, stream);
}

bool launch_gsq_rco_gemm_f16_wave32(
    int32_t ggml_type_id,
    const uint8_t* d_w_bytes,
    const uint16_t* d_x_f16,
    float* d_y,
    int32_t m_batch,
    int32_t n_out,
    int32_t k_dim,
    hipStream_t stream) noexcept {
  return gsq_rco_mixed::launch_gsq_rco_gemm_f16_wave32(
      static_cast<strata::glimmer::mckp::GgmlType>(ggml_type_id),
      d_w_bytes, d_x_f16, d_y, m_batch, n_out, k_dim, stream);
}

bool launch_lmhead_quant_fused_softcap_argmax_w3(
    uint32_t lmhead_quant_id,
    const uint8_t* d_w_bytes,
    const float* d_x_f32,
    float* d_part_val,
    int32_t* d_part_idx,
    int32_t* d_out_ids,
    int32_t M,
    int32_t V,
    int32_t K,
    float output_mult,
    float softcap,
    hipStream_t stream) noexcept {
  lmhead_w3::LmHeadQuantW3 q{};
  switch (lmhead_quant_id) {
    case static_cast<uint32_t>(lmhead_w3::LmHeadQuantW3::kQ8_0):
      q = lmhead_w3::LmHeadQuantW3::kQ8_0;
      break;
    case static_cast<uint32_t>(lmhead_w3::LmHeadQuantW3::kQ6K):
      q = lmhead_w3::LmHeadQuantW3::kQ6K;
      break;
    case static_cast<uint32_t>(lmhead_w3::LmHeadQuantW3::kQ4K):
      q = lmhead_w3::LmHeadQuantW3::kQ4K;
      break;
    case static_cast<uint32_t>(lmhead_w3::LmHeadQuantW3::kIQ4XS):
      q = lmhead_w3::LmHeadQuantW3::kIQ4XS;
      break;
    case static_cast<uint32_t>(lmhead_w3::LmHeadQuantW3::kIQ3S):
      q = lmhead_w3::LmHeadQuantW3::kIQ3S;
      break;
    case static_cast<uint32_t>(lmhead_w3::LmHeadQuantW3::kQ3K):
      q = lmhead_w3::LmHeadQuantW3::kQ3K;
      break;
    default:
      return false;
  }
  return lmhead_w3::launch_lmhead_quant_fused_softcap_argmax_w3(
      q, d_w_bytes, d_x_f32, d_part_val, d_part_idx, d_out_ids,
      M, V, K, output_mult, softcap, stream);
}

template <int QType>
__device__ __forceinline__ float8_t gemm_wmma_tile16_f16_splitk_1wave_accum(
    const uint8_t* __restrict__ W,
    const uint16_t* __restrict__ X,
    int M, int N, int K,
    int grp, int sk, int lane, int lane16, int is_hi) {
  // Fixed low-K then high-K order on both half-waves. A verified token
  // can move between even and odd rows when a draft branches or is rejected.
  const int nb = K >> 8;
  const int kb_begin = (nb * sk) / kKvPairPartSplitK;
  const int kb_end = (nb * (sk + 1)) / kKvPairPartSplitK;

  float8_t acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  if (grp * 16 < N) {

    if constexpr (QType == 12) {
      const uint8_t* w_grp = W + static_cast<size_t>(grp) * nb * 2304ULL;
      for (int kb = kb_begin; kb < kb_end; ++kb) {
        const int k_base = kb * 256;
        const uint8_t* tile = w_grp + static_cast<size_t>(kb) * 2304ULL;
        const uint32_t dm_u32 = reinterpret_cast<const uint32_t*>(tile)[lane16];
        const __half2 dm_h2 = *reinterpret_cast<const __half2*>(&dm_u32);
        const float d_raw = __half2float(__low2half(dm_h2));
        const float dmin_raw = __half2float(__high2half(dm_h2));
        const float d = isfinite(d_raw) ? d_raw : 0.0f;
        const float dmin = isfinite(dmin_raw) ? dmin_raw : 0.0f;
        const uint32_t* sc_arr = reinterpret_cast<const uint32_t*>(tile + 64);
        uint32_t sc_u32[3] = {sc_arr[lane16], sc_arr[16 + lane16], sc_arr[32 + lane16]};
        const uint8_t* sc_ptr = reinterpret_cast<const uint8_t*>(sc_u32);
        const uint4* qs_arr = reinterpret_cast<const uint4*>(tile + 256);
#pragma unroll
        for (int j64 = 0; j64 < 4; ++j64) {
          const uint4 q16 = qs_arr[j64 * 32 + lane];
          uint8_t sc0, m0, sc1, m1;
          get_scale_min_k4(2 * j64, sc_ptr, sc0, m0);
          get_scale_min_k4(2 * j64 + 1, sc_ptr, sc1, m1);
          {
            const half16_t b_own = dequant_q4k_16_u4(q16, d * sc0, dmin * m0, 0);
            const half16_t b_oth = shfl_xor16_half16(b_own);
            const int k_sub = k_base + j64 * 64;
            const half16_t a0 = load_a_frag_global(X, lane16, M, K, k_sub);
            const half16_t a1 = load_a_frag_global(X, lane16, M, K, k_sub + 16);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, is_hi ? b_oth : b_own, acc);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, is_hi ? b_own : b_oth, acc);
          }
          {
            const half16_t b_own = dequant_q4k_16_u4(q16, d * sc1, dmin * m1, 1);
            const half16_t b_oth = shfl_xor16_half16(b_own);
            const int k_sub = k_base + j64 * 64 + 32;
            const half16_t a0 = load_a_frag_global(X, lane16, M, K, k_sub);
            const half16_t a1 = load_a_frag_global(X, lane16, M, K, k_sub + 16);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, is_hi ? b_oth : b_own, acc);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, is_hi ? b_own : b_oth, acc);
          }
        }
      }
    } else if constexpr (QType == 13) {
      const uint8_t* w_grp = W + static_cast<size_t>(grp) * nb * 2816ULL;
      for (int kb = kb_begin; kb < kb_end; ++kb) {
        const int k_base = kb * 256;
        const uint8_t* tile = w_grp + static_cast<size_t>(kb) * 2816ULL;
        const uint32_t dm_u32 = reinterpret_cast<const uint32_t*>(tile)[lane16];
        const __half2 dm_h2 = *reinterpret_cast<const __half2*>(&dm_u32);
        const float d_raw = __half2float(__low2half(dm_h2));
        const float dmin_raw = __half2float(__high2half(dm_h2));
        const float d = isfinite(d_raw) ? d_raw : 0.0f;
        const float dmin = isfinite(dmin_raw) ? dmin_raw : 0.0f;
        const uint32_t* sc_arr = reinterpret_cast<const uint32_t*>(tile + 64);
        uint32_t sc_u32[3] = {sc_arr[lane16], sc_arr[16 + lane16], sc_arr[32 + lane16]};
        const uint8_t* sc_ptr = reinterpret_cast<const uint8_t*>(sc_u32);
        const uint4 qh_u4 = reinterpret_cast<const uint4*>(tile + 256)[lane];
        const uint4* qs_arr = reinterpret_cast<const uint4*>(tile + 768);
#pragma unroll
        for (int j64 = 0; j64 < 4; ++j64) {
          const uint4 q16 = qs_arr[j64 * 32 + lane];
          uint8_t sc0, m0, sc1, m1;
          get_scale_min_k4(2 * j64, sc_ptr, sc0, m0);
          get_scale_min_k4(2 * j64 + 1, sc_ptr, sc1, m1);
          {
            const half16_t b_own = dequant_affine_16<true>(
                q16, qh_u4, d * sc0, dmin * m0, 2 * j64);
            const half16_t b_oth = shfl_xor16_half16(b_own);
            const int k_sub = k_base + j64 * 64;
            const half16_t a0 = load_a_frag_global(X, lane16, M, K, k_sub);
            const half16_t a1 = load_a_frag_global(X, lane16, M, K, k_sub + 16);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, is_hi ? b_oth : b_own, acc);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, is_hi ? b_own : b_oth, acc);
          }
          {
            const half16_t b_own = dequant_affine_16<true>(
                q16, qh_u4, d * sc1, dmin * m1, 2 * j64 + 1);
            const half16_t b_oth = shfl_xor16_half16(b_own);
            const int k_sub = k_base + j64 * 64 + 32;
            const half16_t a0 = load_a_frag_global(X, lane16, M, K, k_sub);
            const half16_t a1 = load_a_frag_global(X, lane16, M, K, k_sub + 16);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, is_hi ? b_oth : b_own, acc);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, is_hi ? b_own : b_oth, acc);
          }
        }
      }
    } else if constexpr (QType == 14) {
      const uint8_t* w_grp = W + static_cast<size_t>(grp) * nb * 3360ULL;
      for (int kb = kb_begin; kb < kb_end; ++kb) {
        const int k_base = kb * 256;
        const uint8_t* tile = w_grp + static_cast<size_t>(kb) * 3360ULL;
        const float d_raw = __half2float(__ushort_as_half(
            reinterpret_cast<const uint16_t*>(tile)[lane16]));
        const float d = isfinite(d_raw) ? d_raw : 0.0f;
        const uint4 scu = reinterpret_cast<const uint4*>(tile + 32)[lane16];
        const uint4* qh_arr = reinterpret_cast<const uint4*>(tile + 288);
        const uint4* ql_arr = reinterpret_cast<const uint4*>(tile + 1312);
#pragma unroll
        for (int n128 = 0; n128 < 2; ++n128) {
          const uint4 qh_u4 = qh_arr[n128 * 32 + lane];
          const uint4 ql0_u4 = ql_arr[(n128 * 2 + 0) * 32 + lane];
          const uint4 ql1_u4 = ql_arr[(n128 * 2 + 1) * 32 + lane];
#pragma unroll
          for (int q_grp = 0; q_grp < 4; ++q_grp) {
            const uint4 ql_u4 = (q_grp & 1) ? ql1_u4 : ql0_u4;
            const int ql_shift = (q_grp >= 2) ? 4 : 0;
            const int qh_shift = 2 * q_grp;
            const uint32_t sc_w = (n128 == 0) ? ((q_grp < 2) ? scu.x : scu.y)
                                              : ((q_grp < 2) ? scu.z : scu.w);
            const int8_t sc_b = static_cast<int8_t>((sc_w >> (((q_grp & 1) * 16) + (is_hi * 8))) & 0xFFu);
            const float ds = d * static_cast<float>(sc_b);
            const int k_sub = k_base + n128 * 128 + q_grp * 32;
            const half16_t a0 = load_a_frag_global(X, lane16, M, K, k_sub);
            const half16_t a1 = load_a_frag_global(X, lane16, M, K, k_sub + 16);
            const half16_t b_own = dequant_q6k_16_u4(ql_u4, qh_u4, ds, ql_shift, qh_shift);
            const half16_t b_oth = shfl_xor16_half16(b_own);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, is_hi ? b_oth : b_own, acc);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, is_hi ? b_own : b_oth, acc);
          }
        }
      }
    }
  }
  return acc;
}

template <int QType>
__global__ void __launch_bounds__(32) gemm_wmma_tile16_f16_splitk_1wave_kernel(
    const uint8_t* __restrict__ W,
    const uint16_t* __restrict__ X,
    float* __restrict__ Y_part,
    int M, int N, int K) {
  const int lane = static_cast<int>(threadIdx.x);
  const int lane16 = lane & 15;
  const int is_hi = lane >> 4;
  const int grp = static_cast<int>(blockIdx.x);
  const int sk = static_cast<int>(blockIdx.z);
  const int n_row = grp * 16 + lane16;
  const float8_t acc = gemm_wmma_tile16_f16_splitk_1wave_accum<QType>(
      W, X, M, N, K, grp, sk, lane, lane16, is_hi);
  if (n_row < N) {
    const size_t part_stride = static_cast<size_t>(M) * static_cast<size_t>(N);
    float* out_sk = Y_part + static_cast<size_t>(sk) * part_stride;
#pragma unroll
    for (int vg = 0; vg < 8; ++vg) {
      const int gm = vg * 2 + is_hi;
      if (gm < M) {
        const float out_v = acc[vg];
        out_sk[static_cast<size_t>(gm) * N + n_row] = isfinite(out_v) ? out_v : 0.0f;
      }
    }
  }
}

template <int QTypeK, int QTypeV>
__global__ void __launch_bounds__(32) gemm_wmma_tile16_f16_kv_pair_splitk_1wave_kernel(
    const uint8_t* __restrict__ Wk,
    const uint8_t* __restrict__ Wv,
    const uint16_t* __restrict__ X,
    float* __restrict__ Yk_part,
    float* __restrict__ Yv_part,
    int M, int N, int K) {
  const int lane = static_cast<int>(threadIdx.x);
  const int lane16 = lane & 15;
  const int is_hi = lane >> 4;
  const int grp = static_cast<int>(blockIdx.x);
  const int is_v = static_cast<int>(blockIdx.y);
  const int sk = static_cast<int>(blockIdx.z);
  const int n_row = grp * 16 + lane16;
  const float8_t acc = (is_v == 0)
      ? gemm_wmma_tile16_f16_splitk_1wave_accum<QTypeK>(Wk, X, M, N, K, grp, sk, lane, lane16, is_hi)
      : gemm_wmma_tile16_f16_splitk_1wave_accum<QTypeV>(Wv, X, M, N, K, grp, sk, lane, lane16, is_hi);
  float* Y_part = (is_v == 0) ? Yk_part : Yv_part;
  if (n_row < N) {
    const size_t part_stride = static_cast<size_t>(M) * static_cast<size_t>(N);
    float* out_sk = Y_part + static_cast<size_t>(sk) * part_stride;
#pragma unroll
    for (int vg = 0; vg < 8; ++vg) {
      const int gm = vg * 2 + is_hi;
      if (gm < M) {
        const float out_v = acc[vg];
        out_sk[static_cast<size_t>(gm) * N + n_row] = isfinite(out_v) ? out_v : 0.0f;
      }
    }
  }
}

bool launch_gemm_wmma_tile16_f16_kv_pair_splitk_1wave(
    uint32_t qtype_k,
    uint32_t qtype_v,
    const uint8_t* d_wk,
    const uint8_t* d_wv,
    const uint16_t* d_x_f16,
    float* d_yk_part_f32,
    float* d_yv_part_f32,
    int M, int N, int K,
    hipStream_t stream) noexcept {
  if (d_wk == nullptr || d_wv == nullptr || d_x_f16 == nullptr ||
      d_yk_part_f32 == nullptr || d_yv_part_f32 == nullptr ||
      M <= 0 || M > 16 || N <= 0 || K <= 0 || (K & 255) != 0) {
    return false;
  }
  const dim3 grid(static_cast<unsigned int>((N + 15) / 16), 2u,
                  static_cast<unsigned int>(kKvPairPartSplitK));
  const uint32_t key = (qtype_k << 8) | qtype_v;
  switch (key) {
    case (12U << 8) | 12U:
      gemm_wmma_tile16_f16_kv_pair_splitk_1wave_kernel<12, 12><<<grid, 32, 0, stream>>>(
          d_wk, d_wv, d_x_f16, d_yk_part_f32, d_yv_part_f32, M, N, K);
      return true;
    case (12U << 8) | 13U:
      gemm_wmma_tile16_f16_kv_pair_splitk_1wave_kernel<12, 13><<<grid, 32, 0, stream>>>(
          d_wk, d_wv, d_x_f16, d_yk_part_f32, d_yv_part_f32, M, N, K);
      return true;
    case (12U << 8) | 14U:
      gemm_wmma_tile16_f16_kv_pair_splitk_1wave_kernel<12, 14><<<grid, 32, 0, stream>>>(
          d_wk, d_wv, d_x_f16, d_yk_part_f32, d_yv_part_f32, M, N, K);
      return true;
    case (13U << 8) | 12U:
      gemm_wmma_tile16_f16_kv_pair_splitk_1wave_kernel<13, 12><<<grid, 32, 0, stream>>>(
          d_wk, d_wv, d_x_f16, d_yk_part_f32, d_yv_part_f32, M, N, K);
      return true;
    case (13U << 8) | 13U:
      gemm_wmma_tile16_f16_kv_pair_splitk_1wave_kernel<13, 13><<<grid, 32, 0, stream>>>(
          d_wk, d_wv, d_x_f16, d_yk_part_f32, d_yv_part_f32, M, N, K);
      return true;
    case (13U << 8) | 14U:
      gemm_wmma_tile16_f16_kv_pair_splitk_1wave_kernel<13, 14><<<grid, 32, 0, stream>>>(
          d_wk, d_wv, d_x_f16, d_yk_part_f32, d_yv_part_f32, M, N, K);
      return true;
    case (14U << 8) | 12U:
      gemm_wmma_tile16_f16_kv_pair_splitk_1wave_kernel<14, 12><<<grid, 32, 0, stream>>>(
          d_wk, d_wv, d_x_f16, d_yk_part_f32, d_yv_part_f32, M, N, K);
      return true;
    case (14U << 8) | 13U:
      gemm_wmma_tile16_f16_kv_pair_splitk_1wave_kernel<14, 13><<<grid, 32, 0, stream>>>(
          d_wk, d_wv, d_x_f16, d_yk_part_f32, d_yv_part_f32, M, N, K);
      return true;
    case (14U << 8) | 14U:
      gemm_wmma_tile16_f16_kv_pair_splitk_1wave_kernel<14, 14><<<grid, 32, 0, stream>>>(
          d_wk, d_wv, d_x_f16, d_yk_part_f32, d_yv_part_f32, M, N, K);
      return true;
    default:
      return false;
  }
}

bool launch_gemm_wmma_tile16_f16_splitk_1wave(
    uint32_t qtype,
    const uint8_t* d_w,
    const uint16_t* d_x_f16,
    float* d_y_part_f32,
    int M, int N, int K,
    hipStream_t stream) noexcept {
  if (d_w == nullptr || d_x_f16 == nullptr || d_y_part_f32 == nullptr ||
      M <= 0 || M > 16 || N <= 0 || K <= 0 || (K & 255) != 0) {
    return false;
  }
  const dim3 grid(static_cast<unsigned int>((N + 15) / 16), 1u,
                  static_cast<unsigned int>(kKvPairPartSplitK));
  if (qtype == 12U) {
    gemm_wmma_tile16_f16_splitk_1wave_kernel<12><<<grid, 32, 0, stream>>>(
        d_w, d_x_f16, d_y_part_f32, M, N, K);
    return true;
  }
  if (qtype == 13U) {
    gemm_wmma_tile16_f16_splitk_1wave_kernel<13><<<grid, 32, 0, stream>>>(
        d_w, d_x_f16, d_y_part_f32, M, N, K);
    return true;
  }
  if (qtype == 14U) {
    gemm_wmma_tile16_f16_splitk_1wave_kernel<14><<<grid, 32, 0, stream>>>(
        d_w, d_x_f16, d_y_part_f32, M, N, K);
    return true;
  }
  return false;
}

// Next-Gen RX 7800 XT (gfx1101) Tracks #1, #3, #6, #7 live launchers
void launch_nextgen_mx_q8k_quantize_f32(
    const float* d_x_f32,
    strata::glimmer::nextgen::mx_q8k::MxQ8KBlock256* d_out_blocks,
    int M, int K, hipStream_t stream) noexcept {
  if (!d_x_f32 || !d_out_blocks || M <= 0 || K <= 0 || (K & 255) != 0) return;
  const dim3 grid(static_cast<unsigned int>(K / 256), static_cast<unsigned int>(M), 1u);
  strata::glimmer::nextgen::mx_q8k::glimmer_mx_q8k_quantize_f32_kernel<<<grid, 32, 0, stream>>>(
      d_x_f32, d_out_blocks, M, K);
}

void launch_nextgen_wmma_gqa16_verify(
    const _Float16* d_q_f16,
    const _Float16* d_k_cache,
    const _Float16* d_v_cache,
    const uint32_t* d_tree_mask,
    float* d_out_f32,
    int M, int kv_len, int kv_cap, int kv_base_pos, float attn_scale,
    hipStream_t stream) noexcept {
  if (!d_q_f16 || !d_k_cache || !d_v_cache || !d_out_f32 || M <= 0 || kv_len <= 0 || kv_cap <= 0) return;
  const dim3 grid(2u, static_cast<unsigned int>((M + 7) / 8), 1u);
  strata::glimmer::nextgen::wmma_gqa16::glimmer_wmma_gqa16_verify_attn_kernel<<<grid, 256, 0, stream>>>(
      d_q_f16, d_k_cache, d_v_cache, d_tree_mask, d_out_f32,
      M, kv_len, kv_cap, kv_base_pos, attn_scale);
}

void launch_nextgen_build_cuboid_pages16(
    const _Float16* d_k_cache,
    strata::glimmer::nextgen::pf64_cuboid::Fp8CuboidPage16* d_pages,
    float* d_page_scales,
    int kv_len, hipStream_t stream) noexcept {
  if (!d_k_cache || !d_pages || !d_page_scales || kv_len <= 0) return;
  const dim3 grid(static_cast<unsigned int>((kv_len + 15) / 16), 2u, 1u);
  strata::glimmer::nextgen::pf64_cuboid::glimmer_build_cuboid_pages16_kernel<<<grid, 128, 0, stream>>>(
      d_k_cache, d_pages, d_page_scales, kv_len);
}

void launch_nextgen_pf64_fa2_cuboid_prefill(
    const _Float16* d_q_f16,
    const _Float16* d_k_cache,
    const _Float16* d_v_cache,
    const strata::glimmer::nextgen::pf64_cuboid::Fp8CuboidPage16* d_pages,
    const float* d_page_scales,
    float* d_out_f32,
    int M, int kv_len, int q_base_pos, float attn_scale, float prune_tau,
    hipStream_t stream) noexcept {
  if (!d_q_f16 || !d_k_cache || !d_v_cache || !d_out_f32 || M <= 0 || kv_len <= 0) return;
  const dim3 grid(32u, static_cast<unsigned int>((M + 63) / 64), 1u);
  strata::glimmer::nextgen::pf64_cuboid::glimmer_pf64_fa2_cuboid_prefill_kernel<<<grid, 128, 0, stream>>>(
      d_q_f16, d_k_cache, d_v_cache, d_pages, d_page_scales, d_out_f32,
      M, kv_len, q_base_pos, attn_scale, prune_tau);
}

void launch_nextgen_tree32_lockstep_splitrow_f16(
    const _Float16* d_x_f16,
    const _Float16* d_w_f16,
    float* d_y_f32,
    int M, int N, int K, hipStream_t stream) noexcept {
  if (!d_x_f16 || !d_w_f16 || !d_y_f32 || M <= 0 || M > 32 || N <= 0 || K <= 0) return;
  const dim3 grid(static_cast<unsigned int>((N + 63) / 64), 1u, 1u);
  strata::glimmer::nextgen::tree32_lockstep::glimmer_tree32_lockstep_splitrow_f16_kernel<<<grid, 256, 0, stream>>>(
      d_x_f16, d_w_f16, d_y_f32, M, N, K);
}

#if defined(STRATA_NATIVE_KFD_ONLY)
#include "glimmer_df2_wave_b_gfx1101.hpp"
#include "glimmer_lmhead_screen_gfx1101.hpp"
#endif

}  // namespace strata::glimmer::df2_hip
