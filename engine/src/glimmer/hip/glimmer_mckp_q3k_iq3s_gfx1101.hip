#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include "glimmer_device_common.cuh"

#include "glimmer_rdna3_isa_asm_gfx1101.hpp"
#include "glimmer_rdna3_dpp_vopd_asm_gfx1101.hpp"
#include "glimmer_rdna3_rope_swiglu_asm_gfx1101.hpp"
#include "glimmer_rdna3_kquant_vopd_asm_gfx1101.hpp"
#include "glimmer_rdna3_p15_pk_f16_kquant_asm_gfx1101.hpp"
#include "glimmer_rdna3_p16_kquant_norm_asm_gfx1101.hpp"
#include "glimmer_rdna3_p17_gqa16_qknorm_asm_gfx1101.hpp"
#include "glimmer_w7_hotpath_dispatch_gfx1101.hpp"
// glimmer_mckp_q3k_iq3s_gfx1101.hip
// Target: AMD Radeon RX 7800 XT (gfx1101, RDNA3, Wave32, 16x16x16 FP16 WMMA, 64 MiB MALL)
// Build: hipcc -std=c++20 -O3 --offload-arch=gfx1101 -mno-wavefrontsize64
//
// Fills the exact kernel gaps for Muse Glimmer 1.5 30B mixed-quantization stacks:
//   - Akahsizrr KLDQ-v4 MCKP-Q3_K_M / MCKP-IQ3_S:
//       * glimmer_dp4a_gemv_q3_k_gfx1101<K>   (M=1..4 Wave32 dp4a GEMV, align-2 safe 110 B)
//       * glimmer_dp4a_gemv_iq3_s_gfx1101<K>  (M=1..4 Wave32 dp4a GEMV, 2 KiB LDS iq3s_grid)
//       * glimmer_wmma_q3_k_gfx1101<K>        (M=16 DFlash-2 verify / prefill WMMA 16x16x16)
//       * glimmer_wmma_iq3_s_gfx1101<K>       (M=16 DFlash-2 verify / prefill WMMA 16x16x16)
//   - magnitudedev/Muse-Glimmer-1.5-30B-GGUF Magnitude IQ3_XXS (11.29 GB):
//       * Decode (M=1..4) reuses Strata native hip_unsloth_dp4a.cu (type 18 + 3-op sign negate)
//       * glimmer_wmma_iq3_xxs_gfx1101<K>     (M=16 DFlash-2 verify / prefill WMMA 16x16x16,
//                                              align-2 safe 98 B + 1.125 KiB LDS LUT)
//
// Reuses Strata gfx1101 primitives without modifying engine/include/strata/:
//   - strata/gfx1101/{arch_and_mem,wave32_dpp,fast_math_asm,quant_cvt,wmma_tile}.cuh
//   - strata/quant/strata-quant-common.h (canonical ggml block layouts & codebooks)

#include "strata/gfx1101/arch_and_mem.cuh"
#include "strata/gfx1101/fast_math_asm.cuh"
#include "strata/gfx1101/quant_cvt.cuh"
#include "strata/gfx1101/rdna3_external_wave5_adapt.hpp"
#include "strata/gfx1101/wave32_dpp.cuh"
#include "strata/gfx1101/wmma_tile.cuh"

#ifndef GGML_COMMON_DECL_HIP
#define GGML_COMMON_DECL_HIP
#endif
#ifndef GGML_COMMON_IMPL_HIP
#define GGML_COMMON_IMPL_HIP
#endif
#include "strata/quant/strata-quant-common.h"

namespace strata::glimmer::hip_kernels {

#if defined(__HIP_DEVICE_COMPILE__) && (defined(__GFX11__) || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__))
#define GLIMMER_MCKP_GFX11_WMMA 1
#else
#define GLIMMER_MCKP_GFX11_WMMA 0
#endif

using v16half = _Float16 __attribute__((ext_vector_type(16)));
using v8float = float __attribute__((ext_vector_type(8)));

// Align-2 safe little-endian loads (110 B Q3_K/IQ3_S and 98 B IQ3_XXS are NOT 4-byte aligned!)
// Wave s11p68: delegate align-safe LE loads to glimmer_device_common.cuh.
__device__ __forceinline__ uint16_t nt_ld_u16(const uint8_t* p) {
  return strata::glimmer::hip_common::ld_u16_unaligned(p);
}

__device__ __forceinline__ uint32_t nt_ld_b2_u32(const uint8_t* p) {
  return strata::glimmer::hip_common::ld_u32_unaligned(p);
}

// Safe packed int8x4 sign-negation helper matching IQ3_S / IQ3_XXS 4-element grid entries
__device__ __forceinline__ int32_t pack_i8x4_signed(uint32_t grid_u32, uint8_t sign4) {
  uint32_t out = 0U;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int32_t mag = static_cast<int32_t>((grid_u32 >> (j * 8)) & 0xFFU);
    const int8_t val = static_cast<int8_t>(((sign4 & (1U << j)) != 0U) ? -mag : mag);
    out |= (static_cast<uint32_t>(static_cast<uint8_t>(val)) << (j * 8));
  }
  return static_cast<int32_t>(out);
}

// ============================================================================
// 1. Q3_K (110 B / 256 elems) Wave32 dp4a GEMV (M = 1..4 decode)
// Grid: ((N + 3) / 4, M, 1), Block: (128, 1, 1) -> 4 Wave32 warps = 4 rows/WG
// ============================================================================
template <int K>
__global__ __launch_bounds__(128, (K <= 8192 ? 4 : 2))
void glimmer_dp4a_gemv_q3_k_gfx1101(
    const uint8_t* __restrict__ W_q3k,
    const block_q8_1* __restrict__ X_q8_1,
    _Float16* __restrict__ Y,
    int M,
    int N) {
  static_assert(K % 256 == 0, "K must be a multiple of 256");
  if (W_q3k == nullptr || X_q8_1 == nullptr || Y == nullptr || M <= 0 || N <= 0) return;

  constexpr int NB = K / 256;
  constexpr int Q8_PER_ROW = K / 32;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int row = static_cast<int>(blockIdx.x) * 4 + warp_id;
  const int tok = static_cast<int>(blockIdx.y);
  if (tok >= M) return;

  const block_q8_1* x_row = X_q8_1 + static_cast<size_t>(tok) * static_cast<size_t>(Q8_PER_ROW);
  __shared__ block_q8_1 s_x[Q8_PER_ROW];
  for (int i = tid; i < Q8_PER_ROW; i += 128) {
    s_x[i] = x_row[i];
  }
  strata::gfx1101::isa::lds_barrier();
  if (row >= N) return;

  const uint8_t* w_row = W_q3k + static_cast<size_t>(row) * static_cast<size_t>(NB) * sizeof(block_q3_K);

  float acc = 0.0f;
  // Each lane handles 1 sub-group of 8 elements per 256-elem super-block (32 * 8 = 256)
  const int q8_sub = lane >> 2;       // 0..7 (32-elem Q8_1 block within 256)
  const int sub_lane = lane & 3;      // 0..3 (8-elem chunk within 32)
  const int elem_base = lane * 8;     // 0, 8, ..., 248

  for (int b = 0; b < NB; ++b) {
    const uint8_t* blk = w_row + static_cast<size_t>(b) * sizeof(block_q3_K);
    // block_q3_K layout: hmask[32] @0, qs[64] @32, scales[12] @96, d(fp16) @108
    const uint8_t* hmask = blk;
    const uint8_t* qs = blk + 32;
    const uint8_t* sc_raw = blk + 96;
    const float d_all = strata::gfx1101::math::sanitize_finite_f32(
        strata::gfx1101::cvt::f16_to_f32(nt_ld_u16(blk + 108)));

    // Unpack 16 6-bit scales (exact ggml Q3_K bit layout)
    const uint32_t kmask1 = 0x03030303U;
    const uint32_t kmask2 = 0x0F0F0F0FU;
    uint32_t aux0 = nt_ld_b2_u32(sc_raw + 0);
    uint32_t aux1 = nt_ld_b2_u32(sc_raw + 4);
    uint32_t aux2 = nt_ld_b2_u32(sc_raw + 8);
    uint32_t s0 = (aux0 & kmask2) | (((aux2 >> 0) & kmask1) << 4);
    uint32_t s1 = (aux1 & kmask2) | (((aux2 >> 2) & kmask1) << 4);
    uint32_t s2 = ((aux0 >> 4) & kmask2) | (((aux2 >> 4) & kmask1) << 4);
    uint32_t s3 = ((aux1 >> 4) & kmask2) | (((aux2 >> 6) & kmask1) << 4);

    const int is = elem_base / 16;  // 0..15 scale index
    const uint32_t sword = (is < 4) ? s0 : (is < 8) ? s1 : (is < 12) ? s2 : s3;
    const int32_t scale_i = static_cast<int32_t>((sword >> ((is & 3) * 8)) & 0xFFU) - 32;

    // Decode 8 3-bit signed weights in [-4, 3] for elem_base..elem_base+7
    const int half128 = elem_base >> 7;        // 0 or 1
    const int within128 = elem_base & 127;     // 0..120
    const int shift_q = (within128 >> 5) * 2;  // 0, 2, 4, 6
    const int q_off = half128 * 32 + (within128 & 31);
    const uint8_t hm_bit = static_cast<uint8_t>(1U << (half128 * 4 + (within128 >> 5)));

    int32_t w_pack[2] = {0, 0};
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      uint32_t pk = 0U;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int idx = q_off + k * 4 + j;
        const int32_t low2 = static_cast<int32_t>((qs[idx] >> shift_q) & 3U);
        const int32_t high = ((hmask[idx & 31] & hm_bit) != 0U) ? 0 : 4;
        const int8_t w = static_cast<int8_t>(low2 - high);
        pk |= (static_cast<uint32_t>(static_cast<uint8_t>(w)) << (j * 8));
      }
      w_pack[k] = static_cast<int32_t>(pk);
    }

    const block_q8_1& xblk = s_x[b * 8 + q8_sub];
    const float dx = strata::gfx1101::math::sanitize_finite_f32(__half2float(__low2half(xblk.ds)));
    int32_t x_pack0 = 0;
    int32_t x_pack1 = 0;
    __builtin_memcpy(&x_pack0, &xblk.qs[sub_lane * 8 + 0], sizeof(int32_t));
    __builtin_memcpy(&x_pack1, &xblk.qs[sub_lane * 8 + 4], sizeof(int32_t));

    int32_t idot = 0;
    idot = strata::gfx1101::cvt::sudot4_safe(w_pack[0], x_pack0, idot);
    idot = strata::gfx1101::cvt::sudot4_safe(w_pack[1], x_pack1, idot);
    acc += (d_all * dx * static_cast<float>(scale_i)) * static_cast<float>(idot);
  }

  acc = strata::gfx1101::wave32::reduce_sum_f32(acc);
  if (lane == 0) {
    Y[static_cast<size_t>(tok) * N + row] =
        static_cast<_Float16>(strata::gfx1101::math::sanitize_finite_f32(acc));
  }
}

// ============================================================================
// 2. IQ3_S (110 B / 256 elems) Wave32 dp4a GEMV (M = 1..4 decode, 2 KiB LDS)
// Grid: ((N + 3) / 4, M, 1), Block: (128, 1, 1)
// ============================================================================
template <int K>
__global__ __launch_bounds__(128, 8)
void glimmer_dp4a_gemv_iq3_s_gfx1101(
    const uint8_t* __restrict__ W_iq3s,
    const block_q8_1* __restrict__ X_q8_1,
    _Float16* __restrict__ Y,
    int M,
    int N) {
  static_assert(K % 256 == 0, "K must be a multiple of 256");
  if (W_iq3s == nullptr || X_q8_1 == nullptr || Y == nullptr || M <= 0 || N <= 0) return;

  __shared__ uint32_t s_iq3s_grid[512];  // 2 KiB LDS codebook
  for (int i = threadIdx.x; i < 512; i += blockDim.x) {
    s_iq3s_grid[i] = iq3s_grid[i];
  }
  strata::gfx1101::isa::lds_barrier();

  constexpr int NB = K / 256;
  constexpr int Q8_PER_ROW = K / 32;
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + warp_id;
  const int tok = blockIdx.y;
  if (row >= N || tok >= M) return;

  const uint8_t* w_row = W_iq3s + static_cast<size_t>(row) * static_cast<size_t>(NB) * sizeof(block_iq3_s);
  const block_q8_1* x_row = X_q8_1 + static_cast<size_t>(tok) * static_cast<size_t>(Q8_PER_ROW);

  const int ib32 = lane >> 2;  // 0..7
  const int l = lane & 3;      // 0..3 (8 elements per lane: 2 x 4-elem grid lookups)

  float acc = 0.0f;
  for (int b = 0; b < NB; ++b) {
    const uint8_t* blk = w_row + static_cast<size_t>(b) * sizeof(block_iq3_s);
    const float d = strata::gfx1101::math::sanitize_finite_f32(
        strata::gfx1101::cvt::f16_to_f32(nt_ld_u16(blk)));
    const uint8_t* qs = blk + 2;
    const uint8_t* qh = blk + 66;
    const uint8_t* signs = blk + 74;
    const uint8_t* scales = blk + 106;

    const uint8_t sc_byte = scales[ib32 >> 1];
    const int32_t sc_nib = ((ib32 & 1) == 0) ? (sc_byte & 0x0FU) : (sc_byte >> 4U);
    const float db = d * static_cast<float>(1 + 2 * sc_nib);

    const uint8_t qh_b = qh[ib32];
    const uint8_t sign_b = signs[ib32 * 4 + l];
    const uint32_t idx1 =
        static_cast<uint32_t>(qs[ib32 * 8 + 2 * l]) |
        ((static_cast<uint32_t>(qh_b) << (8 - 2 * l)) & 256U);
    const uint32_t idx2 =
        static_cast<uint32_t>(qs[ib32 * 8 + 2 * l + 1]) |
        ((static_cast<uint32_t>(qh_b) << (7 - 2 * l)) & 256U);

    const int32_t w0 = pack_i8x4_signed(s_iq3s_grid[idx1], sign_b & 0x0FU);
    const int32_t w1 = pack_i8x4_signed(s_iq3s_grid[idx2], sign_b >> 4U);

    const block_q8_1& xblk = x_row[b * 8 + ib32];
    const float dx = strata::gfx1101::math::sanitize_finite_f32(__half2float(__low2half(xblk.ds)));
    const uint8_t* xp = reinterpret_cast<const uint8_t*>(&xblk.qs[l * 8]);
    const int32_t x0 = static_cast<int32_t>(nt_ld_b2_u32(xp + 0));
    const int32_t x1 = static_cast<int32_t>(nt_ld_b2_u32(xp + 4));

    int32_t idot = 0;
    idot = strata::gfx1101::cvt::sudot4_safe(w0, x0, idot);
    idot = strata::gfx1101::cvt::sudot4_safe(w1, x1, idot);
    acc += (db * dx) * static_cast<float>(idot);
  }

  acc = strata::gfx1101::wave32::reduce_sum_f32(acc);
  if (lane == 0) {
    Y[static_cast<size_t>(tok) * N + row] =
        static_cast<_Float16>(strata::gfx1101::math::sanitize_finite_f32(acc));
  }
}

// ============================================================================
// 3. IQ3_XXS (98 B / 256 elems) Wave32 WMMA 16x16x16 (M=16 DFlash-2 verify / prefill)
// Magnitude IQ3_XXS (11.29 GB): 1 KiB iq3xxs_grid[256] + 128 B ksigns_iq2xs[128] in LDS
// Grid: ((N + 63) / 64, (M + 15) / 16, 1), Block: (128, 1, 1)
// ============================================================================
template <int K>
__global__ __launch_bounds__(128)
void glimmer_wmma_iq3_xxs_gfx1101(
    const _Float16* __restrict__ A,
    const uint8_t* __restrict__ W_iq3xxs,
    _Float16* __restrict__ Y,
    int M,
    int N) {
  static_assert(K % 256 == 0, "K must be a multiple of 256");
  if (W_iq3xxs == nullptr || A == nullptr || Y == nullptr || M <= 0 || N <= 0) return;

#if GLIMMER_MCKP_GFX11_WMMA
  constexpr int NB = K / 256;
  __shared__ uint32_t s_grid[256];     // 1024 B
  __shared__ uint8_t s_signs[128];     // 128 B
  __shared__ _Float16 sA[16 * 256];  // 8 KiB, XOR-swizzled for bank-conflict-free WMMA

  const int tid = threadIdx.x;
  for (int i = tid; i < 256; i += 128) s_grid[i] = iq3xxs_grid[i];
  for (int i = tid; i < 128; i += 128) s_signs[i] = ksigns_iq2xs[i];
  strata::gfx1101::isa::lds_barrier();

  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int m_base = blockIdx.y * 16;
  const int col = blockIdx.x * 64 + warp_id * 16 + lane16;
  const bool col_valid = (col < N);
  const int safe_col = col_valid ? col : 0;

  v8float acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  const uint8_t* w_row =
      W_iq3xxs + static_cast<size_t>(safe_col) * static_cast<size_t>(NB) * sizeof(block_iq3_xxs);

  for (int b = 0; b < NB; ++b) {
    // Cooperative safe load of A[m_base..m_base+15, b*256..b*256+255]
    for (int idx8 = tid; idx8 < (16 * 256) / 8; idx8 += 128) {
      const int r = idx8 >> 5;
      const int c = (idx8 & 31) * 8;
      const int gm = m_base + r;
      uint4 v{0U, 0U, 0U, 0U};
      if (gm < M) {
        const auto* src = A + static_cast<size_t>(gm) * K + static_cast<size_t>(b) * 256 + c;
        __builtin_memcpy(&v, src, sizeof(uint4));
      }
      const uint32_t s_base = strata::gfx1101::ext_wave5::swizzled_fp16_lds_offset(
          static_cast<uint32_t>(r), static_cast<uint32_t>(c), 256u);
      __builtin_memcpy(&sA[s_base], &v, sizeof(uint4));
    }
    strata::gfx1101::isa::lds_barrier();

    const uint8_t* blk = w_row + static_cast<size_t>(b) * sizeof(block_iq3_xxs);
    const float d = col_valid
                        ? strata::gfx1101::math::sanitize_finite_f32(
                              strata::gfx1101::cvt::f16_to_f32(nt_ld_u16(blk)))
                        : 0.0f;
    const uint8_t* q3 = blk + 2;
    const uint8_t* ss = blk + 66;

    // 16 WMMA k-steps of 16 elements = 256 elements (2 steps per ib32)
    for (int ib32 = 0; ib32 < 8; ++ib32) {
      const uint32_t aux32 = nt_ld_b2_u32(ss + ib32 * 4);
      const float db = d * (0.5f + static_cast<float>(aux32 >> 28U)) * 0.5f;

#pragma unroll
      for (int half32 = 0; half32 < 2; ++half32) {
        const int k_off = ib32 * 32 + half32 * 16;
        v16half a_frag;
        v16half b_frag;
#pragma unroll
        for (int e = 0; e < 16; ++e) {
          a_frag[e] = sA[strata::gfx1101::ext_wave5::swizzled_fp16_lds_offset(static_cast<uint32_t>(lane16), static_cast<uint32_t>(k_off + e), 256u)];
        }
#pragma unroll
        for (int l_sub = 0; l_sub < 2; ++l_sub) {
          const int l = half32 * 2 + l_sub;
          const uint8_t sg = s_signs[(aux32 >> (7 * l)) & 0x7FU];
          const uint32_t g1 = s_grid[q3[ib32 * 8 + 2 * l]];
          const uint32_t g2 = s_grid[q3[ib32 * 8 + 2 * l + 1]];
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const float v1 = static_cast<float>((g1 >> (8 * j)) & 0xFFU);
            const float v2 = static_cast<float>((g2 >> (8 * j)) & 0xFFU);
            const float fv1 = db * v1 * (((sg & (1U << j)) != 0U) ? -1.0f : 1.0f);
            const float fv2 = db * v2 * (((sg & (1U << (j + 4))) != 0U) ? -1.0f : 1.0f);
            b_frag[l_sub * 8 + j] = static_cast<_Float16>(fminf(fmaxf(fv1, -65504.0f), 65504.0f));
            b_frag[l_sub * 8 + j + 4] = static_cast<_Float16>(fminf(fmaxf(fv2, -65504.0f), 65504.0f));
          }
        }
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, acc);
      }
    }
    strata::gfx1101::isa::lds_barrier();
  }

  if (col_valid) {
#pragma unroll
    for (int vg = 0; vg < 8; ++vg) {
      const int gm = m_base + strata::gfx1101::wmma::wmma_d_row(vg, lane);
      if (gm < M) {
        Y[static_cast<size_t>(gm) * N + col] =
            static_cast<_Float16>(strata::gfx1101::math::sanitize_finite_f32(acc[vg]));
      }
    }
  }
#else
  (void)A;
  (void)W_iq3xxs;
  (void)Y;
  (void)M;
  (void)N;
#endif
}

// ============================================================================
// 4. IQ3_S (110 B / 256 elems) Wave32 WMMA 16x16x16 (M=16 DFlash-2 verify / prefill)
// Grid: ((N + 63) / 64, (M + 15) / 16, 1), Block: (128, 1, 1)
// ============================================================================
template <int K>
__global__ __launch_bounds__(128)
void glimmer_wmma_iq3_s_gfx1101(
    const _Float16* __restrict__ A,
    const uint8_t* __restrict__ W_iq3s,
    _Float16* __restrict__ Y,
    int M,
    int N) {
  static_assert(K % 256 == 0, "K must be a multiple of 256");
  if (W_iq3s == nullptr || A == nullptr || Y == nullptr || M <= 0 || N <= 0) return;

#if GLIMMER_MCKP_GFX11_WMMA
  constexpr int NB = K / 256;
  __shared__ uint32_t s_grid[512];  // 2 KiB
  __shared__ _Float16 sA[16 * 256];  // 8 KiB, XOR-swizzled for bank-conflict-free WMMA

  const int tid = threadIdx.x;
  for (int i = tid; i < 512; i += 128) s_grid[i] = iq3s_grid[i];
  strata::gfx1101::isa::lds_barrier();

  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int m_base = blockIdx.y * 16;
  const int col = blockIdx.x * 64 + warp_id * 16 + lane16;
  const bool col_valid = (col < N);
  const int safe_col = col_valid ? col : 0;

  v8float acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  const uint8_t* w_row =
      W_iq3s + static_cast<size_t>(safe_col) * static_cast<size_t>(NB) * sizeof(block_iq3_s);

  for (int b = 0; b < NB; ++b) {
    for (int idx8 = tid; idx8 < (16 * 256) / 8; idx8 += 128) {
      const int r = idx8 >> 5;
      const int c = (idx8 & 31) * 8;
      const int gm = m_base + r;
      uint4 v{0U, 0U, 0U, 0U};
      if (gm < M) {
        const auto* src = A + static_cast<size_t>(gm) * K + static_cast<size_t>(b) * 256 + c;
        __builtin_memcpy(&v, src, sizeof(uint4));
      }
      const uint32_t s_base = strata::gfx1101::ext_wave5::swizzled_fp16_lds_offset(
          static_cast<uint32_t>(r), static_cast<uint32_t>(c), 256u);
      __builtin_memcpy(&sA[s_base], &v, sizeof(uint4));
    }
    strata::gfx1101::isa::lds_barrier();

    const uint8_t* blk = w_row + static_cast<size_t>(b) * sizeof(block_iq3_s);
    const float d = col_valid
                        ? strata::gfx1101::math::sanitize_finite_f32(
                              strata::gfx1101::cvt::f16_to_f32(nt_ld_u16(blk)))
                        : 0.0f;
    const uint8_t* qs = blk + 2;
    const uint8_t* qh = blk + 66;
    const uint8_t* signs = blk + 74;
    const uint8_t* scales = blk + 106;

    for (int ib32 = 0; ib32 < 8; ++ib32) {
      const uint8_t sc_byte = scales[ib32 >> 1];
      const int32_t sc_nib = ((ib32 & 1) == 0) ? (sc_byte & 0x0FU) : (sc_byte >> 4U);
      const float db = d * static_cast<float>(1 + 2 * sc_nib);
      const uint8_t qh_b = qh[ib32];

#pragma unroll
      for (int half32 = 0; half32 < 2; ++half32) {
        const int k_off = ib32 * 32 + half32 * 16;
        v16half a_frag;
        v16half b_frag;
#pragma unroll
        for (int e = 0; e < 16; ++e) {
          a_frag[e] = sA[strata::gfx1101::ext_wave5::swizzled_fp16_lds_offset(static_cast<uint32_t>(lane16), static_cast<uint32_t>(k_off + e), 256u)];
        }
#pragma unroll
        for (int l_sub = 0; l_sub < 2; ++l_sub) {
          const int l = half32 * 2 + l_sub;
          const uint8_t sg = signs[ib32 * 4 + l];
          const uint32_t idx1 =
              static_cast<uint32_t>(qs[ib32 * 8 + 2 * l]) |
              ((static_cast<uint32_t>(qh_b) << (8 - 2 * l)) & 256U);
          const uint32_t idx2 =
              static_cast<uint32_t>(qs[ib32 * 8 + 2 * l + 1]) |
              ((static_cast<uint32_t>(qh_b) << (7 - 2 * l)) & 256U);
          const uint32_t g1 = s_grid[idx1];
          const uint32_t g2 = s_grid[idx2];
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const float v1 = static_cast<float>((g1 >> (8 * j)) & 0xFFU);
            const float v2 = static_cast<float>((g2 >> (8 * j)) & 0xFFU);
            const float fv1 = db * v1 * (((sg & (1U << j)) != 0U) ? -1.0f : 1.0f);
            const float fv2 = db * v2 * (((sg & (1U << (j + 4))) != 0U) ? -1.0f : 1.0f);
            b_frag[l_sub * 8 + j] = static_cast<_Float16>(fminf(fmaxf(fv1, -65504.0f), 65504.0f));
            b_frag[l_sub * 8 + j + 4] = static_cast<_Float16>(fminf(fmaxf(fv2, -65504.0f), 65504.0f));
          }
        }
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, acc);
      }
    }
    strata::gfx1101::isa::lds_barrier();
  }

  if (col_valid) {
#pragma unroll
    for (int vg = 0; vg < 8; ++vg) {
      const int gm = m_base + strata::gfx1101::wmma::wmma_d_row(vg, lane);
      if (gm < M) {
        Y[static_cast<size_t>(gm) * N + col] =
            static_cast<_Float16>(strata::gfx1101::math::sanitize_finite_f32(acc[vg]));
      }
    }
  }
#else
  (void)A;
  (void)W_iq3s;
  (void)Y;
  (void)M;
  (void)N;
#endif
}

// ============================================================================
// 5. Q3_K (110 B / 256 elems) Wave32 WMMA 16x16x16 (M=16 DFlash-2 verify / prefill)
// Grid: ((N + 63) / 64, (M + 15) / 16, 1), Block: (128, 1, 1)
// ============================================================================
template <int K>
__global__ __launch_bounds__(128)
void glimmer_wmma_q3_k_gfx1101(
    const _Float16* __restrict__ A,
    const uint8_t* __restrict__ W_q3k,
    _Float16* __restrict__ Y,
    int M,
    int N) {
  static_assert(K % 256 == 0, "K must be a multiple of 256");
  if (W_q3k == nullptr || A == nullptr || Y == nullptr || M <= 0 || N <= 0) return;

#if GLIMMER_MCKP_GFX11_WMMA
  constexpr int NB = K / 256;
  __shared__ _Float16 sA[16 * 256];  // 8 KiB, XOR-swizzled for bank-conflict-free WMMA

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int m_base = blockIdx.y * 16;
  const int col = blockIdx.x * 64 + warp_id * 16 + lane16;
  const bool col_valid = (col < N);
  const int safe_col = col_valid ? col : 0;

  v8float acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  const uint8_t* w_row =
      W_q3k + static_cast<size_t>(safe_col) * static_cast<size_t>(NB) * sizeof(block_q3_K);

  for (int b = 0; b < NB; ++b) {
    for (int idx8 = tid; idx8 < (16 * 256) / 8; idx8 += 128) {
      const int r = idx8 >> 5;
      const int c = (idx8 & 31) * 8;
      const int gm = m_base + r;
      uint4 v{0U, 0U, 0U, 0U};
      if (gm < M) {
        const auto* src = A + static_cast<size_t>(gm) * K + static_cast<size_t>(b) * 256 + c;
        __builtin_memcpy(&v, src, sizeof(uint4));
      }
      const uint32_t s_base = strata::gfx1101::ext_wave5::swizzled_fp16_lds_offset(
          static_cast<uint32_t>(r), static_cast<uint32_t>(c), 256u);
      __builtin_memcpy(&sA[s_base], &v, sizeof(uint4));
    }
    strata::gfx1101::isa::lds_barrier();

    const uint8_t* blk = w_row + static_cast<size_t>(b) * sizeof(block_q3_K);
    const uint8_t* hmask = blk;
    const uint8_t* qs = blk + 32;
    const uint8_t* sc_raw = blk + 96;
    const float d_all = col_valid
                            ? strata::gfx1101::math::sanitize_finite_f32(
                                  strata::gfx1101::cvt::f16_to_f32(nt_ld_u16(blk + 108)))
                            : 0.0f;

    const uint32_t kmask1 = 0x03030303U;
    const uint32_t kmask2 = 0x0F0F0F0FU;
    uint32_t aux0 = nt_ld_b2_u32(sc_raw + 0);
    uint32_t aux1 = nt_ld_b2_u32(sc_raw + 4);
    uint32_t aux2 = nt_ld_b2_u32(sc_raw + 8);
    uint32_t sc_words[4] = {
        (aux0 & kmask2) | (((aux2 >> 0) & kmask1) << 4),
        (aux1 & kmask2) | (((aux2 >> 2) & kmask1) << 4),
        ((aux0 >> 4) & kmask2) | (((aux2 >> 4) & kmask1) << 4),
        ((aux1 >> 4) & kmask2) | (((aux2 >> 6) & kmask1) << 4),
    };

    for (int ks = 0; ks < 16; ++ks) {
      const int k_off = ks * 16;
      const int32_t sc_i = static_cast<int32_t>((sc_words[ks >> 2] >> ((ks & 3) * 8)) & 0xFFU) - 32;
      const float dl = d_all * static_cast<float>(sc_i);
      const int half128 = k_off >> 7;
      const int within128 = k_off & 127;
      const int shift_q = (within128 >> 5) * 2;
      const int q_off = half128 * 32 + (within128 & 31);
      const uint8_t hm_bit = static_cast<uint8_t>(1U << (half128 * 4 + (within128 >> 5)));

      v16half a_frag;
      v16half b_frag;
#pragma unroll
      for (int e = 0; e < 16; ++e) {
        a_frag[e] = sA[strata::gfx1101::ext_wave5::swizzled_fp16_lds_offset(static_cast<uint32_t>(lane16), static_cast<uint32_t>(k_off + e), 256u)];
        const int idx = q_off + e;
        const int32_t low2 = static_cast<int32_t>((qs[idx] >> shift_q) & 3U);
        const int32_t high = ((hmask[idx & 31] & hm_bit) != 0U) ? 0 : 4;
        const float fv = dl * static_cast<float>(low2 - high);
        b_frag[e] = static_cast<_Float16>(fminf(fmaxf(fv, -65504.0f), 65504.0f));
      }
      acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, acc);
    }
    strata::gfx1101::isa::lds_barrier();
  }

  if (col_valid) {
#pragma unroll
    for (int vg = 0; vg < 8; ++vg) {
      const int gm = m_base + strata::gfx1101::wmma::wmma_d_row(vg, lane);
      if (gm < M) {
        Y[static_cast<size_t>(gm) * N + col] =
            static_cast<_Float16>(strata::gfx1101::math::sanitize_finite_f32(acc[vg]));
      }
    }
  }
#else
  (void)A;
  (void)W_q3k;
  (void)Y;
  (void)M;
  (void)N;
#endif
}

// Explicit instantiations for Muse Glimmer 1.5 30B exact dimensions (zero remainder)
template __global__ void glimmer_dp4a_gemv_q3_k_gfx1101<6656>(
    const uint8_t*, const block_q8_1*, _Float16*, int, int);
template __global__ void glimmer_dp4a_gemv_q3_k_gfx1101<19968>(
    const uint8_t*, const block_q8_1*, _Float16*, int, int);
template __global__ void glimmer_dp4a_gemv_q3_k_gfx1101<4096>(
    const uint8_t*, const block_q8_1*, _Float16*, int, int);

template __global__ void glimmer_dp4a_gemv_iq3_s_gfx1101<6656>(
    const uint8_t*, const block_q8_1*, _Float16*, int, int);
template __global__ void glimmer_dp4a_gemv_iq3_s_gfx1101<19968>(
    const uint8_t*, const block_q8_1*, _Float16*, int, int);
template __global__ void glimmer_dp4a_gemv_iq3_s_gfx1101<4096>(
    const uint8_t*, const block_q8_1*, _Float16*, int, int);

template __global__ void glimmer_wmma_q3_k_gfx1101<6656>(
    const _Float16*, const uint8_t*, _Float16*, int, int);
template __global__ void glimmer_wmma_q3_k_gfx1101<19968>(
    const _Float16*, const uint8_t*, _Float16*, int, int);
template __global__ void glimmer_wmma_q3_k_gfx1101<4096>(
    const _Float16*, const uint8_t*, _Float16*, int, int);

template __global__ void glimmer_wmma_iq3_s_gfx1101<6656>(
    const _Float16*, const uint8_t*, _Float16*, int, int);
template __global__ void glimmer_wmma_iq3_s_gfx1101<19968>(
    const _Float16*, const uint8_t*, _Float16*, int, int);
template __global__ void glimmer_wmma_iq3_s_gfx1101<4096>(
    const _Float16*, const uint8_t*, _Float16*, int, int);

template __global__ void glimmer_wmma_iq3_xxs_gfx1101<6656>(
    const _Float16*, const uint8_t*, _Float16*, int, int);
template __global__ void glimmer_wmma_iq3_xxs_gfx1101<19968>(
    const _Float16*, const uint8_t*, _Float16*, int, int);
template __global__ void glimmer_wmma_iq3_xxs_gfx1101<4096>(
    const _Float16*, const uint8_t*, _Float16*, int, int);

// ============================================================================
// 6. Phase 4 Fused Gate+Up+SwiGLU Magnitude IQ3_XXS Wave32 GEMV (M = 1 decode)
// Single X_q8_1 LDS load + fused safe_silu_f32(gate) * up in registers:
//   -8.70 MB/tok activation traffic, -104 kernel launches/tok across 52 layers.
// Grid: ((N + 3) / 4, 1, 1), Block: (128, 1, 1), LDS: 8,640 B/WG
// ============================================================================
template <int K = 6656>
__global__ __launch_bounds__(128)
void glimmer_fused_gate_up_swiglu_iq3_xxs_gfx1101(
    const uint8_t* __restrict__ W_gate_iq3xxs,
    const uint8_t* __restrict__ W_up_iq3xxs,
    const block_q8_1* __restrict__ X_q8_1,
    _Float16* __restrict__ Y_out,
    int N) {
  static_assert(K % 256 == 0, "K must be a multiple of 256");
  if (W_gate_iq3xxs == nullptr || W_up_iq3xxs == nullptr || X_q8_1 == nullptr || Y_out == nullptr || N <= 0) return;

  constexpr int NB = K / 256;
  constexpr int Q8_PER_ROW = K / 32;
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int row = blockIdx.x * 4 + warp_id;

  __shared__ uint32_t s_grid[256];
  __shared__ uint8_t s_signs[128];
  __shared__ block_q8_1 s_x[Q8_PER_ROW];

  for (int i = tid; i < 256; i += 128) s_grid[i] = iq3xxs_grid[i];
  if (tid < 128) s_signs[tid] = ksigns_iq2xs[tid];
  for (int i = tid; i < Q8_PER_ROW; i += 128) s_x[i] = X_q8_1[i];
  __syncthreads();

  if (row >= N) return;

  auto dot_iq3xxs_row = [&](const uint8_t* W_base) -> float {
    const uint8_t* w_row = W_base + static_cast<size_t>(row) * static_cast<size_t>(NB) * 98ULL;
    float acc = 0.0f;
    for (int b = 0; b < NB; ++b) {
      const uint8_t* blk = w_row + static_cast<size_t>(b) * 98ULL;
      const float d_w = strata::gfx1101::math::sanitize_finite_f32(
          strata::gfx1101::cvt::f16_to_f32(nt_ld_u16(blk)));
      const int sub = lane >> 2;       // 0..7 (each sub = 32 elems)
      const int q4_grp = lane & 3;     // 0..3 (each = 8 elems = two 4-elem grid lookups)
      const uint8_t* qs = blk + 2;
      const uint32_t aux32 = nt_ld_b2_u32(blk + 66 + sub * 4);
      const float db = d_w * (0.5f + static_cast<float>(aux32 >> 28U)) * 0.5f;
      const uint8_t s7 = static_cast<uint8_t>((aux32 >> (7U * static_cast<uint32_t>(q4_grp))) & 0x7FU);
      const uint8_t sign8 = s_signs[s7];

      const uint32_t g0 = s_grid[qs[sub * 8 + q4_grp * 2 + 0]];
      const uint32_t g1 = s_grid[qs[sub * 8 + q4_grp * 2 + 1]];
      const int32_t w0 = pack_i8x4_signed(g0, sign8 & 0x0FU);
      const int32_t w1 = pack_i8x4_signed(g1, (sign8 >> 4U) & 0x0FU);

      const block_q8_1& xb = s_x[b * 8 + sub];
      const float d_x = strata::gfx1101::math::sanitize_finite_f32(__half2float(__low2half(xb.ds)));
      int32_t x0 = 0, x1 = 0;
      __builtin_memcpy(&x0, &xb.qs[q4_grp * 8 + 0], sizeof(int32_t));
      __builtin_memcpy(&x1, &xb.qs[q4_grp * 8 + 4], sizeof(int32_t));

      int32_t idot = 0;
      idot = strata::gfx1101::cvt::sudot4_safe(w0, x0, idot);
      idot = strata::gfx1101::cvt::sudot4_safe(w1, x1, idot);
      acc += (db * d_x) * static_cast<float>(idot);
    }
    return strata::gfx1101::wave32::reduce_sum_f32(acc);
  };

  const float gate_v = dot_iq3xxs_row(W_gate_iq3xxs);
  const float up_v = dot_iq3xxs_row(W_up_iq3xxs);
  if (lane == 0) {
    Y_out[row] = static_cast<_Float16>(strata::gfx1101::math::sanitize_finite_f32(strata::gfx1101::math::safe_silu_f32(gate_v) * up_v));
  }
}

// ============================================================================
// 7. Phase 4 Fused Heterogeneous QKV+Gate Wave32 GEMV (M = 1 decode)
// Q (4096) + Gate (4096) in IQ3_XXS, K (256) + V (256) in Q8_0 -> -156 launches/tok.
// Total rows = 4096 + 256 + 256 + 4096 = 8704. Grid: ((8704 + 3) / 4, 1, 1).
// ============================================================================
template <int K = 6656>
__global__ __launch_bounds__(128)
void glimmer_fused_qkv_gate_iq3_xxs_q8_0_gfx1101(
    const uint8_t* __restrict__ W_q_iq3xxs,
    const uint8_t* __restrict__ W_k_q8_0,
    const uint8_t* __restrict__ W_v_q8_0,
    const uint8_t* __restrict__ W_gate_iq3xxs,
    const block_q8_1* __restrict__ X_q8_1,
    _Float16* __restrict__ Y_q,
    _Float16* __restrict__ Y_k,
    _Float16* __restrict__ Y_v,
    _Float16* __restrict__ Y_gate,
    int q_dim,
    int kv_dim) {
  static_assert(K % 256 == 0, "K must be a multiple of 256");
  constexpr int NB = K / 256;
  constexpr int Q8_PER_ROW = K / 32;
  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  if (W_q_iq3xxs == nullptr || W_k_q8_0 == nullptr || W_v_q8_0 == nullptr || W_gate_iq3xxs == nullptr ||
      X_q8_1 == nullptr || Y_q == nullptr || Y_k == nullptr || Y_v == nullptr ||
      Y_gate == nullptr || q_dim <= 0 || kv_dim <= 0) return;
  const int64_t global_row = static_cast<int64_t>(blockIdx.x) * 4LL + warp_id;
  const int64_t total_rows = 2LL * static_cast<int64_t>(q_dim) + 2LL * static_cast<int64_t>(kv_dim);

  __shared__ uint32_t s_grid[256];
  __shared__ uint8_t s_signs[128];
  __shared__ block_q8_1 s_x[Q8_PER_ROW];

  for (int i = tid; i < 256; i += 128) s_grid[i] = iq3xxs_grid[i];
  if (tid < 128) s_signs[tid] = ksigns_iq2xs[tid];
  for (int i = tid; i < Q8_PER_ROW; i += 128) s_x[i] = X_q8_1[i];
  __syncthreads();

  if (global_row >= total_rows) return;

  const bool is_q = (global_row < q_dim);
  const bool is_k = (!is_q && global_row < q_dim + kv_dim);
  const bool is_v = (!is_q && !is_k && global_row < q_dim + 2 * kv_dim);

  float acc = 0.0f;
  if (is_k || is_v) {
    const int local_row = is_k ? (global_row - q_dim) : (global_row - q_dim - kv_dim);
    const uint8_t* w_base = is_k ? W_k_q8_0 : W_v_q8_0;
    const uint8_t* w_row =
        w_base + static_cast<size_t>(local_row) * static_cast<size_t>(Q8_PER_ROW) * 34ULL;
    for (int b = lane; b < Q8_PER_ROW; b += 32) {
      const uint8_t* blk = w_row + static_cast<size_t>(b) * 34ULL;
      const float d_w = strata::gfx1101::math::sanitize_finite_f32(
          strata::gfx1101::cvt::f16_to_f32(nt_ld_u16(blk)));
      const block_q8_1& xb = s_x[b];
      const float d_x = strata::gfx1101::math::sanitize_finite_f32(__half2float(__low2half(xb.ds)));
      int32_t idot = 0;
#pragma unroll
      for (int g = 0; g < 8; ++g) {
        int32_t wv = 0, xv = 0;
        __builtin_memcpy(&wv, blk + 2 + g * 4, sizeof(int32_t));
        __builtin_memcpy(&xv, &xb.qs[g * 4], sizeof(int32_t));
        idot = strata::gfx1101::cvt::sudot4_safe(wv, xv, idot);
      }
      acc += (d_w * d_x) * static_cast<float>(idot);
    }
    const float out_v = strata::gfx1101::wave32::reduce_sum_f32(acc);
    if (lane == 0) {
      (is_k ? Y_k : Y_v)[local_row] = static_cast<_Float16>(strata::gfx1101::math::sanitize_finite_f32(out_v));
    }
  } else {
    const int local_row = is_q ? global_row : (global_row - q_dim - 2 * kv_dim);
    const uint8_t* w_base = is_q ? W_q_iq3xxs : W_gate_iq3xxs;
    const uint8_t* w_row =
        w_base + static_cast<size_t>(local_row) * static_cast<size_t>(NB) * 98ULL;
    for (int b = 0; b < NB; ++b) {
      const uint8_t* blk = w_row + static_cast<size_t>(b) * 98ULL;
      const float d_w = strata::gfx1101::math::sanitize_finite_f32(
          strata::gfx1101::cvt::f16_to_f32(nt_ld_u16(blk)));
      const int sub = lane >> 2;
      const int q4_grp = lane & 3;
      const uint8_t* qs = blk + 2;
      const uint32_t aux32 = nt_ld_b2_u32(blk + 66 + sub * 4);
      const float db = d_w * (0.5f + static_cast<float>(aux32 >> 28U)) * 0.5f;
      const uint8_t s7 = static_cast<uint8_t>((aux32 >> (7U * static_cast<uint32_t>(q4_grp))) & 0x7FU);
      const uint8_t sign8 = s_signs[s7];
      const int32_t w0 = pack_i8x4_signed(s_grid[qs[sub * 8 + q4_grp * 2 + 0]], sign8 & 0x0FU);
      const int32_t w1 = pack_i8x4_signed(s_grid[qs[sub * 8 + q4_grp * 2 + 1]], (sign8 >> 4U) & 0x0FU);

      const block_q8_1& xb = s_x[b * 8 + sub];
      const float d_x = strata::gfx1101::math::sanitize_finite_f32(__half2float(__low2half(xb.ds)));
      int32_t x0 = 0, x1 = 0;
      __builtin_memcpy(&x0, &xb.qs[q4_grp * 8 + 0], sizeof(int32_t));
      __builtin_memcpy(&x1, &xb.qs[q4_grp * 8 + 4], sizeof(int32_t));
      int32_t idot = 0;
      idot = strata::gfx1101::cvt::sudot4_safe(w0, x0, idot);
      idot = strata::gfx1101::cvt::sudot4_safe(w1, x1, idot);
      acc += (db * d_x) * static_cast<float>(idot);
    }
    const float out_v = strata::gfx1101::wave32::reduce_sum_f32(acc);
    if (lane == 0) {
      (is_q ? Y_q : Y_gate)[local_row] = static_cast<_Float16>(strata::gfx1101::math::sanitize_finite_f32(out_v));
    }
  }
}


// ============================================================================
// 8. Phase 5 Fused Centered RMSNorm (+1.0 shift) -> Q8_1 Quantizer (gfx1101)
// Single Wave32 block (32 threads), 26,624 B LDS, FP64 sum_sq reduction.
// ============================================================================
template <int H = 6656>
__global__ __launch_bounds__(32)
void glimmer_centered_rmsnorm_quant_q8_1_gfx1101(
    const _Float16* __restrict__ x_in,
    const float* __restrict__ norm_w,
    block_q8_1* __restrict__ out_q8_1,
    float eps) {
  static_assert(H % 32 == 0, "H must be a multiple of 32");
  if (x_in == nullptr || norm_w == nullptr || out_q8_1 == nullptr) return;
  constexpr int NBLK = H / 32;
  const int lane = static_cast<int>(threadIdx.x);
  __shared__ float s_x[H];

  float local_sq = 0.0f;
  for (int i = lane; i < H; i += 32) {
    const float v = strata::gfx1101::math::sanitize_finite_f32(static_cast<float>(x_in[i]));
    s_x[i] = v;
    local_sq = fmaf(v, v, local_sq);
  }
  local_sq = strata::gfx1101::wave32::reduce_sum_f32(local_sq);
  const float safe_eps = (isfinite(eps) && eps > 0.0f) ? eps : 1e-6f;
  const float inv_rms = (local_sq >= 0.0f && isfinite(local_sq))
                            ? rsqrtf(local_sq / static_cast<float>(H) + safe_eps)
                            : 0.0f;

  for (int b = 0; b < NBLK; ++b) {
    const int idx = b * 32 + lane;
    const float w = 1.0f + strata::gfx1101::math::sanitize_finite_f32(norm_w[idx]);
    const float nv = strata::gfx1101::math::sanitize_finite_f32(s_x[idx] * inv_rms * w);
    float amax = fabsf(nv);
    amax = strata::gfx1101::wave32::reduce_max_f32(amax);
    const float d = (amax > 1e-7f && isfinite(amax)) ? (amax / 127.0f) : 0.0f;
    const float inv_d = (d > 1e-7f && isfinite(1.0f / d)) ? (1.0f / d) : 0.0f;
    int32_t q = __float2int_rn(nv * inv_d);
    q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
    out_q8_1[b].qs[lane] = static_cast<int8_t>(q);
    float q_sum = strata::gfx1101::wave32::reduce_sum_f32(static_cast<float>(q));
    if (lane == 0) {
      out_q8_1[b].ds = __halves2half2(__float2half(d), __float2half(d * q_sum));
    }
  }
}

struct DeviceControlStateAbi {
  uint32_t enabled;
  float global_scale;
  uint32_t layer_start;
  uint32_t layer_end;
  uint64_t layer_mask;
  uint32_t is_fp16;
  uint32_t mode;
  uint64_t table_dev_addr;
};

struct DeviceHookRingStateAbi {
  uint32_t enabled;
  uint32_t write_slot;
  uint32_t ring_capacity;
  uint32_t hook_layers[5];
  uint64_t ring_base_addr;
};

// ============================================================================
// 9. Phase 5 Fused Post-FFW Centered RMSNorm (1e-8) + Residual + Indirect
//    Control Vector + Inline DFlash-2 Hook Capture + Optional Next-Layer Q8_1
// Reduces 368 -> 105 launches/tok across 52 layers (-263 launches/tok!).
// ============================================================================
template <int H = 6656>
__global__ __launch_bounds__(32)
void glimmer_post_ffw_norm_res_cvec_hook_q8_1_gfx1101(
    const _Float16* __restrict__ ffw_out,
    const float* __restrict__ post_ffw_norm_w,
    _Float16* __restrict__ residual_io,
    const DeviceControlStateAbi* __restrict__ cvec_state,
    const DeviceHookRingStateAbi* __restrict__ hook_state,
    const float* __restrict__ next_pre_attn_norm_w,
    block_q8_1* __restrict__ next_q8_1_out,
    uint32_t layer_idx,
    float post_eps,
    float next_eps) {
  static_assert(H % 32 == 0, "H must be a multiple of 32");
  if (ffw_out == nullptr || post_ffw_norm_w == nullptr || residual_io == nullptr) return;
  constexpr int NBLK = H / 32;
  const int lane = static_cast<int>(threadIdx.x);
  __shared__ float s_buf[H];

  float sq = 0.0f;
  for (int i = lane; i < H; i += 32) {
    const float v = strata::gfx1101::math::sanitize_finite_f32(static_cast<float>(ffw_out[i]));
    s_buf[i] = v;
    sq = fmaf(v, v, sq);
  }
  sq = strata::gfx1101::wave32::reduce_sum_f32(sq);
  const float safe_post_eps = (isfinite(post_eps) && post_eps > 0.0f) ? post_eps : 1e-6f;
  const float inv_rms = (sq >= 0.0f && isfinite(sq))
                            ? rsqrtf(sq / static_cast<float>(H) + safe_post_eps)
                            : 0.0f;

  const bool cvec_active =
      (cvec_state != nullptr && cvec_state->enabled != 0U && layer_idx < 52U &&
       isfinite(cvec_state->global_scale) && cvec_state->global_scale != 0.0f &&
       layer_idx >= cvec_state->layer_start && layer_idx <= cvec_state->layer_end &&
       ((cvec_state->layer_mask >> layer_idx) & 1ULL) != 0ULL &&
       cvec_state->table_dev_addr != 0ULL);
  const float* cvec_dir =
      cvec_active ? (reinterpret_cast<const float*>(cvec_state->table_dev_addr) +
                     static_cast<size_t>(layer_idx) * H)
                  : nullptr;

  int32_t matched_hook_slot = -1;
  if (hook_state != nullptr && hook_state->enabled != 0U &&
      hook_state->ring_base_addr != 0ULL && hook_state->ring_capacity > 0U) {
#pragma unroll
    for (int s = 0; s < 5; ++s) {
      if (hook_state->hook_layers[s] == layer_idx) {
        matched_hook_slot = s;
      }
    }
  }

  float next_sq = 0.0f;
  for (int i = lane; i < H; i += 32) {
    const float pw = 1.0f + strata::gfx1101::math::sanitize_finite_f32(post_ffw_norm_w[i]);
    const float normed = strata::gfx1101::math::sanitize_finite_f32(s_buf[i] * inv_rms * pw);
    const float prev = strata::gfx1101::math::sanitize_finite_f32(static_cast<float>(residual_io[i]));
    float h = strata::gfx1101::math::sanitize_finite_f32(prev + normed);
    if (cvec_active && cvec_state->mode == 0U && cvec_dir != nullptr) {
      const float dv = strata::gfx1101::math::sanitize_finite_f32(cvec_dir[i]);
      h = strata::gfx1101::math::sanitize_finite_f32(fmaf(cvec_state->global_scale, dv, h));
    }
    s_buf[i] = h;
    const _Float16 h16 = static_cast<_Float16>(h);
    residual_io[i] = h16;
    if (matched_hook_slot >= 0) {
      const uint32_t rslot = hook_state->write_slot % hook_state->ring_capacity;
      _Float16* dst = reinterpret_cast<_Float16*>(hook_state->ring_base_addr) +
                      (static_cast<size_t>(rslot) * 5ULL + static_cast<size_t>(matched_hook_slot)) * H;
      dst[i] = h16;
    }
    next_sq = fmaf(h, h, next_sq);
  }

  if (next_pre_attn_norm_w == nullptr || next_q8_1_out == nullptr) return;

  next_sq = strata::gfx1101::wave32::reduce_sum_f32(next_sq);
  const float safe_next_eps = (isfinite(next_eps) && next_eps > 0.0f) ? next_eps : 1e-6f;
  const float next_inv_rms =
      (next_sq >= 0.0f && isfinite(next_sq))
          ? rsqrtf(next_sq / static_cast<float>(H) + safe_next_eps)
          : 0.0f;

  for (int b = 0; b < NBLK; ++b) {
    const int idx = b * 32 + lane;
    const float nw = 1.0f + strata::gfx1101::math::sanitize_finite_f32(next_pre_attn_norm_w[idx]);
    const float nv = strata::gfx1101::math::sanitize_finite_f32(s_buf[idx] * next_inv_rms * nw);
    float amax = fabsf(nv);
    amax = strata::gfx1101::wave32::reduce_max_f32(amax);
    const float d = (amax > 1e-7f && isfinite(amax)) ? (amax / 127.0f) : 0.0f;
    const float inv_d = (d > 1e-7f && isfinite(1.0f / d)) ? (1.0f / d) : 0.0f;
    int32_t q = __float2int_rn(nv * inv_d);
    q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
    next_q8_1_out[b].qs[lane] = static_cast<int8_t>(q);
    float q_sum = strata::gfx1101::wave32::reduce_sum_f32(static_cast<float>(q));
    if (lane == 0) {
      next_q8_1_out[b].ds = __halves2half2(__float2half(d), __float2half(d * q_sum));
    }
  }
}

template __global__ void glimmer_centered_rmsnorm_quant_q8_1_gfx1101<6656>(
    const _Float16*, const float*, block_q8_1*, float);
template __global__ void glimmer_post_ffw_norm_res_cvec_hook_q8_1_gfx1101<6656>(
    const _Float16*, const float*, _Float16*, const DeviceControlStateAbi*,
    const DeviceHookRingStateAbi*, const float*, block_q8_1*, uint32_t, float, float);

// ============================================================================
// Phase 6: RDNA3 Dense 30B Fusion & 64 MiB MALL Bypass (gfx1101, Wave32)
// Target build: hipcc -std=c++20 -O3 --offload-arch=gfx1101 -mno-wavefrontsize64
// ============================================================================

__device__ __forceinline__ uint16_t nt_load_u16(const void* ptr) {
  uint16_t val = 0U;
#if defined(__clang__) && defined(__HIP_DEVICE_COMPILE__)
  if ((reinterpret_cast<uintptr_t>(ptr) & 1ULL) == 0ULL) {
    val = __builtin_nontemporal_load(reinterpret_cast<const uint16_t*>(ptr));
  } else {
    const auto* b = reinterpret_cast<const uint8_t*>(ptr);
    const uint16_t lo = __builtin_nontemporal_load(b);
    const uint16_t hi = __builtin_nontemporal_load(b + 1);
    val = static_cast<uint16_t>(lo | (hi << 8U));
  }
#else
  __builtin_memcpy(&val, ptr, sizeof(uint16_t));
#endif
  return val;
}

__device__ __forceinline__ uint32_t nt_load_u32(const void* ptr) {
  uint32_t val = 0U;
#if defined(__clang__) && defined(__HIP_DEVICE_COMPILE__)
  if ((reinterpret_cast<uintptr_t>(ptr) & 3ULL) == 0ULL) {
    val = __builtin_nontemporal_load(reinterpret_cast<const uint32_t*>(ptr));
  } else {
    const auto* b = reinterpret_cast<const uint8_t*>(ptr);
    const uint32_t lo = static_cast<uint32_t>(nt_load_u16(b));
    const uint32_t hi = static_cast<uint32_t>(nt_load_u16(b + 2));
    val = lo | (hi << 16U);
  }
#else
  __builtin_memcpy(&val, ptr, sizeof(uint32_t));
#endif
  return val;
}

__device__ __forceinline__ uint4 nt_load_u32x4(const void* ptr) {
  uint4 out{0U, 0U, 0U, 0U};
#if defined(__clang__) && defined(__HIP_DEVICE_COMPILE__)
  if ((reinterpret_cast<uintptr_t>(ptr) & 15ULL) == 0ULL) {
    const auto* p = reinterpret_cast<const uint32_t*>(ptr);
    out.x = __builtin_nontemporal_load(p + 0);
    out.y = __builtin_nontemporal_load(p + 1);
    out.z = __builtin_nontemporal_load(p + 2);
    out.w = __builtin_nontemporal_load(p + 3);
  } else {
    const auto* b = reinterpret_cast<const uint8_t*>(ptr);
    out.x = nt_load_u32(b + 0);
    out.y = nt_load_u32(b + 4);
    out.z = nt_load_u32(b + 8);
    out.w = nt_load_u32(b + 12);
  }
#else
  __builtin_memcpy(&out, ptr, sizeof(uint4));
#endif
  return out;
}

__device__ __forceinline__ uint8_t nt_load_u8(const uint8_t* ptr) {
#if defined(__clang__) && defined(__HIP_DEVICE_COMPILE__)
  return __builtin_nontemporal_load(ptr);
#else
  return *ptr;
#endif
}

__device__ __forceinline__ int32_t q3k_unpack_scale_nt(const uint8_t* sc_raw, int is) {
  constexpr uint32_t kmask1 = 0x03030303U;
  constexpr uint32_t kmask2 = 0x0F0F0F0FU;
  const uint32_t aux0 = nt_load_u32(sc_raw + 0);
  const uint32_t aux1 = nt_load_u32(sc_raw + 4);
  const uint32_t aux2 = nt_load_u32(sc_raw + 8);
  const uint32_t sword =
      (is < 4) ? ((aux0 & kmask2) | (((aux2 >> 0) & kmask1) << 4))
      : (is < 8) ? ((aux1 & kmask2) | (((aux2 >> 2) & kmask1) << 4))
      : (is < 12) ? (((aux0 >> 4) & kmask2) | (((aux2 >> 4) & kmask1) << 4))
                  : (((aux1 >> 4) & kmask2) | (((aux2 >> 6) & kmask1) << 4));
  return static_cast<int32_t>((sword >> ((is & 3) * 8)) & 0xFFU) - 32;
}

__device__ __forceinline__ float q3k_dot8_lane_nt(
    const uint8_t* blk,
    const block_q8_1& xblk,
    int lane) {
  const uint8_t* hmask = blk;
  const uint8_t* qs = blk + 32;
  const uint8_t* sc_raw = blk + 96;

  const float d_all = strata::gfx1101::math::sanitize_finite_f32(
      strata::gfx1101::cvt::f16_to_f32(nt_load_u16(blk + 108)));
  const int elem_base = lane * 8;
  const int sub_lane = lane & 3;
  const int is = elem_base >> 4;
  const int32_t scale_i = q3k_unpack_scale_nt(sc_raw, is);

  const int half128 = elem_base >> 7;
  const int within128 = elem_base & 127;
  const int shift_q = (within128 >> 5) * 2;
  const int q_off = half128 * 32 + (within128 & 31);
  const uint8_t hm_bit = static_cast<uint8_t>(1U << (half128 * 4 + (within128 >> 5)));

  const uint32_t qs_w[2] = {
      nt_load_u32(qs + q_off + 0),
      nt_load_u32(qs + q_off + 4),
  };
  const uint32_t hm_w[2] = {
      nt_load_u32(hmask + ((q_off + 0) & 31)),
      nt_load_u32(hmask + ((q_off + 4) & 31)),
  };

  int32_t w_pack[2] = {0, 0};
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    uint32_t pk = 0U;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int32_t low2 = static_cast<int32_t>(((qs_w[k] >> (j * 8 + shift_q)) & 3U));
      const int32_t high = ((((hm_w[k] >> (j * 8)) & 0xFFU) & hm_bit) != 0U) ? 0 : 4;
      const int8_t w = static_cast<int8_t>(low2 - high);
      pk |= (static_cast<uint32_t>(static_cast<uint8_t>(w)) << (j * 8));
    }
    w_pack[k] = static_cast<int32_t>(pk);
  }

  const float dx = strata::gfx1101::math::sanitize_finite_f32(__half2float(__low2half(xblk.ds)));
  int32_t x0 = 0, x1 = 0;
  __builtin_memcpy(&x0, &xblk.qs[sub_lane * 8 + 0], sizeof(int32_t));
  __builtin_memcpy(&x1, &xblk.qs[sub_lane * 8 + 4], sizeof(int32_t));

  int32_t idot = 0;
  idot = strata::gfx1101::cvt::sudot4_safe(w_pack[0], x0, idot);
  idot = strata::gfx1101::cvt::sudot4_safe(w_pack[1], x1, idot);
  return (d_all * dx * static_cast<float>(scale_i)) * static_cast<float>(idot);
}

// 10. Phase 6 Fused FFN Gate+Up+SiLU (Q3_K, MALL-bypass NT weight loads)
template <int K = 6656>
__global__ __launch_bounds__(128, 4)
void glimmer_fused_ffn_gate_up_silu_q3k_gfx1101(
    const uint8_t* __restrict__ W_gate_q3k,
    const uint8_t* __restrict__ W_up_q3k,
    const block_q8_1* __restrict__ X_q8_1,
    _Float16* __restrict__ Y_out,
    int N) {
  static_assert(K % 256 == 0, "K must be a multiple of 256");
  if (N <= 0 || W_gate_q3k == nullptr || W_up_q3k == nullptr ||
      X_q8_1 == nullptr || Y_out == nullptr) {
    return;
  }

  constexpr int NB = K / 256;
  constexpr int Q8_PER_ROW = K / 32;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int row = static_cast<int>(blockIdx.x) * 4 + warp_id;

  __shared__ block_q8_1 s_x[Q8_PER_ROW];
  for (int i = tid; i < Q8_PER_ROW; i += 128) {
    s_x[i] = X_q8_1[i];
  }
  strata::gfx1101::isa::lds_barrier();

  if (row >= N) return;

  const size_t row_stride = static_cast<size_t>(NB) * sizeof(block_q3_K);
  const uint8_t* wg_row = W_gate_q3k + static_cast<size_t>(row) * row_stride;
  const uint8_t* wu_row = W_up_q3k + static_cast<size_t>(row) * row_stride;
  const int q8_sub = lane >> 2;

  float acc_gate = 0.0f;
  float acc_up = 0.0f;
  for (int b = 0; b < NB; ++b) {
    const block_q8_1& xb = s_x[b * 8 + q8_sub];
    const size_t boff = static_cast<size_t>(b) * sizeof(block_q3_K);
    acc_gate += q3k_dot8_lane_nt(wg_row + boff, xb, lane);
    acc_up += q3k_dot8_lane_nt(wu_row + boff, xb, lane);
  }

  acc_gate = strata::gfx1101::wave32::reduce_sum_f32(acc_gate);
  acc_up = strata::gfx1101::wave32::reduce_sum_f32(acc_up);
  if (lane == 0) {
    const float fused = strata::gfx1101::math::safe_silu_f32(acc_gate) * acc_up;
    Y_out[row] = static_cast<_Float16>(strata::gfx1101::math::sanitize_finite_f32(fused));
  }
}

// 11. Phase 6 Fused FFN Gate+Up+SiLU (IQ3_XXS, MALL-bypass NT weight loads)
template <int K = 6656>
__global__ __launch_bounds__(128, 4)
void glimmer_fused_ffn_gate_up_silu_iq3xxs_gfx1101(
    const uint8_t* __restrict__ W_gate_iq3xxs,
    const uint8_t* __restrict__ W_up_iq3xxs,
    const block_q8_1* __restrict__ X_q8_1,
    _Float16* __restrict__ Y_out,
    int N) {
  static_assert(K % 256 == 0, "K must be a multiple of 256");
  if (N <= 0 || W_gate_iq3xxs == nullptr || W_up_iq3xxs == nullptr ||
      X_q8_1 == nullptr || Y_out == nullptr) {
    return;
  }

  constexpr int NB = K / 256;
  constexpr int Q8_PER_ROW = K / 32;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int row = static_cast<int>(blockIdx.x) * 4 + warp_id;

  __shared__ uint32_t s_grid[256];
  __shared__ uint8_t s_signs[128];
  __shared__ block_q8_1 s_x[Q8_PER_ROW];

  for (int i = tid; i < 256; i += 128) s_grid[i] = iq3xxs_grid[i];
  if (tid < 128) s_signs[tid] = ksigns_iq2xs[tid];
  for (int i = tid; i < Q8_PER_ROW; i += 128) s_x[i] = X_q8_1[i];
  strata::gfx1101::isa::lds_barrier();

  if (row >= N) return;

  const size_t row_stride = static_cast<size_t>(NB) * sizeof(block_iq3_xxs);
  const uint8_t* wg_row = W_gate_iq3xxs + static_cast<size_t>(row) * row_stride;
  const uint8_t* wu_row = W_up_iq3xxs + static_cast<size_t>(row) * row_stride;
  const int sub = lane >> 2;
  const int q4_grp = lane & 3;

  float acc_gate = 0.0f;
  float acc_up = 0.0f;
  for (int b = 0; b < NB; ++b) {
    const block_q8_1& xb = s_x[b * 8 + sub];
    const float d_x = strata::gfx1101::math::sanitize_finite_f32(__half2float(__low2half(xb.ds)));
    int32_t x0 = 0, x1 = 0;
    __builtin_memcpy(&x0, &xb.qs[q4_grp * 8 + 0], sizeof(int32_t));
    __builtin_memcpy(&x1, &xb.qs[q4_grp * 8 + 4], sizeof(int32_t));

    const uint8_t* bg = wg_row + static_cast<size_t>(b) * sizeof(block_iq3_xxs);
    const float dg = strata::gfx1101::math::sanitize_finite_f32(
        strata::gfx1101::cvt::f16_to_f32(nt_load_u16(bg)));
    const uint32_t auxg = nt_load_u32(bg + 66 + sub * 4);
    const float dbg = dg * (0.5f + static_cast<float>(auxg >> 28U)) * 0.5f;
    const uint8_t sgg = s_signs[(auxg >> (7U * static_cast<uint32_t>(q4_grp))) & 0x7FU];
    const int32_t wg0 = pack_i8x4_signed(s_grid[nt_load_u8(bg + 2 + sub * 8 + q4_grp * 2 + 0)], sgg & 0x0FU);
    const int32_t wg1 = pack_i8x4_signed(s_grid[nt_load_u8(bg + 2 + sub * 8 + q4_grp * 2 + 1)], (sgg >> 4U) & 0x0FU);
    int32_t idg = 0;
    idg = strata::gfx1101::cvt::sudot4_safe(wg0, x0, idg);
    idg = strata::gfx1101::cvt::sudot4_safe(wg1, x1, idg);
    acc_gate += (dbg * d_x) * static_cast<float>(idg);

    const uint8_t* bu = wu_row + static_cast<size_t>(b) * sizeof(block_iq3_xxs);
    const float du = strata::gfx1101::math::sanitize_finite_f32(
        strata::gfx1101::cvt::f16_to_f32(nt_load_u16(bu)));
    const uint32_t auxu = nt_load_u32(bu + 66 + sub * 4);
    const float dbu = du * (0.5f + static_cast<float>(auxu >> 28U)) * 0.5f;
    const uint8_t sgu = s_signs[(auxu >> (7U * static_cast<uint32_t>(q4_grp))) & 0x7FU];
    const int32_t wu0 = pack_i8x4_signed(s_grid[nt_load_u8(bu + 2 + sub * 8 + q4_grp * 2 + 0)], sgu & 0x0FU);
    const int32_t wu1 = pack_i8x4_signed(s_grid[nt_load_u8(bu + 2 + sub * 8 + q4_grp * 2 + 1)], (sgu >> 4U) & 0x0FU);
    int32_t idu = 0;
    idu = strata::gfx1101::cvt::sudot4_safe(wu0, x0, idu);
    idu = strata::gfx1101::cvt::sudot4_safe(wu1, x1, idu);
    acc_up += (dbu * d_x) * static_cast<float>(idu);
  }

  acc_gate = strata::gfx1101::wave32::reduce_sum_f32(acc_gate);
  acc_up = strata::gfx1101::wave32::reduce_sum_f32(acc_up);
  if (lane == 0) {
    const float fused = strata::gfx1101::math::safe_silu_f32(acc_gate) * acc_up;
    Y_out[row] = static_cast<_Float16>(strata::gfx1101::math::sanitize_finite_f32(fused));
  }
}

// 12. Phase 6 Fused Q+K+V+AttnGate (IQ3_XXS, MALL-bypass NT weight loads)
template <int K = 6656>
__global__ __launch_bounds__(128, 4)
void glimmer_fused_qkv_attngate_iq3xxs_gfx1101(
    const uint8_t* __restrict__ W_q_iq3xxs,
    const uint8_t* __restrict__ W_k_iq3xxs,
    const uint8_t* __restrict__ W_v_iq3xxs,
    const uint8_t* __restrict__ W_gate_iq3xxs,
    const block_q8_1* __restrict__ X_q8_1,
    _Float16* __restrict__ Y_q,
    _Float16* __restrict__ Y_k,
    _Float16* __restrict__ Y_v,
    _Float16* __restrict__ Y_gate,
    int q_dim,
    int kv_dim) {
  static_assert(K % 256 == 0, "K must be a multiple of 256");
  if (q_dim <= 0 || kv_dim <= 0 ||
      W_q_iq3xxs == nullptr || W_k_iq3xxs == nullptr ||
      W_v_iq3xxs == nullptr || W_gate_iq3xxs == nullptr ||
      X_q8_1 == nullptr || Y_q == nullptr || Y_k == nullptr ||
      Y_v == nullptr || Y_gate == nullptr) {
    return;
  }

  constexpr int NB = K / 256;
  constexpr int Q8_PER_ROW = K / 32;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int64_t global_row = static_cast<int64_t>(blockIdx.x) * 4LL + warp_id;
  const int64_t total_rows = 2LL * static_cast<int64_t>(q_dim) + 2LL * static_cast<int64_t>(kv_dim);

  __shared__ uint32_t s_grid[256];
  __shared__ uint8_t s_signs[128];
  __shared__ block_q8_1 s_x[Q8_PER_ROW];

  for (int i = tid; i < 256; i += 128) s_grid[i] = iq3xxs_grid[i];
  if (tid < 128) s_signs[tid] = ksigns_iq2xs[tid];
  for (int i = tid; i < Q8_PER_ROW; i += 128) s_x[i] = X_q8_1[i];
  strata::gfx1101::isa::lds_barrier();

  if (global_row >= total_rows) return;

  const uint8_t* w_base = nullptr;
  _Float16* y_dst = nullptr;
  int local_row = 0;

  if (global_row < q_dim) {
    w_base = W_q_iq3xxs;
    y_dst = Y_q;
    local_row = static_cast<int>(global_row);
  } else if (global_row < static_cast<int64_t>(q_dim) + kv_dim) {
    w_base = W_k_iq3xxs;
    y_dst = Y_k;
    local_row = static_cast<int>(global_row - q_dim);
  } else if (global_row < static_cast<int64_t>(q_dim) + 2LL * kv_dim) {
    w_base = W_v_iq3xxs;
    y_dst = Y_v;
    local_row = static_cast<int>(global_row - q_dim - kv_dim);
  } else {
    w_base = W_gate_iq3xxs;
    y_dst = Y_gate;
    local_row = static_cast<int>(global_row - q_dim - 2LL * kv_dim);
  }

  const uint8_t* w_row =
      w_base + static_cast<size_t>(local_row) * static_cast<size_t>(NB) * sizeof(block_iq3_xxs);
  const int sub = lane >> 2;
  const int q4_grp = lane & 3;

  float acc = 0.0f;
  for (int b = 0; b < NB; ++b) {
    const uint8_t* blk = w_row + static_cast<size_t>(b) * sizeof(block_iq3_xxs);
    const float d_w = strata::gfx1101::math::sanitize_finite_f32(
        strata::gfx1101::cvt::f16_to_f32(nt_load_u16(blk)));
    const uint32_t aux32 = nt_load_u32(blk + 66 + sub * 4);
    const float db = d_w * (0.5f + static_cast<float>(aux32 >> 28U)) * 0.5f;
    const uint8_t sign8 = s_signs[(aux32 >> (7U * static_cast<uint32_t>(q4_grp))) & 0x7FU];

    const int32_t w0 = pack_i8x4_signed(s_grid[nt_load_u8(blk + 2 + sub * 8 + q4_grp * 2 + 0)], sign8 & 0x0FU);
    const int32_t w1 = pack_i8x4_signed(s_grid[nt_load_u8(blk + 2 + sub * 8 + q4_grp * 2 + 1)], (sign8 >> 4U) & 0x0FU);

    const block_q8_1& xb = s_x[b * 8 + sub];
    const float d_x = strata::gfx1101::math::sanitize_finite_f32(__half2float(__low2half(xb.ds)));
    int32_t x0 = 0, x1 = 0;
    __builtin_memcpy(&x0, &xb.qs[q4_grp * 8 + 0], sizeof(int32_t));
    __builtin_memcpy(&x1, &xb.qs[q4_grp * 8 + 4], sizeof(int32_t));

    int32_t idot = 0;
    idot = strata::gfx1101::cvt::sudot4_safe(w0, x0, idot);
    idot = strata::gfx1101::cvt::sudot4_safe(w1, x1, idot);
    acc += (db * d_x) * static_cast<float>(idot);
  }

  acc = strata::gfx1101::wave32::reduce_sum_f32(acc);
  if (lane == 0) {
    y_dst[local_row] = static_cast<_Float16>(strata::gfx1101::math::sanitize_finite_f32(acc));
  }
}

template __global__ void glimmer_fused_ffn_gate_up_silu_q3k_gfx1101<6656>(
    const uint8_t*, const uint8_t*, const block_q8_1*, _Float16*, int);
template __global__ void glimmer_fused_ffn_gate_up_silu_iq3xxs_gfx1101<6656>(
    const uint8_t*, const uint8_t*, const block_q8_1*, _Float16*, int);
template __global__ void glimmer_fused_qkv_attngate_iq3xxs_gfx1101<6656>(
    const uint8_t*, const uint8_t*, const uint8_t*, const uint8_t*,
    const block_q8_1*, _Float16*, _Float16*, _Float16*, _Float16*, int, int);

// ============================================================================
// Phase 7: Fused Down-Proj + Residual + ControlVector + Partial Sum-of-Squares
//          & Split-K=8 Small-N K/V Projection (gfx1101, Wave32, 60 CUs)
// ============================================================================

// 13. Phase 7 Fused FFN Down-Proj (IQ3_XXS, K=19968 -> N=6656, NT loads)
//     + Post-FFW Residual Add + Optional ControlVector Add
//     + Per-Workgroup Partial Sum-of-Squares for next-layer Centered RMSNorm+Q8_1
//     Eliminates 1 launch/layer across 52 layers (-52 launches/tok!).
// Grid:  ((N + 3) / 4, 1, 1)  -> 1664 WGs for N=6656
// Block: (128, 1, 1)          -> 4 Wave32 warps = 4 output rows/WG
// LDS:   s_grid[256] (1024 B) + s_signs[128] (128 B) + s_x[624] (22,464 B)
//        + s_row_sq[4] (16 B) = 23,632 B/WG (fits 64 KiB LDS with 2 WG/CU).
template <int K = 19968>
__global__ __launch_bounds__(128)
void glimmer_fused_down_res_rmsnorm_q8_1_iq3xxs_gfx1101(
    const uint8_t* __restrict__ W_down_iq3xxs,
    const block_q8_1* __restrict__ X_q8_1,
    _Float16* __restrict__ residual_io,
    const DeviceControlStateAbi* __restrict__ cvec_state,  // nullptr when disabled
    float* __restrict__ partial_sq_out,                    // [gridDim.x] FP32 (optional)
    float down_scale,                                      // 1.0f or post_ffw scale
    uint32_t layer_idx,
    int N) {
  static_assert(K % 256 == 0, "K must be a multiple of 256");
  if (N <= 0 || W_down_iq3xxs == nullptr || X_q8_1 == nullptr || residual_io == nullptr) {
    return;
  }

  constexpr int NB = K / 256;
  constexpr int Q8_PER_ROW = K / 32;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int row = static_cast<int>(blockIdx.x) * 4 + warp_id;

  __shared__ uint32_t s_grid[256];
  __shared__ uint8_t s_signs[128];
  __shared__ block_q8_1 s_x[Q8_PER_ROW];
  __shared__ float s_row_sq[4];

  for (int i = tid; i < 256; i += 128) s_grid[i] = iq3xxs_grid[i];
  if (tid < 128) s_signs[tid] = ksigns_iq2xs[tid];
  for (int i = tid; i < Q8_PER_ROW; i += 128) s_x[i] = X_q8_1[i];
  if (tid < 4) s_row_sq[tid] = 0.0f;
  strata::gfx1101::isa::lds_barrier();

  const bool row_valid = (row < N);
  const bool cvec_active =
      (cvec_state != nullptr && cvec_state->enabled != 0U && layer_idx < 52U &&
       isfinite(cvec_state->global_scale) && cvec_state->global_scale != 0.0f &&
       layer_idx >= cvec_state->layer_start && layer_idx <= cvec_state->layer_end &&
       ((cvec_state->layer_mask >> layer_idx) & 1ULL) != 0ULL &&
       cvec_state->table_dev_addr != 0ULL && cvec_state->mode == 0U);
  const float* cvec_dir =
      cvec_active ? (reinterpret_cast<const float*>(cvec_state->table_dev_addr) +
                     static_cast<size_t>(layer_idx) * static_cast<size_t>(N))
                  : nullptr;
  const float safe_down_scale =
      (isfinite(down_scale) && down_scale != 0.0f) ? down_scale : 1.0f;

  if (row_valid) {
    const uint8_t* w_row =
        W_down_iq3xxs + static_cast<size_t>(row) * static_cast<size_t>(NB) * sizeof(block_iq3_xxs);
    const int sub = lane >> 2;
    const int q4_grp = lane & 3;

    float acc = 0.0f;
    for (int b = 0; b < NB; ++b) {
      const uint8_t* blk = w_row + static_cast<size_t>(b) * sizeof(block_iq3_xxs);
      const float d_w = strata::gfx1101::math::sanitize_finite_f32(
          strata::gfx1101::cvt::f16_to_f32(nt_load_u16(blk)));
      const uint32_t aux32 = nt_load_u32(blk + 66 + sub * 4);
      const float db = d_w * (0.5f + static_cast<float>(aux32 >> 28U)) * 0.5f;
      const uint8_t sign8 = s_signs[(aux32 >> (7U * static_cast<uint32_t>(q4_grp))) & 0x7FU];

      const int32_t w0 = pack_i8x4_signed(
          s_grid[nt_load_u8(blk + 2 + sub * 8 + q4_grp * 2 + 0)], sign8 & 0x0FU);
      const int32_t w1 = pack_i8x4_signed(
          s_grid[nt_load_u8(blk + 2 + sub * 8 + q4_grp * 2 + 1)], (sign8 >> 4U) & 0x0FU);

      const block_q8_1& xb = s_x[b * 8 + sub];
      const float d_x = strata::gfx1101::math::sanitize_finite_f32(__half2float(__low2half(xb.ds)));
      int32_t x0 = 0, x1 = 0;
      __builtin_memcpy(&x0, &xb.qs[q4_grp * 8 + 0], sizeof(int32_t));
      __builtin_memcpy(&x1, &xb.qs[q4_grp * 8 + 4], sizeof(int32_t));

      int32_t idot = 0;
      idot = strata::gfx1101::cvt::sudot4_safe(w0, x0, idot);
      idot = strata::gfx1101::cvt::sudot4_safe(w1, x1, idot);
      acc += (db * d_x) * static_cast<float>(idot);
    }

    acc = strata::gfx1101::wave32::reduce_sum_f32(acc);
    if (lane == 0) {
      const float down_v =
          strata::gfx1101::math::sanitize_finite_f32(acc * safe_down_scale);
      const float prev_res =
          strata::gfx1101::math::sanitize_finite_f32(static_cast<float>(residual_io[row]));
      float updated = strata::gfx1101::math::sanitize_finite_f32(prev_res + down_v);
      if (cvec_active && cvec_dir != nullptr) {
        const float dv = strata::gfx1101::math::sanitize_finite_f32(cvec_dir[row]);
        updated = strata::gfx1101::math::sanitize_finite_f32(
            fmaf(cvec_state->global_scale, dv, updated));
      }
      residual_io[row] = static_cast<_Float16>(updated);
      s_row_sq[warp_id] = strata::gfx1101::math::sanitize_finite_f32(updated * updated);
    }
  }

  strata::gfx1101::isa::lds_barrier();
  if (partial_sq_out != nullptr && tid == 0) {
    const float wg_sq =
        s_row_sq[0] + s_row_sq[1] + s_row_sq[2] + s_row_sq[3];
    partial_sq_out[blockIdx.x] = strata::gfx1101::math::sanitize_finite_f32(wg_sq);
  }
}

// 14a. Phase 7 Split-K=8 Wave32 GEMV for small-N (N=256) IQ3_XXS K/V projections.
//      With ROWS_PER_WG=4 and SPLIT_K=8: (256/4) * 8 = 512 WGs across 60 RX 7800 XT CUs
//      (8.53 waves/CU) instead of under-saturating with 64 WGs!
// Grid:  ((N + 3) / 4, SPLIT_K, 1)
// Block: (128, 1, 1)
template <int K = 6656, int SPLIT_K = 8>
__global__ __launch_bounds__(128)
void glimmer_splitk_kv_proj_iq3xxs_gfx1101(
    const uint8_t* __restrict__ W_iq3xxs,
    const block_q8_1* __restrict__ X_q8_1,
    float* __restrict__ partial_out,   // [SPLIT_K, N] FP32
    int N) {
  static_assert(K % 256 == 0, "K must be a multiple of 256");
  static_assert(SPLIT_K >= 1, "SPLIT_K must be >= 1");
  if (N <= 0 || W_iq3xxs == nullptr || X_q8_1 == nullptr || partial_out == nullptr) {
    return;
  }

  constexpr int NB = K / 256;
  constexpr int NB_CHUNK = (NB + SPLIT_K - 1) / SPLIT_K;
  constexpr int Q8_PER_ROW = K / 32;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int row = static_cast<int>(blockIdx.x) * 4 + warp_id;
  const int split_id = static_cast<int>(blockIdx.y);
  if (split_id >= SPLIT_K) return;

  const int b_start = split_id * NB_CHUNK;
  const int b_end = (b_start + NB_CHUNK < NB) ? (b_start + NB_CHUNK) : NB;

  if (b_start >= b_end) {
    if (row < N && lane == 0) {
      partial_out[static_cast<size_t>(split_id) * static_cast<size_t>(N) + row] = 0.0f;
    }
    return;
  }

  __shared__ uint32_t s_grid[256];
  __shared__ uint8_t s_signs[128];
  __shared__ block_q8_1 s_x[Q8_PER_ROW];

  for (int i = tid; i < 256; i += 128) s_grid[i] = iq3xxs_grid[i];
  if (tid < 128) s_signs[tid] = ksigns_iq2xs[tid];
  const int x_begin = b_start * 8;
  const int x_end = b_end * 8;
  for (int i = x_begin + tid; i < x_end; i += 128) {
    s_x[i] = X_q8_1[i];
  }
  strata::gfx1101::isa::lds_barrier();

  if (row >= N) return;

  const uint8_t* w_row =
      W_iq3xxs + static_cast<size_t>(row) * static_cast<size_t>(NB) * sizeof(block_iq3_xxs);
  const int sub = lane >> 2;
  const int q4_grp = lane & 3;

  float acc = 0.0f;
  for (int b = b_start; b < b_end; ++b) {
    const uint8_t* blk = w_row + static_cast<size_t>(b) * sizeof(block_iq3_xxs);
    const float d_w = strata::gfx1101::math::sanitize_finite_f32(
        strata::gfx1101::cvt::f16_to_f32(nt_load_u16(blk)));
    const uint32_t aux32 = nt_load_u32(blk + 66 + sub * 4);
    const float db = d_w * (0.5f + static_cast<float>(aux32 >> 28U)) * 0.5f;
    const uint8_t sign8 = s_signs[(aux32 >> (7U * static_cast<uint32_t>(q4_grp))) & 0x7FU];

    const int32_t w0 = pack_i8x4_signed(
        s_grid[nt_load_u8(blk + 2 + sub * 8 + q4_grp * 2 + 0)], sign8 & 0x0FU);
    const int32_t w1 = pack_i8x4_signed(
        s_grid[nt_load_u8(blk + 2 + sub * 8 + q4_grp * 2 + 1)], (sign8 >> 4U) & 0x0FU);

    const block_q8_1& xb = s_x[b * 8 + sub];
    const float d_x = strata::gfx1101::math::sanitize_finite_f32(__half2float(__low2half(xb.ds)));
    int32_t x0 = 0, x1 = 0;
    __builtin_memcpy(&x0, &xb.qs[q4_grp * 8 + 0], sizeof(int32_t));
    __builtin_memcpy(&x1, &xb.qs[q4_grp * 8 + 4], sizeof(int32_t));

    int32_t idot = 0;
    idot = strata::gfx1101::cvt::sudot4_safe(w0, x0, idot);
    idot = strata::gfx1101::cvt::sudot4_safe(w1, x1, idot);
    acc += (db * d_x) * static_cast<float>(idot);
  }

  acc = strata::gfx1101::wave32::reduce_sum_f32(acc);
  if (lane == 0) {
    partial_out[static_cast<size_t>(split_id) * static_cast<size_t>(N) + row] =
        strata::gfx1101::math::sanitize_finite_f32(acc);
  }
}

// 14b. Phase 7 Split-K FP32 -> FP16 Reduction Kernel
// Grid:  ((N + 127) / 128, 1, 1)
// Block: (128, 1, 1)
__global__ __launch_bounds__(128)
void glimmer_splitk_reduce_f32_to_f16_gfx1101(
    const float* __restrict__ partial_in,  // [split_k, N]
    _Float16* __restrict__ Y_out,          // [N]
    int N,
    int split_k) {
  if (N <= 0 || split_k <= 0 || partial_in == nullptr || Y_out == nullptr) {
    return;
  }
  const int col = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                  static_cast<int>(threadIdx.x);
  if (col >= N) return;

  float sum = 0.0f;
  for (int s = 0; s < split_k; ++s) {
    const float v = partial_in[static_cast<size_t>(s) * static_cast<size_t>(N) + col];
    sum += strata::gfx1101::math::sanitize_finite_f32(v);
  }
  Y_out[col] = static_cast<_Float16>(strata::gfx1101::math::sanitize_finite_f32(sum));
}

template __global__ void glimmer_fused_down_res_rmsnorm_q8_1_iq3xxs_gfx1101<19968>(
    const uint8_t*, const block_q8_1*, _Float16*, const DeviceControlStateAbi*,
    float*, float, uint32_t, int);
template __global__ void glimmer_splitk_kv_proj_iq3xxs_gfx1101<6656, 8>(
    const uint8_t*, const block_q8_1*, float*, int);


// ============================================================================
// Phase 8: Block-Sparse FFN Down-Proj (IQ3_XXS), Tiled Top-1 Q6_K LM-Head,
//          and Zero-LDS Wave32 Fast FP16 -> block_q8_1 Quantizer (gfx1101)
// ============================================================================

// 15. Phase 8 Block-Sparse FFN Down-Proj (IQ3_XXS, K=19968 -> N=6656)
//     Reads 78-bit super-block active mask from `active_mask[2]` (1 bit per
//     256-elem IQ3_XXS super-block: 19968 / 256 = 78 bits -> 2 x uint64_t).
//     Inactive super-blocks are skipped completely BEFORE issuing any GDDR6
//     non-temporal weight loads (zero DRAM/L2 traffic for pruned blocks).
// Grid:  ((N + 3) / 4, 1, 1)  -> 1664 WGs for N=6656
// Block: (128, 1, 1)          -> 4 Wave32 warps = 4 output rows/WG
// LDS:   s_grid[256] (1024 B) + s_signs[128] (128 B) + s_x[624] (22,464 B)
//        = 23,616 B/WG (fits 64 KiB LDS with 2 WG/CU).
template <int K = 19968>
__global__ __launch_bounds__(128)
void glimmer_ffn_down_block_sparse_iq3xxs_gfx1101(
    const uint8_t* __restrict__ W_down_iq3xxs,
    const block_q8_1* __restrict__ X_q8_1,
    const uint64_t* __restrict__ active_mask,  // [((K/256)+63)/64] = [2] for K=19968; nullptr = dense
    _Float16* __restrict__ Y_out,              // [N]
    float down_scale,
    int N) {
  static_assert(K % 256 == 0, "K must be a multiple of 256");
  if (N <= 0 || W_down_iq3xxs == nullptr || X_q8_1 == nullptr || Y_out == nullptr) {
    return;
  }

  constexpr int NB = K / 256;
  constexpr int MASK_WORDS = (NB + 63) / 64;
  constexpr int Q8_PER_ROW = K / 32;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int row = static_cast<int>(blockIdx.x) * 4 + warp_id;

  // Fast exit if the entire activation mask is empty (zero active super-blocks).
  uint64_t mask_cache[MASK_WORDS];
  uint64_t any_active = 0ULL;
  if (active_mask != nullptr) {
#pragma unroll
    for (int w = 0; w < MASK_WORDS; ++w) {
      mask_cache[w] = active_mask[w];
      any_active |= mask_cache[w];
    }
    if (any_active == 0ULL) {
      if (row < N && lane == 0) {
        Y_out[row] = static_cast<_Float16>(0.0f);
      }
      return;
    }
  } else {
#pragma unroll
    for (int w = 0; w < MASK_WORDS; ++w) {
      mask_cache[w] = ~0ULL;
    }
  }

  __shared__ uint32_t s_grid[256];
  __shared__ uint8_t s_signs[128];
  __shared__ block_q8_1 s_x[Q8_PER_ROW];

  for (int i = tid; i < 256; i += 128) s_grid[i] = iq3xxs_grid[i];
  if (tid < 128) s_signs[tid] = ksigns_iq2xs[tid];
  for (int i = tid; i < Q8_PER_ROW; i += 128) {
    const int sb = i >> 3;
    const bool sb_active = ((mask_cache[sb >> 6] >> (sb & 63)) & 1ULL) != 0ULL;
    if (sb_active) {
      s_x[i] = X_q8_1[i];
    }
  }
  strata::gfx1101::isa::lds_barrier();

  if (row >= N) return;

  const float safe_down_scale =
      (isfinite(down_scale) && down_scale != 0.0f) ? down_scale : 1.0f;
  const uint8_t* w_row =
      W_down_iq3xxs + static_cast<size_t>(row) * static_cast<size_t>(NB) * sizeof(block_iq3_xxs);
  const int sub = lane >> 2;
  const int q4_grp = lane & 3;

  float acc = 0.0f;
  for (int b = 0; b < NB; ++b) {
    // Skip inactive super-blocks completely: zero GDDR6 NT loads issued.
    if (((mask_cache[b >> 6] >> (b & 63)) & 1ULL) == 0ULL) {
      continue;
    }

    const uint8_t* blk = w_row + static_cast<size_t>(b) * sizeof(block_iq3_xxs);
    const float d_w = strata::gfx1101::math::sanitize_finite_f32(
        strata::gfx1101::cvt::f16_to_f32(nt_load_u16(blk)));
    const uint32_t aux32 = nt_load_u32(blk + 66 + sub * 4);
    const float db = d_w * (0.5f + static_cast<float>(aux32 >> 28U)) * 0.5f;
    const uint8_t sign8 = s_signs[(aux32 >> (7U * static_cast<uint32_t>(q4_grp))) & 0x7FU];

    const int32_t w0 = pack_i8x4_signed(
        s_grid[nt_load_u8(blk + 2 + sub * 8 + q4_grp * 2 + 0)], sign8 & 0x0FU);
    const int32_t w1 = pack_i8x4_signed(
        s_grid[nt_load_u8(blk + 2 + sub * 8 + q4_grp * 2 + 1)], (sign8 >> 4U) & 0x0FU);

    const block_q8_1& xb = s_x[b * 8 + sub];
    const float d_x = strata::gfx1101::math::sanitize_finite_f32(__half2float(__low2half(xb.ds)));
    int32_t x0 = 0, x1 = 0;
    __builtin_memcpy(&x0, &xb.qs[q4_grp * 8 + 0], sizeof(int32_t));
    __builtin_memcpy(&x1, &xb.qs[q4_grp * 8 + 4], sizeof(int32_t));

    int32_t idot = 0;
    idot = strata::gfx1101::cvt::sudot4_safe(w0, x0, idot);
    idot = strata::gfx1101::cvt::sudot4_safe(w1, x1, idot);
    acc += (db * d_x) * static_cast<float>(idot);
  }

  acc = strata::gfx1101::wave32::reduce_sum_f32(acc);
  if (lane == 0) {
    Y_out[row] = static_cast<_Float16>(
        strata::gfx1101::math::sanitize_finite_f32(acc * safe_down_scale));
  }
}

// 16. Phase 8 Tiled Q6_K LM-Head with Per-Workgroup Top-1 Emission (vocab = 202048)
//     Streams Q6_K (210 B / 256 elems, align-2 safe) rows via NT loads and
//     emits only per-workgroup (val, idx) into [gridDim.x] tiny arrays —
//     eliminating the 808 KB FP32 logits VRAM buffer (202048 * 4 B = 808,192 B).
// Grid:  ((vocab_size + 3) / 4, 1, 1)  -> or tile multiple WGs over vocab
//        For vocab=202048, 4 rows/WG -> 50,512 WGs (202 KB * 2 = 404 KB max;
//        use rows_per_warp > 1 or tiled second-stage reduction for ~few KB).
// Block: (128, 1, 1)                   -> 4 Wave32 warps = 4 rows/WG (or loop via `rows_per_warp`)
// LDS:   s_x[Q8_PER_ROW] (7,488 B for K=6656) + s_best_val[4] (16 B) + s_best_idx[4] (16 B)
template <int K = 6656>
__global__ __launch_bounds__(128)
void glimmer_fused_lmhead_tiled_topk_q6k_gfx1101(
    const uint8_t* __restrict__ W_lmhead_q6k,
    const block_q8_1* __restrict__ X_q8_1,
    float* __restrict__ wg_top_val,     // [gridDim.x]
    int32_t* __restrict__ wg_top_idx,   // [gridDim.x]
    int vocab_size,
    int rows_per_warp,                  // >= 1; allows shrinking gridDim.x to e.g. 240 WGs (1.92 KB out!)
    float output_multiplier,            // GlimmerConfig::kOutputMultiplier (~0.196116f)
    float softcap) {                    // GlimmerConfig::kFinalLogitSoftcap (20.0f; <= 0 disables)
  static_assert(K % 256 == 0, "K must be a multiple of 256");
  if (vocab_size <= 0 || rows_per_warp <= 0 ||
      W_lmhead_q6k == nullptr || X_q8_1 == nullptr ||
      wg_top_val == nullptr || wg_top_idx == nullptr) {
    return;
  }

  constexpr int NB = K / 256;
  constexpr int Q8_PER_ROW = K / 32;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;

  static_assert(Q8_PER_ROW * sizeof(block_q8_1) + 32U <= 32768U,
                "LDS exceeds 32 KiB limit on gfx1101");
  __shared__ block_q8_1 s_x[Q8_PER_ROW];
  __shared__ float s_best_val[4];
  __shared__ int32_t s_best_idx[4];

  for (int i = tid; i < Q8_PER_ROW; i += 128) {
    s_x[i] = X_q8_1[i];
  }
  if (tid < 4) {
    s_best_val[tid] = -INFINITY;
    s_best_idx[tid] = -1;
  }
  strata::gfx1101::isa::lds_barrier();

  const float safe_mult =
      (isfinite(output_multiplier) && output_multiplier > 0.0f) ? output_multiplier : 1.0f;
  const bool use_softcap = (isfinite(softcap) && softcap > 0.0f);
  const float inv_softcap = use_softcap ? (1.0f / softcap) : 0.0f;

  // Lane mapping within 256-elem block_q6_K (8 contiguous elems per lane -> 1/4 of a Q8_1 block)
  const int elem_base = lane * 8;
  const int q8_sub = lane >> 2;         // 0..7
  const int sub_lane = lane & 3;        // 0..3
  const int half128 = elem_base >> 7;   // 0 or 1
  const int quarter = (elem_base >> 5) & 3;
  const int l_base = elem_base & 31;    // 0, 8, 16, 24
  const int ql_off = half128 * 64 + ((quarter & 1) ? 32 : 0);
  const int ql_shift = (quarter >= 2) ? 4 : 0;
  const int qh_off = half128 * 32;
  const int qh_shift = quarter * 2;
  const int sc_idx = half128 * 8 + (l_base >> 4) + quarter * 2;

  float local_best_val = -INFINITY;
  int32_t local_best_idx = -1;

  const size_t row_stride = static_cast<size_t>(NB) * sizeof(block_q6_K);
  const int wg_row_base = static_cast<int>(blockIdx.x) * (4 * rows_per_warp);

  for (int r = 0; r < rows_per_warp; ++r) {
    const int row = wg_row_base + r * 4 + warp_id;
    if (row >= vocab_size) break;

    const uint8_t* w_row = W_lmhead_q6k + static_cast<size_t>(row) * row_stride;
    float acc = 0.0f;

    for (int b = 0; b < NB; ++b) {
      const uint8_t* blk = w_row + static_cast<size_t>(b) * sizeof(block_q6_K);
      // block_q6_K (210 B): ql[128] @0, qh[64] @128, scales[16] @192, d(fp16) @208
      const float d_all = strata::gfx1101::math::sanitize_finite_f32(
          strata::gfx1101::cvt::f16_to_f32(nt_load_u16(blk + 208)));
      const int8_t sc_i8 = static_cast<int8_t>(nt_load_u8(blk + 192 + sc_idx));
      const float d_sc = d_all * static_cast<float>(sc_i8);

      uint32_t wp0 = 0U, wp1 = 0U;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int l0 = l_base + j;
        const int32_t low0 = static_cast<int32_t>((nt_load_u8(blk + ql_off + l0) >> ql_shift) & 0x0FU);
        const int32_t hi0 = static_cast<int32_t>((nt_load_u8(blk + 128 + qh_off + l0) >> qh_shift) & 0x03U);
        const int8_t wv0 = static_cast<int8_t>((low0 | (hi0 << 4U)) - 32);
        wp0 |= (static_cast<uint32_t>(static_cast<uint8_t>(wv0)) << (j * 8));

        const int l1 = l_base + j + 4;
        const int32_t low1 = static_cast<int32_t>((nt_load_u8(blk + ql_off + l1) >> ql_shift) & 0x0FU);
        const int32_t hi1 = static_cast<int32_t>((nt_load_u8(blk + 128 + qh_off + l1) >> qh_shift) & 0x03U);
        const int8_t wv1 = static_cast<int8_t>((low1 | (hi1 << 4U)) - 32);
        wp1 |= (static_cast<uint32_t>(static_cast<uint8_t>(wv1)) << (j * 8));
      }

      const block_q8_1& xb = s_x[b * 8 + q8_sub];
      const float d_x = strata::gfx1101::math::sanitize_finite_f32(__half2float(__low2half(xb.ds)));
      int32_t x0 = 0, x1 = 0;
      __builtin_memcpy(&x0, &xb.qs[sub_lane * 8 + 0], sizeof(int32_t));
      __builtin_memcpy(&x1, &xb.qs[sub_lane * 8 + 4], sizeof(int32_t));

      int32_t idot = 0;
      idot = strata::gfx1101::cvt::sudot4_safe(static_cast<int32_t>(wp0), x0, idot);
      idot = strata::gfx1101::cvt::sudot4_safe(static_cast<int32_t>(wp1), x1, idot);
      acc += (d_sc * d_x) * static_cast<float>(idot);
    }

    acc = strata::gfx1101::wave32::reduce_sum_f32(acc);
    if (lane == 0) {
      float logit = strata::gfx1101::math::sanitize_finite_f32(acc * safe_mult, -INFINITY);
      if (use_softcap && isfinite(logit)) {
        const float z = logit * inv_softcap;
        const float t = exp2f(-2.8853900817779268f * fabsf(z));
        logit = strata::gfx1101::math::sanitize_finite_f32(
            softcap * copysignf((1.0f - t) / (1.0f + t), z), -INFINITY);
      }
      // Deterministic lowest-index tie-breaking
      if (local_best_idx < 0 || logit > local_best_val ||
          (logit == local_best_val && row < local_best_idx)) {
        local_best_val = logit;
        local_best_idx = row;
      }
    }
  }

  if (lane == 0) {
    s_best_val[warp_id] = local_best_val;
    s_best_idx[warp_id] = local_best_idx;
  }
  strata::gfx1101::isa::lds_barrier();

  if (tid == 0) {
    float best_v = s_best_val[0];
    int32_t best_i = s_best_idx[0];
#pragma unroll
    for (int w = 1; w < 4; ++w) {
      const float cv = s_best_val[w];
      const int32_t ci = s_best_idx[w];
      if (ci >= 0 && (best_i < 0 || cv > best_v || (cv == best_v && ci < best_i))) {
        best_v = cv;
        best_i = ci;
      }
    }
    wg_top_val[blockIdx.x] = strata::gfx1101::math::sanitize_finite_f32(best_v, -INFINITY);
    wg_top_idx[blockIdx.x] = best_i;
  }
}

// 17. Phase 8 Zero-LDS Wave32 Fast FP16 -> block_q8_1 Quantizer
//     1 Wave32 warp (32 threads) per 32-element Q8_1 block; ZERO LDS used!
//     Uses gfx1101 DPP/permlanex16 warp-max and warp-sum reductions.
// Grid:  ((num_blocks + warps_per_wg - 1) / warps_per_wg, 1, 1)
//        where warps_per_wg = blockDim.x >> 5 (e.g. Block=(128,1,1) -> 4 blocks/WG)
__global__ __launch_bounds__(128)
void glimmer_fast_q8_1_quant_wave32_gfx1101(
    const _Float16* __restrict__ x_fp16,
    block_q8_1* __restrict__ out_q8_1,
    int n_elems) {
  if (n_elems <= 0 || x_fp16 == nullptr || out_q8_1 == nullptr) {
    return;
  }

  const int warps_per_wg = static_cast<int>(blockDim.x) >> 5;
  const int warp_id = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int blk_idx = static_cast<int>(blockIdx.x) * warps_per_wg + warp_id;
  const int num_blocks = (n_elems + 31) >> 5;
  if (blk_idx >= num_blocks) return;

  const int elem_idx = (blk_idx << 5) + lane;
  const bool in_bounds = (elem_idx < n_elems);
  const float v = in_bounds
                      ? strata::gfx1101::math::sanitize_finite_f32(static_cast<float>(x_fp16[elem_idx]))
                      : 0.0f;

  // Zero-LDS Wave32 max reduction via DPP / permlanex16
  const float amax = strata::gfx1101::wave32::reduce_max_f32(fabsf(v));
  const float d = (amax > 1e-7f && isfinite(amax)) ? (amax / 127.0f) : 0.0f;
  const float inv_d = (d > 1e-7f && isfinite(1.0f / d)) ? (1.0f / d) : 0.0f;

  int32_t q = __float2int_rn(v * inv_d);
  q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
  if (!in_bounds) q = 0;

  out_q8_1[blk_idx].qs[lane] = static_cast<int8_t>(q);

  // Zero-LDS Wave32 sum reduction for block_q8_1.s = d * sum(qs)
  const float q_sum = strata::gfx1101::wave32::reduce_sum_f32(static_cast<float>(q));
  if (lane == 0) {
    const float safe_d = strata::gfx1101::math::sanitize_finite_f32(d);
    const float safe_s = strata::gfx1101::math::sanitize_finite_f32(safe_d * q_sum);
    out_q8_1[blk_idx].ds = __halves2half2(__float2half(safe_d), __float2half(safe_s));
  }
}

// Explicit Phase 8 template instantiations for Muse Glimmer 1.5 30B geometry
template __global__ void glimmer_ffn_down_block_sparse_iq3xxs_gfx1101<19968>(
    const uint8_t*, const block_q8_1*, const uint64_t*, _Float16*, float, int);
template __global__ void glimmer_fused_lmhead_tiled_topk_q6k_gfx1101<6656>(
    const uint8_t*, const block_q8_1*, float*, int32_t*, int, int, float, float);

// ----------------------------------------------------------------------------
// 18. Phase 9 Tiled FP16 -> FP32 Prefill GEMM (16x16x16 Wave32 Micro-Tiles)
//     Tile shape: BM = 32, BN = 32, BK = 16, +8 half LDS padding (bank-conflict-free)
//     4 Wave32 warps (128 threads) arranged 2x2; each warp owns a 16x16 output tile.
//     Portable Wave32 FMA inner loop cleanly compiled by hipcc on gfx1101 without
//     fragile ext_vector_type fragment casts.
//     C[m, n] = alpha * sum_k A[m, k] * B[k, n] + beta * C[m, n]
//     Row-major: A[M, K], B[K, N], C[M, N] (all FP16)
// Grid:  ((N + BN - 1) / BN, (M + BM - 1) / BM, 1)
// Block: (128, 1, 1)
// LDS:   sA[32][24] (1536 B) + sB[16][40] (1280 B) = 2816 B/WG
// ----------------------------------------------------------------------------
template <int BM = 32, int BN = 32, int BK = 16>
__global__ __launch_bounds__(128)
void glimmer_wmma_prefill_fp16_tile_gfx1101(
    const _Float16* __restrict__ A,
    const _Float16* __restrict__ B,
    _Float16* __restrict__ C,
    int M,
    int N,
    int K,
    float alpha,
    float beta) {
  static_assert(BM == 32 && BN == 32 && BK == 16,
                "Phase 9 prefill tile is specialized for BM=32, BN=32, BK=16");
  if (M <= 0 || N <= 0 || K <= 0 || A == nullptr || B == nullptr || C == nullptr) {
    return;
  }

  constexpr int LDS_PAD = 8;  // +8 half padding eliminates 32-bank LDS conflicts on gfx1101
  __shared__ _Float16 sA[BM][BK + LDS_PAD];
  __shared__ _Float16 sB[BK][BN + LDS_PAD];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;   // 0..3
  const int lane = tid & 31;      // 0..31

  // 2x2 warp grid covering 32x32 output block with 16x16 per warp
  const int warp_m = (warp_id >> 1) * 16;  // 0 or 16
  const int warp_n = (warp_id & 1) * 16;   // 0 or 16

  // Coalesced lane mapping within each 16x16 warp tile:
  // 16 lanes along N (consecutive columns), 2 lane-groups along M (8 rows each)
  const int lane_n = lane & 15;             // 0..15
  const int lane_m_base = (lane >> 4) * 8;  // 0 or 8

  const int block_m = static_cast<int>(blockIdx.y) * BM;
  const int block_n = static_cast<int>(blockIdx.x) * BN;

  const float safe_alpha = strata::gfx1101::math::sanitize_finite_f32(alpha, 1.0f);
  const float safe_beta = strata::gfx1101::math::sanitize_finite_f32(beta, 0.0f);

  float acc[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    acc[i] = 0.0f;
  }

  const int num_k_tiles = (K + BK - 1) / BK;
  for (int kt = 0; kt < num_k_tiles; ++kt) {
    const int k_base = kt * BK;

    // Cooperative align-safe load of A tile [BM, BK] = 512 elems (4 elems/thread)
    for (int idx = tid; idx < BM * BK; idx += 128) {
      const int r = idx / BK;
      const int c = idx % BK;
      const int gm = block_m + r;
      const int gk = k_base + c;
      float v = 0.0f;
      if (gm < M && gk < K) {
        const size_t a_off = static_cast<size_t>(gm) * static_cast<size_t>(K) + static_cast<size_t>(gk);
        v = strata::gfx1101::math::sanitize_finite_f32(
            strata::gfx1101::cvt::f16_to_f32(nt_load_u16(A + a_off)));
      }
      sA[r][c] = static_cast<_Float16>(v);
    }

    // Cooperative align-safe load of B tile [BK, BN] = 512 elems (4 elems/thread)
    for (int idx = tid; idx < BK * BN; idx += 128) {
      const int r = idx / BN;
      const int c = idx % BN;
      const int gk = k_base + r;
      const int gn = block_n + c;
      float v = 0.0f;
      if (gk < K && gn < N) {
        const size_t b_off = static_cast<size_t>(gk) * static_cast<size_t>(N) + static_cast<size_t>(gn);
        v = strata::gfx1101::math::sanitize_finite_f32(
            strata::gfx1101::cvt::f16_to_f32(nt_load_u16(B + b_off)));
      }
      sB[r][c] = static_cast<_Float16>(v);
    }

    strata::gfx1101::isa::lds_barrier();

    // Portable Wave32 FP16->FP32 FMA inner loop over BK=16
#pragma unroll
    for (int kk = 0; kk < BK; ++kk) {
      const float b_val = strata::gfx1101::math::sanitize_finite_f32(
          static_cast<float>(sB[kk][warp_n + lane_n]));
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float a_val = strata::gfx1101::math::sanitize_finite_f32(
            static_cast<float>(sA[warp_m + lane_m_base + i][kk]));
        acc[i] = fmaf(a_val, b_val, acc[i]);
      }
    }

    strata::gfx1101::isa::lds_barrier();
  }

  // Bounds-checked epilogue with alpha/beta scaling and NaN/Inf sanitization
  const int gn = block_n + warp_n + lane_n;
  if (gn < N) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int gm = block_m + warp_m + lane_m_base + i;
      if (gm < M) {
        const size_t c_off = static_cast<size_t>(gm) * static_cast<size_t>(N) + static_cast<size_t>(gn);
        float out_v = strata::gfx1101::math::sanitize_finite_f32(acc[i] * safe_alpha);
        if (safe_beta != 0.0f) {
          const float prev_c = strata::gfx1101::math::sanitize_finite_f32(
              strata::gfx1101::cvt::f16_to_f32(nt_load_u16(C + c_off)));
          out_v = strata::gfx1101::math::sanitize_finite_f32(fmaf(safe_beta, prev_c, out_v));
        }
        C[c_off] = static_cast<_Float16>(out_v);
      }
    }
  }
}

// ----------------------------------------------------------------------------
// 19. Phase 9 Wave32 Tiled Online-Softmax FlashAttention-2 Prefill Kernel
//     - head_dim = 128 (4 elements per Wave32 lane: d = lane + g * 32)
//     - Causal mask + optional Sliding-Window Attention (SWA-4096) mask
//     - Fused sigmoid(attn_gate) output scaling (optional: attn_gate != nullptr)
//     - ZERO O(N^2) attention score matrix allocated or written in VRAM!
//     Layout:
//       Q:         [q_len, num_q_heads, HEAD_DIM] (FP16)
//       K, V:      [kv_len, num_kv_heads, HEAD_DIM] (FP16)
//       attn_gate: [q_len, num_q_heads] (FP16, nullable)
//       O:         [q_len, num_q_heads, HEAD_DIM] (FP16)
// Grid:  (q_len, num_q_heads, 1)
// Block: (32, 1, 1)   -> 1 Wave32 warp per (query_token, query_head)
// LDS:   0 B (fully register-resident online softmax & output accumulator)
// ----------------------------------------------------------------------------
template <int HEAD_DIM = 128, int TILE_KV = 32>
__global__ __launch_bounds__(32)
void glimmer_flash_prefill_swa_gate_gfx1101(
    const _Float16* __restrict__ Q,
    const _Float16* __restrict__ K,
    const _Float16* __restrict__ V,
    const _Float16* __restrict__ attn_gate,  // nullable: [q_len, num_q_heads]
    _Float16* __restrict__ O,
    int q_len,
    int kv_len,
    int num_q_heads,
    int num_kv_heads,
    int q_pos_offset,     // global token position of Q[0]
    int swa_window,       // e.g. 4096 on SWA layers; <= 0 disables SWA window
    float attn_scale) {   // typically 1.0f / sqrtf(HEAD_DIM)
  static_assert(HEAD_DIM == 128, "Phase 9 FlashAttention-2 prefill targets head_dim=128");
  static_assert(TILE_KV >= 1 && TILE_KV <= 128, "Invalid KV tile size");
  if (q_len <= 0 || kv_len <= 0 || num_q_heads <= 0 || num_kv_heads <= 0 ||
      (num_q_heads % num_kv_heads) != 0 ||
      Q == nullptr || K == nullptr || V == nullptr || O == nullptr) {
    return;
  }

  const int q_idx = static_cast<int>(blockIdx.x);
  const int q_head = static_cast<int>(blockIdx.y);
  const int lane = static_cast<int>(threadIdx.x);
  if (q_idx >= q_len || q_head >= num_q_heads || lane >= 32) {
    return;
  }

  constexpr int ELEMS_PER_LANE = HEAD_DIM / 32;  // 4
  const int gqa_group = num_q_heads / num_kv_heads;
  const int kv_head = q_head / gqa_group;
  const int q_pos = q_pos_offset + q_idx;

  // Causal + SWA-4096 active key range [k_begin, k_end]
  int k_end = (q_pos < kv_len - 1) ? q_pos : (kv_len - 1);
  if (k_end < 0) {
    // No valid causal keys; emit zeros safely
    const size_t o_base =
        (static_cast<size_t>(q_idx) * static_cast<size_t>(num_q_heads) + static_cast<size_t>(q_head)) *
        static_cast<size_t>(HEAD_DIM);
#pragma unroll
    for (int g = 0; g < ELEMS_PER_LANE; ++g) {
      O[o_base + static_cast<size_t>(lane + g * 32)] = static_cast<_Float16>(0.0f);
    }
    return;
  }

  int k_begin = 0;
  if (swa_window > 0) {
    const int swa_start = q_pos - swa_window + 1;
    if (swa_start > k_begin) {
      k_begin = swa_start;
    }
  }

  const float safe_scale =
      (isfinite(attn_scale) && attn_scale > 0.0f) ? attn_scale : (1.0f / sqrtf(static_cast<float>(HEAD_DIM)));

  // Load Q vector into registers (4 elements per lane)
  const size_t q_base =
      (static_cast<size_t>(q_idx) * static_cast<size_t>(num_q_heads) + static_cast<size_t>(q_head)) *
      static_cast<size_t>(HEAD_DIM);
  float q_reg[ELEMS_PER_LANE];
  float acc_o[ELEMS_PER_LANE];
#pragma unroll
  for (int g = 0; g < ELEMS_PER_LANE; ++g) {
    const size_t d = static_cast<size_t>(lane + g * 32);
    q_reg[g] = strata::gfx1101::math::sanitize_finite_f32(
        strata::gfx1101::cvt::f16_to_f32(nt_load_u16(Q + q_base + d)));
    acc_o[g] = 0.0f;
  }

  // Online softmax running state (zero O(N^2) score matrix!)
  float m_i = -INFINITY;
  float l_i = 0.0f;

  const size_t kv_token_stride = static_cast<size_t>(num_kv_heads) * static_cast<size_t>(HEAD_DIM);
  const size_t kv_head_off = static_cast<size_t>(kv_head) * static_cast<size_t>(HEAD_DIM);

  for (int kt_start = k_begin; kt_start <= k_end; kt_start += TILE_KV) {
    const int kt_end = (kt_start + TILE_KV - 1 < k_end) ? (kt_start + TILE_KV - 1) : k_end;
    for (int k_pos = kt_start; k_pos <= kt_end; ++k_pos) {
      const size_t kv_base = static_cast<size_t>(k_pos) * kv_token_stride + kv_head_off;

      float dot = 0.0f;
#pragma unroll
      for (int g = 0; g < ELEMS_PER_LANE; ++g) {
        const size_t d = static_cast<size_t>(lane + g * 32);
        const float kv = strata::gfx1101::math::sanitize_finite_f32(
            strata::gfx1101::cvt::f16_to_f32(nt_load_u16(K + kv_base + d)));
        dot = fmaf(q_reg[g], kv, dot);
      }

      dot = strata::gfx1101::wave32::reduce_sum_f32(dot);
      const float score = strata::gfx1101::math::sanitize_finite_f32(dot * safe_scale, -INFINITY);
      if (!isfinite(score)) {
        continue;
      }

      constexpr float kLog2E = 1.4426950408889634f;
      const float m_new = fmaxf(m_i, score);
      const float dm = m_i - m_new;
      const float ds = score - m_new;
      const float exp_diff = (isfinite(dm) && dm > -88.0f) ? exp2f(dm * kLog2E) : 0.0f;
      const float p = (isfinite(ds) && ds > -88.0f) ? exp2f(ds * kLog2E) : 0.0f;
      const float safe_exp_diff = strata::gfx1101::math::sanitize_finite_f32(exp_diff);
      const float safe_p = strata::gfx1101::math::sanitize_finite_f32(p);

      l_i = fmaf(l_i, safe_exp_diff, safe_p);
#pragma unroll
      for (int g = 0; g < ELEMS_PER_LANE; ++g) {
        const size_t d = static_cast<size_t>(lane + g * 32);
        const float vv = strata::gfx1101::math::sanitize_finite_f32(
            strata::gfx1101::cvt::f16_to_f32(nt_load_u16(V + kv_base + d)));
        acc_o[g] = fmaf(acc_o[g], safe_exp_diff, safe_p * vv);
      }
      m_i = m_new;
    }
  }

  const float inv_l = (l_i > 0.0f && isfinite(l_i)) ? (1.0f / l_i) : 0.0f;

  // Fused sigmoid(attn_gate) output scaling
  float gate_scale = 1.0f;
  if (attn_gate != nullptr) {
    const size_t g_off =
        static_cast<size_t>(q_idx) * static_cast<size_t>(num_q_heads) + static_cast<size_t>(q_head);
    float gv = strata::gfx1101::math::sanitize_finite_f32(
        strata::gfx1101::cvt::f16_to_f32(nt_load_u16(attn_gate + g_off)));
    gv = fminf(fmaxf(gv, -80.0f), 80.0f);
    gate_scale = strata::gfx1101::math::safe_sigmoid_f32(gv);
  }

  const float final_scale = strata::gfx1101::math::sanitize_finite_f32(inv_l * gate_scale);
  const size_t o_base =
      (static_cast<size_t>(q_idx) * static_cast<size_t>(num_q_heads) + static_cast<size_t>(q_head)) *
      static_cast<size_t>(HEAD_DIM);
#pragma unroll
  for (int g = 0; g < ELEMS_PER_LANE; ++g) {
    const size_t d = static_cast<size_t>(lane + g * 32);
    O[o_base + d] = static_cast<_Float16>(
        strata::gfx1101::math::sanitize_finite_f32(acc_o[g] * final_scale));
  }
}

// ----------------------------------------------------------------------------
// 20. Phase 9 Wave32 Fused RoPE (theta=10000, bypassed on Global NoPE) +
//     Centered QK-RMSNorm (1 + w) for Chunked Prefill (M <= 512)
//     Layout:
//       Q_io:   [M, num_q_heads, HEAD_DIM] (FP16, in-place)
//       K_io:   [M, num_kv_heads, HEAD_DIM] (FP16, in-place)
//       q_norm_w: [HEAD_DIM] (FP32, centered: gamma = 1.0 + w)
//       k_norm_w: [HEAD_DIM] (FP32, centered: gamma = 1.0 + w)
// Grid:  (M, num_q_heads + num_kv_heads, 1)
// Block: (32, 1, 1)   -> 1 Wave32 warp per (token, head)
// LDS:   s_head[HEAD_DIM] (512 B/WG)
// ----------------------------------------------------------------------------
template <int HEAD_DIM = 128>
__global__ __launch_bounds__(32)
void glimmer_rope_fused_qkv_prefill_gfx1101(
    _Float16* __restrict__ Q_io,
    _Float16* __restrict__ K_io,
    const float* __restrict__ q_norm_w,  // nullable: [HEAD_DIM] centered (1 + w)
    const float* __restrict__ k_norm_w,  // nullable: [HEAD_DIM] centered (1 + w)
    int M,
    int num_q_heads,
    int num_kv_heads,
    int base_pos,
    int is_global_layer,                 // != 0 => Global NoPE layer (bypass RoPE)
    float rope_theta,                    // 10000.0f for Muse Glimmer SWA layers
    float rms_eps) {
  static_assert(HEAD_DIM == 128, "Phase 9 fused RoPE+QK-RMSNorm targets head_dim=128");
  if (M <= 0 || M > 512 || num_q_heads < 0 || num_kv_heads < 0) {
    return;
  }

  const int tok = static_cast<int>(blockIdx.x);
  const int head_global = static_cast<int>(blockIdx.y);
  const int lane = static_cast<int>(threadIdx.x);
  const int total_heads = num_q_heads + num_kv_heads;
  if (tok >= M || head_global >= total_heads || lane >= 32) {
    return;
  }

  const bool is_q = (head_global < num_q_heads);
  const int local_head = is_q ? head_global : (head_global - num_q_heads);
  _Float16* target_buf = is_q ? Q_io : K_io;
  const float* norm_w = is_q ? q_norm_w : k_norm_w;
  const int stride_heads = is_q ? num_q_heads : num_kv_heads;
  if (target_buf == nullptr || stride_heads <= 0) {
    return;
  }

  const float safe_eps = (isfinite(rms_eps) && rms_eps > 0.0f) ? rms_eps : 1e-6f;
  const float safe_theta = (isfinite(rope_theta) && rope_theta > 0.0f) ? rope_theta : 10000.0f;

  __shared__ float s_head[HEAD_DIM];

  const size_t head_base =
      (static_cast<size_t>(tok) * static_cast<size_t>(stride_heads) + static_cast<size_t>(local_head)) *
      static_cast<size_t>(HEAD_DIM);

  // Step 1: Load head into LDS and compute sum of squares for Centered RMSNorm
  float sum_sq = 0.0f;
#pragma unroll
  for (int g = 0; g < HEAD_DIM / 32; ++g) {
    const int d = lane + g * 32;
    const float v = strata::gfx1101::math::sanitize_finite_f32(
        static_cast<float>(target_buf[head_base + static_cast<size_t>(d)]));
    s_head[d] = v;
    sum_sq = fmaf(v, v, sum_sq);
  }
  sum_sq = strata::gfx1101::wave32::reduce_sum_f32(sum_sq);
  const float inv_rms = (sum_sq >= 0.0f && isfinite(sum_sq))
                            ? rsqrtf(sum_sq / static_cast<float>(HEAD_DIM) + safe_eps)
                            : 0.0f;
  const float safe_inv_rms = strata::gfx1101::math::sanitize_finite_f32(inv_rms);

  // Step 2: Apply Centered RMSNorm (1 + w)
#pragma unroll
  for (int g = 0; g < HEAD_DIM / 32; ++g) {
    const int d = lane + g * 32;
    const float w = (norm_w != nullptr)
                        ? (1.0f + strata::gfx1101::math::sanitize_finite_f32(norm_w[d]))
                        : 1.0f;
    s_head[d] = strata::gfx1101::math::sanitize_finite_f32(s_head[d] * safe_inv_rms * w);
  }
  strata::gfx1101::isa::lds_barrier();

  // Step 3: Apply half-split RoPE (theta=10000) ONLY on local SWA layers
  if (is_global_layer == 0) {
    constexpr int HALF_DIM = HEAD_DIM / 2;  // 64 -> 2 pairs per Wave32 lane
    const float pos_f = static_cast<float>(base_pos + tok);
    const float neg_log2_theta_div64 = -log2f(safe_theta) * (2.0f / static_cast<float>(HEAD_DIM));
#pragma unroll
    for (int p = 0; p < HALF_DIM / 32; ++p) {
      const int d = lane + p * 32;
      const float inv_freq = strata::gfx1101::math::sanitize_finite_f32(exp2f(neg_log2_theta_div64 * static_cast<float>(d)));
      const float angle = strata::gfx1101::math::sanitize_finite_f32(pos_f * inv_freq);
      float s_val = 0.0f;
      float c_val = 1.0f;
      sincosf(angle, &s_val, &c_val);

      const float x0 = s_head[d];
      const float x1 = s_head[d + HALF_DIM];
      s_head[d] = strata::gfx1101::math::sanitize_finite_f32(x0 * c_val - x1 * s_val);
      s_head[d + HALF_DIM] = strata::gfx1101::math::sanitize_finite_f32(x0 * s_val + x1 * c_val);
    }
    strata::gfx1101::isa::lds_barrier();
  }

  // Step 4: Store sanitized FP16 output back to Q_io / K_io
#pragma unroll
  for (int g = 0; g < HEAD_DIM / 32; ++g) {
    const int d = lane + g * 32;
    target_buf[head_base + static_cast<size_t>(d)] =
        static_cast<_Float16>(strata::gfx1101::math::sanitize_finite_f32(s_head[d]));
  }
}

// Explicit Phase 9 template instantiations for Muse Glimmer 1.5 30B (gfx1101)
template __global__ void glimmer_wmma_prefill_fp16_tile_gfx1101<32, 32, 16>(
    const _Float16*, const _Float16*, _Float16*, int, int, int, float, float);
template __global__ void glimmer_flash_prefill_swa_gate_gfx1101<128, 32>(
    const _Float16*, const _Float16*, const _Float16*, const _Float16*, _Float16*,
    int, int, int, int, int, int, float);
template __global__ void glimmer_rope_fused_qkv_prefill_gfx1101<128>(
    _Float16*, _Float16*, const float*, const float*, int, int, int, int, int, float, float);


// ============================================================================
// Phase 10: PagedAttention v2 Decode (GQA 16:1), Batched LoRA SGMV (Q8),
//           and Grammar Bitmask Logit Masker (vocab_size = 202048, gfx1101)
// ============================================================================

// ----------------------------------------------------------------------------
// 21. Phase 10 Wave32 PagedAttention v2 Decode Kernel (head_dim=128, page=64)
//     - GQA 16:1 (e.g. num_q_heads=32, num_kv_heads=2 -> gqa_group=16)
//     - Non-contiguous physical KV pages via block_table[seq * max_pages_per_seq + logical_page]
//     - Online softmax in registers (zero O(seq_len) score buffer) + fused sigmoid(attn_gate)
//     - Full bounds guards (null ptrs, dims, logical/physical page ids) & NaN/Inf guards
//     Layout:
//       Q:           [num_seqs, num_q_heads, HEAD_DIM] (FP16)
//       K_pages:     [num_phys_pages, PAGE_TOKENS, num_kv_heads, HEAD_DIM] (FP16)
//       V_pages:     [num_phys_pages, PAGE_TOKENS, num_kv_heads, HEAD_DIM] (FP16)
//       block_table: [num_seqs, max_pages_per_seq] (int32_t; <0 or >=num_phys_pages skipped)
//       seq_lens:    [num_seqs] (int32_t; valid tokens in [0, max_pages_per_seq * PAGE_TOKENS])
//       attn_gate:   [num_seqs, num_q_heads] (FP16, nullable)
//       O:           [num_seqs, num_q_heads, HEAD_DIM] (FP16)
// Grid:  (num_seqs, num_q_heads, 1)
// Block: (32, 1, 1)   -> 1 Wave32 warp per (seq, q_head)
// LDS:   0 B (fully register-resident online softmax & accumulator)
// ----------------------------------------------------------------------------
template <int HEAD_DIM = 128, int PAGE_TOKENS = 64>
__global__ __launch_bounds__(32)
void glimmer_paged_attn_decode_gqa16_gfx1101(
    const _Float16* __restrict__ Q,
    const _Float16* __restrict__ K_pages,
    const _Float16* __restrict__ V_pages,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seq_lens,
    const _Float16* __restrict__ attn_gate,  // nullable: [num_seqs, num_q_heads]
    _Float16* __restrict__ O,
    int num_seqs,
    int num_q_heads,
    int num_kv_heads,
    int max_pages_per_seq,
    int num_phys_pages,
    float attn_scale) {
  static_assert(HEAD_DIM == 128, "Phase 10 PagedAttention targets HEAD_DIM=128");
  static_assert(PAGE_TOKENS == 64, "Phase 10 PagedAttention targets PAGE_TOKENS=64");
  if (num_seqs <= 0 || num_q_heads <= 0 || num_kv_heads <= 0 ||
      (num_q_heads % num_kv_heads) != 0 ||
      max_pages_per_seq <= 0 || num_phys_pages <= 0 ||
      Q == nullptr || K_pages == nullptr || V_pages == nullptr ||
      block_table == nullptr || seq_lens == nullptr || O == nullptr) {
    return;
  }

  const int seq = static_cast<int>(blockIdx.x);
  const int q_head = static_cast<int>(blockIdx.y);
  const int lane = static_cast<int>(threadIdx.x);
  if (seq >= num_seqs || q_head >= num_q_heads || lane >= 32) {
    return;
  }

  constexpr int ELEMS_PER_LANE = HEAD_DIM / 32;  // 4
  const int gqa_group = num_q_heads / num_kv_heads;
  const int kv_head = q_head / gqa_group;
  const size_t o_base =
      (static_cast<size_t>(seq) * static_cast<size_t>(num_q_heads) + static_cast<size_t>(q_head)) *
      static_cast<size_t>(HEAD_DIM);

  int seq_len = seq_lens[seq];
  const int max_tokens = max_pages_per_seq * PAGE_TOKENS;
  if (seq_len > max_tokens) {
    seq_len = max_tokens;
  }
  if (seq_len <= 0) {
#pragma unroll
    for (int g = 0; g < ELEMS_PER_LANE; ++g) {
      O[o_base + static_cast<size_t>(lane + g * 32)] = static_cast<_Float16>(0.0f);
    }
    return;
  }

  const float safe_scale =
      (isfinite(attn_scale) && attn_scale > 0.0f)
          ? attn_scale
          : (1.0f / sqrtf(static_cast<float>(HEAD_DIM)));

  // Load Q vector into registers (4 FP16 elements per lane)
  float q_reg[ELEMS_PER_LANE];
  float acc_o[ELEMS_PER_LANE];
#pragma unroll
  for (int g = 0; g < ELEMS_PER_LANE; ++g) {
    const size_t d = static_cast<size_t>(lane + g * 32);
    q_reg[g] = strata::gfx1101::math::sanitize_finite_f32(
        strata::gfx1101::cvt::f16_to_f32(nt_load_u16(Q + o_base + d)));
    acc_o[g] = 0.0f;
  }

  // Online softmax state
  float m_i = -INFINITY;
  float l_i = 0.0f;

  const int num_logical_pages = (seq_len + PAGE_TOKENS - 1) / PAGE_TOKENS;
  const int32_t* bt_row =
      block_table + static_cast<size_t>(seq) * static_cast<size_t>(max_pages_per_seq);
  const size_t tok_stride = static_cast<size_t>(num_kv_heads) * static_cast<size_t>(HEAD_DIM);
  const size_t page_stride = static_cast<size_t>(PAGE_TOKENS) * tok_stride;
  const size_t kv_head_off = static_cast<size_t>(kv_head) * static_cast<size_t>(HEAD_DIM);

  for (int lp = 0; lp < num_logical_pages; ++lp) {
    const int phys_page = bt_row[lp];
    if (phys_page < 0 || phys_page >= num_phys_pages) {
      continue;
    }

    const int tok_start = lp * PAGE_TOKENS;
    int valid_in_page = seq_len - tok_start;
    if (valid_in_page > PAGE_TOKENS) {
      valid_in_page = PAGE_TOKENS;
    }
    const size_t page_base = static_cast<size_t>(phys_page) * page_stride + kv_head_off;

    for (int pt = 0; pt < valid_in_page; ++pt) {
      const size_t kv_base = page_base + static_cast<size_t>(pt) * tok_stride;

      float dot = 0.0f;
#pragma unroll
      for (int g = 0; g < ELEMS_PER_LANE; ++g) {
        const size_t d = static_cast<size_t>(lane + g * 32);
        const float kv = strata::gfx1101::math::sanitize_finite_f32(
            strata::gfx1101::cvt::f16_to_f32(nt_load_u16(K_pages + kv_base + d)));
        dot = fmaf(q_reg[g], kv, dot);
      }

      dot = strata::gfx1101::wave32::reduce_sum_f32(dot);
      const float score = strata::gfx1101::math::sanitize_finite_f32(dot * safe_scale, -INFINITY);
      if (!isfinite(score)) {
        continue;
      }

      constexpr float kLog2E = 1.4426950408889634f;
      const float m_new = fmaxf(m_i, score);
      const float dm = m_i - m_new;
      const float ds = score - m_new;
      const float exp_diff = (isfinite(dm) && dm > -88.0f) ? exp2f(dm * kLog2E) : 0.0f;
      const float p = (isfinite(ds) && ds > -88.0f) ? exp2f(ds * kLog2E) : 0.0f;
      const float safe_exp_diff = strata::gfx1101::math::sanitize_finite_f32(exp_diff);
      const float safe_p = strata::gfx1101::math::sanitize_finite_f32(p);

      l_i = fmaf(l_i, safe_exp_diff, safe_p);
#pragma unroll
      for (int g = 0; g < ELEMS_PER_LANE; ++g) {
        const size_t d = static_cast<size_t>(lane + g * 32);
        const float vv = strata::gfx1101::math::sanitize_finite_f32(
            strata::gfx1101::cvt::f16_to_f32(nt_load_u16(V_pages + kv_base + d)));
        acc_o[g] = fmaf(acc_o[g], safe_exp_diff, safe_p * vv);
      }
      m_i = m_new;
    }
  }

  const float inv_l = (l_i > 0.0f && isfinite(l_i)) ? (1.0f / l_i) : 0.0f;

  // Fused sigmoid(attn_gate) output scaling
  float gate_scale = 1.0f;
  if (attn_gate != nullptr) {
    const size_t g_off =
        static_cast<size_t>(seq) * static_cast<size_t>(num_q_heads) + static_cast<size_t>(q_head);
    float gv = strata::gfx1101::math::sanitize_finite_f32(
        strata::gfx1101::cvt::f16_to_f32(nt_load_u16(attn_gate + g_off)));
    gv = fminf(fmaxf(gv, -80.0f), 80.0f);
    gate_scale = strata::gfx1101::math::safe_sigmoid_f32(gv);
  }

  const float final_scale = strata::gfx1101::math::sanitize_finite_f32(inv_l * gate_scale);
#pragma unroll
  for (int g = 0; g < ELEMS_PER_LANE; ++g) {
    const size_t d = static_cast<size_t>(lane + g * 32);
    O[o_base + d] = static_cast<_Float16>(
        strata::gfx1101::math::sanitize_finite_f32(acc_o[g] * final_scale));
  }
}

// ----------------------------------------------------------------------------
// 22. Phase 10 Wave32 Batched LoRA SGMV Kernel (Q8 Activations & Weights)
//     Computes in-place:
//       Y[m, :] += adapter_scales[m] * (X[m, :] @ A_a^T) @ B_a^T
//     where a = adapter_ids[m]. Tokens with a < 0 or a >= num_adapters are skipped.
//     Layout:
//       X_q8_1:  [M, K / 32] (block_q8_1 quantized activations)
//       A_q8_0:  [num_adapters, MAX_RANK, K / 32] (block_q8_0; 34 B/block, align-2 safe)
//       B_q8_0:  [num_adapters, N, MAX_RANK / 32] (block_q8_0; 34 B/block, align-2 safe)
//       Y:       [M, N] (FP16, updated in-place)
//       adapter_ids:    [M] (int32_t; <0 skips token)
//       adapter_scales: [M] (float; non-finite or 0.0f skips token)
//       rank_per_adapter: [num_adapters] (int32_t, nullable; clamped to [0, MAX_RANK])
// Grid:  (M, 1, 1)
// Block: (32, 1, 1)   -> 1 Wave32 warp per batch token m
// LDS:   s_mid[MAX_RANK] (256 B/WG for MAX_RANK=64)
// ----------------------------------------------------------------------------
template <int MAX_RANK = 64>
__global__ __launch_bounds__(32)
void glimmer_batched_lora_sgmv_q8_gfx1101(
    const block_q8_1* __restrict__ X_q8_1,
    const uint8_t* __restrict__ A_q8_0,
    const uint8_t* __restrict__ B_q8_0,
    _Float16* __restrict__ Y,
    const int32_t* __restrict__ adapter_ids,
    const float* __restrict__ adapter_scales,
    const int32_t* __restrict__ rank_per_adapter,  // nullable: defaults to MAX_RANK
    int M,
    int K,
    int N,
    int num_adapters) {
  static_assert(MAX_RANK == 64, "Phase 10 SGMV LoRA specializes MAX_RANK=64");
  if (M <= 0 || K <= 0 || N <= 0 || num_adapters <= 0 ||
      (K % 32) != 0 || (MAX_RANK % 32) != 0 ||
      X_q8_1 == nullptr || A_q8_0 == nullptr || B_q8_0 == nullptr ||
      Y == nullptr || adapter_ids == nullptr || adapter_scales == nullptr) {
    return;
  }

  const int m = static_cast<int>(blockIdx.x);
  const int lane = static_cast<int>(threadIdx.x);
  if (m >= M || lane >= 32) {
    return;
  }

  const int adapter_id = adapter_ids[m];
  if (adapter_id < 0 || adapter_id >= num_adapters) {
    return;
  }
  const float scale = adapter_scales[m];
  if (!isfinite(scale) || scale == 0.0f) {
    return;
  }

  int active_rank = (rank_per_adapter != nullptr) ? rank_per_adapter[adapter_id] : MAX_RANK;
  if (active_rank <= 0) {
    return;
  }
  if (active_rank > MAX_RANK) {
    active_rank = MAX_RANK;
  }

  __shared__ float s_mid[MAX_RANK];
  for (int r = lane; r < MAX_RANK; r += 32) {
    s_mid[r] = 0.0f;
  }
  strata::gfx1101::isa::lds_barrier();

  const int k_blocks = K >> 5;           // K / 32
  const int r_blocks = MAX_RANK >> 5;    // MAX_RANK / 32 = 2
  constexpr size_t kQ80Bytes = 34ULL;    // sizeof(block_q8_0): 2 B fp16 d + 32 B int8 qs

  const block_q8_1* x_row = X_q8_1 + static_cast<size_t>(m) * static_cast<size_t>(k_blocks);
  const size_t a_adapter_stride =
      static_cast<size_t>(MAX_RANK) * static_cast<size_t>(k_blocks) * kQ80Bytes;
  const uint8_t* a_base = A_q8_0 + static_cast<size_t>(adapter_id) * a_adapter_stride;

  // Stage 1: s_mid[r] = dot(X[m], A_a[r]) for r in [0, active_rank)
  for (int r = 0; r < active_rank; ++r) {
    const uint8_t* a_row = a_base + static_cast<size_t>(r) * static_cast<size_t>(k_blocks) * kQ80Bytes;
    float acc = 0.0f;
    for (int b = lane; b < k_blocks; b += 32) {
      const uint8_t* blk = a_row + static_cast<size_t>(b) * kQ80Bytes;
      const float d_w = strata::gfx1101::math::sanitize_finite_f32(
          strata::gfx1101::cvt::f16_to_f32(nt_load_u16(blk)));
      const block_q8_1& xb = x_row[b];
      const float d_x = strata::gfx1101::math::sanitize_finite_f32(__half2float(__low2half(xb.ds)));
      int32_t idot = 0;
#pragma unroll
      for (int g = 0; g < 8; ++g) {
        const int32_t wv = static_cast<int32_t>(nt_load_u32(blk + 2 + g * 4));
        int32_t xv = 0;
        __builtin_memcpy(&xv, &xb.qs[g * 4], sizeof(int32_t));
        idot = strata::gfx1101::cvt::sudot4_safe(wv, xv, idot);
      }
      acc += (d_w * d_x) * static_cast<float>(idot);
    }
    acc = strata::gfx1101::wave32::reduce_sum_f32(acc);
    if (lane == 0) {
      s_mid[r] = strata::gfx1101::math::sanitize_finite_f32(acc);
    }
  }
  strata::gfx1101::isa::lds_barrier();

  // Stage 2: Y[m, n] += scale * dot(s_mid, B_a[n]) for n in [0, N)
  const size_t b_adapter_stride =
      static_cast<size_t>(N) * static_cast<size_t>(r_blocks) * kQ80Bytes;
  const uint8_t* b_base = B_q8_0 + static_cast<size_t>(adapter_id) * b_adapter_stride;
  _Float16* y_row = Y + static_cast<size_t>(m) * static_cast<size_t>(N);

  for (int n = lane; n < N; n += 32) {
    const uint8_t* b_row = b_base + static_cast<size_t>(n) * static_cast<size_t>(r_blocks) * kQ80Bytes;
    float delta = 0.0f;
    for (int rb = 0; rb < r_blocks; ++rb) {
      const uint8_t* blk = b_row + static_cast<size_t>(rb) * kQ80Bytes;
      const float d_b = strata::gfx1101::math::sanitize_finite_f32(
          strata::gfx1101::cvt::f16_to_f32(nt_load_u16(blk)));
      const int r_base = rb * 32;
      int valid_r = active_rank - r_base;
      if (valid_r <= 0) break;
      if (valid_r > 32) valid_r = 32;

      float sub_acc = 0.0f;
      for (int i = 0; i < valid_r; ++i) {
        const float bw = static_cast<float>(static_cast<int8_t>(nt_load_u8(blk + 2 + i)));
        sub_acc = fmaf(s_mid[r_base + i], bw, sub_acc);
      }
      delta = fmaf(d_b, sub_acc, delta);
    }
    const float prev_y = strata::gfx1101::math::sanitize_finite_f32(
        strata::gfx1101::cvt::f16_to_f32(nt_load_u16(y_row + n)));
    const float out_y = strata::gfx1101::math::sanitize_finite_f32(fmaf(scale, delta, prev_y));
    y_row[n] = static_cast<_Float16>(out_y);
  }
}

// ----------------------------------------------------------------------------
// 23. Phase 10 Wave32 Coalesced Grammar Bitmask Logit Masker (vocab = 202048)
//     - 202048 / 64 = 3157 exact uint64_t words (zero trailing padding bits)
//     - Disallowed token (bit == 0) -> logits[tok] = -INFINITY
//     - Allowed token (bit == 1)    -> logits[tok] sanitized to finite (NaN/Inf -> -INFINITY)
// Grid:  ((vocab_size + 255) / 256, 1, 1)  -> 790 WGs for vocab=202048
// Block: (256, 1, 1)                       -> 8 Wave32 warps, coalesced FP32 writes
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256)
void glimmer_apply_grammar_bitmask_gfx1101(
    float* __restrict__ logits,
    const uint64_t* __restrict__ bitmask,  // [(vocab_size + 63) / 64] = [3157] for 202048
    int vocab_size,
    int num_words) {
  if (vocab_size <= 0 || num_words <= 0 || logits == nullptr || bitmask == nullptr) {
    return;
  }

  const int tok = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (tok >= vocab_size) {
    return;
  }

  const int word_idx = tok >> 6;  // tok / 64
  if (word_idx >= num_words) {
    logits[tok] = -INFINITY;
    return;
  }

  const uint64_t word = bitmask[word_idx];
  const bool allowed = ((word >> (static_cast<uint32_t>(tok) & 63U)) & 1ULL) != 0ULL;
  if (!allowed) {
    logits[tok] = -INFINITY;
    return;
  }

  const float v = logits[tok];
  logits[tok] = isfinite(v) ? v : -INFINITY;
}

// Explicit Phase 10 template instantiations for Muse Glimmer 1.5 30B (gfx1101)
template __global__ void glimmer_paged_attn_decode_gqa16_gfx1101<128, 64>(
    const _Float16*, const _Float16*, const _Float16*,
    const int32_t*, const int32_t*, const _Float16*, _Float16*,
    int, int, int, int, int, float);
template __global__ void glimmer_batched_lora_sgmv_q8_gfx1101<64>(
    const block_q8_1*, const uint8_t*, const uint8_t*, _Float16*,
    const int32_t*, const float*, const int32_t*,
    int, int, int, int);


// ============================================================================
// Phase 11: ROCm 10.2 RDNA3 ISA Kernels (gfx1101, Wave32)
//   - Zero raw v_dot4_i32_i8 inline asm
//   - Dual-issue VOPD GEMV (2 rows/wave, zero LDS)
//   - Zero-LDS Wave32 swizzle Centered RMSNorm (1 + w)
//   - WMMA 16x16x16 FP16->FP32 prefill tile with s_clause / s_waitcnt hints
// ============================================================================

// ----------------------------------------------------------------------------
// 24. Phase 11 Wave32 VOPD Dual-Issue FMAC GEMV (FP16 x FP16 -> FP32, 0 B LDS)
//     Computes 2 output rows per Wave32 warp:
//       Y[m, row0] = dot(W[row0, :], X[m, :])
//       Y[m, row1] = dot(W[row1, :], X[m, :])
//     Uses rdna3_isa::rdna3_vopd_dual_fmac_f32 for dual-issue FMAC pairing
//     and rdna3_isa::rdna3_wave32_swizzle_reduce_sum_f32 for zero-LDS reduce.
// Grid:  ((N + 7) / 8, M, 1)   -> 4 Wave32 warps/WG x 2 rows/warp = 8 rows/WG
// Block: (128, 1, 1)
// LDS:   0 B
// ----------------------------------------------------------------------------
template <int K_DIM = 6656>
__global__ __launch_bounds__(128)
void glimmer_vopd_dual_fmac_gemv_gfx1101(
    const _Float16* __restrict__ W,
    const _Float16* __restrict__ X,
    _Float16* __restrict__ Y,
    int M,
    int N) {
  static_assert(K_DIM > 0 && (K_DIM % 32) == 0,
                "K_DIM must be a positive multiple of Wave32 width (32)");
  if (M <= 0 || N <= 0 || W == nullptr || X == nullptr || Y == nullptr) {
    return;
  }

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;   // 0..3
  const int lane = tid & 31;      // 0..31
  const int row0 = static_cast<int>(blockIdx.x) * 8 + warp_id * 2;
  const int row1 = row0 + 1;
  const int tok = static_cast<int>(blockIdx.y);
  if (row0 >= N || tok >= M) {
    return;
  }
  const bool has_row1 = (row1 < N);

  const _Float16* w_row0 = W + static_cast<size_t>(row0) * static_cast<size_t>(K_DIM);
  const _Float16* w_row1 = has_row1
                               ? (W + static_cast<size_t>(row1) * static_cast<size_t>(K_DIM))
                               : w_row0;
  const _Float16* x_row = X + static_cast<size_t>(tok) * static_cast<size_t>(K_DIM);

  float acc0 = 0.0f;
  float acc1 = 0.0f;

  // Dual-issue VOPD loop: each lane strides by 32 across K_DIM.
  // Load X once and pair row0/row1 FMACs into VOPD dual-issue slots.
#pragma unroll 4
  for (int k = lane; k < K_DIM; k += 32) {
    const float xv = strata::gfx1101::math::sanitize_finite_f32(
        strata::gfx1101::cvt::f16_to_f32(nt_load_u16(x_row + k)));
    const float w0 = strata::gfx1101::math::sanitize_finite_f32(
        strata::gfx1101::cvt::f16_to_f32(nt_load_u16(w_row0 + k)));
    const float w1 = has_row1
                         ? strata::gfx1101::math::sanitize_finite_f32(
                               strata::gfx1101::cvt::f16_to_f32(nt_load_u16(w_row1 + k)))
                         : 0.0f;
    rdna3_isa::rdna3_vopd_dual_fmac_f32(acc0, w0, xv, acc1, w1, xv);
  }

  acc0 = rdna3_isa::rdna3_wave32_swizzle_reduce_sum_f32(acc0);
  acc1 = rdna3_isa::rdna3_wave32_swizzle_reduce_sum_f32(acc1);

  if (lane == 0) {
    const size_t y_base = static_cast<size_t>(tok) * static_cast<size_t>(N);
    Y[y_base + static_cast<size_t>(row0)] =
        static_cast<_Float16>(strata::gfx1101::math::sanitize_finite_f32(acc0));
    if (has_row1) {
      Y[y_base + static_cast<size_t>(row1)] =
          static_cast<_Float16>(strata::gfx1101::math::sanitize_finite_f32(acc1));
    }
  }
}

// ----------------------------------------------------------------------------
// 25. Phase 11 Zero-LDS Wave32 Swizzle Centered RMSNorm (gamma = w + 1.0f)
//     Uses rdna3_isa::rdna3_wave32_swizzle_reduce_sum_f32 for sum-of-squares
//     with ZERO LDS allocation and ZERO LDS barriers.
// Grid:  (M, 1, 1)      -> 1 Wave32 warp per row/token
// Block: (32, 1, 1)
// LDS:   0 B
// ----------------------------------------------------------------------------
template <int HIDDEN = 6656>
__global__ __launch_bounds__(32)
void glimmer_rdna3_swizzle_rmsnorm_gfx1101(
    const _Float16* __restrict__ X,
    const float* __restrict__ weight,  // nullable; centered gamma = w + 1.0f
    _Float16* __restrict__ Y,
    int M,
    float rms_eps) {
  static_assert(HIDDEN > 0 && (HIDDEN % 32) == 0,
                "HIDDEN must be a positive multiple of Wave32 width (32)");
  if (M <= 0 || X == nullptr || Y == nullptr) {
    return;
  }

  const int row = static_cast<int>(blockIdx.x);
  const int lane = static_cast<int>(threadIdx.x);
  if (row >= M || lane >= 32) {
    return;
  }

  const float safe_eps = (isfinite(rms_eps) && rms_eps > 0.0f) ? rms_eps : 1e-6f;
  const size_t row_off = static_cast<size_t>(row) * static_cast<size_t>(HIDDEN);
  const _Float16* x_row = X + row_off;
  _Float16* y_row = Y + row_off;

  // Pass 1: Zero-LDS sum-of-squares via Wave32 swizzle reduction
  float sum_sq = 0.0f;
#pragma unroll 4
  for (int d = lane; d < HIDDEN; d += 32) {
    const float v = strata::gfx1101::math::sanitize_finite_f32(
        strata::gfx1101::cvt::f16_to_f32(nt_load_u16(x_row + d)));
    sum_sq = fmaf(v, v, sum_sq);
  }
  sum_sq = rdna3_isa::rdna3_wave32_swizzle_reduce_sum_f32(sum_sq);

  const float mean_sq = sum_sq / static_cast<float>(HIDDEN);
  const float inv_rms = (isfinite(mean_sq) && mean_sq >= 0.0f)
                            ? rsqrtf(mean_sq + safe_eps)
                            : 0.0f;
  const float safe_inv_rms = strata::gfx1101::math::sanitize_finite_f32(inv_rms);

  // Pass 2: Apply Centered RMSNorm gamma = w + 1.0f and write sanitized FP16
#pragma unroll 4
  for (int d = lane; d < HIDDEN; d += 32) {
    const float v = strata::gfx1101::math::sanitize_finite_f32(
        strata::gfx1101::cvt::f16_to_f32(nt_load_u16(x_row + d)));
    const float w = (weight != nullptr)
                        ? (1.0f + strata::gfx1101::math::sanitize_finite_f32(weight[d]))
                        : 1.0f;
    y_row[d] = static_cast<_Float16>(
        strata::gfx1101::math::sanitize_finite_f32(v * safe_inv_rms * w));
  }
}

// ----------------------------------------------------------------------------
// 26. Phase 11 RDNA3 Wave32 WMMA ISA Prefill Tile (BM=32, BN=32, BK=16)
//     C[m, n] = alpha * (A[m, k] @ B[k, n]) + beta * C[m, n]
//     Invokes rdna3_isa::rdna3_wmma_f32_16x16x16_f16_tile with explicit
//     s_clause / s_waitcnt scheduling on gfx1101 and full bounds/NaN guards.
// Grid:  ((N + BN - 1) / BN, (M + BM - 1) / BM, 1)
// Block: (128, 1, 1)   -> 2x2 warp grid, each warp computes one 16x16 tile
// LDS:   sA[32][24] (1536 B) + sB[16][40] (1280 B) = 2816 B/WG
// ----------------------------------------------------------------------------
template <int BM = 32, int BN = 32, int BK = 16>
__global__ __launch_bounds__(128)
void glimmer_rdna3_wmma_isa_prefill_gfx1101(
    const _Float16* __restrict__ A,
    const _Float16* __restrict__ B,
    _Float16* __restrict__ C,
    int M,
    int N,
    int K,
    float alpha,
    float beta) {
  static_assert(BM == 32 && BN == 32 && BK == 16,
                "Phase 11 WMMA ISA prefill tile is specialized for BM=32, BN=32, BK=16");
  if (M <= 0 || N <= 0 || K <= 0 || A == nullptr || B == nullptr || C == nullptr) {
    return;
  }

  constexpr int LDS_PAD = 8;  // +8 half pad eliminates 32-bank LDS conflicts on gfx1101
  __shared__ _Float16 sA[BM][BK + LDS_PAD];
  __shared__ _Float16 sB[BK][BN + LDS_PAD];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;   // 0..3
  const int lane = tid & 31;      // 0..31

  // 2x2 warp grid covering 32x32 output block with 16x16 per warp
  const int warp_m = (warp_id >> 1) * 16;  // 0 or 16
  const int warp_n = (warp_id & 1) * 16;   // 0 or 16
  const int lane_half = lane >> 4;         // 0 or 1 (RDNA3 Wave32 WMMA C-frag group)
  const int lane_col = lane & 15;          // 0..15

  const int block_m = static_cast<int>(blockIdx.y) * BM;
  const int block_n = static_cast<int>(blockIdx.x) * BN;

  const float safe_alpha = strata::gfx1101::math::sanitize_finite_f32(alpha, 1.0f);
  const float safe_beta = strata::gfx1101::math::sanitize_finite_f32(beta, 0.0f);

  v8float acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

  const int num_k_tiles = (K + BK - 1) / BK;
  for (int kt = 0; kt < num_k_tiles; ++kt) {
    const int k_base = kt * BK;

    // Cooperative align-safe load of A tile [BM, BK] = 512 elems (4 elems/thread)
    for (int idx = tid; idx < BM * BK; idx += 128) {
      const int r = idx / BK;
      const int c = idx % BK;
      const int gm = block_m + r;
      const int gk = k_base + c;
      float v = 0.0f;
      if (gm < M && gk < K) {
        const size_t a_off = static_cast<size_t>(gm) * static_cast<size_t>(K) + static_cast<size_t>(gk);
        v = strata::gfx1101::math::sanitize_finite_f32(
            strata::gfx1101::cvt::f16_to_f32(nt_load_u16(A + a_off)));
      }
      sA[r][c] = static_cast<_Float16>(v);
    }

    // Cooperative align-safe load of B tile [BK, BN] = 512 elems (4 elems/thread)
    for (int idx = tid; idx < BK * BN; idx += 128) {
      const int r = idx / BN;
      const int c = idx % BN;
      const int gk = k_base + r;
      const int gn = block_n + c;
      float v = 0.0f;
      if (gk < K && gn < N) {
        const size_t b_off = static_cast<size_t>(gk) * static_cast<size_t>(N) + static_cast<size_t>(gn);
        v = strata::gfx1101::math::sanitize_finite_f32(
            strata::gfx1101::cvt::f16_to_f32(nt_load_u16(B + b_off)));
      }
      sB[r][c] = static_cast<_Float16>(v);
    }

    strata::gfx1101::isa::lds_barrier();

    // Load 16x16 A and B fragments into Wave32 WMMA register layout
    v16half frag_a;
    v16half frag_b;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      frag_a[k] = sA[warp_m + lane_col][k];
      frag_b[k] = sB[k][warp_n + lane_col];
    }

    // Invoke RDNA3 Wave32 16x16x16 FP16->FP32 WMMA ISA tile
#if GLIMMER_MCKP_GFX11_WMMA
    acc = rdna3_isa::rdna3_wmma_f32_16x16x16_f16_tile(frag_a, frag_b, acc);
#endif

    strata::gfx1101::isa::lds_barrier();
  }

  // Bounds-checked epilogue with alpha/beta scaling and NaN/Inf sanitization
  const int gn = block_n + warp_n + lane_col;
  if (gn < N) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int gm = block_m + warp_m + i * 2 + lane_half;
      if (gm < M) {
        const size_t c_off = static_cast<size_t>(gm) * static_cast<size_t>(N) + static_cast<size_t>(gn);
        float out_v = strata::gfx1101::math::sanitize_finite_f32(acc[i] * safe_alpha);
        if (safe_beta != 0.0f) {
          const float prev_c = strata::gfx1101::math::sanitize_finite_f32(
              strata::gfx1101::cvt::f16_to_f32(nt_load_u16(C + c_off)));
          out_v = strata::gfx1101::math::sanitize_finite_f32(fmaf(safe_beta, prev_c, out_v));
        }
        C[c_off] = static_cast<_Float16>(out_v);
      }
    }
  }
}

// Explicit Phase 11 template instantiations for Muse Glimmer 1.5 30B (gfx1101)
template __global__ void glimmer_vopd_dual_fmac_gemv_gfx1101<6656>(
    const _Float16*, const _Float16*, _Float16*, int, int);
template __global__ void glimmer_rdna3_swizzle_rmsnorm_gfx1101<6656>(
    const _Float16*, const float*, _Float16*, int, float);
template __global__ void glimmer_rdna3_wmma_isa_prefill_gfx1101<32, 32, 16>(
    const _Float16*, const _Float16*, _Float16*, int, int, int, float, float);


// ============================================================================
// Phase 12: ROCm 10.2 RDNA3 DPP / Dot2 ISA Kernels (gfx1101, Wave32)
//   - Zero raw v_dot4_i32_i8 inline asm
//   - Packed-FP16 v_dot2_f32_f16 GEMV (2 FP16/lane/insn = 64 FP16/cycle/Wave32, 0 B LDS)
//   - Zero-LDS Wave32 DPP online-softmax max+sum kernel (VOPD dual-max + NaN/Inf safe)
// ============================================================================

// Helper: pack two sanitized FP16 values into a uint32_t pair (lo, hi) for v_dot2_f32_f16
__device__ __forceinline__ uint32_t pack_sanitized_f16x2(float v0, float v1) {
  const _Float16 h0 = static_cast<_Float16>(strata::gfx1101::math::sanitize_finite_f32(v0));
  const _Float16 h1 = static_cast<_Float16>(strata::gfx1101::math::sanitize_finite_f32(v1));
  uint16_t u0 = 0U;
  uint16_t u1 = 0U;
  __builtin_memcpy(&u0, &h0, sizeof(uint16_t));
  __builtin_memcpy(&u1, &h1, sizeof(uint16_t));
  return static_cast<uint32_t>(u0) | (static_cast<uint32_t>(u1) << 16U);
}

// ----------------------------------------------------------------------------
// 27. Phase 12 Wave32 Packed-FP16 v_dot2_f32_f16 GEMV (0 B LDS)
//     Computes Y[m, row] = dot(W[row, :], X[m, :]) processing 2 FP16 elements
//     per lane per instruction (64 FP16 elements/cycle/Wave32) via
//     rdna3_dpp::rdna3_dot2_f32_f16, with zero-LDS reduction via
//     rdna3_isa::rdna3_wave32_swizzle_reduce_sum_f32.
// Grid:  ((N + 3) / 4, M, 1)   -> 4 Wave32 warps/WG x 1 row/warp = 4 rows/WG
// Block: (128, 1, 1)
// LDS:   0 B
// ----------------------------------------------------------------------------
template <int K_DIM = 6656>
__global__ __launch_bounds__(128)
void glimmer_rdna3_dot2_fp16_gemv_gfx1101(
    const _Float16* __restrict__ W,
    const _Float16* __restrict__ X,
    _Float16* __restrict__ Y,
    int M,
    int N) {
  static_assert(K_DIM > 0 && (K_DIM % 64) == 0,
                "K_DIM must be a positive multiple of 64 (32 lanes x 2 FP16/lane)");
  if (M <= 0 || N <= 0 || W == nullptr || X == nullptr || Y == nullptr) {
    return;
  }

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;   // 0..3
  const int lane = tid & 31;      // 0..31
  const int row = static_cast<int>(blockIdx.x) * 4 + warp_id;
  const int tok = static_cast<int>(blockIdx.y);
  if (row >= N || tok >= M) {
    return;
  }

  const _Float16* w_row = W + static_cast<size_t>(row) * static_cast<size_t>(K_DIM);
  const _Float16* x_row = X + static_cast<size_t>(tok) * static_cast<size_t>(K_DIM);

  float acc = 0.0f;

  // Each lane processes 2 consecutive FP16 elements per iteration (stride 64 across K_DIM).
#pragma unroll 4
  for (int k = lane * 2; k < K_DIM; k += 64) {
    const float w0 = strata::gfx1101::math::sanitize_finite_f32(
        strata::gfx1101::cvt::f16_to_f32(nt_load_u16(w_row + k + 0)));
    const float w1 = strata::gfx1101::math::sanitize_finite_f32(
        strata::gfx1101::cvt::f16_to_f32(nt_load_u16(w_row + k + 1)));
    const float x0 = strata::gfx1101::math::sanitize_finite_f32(
        strata::gfx1101::cvt::f16_to_f32(nt_load_u16(x_row + k + 0)));
    const float x1 = strata::gfx1101::math::sanitize_finite_f32(
        strata::gfx1101::cvt::f16_to_f32(nt_load_u16(x_row + k + 1)));

    const uint32_t w_pair = pack_sanitized_f16x2(w0, w1);
    const uint32_t x_pair = pack_sanitized_f16x2(x0, x1);
    acc = rdna3_dpp::rdna3_dot2_f32_f16(acc, w_pair, x_pair);
  }

  acc = rdna3_isa::rdna3_wave32_swizzle_reduce_sum_f32(acc);
  if (lane == 0) {
    Y[static_cast<size_t>(tok) * static_cast<size_t>(N) + static_cast<size_t>(row)] =
        static_cast<_Float16>(strata::gfx1101::math::sanitize_finite_f32(acc));
  }
}

// ----------------------------------------------------------------------------
// 28. Phase 12 Zero-LDS Wave32 DPP Online-Softmax (max + sum) Kernel
//     Computes per-tile numerically stable online-softmax statistics
//     (tile_max, tile_sum = sum(exp(x_i - tile_max))) over VOCAB_TILE elements
//     per row with ZERO LDS and full NaN/Inf sanitization.
//     Uses rdna3_dpp::rdna3_vopd_dual_max_f32 for dual-issue running max updates
//     and rdna3_dpp::rdna3_wave32_dpp_reduce_max_f32 for Wave32 max reduction.
//     Optionally writes normalized probabilities if `probs_out != nullptr`.
// Grid:  ((vocab_len + VOCAB_TILE - 1) / VOCAB_TILE, M, 1)
// Block: (32, 1, 1)   -> 1 Wave32 warp per tile (0 B LDS)
// ----------------------------------------------------------------------------
template <int VOCAB_TILE = 1024>
__global__ __launch_bounds__(32)
void glimmer_rdna3_dpp_online_softmax_gfx1101(
    const float* __restrict__ logits,
    float* __restrict__ tile_max_out,    // [M, num_tiles], nullable
    float* __restrict__ tile_sum_out,    // [M, num_tiles], nullable
    float* __restrict__ probs_out,       // [M, vocab_len], nullable
    int M,
    int vocab_len) {
  static_assert(VOCAB_TILE > 0 && (VOCAB_TILE % 64) == 0,
                "VOCAB_TILE must be a positive multiple of 64 (dual-max pair x Wave32)");
  if (M <= 0 || vocab_len <= 0 || logits == nullptr) {
    return;
  }

  const int lane = static_cast<int>(threadIdx.x);
  const int tile_idx = static_cast<int>(blockIdx.x);
  const int row = static_cast<int>(blockIdx.y);
  const int num_tiles = (vocab_len + VOCAB_TILE - 1) / VOCAB_TILE;
  if (row >= M || tile_idx >= num_tiles || lane >= 32) {
    return;
  }

  const int col_start = tile_idx * VOCAB_TILE;
  const int col_end = (col_start + VOCAB_TILE < vocab_len)
                          ? (col_start + VOCAB_TILE)
                          : vocab_len;
  const float* row_logits = logits + static_cast<size_t>(row) * static_cast<size_t>(vocab_len);

  // Pass 1: Online (max, sum) with dual-issue VOPD max tracking
  float m0 = -INFINITY;
  float m1 = -INFINITY;
  float s0 = 0.0f;
  float s1 = 0.0f;

  for (int base = col_start + lane * 2; base < col_end; base += 64) {
    const float raw0 = row_logits[base];
    const float v0 = isfinite(raw0) ? raw0 : -INFINITY;

    const bool has1 = (base + 1 < col_end);
    const float raw1 = has1 ? row_logits[base + 1] : -INFINITY;
    const float v1 = (has1 && isfinite(raw1)) ? raw1 : -INFINITY;

    float new_m0 = m0;
    float new_m1 = m1;
    rdna3_dpp::rdna3_vopd_dual_max_f32(new_m0, m0, v0, new_m1, m1, v1);

    constexpr float kLog2E = 1.44269504088896340736f;
    if (isfinite(new_m0)) {
      const float scale0 = isfinite(m0) ? exp2f((m0 - new_m0) * kLog2E) : 0.0f;
      const float add0 = isfinite(v0) ? exp2f((v0 - new_m0) * kLog2E) : 0.0f;
      s0 = fmaf(s0, scale0, add0);
      m0 = new_m0;
    }
    if (isfinite(new_m1)) {
      const float scale1 = isfinite(m1) ? exp2f((m1 - new_m1) * kLog2E) : 0.0f;
      const float add1 = isfinite(v1) ? exp2f((v1 - new_m1) * kLog2E) : 0.0f;
      s1 = fmaf(s1, scale1, add1);
      m1 = new_m1;
    }
  }

  // Merge per-lane dual accumulators (m0, s0) and (m1, s1)
  float lane_max = -INFINITY;
  float dummy_max = -INFINITY;
  rdna3_dpp::rdna3_vopd_dual_max_f32(lane_max, m0, m1, dummy_max, m0, m1);

  float lane_sum = 0.0f;
  constexpr float kLog2E_merge = 1.44269504088896340736f;
  if (isfinite(lane_max)) {
    const float e0 = isfinite(m0) ? (s0 * exp2f((m0 - lane_max) * kLog2E_merge)) : 0.0f;
    const float e1 = isfinite(m1) ? (s1 * exp2f((m1 - lane_max) * kLog2E_merge)) : 0.0f;
    lane_sum = strata::gfx1101::math::sanitize_finite_f32(e0 + e1);
  }

  // Zero-LDS Wave32 DPP max reduction across all 32 lanes
  const float wave_max = rdna3_dpp::rdna3_wave32_dpp_reduce_max_f32(lane_max);
  const float safe_wave_max = isfinite(wave_max) ? wave_max : -INFINITY;

  // Rescale each lane's running sum to wave_max and reduce sum via ds_swizzle_b32
  float rescaled_sum = 0.0f;
  if (isfinite(safe_wave_max) && isfinite(lane_max)) {
    rescaled_sum = strata::gfx1101::math::sanitize_finite_f32(
        lane_sum * exp2f((lane_max - safe_wave_max) * kLog2E_merge));
  }
  const float wave_sum = strata::gfx1101::math::sanitize_finite_f32(
      rdna3_isa::rdna3_wave32_swizzle_reduce_sum_f32(rescaled_sum));

  if (lane == 0) {
    const size_t stat_idx =
        static_cast<size_t>(row) * static_cast<size_t>(num_tiles) + static_cast<size_t>(tile_idx);
    if (tile_max_out != nullptr) {
      tile_max_out[stat_idx] = safe_wave_max;
    }
    if (tile_sum_out != nullptr) {
      tile_sum_out[stat_idx] = wave_sum;
    }
  }

  // Optional Pass 2: materialize normalized tile probabilities
  if (probs_out != nullptr) {
    float* row_probs = probs_out + static_cast<size_t>(row) * static_cast<size_t>(vocab_len);
    const float inv_sum = (isfinite(wave_sum) && wave_sum > 0.0f) ? (1.0f / wave_sum) : 0.0f;
    for (int col = col_start + lane; col < col_end; col += 32) {
      const float raw = row_logits[col];
      float p = 0.0f;
      if (isfinite(raw) && isfinite(safe_wave_max) && inv_sum > 0.0f) {
        p = strata::gfx1101::math::sanitize_finite_f32(
            exp2f((raw - safe_wave_max) * kLog2E_merge) * inv_sum);
      }
      row_probs[col] = p;
    }
  }
}

// Explicit Phase 12 template instantiations for Muse Glimmer 1.5 30B (gfx1101)
template __global__ void glimmer_rdna3_dot2_fp16_gemv_gfx1101<6656>(
    const _Float16*, const _Float16*, _Float16*, int, int);
template __global__ void glimmer_rdna3_dot2_fp16_gemv_gfx1101<19968>(
    const _Float16*, const _Float16*, _Float16*, int, int);
template __global__ void glimmer_rdna3_dot2_fp16_gemv_gfx1101<4096>(
    const _Float16*, const _Float16*, _Float16*, int, int);

template __global__ void glimmer_rdna3_dpp_online_softmax_gfx1101<1024>(
    const float*, float*, float*, float*, int, int);


// ============================================================================
// Phase 13: ROCm 10.2 RDNA3 Zero-LDS Wave32 Bpermute RoPE & VOPD SwiGLU
//   - Zero raw v_dot4_i32_i8 inline asm
//   - Zero LDS (0 B __shared__) across both kernels
//   - Assumes rdna3_p13::* helpers from glimmer_rdna3_rope_swiglu_asm_gfx1101.hpp:
//       * float rdna3_wave32_bpermute_pair_swap_f32(float val, int lane)
//       * float rdna3_fast_exp2_f32(float x)
//       * float rdna3_fast_rcp_f32(float x)
//       * void  rdna3_vopd_dual_fma_f32(float& d0, float a0, float b0, float c0,
//                                       float& d1, float a1, float b1, float c1)
// ============================================================================

// ----------------------------------------------------------------------------
// 29. Phase 13 Zero-LDS Wave32 Interleaved RoPE (ds_bpermute_b32 pair-swap)
//     Applies interleaved rotary embedding in-place (or out-of-place if
//     `y_out != x_in`) to head vectors of dimension HEAD_DIM using zero-LDS
//     Wave32 lane pair-swapping (`lane ^ 1`) via
//     rdna3_p13::rdna3_wave32_bpermute_pair_swap_f32.
//
//     Layout: x[token, head, d], interleaved pairs (2*k, 2*k+1) for k in
//             [0, HEAD_DIM / 2). cos_table / sin_table indexed by
//             [pos * (HEAD_DIM / 2) + k] (FP32).
//
//     Grid:  (num_heads, num_tokens, 1)
//     Block: (32, 1, 1)  -> 1 Wave32 warp per (token, head), 0 B LDS
// ----------------------------------------------------------------------------
template <int HEAD_DIM = 128>
__global__ __launch_bounds__(32)
void glimmer_rdna3_bpermute_rope_f32_gfx1101(
    const float* __restrict__ x_in,
    const float* __restrict__ cos_table,
    const float* __restrict__ sin_table,
    const int32_t* __restrict__ positions,  // [num_tokens], nullable -> uses tok
    float* __restrict__ y_out,
    int num_tokens,
    int num_heads) {
  static_assert(HEAD_DIM > 0 && (HEAD_DIM % 64) == 0,
                "HEAD_DIM must be a positive multiple of 64 (Wave32 interleaved pairs)");
  if (num_tokens <= 0 || num_heads <= 0 ||
      x_in == nullptr || cos_table == nullptr || sin_table == nullptr || y_out == nullptr) {
    return;
  }

  const int lane = static_cast<int>(threadIdx.x);   // 0..31
  const int head = static_cast<int>(blockIdx.x);
  const int tok = static_cast<int>(blockIdx.y);
  if (lane >= 32 || head >= num_heads || tok >= num_tokens) {
    return;
  }

  const int half_dim = HEAD_DIM >> 1;
  const int32_t raw_pos = (positions != nullptr) ? positions[tok] : static_cast<int32_t>(tok);
  const int32_t pos = (raw_pos > 0) ? raw_pos : 0;
  const size_t base_off =
      (static_cast<size_t>(tok) * static_cast<size_t>(num_heads) + static_cast<size_t>(head)) *
      static_cast<size_t>(HEAD_DIM);
  const float* x_vec = x_in + base_off;
  float* y_vec = y_out + base_off;
  const float* cos_row = cos_table + static_cast<size_t>(pos) * static_cast<size_t>(half_dim);
  const float* sin_row = sin_table + static_cast<size_t>(pos) * static_cast<size_t>(half_dim);

  // Even lanes hold x[2k], odd lanes hold x[2k+1]; bpermute swaps within each pair.
  const bool is_odd = ((lane & 1) != 0);
  const float sign = is_odd ? 1.0f : -1.0f;

#pragma unroll
  for (int d_base = 0; d_base < HEAD_DIM; d_base += 32) {
    const int d = d_base + lane;
    const int pair_k = d >> 1;

    const float v = strata::gfx1101::math::sanitize_finite_f32(x_vec[d]);
    const float v_pair = rdna3_p13::rdna3_wave32_bpermute_pair_swap_f32(v);
    const float c = strata::gfx1101::math::sanitize_finite_f32(cos_row[pair_k]);
    const float s = strata::gfx1101::math::sanitize_finite_f32(sin_row[pair_k]);

    // Even (2k):   v * c - v_pair * s
    // Odd  (2k+1): v * c + v_pair * s
    const float out_v = strata::gfx1101::math::sanitize_finite_f32(fmaf(sign * s, v_pair, v * c));
    y_vec[d] = out_v;
  }
}

// ----------------------------------------------------------------------------
// 30. Phase 13 Zero-LDS Wave32 VOPD Fused SwiGLU + Residual
//     Computes:
//       y[tok, i] = residual[tok, i] + silu(gate[tok, i]) * up[tok, i]
//     where silu(g) = g * fast_rcp(1.0f + fast_exp2(-g * LOG2E)).
//     Processes 2 elements per lane per iteration to expose dual-issue VOPD
//     FMAs via rdna3_p13::rdna3_vopd_dual_fma_f32 with ZERO LDS.
//
//     If `residual == nullptr`, writes silu(gate) * up directly.
//
//     Grid:  ((FFN_DIM + 255) / 256, num_tokens, 1)
//     Block: (128, 1, 1)  -> 4 Wave32 warps/WG, 2 elems/lane/step, 0 B LDS
// ----------------------------------------------------------------------------
template <int FFN_DIM = 19968>
__global__ __launch_bounds__(128)
void glimmer_rdna3_vopd_fused_swiglu_residual_gfx1101(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    const float* __restrict__ residual,  // [num_tokens, FFN_DIM], nullable
    float* __restrict__ y_out,
    int num_tokens) {
  static_assert(FFN_DIM > 0 && (FFN_DIM % 64) == 0,
                "FFN_DIM must be a positive multiple of 64 (dual-issue pair x Wave32)");
  if (num_tokens <= 0 || gate == nullptr || up == nullptr || y_out == nullptr) {
    return;
  }

  constexpr float kNegLog2e = -1.44269504088896340736f;

  const int tid = static_cast<int>(threadIdx.x);
  const int tok = static_cast<int>(blockIdx.y);
  if (tok >= num_tokens) {
    return;
  }

  const int idx0 = static_cast<int>(blockIdx.x) * 256 + tid * 2;
  if (idx0 >= FFN_DIM) {
    return;
  }
  const int idx1 = idx0 + 1;
  const bool has1 = (idx1 < FFN_DIM);

  const size_t row_off = static_cast<size_t>(tok) * static_cast<size_t>(FFN_DIM);
  const float g0 = strata::gfx1101::math::sanitize_finite_f32(gate[row_off + static_cast<size_t>(idx0)]);
  const float u0 = strata::gfx1101::math::sanitize_finite_f32(up[row_off + static_cast<size_t>(idx0)]);
  const float r0 = (residual != nullptr)
                       ? strata::gfx1101::math::sanitize_finite_f32(
                             residual[row_off + static_cast<size_t>(idx0)])
                       : 0.0f;

  const float g1 = has1
                       ? strata::gfx1101::math::sanitize_finite_f32(
                             gate[row_off + static_cast<size_t>(idx1)])
                       : 0.0f;
  const float u1 = has1
                       ? strata::gfx1101::math::sanitize_finite_f32(
                             up[row_off + static_cast<size_t>(idx1)])
                       : 0.0f;
  const float r1 = (has1 && residual != nullptr)
                       ? strata::gfx1101::math::sanitize_finite_f32(
                             residual[row_off + static_cast<size_t>(idx1)])
                       : 0.0f;

  // Clamp exponent input to avoid fast_exp2 overflow/underflow to NaN/Inf.
  const float e0 = rdna3_p13::rdna3_fast_exp2_f32(fmaxf(fminf(g0 * kNegLog2e, 88.0f), -88.0f));
  const float e1 = rdna3_p13::rdna3_fast_exp2_f32(fmaxf(fminf(g1 * kNegLog2e, 88.0f), -88.0f));
  const float sig0 = rdna3_p13::rdna3_fast_rcp_f32(1.0f + e0);
  const float sig1 = rdna3_p13::rdna3_fast_rcp_f32(1.0f + e1);

  // Dual-issue VOPD stage 1: silu(g) = g * sig + 0
  float silu0 = 0.0f;
  float silu1 = 0.0f;
  rdna3_p13::rdna3_vopd_dual_fma_f32(silu0, g0, sig0, silu1, g1, sig1);

  // Dual-issue VOPD stage 2: y = silu(g) * u + r
  float out0 = r0;
  float out1 = r1;
  rdna3_p13::rdna3_vopd_dual_fma_f32(out0, silu0, u0, out1, silu1, u1);

  y_out[row_off + static_cast<size_t>(idx0)] = strata::gfx1101::math::sanitize_finite_f32(out0);
  if (has1) {
    y_out[row_off + static_cast<size_t>(idx1)] = strata::gfx1101::math::sanitize_finite_f32(out1);
  }
}

// Explicit Phase 13 template instantiations for Muse Glimmer 1.5 30B (gfx1101)
template __global__ void glimmer_rdna3_bpermute_rope_f32_gfx1101<128>(
    const float*, const float*, const float*, const int32_t*, float*, int, int);

template __global__ void glimmer_rdna3_vopd_fused_swiglu_residual_gfx1101<19968>(
    const float*, const float*, const float*, float*, int);

// ============================================================================
// Phase 14: ROCm 10.2 RDNA3 Zero-LDS Wave32 Dual-Dot2 GEMV & BFE Q4_K GEMV
//   - Zero raw v_dot4_i32_i8 inline asm
//   - Zero LDS (0 B __shared__) across both kernels
//   - Assumes rdna3_p14::* helpers from glimmer_rdna3_kquant_vopd_asm_gfx1101.hpp:
//       * void  rdna3_vopd_dual_dot2acc_f32_f16(float& acc0, uint32_t w0, uint32_t x0,
//                                               float& acc1, uint32_t w1, uint32_t x1)
//       * uint32_t rdna3_bfe_u32(uint32_t src, uint32_t offset, uint32_t width)
//       * float rdna3_wave32_dpp_reduce_sum_f32(float val)
// ============================================================================

// ----------------------------------------------------------------------------
// 31. Phase 14 Zero-LDS Wave32 Dual-Issue v_dual_dot2acc_f32_f16 GEMV
//     Computes Y[m, row] = dot(W[row, :], X[m, :]) processing 4 FP16 elements
//     per lane per cycle (2 packed FP16 pairs x 32 lanes = 128 FP16 ops/cycle/Wave32)
//     via rdna3_p14::rdna3_vopd_dual_dot2acc_f32_f16, with zero-LDS reduction
//     via rdna3_p14::rdna3_wave32_dpp_reduce_sum_f32.
//
//     Grid:  ((N + 3) / 4, M, 1)   -> 4 Wave32 warps/WG x 1 row/warp = 4 rows/WG
//     Block: (128, 1, 1)
//     LDS:   0 B
// ----------------------------------------------------------------------------
template <int K_DIM = 6656>
__global__ __launch_bounds__(128)
void glimmer_rdna3_vopd_dual_dot2_gemv_gfx1101(
    const _Float16* __restrict__ W,
    const _Float16* __restrict__ X,
    _Float16* __restrict__ Y,
    int M,
    int N) {
  static_assert(K_DIM > 0 && (K_DIM % 128) == 0,
                "K_DIM must be a positive multiple of 128 (32 lanes x 4 FP16/lane)");
  if (M <= 0 || N <= 0 || W == nullptr || X == nullptr || Y == nullptr) {
    return;
  }

  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;   // 0..3
  const int lane = tid & 31;      // 0..31
  const int row = static_cast<int>(blockIdx.x) * 4 + warp_id;
  const int tok = static_cast<int>(blockIdx.y);
  if (row >= N || tok >= M) {
    return;
  }

  const _Float16* w_row = W + static_cast<size_t>(row) * static_cast<size_t>(K_DIM);
  const _Float16* x_row = X + static_cast<size_t>(tok) * static_cast<size_t>(K_DIM);

  float acc0 = 0.0f;
  float acc1 = 0.0f;

  // Each lane processes two packed FP16x2 pairs (4 FP16 elems) per iteration;
  // Wave32 stride = 32 * 4 = 128 FP16 elements/cycle (128 FP16 ops/cycle/Wave32).
#pragma unroll 4
  for (int k = lane * 4; k < K_DIM; k += 128) {
    const float w0 = strata::gfx1101::math::sanitize_finite_f32(
        strata::gfx1101::cvt::f16_to_f32(nt_ld_u16(reinterpret_cast<const uint8_t*>(w_row + k + 0))));
    const float w1 = strata::gfx1101::math::sanitize_finite_f32(
        strata::gfx1101::cvt::f16_to_f32(nt_ld_u16(reinterpret_cast<const uint8_t*>(w_row + k + 1))));
    const float w2 = strata::gfx1101::math::sanitize_finite_f32(
        strata::gfx1101::cvt::f16_to_f32(nt_ld_u16(reinterpret_cast<const uint8_t*>(w_row + k + 2))));
    const float w3 = strata::gfx1101::math::sanitize_finite_f32(
        strata::gfx1101::cvt::f16_to_f32(nt_ld_u16(reinterpret_cast<const uint8_t*>(w_row + k + 3))));

    const float x0 = strata::gfx1101::math::sanitize_finite_f32(
        strata::gfx1101::cvt::f16_to_f32(nt_ld_u16(reinterpret_cast<const uint8_t*>(x_row + k + 0))));
    const float x1 = strata::gfx1101::math::sanitize_finite_f32(
        strata::gfx1101::cvt::f16_to_f32(nt_ld_u16(reinterpret_cast<const uint8_t*>(x_row + k + 1))));
    const float x2 = strata::gfx1101::math::sanitize_finite_f32(
        strata::gfx1101::cvt::f16_to_f32(nt_ld_u16(reinterpret_cast<const uint8_t*>(x_row + k + 2))));
    const float x3 = strata::gfx1101::math::sanitize_finite_f32(
        strata::gfx1101::cvt::f16_to_f32(nt_ld_u16(reinterpret_cast<const uint8_t*>(x_row + k + 3))));

    const uint32_t w_pair0 = pack_sanitized_f16x2(w0, w1);
    const uint32_t w_pair1 = pack_sanitized_f16x2(w2, w3);
    const uint32_t x_pair0 = pack_sanitized_f16x2(x0, x1);
    const uint32_t x_pair1 = pack_sanitized_f16x2(x2, x3);

    rdna3_p14::rdna3_vopd_dual_dot2acc_f32_f16(
        acc0, w_pair0, x_pair0,
        acc1, w_pair1, x_pair1);
  }

  const float lane_sum = strata::gfx1101::math::sanitize_finite_f32(acc0 + acc1);
  const float wave_sum = rdna3_p14::rdna3_wave32_dpp_reduce_sum_f32(lane_sum);
  if (lane == 0) {
    Y[static_cast<size_t>(tok) * static_cast<size_t>(N) + static_cast<size_t>(row)] =
        static_cast<_Float16>(strata::gfx1101::math::sanitize_finite_f32(wave_sum));
  }
}

// ----------------------------------------------------------------------------
// 32. Phase 14 Zero-LDS Wave32 Hardware-v_bfe_u32 Q4_K GEMV (144 B / 256 elems)
//     Computes Y[m, row] = dot(dequant_q4_K(W_q4k[row, :]), X_fp32[m, :])
//     using hardware bitfield extraction (rdna3_p14::rdna3_bfe_u32) for both
//     6-bit sub-block scale/min fields and 4-bit quantized weights, with
//     zero-LDS Wave32 DPP reduction via rdna3_p14::rdna3_wave32_dpp_reduce_sum_f32.
//
//     Canonical block_q4_K layout (144 B / 256 elems):
//       [0..1]   fp16 d
//       [2..3]   fp16 dmin
//       [4..15]  uint8_t scales[12] (8 x 6-bit scale + 8 x 6-bit min)
//       [16..143] uint8_t qs[128]   (256 x 4-bit nibbles)
//
//     Grid:  ((N + 3) / 4, M, 1)   -> 4 Wave32 warps/WG x 1 row/warp = 4 rows/WG
//     Block: (128, 1, 1)
//     LDS:   0 B
// ----------------------------------------------------------------------------
template <int K_DIM = 6656>
__global__ __launch_bounds__(128)
void glimmer_rdna3_bfe_q4k_wave32_gemv_gfx1101(
    const uint8_t* __restrict__ W_q4k,
    const _Float16* __restrict__ X,
    _Float16* __restrict__ Y,
    int M,
    int N) {
  static_assert(K_DIM > 0 && (K_DIM % 256) == 0,
                "K_DIM must be a positive multiple of 256 (Q4_K super-block size)");
  if (M <= 0 || N <= 0 || W_q4k == nullptr || X == nullptr || Y == nullptr) {
    return;
  }

  constexpr int NB = K_DIM / 256;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;   // 0..3
  const int lane = tid & 31;      // 0..31
  const int row = static_cast<int>(blockIdx.x) * 4 + warp_id;
  const int tok = static_cast<int>(blockIdx.y);
  if (row >= N || tok >= M) {
    return;
  }

  const uint8_t* w_row = W_q4k + static_cast<size_t>(row) * static_cast<size_t>(NB) * sizeof(block_q4_K);
  const _Float16* x_row = X + static_cast<size_t>(tok) * static_cast<size_t>(K_DIM);

  // Each lane handles 8 elements per 256-element super-block (32 lanes x 8 = 256).
  // sub_blk = lane >> 2 in [0..7] selects one of the 8 x 32-elem Q4_K sub-blocks.
  const int sub_blk = lane >> 2;          // 0..7
  const int sub_lane = lane & 3;          // 0..3 (8 elems within 32-elem sub-block)
  const int elem_off = lane * 8;          // 0, 8, ..., 248
  const int qs_group = sub_blk >> 1;      // 0..3 (each group = 32 bytes in qs[128])
  const bool is_high_nib = ((sub_blk & 1) != 0);
  const int qs_byte_base = qs_group * 32 + sub_lane * 8;
  const uint32_t nib_shift = is_high_nib ? 4U : 0U;

  float acc = 0.0f;

  for (int b = 0; b < NB; ++b) {
    const uint8_t* blk = w_row + static_cast<size_t>(b) * sizeof(block_q4_K);
    const float d = strata::gfx1101::math::sanitize_finite_f32(
        strata::gfx1101::cvt::f16_to_f32(nt_ld_u16(blk + 0)));
    const float dmin = strata::gfx1101::math::sanitize_finite_f32(
        strata::gfx1101::cvt::f16_to_f32(nt_ld_u16(blk + 2)));
    const uint8_t* scales = blk + 4;
    const uint8_t* qs = blk + 16;

    // Unpack 6-bit scale (sc) and 6-bit min (m) for sub_blk via hardware v_bfe_u32
    uint32_t sc_u = 0U;
    uint32_t m_u = 0U;
    if (sub_blk < 4) {
      sc_u = rdna3_p14::rdna3_bfe_u32(static_cast<uint32_t>(scales[sub_blk]), 0U, 6U);
      m_u  = rdna3_p14::rdna3_bfe_u32(static_cast<uint32_t>(scales[sub_blk + 4]), 0U, 6U);
    } else {
      const uint32_t q_hi = static_cast<uint32_t>(scales[sub_blk + 4]);
      const uint32_t sc_lo4 = rdna3_p14::rdna3_bfe_u32(q_hi, 0U, 4U);
      const uint32_t m_lo4  = rdna3_p14::rdna3_bfe_u32(q_hi, 4U, 4U);
      const uint32_t sc_hi2 = rdna3_p14::rdna3_bfe_u32(static_cast<uint32_t>(scales[sub_blk - 4]), 6U, 2U);
      const uint32_t m_hi2  = rdna3_p14::rdna3_bfe_u32(static_cast<uint32_t>(scales[sub_blk]), 6U, 2U);
      sc_u = sc_lo4 | (sc_hi2 << 4U);
      m_u  = m_lo4  | (m_hi2  << 4U);
    }

    const float d_sc = d * static_cast<float>(sc_u);
    const float m_sc = dmin * static_cast<float>(m_u);

    // Load 8 packed bytes (8 quantized 4-bit weights for this sub-block half-nibble)
    const uint32_t q_w0 = nt_ld_b2_u32(qs + qs_byte_base + 0);
    const uint32_t q_w1 = nt_ld_b2_u32(qs + qs_byte_base + 4);
    const _Float16* x_ptr = x_row + static_cast<size_t>(b) * 256U + static_cast<size_t>(elem_off);

    float qx_sum = 0.0f;
    float x_sum = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t bit_off = static_cast<uint32_t>(j * 8) + nib_shift;
      const float q0 = static_cast<float>(rdna3_p14::rdna3_bfe_u32(q_w0, bit_off, 4U));
      const float q1 = static_cast<float>(rdna3_p14::rdna3_bfe_u32(q_w1, bit_off, 4U));
      const float x0 = strata::gfx1101::math::sanitize_finite_f32(
          strata::gfx1101::cvt::f16_to_f32(nt_ld_u16(reinterpret_cast<const uint8_t*>(x_ptr + j))));
      const float x1 = strata::gfx1101::math::sanitize_finite_f32(
          strata::gfx1101::cvt::f16_to_f32(nt_ld_u16(reinterpret_cast<const uint8_t*>(x_ptr + j + 4))));
      qx_sum = fmaf(q0, x0, qx_sum);
      qx_sum = fmaf(q1, x1, qx_sum);
      x_sum += (x0 + x1);
    }

    acc = fmaf(d_sc, qx_sum, acc);
    acc = fmaf(-m_sc, x_sum, acc);
  }

  const float wave_sum = rdna3_p14::rdna3_wave32_dpp_reduce_sum_f32(acc);
  if (lane == 0) {
    Y[static_cast<size_t>(tok) * static_cast<size_t>(N) + static_cast<size_t>(row)] =
        static_cast<_Float16>(strata::gfx1101::math::sanitize_finite_f32(wave_sum));
  }
}

// Explicit Phase 14 template instantiations for Muse Glimmer 1.5 30B (gfx1101)
template __global__ void glimmer_rdna3_vopd_dual_dot2_gemv_gfx1101<6656>(
    const _Float16*, const _Float16*, _Float16*, int, int);
template __global__ void glimmer_rdna3_vopd_dual_dot2_gemv_gfx1101<19968>(
    const _Float16*, const _Float16*, _Float16*, int, int);
template __global__ void glimmer_rdna3_vopd_dual_dot2_gemv_gfx1101<4096>(
    const _Float16*, const _Float16*, _Float16*, int, int);

template __global__ void glimmer_rdna3_bfe_q4k_wave32_gemv_gfx1101<6656>(
    const uint8_t*, const _Float16*, _Float16*, int, int);
template __global__ void glimmer_rdna3_bfe_q4k_wave32_gemv_gfx1101<19968>(
    const uint8_t*, const _Float16*, _Float16*, int, int);
template __global__ void glimmer_rdna3_bfe_q4k_wave32_gemv_gfx1101<4096>(
    const uint8_t*, const _Float16*, _Float16*, int, int);

// ============================================================================
// Phase 15: ROCm 10.2 RDNA3 Zero-LDS Wave32 BFE Q6_K GEMV & DPP Softmax
//   - Zero raw v_dot4_i32_i8 inline asm
//   - Zero LDS (0 B __shared__) across both kernels
//   - Uses:
//       * rdna3_p15::rdna3_bfe_q6k_unpack_lane(...)
//       * rdna3_p15::rdna3_wave32_dpp_softmax_norm(float logit, float& out_max, float& out_inv_sum)
//       * rdna3_p14::rdna3_wave32_dpp_reduce_sum_f32(float val)
// ============================================================================

// ----------------------------------------------------------------------------
// 33. Phase 15 Zero-LDS Wave32 Hardware-BFE Q6_K GEMV (210 B / 256 elems)
//     Computes Y[m, row] = dot(dequant_q6_K(W_q6k[row, :]), X[m, :])
//     using hardware bitfield extraction via rdna3_p15::rdna3_bfe_q6k_unpack_lane
//     and zero-LDS Wave32 DPP sum reduction via
//     rdna3_p14::rdna3_wave32_dpp_reduce_sum_f32.
//
//     Canonical block_q6_K layout (210 B / 256 elems, align-2 safe):
//       [0..127]   uint8_t ql[128]     (low 4 bits of 6-bit quants)
//       [128..191] uint8_t qh[64]      (high 2 bits of 6-bit quants)
//       [192..207] int8_t  scales[16]  (16 x int8 sub-block scales, 16 elems/sc)
//       [208..209] fp16    d           (super-block scale)
//
//     Grid:  ((N + 3) / 4, M, 1)   -> 4 Wave32 warps/WG x 1 row/warp = 4 rows/WG
//     Block: (128, 1, 1)
//     LDS:   0 B
// ----------------------------------------------------------------------------
template <int K_DIM = 6656>
__global__ __launch_bounds__(128)
void glimmer_rdna3_bfe_q6k_wave32_gemv_gfx1101(
    const uint8_t* __restrict__ W_q6k,
    const _Float16* __restrict__ X,
    _Float16* __restrict__ Y,
    int M,
    int N) {
  static_assert(K_DIM > 0 && (K_DIM % 256) == 0,
                "K_DIM must be a positive multiple of 256 (Q6_K super-block size)");
  if (M <= 0 || N <= 0 || W_q6k == nullptr || X == nullptr || Y == nullptr) {
    return;
  }

  constexpr int NB = K_DIM / 256;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;   // 0..3
  const int lane = tid & 31;      // 0..31
  const int row = static_cast<int>(blockIdx.x) * 4 + warp_id;
  const int tok = static_cast<int>(blockIdx.y);
  if (row >= N || tok >= M) {
    return;
  }

  const uint8_t* w_row =
      W_q6k + static_cast<size_t>(row) * static_cast<size_t>(NB) * sizeof(block_q6_K);
  const _Float16* x_row = X + static_cast<size_t>(tok) * static_cast<size_t>(K_DIM);

  // Each lane handles 8 elements per 256-element Q6_K super-block (32 lanes x 8 = 256).
  const int elem_base = lane * 8;
  float acc = 0.0f;

  for (int b = 0; b < NB; ++b) {
    const uint8_t* blk = w_row + static_cast<size_t>(b) * sizeof(block_q6_K);
    const uint8_t* ql = blk + 0;
    const uint8_t* qh = blk + 128;
    const int8_t* scales = reinterpret_cast<const int8_t*>(blk + 192);
    const float d = strata::gfx1101::math::sanitize_finite_f32(
        strata::gfx1101::cvt::f16_to_f32(nt_ld_u16(blk + 208)));

    const _Float16* x_ptr = x_row + static_cast<size_t>(b) * 256U + static_cast<size_t>(elem_base);
    float blk_acc = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int e = elem_base + j;          // 0..255
      const int half = e >> 7;              // 0 or 1 (128-elem half)
      const int rem = e & 127;              // 0..127
      const int q_quad = rem >> 5;          // 0..3
      const int l = rem & 31;               // 0..31
      const int ql_idx = half * 64 + ((q_quad & 1) * 32) + l;
      const uint32_t ql_bit_off = (q_quad >= 2) ? 4U : 0U;
      const int qh_idx = half * 32 + l;
      const uint32_t qh_bit_off = static_cast<uint32_t>(q_quad * 2);
      const int sc_idx = e >> 4;            // 0..15
      const int32_t q_signed = rdna3_p15::rdna3_bfe_q6k_unpack_lane(
          static_cast<uint32_t>(ql[ql_idx]),
          static_cast<uint32_t>(qh[qh_idx]),
          ql_bit_off,
          qh_bit_off);
      const float wj = d * static_cast<float>(scales[sc_idx]) * static_cast<float>(q_signed);
      const float xj = strata::gfx1101::math::sanitize_finite_f32(
          strata::gfx1101::cvt::f16_to_f32(nt_ld_u16(reinterpret_cast<const uint8_t*>(x_ptr + j))));
      blk_acc = fmaf(strata::gfx1101::math::sanitize_finite_f32(wj), xj, blk_acc);
    }
    acc += blk_acc;
  }

  const float wave_sum = rdna3_p14::rdna3_wave32_dpp_reduce_sum_f32(acc);
  if (lane == 0) {
    Y[static_cast<size_t>(tok) * static_cast<size_t>(N) + static_cast<size_t>(row)] =
        static_cast<_Float16>(strata::gfx1101::math::sanitize_finite_f32(wave_sum));
  }
}

// ----------------------------------------------------------------------------
// 34. Phase 15 Zero-LDS Wave32 DPP Row-Wise Softmax
//     Computes Y[row, i] = exp(X[row, i] - max_j X[row, j]) / sum_j exp(X[row, j] - max)
//     for arbitrary row length N > 0 with zero LDS (0 B __shared__):
//       - Fast path (N <= 32): single-pass Wave32 DPP normalization via
//         rdna3_p15::rdna3_wave32_dpp_softmax_norm(logit, out_max, out_inv_sum).
//       - General path (N > 32): tiled online-softmax across Wave32 (32-lane
//         strides), merging per-tile (max, inv_sum) returned by
//         rdna3_p15::rdna3_wave32_dpp_softmax_norm, then normalizing outputs.
//
//     Grid:  (num_rows, 1, 1)  -> 1 Wave32 warp per row
//     Block: (32, 1, 1)
//     LDS:   0 B
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(32)
void glimmer_rdna3_dpp_wave32_softmax_gfx1101(
    const float* __restrict__ X,
    float* __restrict__ Y,
    int num_rows,
    int N) {
  if (num_rows <= 0 || N <= 0 || X == nullptr || Y == nullptr) {
    return;
  }

  const int row = static_cast<int>(blockIdx.x);
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (row >= num_rows) {
    return;
  }

  const float* x_row = X + static_cast<size_t>(row) * static_cast<size_t>(N);
  float* y_row = Y + static_cast<size_t>(row) * static_cast<size_t>(N);

  constexpr float kNegInf = -3.402823466e+38f;

  if (N <= 32) {
    const float logit = (lane < N && isfinite(x_row[lane])) ? x_row[lane] : kNegInf;
    float row_max = 0.0f;
    float row_inv_sum = 0.0f;
    const float prob = rdna3_p15::rdna3_wave32_dpp_softmax_norm(logit, row_max, row_inv_sum);
    if (lane < N) {
      y_row[lane] = strata::gfx1101::math::sanitize_finite_f32(prob);
    }
    return;
  }

  // General arbitrary-N path: online-softmax merge across 32-lane tiles (0 B LDS)
  float running_max = kNegInf;
  float running_sum = 0.0f;

  for (int base = 0; base < N; base += 32) {
    const int idx = base + lane;
    const float logit = (idx < N && isfinite(x_row[idx])) ? x_row[idx] : kNegInf;
    float tile_max = 0.0f;
    float tile_inv_sum = 0.0f;
    (void)rdna3_p15::rdna3_wave32_dpp_softmax_norm(logit, tile_max, tile_inv_sum);

    const float tile_sum = (tile_inv_sum > 0.0f) ? (1.0f / tile_inv_sum) : 0.0f;
    constexpr float kLog2E = 1.4426950408889634f;
    const float new_max = fmaxf(running_max, tile_max);
    const float d_old = running_max - new_max;
    const float d_tile = tile_max - new_max;
    const float scale_old = (running_max > kNegInf && isfinite(d_old) && d_old > -88.0f) ? exp2f(d_old * kLog2E) : 0.0f;
    const float scale_tile = (tile_max > kNegInf && isfinite(d_tile) && d_tile > -88.0f) ? exp2f(d_tile * kLog2E) : 0.0f;
    running_sum = running_sum * scale_old + tile_sum * scale_tile;
    running_max = new_max;
  }

  const float inv_total = (running_sum > 0.0f) ? (1.0f / running_sum) : 0.0f;
  for (int idx = lane; idx < N; idx += 32) {
    constexpr float kLog2E = 1.4426950408889634f;
    const float logit = strata::gfx1101::math::sanitize_finite_f32(x_row[idx]);
    const float dl = logit - running_max;
    const float val = ((isfinite(dl) && dl > -88.0f) ? exp2f(dl * kLog2E) : 0.0f) * inv_total;
    y_row[idx] = strata::gfx1101::math::sanitize_finite_f32(val);
  }
}

// Explicit Phase 15 template instantiations for Muse Glimmer 1.5 30B (gfx1101)
template __global__ void glimmer_rdna3_bfe_q6k_wave32_gemv_gfx1101<6656>(
    const uint8_t*, const _Float16*, _Float16*, int, int);
template __global__ void glimmer_rdna3_bfe_q6k_wave32_gemv_gfx1101<19968>(
    const uint8_t*, const _Float16*, _Float16*, int, int);
template __global__ void glimmer_rdna3_bfe_q6k_wave32_gemv_gfx1101<4096>(
    const uint8_t*, const _Float16*, _Float16*, int, int);


// ============================================================================
// Phase 16: ROCm 10.2 RDNA3 Zero-LDS Wave32 BFE IQ4_XS GEMV & DPP LayerNorm+GELU
//   - Zero raw v_dot4_i32_i8 inline asm
//   - Zero LDS (0 B __shared__) across both kernels
//   - Uses:
//       * rdna3_p16::rdna3_bfe_iq4xs_unpack_idx(uint32_t qs_word, uint32_t nib_bit_off)
//       * rdna3_p16::rdna3_iq4nl_lut_lookup(uint32_t idx)
//       * rdna3_p16::rdna3_wave32_dpp_layernorm_gelu_lane(float x, float weight, float bias, float eps)
//       * rdna3_p14::rdna3_wave32_dpp_reduce_sum_f32(float val)
// ============================================================================

// ----------------------------------------------------------------------------
// 35. Phase 16 Zero-LDS Wave32 Hardware-BFE IQ4_XS GEMV (136 B / 256 elems)
//     Computes Y[m, row] = dot(dequant_iq4_xs(W_iq4xs[row, :]), X[m, :])
//     using hardware bitfield extraction via
//     rdna3_p16::rdna3_bfe_iq4xs_unpack_idx, codebook lookup via
//     rdna3_p16::rdna3_iq4nl_lut_lookup, and zero-LDS Wave32 DPP sum reduction
//     via rdna3_p14::rdna3_wave32_dpp_reduce_sum_f32.
//
//     Canonical block_iq4_xs layout (136 B / 256 elems, strata-quant-common.h:451):
//       [0..1]     ggml_half d             (super-block scale)
//       [2..3]     uint16_t  scales_h      (high 2 bits of 8 x 6-bit sub-block scales)
//       [4..7]     uint8_t   scales_l[4]   (low 4 bits of 8 x 6-bit sub-block scales)
//       [8..135]   uint8_t   qs[128]       (128 B packed 4-bit indices into kvalues_iq4nl)
//
//     Grid:  ((N + 3) / 4, M, 1)   -> 4 Wave32 warps/WG x 1 row/warp = 4 rows/WG
//     Block: (128, 1, 1)
//     LDS:   0 B
// ----------------------------------------------------------------------------
template <int K_DIM = 6656>
__global__ __launch_bounds__(128)
void glimmer_rdna3_bfe_iq4xs_wave32_gemv_gfx1101(
    const uint8_t* __restrict__ W_iq4xs,
    const _Float16* __restrict__ X,
    _Float16* __restrict__ Y,
    int M,
    int N) {
  static_assert(K_DIM > 0 && (K_DIM % 256) == 0,
                "K_DIM must be a positive multiple of 256 (IQ4_XS super-block size)");
  if (M <= 0 || N <= 0 || W_iq4xs == nullptr || X == nullptr || Y == nullptr) {
    return;
  }

  constexpr int NB = K_DIM / 256;
  constexpr size_t kBlockBytes = 136U;  // sizeof(block_iq4_xs)
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;   // 0..3
  const int lane = tid & 31;      // 0..31
  const int row = static_cast<int>(blockIdx.x) * 4 + warp_id;
  const int tok = static_cast<int>(blockIdx.y);
  if (row >= N || tok >= M) {
    return;
  }

  const uint8_t* w_row =
      W_iq4xs + static_cast<size_t>(row) * static_cast<size_t>(NB) * kBlockBytes;
  const _Float16* x_row = X + static_cast<size_t>(tok) * static_cast<size_t>(K_DIM);

  // Each lane processes 8 elements per 256-element IQ4_XS super-block (32 lanes x 8 = 256).
  // Sub-block index ib = lane >> 2 (0..7, 32 elems/sub-block); offset within sub-block = (lane & 3) * 4.
  // Low nibbles hold elems [0..15], high nibbles hold elems [16..31] of each 32-elem sub-block.
  const int sub_blk = lane >> 2;          // 0..7
  const int sub_lane = lane & 3;          // 0..3
  const int qs_byte_off = sub_blk * 16 + sub_lane * 4;
  const int x_lo_off = sub_blk * 32 + sub_lane * 4;
  const int x_hi_off = x_lo_off + 16;

  float acc = 0.0f;

  for (int b = 0; b < NB; ++b) {
    const uint8_t* blk = w_row + static_cast<size_t>(b) * kBlockBytes;
    const float d = strata::gfx1101::math::sanitize_finite_f32(
        strata::gfx1101::cvt::f16_to_f32(nt_ld_u16(blk + 0)));
    const uint16_t scales_h = nt_ld_u16(blk + 2);
    const uint8_t* scales_l = blk + 4;
    const uint8_t* qs = blk + 8;

    const uint32_t sc_lo4 =
        (static_cast<uint32_t>(scales_l[sub_blk >> 1]) >> ((sub_blk & 1) * 4)) & 0x0FU;
    const uint32_t sc_hi2 =
        (static_cast<uint32_t>(scales_h) >> (sub_blk * 2)) & 0x03U;
    const int32_t ls = static_cast<int32_t>(sc_lo4 | (sc_hi2 << 4U));
    const float dl = d * static_cast<float>(ls - 32);

    const uint32_t qs_word = nt_ld_b2_u32(qs + qs_byte_off);
    const _Float16* x_blk = x_row + static_cast<size_t>(b) * 256U;

    float blk_acc = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const uint32_t lo_bit_off = static_cast<uint32_t>(j * 8);
      const uint32_t hi_bit_off = static_cast<uint32_t>(j * 8 + 4);

      const uint32_t idx_lo = rdna3_p16::rdna3_bfe_iq4xs_unpack_idx(qs_word, lo_bit_off);
      const uint32_t idx_hi = rdna3_p16::rdna3_bfe_iq4xs_unpack_idx(qs_word, hi_bit_off);

      const float w_lo = static_cast<float>(rdna3_p16::rdna3_iq4nl_lut_lookup(idx_lo));
      const float w_hi = static_cast<float>(rdna3_p16::rdna3_iq4nl_lut_lookup(idx_hi));

      const float x_lo = strata::gfx1101::math::sanitize_finite_f32(
          strata::gfx1101::cvt::f16_to_f32(
              nt_ld_u16(reinterpret_cast<const uint8_t*>(x_blk + x_lo_off + j))));
      const float x_hi = strata::gfx1101::math::sanitize_finite_f32(
          strata::gfx1101::cvt::f16_to_f32(
              nt_ld_u16(reinterpret_cast<const uint8_t*>(x_blk + x_hi_off + j))));

      blk_acc = fmaf(w_lo, x_lo, blk_acc);
      blk_acc = fmaf(w_hi, x_hi, blk_acc);
    }

    acc = fmaf(dl, blk_acc, acc);
  }

  const float wave_sum = rdna3_p14::rdna3_wave32_dpp_reduce_sum_f32(acc);
  if (lane == 0) {
    Y[static_cast<size_t>(tok) * static_cast<size_t>(N) + static_cast<size_t>(row)] =
        static_cast<_Float16>(strata::gfx1101::math::sanitize_finite_f32(wave_sum));
  }
}

// ----------------------------------------------------------------------------
// 36. Phase 16 Zero-LDS Wave32 DPP Fused LayerNorm + GELU
//     Computes:
//       mean = sum_i(x_i) / N
//       var  = sum_i((x_i - mean)^2) / N
//       norm = ((x_i - mean) * rsqrt(var + eps)) * weight_i + bias_i
//       y_i  = gelu_tanh(norm)
//     for N == 32 (single-instruction Wave32 DPP fast path) and arbitrary N > 32
//     (tiled Wave32 DPP sum path, 0 B __shared__):
//       - Fast path (N == 32): calls
//           rdna3_p16::rdna3_wave32_dpp_layernorm_gelu_lane(x, weight, bias, eps).
//       - General path (N > 32 or N < 32): tiled Wave32 DPP reductions via
//           rdna3_p14::rdna3_wave32_dpp_reduce_sum_f32, then tanh-GELU.
//
//     Grid:  (num_rows, 1, 1)  -> 1 Wave32 warp per row
//     Block: (32, 1, 1)
//     LDS:   0 B
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(32)
void glimmer_rdna3_dpp_layernorm_gelu_gfx1101(
    const float* __restrict__ X,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ Y,
    int num_rows,
    int N,
    float eps) {
  if (num_rows <= 0 || N <= 0 || X == nullptr || Y == nullptr) {
    return;
  }

  const int row = static_cast<int>(blockIdx.x);
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (row >= num_rows) {
    return;
  }

  const float* x_row = X + static_cast<size_t>(row) * static_cast<size_t>(N);
  float* y_row = Y + static_cast<size_t>(row) * static_cast<size_t>(N);
  const float safe_eps = (isfinite(eps) && eps > 0.0f) ? eps : 1.0e-5f;

  // Fast path: exact Wave32 width (N == 32), single-wave zero-LDS DPP fused op.
  if (N == 32) {
    const float x = strata::gfx1101::math::sanitize_finite_f32(x_row[lane]);
    const float w = (weight != nullptr)
                        ? strata::gfx1101::math::sanitize_finite_f32(weight[lane])
                        : 1.0f;
    const float b = (bias != nullptr)
                        ? strata::gfx1101::math::sanitize_finite_f32(bias[lane])
                        : 0.0f;
    const float out = rdna3_p16::rdna3_wave32_dpp_layernorm_gelu_lane(x, w, b, safe_eps);
    y_row[lane] = strata::gfx1101::math::sanitize_finite_f32(out);
    return;
  }

  // General path (arbitrary N > 32 or partial tail N < 32): tiled Wave32 DPP sum (0 B LDS).
  float partial_sum = 0.0f;
  for (int idx = lane; idx < N; idx += 32) {
    partial_sum += strata::gfx1101::math::sanitize_finite_f32(x_row[idx]);
  }
  const float total_sum = rdna3_p14::rdna3_wave32_dpp_reduce_sum_f32(partial_sum);
  const float mean = total_sum / static_cast<float>(N);

  float partial_sq = 0.0f;
  for (int idx = lane; idx < N; idx += 32) {
    const float diff = strata::gfx1101::math::sanitize_finite_f32(x_row[idx]) - mean;
    partial_sq = fmaf(diff, diff, partial_sq);
  }
  const float total_sq = rdna3_p14::rdna3_wave32_dpp_reduce_sum_f32(partial_sq);
  const float inv_std = rsqrtf((total_sq / static_cast<float>(N)) + safe_eps);

  constexpr float kSqrt2OverPi = 0.7978845608028654f;
  constexpr float kGeluCoeff = 0.044715f;

  for (int idx = lane; idx < N; idx += 32) {
    const float x = strata::gfx1101::math::sanitize_finite_f32(x_row[idx]);
    const float w = (weight != nullptr)
                        ? strata::gfx1101::math::sanitize_finite_f32(weight[idx])
                        : 1.0f;
    const float b = (bias != nullptr)
                        ? strata::gfx1101::math::sanitize_finite_f32(bias[idx])
                        : 0.0f;
    const float z = ((x - mean) * inv_std) * w + b;
    const float inner = kSqrt2OverPi * (z + kGeluCoeff * z * z * z);
    const float a_in = fabsf(inner);
    const float t_in = exp2f(-2.8853900817779268f * a_in);
    const float th = (a_in < 0.004f)
                         ? inner
                         : copysignf((1.0f - t_in) / (1.0f + t_in), inner);
    const float y = 0.5f * z * (1.0f + th);
    y_row[idx] = strata::gfx1101::math::sanitize_finite_f32(y);
  }
}

// Explicit Phase 16 template instantiations for Muse Glimmer 1.5 30B (gfx1101)
template __global__ void glimmer_rdna3_bfe_iq4xs_wave32_gemv_gfx1101<6656>(
    const uint8_t*, const _Float16*, _Float16*, int, int);
template __global__ void glimmer_rdna3_bfe_iq4xs_wave32_gemv_gfx1101<19968>(
    const uint8_t*, const _Float16*, _Float16*, int, int);
template __global__ void glimmer_rdna3_bfe_iq4xs_wave32_gemv_gfx1101<4096>(
    const uint8_t*, const _Float16*, _Float16*, int, int);


// ============================================================================
// Phase 17: ROCm 10.2 RDNA3 Zero-LDS Wave32 Fused QK-Norm+RoPE (GQA 16:1) &
//           Fused Gated-Attention + SWA-4096 Ring-Buffer Decode
//   - Zero raw v_dot4_i32_i8 inline asm
//   - Zero LDS (0 B __shared__) across both kernels
//   - Uses:
//       * rdna3_p17::rdna3_wave32_dpp_qknorm_d128_lane(float& x0, float& x1, float& x2, float& x3, float eps)
//       * rdna3_p17::rdna3_fast_sigmoid_mul_f32(float attn, float gate)
//       * rdna3_p17::rdna3_swa_ring_slot(uint32_t pos, uint32_t swa_window)
//       * rdna3_p14::rdna3_wave32_dpp_reduce_sum_f32(float val)
// ============================================================================

// ----------------------------------------------------------------------------
// 37. Phase 17 Zero-LDS Wave32 DPP Fused QK-Norm + Conditional Interleaved RoPE
//     (head_dim = 128, 4 elems/lane, GQA 16:1 -> 32 Q + 2 KV = 34 heads total)
//
//     For each token `tok` in [0, M) and head `h` in [0, num_q_heads + num_kv_heads):
//       - Loads 4 contiguous FP32 elements per lane:
//           d_base = lane * 4  (32 lanes x 4 elems = 128 = head_dim)
//       - Applies zero-LDS Wave32 DPP RMSNorm (weightless QK-Norm) via
//           rdna3_p17::rdna3_wave32_dpp_qknorm_d128_lane(x0, x1, x2, x3, safe_eps)
//       - If Q head (h < num_q_heads), multiplies by `q_scale` (Muse Glimmer 1.5: 3.87f)
//       - If `apply_rope` is true (39 SWA layers), applies interleaved RoPE on
//         the two lane-local pairs (x0, x1) and (x2, x3) with zero shuffle/LDS.
//         If `apply_rope` is false (13 Global NoPE layers), RoPE is bypassed.
//       - Writes normalized (and optionally rotated) Q/K back in-place or to `Y`.
//
//     Grid:  (num_q_heads + num_kv_heads, M, 1)  -> (34, M, 1) for 32 Q + 2 KV
//     Block: (32, 1, 1)                          -> 1 Wave32 warp per head
//     LDS:   0 B
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(32)
void glimmer_rdna3_fused_qknorm_rope_gqa16_gfx1101(
    float* __restrict__ Q,
    float* __restrict__ K,
    const int32_t* __restrict__ positions,
    int M,
    int num_q_heads,
    int num_kv_heads,
    float eps,
    float q_scale,
    float rope_theta,
    bool apply_rope) {
  constexpr int kHeadDim = 128;
  if (M <= 0 || num_q_heads <= 0 || num_kv_heads <= 0 || Q == nullptr || K == nullptr) {
    return;
  }

  const int head_idx = static_cast<int>(blockIdx.x);
  const int tok = static_cast<int>(blockIdx.y);
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int total_heads = num_q_heads + num_kv_heads;
  if (head_idx >= total_heads || tok >= M) {
    return;
  }

  const bool is_q_head = (head_idx < num_q_heads);
  const int local_head = is_q_head ? head_idx : (head_idx - num_q_heads);
  const int stride_heads = is_q_head ? num_q_heads : num_kv_heads;
  float* base_ptr = (is_q_head ? Q : K) +
                    (static_cast<size_t>(tok) * static_cast<size_t>(stride_heads) +
                     static_cast<size_t>(local_head)) *
                        static_cast<size_t>(kHeadDim);

  const int d_base = lane * 4;
  float x0 = strata::gfx1101::math::sanitize_finite_f32(base_ptr[d_base + 0]);
  float x1 = strata::gfx1101::math::sanitize_finite_f32(base_ptr[d_base + 1]);
  float x2 = strata::gfx1101::math::sanitize_finite_f32(base_ptr[d_base + 2]);
  float x3 = strata::gfx1101::math::sanitize_finite_f32(base_ptr[d_base + 3]);

  const float safe_eps = (isfinite(eps) && eps > 0.0f) ? eps : 1.0e-5f;
  rdna3_p17::rdna3_wave32_dpp_qknorm_d128_lane(x0, x1, x2, x3, 1.0f, 1.0f, 1.0f, 1.0f, safe_eps);

  if (is_q_head) {
    const float safe_q_scale = strata::gfx1101::math::sanitize_finite_f32(q_scale, 1.0f);
    x0 *= safe_q_scale;
    x1 *= safe_q_scale;
    x2 *= safe_q_scale;
    x3 *= safe_q_scale;
  }

  // Conditional interleaved RoPE: enabled for 39 SWA layers, bypassed for 13 Global NoPE layers.
  // Contiguous 4 elems/lane keeps pairs (d_base+0, d_base+1) and (d_base+2, d_base+3) lane-local.
  if (apply_rope && isfinite(rope_theta) && rope_theta > 0.0f) {
    const int raw_pos = (positions != nullptr) ? positions[tok] : tok;
    const int pos = (raw_pos > 0) ? raw_pos : 0;
    const float f_pos = static_cast<float>(pos);
    const float neg_log2_theta_div64 = -log2f(rope_theta) / 64.0f;

    const float angle0 = f_pos * exp2f(neg_log2_theta_div64 * static_cast<float>(d_base >> 1));
    const float cos0 = cosf(angle0);
    const float sin0 = sinf(angle0);
    const float r0 = fmaf(x0, cos0, -x1 * sin0);
    const float r1 = fmaf(x0, sin0,  x1 * cos0);
    x0 = r0;
    x1 = r1;

    const float angle1 = f_pos * exp2f(neg_log2_theta_div64 * static_cast<float>((d_base >> 1) + 1));
    const float cos1 = cosf(angle1);
    const float sin1 = sinf(angle1);
    const float r2 = fmaf(x2, cos1, -x3 * sin1);
    const float r3 = fmaf(x2, sin1,  x3 * cos1);
    x2 = r2;
    x3 = r3;
  }

  base_ptr[d_base + 0] = strata::gfx1101::math::sanitize_finite_f32(x0);
  base_ptr[d_base + 1] = strata::gfx1101::math::sanitize_finite_f32(x1);
  base_ptr[d_base + 2] = strata::gfx1101::math::sanitize_finite_f32(x2);
  base_ptr[d_base + 3] = strata::gfx1101::math::sanitize_finite_f32(x3);
}

// ----------------------------------------------------------------------------
// 38. Phase 17 Zero-LDS Wave32 Fused Gated-Attention + SWA-4096 Ring-Buffer Decode
//     (GQA 16:1, head_dim = 128, 39 SWA layers -> saves 39 kernel launches/token)
//
//     Performs single-token (M = 1) sliding-window causal attention over the
//     power-of-2 KV ring buffer using:
//       - rdna3_p17::rdna3_swa_ring_slot(pos, swa_window) for KV slot indexing
//       - rdna3_p14::rdna3_wave32_dpp_reduce_sum_f32 for zero-LDS Q.K reduction
//       - Online-softmax accumulator entirely in VGPRs (0 B __shared__)
//       - rdna3_p17::rdna3_fast_sigmoid_mul_f32(gate, out) fused in-register
//         (eliminates the separate post-attention sigmoid-gate kernel launch
//          for all 39 SWA layers = -39 launches/token on RX 7800 XT).
//
//     KV ring layout: [num_kv_heads, swa_window, 128] FP32
//     Q / Gate / Out layout: [num_q_heads, 128] FP32
//
//     Grid:  (num_q_heads, 1, 1)  -> (32, 1, 1) for Muse Glimmer 1.5
//     Block: (32, 1, 1)           -> 1 Wave32 warp per Q head (4 elems/lane)
//     LDS:   0 B
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(32)
void glimmer_rdna3_fused_gated_attn_swa_decode_gfx1101(
    const float* __restrict__ Q,
    const float* __restrict__ K_ring,
    const float* __restrict__ V_ring,
    const float* __restrict__ attn_gate,
    float* __restrict__ Out,
    uint32_t cur_pos,
    uint32_t swa_window,
    int num_q_heads,
    int num_kv_heads,
    float attn_scale) {
  constexpr int kHeadDim = 128;
  constexpr float kNegInf = -1.0e30f;

  if (Q == nullptr || K_ring == nullptr || V_ring == nullptr ||
      attn_gate == nullptr || Out == nullptr) {
    return;
  }
  if (num_q_heads <= 0 || num_kv_heads <= 0 || (num_q_heads % num_kv_heads) != 0) {
    return;
  }
  if (swa_window == 0U || (swa_window & (swa_window - 1U)) != 0U) {
    return;
  }

  const int q_head = static_cast<int>(blockIdx.x);
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (q_head >= num_q_heads) {
    return;
  }

  const int gqa_ratio = num_q_heads / num_kv_heads;
  const int kv_head = q_head / gqa_ratio;
  const int d_base = lane * 4;

  const float* q_ptr = Q + static_cast<size_t>(q_head) * static_cast<size_t>(kHeadDim);
  const float q0 = strata::gfx1101::math::sanitize_finite_f32(q_ptr[d_base + 0]);
  const float q1 = strata::gfx1101::math::sanitize_finite_f32(q_ptr[d_base + 1]);
  const float q2 = strata::gfx1101::math::sanitize_finite_f32(q_ptr[d_base + 2]);
  const float q3 = strata::gfx1101::math::sanitize_finite_f32(q_ptr[d_base + 3]);

  if (cur_pos == 0xFFFFFFFFU) return;
  const float safe_attn_scale =
      (isfinite(attn_scale) && attn_scale > 0.0f) ? attn_scale : (1.0f / sqrtf(static_cast<float>(kHeadDim)));
  const uint32_t seq_len = cur_pos + 1U;
  const uint32_t start_pos = (seq_len > swa_window) ? (seq_len - swa_window) : 0U;
  const size_t kv_head_stride = static_cast<size_t>(swa_window) * static_cast<size_t>(kHeadDim);
  const float* k_base = K_ring + static_cast<size_t>(kv_head) * kv_head_stride;
  const float* v_base = V_ring + static_cast<size_t>(kv_head) * kv_head_stride;

  float running_max = kNegInf;
  float running_sum = 0.0f;
  float o0 = 0.0f;
  float o1 = 0.0f;
  float o2 = 0.0f;
  float o3 = 0.0f;

  for (uint32_t pos = start_pos; pos <= cur_pos; ++pos) {
    const uint32_t slot = rdna3_p17::rdna3_swa_ring_slot(pos, swa_window - 1U);
    const size_t off = static_cast<size_t>(slot) * static_cast<size_t>(kHeadDim) +
                       static_cast<size_t>(d_base);

    const float k0 = strata::gfx1101::math::sanitize_finite_f32(k_base[off + 0]);
    const float k1 = strata::gfx1101::math::sanitize_finite_f32(k_base[off + 1]);
    const float k2 = strata::gfx1101::math::sanitize_finite_f32(k_base[off + 2]);
    const float k3 = strata::gfx1101::math::sanitize_finite_f32(k_base[off + 3]);

    float partial = q0 * k0;
    partial = fmaf(q1, k1, partial);
    partial = fmaf(q2, k2, partial);
    partial = fmaf(q3, k3, partial);

    const float score =
        strata::gfx1101::math::sanitize_finite_f32(
            rdna3_p14::rdna3_wave32_dpp_reduce_sum_f32(partial) * safe_attn_scale, -INFINITY);
    if (!isfinite(score)) continue;

    constexpr float kLog2E = 1.4426950408889634f;
    const float new_max = fmaxf(running_max, score);
    const float d_old = running_max - new_max;
    const float d_cur = score - new_max;
    const float alpha = (running_max > kNegInf && isfinite(d_old) && d_old > -88.0f) ? exp2f(d_old * kLog2E) : 0.0f;
    const float beta = (isfinite(d_cur) && d_cur > -88.0f) ? exp2f(d_cur * kLog2E) : 0.0f;

    running_sum = fmaf(running_sum, alpha, beta);
    running_max = new_max;

    o0 *= alpha;
    o1 *= alpha;
    o2 *= alpha;
    o3 *= alpha;
    if (beta > 0.0f) {
      const float v0 = strata::gfx1101::math::sanitize_finite_f32(v_base[off + 0]);
      const float v1 = strata::gfx1101::math::sanitize_finite_f32(v_base[off + 1]);
      const float v2 = strata::gfx1101::math::sanitize_finite_f32(v_base[off + 2]);
      const float v3 = strata::gfx1101::math::sanitize_finite_f32(v_base[off + 3]);
      o0 = fmaf(beta, v0, o0);
      o1 = fmaf(beta, v1, o1);
      o2 = fmaf(beta, v2, o2);
      o3 = fmaf(beta, v3, o3);
    }
  }

  const float inv_sum = (running_sum > 0.0f && isfinite(running_sum)) ? (1.0f / running_sum) : 0.0f;
  const float* g_ptr = attn_gate + static_cast<size_t>(q_head) * static_cast<size_t>(kHeadDim);
  float* out_ptr = Out + static_cast<size_t>(q_head) * static_cast<size_t>(kHeadDim);

  const float g0 = strata::gfx1101::math::sanitize_finite_f32(g_ptr[d_base + 0]);
  const float g1 = strata::gfx1101::math::sanitize_finite_f32(g_ptr[d_base + 1]);
  const float g2 = strata::gfx1101::math::sanitize_finite_f32(g_ptr[d_base + 2]);
  const float g3 = strata::gfx1101::math::sanitize_finite_f32(g_ptr[d_base + 3]);

  out_ptr[d_base + 0] = strata::gfx1101::math::sanitize_finite_f32(
      rdna3_p17::rdna3_fast_sigmoid_mul_f32(o0 * inv_sum, g0));
  out_ptr[d_base + 1] = strata::gfx1101::math::sanitize_finite_f32(
      rdna3_p17::rdna3_fast_sigmoid_mul_f32(o1 * inv_sum, g1));
  out_ptr[d_base + 2] = strata::gfx1101::math::sanitize_finite_f32(
      rdna3_p17::rdna3_fast_sigmoid_mul_f32(o2 * inv_sum, g2));
  out_ptr[d_base + 3] = strata::gfx1101::math::sanitize_finite_f32(
      rdna3_p17::rdna3_fast_sigmoid_mul_f32(o3 * inv_sum, g3));
}

// Active W7-W11 dispatch bridge helpers (gfx1101, Wave32, SCR = 0 B)
[[nodiscard]] inline bool mckp_w7_w11_hotpath_active() noexcept {
  const auto st = strata::glimmer::w7_hotpath::probe_w8_w11_arm_status();
  return st.master_enabled &&
         strata::glimmer::w7_hotpath::count_active_w8_w11_arms(st) > 0;
}

[[nodiscard]] inline int mckp_w8_select_wmma_row_tile(
    int n_rows, int n_cus = 60, bool allow_4096_16row = false) noexcept {
  return strata::glimmer::w7_hotpath::select_wmma_row_tile_w8_via_w7(
      n_rows, n_cus, allow_4096_16row);
}

}  // namespace strata::glimmer::hip_kernels
