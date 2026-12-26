// ============================================================================
// Muse Glimmer 1.5 30B — End-to-End RX 7800 XT (gfx1101) HIP Kernels
// Wave32, 0 flat-scratch spills, 100% GGML IQ3_XXS / Q8_0 / Q4_K exactness.
// ============================================================================

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>

#include "glimmer_e2e_gfx1101.hpp"
#include "glimmer_rdna3_asm_e2e_megagraph_w7_gfx1101.hpp"
#include "../glimmer_w8_exclusive_vram_arena_gfx1101.hpp"
#include "../glimmer_w9_q4k_scale_probe_bf16_sel_gfx1101.hpp"
#include "../glimmer_w9_sse_keepalive_pcache_4g_gfx1101.hpp"
#include "../glimmer_w10_vram_reserve_curve_pinned_load_gfx1101.hpp"
#include "../glimmer_w11_qsa_gen_skip_fadvise_gfx1101.hpp"
#include "../rdna3_vgpr_audit.hpp"
#include "glimmer_w7_hotpath_dispatch_gfx1101.hpp"

#ifndef GGML_COMMON_DECL_HIP
#define GGML_COMMON_DECL_HIP
#endif
#ifndef GGML_COMMON_IMPL_HIP
#define GGML_COMMON_IMPL_HIP
#endif
#include "strata/quant/strata-quant-common.h"
#include "strata/gfx1101/fast_math_asm.cuh"
#include "strata/gfx1101/rdna3_external_wave5_adapt.hpp"
#include "glimmer_device_common.cuh"

namespace strata::glimmer::e2e_hip {

namespace {

// Wave s11p67: delegate Wave32 reductions, align-safe loads, FP16 bit conv, and Q4_K scale/min to glimmer_device_common.cuh.
using strata::glimmer::hip_common::wave32_sum;
using strata::glimmer::hip_common::wave32_max;
using strata::glimmer::hip_common::ld_u16_unaligned;
using strata::glimmer::hip_common::ld_u32_unaligned;
using strata::glimmer::hip_common::fast_ld_u16;
using strata::glimmer::hip_common::fast_ld_u32_align2;
using strata::glimmer::hip_common::fast_ld_u32_align4;
using strata::glimmer::hip_common::f16_bits_to_f32;
using strata::glimmer::hip_common::f32_to_f16_bits;
using strata::glimmer::hip_common::get_scale_min_k4_dev;
using strata::glimmer::hip_common::swar_sign_negate_i8x4;
using strata::glimmer::hip_common::rdna3_sudot4_su;
using strata::glimmer::hip_common::rdna3_sudot4_ss;

// ----------------------------------------------------------------------------
// 1. Embedding Lookup (Q4_K -> F32[H])
// Grid: (1, 1, 1), Block: (256, 1, 1)
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256)
void embd_q4k_kernel(
    const uint8_t* __restrict__ w_q4k,
    int32_t token_id,
    float* __restrict__ out,
    int H) {
  if (token_id < 0 || H <= 0 || w_q4k == nullptr || out == nullptr) return;
  const int nb = H / 256;
  const uint8_t* row = w_q4k + static_cast<size_t>(token_id) * static_cast<size_t>(nb) * 144ULL;
  const int tid = static_cast<int>(threadIdx.x);
  for (int b = 0; b < nb; ++b) {
    const uint8_t* blk = row + static_cast<size_t>(b) * 144ULL;
    const float d = f16_bits_to_f32(ld_u16_unaligned(blk));
    const float dmin = f16_bits_to_f32(ld_u16_unaligned(blk + 2));
    const uint8_t* sc = blk + 4;
    const uint8_t* qs = blk + 16;

    // Each thread decodes 1 of the 256 elements in this Q4_K super-block.
    const int j64 = tid >> 6;         // 0..3 (which 64-elem chunk)
    const int rem64 = tid & 63;       // 0..63
    const int is_hi = rem64 >> 5;     // 0 for low nibble (first 32), 1 for high nibble (second 32)
    const int l32 = rem64 & 31;       // 0..31
    const int sb = j64 * 2 + is_hi;   // sub-block 0..7
    uint8_t sc_u8, m_u8;
    get_scale_min_k4_dev(sb, sc, sc_u8, m_u8);
    const uint8_t qbyte = qs[j64 * 32 + l32];
    const uint8_t qval = is_hi ? (qbyte >> 4U) : (qbyte & 0x0FU);
    out[b * 256 + tid] = d * static_cast<float>(sc_u8) * static_cast<float>(qval) -
                         dmin * static_cast<float>(m_u8);
  }
}

// Wave s11p62: GPU-resident BF16 Token Embedding Lookup (uint4 vectorized)
__global__ __launch_bounds__(256)
void embd_bf16_kernel(
    const uint16_t* __restrict__ w_bf16,
    int32_t token_id,
    float* __restrict__ out,
    int H) {
  const int tid = static_cast<int>(threadIdx.x);
  if (w_bf16 == nullptr || out == nullptr || H <= 0) return;
  if (token_id < 0) {
    for (int i = tid; i < H; i += 256) out[i] = 0.0f;
    return;
  }
  const uint16_t* row = w_bf16 + static_cast<size_t>(token_id) * static_cast<size_t>(H);
  const bool aligned16 =
      ((H & 7) == 0) &&
      ((reinterpret_cast<uintptr_t>(row) & 15U) == 0U) &&
      ((reinterpret_cast<uintptr_t>(out) & 15U) == 0U);
  if (aligned16) {
    const int nvec = H >> 3;
    const uint4* row4 = reinterpret_cast<const uint4*>(row);
    float4* out4 = reinterpret_cast<float4*>(out);
    for (int i = tid; i < nvec; i += 256) {
      const uint4 v = row4[i];
      out4[i * 2 + 0] = make_float4(
          __uint_as_float((v.x & 0xFFFFU) << 16U),
          __uint_as_float(v.x & 0xFFFF0000U),
          __uint_as_float((v.y & 0xFFFFU) << 16U),
          __uint_as_float(v.y & 0xFFFF0000U));
      out4[i * 2 + 1] = make_float4(
          __uint_as_float((v.z & 0xFFFFU) << 16U),
          __uint_as_float(v.z & 0xFFFF0000U),
          __uint_as_float((v.w & 0xFFFFU) << 16U),
          __uint_as_float(v.w & 0xFFFF0000U));
    }
  } else {
    for (int i = tid; i < H; i += 256) {
      out[i] = __uint_as_float(static_cast<uint32_t>(row[i]) << 16U);
    }
  }
}

// Wave s11p63: GPU-resident Q6_K (qtype == 14U, 210 B / 256 elems) token_embd -> F32[H]
__device__ __forceinline__ void embd_q6k_row_to_f32(
    const uint8_t* __restrict__ w_q6k,
    int32_t token_id,
    float* __restrict__ out,
    int H) {
  const int tid = static_cast<int>(threadIdx.x);
  if (token_id < 0) {
    for (int i = tid; i < H; i += 256) out[i] = 0.0f;
    return;
  }
  const int nb = H >> 8;
  const uint8_t* row = w_q6k +
      static_cast<uint64_t>(token_id) * static_cast<uint64_t>(nb) * 210ULL;
  const int n128     = tid >> 7;
  const int quarter  = (tid >> 5) & 3;
  const int l        = tid & 31;
  const int is       = l >> 4;
  const int ql_idx   = n128 * 64 + ((quarter & 1) << 5) + l;
  const int ql_shift = (quarter >> 1) << 2;
  const int qh_idx   = 128 + n128 * 32 + l;
  const int qh_shift = quarter << 1;
  const int sc_idx   = 192 + n128 * 8 + quarter * 2 + is;
  for (int b = 0; b < nb; ++b) {
    const uint8_t* blk = row + static_cast<uint64_t>(b) * 210ULL;
    const float d_raw = f16_bits_to_f32(ld_u16_unaligned(blk + 208));
    const float d = isfinite(d_raw) ? d_raw : 0.0f;
    const uint32_t low = (static_cast<uint32_t>(blk[ql_idx]) >> ql_shift) & 0x0FU;
    const uint32_t hi  = (static_cast<uint32_t>(blk[qh_idx]) >> qh_shift) & 0x03U;
    const int32_t  q   = static_cast<int32_t>(low | (hi << 4U)) - 32;
    const int8_t   sc  = static_cast<int8_t>(blk[sc_idx]);
    out[b * 256 + tid] = d * static_cast<float>(sc) * static_cast<float>(q);
  }
}

__global__ __launch_bounds__(256)
void embd_q6k_kernel(
    const uint8_t* __restrict__ w_q6k,
    int32_t token_id,
    float* __restrict__ out,
    int H) {
  if (w_q6k == nullptr || out == nullptr || H <= 0 || ((H & 255) != 0)) return;
  embd_q6k_row_to_f32(w_q6k, token_id, out, H);
}

// Wave s11p63: GPU-resident Q8_0 (qtype == 8U, 34 B / 32 elems, align-safe) token_embd -> F32[H]
__device__ __forceinline__ void embd_q8_0_row_to_f32(
    const uint8_t* __restrict__ w_q8_0,
    int32_t token_id,
    float* __restrict__ out,
    int H) {
  const int tid = static_cast<int>(threadIdx.x);
  if (token_id < 0) {
    for (int i = tid; i < H; i += 256) out[i] = 0.0f;
    return;
  }
  const int nb = (H + 31) >> 5;
  const uint8_t* row = w_q8_0 +
      static_cast<uint64_t>(token_id) * static_cast<uint64_t>(nb) * 34ULL;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  for (int b = warp; b < nb; b += 8) {
    const uint8_t* blk = row + static_cast<uint64_t>(b) * 34ULL;
    const float d_raw = f16_bits_to_f32(ld_u16_unaligned(blk));
    const float d = isfinite(d_raw) ? d_raw : 0.0f;
    const int8_t q = static_cast<int8_t>(blk[2 + lane]);
    const int out_idx = (b << 5) + lane;
    if (out_idx < H) {
      out[out_idx] = d * static_cast<float>(q);
    }
  }
}

__global__ __launch_bounds__(256)
void embd_q8_0_kernel(
    const uint8_t* __restrict__ w_q8_0,
    int32_t token_id,
    float* __restrict__ out,
    int H) {
  if (w_q8_0 == nullptr || out == nullptr || H <= 0) return;
  embd_q8_0_row_to_f32(w_q8_0, token_id, out, H);
}

// ----------------------------------------------------------------------------
// 1b. Token Embedding LoRA Add (F32)
// GGUF token_embd.weight.lora_a: ne0=rank, ne1=V (or ne0=1, ne1=V)
// GGUF token_embd.weight.lora_b: ne0=rank, ne1=H (or ne0=1, ne1=H)
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256)
void lora_embd_f32_kernel(
    const float* __restrict__ lora_a,
    const float* __restrict__ lora_b,
    int32_t token_id,
    float scale,
    float* __restrict__ out,
    int H,
    int rank) {
  const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (i >= H || token_id < 0 || rank <= 0 || lora_a == nullptr || lora_b == nullptr || out == nullptr) return;
  float acc = 0.0f;
  for (int r = 0; r < rank; ++r) {
    // GGUF layout: lora_a has shape (rank, V) -> element (r, tok) at tok*rank + r
    // lora_b has shape (rank, H) -> element (r, i) at i*rank + r
    acc += lora_a[static_cast<size_t>(token_id) * rank + r] *
           lora_b[static_cast<size_t>(i) * rank + r];
  }
  out[i] += scale * acc;
}

// ----------------------------------------------------------------------------
// 2. RMSNorm (F32, shift=0.0 since GGUF already baked +1.0)
// Grid: (1, 1, 1), Block: (256, 1, 1)
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(512)
void rmsnorm_kernel(
    const float* __restrict__ in,
    const float* __restrict__ w,
    float* __restrict__ out,
    int H,
    float eps) {
  __shared__ float s_sum[16];
  const int tid = static_cast<int>(threadIdx.x);
  const int num_warps = static_cast<int>(blockDim.x) >> 5;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  float ss = 0.0f;
  for (int i = tid; i < H; i += static_cast<int>(blockDim.x)) {
    const float v = in[i];
    ss += v * v;
  }
  ss = wave32_sum(ss);
  if (lane == 0) s_sum[warp] = ss;
  __syncthreads();

  float total = (lane < num_warps) ? s_sum[lane] : 0.0f;
  total = wave32_sum(total);
  if (H <= 0) return;
  const float rms_raw = total / static_cast<float>(H) + eps; const float inv_rms = isfinite(rms_raw) ? rsqrtf(fmaxf(rms_raw, 1.0e-12f)) : 0.0f;

  for (int i = tid; i < H; i += static_cast<int>(blockDim.x)) {
    const float sc = (w != nullptr) ? w[i] : 1.0f;
    out[i] = in[i] * inv_rms * sc;
  }
}

// ----------------------------------------------------------------------------
// 3. Fused Post-Norm + Residual Add: res[i] += rmsnorm(in, w, eps)[i]
// Grid: (1, 1, 1), Block: (256, 1, 1)
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256)
void post_norm_add_residual_kernel(
    float* __restrict__ res,
    const float* __restrict__ in,
    const float* __restrict__ w,
    int H,
    float eps) {
  __shared__ float s_sum[8];
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  float ss = 0.0f;
  for (int i = tid; i < H; i += 256) {
    const float v = in[i];
    ss += v * v;
  }
  ss = wave32_sum(ss);
  if (lane == 0) s_sum[warp] = ss;
  __syncthreads();

  float total = (lane < 8) ? s_sum[lane] : 0.0f;
  total = wave32_sum(total);
  if (H <= 0) return;
  const float rms_raw = total / static_cast<float>(H) + eps; const float inv_rms = isfinite(rms_raw) ? rsqrtf(fmaxf(rms_raw, 1.0e-12f)) : 0.0f;

  for (int i = tid; i < H; i += 256) {
    const float wi = (w != nullptr) ? w[i] : 1.0f;
    res[i] += in[i] * inv_rms * wi;
  }
}

// ----------------------------------------------------------------------------
// 4. IQ3_XXS GEMV (Wave 2: 2 rows/warp = 8 rows/block, aligned u16/u32 loads,
//    branchless IEEE-754 sign XOR, shared float4 x0/x1 across 2 rows, unroll 2)
// ----------------------------------------------------------------------------
__device__ __forceinline__ float apply_sign_xor(float v, uint32_t mask_bit) {
  return __int_as_float(__float_as_int(v) ^ (mask_bit ? 0x80000000U : 0U));
}

__device__ __forceinline__ float iq3xxs_dot_block_lane_x(
    const uint8_t* __restrict__ blk,
    const float4& x0,
    const float4& x1,
    const uint32_t* __restrict__ s_grid,
    const uint8_t* __restrict__ s_signs,
    int ib32,
    int l) {
  const float d = f16_bits_to_f32(*reinterpret_cast<const uint16_t*>(blk));
  const uint16_t a_lo = *reinterpret_cast<const uint16_t*>(blk + 66 + ib32 * 4);
  const uint16_t a_hi = *reinterpret_cast<const uint16_t*>(blk + 68 + ib32 * 4);
  const uint32_t aux32 = static_cast<uint32_t>(a_lo) | (static_cast<uint32_t>(a_hi) << 16U);
  const float db = d * (0.5f + static_cast<float>(aux32 >> 28U)) * 0.5f;
  const uint8_t signs = s_signs[(aux32 >> (7U * l)) & 0x7FU];
  const uint16_t qpair = *reinterpret_cast<const uint16_t*>(blk + 2 + ib32 * 8 + 2 * l);
  const uint32_t g1 = s_grid[qpair & 0xFFU];
  const uint32_t g2 = s_grid[qpair >> 8U];

  float acc = 0.0f;
  acc = fmaf(apply_sign_xor(static_cast<float>(g1 & 0xFFU), signs & 0x01U), x0.x, acc);
  acc = fmaf(apply_sign_xor(static_cast<float>((g1 >> 8U) & 0xFFU), signs & 0x02U), x0.y, acc);
  acc = fmaf(apply_sign_xor(static_cast<float>((g1 >> 16U) & 0xFFU), signs & 0x04U), x0.z, acc);
  acc = fmaf(apply_sign_xor(static_cast<float>((g1 >> 24U) & 0xFFU), signs & 0x08U), x0.w, acc);
  acc = fmaf(apply_sign_xor(static_cast<float>(g2 & 0xFFU), signs & 0x10U), x1.x, acc);
  acc = fmaf(apply_sign_xor(static_cast<float>((g2 >> 8U) & 0xFFU), signs & 0x20U), x1.y, acc);
  acc = fmaf(apply_sign_xor(static_cast<float>((g2 >> 16U) & 0xFFU), signs & 0x40U), x1.z, acc);
  acc = fmaf(apply_sign_xor(static_cast<float>((g2 >> 24U) & 0xFFU), signs & 0x80U), x1.w, acc);
  return db * acc;
}

__global__ __launch_bounds__(128)
void gemv_iq3xxs_kernel(
    const uint8_t* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    int N,
    int K) {
  __shared__ uint32_t s_grid[256];
  __shared__ uint8_t s_signs[128];

  const int tid = static_cast<int>(threadIdx.x);
  s_grid[tid] = iq3xxs_grid[tid];
  s_grid[tid + 128] = iq3xxs_grid[tid + 128];
  s_signs[tid] = ksigns_iq2xs[tid];
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row0 = (static_cast<int>(blockIdx.x) * 4 + warp) * 2;
  if (row0 >= N) return;
  const int row1 = row0 + 1;
  const bool has1 = (row1 < N);

  const int ib32 = lane >> 2;
  const int l = lane & 3;
  const int nb = K >> 8;
  const size_t row_bytes = static_cast<size_t>(nb) * 98ULL;
  const uint8_t* w0 = w + static_cast<size_t>(row0) * row_bytes;
  const uint8_t* w1 = has1 ? (w0 + row_bytes) : w0;

  float sum0 = 0.0f;
  float sum1 = 0.0f;
#pragma unroll 2
  for (int b = 0; b < nb; ++b) {
    const float* xb = x + b * 256 + ib32 * 32 + l * 8;
    const float4 x0 = *reinterpret_cast<const float4*>(xb);
    const float4 x1 = *reinterpret_cast<const float4*>(xb + 4);
    sum0 += iq3xxs_dot_block_lane_x(w0 + b * 98, x0, x1, s_grid, s_signs, ib32, l);
    if (has1) {
      sum1 += iq3xxs_dot_block_lane_x(w1 + b * 98, x0, x1, s_grid, s_signs, ib32, l);
    }
  }
  sum0 = wave32_sum(sum0);
  if (lane == 0) y[row0] = sum0;
  if (has1) {
    sum1 = wave32_sum(sum1);
    if (lane == 0) y[row1] = sum1;
  }
}

// ----------------------------------------------------------------------------
// 5. Fused FFN Gate + Up + SwiGLU (IQ3_XXS) — reads x ONCE for both projections
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(128)
void gemv_iq3xxs_fused_gate_up_silu_kernel(
    const uint8_t* __restrict__ w_gate,
    const uint8_t* __restrict__ w_up,
    const float* __restrict__ x,
    float* __restrict__ out,
    int N,
    int K) {
  __shared__ uint32_t s_grid[256];
  __shared__ uint8_t s_signs[128];

  const int tid = static_cast<int>(threadIdx.x);
  s_grid[tid] = iq3xxs_grid[tid];
  s_grid[tid + 128] = iq3xxs_grid[tid + 128];
  s_signs[tid] = ksigns_iq2xs[tid];
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row = static_cast<int>(blockIdx.x) * 4 + warp;
  if (row >= N) return;

  const int ib32 = lane >> 2;
  const int l = lane & 3;
  const int nb = K >> 8;
  const size_t row_bytes = static_cast<size_t>(nb) * 98ULL;
  const uint8_t* wg_row = w_gate + static_cast<size_t>(row) * row_bytes;
  const uint8_t* wu_row = w_up + static_cast<size_t>(row) * row_bytes;

  float sg = 0.0f;
  float su = 0.0f;
#pragma unroll 2
  for (int b = 0; b < nb; ++b) {
    const float* xb = x + b * 256 + ib32 * 32 + l * 8;
    const float4 x0 = *reinterpret_cast<const float4*>(xb);
    const float4 x1 = *reinterpret_cast<const float4*>(xb + 4);
    sg += iq3xxs_dot_block_lane_x(wg_row + b * 98, x0, x1, s_grid, s_signs, ib32, l);
    su += iq3xxs_dot_block_lane_x(wu_row + b * 98, x0, x1, s_grid, s_signs, ib32, l);
  }
  sg = wave32_sum(sg);
  su = wave32_sum(su);
  if (lane == 0) {
    constexpr float kLog2E = 1.44269504088896340736f;
    const float silu_g = (sg < -88.0f) ? 0.0f : ((sg > 88.0f) ? sg : (sg / (1.0f + exp2f(-sg * kLog2E))));
    out[row] = silu_g * su;
  }
}

// ----------------------------------------------------------------------------
// 6. Q8_0 GEMV (M=1, K=6656, N=256) — 1 block (128 threads = 4 warps) per row
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(128)
void gemv_q8_0_kernel(
    const uint8_t* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    int N,
    int K) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= N) return;

  __shared__ float s_warp[4];
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int nb = K >> 5;  // 32 elems per block_q8_0 (34 B)
  const uint8_t* w_row = w + static_cast<size_t>(row) * static_cast<size_t>(nb) * 34ULL;

  float acc = 0.0f;
  for (int b = warp; b < nb; b += 4) {
    const uint8_t* blk = w_row + b * 34;
    const float d = f16_bits_to_f32(ld_u16_unaligned(blk));
    const int8_t q = static_cast<int8_t>(blk[2 + lane]);
    acc += (d * static_cast<float>(q)) * x[b * 32 + lane];
  }
  acc = wave32_sum(acc);
  if (lane == 0) s_warp[warp] = acc;
  __syncthreads();

  if (tid == 0) {
    y[row] = s_warp[0] + s_warp[1] + s_warp[2] + s_warp[3];
  }
}

// ----------------------------------------------------------------------------
// 7. Fused QK-Norm + Local SWA NeoX RoPE + KV Cache Store (F16)
// Grid: (34, 1, 1) — blocks 0..31 = Q heads, blocks 32..33 = K/V heads
// Block: (64, 1, 1) — 2 Wave32 warps handle 128 dims as 64 NeoX pairs (d, d+64)
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(64)
void qknorm_rope_kvstore_kernel(
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    uint16_t* __restrict__ k_cache,
    uint16_t* __restrict__ v_cache,
    int pos,
    int kv_slot,
    int apply_rope,
    float neg_log2_theta_div64,
    float eps) {
  if (q == nullptr || k == nullptr || v == nullptr ||
      q_norm == nullptr || k_norm == nullptr ||
      k_cache == nullptr || v_cache == nullptr || kv_slot < 0) {
    return;
  }
  __shared__ float s_w[2];
  const int b = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);  // 0..63
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const bool is_q = (b < 32);
  const int h = is_q ? b : (b - 32);
  float* vec = is_q ? (q + h * 128) : (k + h * 128);
  const float* nw = is_q ? q_norm : k_norm;

  // Target Q/K shares the KV cache with batched prefill and tree verification
  // (is_neox=0). The draft has its own cache and a separate RoPE layout.
  const int d0 = tid * 2;
  const int d1 = d0 + 1;
  const float x0 = vec[d0];
  const float x1 = vec[d1];
  float ss = x0 * x0 + x1 * x1;
  ss = wave32_sum(ss);
  if (lane == 0) s_w[warp] = ss;
  __syncthreads();
  const float rms_raw = (s_w[0] + s_w[1]) / 128.0f + eps; const float inv_rms = isfinite(rms_raw) ? rsqrtf(fmaxf(rms_raw, 1.0e-12f)) : 0.0f;

  float y0 = x0 * inv_rms * nw[d0];
  float y1 = x1 * inv_rms * nw[d1];

  if (apply_rope) {
    const float freq = exp2f(neg_log2_theta_div64 * static_cast<float>(tid));
    const float angle = static_cast<float>(pos) * freq;
    float s, c;
    sincosf(angle, &s, &c);
    const float r0 = y0 * c - y1 * s;
    const float r1 = y1 * c + y0 * s;
    y0 = r0;
    y1 = r1;
  }

  vec[d0] = y0;
  vec[d1] = y1;

  if (!is_q) {
    const size_t base = (static_cast<size_t>(kv_slot) * 2ULL + static_cast<size_t>(h)) * 128ULL;
    k_cache[base + d0] = f32_to_f16_bits(y0);
    k_cache[base + d1] = f32_to_f16_bits(y1);
    const float* vh = v + h * 128;
    v_cache[base + d0] = f32_to_f16_bits(vh[d0]);
    v_cache[base + d1] = f32_to_f16_bits(vh[d1]);
  }
}

// ----------------------------------------------------------------------------
// 8. GQA 16:1 Attention Decode + Sigmoid Gate (32 blocks × 128 threads)
// Each block handles 1 Q head; 4 warps split the token sequence, online-softmax merge.
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(128)
void gqa16_attn_gated_kernel(
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    float* __restrict__ out,
    int pos,
    int is_swa,
    int swa_window, int swa_cap) {
  const int qh = static_cast<int>(blockIdx.x);
  const int kvh = qh >> 4;  // 16:1 GQA
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  if (pos < 0 || (is_swa && (swa_window <= 0 || swa_cap < swa_window))) return;
  const bool swa_pow2 = is_swa && ((swa_cap & (swa_cap - 1)) == 0);
  const int t_start = (is_swa && (pos + 1 > swa_window)) ? (pos + 1 - swa_window) : 0;
  const int t_end = pos + 1;
  constexpr float kLog2E = 1.44269504088896340736f;
  const float inv_sqrt_d_log2e = 0.08838834764831845f * kLog2E;  // (1 / sqrt(128)) * log2(e)

  // Each lane holds 4 elements of Q: d = lane, lane+32, lane+64, lane+96
  const float* qh_ptr = q + qh * 128;
  const float q0 = qh_ptr[lane];
  const float q1 = qh_ptr[lane + 32];
  const float q2 = qh_ptr[lane + 64];
  const float q3 = qh_ptr[lane + 96];

  float m_loc = -1e30f;
  float l_loc = 0.0f;
  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

  const int global_cap = (!is_swa && swa_cap < 0) ? -swa_cap : 0;
  const int eff_t_end = (global_cap > 0 && t_end > global_cap) ? global_cap : t_end;
  int slot = t_start + warp;
  if (is_swa) {
    slot = swa_pow2 ? (slot & (swa_cap - 1)) : (slot % swa_cap);
  } else if (global_cap > 0) {
    slot = glimmer_global_store_slot(t_start + warp, swa_cap);
  }
  for (int t = t_start + warp; t < eff_t_end; t += 4) {
    const size_t base = (static_cast<size_t>(slot) * 2ULL + static_cast<size_t>(kvh)) * 128ULL;
    const uint16_t* kc = k_cache + base;
    const uint16_t* vc = v_cache + base;

    float dot = q0 * f16_bits_to_f32(kc[lane]) +
                q1 * f16_bits_to_f32(kc[lane + 32]) +
                q2 * f16_bits_to_f32(kc[lane + 64]) +
                q3 * f16_bits_to_f32(kc[lane + 96]);
    const float score = wave32_sum(dot) * inv_sqrt_d_log2e;

    if (isfinite(score)) {
      if (l_loc == 0.0f) {
        m_loc = score;
        l_loc = 1.0f;
        o0 = f16_bits_to_f32(vc[lane]);
        o1 = f16_bits_to_f32(vc[lane + 32]);
        o2 = f16_bits_to_f32(vc[lane + 64]);
        o3 = f16_bits_to_f32(vc[lane + 96]);
      } else if (score > m_loc) {
        const float d_old = m_loc - score;
        const float alpha = (isfinite(d_old) && d_old > -126.9f) ? exp2f(d_old) : 0.0f;
        l_loc = l_loc * alpha + 1.0f;
        o0 = o0 * alpha + f16_bits_to_f32(vc[lane]);
        o1 = o1 * alpha + f16_bits_to_f32(vc[lane + 32]);
        o2 = o2 * alpha + f16_bits_to_f32(vc[lane + 64]);
        o3 = o3 * alpha + f16_bits_to_f32(vc[lane + 96]);
        m_loc = score;
      } else {
        const float d_cur = score - m_loc;
        if (isfinite(d_cur) && d_cur > -126.9f) {
          const float p = exp2f(d_cur);
          l_loc += p;
          o0 = fmaf(p, f16_bits_to_f32(vc[lane]), o0);
          o1 = fmaf(p, f16_bits_to_f32(vc[lane + 32]), o1);
          o2 = fmaf(p, f16_bits_to_f32(vc[lane + 64]), o2);
          o3 = fmaf(p, f16_bits_to_f32(vc[lane + 96]), o3);
        }
      }
    }
    slot += 4;
    if (is_swa && slot >= swa_cap) {
      slot -= swa_cap;
      if (slot >= swa_cap) slot %= swa_cap;
    }
  }

  // Merge 4 warps in LDS
  __shared__ float s_m[4];
  __shared__ float s_l[4];
  __shared__ float s_o[4][128];

  if (lane == 0) {
    s_m[warp] = m_loc;
    s_l[warp] = l_loc;
  }
  s_o[warp][lane] = o0;
  s_o[warp][lane + 32] = o1;
  s_o[warp][lane + 64] = o2;
  s_o[warp][lane + 96] = o3;
  __syncthreads();

  if (tid < 128) {
    const float m_all = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
    float l_all = 0.0f;
    float o_all = 0.0f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      if (s_l[w] > 0.0f) {
        const float dm = s_m[w] - m_all;
        const float c = (isfinite(dm) && dm > -126.9f) ? exp2f(dm) : 0.0f;
        l_all += s_l[w] * c;
        o_all += s_o[w][tid] * c;
      }
    }
    const float val = (l_all > 0.0f) ? (o_all / l_all) : 0.0f;
    const float g = gate[qh * 128 + tid];
    const float sig = !isfinite(g) ? 0.0f : ((g < -88.0f) ? 0.0f : ((g > 88.0f) ? 1.0f : (1.0f / (1.0f + exp2f(-g * kLog2E)))));
    out[qh * 128 + tid] = val * sig;
  }
}

// ----------------------------------------------------------------------------
// 9. LM Head (Q4_K, V=202048, K=6656) + output_mult + tanh softcap
// Wave 2: 2 rows/warp (8 rows/block), shares x loads across both rows!
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(128)
void lmhead_q4k_softcap_kernel(
    const uint8_t* __restrict__ w_q4k,
    const float* __restrict__ x,
    float* __restrict__ logits,
    int V,
    int K,
    float output_mult,
    float softcap) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row0 = (static_cast<int>(blockIdx.x) * 4 + warp) * 2;
  if (row0 >= V) return;
  const int row1 = row0 + 1;
  const bool has1 = (row1 < V);

  const int nb = K >> 8;  // 26 super-blocks
  const size_t row_bytes = static_cast<size_t>(nb) * 144ULL;
  const uint8_t* w0 = w_q4k + static_cast<size_t>(row0) * row_bytes;
  const uint8_t* w1 = has1 ? (w0 + row_bytes) : w0;

  float sum0 = 0.0f;
  float sum1 = 0.0f;
  for (int b = 0; b < nb; ++b) {
    const uint8_t* blk0 = w0 + b * 144;
    const uint8_t* blk1 = w1 + b * 144;
    const float d0 = f16_bits_to_f32(*reinterpret_cast<const uint16_t*>(blk0));
    const float dm0 = f16_bits_to_f32(*reinterpret_cast<const uint16_t*>(blk0 + 2));
    const float d1 = has1 ? f16_bits_to_f32(*reinterpret_cast<const uint16_t*>(blk1)) : 0.0f;
    const float dm1 = has1 ? f16_bits_to_f32(*reinterpret_cast<const uint16_t*>(blk1 + 2)) : 0.0f;
    const uint8_t* sc0p = blk0 + 4;
    const uint8_t* qs0p = blk0 + 16;
    const uint8_t* sc1p = blk1 + 4;
    const uint8_t* qs1p = blk1 + 16;
    const float* xb = x + b * 256;

    float b0 = 0.0f, b1 = 0.0f;
#pragma unroll
    for (int j64 = 0; j64 < 4; ++j64) {
      const float x_lo = xb[j64 * 64 + lane];
      const float x_hi = xb[j64 * 64 + 32 + lane];
      uint8_t s0a, m0a, s0b, m0b;
      get_scale_min_k4_dev(j64 * 2, sc0p, s0a, m0a);
      get_scale_min_k4_dev(j64 * 2 + 1, sc0p, s0b, m0b);
      const uint8_t qb0 = qs0p[j64 * 32 + lane];
      b0 = fmaf(d0 * static_cast<float>(s0a) * static_cast<float>(qb0 & 0x0FU) - dm0 * static_cast<float>(m0a), x_lo, b0);
      b0 = fmaf(d0 * static_cast<float>(s0b) * static_cast<float>(qb0 >> 4U) - dm0 * static_cast<float>(m0b), x_hi, b0);
      if (has1) {
        uint8_t s1a, m1a, s1b, m1b;
        get_scale_min_k4_dev(j64 * 2, sc1p, s1a, m1a);
        get_scale_min_k4_dev(j64 * 2 + 1, sc1p, s1b, m1b);
        const uint8_t qb1 = qs1p[j64 * 32 + lane];
        b1 = fmaf(d1 * static_cast<float>(s1a) * static_cast<float>(qb1 & 0x0FU) - dm1 * static_cast<float>(m1a), x_lo, b1);
        b1 = fmaf(d1 * static_cast<float>(s1b) * static_cast<float>(qb1 >> 4U) - dm1 * static_cast<float>(m1b), x_hi, b1);
      }
    }
    sum0 += b0;
    sum1 += b1;
  }

  auto fast_softcap = [](float sc, float cap) __device__ -> float {
    if (cap <= 0.0f) return sc;
    const float u = sc / cap;
    if (u >= 10.0f) return cap;
    if (u <= -10.0f) return -cap;
    const float e = strata::gfx1101::math::exp2_f32(-2.0f * u * 1.4426950408889634f);
    return cap * (2.0f / (1.0f + e) - 1.0f);
  };
  sum0 = wave32_sum(sum0);
  if (lane == 0) {
    const float sc_raw = sum0 * output_mult;
    const float sc = isfinite(sc_raw) ? sc_raw : 0.0f;
    logits[row0] = fast_softcap(sc, softcap);
  }
  if (has1) {
    sum1 = wave32_sum(sum1);
    if (lane == 0) {
      const float sc_raw = sum1 * output_mult;
      const float sc = isfinite(sc_raw) ? sc_raw : 0.0f;
      logits[row1] = fast_softcap(sc, softcap);
    }
  }
}

// ----------------------------------------------------------------------------
// 10. Single-Block Argmax over V=202048 logits
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256)
void argmax_f32_kernel(
    const float* __restrict__ logits,
    int V,
    int32_t* __restrict__ out_id,
    float* __restrict__ out_val) {
  __shared__ float s_val[8];
  __shared__ int32_t s_id[8];

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  float best_v = -INFINITY;
  int32_t best_i = 0;
  if (logits != nullptr && V > 0) {
    for (int i = tid; i < V; i += 256) {
      const float v = logits[i];
      if (isfinite(v) && (v > best_v || (v == best_v && i < best_i))) {
        best_v = v;
        best_i = i;
      }
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_xor(best_v, off, 32);
    const int32_t oi = __shfl_xor(best_i, off, 32);
    if (ov > best_v || (ov == best_v && oi < best_i)) {
      best_v = ov;
      best_i = oi;
    }
  }
  if (lane == 0) {
    s_val[warp] = best_v;
    s_id[warp] = best_i;
  }
  __syncthreads();

  if (warp == 0) {
    float bv = (lane < 8) ? s_val[lane] : -INFINITY;
    int32_t bi = (lane < 8) ? s_id[lane] : 0;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      const float ov = __shfl_xor(bv, off, 32);
      const int32_t oi = __shfl_xor(bi, off, 32);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
      }
    }
    if (lane == 0) {
      if (out_id != nullptr) *out_id = bi;
      if (out_val != nullptr) *out_val = bv;
    }
  }
}

// ----------------------------------------------------------------------------
// 11. LoRA Kernels (F32 & F16)
// Stage 1: tmp[r] = dot(A[r, :], x[:])  (GGUF A: ne0=in_dim, ne1=rank -> row r is A + r*in_dim)
// Stage 2: y[o] += scale * dot(B[o, :], tmp[:]) (GGUF B: ne0=rank, ne1=out_dim -> row o is B + o*rank)
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256)
void lora_stage1_f32_kernel(
    const float* __restrict__ a,
    const float* __restrict__ x,
    float* __restrict__ tmp,
    int in_dim,
    int rank) {
  const int r = static_cast<int>(blockIdx.x);
  if (r >= rank) return;
  __shared__ float s_w[8];
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const float* a_row = a + static_cast<size_t>(r) * in_dim;
  float sum = 0.0f;
  for (int i = tid; i < in_dim; i += 256) sum += a_row[i] * x[i];
  sum = wave32_sum(sum);
  if (lane == 0) s_w[warp] = sum;
  __syncthreads();
  float tot = (lane < 8) ? s_w[lane] : 0.0f;
  tot = wave32_sum(tot);
  if (tid == 0) tmp[r] = tot;
}

__global__ __launch_bounds__(256)
void lora_stage2_f32_kernel(
    const float* __restrict__ b,
    const float* __restrict__ tmp,
    float* __restrict__ y,
    int out_dim,
    int rank,
    float scale) {
  const int o = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (o >= out_dim) return;
  const float* b_row = b + static_cast<size_t>(o) * rank;
  float acc = 0.0f;
  for (int r = 0; r < rank; ++r) acc += b_row[r] * tmp[r];
  y[o] += scale * acc;
}

__global__ __launch_bounds__(256)
void lora_stage1_f16_kernel(
    const uint16_t* __restrict__ a,
    const float* __restrict__ x,
    float* __restrict__ tmp,
    int in_dim,
    int rank) {
  const int r = static_cast<int>(blockIdx.x);
  if (r >= rank) return;
  __shared__ float s_w[8];
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const uint16_t* a_row = a + static_cast<size_t>(r) * in_dim;
  float sum = 0.0f;
  for (int i = tid; i < in_dim; i += 256) sum += f16_bits_to_f32(a_row[i]) * x[i];
  sum = wave32_sum(sum);
  if (lane == 0) s_w[warp] = sum;
  __syncthreads();
  float tot = (lane < 8) ? s_w[lane] : 0.0f;
  tot = wave32_sum(tot);
  if (tid == 0) tmp[r] = tot;
}

__global__ __launch_bounds__(256)
void lora_stage2_f16_kernel(
    const uint16_t* __restrict__ b,
    const float* __restrict__ tmp,
    float* __restrict__ y,
    int out_dim,
    int rank,
    float scale) {
  const int o = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (o >= out_dim) return;
  const uint16_t* b_row = b + static_cast<size_t>(o) * rank;
  float acc = 0.0f;
  for (int r = 0; r < rank; ++r) acc += f16_bits_to_f32(b_row[r]) * tmp[r];
  y[o] += scale * acc;
}

__global__ __launch_bounds__(512)
void silu_mul_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    int N) {
  const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                static_cast<int>(threadIdx.x);
  if (i >= N) return;
  const float g = gate[i];
  constexpr float kLog2E = strata::gfx1101::ext_wave5::kRcpLn2;
  const float silu_g =
      (g < -88.0f) ? 0.0f : ((g > 88.0f) ? g : (g / (1.0f + strata::gfx1101::math::exp2_f32(-g * kLog2E))));
  out[i] = silu_g * up[i];
}

}  // namespace

void launch_embd_q4k(
    const uint8_t* d_tok_embd_q4k, int32_t token_id, float* d_out, int H, hipStream_t stream) {
  if (d_tok_embd_q4k == nullptr || d_out == nullptr || token_id < 0 || H <= 0 || ((H & 255) != 0)) return;
  hipLaunchKernelGGL(embd_q4k_kernel, dim3(1), dim3(256), 0, stream, d_tok_embd_q4k, token_id, d_out, H);
}

void launch_embd_bf16(
    const uint16_t* d_tok_embd_bf16, int32_t token_id, float* d_out, int H, hipStream_t stream) {
  if (d_tok_embd_bf16 == nullptr || d_out == nullptr || H <= 0) return;
  hipLaunchKernelGGL(embd_bf16_kernel, dim3(1), dim3(256), 0, stream, d_tok_embd_bf16, token_id, d_out, H);
}

void launch_embd_q6k(
    const uint8_t* d_tok_embd_q6k, int32_t token_id,
    float* d_out, int H, hipStream_t stream) {
  if (d_tok_embd_q6k == nullptr || d_out == nullptr || H <= 0 || ((H & 255) != 0)) return;
  hipLaunchKernelGGL(embd_q6k_kernel, dim3(1), dim3(256), 0, stream,
                     d_tok_embd_q6k, token_id, d_out, H);
}

void launch_embd_q8_0(
    const uint8_t* d_tok_embd_q8_0, int32_t token_id,
    float* d_out, int H, hipStream_t stream) {
  if (d_tok_embd_q8_0 == nullptr || d_out == nullptr || H <= 0) return;
  hipLaunchKernelGGL(embd_q8_0_kernel, dim3(1), dim3(256), 0, stream,
                     d_tok_embd_q8_0, token_id, d_out, H);
}

void launch_lora_embd_f32(
    const float* d_lora_a, const float* d_lora_b, int32_t token_id, float scale,
    float* d_out, int H, int V, int rank, hipStream_t stream) {
  if (d_lora_a == nullptr || d_lora_b == nullptr || d_out == nullptr ||
      H <= 0 || rank <= 0 || token_id < 0 || (V > 0 && token_id >= V)) return;
  const int blocks = (H + 255) / 256;
  hipLaunchKernelGGL(lora_embd_f32_kernel, dim3(blocks), dim3(256), 0, stream,
                     d_lora_a, d_lora_b, token_id, scale, d_out, H, rank);
}

void launch_rmsnorm(
    const float* d_in, const float* d_w, float* d_out, int H, float eps, hipStream_t stream) {
  const auto plan = strata::gfx1101::ext_wave5::plan_fused_norm_or_swiglu_w32(
      static_cast<uint32_t>(H > 0 ? H : 1));
  hipLaunchKernelGGL(rmsnorm_kernel, dim3(1), dim3(plan.threads_per_wg), 0, stream,
                     d_in, d_w, d_out, H, eps);
}

void launch_post_norm_add_residual(
    float* d_res, const float* d_in, const float* d_w, int H, float eps, hipStream_t stream) {
  hipLaunchKernelGGL(post_norm_add_residual_kernel, dim3(1), dim3(256), 0, stream,
                     d_res, d_in, d_w, H, eps);
}

void launch_gemv_iq3xxs(
    const uint8_t* d_w_iq3xxs, const float* d_x, float* d_y, int N, int K, hipStream_t stream) {
  const int blocks = (N + 7) / 8;
  hipLaunchKernelGGL(gemv_iq3xxs_kernel, dim3(blocks), dim3(128), 0, stream, d_w_iq3xxs, d_x, d_y, N, K);
}

void launch_gemv_iq3xxs_fused_gate_up_silu(
    const uint8_t* d_w_gate_iq3xxs, const uint8_t* d_w_up_iq3xxs,
    const float* d_x, float* d_out, int N, int K, hipStream_t stream) {
  const int blocks = (N + 3) / 4;
  hipLaunchKernelGGL(gemv_iq3xxs_fused_gate_up_silu_kernel, dim3(blocks), dim3(128), 0, stream,
                     d_w_gate_iq3xxs, d_w_up_iq3xxs, d_x, d_out, N, K);
}

void launch_gemv_q8_0(
    const uint8_t* d_w_q8_0, const float* d_x, float* d_y, int N, int K, hipStream_t stream) {
  hipLaunchKernelGGL(gemv_q8_0_kernel, dim3(N), dim3(128), 0, stream, d_w_q8_0, d_x, d_y, N, K);
}

void launch_qknorm_rope_kvstore(
    float* d_q, float* d_k, const float* d_v, const float* d_q_norm, const float* d_k_norm,
    uint16_t* d_k_cache, uint16_t* d_v_cache, int pos, int kv_slot, int apply_rope,
    float rope_theta, float eps, hipStream_t stream) {
  const float neg_log2_theta_div64 = (apply_rope && rope_theta > 0.0f) ? (-log2f(rope_theta) * (1.0f / 64.0f)) : 0.0f;
  hipLaunchKernelGGL(qknorm_rope_kvstore_kernel, dim3(34), dim3(64), 0, stream,
                     d_q, d_k, d_v, d_q_norm, d_k_norm, d_k_cache, d_v_cache,
                     pos, kv_slot, apply_rope, neg_log2_theta_div64, eps);
}

void launch_gqa16_attn_gated(
    const float* d_q, const float* d_gate, const uint16_t* d_k_cache, const uint16_t* d_v_cache,
    float* d_out, int pos, int is_swa, int swa_window, int swa_cap, hipStream_t stream) {
  hipLaunchKernelGGL(gqa16_attn_gated_kernel, dim3(32), dim3(128), 0, stream,
                     d_q, d_gate, d_k_cache, d_v_cache, d_out, pos, is_swa, swa_window, swa_cap);
}

void launch_lmhead_q4k_softcap(
    const uint8_t* d_w_q4k, const float* d_x, float* d_logits, int V, int K,
    float output_mult, float softcap, hipStream_t stream) {
  if (V <= 0 || K <= 0 || d_w_q4k == nullptr || d_x == nullptr || d_logits == nullptr) return;
  const int blocks = (V + 7) / 8;
  hipLaunchKernelGGL(lmhead_q4k_softcap_kernel, dim3(blocks), dim3(128), 0, stream,
                     d_w_q4k, d_x, d_logits, V, K, output_mult, softcap);
}

void launch_argmax_f32(
    const float* d_logits, int V, int32_t* d_out_id, float* d_out_val, hipStream_t stream) {
  hipLaunchKernelGGL(argmax_f32_kernel, dim3(1), dim3(256), 0, stream, d_logits, V, d_out_id, d_out_val);
}

void launch_lora_add_f32(
    const float* d_a, const float* d_b, const float* d_x, float* d_tmp, float* d_y,
    int in_dim, int out_dim, int rank, float scale, hipStream_t stream) {
  if (in_dim <= 0 || out_dim <= 0 || rank <= 0 ||
      d_a == nullptr || d_b == nullptr || d_x == nullptr || d_tmp == nullptr || d_y == nullptr) {
    return;
  }
  hipLaunchKernelGGL(lora_stage1_f32_kernel, dim3(rank), dim3(256), 0, stream, d_a, d_x, d_tmp, in_dim, rank);
  const int blocks = (out_dim + 255) / 256;
  hipLaunchKernelGGL(lora_stage2_f32_kernel, dim3(blocks), dim3(256), 0, stream, d_b, d_tmp, d_y, out_dim, rank, scale);
}

void launch_lora_add_f16(
    const uint16_t* d_a, const uint16_t* d_b, const float* d_x, float* d_tmp, float* d_y,
    int in_dim, int out_dim, int rank, float scale, hipStream_t stream) {
  if (in_dim <= 0 || out_dim <= 0 || rank <= 0 ||
      d_a == nullptr || d_b == nullptr || d_x == nullptr || d_tmp == nullptr || d_y == nullptr) {
    return;
  }
  hipLaunchKernelGGL(lora_stage1_f16_kernel, dim3(rank), dim3(256), 0, stream, d_a, d_x, d_tmp, in_dim, rank);
  const int blocks = (out_dim + 255) / 256;
  hipLaunchKernelGGL(lora_stage2_f16_kernel, dim3(blocks), dim3(256), 0, stream, d_b, d_tmp, d_y, out_dim, rank, scale);
}

void launch_silu_mul_inplace(
    const float* d_gate, const float* d_up, float* d_out, int N, hipStream_t stream) {
  if (N <= 0) return;
  const uint32_t wg = strata::gfx1101::ext_wave5::plan_fused_norm_or_swiglu_w32(
                          static_cast<uint32_t>(N)).threads_per_wg;
  const uint32_t blocks = (static_cast<uint32_t>(N) + wg - 1u) / wg;
  hipLaunchKernelGGL(silu_mul_kernel, dim3(blocks), dim3(wg), 0, stream, d_gate, d_up, d_out, N);
}

// ============================================================================
// Wave 1 Optimized Kernels: Q8_1 + RDNA3 sudot4 + LDS x_q8_1 + ntload
// ============================================================================
namespace {

struct alignas(4) block_q8_1_e2e {
  uint16_t d_bits;   // fp16 scale = amax / 127
  uint16_t s_bits;   // fp16 sum = d * sum(qs)
  int8_t qs[32];     // clamped [-127, 127] so negation never overflows
};
static_assert(sizeof(block_q8_1_e2e) == 36, "block_q8_1_e2e must be 36 bytes");

// Wave s11p67: fast_ld_u16/u32_align{2,4} and rdna3_sudot4_{su,ss} imported from glimmer_device_common.cuh.

// Quantize 32 elements (1 per lane of a Wave32) into a block_q8_1_e2e
__device__ __forceinline__ void wave32_quantize_q8_1_store(
    float val, int lane, block_q8_1_e2e* dst) {
  const float safe_val = isfinite(val) ? val : 0.0f;
  const float amax = wave32_max(fabsf(safe_val));
  const float d_raw = (isfinite(amax) && amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
  const float d = fminf(d_raw, 65504.0f);
  const float inv_d = (d > 0.0f) ? (1.0f / d) : 0.0f;
  int q = __float2int_rn(safe_val * inv_d);
  q = max(-127, min(127, q));
  dst->qs[lane] = static_cast<int8_t>(q);
  const float qsum = wave32_sum(static_cast<float>(q));
  if (lane == 0) {
    const uint16_t d_bits = f32_to_f16_bits(d);
    dst->d_bits = d_bits;
    dst->s_bits = f32_to_f16_bits(f16_bits_to_f32(d_bits) * qsum);
  }
}

__global__ __launch_bounds__(256)
void quantize_f32_to_q8_1_kernel(
    const float* __restrict__ in,
    block_q8_1_e2e* __restrict__ out,
    int K) {
  const int warp_global = static_cast<int>(blockIdx.x) * 8 + (static_cast<int>(threadIdx.x) >> 5);
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int base = warp_global * 32;
  if (base >= K) return;
  const float val = (base + lane < K) ? in[base + lane] : 0.0f;
  wave32_quantize_q8_1_store(val, lane, out + warp_global);
}

__global__ __launch_bounds__(256)
void rmsnorm_q8_1_kernel(
    const float* __restrict__ in,
    const float* __restrict__ w,
    float* __restrict__ out_f32,
    block_q8_1_e2e* __restrict__ out_q8,
    int H,
    float eps) {
  __shared__ float s_sum[8];
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int H4 = H >> 2;
  const float4* in4 = reinterpret_cast<const float4*>(in);
  float ss = 0.0f;
  for (int i = tid; i < H4; i += 256) {
    const float4 v = in4[i];
    ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
  }
  ss = wave32_sum(ss);
  if (lane == 0) s_sum[warp] = ss;
  __syncthreads();

  float total = (lane < 8) ? s_sum[lane] : 0.0f;
  total = wave32_sum(total);
  if (H <= 0) return;
  const float rms_raw = total / static_cast<float>(H) + eps; const float inv_rms = isfinite(rms_raw) ? rsqrtf(fmaxf(rms_raw, 1.0e-12f)) : 0.0f;

  const int nblk = H >> 5;
  for (int b = warp; b < nblk; b += 8) {
    const int idx = b * 32 + lane;
    const float sc = (w != nullptr) ? w[idx] : 1.0f;
    const float v = in[idx] * inv_rms * sc;
    if (out_f32 != nullptr) out_f32[idx] = v;
    if (out_q8 != nullptr) wave32_quantize_q8_1_store(v, lane, out_q8 + b);
  }
}

__global__ __launch_bounds__(256)
void post_norm_res_next_norm_q8_1_kernel(
    float* __restrict__ res,
    const float* __restrict__ sub,
    const float* __restrict__ w_post,
    const float* __restrict__ w_next,
    float* __restrict__ norm_f32,
    block_q8_1_e2e* __restrict__ norm_q8,
    int H,
    float eps_post,
    float eps_next) {
  __shared__ float s_sum1[8];
  __shared__ float s_sum2[8];
  if (H <= 0 || H > 6656) return;
  __shared__ float4 s_res4[1664];  // 26,624 B <= 32 KiB (eliminates 2nd HBM read of res!)
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int H4 = H >> 2;
  const float4* sub4 = reinterpret_cast<const float4*>(sub);
  const float4* wp4 = reinterpret_cast<const float4*>(w_post);
  float4* res4 = reinterpret_cast<float4*>(res);

  // Pass 1: RMS of sub
  float ss1 = 0.0f;
  for (int i = tid; i < H4; i += 256) {
    const float4 v = sub4[i];
    ss1 += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
  }
  ss1 = wave32_sum(ss1);
  if (lane == 0) s_sum1[warp] = ss1;
  __syncthreads();
  float tot1 = (lane < 8) ? s_sum1[lane] : 0.0f;
  tot1 = wave32_sum(tot1);
  const float rms1_raw = tot1 / static_cast<float>(H) + eps_post;
  const float inv_rms1 = isfinite(rms1_raw) ? rsqrtf(fmaxf(rms1_raw, 1.0e-12f)) : 0.0f;

  // Pass 2: res += sub * inv_rms1 * w_post, cache in LDS s_res4, accumulate ss2
  float ss2 = 0.0f;
  for (int i = tid; i < H4; i += 256) {
    const float4 s = sub4[i];
    const float4 wp = wp4[i];
    float4 r = res4[i];
    r.x = fmaf(s.x * inv_rms1, wp.x, r.x);
    r.y = fmaf(s.y * inv_rms1, wp.y, r.y);
    r.z = fmaf(s.z * inv_rms1, wp.z, r.z);
    r.w = fmaf(s.w * inv_rms1, wp.w, r.w);
    res4[i] = r;
    s_res4[i] = r;
    ss2 += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
  }
  ss2 = wave32_sum(ss2);
  if (lane == 0) s_sum2[warp] = ss2;
  __syncthreads();
  float tot2 = (lane < 8) ? s_sum2[lane] : 0.0f;
  tot2 = wave32_sum(tot2);
  const float rms2_raw = tot2 / static_cast<float>(H) + eps_next;
  const float inv_rms2 = isfinite(rms2_raw) ? rsqrtf(fmaxf(rms2_raw, 1.0e-12f)) : 0.0f;

  // Pass 3: Read res from LDS (0 HBM read!), write optional F32 + Q8_1
  const float* s_res = reinterpret_cast<const float*>(s_res4);
  const int nblk = H >> 5;
  for (int b = warp; b < nblk; b += 8) {
    const int idx = b * 32 + lane;
    const float v = s_res[idx] * inv_rms2 * w_next[idx];
    if (norm_f32 != nullptr) norm_f32[idx] = v;
    if (norm_q8 != nullptr) wave32_quantize_q8_1_store(v, lane, norm_q8 + b);
  }
}

// Wave s11p67: swar_sign_negate_i8x4 imported from glimmer_device_common.cuh.

// Wave 4: 1 lane processes 1 full 32-elem sub-group (ib32) of 1 block_iq3_xxs!
// -> 1 Wave32 processes 4 blocks (1,024 weights = 392 B) per iteration!
// -> ZERO ksigns_iq2xs LDS lookup (1-op __popc parity)!
// -> 3-op SWAR sign negate + RDNA3 sudot4_ss (8x sudot4 per 32 weights)!
__device__ __forceinline__ float iq3xxs_w4_sub32_lane(
    const uint8_t* __restrict__ blk,
    const int32_t x_qs[8],
    float xd,
    const uint32_t* __restrict__ s_grid,
    int ib32) {
  const float d = f16_bits_to_f32(fast_ld_u16(blk));
  const uint32_t aux32 = fast_ld_u32_align2(blk + 66 + ib32 * 4);
  const float db = d * (0.5f + static_cast<float>(aux32 >> 28U)) * 0.5f;

  // Load 8 grid indices (4x uint16 aligned loads)
  const uint8_t* qp = blk + 2 + ib32 * 8;
  const uint16_t q01 = fast_ld_u16(qp + 0);
  const uint16_t q23 = fast_ld_u16(qp + 2);
  const uint16_t q45 = fast_ld_u16(qp + 4);
  const uint16_t q67 = fast_ld_u16(qp + 6);
  const uint16_t qpairs[4] = {q01, q23, q45, q67};

  int32_t sumi = 0;
#pragma unroll
  for (int l = 0; l < 4; ++l) {
    const uint32_t v7 = (aux32 >> (7U * l)) & 0x7FU;
    const uint32_t s8 = v7 | ((static_cast<uint32_t>(__popc(v7)) & 1U) << 7U);
    const uint32_t g0 = s_grid[qpairs[l] & 0xFFU];
    const uint32_t g1 = s_grid[qpairs[l] >> 8U];
    const int32_t sg0 = swar_sign_negate_i8x4(g0, s8 & 0x0FU);
    const int32_t sg1 = swar_sign_negate_i8x4(g1, s8 >> 4U);
    sumi = rdna3_sudot4_ss(sg0, x_qs[2 * l + 0], sumi);
    sumi = rdna3_sudot4_ss(sg1, x_qs[2 * l + 1], sumi);
  }
  return (db * xd) * static_cast<float>(sumi);
}

__global__ __launch_bounds__(128)
void gemv_iq3xxs_q8_1_kernel(
    const uint8_t* __restrict__ w,
    const block_q8_1_e2e* __restrict__ xq8,
    float* __restrict__ y,
    int N,
    int K) {
  __shared__ uint32_t s_grid[256];
  const int tid = static_cast<int>(threadIdx.x);
  s_grid[tid] = iq3xxs_grid[tid];
  s_grid[tid + 128] = iq3xxs_grid[tid + 128];
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row0 = (static_cast<int>(blockIdx.x) * 4 + warp) * 2;
  if (row0 >= N) return;
  const int row1 = row0 + 1;
  const bool has1 = (row1 < N);

  const int kb_off = lane >> 3;  // 0..3 (4 blocks per warp!)
  const int ib32 = lane & 7;     // 0..7 (sub-group within block)
  const int nb = K >> 8;
  const size_t row_bytes = static_cast<size_t>(nb) * 98ULL;
  const uint8_t* w0 = w + static_cast<size_t>(row0) * row_bytes;
  const uint8_t* w1 = has1 ? (w0 + row_bytes) : w0;

  float sum0 = 0.0f;
  float sum1 = 0.0f;
  for (int b = kb_off; b < nb; b += 4) {
    const block_q8_1_e2e& xb = xq8[b * 8 + ib32];
    const float xd = f16_bits_to_f32(xb.d_bits);
    int32_t x_qs[8];
    __builtin_memcpy(x_qs, xb.qs, 32);
    sum0 += iq3xxs_w4_sub32_lane(w0 + b * 98, x_qs, xd, s_grid, ib32);
    if (has1) {
      sum1 += iq3xxs_w4_sub32_lane(w1 + b * 98, x_qs, xd, s_grid, ib32);
    }
  }
  sum0 = wave32_sum(sum0);
  if (lane == 0) y[row0] = sum0;
  if (has1) {
    sum1 = wave32_sum(sum1);
    if (lane == 0) y[row1] = sum1;
  }
}

__global__ __launch_bounds__(128)
void gemv_iq3xxs_q8_1_fused_gate_up_silu_kernel(
    const uint8_t* __restrict__ w_gate,
    const uint8_t* __restrict__ w_up,
    const block_q8_1_e2e* __restrict__ xq8,
    float* __restrict__ out_f32,
    int N,
    int K) {
  __shared__ uint32_t s_grid[256];
  const int tid = static_cast<int>(threadIdx.x);
  s_grid[tid] = iq3xxs_grid[tid];
  s_grid[tid + 128] = iq3xxs_grid[tid + 128];
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row = static_cast<int>(blockIdx.x) * 4 + warp;
  if (row >= N) return;

  const int kb_off = lane >> 3;
  const int ib32 = lane & 7;
  const int nb = K >> 8;
  const size_t row_bytes = static_cast<size_t>(nb) * 98ULL;
  const uint8_t* wg_row = w_gate + static_cast<size_t>(row) * row_bytes;
  const uint8_t* wu_row = w_up + static_cast<size_t>(row) * row_bytes;

  float sg = 0.0f;
  float su = 0.0f;
  for (int b = kb_off; b < nb; b += 4) {
    const block_q8_1_e2e& xb = xq8[b * 8 + ib32];
    const float xd = f16_bits_to_f32(xb.d_bits);
    int32_t x_qs[8];
    __builtin_memcpy(x_qs, xb.qs, 32);
    sg += iq3xxs_w4_sub32_lane(wg_row + b * 98, x_qs, xd, s_grid, ib32);
    su += iq3xxs_w4_sub32_lane(wu_row + b * 98, x_qs, xd, s_grid, ib32);
  }
  sg = wave32_sum(sg);
  su = wave32_sum(su);
  if (lane == 0) {
    constexpr float kLog2E = 1.44269504088896340736f;
    const float silu_g = (sg < -88.0f) ? 0.0f : ((sg > 88.0f) ? sg : (sg / (1.0f + exp2f(-sg * kLog2E))));
    out_f32[row] = silu_g * su;
  }
}

// Fused K + V Q8_0 GEMV using Q8_1 input + RDNA3 sudot4_ss
// Grid: (2 * N_kv = 512), Block: (128 = 4 warps/row)
__global__ __launch_bounds__(128)
void gemv_q8_0_q8_1_fused_kv_kernel(
    const uint8_t* __restrict__ wk,
    const uint8_t* __restrict__ wv,
    const block_q8_1_e2e* __restrict__ xq8,
    float* __restrict__ out_k,
    float* __restrict__ out_v,
    int N_kv,
    int K) {
  const int bidx = static_cast<int>(blockIdx.x);
  const bool is_v = (bidx >= N_kv);
  const int row = is_v ? (bidx - N_kv) : bidx;
  const uint8_t* w = is_v ? wv : wk;
  float* out = is_v ? out_v : out_k;

  __shared__ float s_w[4];
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int nb = K >> 5;  // 208 blocks
  const uint8_t* w_row = w + static_cast<size_t>(row) * static_cast<size_t>(nb) * 34ULL;

  // Each lane processes 4 bytes (int32) at a time -> 8 lanes per 32-elem block = 4 blocks per warp!
  const int sub_blk = lane >> 3;   // 0..3
  const int q4_idx = lane & 7;     // 0..7 (4 bytes each)

  float acc = 0.0f;
  for (int b0 = warp * 4; b0 < nb; b0 += 16) {
    const int b = b0 + sub_blk;
    if (b < nb) {
      const uint8_t* blk = w_row + b * 34;
      const float wd = f16_bits_to_f32(fast_ld_u16(blk));
      const int32_t w4 = static_cast<int32_t>(fast_ld_u32_align2(blk + 2 + q4_idx * 4));
      const block_q8_1_e2e& xb = xq8[b];
      const float xd = f16_bits_to_f32(xb.d_bits);
      int32_t x4;
      __builtin_memcpy(&x4, xb.qs + q4_idx * 4, 4);
      const int32_t idot = rdna3_sudot4_ss(w4, x4, 0);
      acc += (wd * xd) * static_cast<float>(idot);
    }
  }
  acc = wave32_sum(acc);
  if (lane == 0) s_w[warp] = acc;
  __syncthreads();
  if (tid == 0) {
    out[row] = s_w[0] + s_w[1] + s_w[2] + s_w[3];
  }
}

// Wave 5 Fast LM Head Q4_K: 4-block/warp × 2-row/warp + sudot4_su (Lean 4 Thm 71)
// 1 lane = 1 full 32-elem sub-block; 1 warp = 4 super-blocks (1,024 weights = 576 B)/iter!
__device__ __forceinline__ float q4k_w5_sub32_lane(
    const uint8_t* __restrict__ blk,
    const int32_t x_qs[8],
    float xd,
    float xs,
    int sb) {
  const float d = f16_bits_to_f32(fast_ld_u16(blk));
  const float dmin = f16_bits_to_f32(fast_ld_u16(blk + 2));
  uint8_t sc_u8, m_u8;
  get_scale_min_k4_dev(sb, blk + 4, sc_u8, m_u8);
  const int j64 = sb >> 1;
  const int is_hi = sb & 1;
  const uint8_t* qp = blk + 16 + j64 * 32;

  int32_t sumi = 0;
  if ((reinterpret_cast<uintptr_t>(qp) & 15U) == 0U) {
    const uint4 v0 = *reinterpret_cast<const uint4*>(qp);
    const uint4 v1 = *reinterpret_cast<const uint4*>(qp + 16);
    const uint32_t qw[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
    for (int q = 0; q < 8; ++q) {
      const uint32_t w4 = is_hi ? ((qw[q] >> 4U) & 0x0F0F0F0FU) : (qw[q] & 0x0F0F0F0FU);
      sumi = rdna3_sudot4_su(x_qs[q], w4, sumi);
    }
  } else {
#pragma unroll
    for (int q = 0; q < 8; ++q) {
      uint32_t q4 = 0U;
      __builtin_memcpy(&q4, qp + q * 4, sizeof(uint32_t));
      const uint32_t w4 = is_hi ? ((q4 >> 4U) & 0x0F0F0F0FU) : (q4 & 0x0F0F0F0FU);
      sumi = rdna3_sudot4_su(x_qs[q], w4, sumi);
    }
  }
  return d * static_cast<float>(sc_u8) * xd * static_cast<float>(sumi) -
         dmin * static_cast<float>(m_u8) * xs;
}

__global__ __launch_bounds__(128)
void lmhead_q4k_q8_1_softcap_kernel(
    const uint8_t* __restrict__ w_q4k,
    const block_q8_1_e2e* __restrict__ xq8,
    float* __restrict__ logits,
    int V,
    int K,
    float output_mult,
    float softcap) {
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row0 = (static_cast<int>(blockIdx.x) * 4 + warp) * 2;
  if (row0 >= V) return;
  const int row1 = row0 + 1;
  const bool has1 = (row1 < V);

  const int kb_off = lane >> 3;  // 0..3 (4 super-blocks per warp!)
  const int sb = lane & 7;       // 0..7 (8 sub-blocks of 32 elems)
  const int nb = K >> 8;         // 26 super-blocks
  const size_t row_bytes = static_cast<size_t>(nb) * 144ULL;
  const uint8_t* w0 = w_q4k + static_cast<size_t>(row0) * row_bytes;
  const uint8_t* w1 = has1 ? (w0 + row_bytes) : w0;

  float sum0 = 0.0f;
  float sum1 = 0.0f;
  for (int b = kb_off; b < nb; b += 4) {
    const block_q8_1_e2e& xb = xq8[b * 8 + sb];
    const float xd = f16_bits_to_f32(xb.d_bits);
    const float xs = f16_bits_to_f32(xb.s_bits);
    int32_t x_qs[8];
    __builtin_memcpy(x_qs, xb.qs, 32);
    sum0 += q4k_w5_sub32_lane(w0 + b * 144, x_qs, xd, xs, sb);
    if (has1) {
      sum1 += q4k_w5_sub32_lane(w1 + b * 144, x_qs, xd, xs, sb);
    }
  }

  auto fast_softcap = [](float sc, float cap) __device__ -> float {
    if (cap <= 0.0f) return sc;
    const float u = sc / cap;
    if (u >= 10.0f) return cap;
    if (u <= -10.0f) return -cap;
    const float e = strata::gfx1101::math::exp2_f32(-2.0f * u * 1.4426950408889634f);
    return cap * (2.0f / (1.0f + e) - 1.0f);
  };
  sum0 = wave32_sum(sum0);
  if (lane == 0) {
    const float sc_raw = sum0 * output_mult;
    const float sc = isfinite(sc_raw) ? sc_raw : 0.0f;
    logits[row0] = fast_softcap(sc, softcap);
  }
  if (has1) {
    sum1 = wave32_sum(sum1);
    if (lane == 0) {
      const float sc_raw = sum1 * output_mult;
      const float sc = isfinite(sc_raw) ? sc_raw : 0.0f;
      logits[row1] = fast_softcap(sc, softcap);
    }
  }
}

}  // namespace

void launch_quantize_f32_to_q8_1(
    const float* d_in, uint8_t* d_out_q8_1, int K, hipStream_t stream) {
  if (K <= 0 || !d_in || !d_out_q8_1) return;
  const int nwarps = (K + 31) / 32;
  const int blocks = (nwarps + 7) / 8;
  hipLaunchKernelGGL(quantize_f32_to_q8_1_kernel, dim3(blocks), dim3(256), 0, stream,
                     d_in, reinterpret_cast<block_q8_1_e2e*>(d_out_q8_1), K);
}

void launch_rmsnorm_q8_1(
    const float* d_in, const float* d_w, float* d_out_f32, uint8_t* d_out_q8_1,
    int H, float eps, hipStream_t stream) {
  if (!d_in || !d_w || (!d_out_f32 && !d_out_q8_1) || H <= 0) return;
  hipLaunchKernelGGL(rmsnorm_q8_1_kernel, dim3(1), dim3(256), 0, stream,
                     d_in, d_w, d_out_f32, reinterpret_cast<block_q8_1_e2e*>(d_out_q8_1), H, eps);
}

void launch_post_norm_res_next_norm_q8_1(
    float* d_res, const float* d_sub, const float* d_w_post, const float* d_w_next,
    float* d_norm_f32, uint8_t* d_norm_q8_1, int H, float eps_post, float eps_next, hipStream_t stream) {
  if (!d_res || !d_sub || !d_w_post || !d_w_next || H <= 0) return;
  hipLaunchKernelGGL(post_norm_res_next_norm_q8_1_kernel, dim3(1), dim3(256), 0, stream,
                     d_res, d_sub, d_w_post, d_w_next, d_norm_f32,
                     reinterpret_cast<block_q8_1_e2e*>(d_norm_q8_1), H, eps_post, eps_next);
}

void launch_gemv_iq3xxs_q8_1(
    const uint8_t* d_w_iq3xxs, const uint8_t* d_xq8_1, float* d_y, int N, int K, hipStream_t stream) {
  if (N <= 0 || K <= 0 || d_w_iq3xxs == nullptr || d_xq8_1 == nullptr || d_y == nullptr) return;
  const int blocks = (N + 7) / 8;
  hipLaunchKernelGGL(gemv_iq3xxs_q8_1_kernel, dim3(blocks), dim3(128), 0, stream,
                     d_w_iq3xxs, reinterpret_cast<const block_q8_1_e2e*>(d_xq8_1), d_y, N, K);
}

void launch_gemv_iq3xxs_q8_1_fused_gate_up_silu(
    const uint8_t* d_w_gate_iq3xxs, const uint8_t* d_w_up_iq3xxs,
    const uint8_t* d_xq8_1, float* d_out_f32, uint8_t* d_out_q8_1, int N, int K, hipStream_t stream) {
  if (N <= 0 || K <= 0 || d_w_gate_iq3xxs == nullptr || d_w_up_iq3xxs == nullptr ||
      d_xq8_1 == nullptr || d_out_f32 == nullptr) {
    return;
  }
  const int blocks = (N + 3) / 4;
  hipLaunchKernelGGL(gemv_iq3xxs_q8_1_fused_gate_up_silu_kernel, dim3(blocks), dim3(128), 0, stream,
                     d_w_gate_iq3xxs, d_w_up_iq3xxs, reinterpret_cast<const block_q8_1_e2e*>(d_xq8_1),
                     d_out_f32, N, K);
  if (d_out_q8_1 != nullptr) {
    launch_quantize_f32_to_q8_1(d_out_f32, d_out_q8_1, N, stream);
  }
}

void launch_gemv_q8_0_q8_1_fused_kv(
    const uint8_t* d_wk_q8_0, const uint8_t* d_wv_q8_0, const uint8_t* d_xq8_1,
    float* d_k, float* d_v, int N_kv, int K, hipStream_t stream) {
  if (N_kv <= 0 || K <= 0 || d_wk_q8_0 == nullptr || d_wv_q8_0 == nullptr ||
      d_xq8_1 == nullptr || d_k == nullptr || d_v == nullptr) {
    return;
  }
  hipLaunchKernelGGL(gemv_q8_0_q8_1_fused_kv_kernel, dim3(N_kv * 2), dim3(128), 0, stream,
                     d_wk_q8_0, d_wv_q8_0, reinterpret_cast<const block_q8_1_e2e*>(d_xq8_1),
                     d_k, d_v, N_kv, K);
}

// Wave 2 Fused Post-Norm + Residual + Next Pre-Norm (F32, LDS-cached res[6656])
__global__ __launch_bounds__(256)
void post_norm_res_next_norm_f32_kernel(
    float* __restrict__ res,
    const float* __restrict__ sub,
    const float* __restrict__ w_post,
    const float* __restrict__ w_next,
    float* __restrict__ norm_out,
    int H,
    float eps_post,
    float eps_next) {
  __shared__ float s_sum1[8];
  __shared__ float s_sum2[8];
  if (H <= 0 || H > 6656) return;
  __shared__ float4 s_res4[1664];  // 6656 * 4 = 26,624 B <= 32 KiB
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int H4 = H >> 2;
  const float4* sub4 = reinterpret_cast<const float4*>(sub);
  const float4* wp4 = reinterpret_cast<const float4*>(w_post);
  const float4* wn4 = reinterpret_cast<const float4*>(w_next);
  float4* res4 = reinterpret_cast<float4*>(res);
  float4* out4 = reinterpret_cast<float4*>(norm_out);

  float ss1 = 0.0f;
  for (int i = tid; i < H4; i += 256) {
    const float4 v = sub4[i];
    ss1 += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
  }
  ss1 = wave32_sum(ss1);
  if (lane == 0) s_sum1[warp] = ss1;
  __syncthreads();
  float tot1 = (lane < 8) ? s_sum1[lane] : 0.0f;
  tot1 = wave32_sum(tot1);
  const float rms1_raw = tot1 / static_cast<float>(H) + eps_post;
  const float inv_rms1 = isfinite(rms1_raw) ? rsqrtf(fmaxf(rms1_raw, 1.0e-12f)) : 0.0f;

  float ss2 = 0.0f;
  for (int i = tid; i < H4; i += 256) {
    const float4 s = sub4[i];
    const float4 wp = wp4[i];
    float4 r = res4[i];
    r.x = fmaf(s.x * inv_rms1, wp.x, r.x);
    r.y = fmaf(s.y * inv_rms1, wp.y, r.y);
    r.z = fmaf(s.z * inv_rms1, wp.z, r.z);
    r.w = fmaf(s.w * inv_rms1, wp.w, r.w);
    res4[i] = r;
    s_res4[i] = r;
    ss2 += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
  }
  ss2 = wave32_sum(ss2);
  if (lane == 0) s_sum2[warp] = ss2;
  __syncthreads();
  float tot2 = (lane < 8) ? s_sum2[lane] : 0.0f;
  tot2 = wave32_sum(tot2);
  const float rms2_raw = tot2 / static_cast<float>(H) + eps_next;
  const float inv_rms2 = isfinite(rms2_raw) ? rsqrtf(fmaxf(rms2_raw, 1.0e-12f)) : 0.0f;

  for (int i = tid; i < H4; i += 256) {
    const float4 r = s_res4[i];
    const float4 wn = wn4[i];
    float4 o;
    o.x = r.x * inv_rms2 * wn.x;
    o.y = r.y * inv_rms2 * wn.y;
    o.z = r.z * inv_rms2 * wn.z;
    o.w = r.w * inv_rms2 * wn.w;
    out4[i] = o;
  }
}

// Wave 2 Fused K + V Q8_0 GEMV (FP32 exact, 512 blocks × 128 threads)
__global__ __launch_bounds__(128)
void gemv_q8_0_fused_kv_f32_kernel(
    const uint8_t* __restrict__ wk,
    const uint8_t* __restrict__ wv,
    const float* __restrict__ x,
    float* __restrict__ out_k,
    float* __restrict__ out_v,
    int N_kv,
    int K) {
  const int bidx = static_cast<int>(blockIdx.x);
  const bool is_v = (bidx >= N_kv);
  const int row = is_v ? (bidx - N_kv) : bidx;
  const uint8_t* w = is_v ? wv : wk;
  float* out = is_v ? out_v : out_k;

  __shared__ float s_w[4];
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int nb = K >> 5;
  const uint8_t* w_row = w + static_cast<size_t>(row) * static_cast<size_t>(nb) * 34ULL;

  float acc = 0.0f;
  for (int b = warp; b < nb; b += 4) {
    const uint8_t* blk = w_row + b * 34;
    const float d = f16_bits_to_f32(*reinterpret_cast<const uint16_t*>(blk));
    const int8_t q = static_cast<int8_t>(blk[2 + lane]);
    acc = fmaf(d * static_cast<float>(q), x[b * 32 + lane], acc);
  }
  acc = wave32_sum(acc);
  if (lane == 0) s_w[warp] = acc;
  __syncthreads();
  if (tid == 0) out[row] = s_w[0] + s_w[1] + s_w[2] + s_w[3];
}

void launch_post_norm_res_next_norm_f32(
    float* d_res, const float* d_sub, const float* d_w_post, const float* d_w_next,
    float* d_norm_out, int H, float eps_post, float eps_next, hipStream_t stream) {
  if (!d_res || !d_sub || !d_w_post || !d_w_next || !d_norm_out || H <= 0 || H > 6656) return;
  hipLaunchKernelGGL(post_norm_res_next_norm_f32_kernel, dim3(1), dim3(256), 0, stream,
                     d_res, d_sub, d_w_post, d_w_next, d_norm_out, H, eps_post, eps_next);
}

void launch_gemv_q8_0_fused_kv_f32(
    const uint8_t* d_wk_q8_0, const uint8_t* d_wv_q8_0, const float* d_x,
    float* d_k, float* d_v, int N_kv, int K, hipStream_t stream) {
  if (!d_wk_q8_0 || !d_wv_q8_0 || !d_x || !d_k || !d_v || N_kv <= 0 || K <= 0) return;
  hipLaunchKernelGGL(gemv_q8_0_fused_kv_f32_kernel, dim3(N_kv * 2), dim3(128), 0, stream,
                     d_wk_q8_0, d_wv_q8_0, d_x, d_k, d_v, N_kv, K);
}

void launch_lmhead_q4k_q8_1_softcap(
    const uint8_t* d_w_q4k, const uint8_t* d_xq8_1, float* d_logits, int V, int K,
    float output_mult, float softcap, hipStream_t stream) {
  if (!d_w_q4k || !d_xq8_1 || !d_logits || V <= 0 || K <= 0) return;
  const int blocks = (V + 7) / 8;
  hipLaunchKernelGGL(lmhead_q4k_q8_1_softcap_kernel, dim3(blocks), dim3(128), 0, stream,
                     d_w_q4k, reinterpret_cast<const block_q8_1_e2e*>(d_xq8_1),
                     d_logits, V, K, output_mult, softcap);
}

// ============================================================================
// Wave 3: RDNA3 fdot2 + 4 KiB FP16-LUT + Branchless XOR-Sign IQ3_XXS GEMV
// 60+ VALU ops/block -> 8 VALU ops/block (4x v_xor_b32 + 4x v_dot2_f32_f16)!
// ============================================================================
namespace {

// Wave s11p68: delegate rdna3_fdot2_u32 to glimmer_device_common.cuh.
using strata::glimmer::hip_common::rdna3_fdot2_u32;

__device__ __forceinline__ uint32_t pack_f16x2_from_f32(float a, float b) {
  const uint32_t lo = static_cast<uint32_t>(f32_to_f16_bits(a));
  const uint32_t hi = static_cast<uint32_t>(f32_to_f16_bits(b));
  return lo | (hi << 16U);
}

__global__ __launch_bounds__(256)
void f32_to_f16_kernel(const float* __restrict__ in, uint16_t* __restrict__ out, int N) {
  const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (i * 2 + 1 < N) {
    const float2 v = reinterpret_cast<const float2*>(in)[i];
    reinterpret_cast<uint32_t*>(out)[i] = pack_f16x2_from_f32(v.x, v.y);
  } else if (i * 2 < N) {
    out[i * 2] = f32_to_f16_bits(in[i * 2]);
  }
}

__global__ __launch_bounds__(256)
void post_norm_res_next_norm_f16_kernel(
    float* __restrict__ res,
    const float* __restrict__ sub,
    const float* __restrict__ w_post,
    const float* __restrict__ w_next,
    float* __restrict__ norm_f32,
    uint16_t* __restrict__ norm_f16,
    int H,
    float eps_post,
    float eps_next) {
  __shared__ float s_sum1[8];
  __shared__ float s_sum2[8];
  if (H <= 0 || H > 6656) return;
  __shared__ float4 s_res4[1664];  // 26,624 B <= 32 KiB
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int H4 = H >> 2;
  const float4* sub4 = reinterpret_cast<const float4*>(sub);
  const float4* wp4 = reinterpret_cast<const float4*>(w_post);
  const float4* wn4 = reinterpret_cast<const float4*>(w_next);
  float4* res4 = reinterpret_cast<float4*>(res);
  float4* out4 = reinterpret_cast<float4*>(norm_f32);
  uint2* out16_4 = reinterpret_cast<uint2*>(norm_f16);

  float ss1 = 0.0f;
  for (int i = tid; i < H4; i += 256) {
    const float4 v = sub4[i];
    ss1 += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
  }
  ss1 = wave32_sum(ss1);
  if (lane == 0) s_sum1[warp] = ss1;
  __syncthreads();
  float tot1 = (lane < 8) ? s_sum1[lane] : 0.0f;
  tot1 = wave32_sum(tot1);
  const float rms1_raw = tot1 / static_cast<float>(H) + eps_post;
  const float inv_rms1 = isfinite(rms1_raw) ? rsqrtf(fmaxf(rms1_raw, 1.0e-12f)) : 0.0f;

  float ss2 = 0.0f;
  for (int i = tid; i < H4; i += 256) {
    const float4 s = sub4[i];
    const float4 wp = wp4[i];
    float4 r = res4[i];
    r.x = fmaf(s.x * inv_rms1, wp.x, r.x);
    r.y = fmaf(s.y * inv_rms1, wp.y, r.y);
    r.z = fmaf(s.z * inv_rms1, wp.z, r.z);
    r.w = fmaf(s.w * inv_rms1, wp.w, r.w);
    res4[i] = r;
    s_res4[i] = r;
    ss2 += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
  }
  ss2 = wave32_sum(ss2);
  if (lane == 0) s_sum2[warp] = ss2;
  __syncthreads();
  float tot2 = (lane < 8) ? s_sum2[lane] : 0.0f;
  tot2 = wave32_sum(tot2);
  const float rms2_raw = tot2 / static_cast<float>(H) + eps_next;
  const float inv_rms2 = isfinite(rms2_raw) ? rsqrtf(fmaxf(rms2_raw, 1.0e-12f)) : 0.0f;

  for (int i = tid; i < H4; i += 256) {
    const float4 r = s_res4[i];
    const float4 wn = wn4[i];
    float4 o;
    o.x = r.x * inv_rms2 * wn.x;
    o.y = r.y * inv_rms2 * wn.y;
    o.z = r.z * inv_rms2 * wn.z;
    o.w = r.w * inv_rms2 * wn.w;
    if (out4 != nullptr) out4[i] = o;
    if (out16_4 != nullptr) {
      uint2 h4;
      h4.x = pack_f16x2_from_f32(o.x, o.y);
      h4.y = pack_f16x2_from_f32(o.z, o.w);
      out16_4[i] = h4;
    }
  }
}

__device__ __forceinline__ void init_iq3xxs_fdot2_luts(
    int tid, uint2 s_grid_h2[256], uint4 s_sign_h2[128]) {
  // Expand 256 grid entries (2 per thread for 128 threads) into half2 pairs
  for (int k = 0; k < 2; ++k) {
    const int idx = tid + k * 128;
    const uint32_t g = iq3xxs_grid[idx];
    uint2 h2;
    h2.x = pack_f16x2_from_f32(static_cast<float>(g & 0xFFU),
                               static_cast<float>((g >> 8U) & 0xFFU));
    h2.y = pack_f16x2_from_f32(static_cast<float>((g >> 16U) & 0xFFU),
                               static_cast<float>((g >> 24U) & 0xFFU));
    s_grid_h2[idx] = h2;
  }
  // Expand 128 sign bytes (1 per thread) into 4x half2 sign XOR masks
  const uint8_t sg = ksigns_iq2xs[tid];
  uint4 sm;
  sm.x = ((sg & 0x01U) ? 0x00008000U : 0U) | ((sg & 0x02U) ? 0x80000000U : 0U);
  sm.y = ((sg & 0x04U) ? 0x00008000U : 0U) | ((sg & 0x08U) ? 0x80000000U : 0U);
  sm.z = ((sg & 0x10U) ? 0x00008000U : 0U) | ((sg & 0x20U) ? 0x80000000U : 0U);
  sm.w = ((sg & 0x40U) ? 0x00008000U : 0U) | ((sg & 0x80U) ? 0x80000000U : 0U);
  s_sign_h2[tid] = sm;
}

__device__ __forceinline__ float iq3xxs_fdot2_block_lane(
    const uint8_t* __restrict__ blk,
    const uint4& xh,
    const uint2* __restrict__ s_grid_h2,
    const uint4* __restrict__ s_sign_h2,
    int ib32,
    int l) {
  const float d = f16_bits_to_f32(*reinterpret_cast<const uint16_t*>(blk));
  const uint16_t a_lo = *reinterpret_cast<const uint16_t*>(blk + 66 + ib32 * 4);
  const uint16_t a_hi = *reinterpret_cast<const uint16_t*>(blk + 68 + ib32 * 4);
  const uint32_t aux32 = static_cast<uint32_t>(a_lo) | (static_cast<uint32_t>(a_hi) << 16U);
  const float db = d * (0.5f + static_cast<float>(aux32 >> 28U)) * 0.5f;
  const uint4 sm = s_sign_h2[(aux32 >> (7U * l)) & 0x7FU];
  const uint16_t qpair = *reinterpret_cast<const uint16_t*>(blk + 2 + ib32 * 8 + 2 * l);
  const uint2 g0 = s_grid_h2[qpair & 0xFFU];
  const uint2 g1 = s_grid_h2[qpair >> 8U];

  float acc = 0.0f;
  acc = rdna3_fdot2_u32(g0.x ^ sm.x, xh.x, acc);
  acc = rdna3_fdot2_u32(g0.y ^ sm.y, xh.y, acc);
  acc = rdna3_fdot2_u32(g1.x ^ sm.z, xh.z, acc);
  acc = rdna3_fdot2_u32(g1.y ^ sm.w, xh.w, acc);
  return db * acc;
}

__global__ __launch_bounds__(128)
void gemv_iq3xxs_fdot2_kernel(
    const uint8_t* __restrict__ w,
    const uint16_t* __restrict__ x_f16,
    float* __restrict__ y,
    int N,
    int K) {
  __shared__ uint2 s_grid_h2[256];
  __shared__ uint4 s_sign_h2[128];

  const int tid = static_cast<int>(threadIdx.x);
  init_iq3xxs_fdot2_luts(tid, s_grid_h2, s_sign_h2);
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row0 = (static_cast<int>(blockIdx.x) * 4 + warp) * 2;
  if (row0 >= N) return;
  const int row1 = row0 + 1;
  const bool has1 = (row1 < N);

  const int ib32 = lane >> 2;
  const int l = lane & 3;
  const int nb = K >> 8;
  const size_t row_bytes = static_cast<size_t>(nb) * 98ULL;
  const uint8_t* w0 = w + static_cast<size_t>(row0) * row_bytes;
  const uint8_t* w1 = has1 ? (w0 + row_bytes) : w0;

  float sum0 = 0.0f;
  float sum1 = 0.0f;
#pragma unroll 2
  for (int b = 0; b < nb; ++b) {
    const uint4 xh = *reinterpret_cast<const uint4*>(x_f16 + b * 256 + ib32 * 32 + l * 8);
    sum0 += iq3xxs_fdot2_block_lane(w0 + b * 98, xh, s_grid_h2, s_sign_h2, ib32, l);
    if (has1) {
      sum1 += iq3xxs_fdot2_block_lane(w1 + b * 98, xh, s_grid_h2, s_sign_h2, ib32, l);
    }
  }
  sum0 = wave32_sum(sum0);
  if (lane == 0) y[row0] = sum0;
  if (has1) {
    sum1 = wave32_sum(sum1);
    if (lane == 0) y[row1] = sum1;
  }
}

__global__ __launch_bounds__(128)
void gemv_iq3xxs_fdot2_fused_gate_up_silu_kernel(
    const uint8_t* __restrict__ w_gate,
    const uint8_t* __restrict__ w_up,
    const uint16_t* __restrict__ x_f16,
    float* __restrict__ out_f32,
    uint16_t* __restrict__ out_f16,
    int N,
    int K) {
  __shared__ uint2 s_grid_h2[256];
  __shared__ uint4 s_sign_h2[128];

  const int tid = static_cast<int>(threadIdx.x);
  init_iq3xxs_fdot2_luts(tid, s_grid_h2, s_sign_h2);
  __syncthreads();

  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row = static_cast<int>(blockIdx.x) * 4 + warp;
  if (row >= N) return;

  const int ib32 = lane >> 2;
  const int l = lane & 3;
  const int nb = K >> 8;
  const size_t row_bytes = static_cast<size_t>(nb) * 98ULL;
  const uint8_t* wg_row = w_gate + static_cast<size_t>(row) * row_bytes;
  const uint8_t* wu_row = w_up + static_cast<size_t>(row) * row_bytes;

  float sg = 0.0f;
  float su = 0.0f;
#pragma unroll 2
  for (int b = 0; b < nb; ++b) {
    const uint4 xh = *reinterpret_cast<const uint4*>(x_f16 + b * 256 + ib32 * 32 + l * 8);
    sg += iq3xxs_fdot2_block_lane(wg_row + b * 98, xh, s_grid_h2, s_sign_h2, ib32, l);
    su += iq3xxs_fdot2_block_lane(wu_row + b * 98, xh, s_grid_h2, s_sign_h2, ib32, l);
  }
  sg = wave32_sum(sg);
  su = wave32_sum(su);
  if (lane == 0) {
    constexpr float kLog2E = 1.44269504088896340736f;
    const float silu_g = (sg < -88.0f) ? 0.0f : ((sg > 88.0f) ? sg : (sg / (1.0f + exp2f(-sg * kLog2E))));
    const float val = silu_g * su;
    if (out_f32 != nullptr) out_f32[row] = val;
    if (out_f16 != nullptr) out_f16[row] = f32_to_f16_bits(val);
  }
}

}  // namespace

void launch_f32_to_f16(const float* d_in, uint16_t* d_out, int N, hipStream_t stream) {
  if (!d_in || !d_out || N <= 0) return;
  const int pairs = (N + 1) / 2;
  const int blocks = (pairs + 255) / 256;
  hipLaunchKernelGGL(f32_to_f16_kernel, dim3(blocks), dim3(256), 0, stream, d_in, d_out, N);
}

void launch_post_norm_res_next_norm_f16(
    float* d_res, const float* d_sub, const float* d_w_post, const float* d_w_next,
    float* d_norm_f32, uint16_t* d_norm_f16, int H, float eps_post, float eps_next, hipStream_t stream) {
  if (!d_res || !d_sub || !d_w_post || !d_w_next || H <= 0 || H > 6656) return;
  hipLaunchKernelGGL(post_norm_res_next_norm_f16_kernel, dim3(1), dim3(256), 0, stream,
                     d_res, d_sub, d_w_post, d_w_next, d_norm_f32, d_norm_f16, H, eps_post, eps_next);
}

void launch_gemv_iq3xxs_fdot2(
    const uint8_t* d_w_iq3xxs, const uint16_t* d_x_f16, float* d_y, int N, int K, hipStream_t stream) {
  const int blocks = (N + 7) / 8;
  hipLaunchKernelGGL(gemv_iq3xxs_fdot2_kernel, dim3(blocks), dim3(128), 0, stream,
                     d_w_iq3xxs, d_x_f16, d_y, N, K);
}

void launch_gemv_iq3xxs_fdot2_fused_gate_up_silu(
    const uint8_t* d_w_gate_iq3xxs, const uint8_t* d_w_up_iq3xxs, const uint16_t* d_x_f16,
    float* d_out_f32, uint16_t* d_out_f16, int N, int K, hipStream_t stream) {
  const int blocks = (N + 3) / 4;
  hipLaunchKernelGGL(gemv_iq3xxs_fdot2_fused_gate_up_silu_kernel, dim3(blocks), dim3(128), 0, stream,
                     d_w_gate_iq3xxs, d_w_up_iq3xxs, d_x_f16, d_out_f32, d_out_f16, N, K);
}

// ============================================================================
// Wave 5: Indirect-State Kernels for Zero-Recapture HIP Graph Decode
// ============================================================================
namespace {

// Wave s11p62: Capture-safe indirect BF16 Token Embedding Lookup
__global__ __launch_bounds__(256)
void embd_bf16_indirect_kernel(
    const uint16_t* __restrict__ w_bf16,
    const StepStateDev* __restrict__ st,
    float* __restrict__ out,
    int H) {
  const int tid = static_cast<int>(threadIdx.x);
  if (w_bf16 == nullptr || st == nullptr || out == nullptr || H <= 0) return;
  const int32_t token_id = st->token_id;
  if (token_id < 0) {
    for (int i = tid; i < H; i += 256) out[i] = 0.0f;
    return;
  }
  const uint16_t* row = w_bf16 + static_cast<size_t>(token_id) * static_cast<size_t>(H);
  const bool aligned16 =
      ((H & 7) == 0) &&
      ((reinterpret_cast<uintptr_t>(row) & 15U) == 0U) &&
      ((reinterpret_cast<uintptr_t>(out) & 15U) == 0U);
  if (aligned16) {
    const int nvec = H >> 3;
    const uint4* row4 = reinterpret_cast<const uint4*>(row);
    float4* out4 = reinterpret_cast<float4*>(out);
    for (int i = tid; i < nvec; i += 256) {
      const uint4 v = row4[i];
      out4[i * 2 + 0] = make_float4(
          __uint_as_float((v.x & 0xFFFFU) << 16U),
          __uint_as_float(v.x & 0xFFFF0000U),
          __uint_as_float((v.y & 0xFFFFU) << 16U),
          __uint_as_float(v.y & 0xFFFF0000U));
      out4[i * 2 + 1] = make_float4(
          __uint_as_float((v.z & 0xFFFFU) << 16U),
          __uint_as_float(v.z & 0xFFFF0000U),
          __uint_as_float((v.w & 0xFFFFU) << 16U),
          __uint_as_float(v.w & 0xFFFF0000U));
    }
  } else {
    for (int i = tid; i < H; i += 256) {
      out[i] = __uint_as_float(static_cast<uint32_t>(row[i]) << 16U);
    }
  }
}

__global__ __launch_bounds__(256)
void embd_q6k_indirect_kernel(
    const uint8_t* __restrict__ w_q6k,
    const StepStateDev* __restrict__ st,
    float* __restrict__ out,
    int H) {
  if (w_q6k == nullptr || st == nullptr || out == nullptr || H <= 0 || ((H & 255) != 0)) return;
  embd_q6k_row_to_f32(w_q6k, st->token_id, out, H);
}

__global__ __launch_bounds__(256)
void embd_q8_0_indirect_kernel(
    const uint8_t* __restrict__ w_q8_0,
    const StepStateDev* __restrict__ st,
    float* __restrict__ out,
    int H) {
  if (w_q8_0 == nullptr || st == nullptr || out == nullptr || H <= 0) return;
  embd_q8_0_row_to_f32(w_q8_0, st->token_id, out, H);
}

__global__ __launch_bounds__(256)
void embd_q4k_indirect_kernel(
    const uint8_t* __restrict__ w_q4k,
    const StepStateDev* __restrict__ st,
    float* __restrict__ out,
    int H) {
  if (st == nullptr || w_q4k == nullptr || out == nullptr || H <= 0) return;
  const int32_t token_id = st->token_id;
  if (token_id < 0) {
    for (int i = static_cast<int>(threadIdx.x); i < H; i += static_cast<int>(blockDim.x)) out[i] = 0.0f;
    return;
  }
  const int nb = H / 256;
  const uint8_t* row = w_q4k + static_cast<size_t>(token_id) * static_cast<size_t>(nb) * 144ULL;
  const int tid = static_cast<int>(threadIdx.x);
  for (int b = 0; b < nb; ++b) {
    const uint8_t* blk = row + static_cast<size_t>(b) * 144ULL;
    const float d = f16_bits_to_f32(fast_ld_u16(blk));
    const float dmin = f16_bits_to_f32(fast_ld_u16(blk + 2));
    const uint8_t* sc = blk + 4;
    const uint8_t* qs = blk + 16;
    const int j64 = tid >> 6;
    const int rem64 = tid & 63;
    const int is_hi = rem64 >> 5;
    const int l32 = rem64 & 31;
    const int sb = j64 * 2 + is_hi;
    uint8_t sc_u8, m_u8;
    get_scale_min_k4_dev(sb, sc, sc_u8, m_u8);
    const uint8_t qbyte = qs[j64 * 32 + l32];
    const uint8_t qval = is_hi ? (qbyte >> 4U) : (qbyte & 0x0FU);
    out[b * 256 + tid] = d * static_cast<float>(sc_u8) * static_cast<float>(qval) -
                         dmin * static_cast<float>(m_u8);
  }
}

__global__ __launch_bounds__(256)
void lora_embd_f32_indirect_kernel(
    const float* __restrict__ lora_a,
    const float* __restrict__ lora_b,
    const StepStateDev* __restrict__ st,
    float scale,
    float* __restrict__ out,
    int H,
    int rank) {
  const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (i >= H || st == nullptr || lora_a == nullptr || lora_b == nullptr || out == nullptr || rank <= 0) return;
  const int32_t token_id = st->token_id;
  if (token_id < 0) return;
  float acc = 0.0f;
  for (int r = 0; r < rank; ++r) {
    acc += lora_a[static_cast<size_t>(token_id) * rank + r] *
           lora_b[static_cast<size_t>(i) * rank + r];
  }
  out[i] += scale * acc;
}

__global__ __launch_bounds__(64)
void qknorm_rope_kvstore_indirect_kernel(
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    uint16_t* __restrict__ k_cache,
    uint16_t* __restrict__ v_cache,
    const StepStateDev* __restrict__ st,
    int is_swa,
    int swa_cap,
    float neg_log2_theta_div64,
    float eps) {
  if (st == nullptr || (is_swa && swa_cap <= 0)) return;
  __shared__ float s_w[2];
  const int pos = st->pos;
  if (pos < 0) return;
  const bool swa_pow2 = is_swa && ((swa_cap & (swa_cap - 1)) == 0);
  const int kv_slot = is_swa ? (swa_pow2 ? (pos & (swa_cap - 1)) : (pos % swa_cap)) : glimmer_global_store_slot(pos, swa_cap);
  const int b = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const bool is_q = (b < 32);
  const int h = is_q ? b : (b - 32);
  float* vec = is_q ? (q + h * 128) : (k + h * 128);
  const float* nw = is_q ? q_norm : k_norm;

  // A scalar tail must continue the same interleaved target cache as PF64.
  const int d0 = tid * 2;
  const int d1 = d0 + 1;
  const float x0 = vec[d0];
  const float x1 = vec[d1];
  float ss = x0 * x0 + x1 * x1;
  ss = wave32_sum(ss);
  if (lane == 0) s_w[warp] = ss;
  __syncthreads();
  const float rms_raw = (s_w[0] + s_w[1]) / 128.0f + eps; const float inv_rms = isfinite(rms_raw) ? rsqrtf(fmaxf(rms_raw, 1.0e-12f)) : 0.0f;

  float y0 = x0 * inv_rms * nw[d0];
  float y1 = x1 * inv_rms * nw[d1];

  if (is_swa) {
    const float freq = exp2f(neg_log2_theta_div64 * static_cast<float>(tid));
    const float angle = static_cast<float>(pos) * freq;
    float s, c;
    sincosf(angle, &s, &c);
    const float r0 = y0 * c - y1 * s;
    const float r1 = y1 * c + y0 * s;
    y0 = r0;
    y1 = r1;
  }

  vec[d0] = y0;
  vec[d1] = y1;

  if (!is_q) {
    const size_t base = (static_cast<size_t>(kv_slot) * 2ULL + static_cast<size_t>(h)) * 128ULL;
    k_cache[base + d0] = f32_to_f16_bits(y0);
    k_cache[base + d1] = f32_to_f16_bits(y1);
    const float* vh = v + h * 128;
    v_cache[base + d0] = f32_to_f16_bits(vh[d0]);
    v_cache[base + d1] = f32_to_f16_bits(vh[d1]);
  }
}

__global__ __launch_bounds__(128)
void gqa16_attn_gated_indirect_kernel(
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    float* __restrict__ out,
    const StepStateDev* __restrict__ st,
    int is_swa,
    int swa_window, int swa_cap) {
  if (st == nullptr || (is_swa && (swa_window <= 0 || swa_cap < swa_window))) return;
  const int pos = st->pos;
  if (pos < 0) return;
  const bool swa_pow2 = is_swa && ((swa_cap & (swa_cap - 1)) == 0);
  const int qh = static_cast<int>(blockIdx.x);
  const int kvh = qh >> 4;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int t_start = (is_swa && (pos + 1 > swa_window)) ? (pos + 1 - swa_window) : 0;
  const int t_end = pos + 1;
  constexpr float kLog2E = strata::gfx1101::ext_wave5::kRcpLn2;
  const float inv_sqrt_d_log2e = 0.08838834764831845f * kLog2E;

  const float* qh_ptr = q + qh * 128;
  const float q0 = qh_ptr[lane];
  const float q1 = qh_ptr[lane + 32];
  const float q2 = qh_ptr[lane + 64];
  const float q3 = qh_ptr[lane + 96];

  float m_loc = -1e30f;
  float l_loc = 0.0f;
  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

  const bool is_global_ring = (!is_swa && swa_cap < 0);
  const int global_ring_cap = is_global_ring ? (-swa_cap) : 0;
  const int eff_t_end = (is_global_ring && t_end > global_ring_cap) ? global_ring_cap : t_end;
  int slot = t_start + warp;
  if (is_swa) {
    slot = swa_pow2 ? (slot & (swa_cap - 1)) : (slot % swa_cap);
  }
  for (int t = t_start + warp; t < eff_t_end; t += 4) {
    const int cur_slot = is_global_ring ? glimmer_global_store_slot(t, swa_cap) : slot;
    const size_t base = (static_cast<size_t>(cur_slot) * 2ULL + static_cast<size_t>(kvh)) * 128ULL;
    const uint16_t* kc = k_cache + base;
    const uint16_t* vc = v_cache + base;

    float dot = q0 * f16_bits_to_f32(kc[lane]) +
                q1 * f16_bits_to_f32(kc[lane + 32]) +
                q2 * f16_bits_to_f32(kc[lane + 64]) +
                q3 * f16_bits_to_f32(kc[lane + 96]);
    const float score = wave32_sum(dot) * inv_sqrt_d_log2e;

    if (isfinite(score)) {
      if (l_loc == 0.0f) {
        m_loc = score;
        l_loc = 1.0f;
        o0 = f16_bits_to_f32(vc[lane]);
        o1 = f16_bits_to_f32(vc[lane + 32]);
        o2 = f16_bits_to_f32(vc[lane + 64]);
        o3 = f16_bits_to_f32(vc[lane + 96]);
      } else if (score > m_loc) {
        const float d_old = m_loc - score;
        const float alpha = (isfinite(d_old) && d_old > -126.9f) ? strata::gfx1101::math::exp2_f32(d_old) : 0.0f;
        l_loc = l_loc * alpha + 1.0f;
        o0 = o0 * alpha + f16_bits_to_f32(vc[lane]);
        o1 = o1 * alpha + f16_bits_to_f32(vc[lane + 32]);
        o2 = o2 * alpha + f16_bits_to_f32(vc[lane + 64]);
        o3 = o3 * alpha + f16_bits_to_f32(vc[lane + 96]);
        m_loc = score;
      } else {
        const float d_cur = score - m_loc;
        if (isfinite(d_cur) && d_cur > -126.9f) {
          const float p = strata::gfx1101::math::exp2_f32(d_cur);
          l_loc += p;
          o0 = fmaf(p, f16_bits_to_f32(vc[lane]), o0);
          o1 = fmaf(p, f16_bits_to_f32(vc[lane + 32]), o1);
          o2 = fmaf(p, f16_bits_to_f32(vc[lane + 64]), o2);
          o3 = fmaf(p, f16_bits_to_f32(vc[lane + 96]), o3);
        }
      }
    }
    slot += 4;
    if (is_swa && slot >= swa_cap) {
      slot -= swa_cap;
      if (slot >= swa_cap) slot %= swa_cap;
    }
  }

  __shared__ float s_m[4];
  __shared__ float s_l[4];
  __shared__ float s_o[4][128];

  if (lane == 0) {
    s_m[warp] = m_loc;
    s_l[warp] = l_loc;
  }
  s_o[warp][lane] = o0;
  s_o[warp][lane + 32] = o1;
  s_o[warp][lane + 64] = o2;
  s_o[warp][lane + 96] = o3;
  __syncthreads();

  if (tid < 128) {
    const float m_all = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
    float l_all = 0.0f;
    float o_all = 0.0f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      if (s_l[w] > 0.0f) {
        const float dm = s_m[w] - m_all;
        const float c = (isfinite(dm) && dm > -126.9f) ? strata::gfx1101::math::exp2_f32(dm) : 0.0f;
        l_all += s_l[w] * c;
        o_all += s_o[w][tid] * c;
      }
    }
    const float val = (l_all > 0.0f) ? (o_all / l_all) : 0.0f;
    const float g = gate[qh * 128 + tid];
    const float sig = !isfinite(g) ? 0.0f : ((g < -88.0f) ? 0.0f : ((g > 88.0f) ? 1.0f : (1.0f / (1.0f + strata::gfx1101::math::exp2_f32(-g * kLog2E)))));
    out[qh * 128 + tid] = val * sig;
  }
}

}  // namespace

void launch_embd_q4k_indirect(
    const uint8_t* d_tok_embd_q4k, const StepStateDev* d_state, float* d_out, int H, hipStream_t stream) {
  if (d_tok_embd_q4k == nullptr || d_state == nullptr || d_out == nullptr ||
      H <= 0 || ((H & 255) != 0)) return;
  hipLaunchKernelGGL(embd_q4k_indirect_kernel, dim3(1), dim3(256), 0, stream, d_tok_embd_q4k, d_state, d_out, H);
}

void launch_embd_bf16_indirect(
    const uint16_t* d_tok_embd_bf16, const StepStateDev* d_state, float* d_out, int H, hipStream_t stream) {
  if (d_tok_embd_bf16 == nullptr || d_state == nullptr || d_out == nullptr || H <= 0) return;
  hipLaunchKernelGGL(embd_bf16_indirect_kernel, dim3(1), dim3(256), 0, stream, d_tok_embd_bf16, d_state, d_out, H);
}

void launch_embd_q6k_indirect(
    const uint8_t* d_tok_embd_q6k, const StepStateDev* d_state,
    float* d_out, int H, hipStream_t stream) {
  if (d_tok_embd_q6k == nullptr || d_state == nullptr || d_out == nullptr ||
      H <= 0 || ((H & 255) != 0)) return;
  hipLaunchKernelGGL(embd_q6k_indirect_kernel, dim3(1), dim3(256), 0, stream,
                     d_tok_embd_q6k, d_state, d_out, H);
}

void launch_embd_q8_0_indirect(
    const uint8_t* d_tok_embd_q8_0, const StepStateDev* d_state,
    float* d_out, int H, hipStream_t stream) {
  if (d_tok_embd_q8_0 == nullptr || d_state == nullptr || d_out == nullptr || H <= 0) return;
  hipLaunchKernelGGL(embd_q8_0_indirect_kernel, dim3(1), dim3(256), 0, stream,
                     d_tok_embd_q8_0, d_state, d_out, H);
}

void launch_lora_embd_f32_indirect(
    const float* d_lora_a, const float* d_lora_b, const StepStateDev* d_state, float scale,
    float* d_out, int H, int /*V*/, int rank, hipStream_t stream) {
  if (d_lora_a == nullptr || d_lora_b == nullptr || d_state == nullptr || d_out == nullptr ||
      H <= 0 || rank <= 0) return;
  const int blocks = (H + 255) / 256;
  hipLaunchKernelGGL(lora_embd_f32_indirect_kernel, dim3(blocks), dim3(256), 0, stream,
                     d_lora_a, d_lora_b, d_state, scale, d_out, H, rank);
}

void launch_qknorm_rope_kvstore_indirect(
    float* d_q, float* d_k, const float* d_v, const float* d_q_norm, const float* d_k_norm,
    uint16_t* d_k_cache, uint16_t* d_v_cache, const StepStateDev* d_state,
    int is_swa, int swa_cap, float rope_theta, float eps, hipStream_t stream) {
  if (!d_q || !d_k || !d_v || !d_q_norm || !d_k_norm || !d_k_cache || !d_v_cache || !d_state ||
      (is_swa && swa_cap <= 0)) return;
  const float neg_log2_theta_div64 = (is_swa && rope_theta > 0.0f) ? (-log2f(rope_theta) * (1.0f / 64.0f)) : 0.0f;
  hipLaunchKernelGGL(qknorm_rope_kvstore_indirect_kernel, dim3(34), dim3(64), 0, stream,
                     d_q, d_k, d_v, d_q_norm, d_k_norm, d_k_cache, d_v_cache,
                     d_state, is_swa, swa_cap, neg_log2_theta_div64, eps);
}

void launch_gqa16_attn_gated_indirect(
    const float* d_q, const float* d_gate, const uint16_t* d_k_cache, const uint16_t* d_v_cache,
    float* d_out, const StepStateDev* d_state, int is_swa, int swa_window, int swa_cap, hipStream_t stream) {
  if (!d_q || !d_gate || !d_k_cache || !d_v_cache || !d_out || !d_state ||
      (is_swa && (swa_window <= 0 || swa_cap < swa_window))) return;
  hipLaunchKernelGGL(gqa16_attn_gated_indirect_kernel, dim3(32), dim3(128), 0, stream,
                     d_q, d_gate, d_k_cache, d_v_cache, d_out, d_state, is_swa, swa_window, swa_cap);
}

// Active RDNA3 (gfx1101, Wave32, granule=16) VGPR budget & SCR=0 B contract probe.
[[nodiscard]] inline constexpr strata::glimmer::roofline::VgprCliffAdvice
e2e_vgpr_budget_probe_gfx1101(int32_t num_regs) noexcept {
  return strata::glimmer::roofline::rdna_vgpr_audit("gfx1101", num_regs);
}

[[nodiscard]] inline strata::glimmer::w7_hotpath::W8ToW11ArmStatus
e2e_w7_hotpath_probe_gfx1101() noexcept {
  return strata::glimmer::w7_hotpath::probe_w8_w11_arm_status();
}

}  // namespace strata::glimmer::e2e_hip
