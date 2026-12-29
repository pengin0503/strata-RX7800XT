// glimmer_attention_gfx1101.hip
// Target: AMD Radeon RX 7800 XT (gfx1101, RDNA3, Wave32, 64 KiB LDS/CU, 60 CUs, 64 MiB MALL)
// Build: hipcc -std=c++20 -O3 --offload-arch=gfx1101 -mno-wavefrontsize64
//
// Phase 3 upgrades:
//   - Reuses strata/gfx1101/{arch_and_mem,wave32_dpp,fast_math_asm,quant_cvt}.cuh
//   - Fused glimmer_centered_rmsnorm_q8_1_kernel (6656 = 208 * 32 -> zero-roundtrip Q8_1 for dp4a)
//   - Track 10 fixes: align-safe memcpy (no unaligned uint2 cast), negative index guards,
//     NaN/Inf sanitization in RMSNorm & online softmax, 64-bit size_t offset arithmetic.

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "strata/gfx1101/arch_and_mem.cuh"
#include "strata/gfx1101/fast_math_asm.cuh"
#include "strata/gfx1101/quant_cvt.cuh"
#include "strata/gfx1101/wave32_dpp.cuh"
#include "strata/gfx1101/rdna3_external_kernels_adapt.hpp"
#include "strata/gfx1101/rdna3_external_wave5_adapt.hpp"

#ifndef GGML_COMMON_DECL_HIP
#define GGML_COMMON_DECL_HIP
#endif
#include "strata/quant/strata-quant-common.h"
#include "glimmer_w7_hotpath_dispatch_gfx1101.hpp"
#include "glimmer_mall_tile_swizzle_gfx1101.hpp"
#include "glimmer_pf64_fa2_cuboid_gfx1101.hpp"
#ifdef STRATA_NATIVE_KFD_ONLY
#include "glimmer_global_kv_2bit_gfx1101.hpp"
#endif

namespace strata::glimmer::hip_kernels {

static constexpr int HIDDEN_SIZE = 6656;
static constexpr int NUM_Q_HEADS = 32;
static constexpr int NUM_KV_HEADS = 2;
static constexpr int GQA_GROUP = NUM_Q_HEADS / NUM_KV_HEADS; // 16
static constexpr int HEAD_DIM = 128;
static constexpr int SWA_WINDOW = 2048;
static constexpr int SWA_GUARD_SLOTS = 32;
static constexpr int SWA_RING_CAP = SWA_WINDOW + SWA_GUARD_SLOTS; // 2080
static constexpr float ROPE_THETA_LOCAL = 500000.0f;
static constexpr float PRE_NORM_EPS = 1e-5f;
static constexpr float QK_SCALE_FACTOR = 3.87f;
static constexpr float ATTN_SCALE = QK_SCALE_FACTOR * 0.08838834764831845f; // 3.87 / sqrt(128)
static constexpr float OUTPUT_MULTIPLIER = 0.19611613513818404f;
static constexpr float FINAL_LOGIT_CAP = 20.0f;
static constexpr int WAVE_SIZE = 32;
static constexpr int QK_BLOCK = 32;

enum class GlobalKvKernelDtype : uint8_t {
  kQ4_0 = 0,
  kQ4_1 = 1,
  kQ8_0 = 2,
  kK8V4 = 3,
};

__device__ __forceinline__ float wave32_reduce_sum(float v) {
  return strata::gfx1101::wave32::reduce_sum_f32(v);
}

__device__ __forceinline__ float wave32_reduce_max(float v) {
  return strata::gfx1101::wave32::reduce_max_f32(v);
}

__device__ __forceinline__ float safe_exp_diff(float a, float b) {
  if (!isfinite(a) || !isfinite(b)) return 0.0f;
  const float d = a - b;
  if (d <= -88.0f) return 0.0f;
  if (d >= 0.0f) return 1.0f;
  return strata::gfx1101::math::exp_f32(d);
}

__device__ __forceinline__ float fast_sigmoid(float x) {
  return strata::gfx1101::math::safe_sigmoid_f32(x);
}

__device__ __forceinline__ uint8_t ld_stream_u8(const uint8_t* ptr) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__)
  return __builtin_nontemporal_load(ptr);
#else
  return *ptr;
#endif
}

__device__ __forceinline__ int8_t ld_stream_i8(const int8_t* ptr) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__)
  return __builtin_nontemporal_load(ptr);
#else
  return *ptr;
#endif
}

// Align-safe 8-byte copy for 2-byte aligned block_q4_0 / block_q4_1 / block_q8_0
__device__ __forceinline__ uint16_t ld_u16_safe(const void* ptr) {
  uint16_t out = 0U;
  __builtin_memcpy(&out, ptr, sizeof(uint16_t));
  return out;
}

// ----------------------------------------------------------------------------
// 1. Centered RMSNorm: y = (x / rms(x, eps)) * (weight_shift + w)
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256)
void glimmer_centered_rmsnorm_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ w,
    __half* __restrict__ y,
    float eps,
    float weight_shift) {
  if (x == nullptr || w == nullptr || y == nullptr) return;
  __shared__ float smem[8];
  float sum_sq = 0.0f;
  for (int i = threadIdx.x; i < HIDDEN_SIZE; i += blockDim.x) {
    const float val = strata::gfx1101::math::sanitize_finite_f32(__half2float(x[i]));
    sum_sq += val * val;
  }
  sum_sq = wave32_reduce_sum(sum_sq);
  if ((threadIdx.x & 31) == 0) {
    smem[threadIdx.x >> 5] = sum_sq;
  }
  strata::gfx1101::isa::lds_barrier();

  const int lane = threadIdx.x & 31;
  float total = (lane < 8) ? smem[lane] : 0.0f;
  total = wave32_reduce_sum(total);
  const float safe_eps = (isfinite(eps) && eps > 0.0f) ? eps : 1.0e-6f;
  const float inv_rms = strata::gfx1101::math::rsq_f32(total / float(HIDDEN_SIZE) + safe_eps);

  for (int i = threadIdx.x; i < HIDDEN_SIZE; i += blockDim.x) {
    const float xv = strata::gfx1101::math::sanitize_finite_f32(__half2float(x[i]));
    const float wv = weight_shift + strata::gfx1101::math::sanitize_finite_f32(__half2float(w[i]));
    y[i] = __float2half(strata::gfx1101::math::sanitize_finite_f32(xv * inv_rms * wv));
  }
}

// ----------------------------------------------------------------------------
// 1b. Fused Centered RMSNorm + Q8_1 Activation Quantizer (6656 = 208 * 32)
// Eliminates the extra HBM write+read before hip_unsloth_dp4a / Q3_K / IQ3_S GEMV.
// Grid: (batch_tokens, 1, 1), Block: (256, 1, 1) -> 8 Wave32 warps
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256)
void glimmer_centered_rmsnorm_q8_1_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ w,
    __half* __restrict__ y_fp16,       // optional (nullptr allowed)
    block_q8_1* __restrict__ y_q8_1,   // [batch_tokens * 208]
    float eps,
    float weight_shift) {
  constexpr int NUM_Q8_BLOCKS = HIDDEN_SIZE / 32;  // 208 exact
  __shared__ float smem[8];

  const size_t tok_off = static_cast<size_t>(blockIdx.x) * HIDDEN_SIZE;
  const __half* xt = x + tok_off;
  __half* yt = (y_fp16 != nullptr) ? (y_fp16 + tok_off) : nullptr;
  block_q8_1* qt = y_q8_1 + static_cast<size_t>(blockIdx.x) * NUM_Q8_BLOCKS;

  float sum_sq = 0.0f;
  for (int i = threadIdx.x; i < HIDDEN_SIZE; i += blockDim.x) {
    const float v = strata::gfx1101::math::sanitize_finite_f32(__half2float(xt[i]));
    sum_sq += v * v;
  }
  sum_sq = wave32_reduce_sum(sum_sq);
  if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = sum_sq;
  strata::gfx1101::isa::lds_barrier();

  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  float total = (lane < 8) ? smem[lane] : 0.0f;
  total = wave32_reduce_sum(total);
  const float safe_eps = (isfinite(eps) && eps > 0.0f) ? eps : 1.0e-6f;
  const float inv_rms = strata::gfx1101::math::rsq_f32(total / float(HIDDEN_SIZE) + safe_eps);
  // Each Wave32 quantizes one 32-element Q8_1 block per iteration (208 / 8 = 26 exact!)
  for (int b = warp_id; b < NUM_Q8_BLOCKS; b += 8) {
    const int idx = b * 32 + lane;
    const float xv = strata::gfx1101::math::sanitize_finite_f32(__half2float(xt[idx]));
    const float wv = weight_shift + strata::gfx1101::math::sanitize_finite_f32(__half2float(w[idx]));
    const float nv = strata::gfx1101::math::sanitize_finite_f32(xv * inv_rms * wv);
    if (yt != nullptr) yt[idx] = __float2half(nv);

    const float amax = wave32_reduce_max(fabsf(nv));
    const float d = fminf(amax / 127.0f, 515.5f);
    const float raw_inv = (d > 1e-7f) ? (1.0f / d) : 0.0f;
    const float inv_d = isfinite(raw_inv) ? raw_inv : 0.0f;
    const int q_i = max(-127, min(127, __float2int_rn(nv * inv_d)));
    const float sum_v = fmaxf(-65504.0f, fminf(65504.0f, wave32_reduce_sum(nv)));

    qt[b].qs[lane] = static_cast<int8_t>(q_i);
    if (lane == 0) {
      qt[b].ds = __halves2half2(__float2half(d), __float2half(sum_v));
    }
  }
}

// ----------------------------------------------------------------------------
// 2. Fused post_ffw_norm + Residual Add + Control Vector Steering
// Grid: (batch_tokens, 1, 1), Block: (256, 1, 1)
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256)
void glimmer_post_ffw_norm_res_cvec_kernel(
    const __half* __restrict__ residual,
    const __half* __restrict__ ffn_out,
    const __half* __restrict__ norm_w,
    const float* __restrict__ cvec_layer,  // nullptr when inactive or out-of-range
    __half* __restrict__ hidden_out,
    float eps,
    float weight_shift,
    float cvec_scale,
    int apply_cvec) {
  __shared__ float smem[8];
  const size_t tok_off = static_cast<size_t>(blockIdx.x) * HIDDEN_SIZE;
  const __half* res_t = residual + tok_off;
  const __half* ffn_t = ffn_out + tok_off;
  __half* out_t = hidden_out + tok_off;

  float sum_sq = 0.0f;
  for (int i = threadIdx.x; i < HIDDEN_SIZE; i += blockDim.x) {
    const float v = strata::gfx1101::math::sanitize_finite_f32(__half2float(ffn_t[i]));
    sum_sq += v * v;
  }
  sum_sq = wave32_reduce_sum(sum_sq);
  if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = sum_sq;
  strata::gfx1101::isa::lds_barrier();

  const int lane = threadIdx.x & 31;
  float total = (lane < 8) ? smem[lane] : 0.0f;
  total = wave32_reduce_sum(total);
  const float safe_eps = (isfinite(eps) && eps > 0.0f) ? eps : 1.0e-6f;
  const float inv_rms = strata::gfx1101::math::rsq_f32(total / float(HIDDEN_SIZE) + safe_eps);
  const bool do_cv = (apply_cvec != 0) && (cvec_layer != nullptr) &&
                     isfinite(cvec_scale) && (cvec_scale != 0.0f);

  for (int i = threadIdx.x; i < HIDDEN_SIZE; i += blockDim.x) {
    const float fv = strata::gfx1101::math::sanitize_finite_f32(__half2float(ffn_t[i]));
    const float nw = weight_shift + strata::gfx1101::math::sanitize_finite_f32(__half2float(norm_w[i]));
    float h = strata::gfx1101::math::sanitize_finite_f32(__half2float(res_t[i])) + fv * inv_rms * nw;
    if (do_cv) {
      h += cvec_scale * strata::gfx1101::math::sanitize_finite_f32(cvec_layer[i]);
    }
    out_t[i] = __float2half(strata::gfx1101::math::sanitize_finite_f32(h));
  }
}

// ----------------------------------------------------------------------------
// 3. Fused Weightless Q/K RMSNorm + Local-Only Split-Half RoPE + KV Store
// Uses strata::gfx1101::math::angle_f64_to_frac_turns + sincos_turns_f32 for 1M ctx accuracy.
// Grid: (NUM_Q_HEADS + NUM_KV_HEADS, 1, 1), Block: (32, 1, 1)
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(32)
void glimmer_qknorm_rope_kvstore_kernel(
    const __half* __restrict__ q_in,
    const __half* __restrict__ k_in,
    const __half* __restrict__ v_in,
    __half* __restrict__ q_out,
    __half* __restrict__ k_ring_fp16,
    __half* __restrict__ v_ring_fp16,
    block_q4_1* __restrict__ k_global_q4_1,
    block_q4_1* __restrict__ v_global_q4_1,
    block_q4_0* __restrict__ k_global_q4_0,
    block_q4_0* __restrict__ v_global_q4_0,
    block_q8_0* __restrict__ k_global_q8_0,
    block_q8_0* __restrict__ v_global_q8_0,
    int abs_pos,
    int swa_slot,
    bool apply_rope,
    bool is_global_layer,
    GlobalKvKernelDtype global_dtype) {
  if (abs_pos < 0 || (!is_global_layer && (swa_slot < 0 || swa_slot >= SWA_RING_CAP))) return;

  const int head_id = blockIdx.x;
  if (head_id >= NUM_Q_HEADS + NUM_KV_HEADS) return;
  const int lane = threadIdx.x;
  const bool is_q = (head_id < NUM_Q_HEADS);
  if (is_q) {
    if (q_in == nullptr || q_out == nullptr) return;
  } else {
    if (k_in == nullptr || v_in == nullptr) return;
    if (!is_global_layer && (k_ring_fp16 == nullptr || v_ring_fp16 == nullptr)) return;
    if (is_global_layer) {
      if (global_dtype == GlobalKvKernelDtype::kQ8_0 && (!k_global_q8_0 || !v_global_q8_0)) return;
      if (global_dtype == GlobalKvKernelDtype::kQ4_0 && (!k_global_q4_0 || !v_global_q4_0)) return;
      if (global_dtype == GlobalKvKernelDtype::kQ4_1 && (!k_global_q4_1 || !v_global_q4_1)) return;
      if (global_dtype == GlobalKvKernelDtype::kK8V4 && (!k_global_q8_0 || !v_global_q4_0)) return;
    }
  }
  const int h = is_q ? head_id : (head_id - NUM_Q_HEADS);
  const __half* src = is_q ? (q_in + static_cast<size_t>(h) * HEAD_DIM)
                           : (k_in + static_cast<size_t>(h) * HEAD_DIM);

  float x0 = strata::gfx1101::math::sanitize_finite_f32(__half2float(src[lane]));
  float x1 = strata::gfx1101::math::sanitize_finite_f32(__half2float(src[lane + 32]));
  float x2 = strata::gfx1101::math::sanitize_finite_f32(__half2float(src[lane + 64]));
  float x3 = strata::gfx1101::math::sanitize_finite_f32(__half2float(src[lane + 96]));

  const float ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
  const float inv_rms = strata::gfx1101::math::rsq_f32(
      wave32_reduce_sum(ss) / float(HEAD_DIM) + PRE_NORM_EPS);
  x0 *= inv_rms;
  x1 *= inv_rms;
  x2 *= inv_rms;
  x3 *= inv_rms;

  if (apply_rope) {
    // Wave s11p50: exact FP64 -2.0 * log2(500000.0) / 128.0 to eliminate 256K+ phase drift
    constexpr double kNegLog2ThetaOverHalfD = -0.29580575889569022;
    const double freq0 = exp2(kNegLog2ThetaOverHalfD * static_cast<double>(lane));
    const double freq1 = exp2(kNegLog2ThetaOverHalfD * static_cast<double>(lane + 32));
    float s0 = 0.0f, c0 = 1.0f, s1 = 0.0f, c1 = 1.0f;
    strata::gfx1101::math::sincos_turns_f32(
        strata::gfx1101::math::angle_f64_to_frac_turns(static_cast<double>(abs_pos) * freq0), s0, c0);
    strata::gfx1101::math::sincos_turns_f32(
        strata::gfx1101::math::angle_f64_to_frac_turns(static_cast<double>(abs_pos) * freq1), s1, c1);
    const float r0 = x0 * c0 - x2 * s0;
    const float r2 = x0 * s0 + x2 * c0;
    const float r1 = x1 * c1 - x3 * s1;
    const float r3 = x1 * s1 + x3 * c1;
    x0 = r0;
    x1 = r1;
    x2 = r2;
    x3 = r3;
  }

  if (is_q) {
    __half* dst = q_out + static_cast<size_t>(h) * HEAD_DIM;
    dst[lane] = __float2half(x0 * ATTN_SCALE);
    dst[lane + 32] = __float2half(x1 * ATTN_SCALE);
    dst[lane + 64] = __float2half(x2 * ATTN_SCALE);
    dst[lane + 96] = __float2half(x3 * ATTN_SCALE);
    return;
  }

  const __half* v_src = v_in + static_cast<size_t>(h) * HEAD_DIM;
  const float v0 = strata::gfx1101::math::sanitize_finite_f32(__half2float(v_src[lane]));
  const float v1 = strata::gfx1101::math::sanitize_finite_f32(__half2float(v_src[lane + 32]));
  const float v2 = strata::gfx1101::math::sanitize_finite_f32(__half2float(v_src[lane + 64]));
  const float v3 = strata::gfx1101::math::sanitize_finite_f32(__half2float(v_src[lane + 96]));

  if (!is_global_layer) {
    const size_t slot_off =
        (static_cast<size_t>(swa_slot) * NUM_KV_HEADS + static_cast<size_t>(h)) * HEAD_DIM;
    __half* kd = k_ring_fp16 + slot_off;
    __half* vd = v_ring_fp16 + slot_off;
    kd[lane] = __float2half(x0);
    kd[lane + 32] = __float2half(x1);
    kd[lane + 64] = __float2half(x2);
    kd[lane + 96] = __float2half(x3);
    vd[lane] = __float2half(v0);
    vd[lane + 32] = __float2half(v1);
    vd[lane + 64] = __float2half(v2);
    vd[lane + 96] = __float2half(v3);
    return;
  }

  const size_t blk_base =
      (static_cast<size_t>(abs_pos) * NUM_KV_HEADS + static_cast<size_t>(h)) * 4ULL;
  const float k_vals[4] = {x0, x1, x2, x3};
  const float v_vals[4] = {v0, v1, v2, v3};

  for (int b = 0; b < 4; ++b) {
    const float kv = k_vals[b];
    const float vv = v_vals[b];
    if (global_dtype == GlobalKvKernelDtype::kQ8_0) {
      const float kamax = wave32_reduce_max(fabsf(kv));
      const float vamax = wave32_reduce_max(fabsf(vv));
      const float kd = fminf(kamax / 127.0f, 515.5f);
      const float vd = fminf(vamax / 127.0f, 515.5f);
      const float kinv = (kd > 1e-7f && isfinite(1.0f / kd)) ? (1.0f / kd) : 0.0f;
      const float vinv = (vd > 1e-7f && isfinite(1.0f / vd)) ? (1.0f / vd) : 0.0f;
      if (lane == 0) {
        k_global_q8_0[blk_base + b].d = __float2half(kd);
        v_global_q8_0[blk_base + b].d = __float2half(vd);
      }
      k_global_q8_0[blk_base + b].qs[lane] =
          static_cast<int8_t>(max(-127, min(127, __float2int_rn(kv * kinv))));
      v_global_q8_0[blk_base + b].qs[lane] =
          static_cast<int8_t>(max(-127, min(127, __float2int_rn(vv * vinv))));
    } else if (global_dtype == GlobalKvKernelDtype::kQ4_0) {
      const float kamax = wave32_reduce_max(fabsf(kv));
      const float vamax = wave32_reduce_max(fabsf(vv));
      const float kd = fminf(kamax / 7.0f, 8188.0f);
      const float vd = fminf(vamax / 7.0f, 8188.0f);
      const float kinv = (kd > 1e-7f && isfinite(1.0f / kd)) ? (1.0f / kd) : 0.0f;
      const float vinv = (vd > 1e-7f && isfinite(1.0f / vd)) ? (1.0f / vd) : 0.0f;
      const uint32_t kq = static_cast<uint32_t>(max(0, min(15, __float2int_rn(kv * kinv + 8.0f))));
      const uint32_t vq = static_cast<uint32_t>(max(0, min(15, __float2int_rn(vv * vinv + 8.0f))));
      const uint32_t kq_hi = __shfl_xor(kq, 16, WAVE_SIZE);
      const uint32_t vq_hi = __shfl_xor(vq, 16, WAVE_SIZE);
      if (lane == 0) {
        k_global_q4_0[blk_base + b].d = __float2half(kd);
        v_global_q4_0[blk_base + b].d = __float2half(vd);
      }
      if (lane < 16) {
        k_global_q4_0[blk_base + b].qs[lane] = static_cast<uint8_t>((kq & 0x0FU) | ((kq_hi & 0x0FU) << 4U));
        v_global_q4_0[blk_base + b].qs[lane] = static_cast<uint8_t>((vq & 0x0FU) | ((vq_hi & 0x0FU) << 4U));
      }
    } else if (global_dtype == GlobalKvKernelDtype::kK8V4) {
      const float kamax = wave32_reduce_max(fabsf(kv));
      const float vamax = wave32_reduce_max(fabsf(vv));
      const float kd = fminf(kamax / 127.0f, 515.5f);
      const float vd = fminf(vamax / 7.0f, 8188.0f);
      const float kinv = (kd > 1e-7f && isfinite(1.0f / kd)) ? (1.0f / kd) : 0.0f;
      const float vinv = (vd > 1e-7f && isfinite(1.0f / vd)) ? (1.0f / vd) : 0.0f;
      if (lane == 0) {
        k_global_q8_0[blk_base + b].d = __float2half(kd);
        v_global_q4_0[blk_base + b].d = __float2half(vd);
      }
      k_global_q8_0[blk_base + b].qs[lane] =
          static_cast<int8_t>(max(-127, min(127, __float2int_rn(kv * kinv))));
      const uint32_t vq = static_cast<uint32_t>(max(0, min(15, __float2int_rn(vv * vinv + 8.0f))));
      const uint32_t vq_hi = __shfl_xor(vq, 16, WAVE_SIZE);
      if (lane < 16) {
        v_global_q4_0[blk_base + b].qs[lane] =
            static_cast<uint8_t>((vq & 0x0FU) | ((vq_hi & 0x0FU) << 4U));
      }
    } else if (global_dtype == GlobalKvKernelDtype::kQ4_1) {
      const float kmin = -wave32_reduce_max(-kv);
      const float kmax = wave32_reduce_max(kv);
      const float vmin = -wave32_reduce_max(-vv);
      const float vmax = wave32_reduce_max(vv);
      const float kd = fminf((kmax - kmin) / 15.0f, 8188.0f);
      const float vd = fminf((vmax - vmin) / 15.0f, 8188.0f);
      const float kinv = (kd > 1e-7f && isfinite(1.0f / kd)) ? (1.0f / kd) : 0.0f;
      const float vinv = (vd > 1e-7f && isfinite(1.0f / vd)) ? (1.0f / vd) : 0.0f;
      const uint32_t kq = static_cast<uint32_t>(max(0, min(15, __float2int_rn((kv - kmin) * kinv))));
      const uint32_t vq = static_cast<uint32_t>(max(0, min(15, __float2int_rn((vv - vmin) * vinv))));
      const uint32_t kq_hi = __shfl_xor(kq, 16, WAVE_SIZE);
      const uint32_t vq_hi = __shfl_xor(vq, 16, WAVE_SIZE);
      if (lane == 0) {
        k_global_q4_1[blk_base + b].data.d = __float2half(kd);
        k_global_q4_1[blk_base + b].data.m = __float2half(kmin);
        v_global_q4_1[blk_base + b].data.d = __float2half(vd);
        v_global_q4_1[blk_base + b].data.m = __float2half(vmin);
      }
      if (lane < 16) {
        k_global_q4_1[blk_base + b].qs[lane] = static_cast<uint8_t>((kq & 0x0FU) | ((kq_hi & 0x0FU) << 4U));
        v_global_q4_1[blk_base + b].qs[lane] = static_cast<uint8_t>((vq & 0x0FU) | ((vq_hi & 0x0FU) << 4U));
      }
    }
  }
}

// ----------------------------------------------------------------------------
// 4. SWA GQA Decode (16 Q heads sharing 1 KV head, 2080-slot guard ring + sigmoid gate)
// Grid: (NUM_Q_HEADS, 1, 1), Block: (32, 1, 1)
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(32)
void glimmer_swa_decode_w32_kernel(
    const __half* __restrict__ q_in,
    const __half* __restrict__ gate_in,
    const __half* __restrict__ k_ring,
    const __half* __restrict__ v_ring,
    __half* __restrict__ out,
    int window_start_slot,
    int window_len) {
  if (window_len <= 0 || window_len > SWA_WINDOW || window_start_slot < 0) return;

  const int qh = blockIdx.x;
  const int kvh = qh / GQA_GROUP;
  const int lane = threadIdx.x;

  const __half* qp = q_in + static_cast<size_t>(qh) * HEAD_DIM;
  const float q0 = strata::gfx1101::math::sanitize_finite_f32(__half2float(qp[lane]));
  const float q1 = strata::gfx1101::math::sanitize_finite_f32(__half2float(qp[lane + 32]));
  const float q2 = strata::gfx1101::math::sanitize_finite_f32(__half2float(qp[lane + 64]));
  const float q3 = strata::gfx1101::math::sanitize_finite_f32(__half2float(qp[lane + 96]));

  float m_max = -INFINITY;
  float l_sum = 0.0f;
  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

  int cur_slot = static_cast<int>(static_cast<int64_t>(window_start_slot) % SWA_RING_CAP);
  if (cur_slot < 0) cur_slot += SWA_RING_CAP;
  for (int t = 0; t < window_len; ++t) {
    const int slot = cur_slot;
    if (++cur_slot == SWA_RING_CAP) cur_slot = 0;
    const size_t off = (static_cast<size_t>(slot) * NUM_KV_HEADS + static_cast<size_t>(kvh)) * HEAD_DIM;
    const __half* kp = k_ring + off;
    const __half* vp = v_ring + off;

    const float dot_part =
        q0 * strata::gfx1101::math::sanitize_finite_f32(__half2float(kp[lane])) +
        q1 * strata::gfx1101::math::sanitize_finite_f32(__half2float(kp[lane + 32])) +
        q2 * strata::gfx1101::math::sanitize_finite_f32(__half2float(kp[lane + 64])) +
        q3 * strata::gfx1101::math::sanitize_finite_f32(__half2float(kp[lane + 96]));
    const float score = wave32_reduce_sum(dot_part);
    if (!isfinite(score)) continue;
    const float m_new = fmaxf(m_max, score);
    const float alpha = safe_exp_diff(m_max, m_new);
    const float p = safe_exp_diff(score, m_new);
    l_sum = l_sum * alpha + p;
    acc0 *= alpha;
    acc1 *= alpha;
    acc2 *= alpha;
    acc3 *= alpha;
    if (p > 0.0f) {
      acc0 += p * strata::gfx1101::math::sanitize_finite_f32(__half2float(vp[lane]));
      acc1 += p * strata::gfx1101::math::sanitize_finite_f32(__half2float(vp[lane + 32]));
      acc2 += p * strata::gfx1101::math::sanitize_finite_f32(__half2float(vp[lane + 64]));
      acc3 += p * strata::gfx1101::math::sanitize_finite_f32(__half2float(vp[lane + 96]));
    }
    m_max = m_new;
  }

  const float inv_l = (l_sum > 0.0f && isfinite(l_sum)) ? (1.0f / l_sum) : 0.0f;
  const __half* gp = gate_in + static_cast<size_t>(qh) * HEAD_DIM;
  __half* op = out + static_cast<size_t>(qh) * HEAD_DIM;
  op[lane] = __float2half(acc0 * inv_l * fast_sigmoid(__half2float(gp[lane])));
  op[lane + 32] = __float2half(acc1 * inv_l * fast_sigmoid(__half2float(gp[lane + 32])));
  op[lane + 64] = __float2half(acc2 * inv_l * fast_sigmoid(__half2float(gp[lane + 64])));
  op[lane + 96] = __float2half(acc3 * inv_l * fast_sigmoid(__half2float(gp[lane + 96])));
}

// ----------------------------------------------------------------------------
// 5. Global NoPE Split-K FlashDecoding (Q4_0 / Q4_1 / Q8_0 with align-safe streaming loads)
// Grid: (NUM_Q_HEADS, num_splits, 1), Block: (32, 1, 1)
// ----------------------------------------------------------------------------
template <GlobalKvKernelDtype DTYPE>
__global__ __launch_bounds__(32)
void glimmer_global_flashdecode_splitk_t(
    const __half* __restrict__ q_in,
    const void* __restrict__ k_global,
    const void* __restrict__ v_global,
    float* __restrict__ partial_out,   // [num_splits, NUM_Q_HEADS, HEAD_DIM]
    float* __restrict__ partial_m,     // [num_splits, NUM_Q_HEADS]
    float* __restrict__ partial_l,     // [num_splits, NUM_Q_HEADS]
    int seq_len,
    int num_splits) {
  if (seq_len <= 0 || num_splits <= 0) return;

  const int qh = blockIdx.x;
  const int split_id = blockIdx.y;
  const int kvh = qh / GQA_GROUP;
  const int lane = threadIdx.x;

  // Overflow-free 64-bit split range calculation
  const int64_t chunk = (static_cast<int64_t>(seq_len) + num_splits - 1) / num_splits;
  const int64_t t_start = static_cast<int64_t>(split_id) * chunk;
  const int64_t t_end = (t_start + chunk < static_cast<int64_t>(seq_len)) ? (t_start + chunk) : static_cast<int64_t>(seq_len);

  const __half* qp = q_in + static_cast<size_t>(qh) * HEAD_DIM;
  const float q_reg[4] = {
      strata::gfx1101::math::sanitize_finite_f32(__half2float(qp[lane])),
      strata::gfx1101::math::sanitize_finite_f32(__half2float(qp[lane + 32])),
      strata::gfx1101::math::sanitize_finite_f32(__half2float(qp[lane + 64])),
      strata::gfx1101::math::sanitize_finite_f32(__half2float(qp[lane + 96])),
  };

  float m_max = -INFINITY;
  float l_sum = 0.0f;
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  for (int64_t t = t_start; t < t_end; ++t) {
    const size_t blk_base =
        (static_cast<size_t>(t) * NUM_KV_HEADS + static_cast<size_t>(kvh)) * 4ULL;
    float dot_part = 0.0f;
    float v_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll
    for (int b = 0; b < 4; ++b) {
      if constexpr (DTYPE == GlobalKvKernelDtype::kQ8_0) {
        const auto* kb = static_cast<const block_q8_0*>(k_global) + blk_base + b;
        const auto* vb = static_cast<const block_q8_0*>(v_global) + blk_base + b;
        const float kd = strata::gfx1101::math::sanitize_finite_f32(
            strata::gfx1101::cvt::f16_to_f32(ld_u16_safe(&kb->d)));
        const float vd = strata::gfx1101::math::sanitize_finite_f32(
            strata::gfx1101::cvt::f16_to_f32(ld_u16_safe(&vb->d)));
        dot_part += q_reg[b] * (static_cast<float>(ld_stream_i8(&kb->qs[lane])) * kd);
        v_reg[b] = static_cast<float>(ld_stream_i8(&vb->qs[lane])) * vd;
      } else if constexpr (DTYPE == GlobalKvKernelDtype::kQ4_0) {
        const auto* kb = static_cast<const block_q4_0*>(k_global) + blk_base + b;
        const auto* vb = static_cast<const block_q4_0*>(v_global) + blk_base + b;
        const float kd = strata::gfx1101::math::sanitize_finite_f32(
            strata::gfx1101::cvt::f16_to_f32(ld_u16_safe(&kb->d)));
        const float vd = strata::gfx1101::math::sanitize_finite_f32(
            strata::gfx1101::cvt::f16_to_f32(ld_u16_safe(&vb->d)));
        const uint8_t kbyte = ld_stream_u8(&kb->qs[lane & 15]);
        const uint8_t vbyte = ld_stream_u8(&vb->qs[lane & 15]);
        const int knib = (lane < 16) ? static_cast<int>(kbyte & 0x0FU) : static_cast<int>(kbyte >> 4U);
        const int vnib = (lane < 16) ? static_cast<int>(vbyte & 0x0FU) : static_cast<int>(vbyte >> 4U);
        dot_part += q_reg[b] * (static_cast<float>(knib - 8) * kd);
        v_reg[b] = static_cast<float>(vnib - 8) * vd;
      } else if constexpr (DTYPE == GlobalKvKernelDtype::kK8V4) {
        const auto* kb = static_cast<const block_q8_0*>(k_global) + blk_base + b;
        const auto* vb = static_cast<const block_q4_0*>(v_global) + blk_base + b;
        const float kd = strata::gfx1101::math::sanitize_finite_f32(
            strata::gfx1101::cvt::f16_to_f32(ld_u16_safe(&kb->d)));
        const float vd = strata::gfx1101::math::sanitize_finite_f32(
            strata::gfx1101::cvt::f16_to_f32(ld_u16_safe(&vb->d)));
        const uint8_t vbyte = ld_stream_u8(&vb->qs[lane & 15]);
        const int vnib = (lane < 16) ? static_cast<int>(vbyte & 0x0FU) : static_cast<int>(vbyte >> 4U);
        dot_part += q_reg[b] * (static_cast<float>(ld_stream_i8(&kb->qs[lane])) * kd);
        v_reg[b] = static_cast<float>(vnib - 8) * vd;
      } else {
        const auto* kb = static_cast<const block_q4_1*>(k_global) + blk_base + b;
        const auto* vb = static_cast<const block_q4_1*>(v_global) + blk_base + b;
        const float kd = strata::gfx1101::math::sanitize_finite_f32(
            strata::gfx1101::cvt::f16_to_f32(ld_u16_safe(&kb->data.d)));
        const float km = strata::gfx1101::math::sanitize_finite_f32(
            strata::gfx1101::cvt::f16_to_f32(ld_u16_safe(&kb->data.m)));
        const float vd = strata::gfx1101::math::sanitize_finite_f32(
            strata::gfx1101::cvt::f16_to_f32(ld_u16_safe(&vb->data.d)));
        const float vm = strata::gfx1101::math::sanitize_finite_f32(
            strata::gfx1101::cvt::f16_to_f32(ld_u16_safe(&vb->data.m)));
        const uint8_t kbyte = ld_stream_u8(&kb->qs[lane & 15]);
        const uint8_t vbyte = ld_stream_u8(&vb->qs[lane & 15]);
        const int knib = (lane < 16) ? static_cast<int>(kbyte & 0x0FU) : static_cast<int>(kbyte >> 4U);
        const int vnib = (lane < 16) ? static_cast<int>(vbyte & 0x0FU) : static_cast<int>(vbyte >> 4U);
        dot_part += q_reg[b] * (static_cast<float>(knib) * kd + km);
        v_reg[b] = static_cast<float>(vnib) * vd + vm;
      }
    }

    const float score = wave32_reduce_sum(dot_part);
    if (!isfinite(score)) continue;
    const float m_new = fmaxf(m_max, score);
    const float alpha = safe_exp_diff(m_max, m_new);
    const float p = safe_exp_diff(score, m_new);
    l_sum = l_sum * alpha + p;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      acc[b] = (p > 0.0f)
                   ? (acc[b] * alpha + p * strata::gfx1101::math::sanitize_finite_f32(v_reg[b]))
                   : (acc[b] * alpha);
    }
    m_max = m_new;
  }

  const size_t split_head_idx = static_cast<size_t>(split_id) * NUM_Q_HEADS + qh;
  float* po = partial_out + split_head_idx * HEAD_DIM;
  po[lane] = acc[0];
  po[lane + 32] = acc[1];
  po[lane + 64] = acc[2];
  po[lane + 96] = acc[3];
  if (lane == 0) {
    partial_m[split_head_idx] = m_max;
    partial_l[split_head_idx] = (isfinite(l_sum) && l_sum > 0.0f) ? l_sum : 0.0f;
  }
}

template __global__ void glimmer_global_flashdecode_splitk_t<GlobalKvKernelDtype::kQ4_0>(
    const __half*, const void*, const void*, float*, float*, float*, int, int);
template __global__ void glimmer_global_flashdecode_splitk_t<GlobalKvKernelDtype::kQ4_1>(
    const __half*, const void*, const void*, float*, float*, float*, int, int);
template __global__ void glimmer_global_flashdecode_splitk_t<GlobalKvKernelDtype::kQ8_0>(
    const __half*, const void*, const void*, float*, float*, float*, int, int);
template __global__ void glimmer_global_flashdecode_splitk_t<GlobalKvKernelDtype::kK8V4>(
    const __half*, const void*, const void*, float*, float*, float*, int, int);

// ----------------------------------------------------------------------------
// 6. Split-K Combine + Fused Elementwise Sigmoid(gate_proj)
// Grid: (NUM_Q_HEADS, 1, 1), Block: (32, 1, 1)
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(32)
void glimmer_flashdecode_combine_gate(
    const float* __restrict__ partial_out,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    const __half* __restrict__ gate_in,
    __half* __restrict__ out,
    int num_splits) {
  if (num_splits <= 0) return;
  const int qh = blockIdx.x;
  const int lane = threadIdx.x;

  float m_global = -INFINITY;
  for (int s = 0; s < num_splits; ++s) {
    const size_t idx = static_cast<size_t>(s) * NUM_Q_HEADS + qh;
    if (partial_l[idx] > 0.0f && isfinite(partial_l[idx]) && isfinite(partial_m[idx])) {
      m_global = fmaxf(m_global, partial_m[idx]);
    }
  }

  float l_global = 0.0f;
  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  for (int s = 0; s < num_splits; ++s) {
    const size_t idx = static_cast<size_t>(s) * NUM_Q_HEADS + qh;
    const float ls = partial_l[idx];
    if (ls <= 0.0f || !isfinite(ls) || !isfinite(partial_m[idx])) continue;
    const float w = safe_exp_diff(partial_m[idx], m_global);
    l_global += ls * w;
    const float* po = partial_out + idx * HEAD_DIM;
    acc0 += strata::gfx1101::math::sanitize_finite_f32(po[lane]) * w;
    acc1 += strata::gfx1101::math::sanitize_finite_f32(po[lane + 32]) * w;
    acc2 += strata::gfx1101::math::sanitize_finite_f32(po[lane + 64]) * w;
    acc3 += strata::gfx1101::math::sanitize_finite_f32(po[lane + 96]) * w;
  }

  const float inv_l = (l_global > 0.0f && isfinite(l_global)) ? (1.0f / l_global) : 0.0f;
  const __half* gp = gate_in + static_cast<size_t>(qh) * HEAD_DIM;
  __half* op = out + static_cast<size_t>(qh) * HEAD_DIM;
  op[lane] = __float2half(acc0 * inv_l * fast_sigmoid(__half2float(gp[lane])));
  op[lane + 32] = __float2half(acc1 * inv_l * fast_sigmoid(__half2float(gp[lane + 32])));
  op[lane + 64] = __float2half(acc2 * inv_l * fast_sigmoid(__half2float(gp[lane + 64])));
  op[lane + 96] = __float2half(acc3 * inv_l * fast_sigmoid(__half2float(gp[lane + 96])));
}

// ----------------------------------------------------------------------------
// 7. LM-Head Final Logit Softcapping: 20.0 * tanh((logits * mult) / 20.0)
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256)
void glimmer_final_logit_softcap_kernel(
    float* __restrict__ logits,
    int vocab_size) {
  if (logits == nullptr || vocab_size <= 0) return;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= vocab_size) return;
  const float x = strata::gfx1101::math::sanitize_finite_f32(logits[idx]);
  constexpr float kPreFoldedSoftcapScale = OUTPUT_MULTIPLIER / FINAL_LOGIT_CAP;
  const float u = x * kPreFoldedSoftcapScale;
  if (u >= 10.0f) {
    logits[idx] = FINAL_LOGIT_CAP;
  } else if (u <= -10.0f) {
    logits[idx] = -FINAL_LOGIT_CAP;
  } else {
    const float e = strata::gfx1101::math::exp2_f32(-2.0f * u * 1.4426950408889634f);
    logits[idx] = FINAL_LOGIT_CAP * (2.0f / (1.0f + e) - 1.0f);
  }
}

// ============================================================================
// 5. Phase 4 KV-Stationary Split-K FlashDecoding (16:1 GQA -> 1x KV reads!)
// Grid: (NUM_KV_HEADS = 2, num_splits), Block: (512, 1, 1) = 16 Wave32 warps
// Each WG serves all 16 Q heads sharing 1 KV head; K/V loaded ONCE into LDS.
// num_splits = 30 -> 60 blocks = 100% CU fill on RX 7800 XT (60 CUs).
// Supports Q8_0, Q4_0, Q4_1, and asymmetric K8V4 (K=Q8_0, V=Q4_0).
// ============================================================================
template <GlobalKvKernelDtype DTYPE>
__global__ __launch_bounds__(512)
void glimmer_global_flashdecode_kvstat_splitk_t(
    const __half* __restrict__ q_in,
    const void* __restrict__ k_global,
    const void* __restrict__ v_global,
    const __half* __restrict__ gate_in,
    float* __restrict__ partial_out,
    float* __restrict__ partial_lse,
    __half* __restrict__ direct_out,
    int seq_len,
    int num_splits) {
  if (seq_len <= 0 || num_splits <= 0) return;

  const int kvh = blockIdx.x;
  const int split_id = blockIdx.y;
  const int warp_id = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int qh = kvh * GQA_GROUP + warp_id;

  const int64_t chunk = (static_cast<int64_t>(seq_len) + num_splits - 1) / num_splits;
  const int64_t t_start = static_cast<int64_t>(split_id) * chunk;
  const int64_t t_end = (t_start + chunk < static_cast<int64_t>(seq_len))
                            ? (t_start + chunk)
                            : static_cast<int64_t>(seq_len);

  // Wave s11p72: Double-buffered cooperative TILE_T=4 LDS staging (PAD_DIM=132, 8,448 B/WG)
  // All 512 threads cooperatively load 4 tokens x 128 dims (1 K + 1 V elem/thread), 8x fewer barriers.
  constexpr int TILE_T = 4;
  constexpr int PAD_DIM = HEAD_DIM + 4;  // +16 B bank-conflict padding for 32-bank LDS
  __shared__ float s_k[2][TILE_T][PAD_DIM];
  __shared__ float s_v[2][TILE_T][PAD_DIM];

  constexpr float kLog2E = strata::gfx1101::ext_wave5::kRcpLn2;
  constexpr float kLn2 = 0.69314718055994530942f;
  const __half* qp = q_in + static_cast<size_t>(qh) * HEAD_DIM;
  const float q_reg[4] = {
      strata::gfx1101::math::sanitize_finite_f32(__half2float(qp[lane])) * kLog2E,
      strata::gfx1101::math::sanitize_finite_f32(__half2float(qp[lane + 32])) * kLog2E,
      strata::gfx1101::math::sanitize_finite_f32(__half2float(qp[lane + 64])) * kLog2E,
      strata::gfx1101::math::sanitize_finite_f32(__half2float(qp[lane + 96])) * kLog2E,
  };

  const int tid = static_cast<int>(threadIdx.x);
  const int load_t = tid >> 7;
  const int load_b = (tid >> 5) & 3;
  const int load_lane = tid & 31;

  auto load_tile = [&](int buf_idx, int64_t tile_base) {
    const int64_t t_idx = tile_base + load_t;
    if (t_idx < t_end) {
      const size_t blk_base =
          (static_cast<size_t>(t_idx) * NUM_KV_HEADS + static_cast<size_t>(kvh)) * 4ULL +
          static_cast<size_t>(load_b);
      const int d_idx = load_b * 32 + load_lane;
      if constexpr (DTYPE == GlobalKvKernelDtype::kQ8_0) {
        const auto* kb = static_cast<const block_q8_0*>(k_global) + blk_base;
        const auto* vb = static_cast<const block_q8_0*>(v_global) + blk_base;
        const float kd = strata::gfx1101::math::sanitize_finite_f32(
            strata::gfx1101::cvt::f16_to_f32(ld_u16_safe(&kb->d)));
        const float vd = strata::gfx1101::math::sanitize_finite_f32(
            strata::gfx1101::cvt::f16_to_f32(ld_u16_safe(&vb->d)));
        s_k[buf_idx][load_t][d_idx] = static_cast<float>(ld_stream_i8(&kb->qs[load_lane])) * kd;
        s_v[buf_idx][load_t][d_idx] = static_cast<float>(ld_stream_i8(&vb->qs[load_lane])) * vd;
      } else if constexpr (DTYPE == GlobalKvKernelDtype::kK8V4) {
        const auto* kb = static_cast<const block_q8_0*>(k_global) + blk_base;
        const auto* vb = static_cast<const block_q4_0*>(v_global) + blk_base;
        const float kd = strata::gfx1101::math::sanitize_finite_f32(
            strata::gfx1101::cvt::f16_to_f32(ld_u16_safe(&kb->d)));
        const float vd = strata::gfx1101::math::sanitize_finite_f32(
            strata::gfx1101::cvt::f16_to_f32(ld_u16_safe(&vb->d)));
        s_k[buf_idx][load_t][d_idx] = static_cast<float>(ld_stream_i8(&kb->qs[load_lane])) * kd;
        const uint8_t vbyte = ld_stream_u8(&vb->qs[load_lane & 15]);
        const int vq = (load_lane < 16) ? static_cast<int>(vbyte & 0x0FU)
                                        : static_cast<int>((vbyte >> 4U) & 0x0FU);
        s_v[buf_idx][load_t][d_idx] = static_cast<float>(vq - 8) * vd;
      } else if constexpr (DTYPE == GlobalKvKernelDtype::kQ4_0) {
        const auto* kb = static_cast<const block_q4_0*>(k_global) + blk_base;
        const auto* vb = static_cast<const block_q4_0*>(v_global) + blk_base;
        const float kd = strata::gfx1101::math::sanitize_finite_f32(
            strata::gfx1101::cvt::f16_to_f32(ld_u16_safe(&kb->d)));
        const float vd = strata::gfx1101::math::sanitize_finite_f32(
            strata::gfx1101::cvt::f16_to_f32(ld_u16_safe(&vb->d)));
        const uint8_t kbyte = ld_stream_u8(&kb->qs[load_lane & 15]);
        const uint8_t vbyte = ld_stream_u8(&vb->qs[load_lane & 15]);
        const int kq = (load_lane < 16) ? static_cast<int>(kbyte & 0x0FU)
                                        : static_cast<int>((kbyte >> 4U) & 0x0FU);
        const int vq = (load_lane < 16) ? static_cast<int>(vbyte & 0x0FU)
                                        : static_cast<int>((vbyte >> 4U) & 0x0FU);
        s_k[buf_idx][load_t][d_idx] = static_cast<float>(kq - 8) * kd;
        s_v[buf_idx][load_t][d_idx] = static_cast<float>(vq - 8) * vd;
      } else {
        const auto* kb = static_cast<const block_q4_1*>(k_global) + blk_base;
        const auto* vb = static_cast<const block_q4_1*>(v_global) + blk_base;
        const float kd = strata::gfx1101::math::sanitize_finite_f32(
            strata::gfx1101::cvt::f16_to_f32(ld_u16_safe(&kb->data.d)));
        const float km = strata::gfx1101::math::sanitize_finite_f32(
            strata::gfx1101::cvt::f16_to_f32(ld_u16_safe(&kb->data.m)));
        const float vd = strata::gfx1101::math::sanitize_finite_f32(
            strata::gfx1101::cvt::f16_to_f32(ld_u16_safe(&vb->data.d)));
        const float vm = strata::gfx1101::math::sanitize_finite_f32(
            strata::gfx1101::cvt::f16_to_f32(ld_u16_safe(&vb->data.m)));
        const uint8_t kbyte = ld_stream_u8(&kb->qs[load_lane & 15]);
        const uint8_t vbyte = ld_stream_u8(&vb->qs[load_lane & 15]);
        const int kq = (load_lane < 16) ? static_cast<int>(kbyte & 0x0FU)
                                        : static_cast<int>((kbyte >> 4U) & 0x0FU);
        const int vq = (load_lane < 16) ? static_cast<int>(vbyte & 0x0FU)
                                        : static_cast<int>((vbyte >> 4U) & 0x0FU);
        s_k[buf_idx][load_t][d_idx] = static_cast<float>(kq) * kd + km;
        s_v[buf_idx][load_t][d_idx] = static_cast<float>(vq) * vd + vm;
      }
    }
  };

  float m_max = -INFINITY;
  float l_sum = 0.0f;
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  if (t_start < t_end) {
    int cur_buf = 0;
    load_tile(cur_buf, t_start);
    __syncthreads();

    for (int64_t tile_base = t_start; tile_base < t_end; tile_base += TILE_T) {
      const int next_buf = cur_buf ^ 1;
      if (tile_base + TILE_T < t_end) {
        load_tile(next_buf, tile_base + TILE_T);
      }
      const int valid_t = static_cast<int>(
          (t_end - tile_base < TILE_T) ? (t_end - tile_base) : TILE_T);
#pragma unroll
      for (int tt = 0; tt < TILE_T; ++tt) {
        if (tt >= valid_t) break;
        const float* sk = s_k[cur_buf][tt];
        const float* sv = s_v[cur_buf][tt];
        float dot_part = q_reg[0] * sk[lane] + q_reg[1] * sk[lane + 32] +
                         q_reg[2] * sk[lane + 64] + q_reg[3] * sk[lane + 96];
        const float score = strata::gfx1101::wave32::reduce_sum_f32(dot_part);
        if (isfinite(score)) {
          const float m_new = (score > m_max) ? score : m_max;
          const float d_old = m_max - m_new;
          const float d_cur = score - m_new;
          const float alpha =
              (isfinite(d_old) && d_old > -126.0f) ? strata::gfx1101::math::exp2_f32(d_old) : 0.0f;
          const float beta =
              (isfinite(d_cur) && d_cur > -126.0f) ? strata::gfx1101::math::exp2_f32(d_cur) : 0.0f;
          l_sum = l_sum * alpha + beta;
          m_max = m_new;
          acc[0] *= alpha;
          acc[1] *= alpha;
          acc[2] *= alpha;
          acc[3] *= alpha;
          if (beta > 0.0f) {
            acc[0] += beta * strata::gfx1101::math::sanitize_finite_f32(sv[lane]);
            acc[1] += beta * strata::gfx1101::math::sanitize_finite_f32(sv[lane + 32]);
            acc[2] += beta * strata::gfx1101::math::sanitize_finite_f32(sv[lane + 64]);
            acc[3] += beta * strata::gfx1101::math::sanitize_finite_f32(sv[lane + 96]);
          }
        }
      }
      if (tile_base + TILE_T < t_end) {
        __syncthreads();
      }
      cur_buf = next_buf;
    }
  }

  if (num_splits == 1 && direct_out != nullptr && gate_in != nullptr) {
    const float inv_l = (l_sum > 0.0f && isfinite(l_sum)) ? (1.0f / l_sum) : 0.0f;
    const __half* gp = gate_in + static_cast<size_t>(qh) * HEAD_DIM;
    __half* op = direct_out + static_cast<size_t>(qh) * HEAD_DIM;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      const int idx = b * 32 + lane;
      const float g = strata::gfx1101::math::safe_sigmoid_f32(__half2float(gp[idx]));
      op[idx] = __float2half((acc[b] * inv_l) * g);
    }
    return;
  }

  const float inv_l = (l_sum > 0.0f && isfinite(l_sum)) ? (1.0f / l_sum) : 0.0f;
  float* po = partial_out +
              (static_cast<size_t>(split_id) * NUM_Q_HEADS + static_cast<size_t>(qh)) * HEAD_DIM;
  po[lane] = acc[0] * inv_l;
  po[lane + 32] = acc[1] * inv_l;
  po[lane + 64] = acc[2] * inv_l;
  po[lane + 96] = acc[3] * inv_l;
  if (lane == 0) {
    const float lse = (l_sum > 0.0f) ? (m_max * kLn2 + logf(l_sum)) : -1e30f;
    partial_lse[static_cast<size_t>(split_id) * NUM_Q_HEADS + static_cast<size_t>(qh)] =
        (l_sum > 0.0f && isfinite(lse)) ? lse : -1e30f;
  }
}

__global__ __launch_bounds__(32)
void glimmer_flashdecode_lse_combine_gate(
    const float* __restrict__ partial_out,
    const float* __restrict__ partial_lse,
    const __half* __restrict__ gate_in,
    __half* __restrict__ out,
    int num_splits,
    const float* __restrict__ sink_logits = nullptr) {
  if (num_splits <= 0) return;
  const int qh = blockIdx.x;
  const int lane = threadIdx.x;
  float lse_max = -INFINITY;
  bool any_valid = false;
  for (int s = 0; s < num_splits; ++s) {
    const float v = partial_lse[static_cast<size_t>(s) * NUM_Q_HEADS + static_cast<size_t>(qh)];
    if (!isfinite(v) || v <= -1e29f) continue;
    if (!any_valid || v > lse_max) {
      lse_max = v;
      any_valid = true;
    }
  }
  float denom = 0.0f;
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  if (any_valid) {
    for (int s = 0; s < num_splits; ++s) {
      const float lse = partial_lse[static_cast<size_t>(s) * NUM_Q_HEADS + static_cast<size_t>(qh)];
      if (!isfinite(lse) || lse <= -1e29f) continue;
      const float diff = lse - lse_max;
      const float w = (isfinite(diff) && diff > -88.0f) ? exp2f(diff * 1.4426950408889634f) : 0.0f;
      denom += w;
      const float* po =
          partial_out + (static_cast<size_t>(s) * NUM_Q_HEADS + static_cast<size_t>(qh)) * HEAD_DIM;
      acc[0] += w * strata::gfx1101::math::sanitize_finite_f32(po[lane]);
      acc[1] += w * strata::gfx1101::math::sanitize_finite_f32(po[lane + 32]);
      acc[2] += w * strata::gfx1101::math::sanitize_finite_f32(po[lane + 64]);
      acc[3] += w * strata::gfx1101::math::sanitize_finite_f32(po[lane + 96]);
    }
  }
  float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
  if (sink_logits != nullptr && any_valid && denom > 0.0f) {
    const float lse_final = lse_max + logf(denom);
    const auto sink_st = strata::gfx1101::ext_kernels::fold_attention_sink_log2(
        lse_final * 1.4426950408889634f, 1.0f, sink_logits[qh]);
    const float sink_scale = (sink_st.row_sum > 0.0f) ? (sink_st.acc_scale / sink_st.row_sum) : 1.0f;
    inv_d *= sink_scale;
  }
  const __half* gp = gate_in + static_cast<size_t>(qh) * HEAD_DIM;
  __half* op = out + static_cast<size_t>(qh) * HEAD_DIM;
#pragma unroll
  for (int b = 0; b < 4; ++b) {
    const int idx = b * 32 + lane;
    const float g = strata::gfx1101::math::safe_sigmoid_f32(__half2float(gp[idx]));
    op[idx] = __float2half((acc[b] * inv_d) * g);
  }
}


// ============================================================================
// 8. Phase 5 Dedicated 39-Layer SWA 4096-Slot Ring FlashDecoding (gfx1101)
// Grid: (NUM_KV_HEADS=2, num_splits, 1), Block: (512, 1, 1) = 16 Wave32 warps
// LDS: 4,352 B/WG (double-buffered FP16 K/V, TILE_T=4, +8 half padding)
// ============================================================================
static constexpr uint32_t SWA_RING_4096 = 4096U;
static constexpr uint32_t SWA_RING_4096_MASK = SWA_RING_4096 - 1U;
static_assert((SWA_RING_4096 & SWA_RING_4096_MASK) == 0U);

__global__ __launch_bounds__(512, 2)
void glimmer_swa_ring_flashdecode_gfx1101(
    const __half* __restrict__ q_in,
    const __half* __restrict__ gate_in,
    const __half* __restrict__ k_ring,
    const __half* __restrict__ v_ring,
    float* __restrict__ partial_out,
    float* __restrict__ partial_lse,
    __half* __restrict__ direct_out,
    int seq_len,
    int num_splits) {
  if (seq_len <= 0 || num_splits <= 0) return;

  constexpr int TILE_T = 4;
  constexpr float kLog2E = strata::gfx1101::ext_wave5::kRcpLn2;
  constexpr float kLn2 = 0.69314718055994530942f;

  const int kvh = static_cast<int>(blockIdx.x);
  const int split_id = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int qh = kvh * GQA_GROUP + warp_id;

  const int win_len = (seq_len < SWA_WINDOW) ? seq_len : SWA_WINDOW;
  const int win_start_pos = seq_len - win_len;
  const int64_t chunk64 = (static_cast<int64_t>(win_len) + num_splits - 1) / num_splits;
  const int64_t t_begin64 = static_cast<int64_t>(split_id) * chunk64;
  const int t_begin = (t_begin64 < win_len) ? static_cast<int>(t_begin64) : win_len;
  const int t_end = (t_begin64 + chunk64 < win_len) ? static_cast<int>(t_begin64 + chunk64) : win_len;

  if (t_begin >= t_end) {
    if (num_splits > 1 && partial_out != nullptr && partial_lse != nullptr) {
      const size_t sh = static_cast<size_t>(split_id) * NUM_Q_HEADS + static_cast<size_t>(qh);
      float* po = partial_out + sh * HEAD_DIM;
      po[lane] = 0.0f;
      po[lane + 32] = 0.0f;
      po[lane + 64] = 0.0f;
      po[lane + 96] = 0.0f;
      if (lane == 0) partial_lse[sh] = -1e30f;
    }
    return;
  }

  __shared__ __half s_k[2][TILE_T * HEAD_DIM];
  __shared__ __half s_v[2][TILE_T * HEAD_DIM];

  const __half* qp = q_in + static_cast<size_t>(qh) * HEAD_DIM;
  const float q0 = strata::gfx1101::math::sanitize_finite_f32(__half2float(qp[lane])) * kLog2E;
  const float q1 = strata::gfx1101::math::sanitize_finite_f32(__half2float(qp[lane + 32])) * kLog2E;
  const float q2 = strata::gfx1101::math::sanitize_finite_f32(__half2float(qp[lane + 64])) * kLog2E;
  const float q3 = strata::gfx1101::math::sanitize_finite_f32(__half2float(qp[lane + 96])) * kLog2E;

  const int load_t = tid >> 7;
  const int load_d = tid & 127;
  const uint32_t load_swz = strata::gfx1101::ext_wave5::swizzled_fp16_lds_offset(
      static_cast<uint32_t>(load_t), static_cast<uint32_t>(load_d),
      static_cast<uint32_t>(HEAD_DIM));

  auto load_tile = [&](int buf, int t_tile_base) {
    const int t_rel = t_tile_base + load_t;
    if (t_rel < t_end) {
      const uint32_t slot = static_cast<uint32_t>(win_start_pos + t_rel) & SWA_RING_4096_MASK;
      const size_t off =
          (static_cast<size_t>(slot) * NUM_KV_HEADS + static_cast<size_t>(kvh)) * HEAD_DIM + load_d;
      s_k[buf][load_swz] = k_ring[off];
      s_v[buf][load_swz] = v_ring[off];
    } else {
      s_k[buf][load_swz] = __float2half(0.0f);
      s_v[buf][load_swz] = __float2half(0.0f);
    }
  };

  load_tile(0, t_begin);
  strata::gfx1101::isa::lds_barrier();

  float m_max = -INFINITY;
  float l_sum = 0.0f;
  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

  const int num_tiles = (t_end - t_begin + TILE_T - 1) / TILE_T;
  for (int tile_idx = 0; tile_idx < num_tiles; ++tile_idx) {
    const int cur = tile_idx & 1;
    const int nxt = cur ^ 1;
    const int t_tile_base = t_begin + tile_idx * TILE_T;
    if (tile_idx + 1 < num_tiles) {
      load_tile(nxt, t_tile_base + TILE_T);
    }
    const int valid_t = (t_end - t_tile_base < TILE_T) ? (t_end - t_tile_base) : TILE_T;
#pragma unroll
    for (int st = 0; st < TILE_T; ++st) {
      if (st >= valid_t) break;
      const uint32_t o0 = strata::gfx1101::ext_wave5::swizzled_fp16_lds_offset(
          static_cast<uint32_t>(st), static_cast<uint32_t>(lane), static_cast<uint32_t>(HEAD_DIM));
      const uint32_t o1 = strata::gfx1101::ext_wave5::swizzled_fp16_lds_offset(
          static_cast<uint32_t>(st), static_cast<uint32_t>(lane + 32), static_cast<uint32_t>(HEAD_DIM));
      const uint32_t o2 = strata::gfx1101::ext_wave5::swizzled_fp16_lds_offset(
          static_cast<uint32_t>(st), static_cast<uint32_t>(lane + 64), static_cast<uint32_t>(HEAD_DIM));
      const uint32_t o3 = strata::gfx1101::ext_wave5::swizzled_fp16_lds_offset(
          static_cast<uint32_t>(st), static_cast<uint32_t>(lane + 96), static_cast<uint32_t>(HEAD_DIM));
      const __half* kp = s_k[cur];
      const __half* vp = s_v[cur];
      const float dot_part =
          q0 * strata::gfx1101::math::sanitize_finite_f32(__half2float(kp[o0])) +
          q1 * strata::gfx1101::math::sanitize_finite_f32(__half2float(kp[o1])) +
          q2 * strata::gfx1101::math::sanitize_finite_f32(__half2float(kp[o2])) +
          q3 * strata::gfx1101::math::sanitize_finite_f32(__half2float(kp[o3]));
      const float score = wave32_reduce_sum(dot_part);
      if (!isfinite(score)) continue;
      const float m_new = fmaxf(m_max, score);
      const float d_old = m_max - m_new;
      const float d_cur = score - m_new;
      const float alpha =
          (isfinite(d_old) && d_old > -126.0f) ? strata::gfx1101::math::exp2_f32(d_old) : 0.0f;
      const float beta =
          (isfinite(d_cur) && d_cur > -126.0f) ? strata::gfx1101::math::exp2_f32(d_cur) : 0.0f;
      l_sum = l_sum * alpha + beta;
      m_max = m_new;
      acc0 *= alpha;
      acc1 *= alpha;
      acc2 *= alpha;
      acc3 *= alpha;
      if (beta > 0.0f) {
        acc0 += beta * strata::gfx1101::math::sanitize_finite_f32(__half2float(vp[o0]));
        acc1 += beta * strata::gfx1101::math::sanitize_finite_f32(__half2float(vp[o1]));
        acc2 += beta * strata::gfx1101::math::sanitize_finite_f32(__half2float(vp[o2]));
        acc3 += beta * strata::gfx1101::math::sanitize_finite_f32(__half2float(vp[o3]));
      }
    }
    if (tile_idx + 1 < num_tiles) {
      strata::gfx1101::isa::lds_barrier();
    }
  }

  const float inv_l = (l_sum > 0.0f && isfinite(l_sum)) ? (1.0f / l_sum) : 0.0f;
  if (num_splits == 1 && direct_out != nullptr && gate_in != nullptr) {
    const __half* gp = gate_in + static_cast<size_t>(qh) * HEAD_DIM;
    __half* op = direct_out + static_cast<size_t>(qh) * HEAD_DIM;
    op[lane]      = __float2half((acc0 * inv_l) * fast_sigmoid(__half2float(gp[lane])));
    op[lane + 32] = __float2half((acc1 * inv_l) * fast_sigmoid(__half2float(gp[lane + 32])));
    op[lane + 64] = __float2half((acc2 * inv_l) * fast_sigmoid(__half2float(gp[lane + 64])));
    op[lane + 96] = __float2half((acc3 * inv_l) * fast_sigmoid(__half2float(gp[lane + 96])));
    return;
  }

  const size_t sh = static_cast<size_t>(split_id) * NUM_Q_HEADS + static_cast<size_t>(qh);
  float* po = partial_out + sh * HEAD_DIM;
  po[lane] = acc0 * inv_l;
  po[lane + 32] = acc1 * inv_l;
  po[lane + 64] = acc2 * inv_l;
  po[lane + 96] = acc3 * inv_l;
  if (lane == 0) {
    const float lse = (l_sum > 0.0f) ? (m_max * kLn2 + logf(l_sum)) : -1e30f;
    partial_lse[sh] = (l_sum > 0.0f && isfinite(lse)) ? lse : -1e30f;
  }
}

// ============================================================================
// Phase 6: TURBO3_0 FlashDecode & 2-Stage Cascade LSE Combiner (gfx1101)
// ============================================================================

struct alignas(4) Turbo3HeadBlock {
  uint8_t pq2[HEAD_DIM / 4];           // 32 B: 2-bit packed PolarQuant codes
  uint16_t pq_scale_f16;               // 2 B
  uint16_t pq_zero_f16;                // 2 B
  uint32_t qjl_signs[HEAD_DIM / 32];   // 16 B: 1-bit QJL sign sketch
  uint16_t qjl_norm_f16;               // 2 B
  uint16_t reserved;                   // 2 B
};
static_assert(sizeof(Turbo3HeadBlock) == 56U);

__device__ __forceinline__ void wave32_fwht128_f32(float (&v)[4]) {
  {
    const float a0 = v[0] + v[1];
    const float a1 = v[0] - v[1];
    const float a2 = v[2] + v[3];
    const float a3 = v[2] - v[3];
    v[0] = a0 + a2;
    v[1] = a1 + a3;
    v[2] = a0 - a2;
    v[3] = a1 - a3;
  }
#pragma unroll
  for (int mask = 1; mask < 32; mask <<= 1) {
    const bool upper = ((threadIdx.x & mask) != 0);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float other = __shfl_xor(v[i], mask, WAVE_SIZE);
      v[i] = upper ? (other - v[i]) : (v[i] + other);
    }
  }
  constexpr float kInvSqrt128 = 0.08838834764831845f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    v[i] = strata::gfx1101::math::sanitize_finite_f32(v[i] * kInvSqrt128);
  }
}

__device__ __forceinline__ float turbo3_dequant_elem(
    const Turbo3HeadBlock* blk,
    float pq_scale,
    float pq_zero,
    float qjl_norm,
    int elem_idx) {
  const uint8_t packed = ld_stream_u8(&blk->pq2[elem_idx >> 2]);
  const uint32_t code2 = (static_cast<uint32_t>(packed) >> ((elem_idx & 3) * 2)) & 3U;
  const float pq_val = fmaf(static_cast<float>(code2), pq_scale, pq_zero);

  const uint32_t word = blk->qjl_signs[elem_idx >> 5];
  const float sgn = ((word & (1U << (elem_idx & 31))) != 0U) ? 1.0f : -1.0f;
  constexpr float kQjlCoeff = 0.110802175f;
  return strata::gfx1101::math::sanitize_finite_f32(fmaf(sgn * qjl_norm, kQjlCoeff, pq_val));
}

// 9. Phase 6 Global FlashDecode over TURBO3_0 (FWHT + 2-bit PolarQuant + 1-bit QJL)
__global__ __launch_bounds__(32)
void glimmer_global_flashdecode_turbo3_gfx1101(
    const __half* __restrict__ q_in,
    const Turbo3HeadBlock* __restrict__ k_turbo3,
    const Turbo3HeadBlock* __restrict__ v_turbo3,
    float* __restrict__ partial_out,
    float* __restrict__ partial_lse,
    int seq_len,
    int num_splits) {
  if (seq_len <= 0 || num_splits <= 0 || q_in == nullptr ||
      k_turbo3 == nullptr || v_turbo3 == nullptr ||
      partial_out == nullptr || partial_lse == nullptr) {
    return;
  }

  const int qh = static_cast<int>(blockIdx.x);
  const int split_id = static_cast<int>(blockIdx.y);
  const int lane = static_cast<int>(threadIdx.x);
  const int kvh = qh / GQA_GROUP;

  const int64_t chunk = (static_cast<int64_t>(seq_len) + num_splits - 1) / num_splits;
  const int64_t t_start = static_cast<int64_t>(split_id) * chunk;
  const int64_t t_end = (t_start + chunk < static_cast<int64_t>(seq_len))
                            ? (t_start + chunk)
                            : static_cast<int64_t>(seq_len);

  const size_t sh = static_cast<size_t>(split_id) * NUM_Q_HEADS + static_cast<size_t>(qh);
  if (t_start >= t_end) {
    float* po = partial_out + sh * HEAD_DIM;
    po[lane] = 0.0f;
    po[lane + 32] = 0.0f;
    po[lane + 64] = 0.0f;
    po[lane + 96] = 0.0f;
    if (lane == 0) partial_lse[sh] = -1e30f;
    return;
  }

  const __half* qp = q_in + static_cast<size_t>(qh) * HEAD_DIM;
  float q_rot[4] = {
      strata::gfx1101::math::sanitize_finite_f32(__half2float(qp[lane])),
      strata::gfx1101::math::sanitize_finite_f32(__half2float(qp[lane + 32])),
      strata::gfx1101::math::sanitize_finite_f32(__half2float(qp[lane + 64])),
      strata::gfx1101::math::sanitize_finite_f32(__half2float(qp[lane + 96])),
  };
  wave32_fwht128_f32(q_rot);

  float m_max = -INFINITY;
  float l_sum = 0.0f;
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  constexpr float kLog2E = 1.4426950408889634f;

  for (int64_t t = t_start; t < t_end; ++t) {
    const size_t kv_idx = static_cast<size_t>(t) * NUM_KV_HEADS + static_cast<size_t>(kvh);
    const Turbo3HeadBlock* kb = k_turbo3 + kv_idx;
    const Turbo3HeadBlock* vb = v_turbo3 + kv_idx;

    const float k_sc = strata::gfx1101::math::sanitize_finite_f32(
        strata::gfx1101::cvt::f16_to_f32(ld_u16_safe(&kb->pq_scale_f16)));
    const float k_zr = strata::gfx1101::math::sanitize_finite_f32(
        strata::gfx1101::cvt::f16_to_f32(ld_u16_safe(&kb->pq_zero_f16)));
    const float k_qn = strata::gfx1101::math::sanitize_finite_f32(
        strata::gfx1101::cvt::f16_to_f32(ld_u16_safe(&kb->qjl_norm_f16)));

    const float v_sc = strata::gfx1101::math::sanitize_finite_f32(
        strata::gfx1101::cvt::f16_to_f32(ld_u16_safe(&vb->pq_scale_f16)));
    const float v_zr = strata::gfx1101::math::sanitize_finite_f32(
        strata::gfx1101::cvt::f16_to_f32(ld_u16_safe(&vb->pq_zero_f16)));
    const float v_qn = strata::gfx1101::math::sanitize_finite_f32(
        strata::gfx1101::cvt::f16_to_f32(ld_u16_safe(&vb->qjl_norm_f16)));

    float dot_part = 0.0f;
    float v_reg[4];
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      const int e = lane + b * 32;
      const float k_val = turbo3_dequant_elem(kb, k_sc, k_zr, k_qn, e);
      dot_part = fmaf(q_rot[b], k_val, dot_part);
      v_reg[b] = turbo3_dequant_elem(vb, v_sc, v_zr, v_qn, e);
    }

    const float score = wave32_reduce_sum(dot_part);
    if (!isfinite(score)) continue;
    const float m_new = fmaxf(m_max, score);
    const float d_old = m_max - m_new;
    const float d_cur = score - m_new;
    const float alpha = (isfinite(d_old) && d_old > -126.0f) ? exp2f(d_old * kLog2E) : 0.0f;
    const float beta = (isfinite(d_cur) && d_cur > -126.0f) ? exp2f(d_cur * kLog2E) : 0.0f;
    l_sum = fmaf(l_sum, alpha, beta);
    m_max = m_new;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      acc[b] = fmaf(acc[b], alpha, beta * v_reg[b]);
    }
  }

  const float inv_l = (l_sum > 0.0f && isfinite(l_sum)) ? (1.0f / l_sum) : 0.0f;
  float* po = partial_out + sh * HEAD_DIM;
  po[lane] = strata::gfx1101::math::sanitize_finite_f32(acc[0] * inv_l);
  po[lane + 32] = strata::gfx1101::math::sanitize_finite_f32(acc[1] * inv_l);
  po[lane + 64] = strata::gfx1101::math::sanitize_finite_f32(acc[2] * inv_l);
  po[lane + 96] = strata::gfx1101::math::sanitize_finite_f32(acc[3] * inv_l);
  if (lane == 0) {
    const float lse = (l_sum > 0.0f) ? (m_max + logf(l_sum)) : -1e30f;
    partial_lse[sh] = (l_sum > 0.0f && isfinite(lse)) ? lse : -1e30f;
  }
}

// 10. Phase 6 2-Stage Cascade Prefix + Suffix LSE Combiner (gfx1101)
// FlashInfer numerically stable LSE merge with empty-stage (-inf/0) guards
// and optional per-head sigmoid(gate_in) fusion.
// Grid: (NUM_Q_HEADS, 1, 1), Block: (32, 1, 1)
__global__ __launch_bounds__(32)
void glimmer_cascade_lse_combine_gfx1101(
    const float* __restrict__ prefix_out,   // [NUM_Q_HEADS, HEAD_DIM]
    const float* __restrict__ prefix_lse,   // [NUM_Q_HEADS]
    const float* __restrict__ suffix_out,   // [NUM_Q_HEADS, HEAD_DIM]
    const float* __restrict__ suffix_lse,   // [NUM_Q_HEADS]
    const __half* __restrict__ gate_in,     // optional [NUM_Q_HEADS, HEAD_DIM]
    __half* __restrict__ merged_out,        // [NUM_Q_HEADS, HEAD_DIM]
    float* __restrict__ merged_lse,         // optional [NUM_Q_HEADS]
    const float* __restrict__ sink_logits = nullptr) {
  if (prefix_out == nullptr || prefix_lse == nullptr ||
      suffix_out == nullptr || suffix_lse == nullptr || merged_out == nullptr) {
    return;
  }

  const int qh = static_cast<int>(blockIdx.x);
  const int lane = static_cast<int>(threadIdx.x);
  const float sp = prefix_lse[qh];
  const float ss = suffix_lse[qh];
  const bool valid_p = isfinite(sp) && (sp > -1e29f);
  const bool valid_s = isfinite(ss) && (ss > -1e29f);

  float wp = 0.0f;
  float ws = 0.0f;
  float out_lse = -INFINITY;
  if (valid_p && valid_s) {
    const float smax = fmaxf(sp, ss);
    const float dp = sp - smax;
    const float ds = ss - smax;
    const float ep = (isfinite(dp) && dp > -88.0f) ? exp2f(dp * 1.4426950408889634f) : 0.0f;
    const float es = (isfinite(ds) && ds > -88.0f) ? exp2f(ds * 1.4426950408889634f) : 0.0f;
    const float d_sum = ep + es;
    if (d_sum > 0.0f && isfinite(d_sum)) {
      wp = ep / d_sum;
      ws = es / d_sum;
      out_lse = smax + logf(d_sum);
    }
  } else if (valid_p) {
    wp = 1.0f;
    out_lse = sp;
  } else if (valid_s) {
    ws = 1.0f;
    out_lse = ss;
  }

  if (sink_logits != nullptr && isfinite(out_lse)) {
    const auto sink_st = strata::gfx1101::ext_kernels::fold_attention_sink_log2(
        out_lse * 1.4426950408889634f, 1.0f, sink_logits[qh]);
    const float sink_scale = (sink_st.row_sum > 0.0f) ? (sink_st.acc_scale / sink_st.row_sum) : 1.0f;
    wp *= sink_scale;
    ws *= sink_scale;
  }
  const size_t base = static_cast<size_t>(qh) * HEAD_DIM;
  const float* po = prefix_out + base;
  const float* so = suffix_out + base;
  __half* mo = merged_out + base;
  const __half* gp = (gate_in != nullptr) ? (gate_in + base) : nullptr;

#pragma unroll
  for (int b = 0; b < 4; ++b) {
    const int e = lane + b * 32;
    const float pv = strata::gfx1101::math::sanitize_finite_f32(po[e]);
    const float sv = strata::gfx1101::math::sanitize_finite_f32(so[e]);
    float m = fmaf(wp, pv, ws * sv);
    if (gp != nullptr) {
      m *= fast_sigmoid(__half2float(gp[e]));
    }
    mo[e] = __float2half(strata::gfx1101::math::sanitize_finite_f32(m));
  }
  if (lane == 0 && merged_lse != nullptr) {
    merged_lse[qh] = out_lse;
  }
}

// ============================================================================
// 11. Phase 7 M=16 Tree-Speculative Masked Attention (gfx1101, Wave32)
// Each draft tree node i in [0..tree_nodes-1] (<= 16) attends to:
//   - all committed KV positions [0..committed_len-1] (or SWA window tail), AND
//   - only those tree KV nodes j where ((tree_mask[i] >> j) & 1U) != 0U.
// Grid:  (NUM_Q_HEADS, tree_nodes, 1) -> 512 Wave32 blocks at M=16
// Block: (32, 1, 1)
// ============================================================================
__global__ __launch_bounds__(32)
void glimmer_tree_verify_mask_attn_gfx1101(
    const __half* __restrict__ q_tree,           // [tree_nodes, NUM_Q_HEADS, HEAD_DIM]
    const __half* __restrict__ k_committed_fp16, // [committed_len, NUM_KV_HEADS, HEAD_DIM] (nullable if 0)
    const __half* __restrict__ v_committed_fp16, // [committed_len, NUM_KV_HEADS, HEAD_DIM] (nullable if 0)
    const __half* __restrict__ k_tree_fp16,      // [tree_nodes, NUM_KV_HEADS, HEAD_DIM]
    const __half* __restrict__ v_tree_fp16,      // [tree_nodes, NUM_KV_HEADS, HEAD_DIM]
    const uint16_t* __restrict__ tree_mask,      // [16] bitmask: bit j == 1 iff node i attends to node j
    const __half* __restrict__ gate_tree,        // optional [tree_nodes, NUM_Q_HEADS, HEAD_DIM]
    __half* __restrict__ out_tree,               // [tree_nodes, NUM_Q_HEADS, HEAD_DIM]
    int committed_len,
    int tree_nodes,
    int swa_window) {
  if (tree_nodes <= 0 || tree_nodes > 16 || committed_len < 0 ||
      q_tree == nullptr || k_tree_fp16 == nullptr || v_tree_fp16 == nullptr ||
      tree_mask == nullptr || out_tree == nullptr) {
    return;
  }

  const int qh = static_cast<int>(blockIdx.x);
  const int node_idx = static_cast<int>(blockIdx.y);
  const int lane = static_cast<int>(threadIdx.x);
  if (qh >= NUM_Q_HEADS || node_idx >= tree_nodes) return;

  const int kvh = qh / GQA_GROUP;
  const uint16_t ancestor_mask = tree_mask[node_idx];

  const size_t q_off =
      (static_cast<size_t>(node_idx) * NUM_Q_HEADS + static_cast<size_t>(qh)) * HEAD_DIM;
  const __half* qp = q_tree + q_off;
  const float q0 = strata::gfx1101::math::sanitize_finite_f32(__half2float(qp[lane]));
  const float q1 = strata::gfx1101::math::sanitize_finite_f32(__half2float(qp[lane + 32]));
  const float q2 = strata::gfx1101::math::sanitize_finite_f32(__half2float(qp[lane + 64]));
  const float q3 = strata::gfx1101::math::sanitize_finite_f32(__half2float(qp[lane + 96]));

  float m_max = -INFINITY;
  float l_sum = 0.0f;
  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

  // Stage A: Committed KV prefix (optionally bounded by SWA window)
  if (committed_len > 0 && k_committed_fp16 != nullptr && v_committed_fp16 != nullptr) {
    const auto kv_bounds = strata::gfx1101::ext_kernels::compute_reverse_causal_bounds(
        /*m_block=*/committed_len, /*k_block_m=*/1, /*k_block_n=*/1,
        /*sq=*/committed_len + 1, /*sk=*/committed_len,
        /*window_left=*/(swa_window > 0) ? swa_window : -1, /*window_right=*/0,
        /*is_local=*/(swa_window > 0));
    const int t_start = (kv_bounds.n_block_min > 0) ? kv_bounds.n_block_min : 0;
    const int t_limit = (kv_bounds.n_block_max < committed_len) ? kv_bounds.n_block_max : committed_len;
    for (int t = t_start; t < t_limit; ++t) {
      const size_t kv_off =
          (static_cast<size_t>(t) * NUM_KV_HEADS + static_cast<size_t>(kvh)) * HEAD_DIM;
      const __half* kp = k_committed_fp16 + kv_off;
      const __half* vp = v_committed_fp16 + kv_off;

      const float dot_part =
          q0 * strata::gfx1101::math::sanitize_finite_f32(__half2float(kp[lane])) +
          q1 * strata::gfx1101::math::sanitize_finite_f32(__half2float(kp[lane + 32])) +
          q2 * strata::gfx1101::math::sanitize_finite_f32(__half2float(kp[lane + 64])) +
          q3 * strata::gfx1101::math::sanitize_finite_f32(__half2float(kp[lane + 96]));
      const float score = wave32_reduce_sum(dot_part);
      if (!isfinite(score)) continue;

      const float m_new = fmaxf(m_max, score);
      const float alpha = safe_exp_diff(m_max, m_new);
      const float p = safe_exp_diff(score, m_new);
      l_sum = fmaf(l_sum, alpha, p);
      acc0 = fmaf(acc0, alpha, p * strata::gfx1101::math::sanitize_finite_f32(__half2float(vp[lane])));
      acc1 = fmaf(acc1, alpha, p * strata::gfx1101::math::sanitize_finite_f32(__half2float(vp[lane + 32])));
      acc2 = fmaf(acc2, alpha, p * strata::gfx1101::math::sanitize_finite_f32(__half2float(vp[lane + 64])));
      acc3 = fmaf(acc3, alpha, p * strata::gfx1101::math::sanitize_finite_f32(__half2float(vp[lane + 96])));
      m_max = m_new;
    }
  }

  // Stage B: Masked Tree-Draft KV nodes (attend only if bit j is set in tree_mask[node_idx])
  for (int j = 0; j < tree_nodes; ++j) {
    if (((ancestor_mask >> j) & 1U) == 0U) continue;
    const size_t kv_off =
        (static_cast<size_t>(j) * NUM_KV_HEADS + static_cast<size_t>(kvh)) * HEAD_DIM;
    const __half* kp = k_tree_fp16 + kv_off;
    const __half* vp = v_tree_fp16 + kv_off;

    const float dot_part =
        q0 * strata::gfx1101::math::sanitize_finite_f32(__half2float(kp[lane])) +
        q1 * strata::gfx1101::math::sanitize_finite_f32(__half2float(kp[lane + 32])) +
        q2 * strata::gfx1101::math::sanitize_finite_f32(__half2float(kp[lane + 64])) +
        q3 * strata::gfx1101::math::sanitize_finite_f32(__half2float(kp[lane + 96]));
    const float score = wave32_reduce_sum(dot_part);
    if (!isfinite(score)) continue;

    const float m_new = fmaxf(m_max, score);
    const float alpha = safe_exp_diff(m_max, m_new);
    const float p = safe_exp_diff(score, m_new);
    l_sum = fmaf(l_sum, alpha, p);
    acc0 = fmaf(acc0, alpha, p * strata::gfx1101::math::sanitize_finite_f32(__half2float(vp[lane])));
    acc1 = fmaf(acc1, alpha, p * strata::gfx1101::math::sanitize_finite_f32(__half2float(vp[lane + 32])));
    acc2 = fmaf(acc2, alpha, p * strata::gfx1101::math::sanitize_finite_f32(__half2float(vp[lane + 64])));
    acc3 = fmaf(acc3, alpha, p * strata::gfx1101::math::sanitize_finite_f32(__half2float(vp[lane + 96])));
    m_max = m_new;
  }

  const float inv_l = (l_sum > 0.0f && isfinite(l_sum)) ? (1.0f / l_sum) : 0.0f;
  __half* op = out_tree + q_off;
  if (gate_tree != nullptr) {
    const __half* gp = gate_tree + q_off;
    op[lane]      = __float2half(strata::gfx1101::math::sanitize_finite_f32((acc0 * inv_l) * fast_sigmoid(__half2float(gp[lane]))));
    op[lane + 32] = __float2half(strata::gfx1101::math::sanitize_finite_f32((acc1 * inv_l) * fast_sigmoid(__half2float(gp[lane + 32]))));
    op[lane + 64] = __float2half(strata::gfx1101::math::sanitize_finite_f32((acc2 * inv_l) * fast_sigmoid(__half2float(gp[lane + 64]))));
    op[lane + 96] = __float2half(strata::gfx1101::math::sanitize_finite_f32((acc3 * inv_l) * fast_sigmoid(__half2float(gp[lane + 96]))));
  } else {
    op[lane]      = __float2half(strata::gfx1101::math::sanitize_finite_f32(acc0 * inv_l));
    op[lane + 32] = __float2half(strata::gfx1101::math::sanitize_finite_f32(acc1 * inv_l));
    op[lane + 64] = __float2half(strata::gfx1101::math::sanitize_finite_f32(acc2 * inv_l));
    op[lane + 96] = __float2half(strata::gfx1101::math::sanitize_finite_f32(acc3 * inv_l));
  }
}

// Active MALL 32 MiB Infinity Cache 2D tile swizzle & group_m helper (gfx1101, SCR=0 B).
[[nodiscard]] inline uint32_t attention_mall_group_m_gfx1101(
    uint32_t tiles_m, uint32_t tiles_n, uint64_t tile_bytes_b) noexcept {
  return strata::glimmer::mall_swizzle::recommend_mall_group_m(
      tiles_m, tiles_n, tile_bytes_b);
}

[[nodiscard]] inline strata::glimmer::mall_swizzle::MallTileCoord
attention_mall_swizzle_tile_gfx1101(
    uint32_t linear_id, uint32_t tiles_m, uint32_t tiles_n, uint32_t group_m) noexcept {
  return strata::glimmer::mall_swizzle::swizzle_mall_tile_2d(
      linear_id, tiles_m, tiles_n, group_m);
}

[[nodiscard]] inline bool attention_w7_local_attn_enabled_gfx1101() noexcept {
  return strata::glimmer::w7_hotpath::route_enabled(
      strata::glimmer::w7_hotpath::W7RouteId::kVerifyLocalAttnW6);
}

[[nodiscard]] constexpr bool attention_prefer_wmma_gfx1101(
    int ne1_q, int ncols2, bool gqa_opt = true, bool has_mask = false) noexcept {
  return strata::gfx1101::ext_wave5::rdna3_fa_prefer_wmma(
      HEAD_DIM, ne1_q, ncols2, gqa_opt, has_mask);
}

[[nodiscard]] constexpr uint32_t attention_mall_wgm_gfx1101(
    size_t grid_m, size_t grid_n, size_t batch = 1u) noexcept {
  return strata::gfx1101::ext_wave5::select_wgm_navi32(grid_m, grid_n, batch);
}

// FlashAttention-2/3 Split-KV wave-efficiency heuristic tuned for RX 7800 XT (60 CUs).
[[nodiscard]] constexpr int recommend_num_splits_gfx1101(
    int total_mblocks, int num_n_blocks, bool kv_stationary, int max_splits = 64) noexcept {
  if (total_mblocks <= 0 || num_n_blocks <= 4 || max_splits <= 1) return 1;
  if (kv_stationary) {
    const uint64_t kv_head_bytes =
        static_cast<uint64_t>(num_n_blocks) * 64ULL * static_cast<uint64_t>(HEAD_DIM) * 2ULL;
    return strata::gfx1101::ext_kernels::fa3_num_splits_gfx1101(
        total_mblocks, num_n_blocks, kv_head_bytes, /*is_causal_or_local=*/false, max_splits);
  }
  const int num_cus = 240;  // 240 Wave32 slots
  if (total_mblocks >= (num_cus * 4) / 5) return 1;
  const int cap = (num_n_blocks < max_splits) ? num_n_blocks : max_splits;
  float max_eff = 0.0f;
  for (int s = 1; s <= cap; ++s) {
    const int c_cur = (num_n_blocks + s - 1) / s;
    const int c_prev = (s == 1) ? 0 : (num_n_blocks + s - 2) / (s - 1);
    if (s > 1 && c_cur == c_prev) continue;
    const int total_wgs = total_mblocks * s;
    const int waves = (total_wgs + num_cus - 1) / num_cus;
    const float eff = static_cast<float>(total_wgs) / static_cast<float>(waves * num_cus);
    if (eff > max_eff) max_eff = eff;
  }
  const float threshold = 0.85f * max_eff;
  for (int s = 1; s <= cap; ++s) {
    const int c_cur = (num_n_blocks + s - 1) / s;
    const int c_prev = (s == 1) ? 0 : (num_n_blocks + s - 2) / (s - 1);
    if (s > 1 && c_cur == c_prev) continue;
    const int total_wgs = total_mblocks * s;
    const int waves = (total_wgs + num_cus - 1) / num_cus;
    const float eff = static_cast<float>(total_wgs) / static_cast<float>(waves * num_cus);
    if (eff >= threshold) return s;
  }
  return 1;
}

}  // namespace strata::glimmer::hip_kernels

#ifdef STRATA_NATIVE_KFD_ONLY
#include "glimmer_shared_row_attn_gfx1101.hpp"
#include "glimmer_tree32_gfx1101.hpp"
#endif

#ifdef STRATA_NATIVE_KFD_ONLY
#include "glimmer_kv_batch.hpp"

extern "C" __global__ void __launch_bounds__(32)
glimmer_commit_tree_layers_kernel(strata::glimmer::kv_batch::Commit args) {
    strata::glimmer::kv_batch::copy_lane<uint4>(args, blockIdx.x, blockIdx.y, threadIdx.x);
}

// 70/30 Vocab-Parallel LM-Head AMD-side tile argmax reducer writing both (id, max_val)
// for exact KL=0 merge with RTX 3060's 30% vocabulary slice (0 B scratch, Wave32, 64 B LDS).
extern "C" __global__ void __launch_bounds__(256)
glimmer_reduce_lmhead_argmax_pair_kernel(
    const float* __restrict__ part_val,
    const int32_t* __restrict__ part_idx,
    int32_t num_tiles,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_vals) {
    const int m = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const float* rv = part_val + static_cast<size_t>(m) * static_cast<size_t>(num_tiles);
    const int32_t* ri = part_idx + static_cast<size_t>(m) * static_cast<size_t>(num_tiles);

    auto is_better = [](float cv, int32_t ci, float bv, int32_t bi) -> bool {
        return (cv > bv) || (cv == bv && ci < bi);
    };

    float bv = -INFINITY;
    int32_t bi = -1;
    for (int t = tid; t < num_tiles; t += 256) {
        const float cv = rv[t];
        const int32_t ci = ri[t];
        if (is_better(cv, ci, bv, bi)) { bv = cv; bi = ci; }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float ov = __shfl_xor(bv, offset, 32);
        const int32_t oi = __shfl_xor(bi, offset, 32);
        if (is_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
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
            if (is_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) {
            out_ids[m]  = (bi >= 0) ? bi : 0;
            out_vals[m] = bv;
        }
    }
}
#endif
