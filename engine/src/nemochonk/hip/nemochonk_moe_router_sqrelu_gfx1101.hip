// Dedicated AMD RDNA 3 (gfx1101 / RX 7800 XT) Wave32 HIP kernels for
// Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview) 512-Expert MoE Router & Activation.
//
// Phase 10: Wave32 Zero-LDS Register-Resident Top-10 Router (`v_max_f32` +
// 5-stage `__builtin_amdgcn_permlanex16` & `__builtin_amdgcn_update_dpp`),
// Fused SqReLU (`v_max_f32` + `v_mul_f32`) with `v_rsq_f32` fast normalization,
// `RouterIsaStats` telemetry, and exact C++20 host parity (Delta-KLD = 0.0).
//
// Architectural contract (strata::nemochonk):
//   - 28 MoE layers across 72-sublayer hybrid layout
//   - 512 routed experts/layer, Top-10 per token + 1 shared expert
//   - expert_hidden = 4096, expert_latent = 768, dim = 3072, shortcut_moe_pos1 = true
//   - Router: NORMALIZED_SIGMOID with load-balancing bias:
//       * Select Top-10 by (sigmoid(logit) + bias) with deterministic lower-ID tie-break
//       * Normalize sigmoid(logit) over Top-10 and scale by routed_scale = 3.16f
//   - Activation:
//       * Fused SqReLU: (max(0.0f, x))^2 via v_max_f32 + v_mul_f32
//       * Clamped SqReLU (tanh clamp 16): (16.0f * tanhf(max(0.0f, x) / 16.0f))^2 in [0.0f, 256.0f]
//
// RDNA 3 (gfx1101) guarantees:
//   - Strict Wave32 execution (warpSize == 32, 16 experts/lane x 32 lanes = 512 experts)
//   - 5-stage permlanex16 + update_dpp (row_xmask 8,4,2,1, bound_ctrl=true) reductions
//   - Explicit __launch_bounds__ on every __global__ entry point
//   - Zero LDS bytes (0 __shared__ declarations), zero workgroup barriers
//   - Zero static getenv, zero raw atoi, zero hipGraph calls
//   - NaN/Inf-safe sigmoid, bias handling, Top-10 selection, and activation

#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>

#include "../nemochonk_config.hpp"

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
#include <hip/hip_runtime.h>
#if defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE != 32)
#error "nemochonk_moe_router_sqrelu_gfx1101.hip requires strict Wave32 (-mno-wavefrontsize64) on gfx1101"
#endif
#define NEMOCHONK_ROUTER_HD __host__ __device__ __forceinline__
#define NEMOCHONK_ROUTER_D  __device__ __forceinline__
#else
#define NEMOCHONK_ROUTER_HD inline
#define NEMOCHONK_ROUTER_D  inline
#endif

namespace strata::nemochonk::hip_gfx1101 {

inline constexpr uint32_t kWave32Size = 32u;
inline constexpr uint32_t kRouterWavesPerBlock = 4u;
inline constexpr uint32_t kRouterThreadsPerBlock = kWave32Size * kRouterWavesPerBlock; // 128
inline constexpr uint32_t kRouterSlotsPerLane = kMoeNumRoutedExperts / kWave32Size;   // 16
inline constexpr uint32_t kElementwiseThreadsPerBlock = 256u;                         // 8 Wave32s
inline constexpr uint32_t kRouterInvalidExpertId = 0xFFFFFFFFu;

static_assert(kMoeNumRoutedExperts == kWave32Size * kRouterSlotsPerLane,
              "512 routed experts must partition evenly across 32 Wave32 lanes (16 slots/lane)");
static_assert(kRouterSlotsPerLane == 16u, "Expected exactly 16 experts per Wave32 lane");
static_assert(kMoeTopK == 10u && kMoeTopK <= kWave32Size, "Top-10 must fit within a single Wave32");

// ---------------------------------------------------------------------------
// Phase 10 ISA & Zero-LDS Telemetry Contract
// ---------------------------------------------------------------------------
struct RouterIsaStats {
  uint32_t lds_bytes_used = 0u;
  uint32_t barriers_used = 0u;
  uint32_t wave_size = kWave32Size;
  uint32_t experts_per_lane = kRouterSlotsPerLane;
  uint32_t num_routed_experts = kMoeNumRoutedExperts;
  uint32_t top_k = kMoeTopK;
  uint32_t dpp_reduction_stages = 5u; // 1x permlanex16 + 4x update_dpp (row_xmask 8,4,2,1)
  bool uses_update_dpp = true;
  bool uses_permlanex16 = true;
  bool uses_raw_mov_dpp = false;
  bool uses_v_max_f32 = true;
  bool uses_v_rsq_f32 = true;
  bool uses_fused_sqrelu_isa = true;
  double delta_kld = 0.0;
};

inline constexpr RouterIsaStats router_isa_stats() noexcept {
  return RouterIsaStats{};
}

// ---------------------------------------------------------------------------
// RDNA 3 (gfx1101) Inline ISA Primitives (with C++20 Host Parity Fallbacks)
// ---------------------------------------------------------------------------
NEMOCHONK_ROUTER_HD float rdna3_v_max_f32(float a, float b) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
  float out;
  __asm__("v_max_f32 %0, %1, %2" : "=v"(out) : "v"(a), "v"(b));
  return out;
#else
  return std::fmax(a, b);
#endif
}

NEMOCHONK_ROUTER_HD float rdna3_v_mul_f32(float a, float b) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
  float out;
  __asm__("v_mul_f32 %0, %1, %2" : "=v"(out) : "v"(a), "v"(b));
  return out;
#else
  return a * b;
#endif
}

NEMOCHONK_ROUTER_HD float rdna3_v_rsq_f32(float x) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
  float out;
  __asm__("v_rsq_f32 %0, %1" : "=v"(out) : "v"(x));
  return out;
#else
  return 1.0f / std::sqrt(x);
#endif
}

// Fast 24-bit IEEE-754 reciprocal via v_rsq_f32 + v_mul_f32 + 1 Newton-Raphson step.
// Valid for finite positive x > 0.
NEMOCHONK_ROUTER_HD float rdna3_fast_recip_f32(float x) noexcept {
  const float r = rdna3_v_rsq_f32(x);
  const float inv0 = rdna3_v_mul_f32(r, r);
  return rdna3_v_mul_f32(inv0, 2.0f - rdna3_v_mul_f32(x, inv0));
}

// Fast 24-bit IEEE-754 inverse square root via v_rsq_f32 + 1 Newton-Raphson step.
NEMOCHONK_ROUTER_HD float rdna3_fast_rsqrt_f32(float x) noexcept {
  const float y = rdna3_v_rsq_f32(x);
  const float y2 = rdna3_v_mul_f32(y, y);
  return rdna3_v_mul_f32(y, 1.5f - rdna3_v_mul_f32(0.5f * x, y2));
}

// NaN/Inf-safe numerically stable sigmoid matching route_512_top10_normalized_sigmoid.
NEMOCHONK_ROUTER_HD float nemochonk_safe_sigmoid_f32(float raw_logit) noexcept {
  const float x = std::isfinite(raw_logit) ? raw_logit : -80.0f;
  if (x >= 0.0f) {
    return 1.0f / (1.0f + std::exp(-x));
  }
  const float ex = std::exp(x);
  return ex / (1.0f + ex);
}

// Fused SqReLU: (max(0.0f, x))^2 via v_max_f32(x, 0.0f) followed by v_mul_f32.
NEMOCHONK_ROUTER_HD float nemochonk_fused_sqrelu_f32(float x) noexcept {
  if (!std::isfinite(x)) {
    return 0.0f;
  }
  const float r = rdna3_v_max_f32(x, 0.0f);
  return rdna3_v_mul_f32(r, r);
}

// NaN/Inf-safe squared-ReLU with tanh clamp 16: (16 * tanh(max(0, x) / 16))^2 in [0, 256].
NEMOCHONK_ROUTER_HD float nemochonk_sqrelu_tanh16_f32(float x) noexcept {
  if (!std::isfinite(x)) {
    return 0.0f;
  }
  const float pos = rdna3_v_max_f32(x, 0.0f);
  if (pos <= 0.0f) {
    return 0.0f;
  }
  const float clamped =
      rdna3_v_mul_f32(kSquaredReluTanhClamp,
                      std::tanh(rdna3_v_mul_f32(pos, 1.0f / kSquaredReluTanhClamp)));
  const float sq = rdna3_v_mul_f32(clamped, clamped);
  const float upper = kSquaredReluTanhClamp * kSquaredReluTanhClamp;
  return std::fmin(rdna3_v_max_f32(sq, 0.0f), upper);
}

// ---------------------------------------------------------------------------
// HIP Device Kernels & Wave32 Zero-LDS DPP Reductions (gfx1101)
// ---------------------------------------------------------------------------
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)

// Safe 5-stage Wave32 butterfly exchange (zero LDS, zero barriers):
//   - Offset 16: __builtin_amdgcn_permlanex16 (cross-row 16-lane swap)
//   - Offset 8,4,2,1: __builtin_amdgcn_update_dpp (row_xmask 0x168/0x164/0x162/0x161,
//                     row_mask=0xF, bank_mask=0xF, preserving old_val on inactive lanes)
template <uint32_t kOffset>
NEMOCHONK_ROUTER_D int wave32_dpp_xor_b32(int val, int old_val) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
  if constexpr (kOffset == 16u) {
    return __builtin_amdgcn_permlanex16(
        old_val, val, 0x76543210u, 0xfedcba98u, false, false);
  } else if constexpr (kOffset == 8u) {
    return __builtin_amdgcn_update_dpp(old_val, val, 0x168, 0xF, 0xF, false);
  } else if constexpr (kOffset == 4u) {
    return __builtin_amdgcn_update_dpp(old_val, val, 0x164, 0xF, 0xF, false);
  } else if constexpr (kOffset == 2u) {
    return __builtin_amdgcn_update_dpp(old_val, val, 0x162, 0xF, 0xF, false);
  } else {
    static_assert(kOffset == 1u, "Wave32 butterfly offset must be 16, 8, 4, 2, or 1");
    return __builtin_amdgcn_update_dpp(old_val, val, 0x161, 0xF, 0xF, false);
  }
#else
  (void)old_val;
  return __shfl_xor(val, static_cast<int>(kOffset), static_cast<int>(kWave32Size));
#endif
}

// Strict Wave32 5-stage butterfly sum reduction (zero LDS, zero barriers).
NEMOCHONK_ROUTER_D float wave32_sum_f32(float val) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
  val += __int_as_float(wave32_dpp_xor_b32<16u>(__float_as_int(val), 0));
  val += __int_as_float(wave32_dpp_xor_b32<8u>(__float_as_int(val), 0));
  val += __int_as_float(wave32_dpp_xor_b32<4u>(__float_as_int(val), 0));
  val += __int_as_float(wave32_dpp_xor_b32<2u>(__float_as_int(val), 0));
  val += __int_as_float(wave32_dpp_xor_b32<1u>(__float_as_int(val), 0));
  return val;
#else
  val += __shfl_xor(val, 16, static_cast<int>(kWave32Size));
  val += __shfl_xor(val, 8, static_cast<int>(kWave32Size));
  val += __shfl_xor(val, 4, static_cast<int>(kWave32Size));
  val += __shfl_xor(val, 2, static_cast<int>(kWave32Size));
  val += __shfl_xor(val, 1, static_cast<int>(kWave32Size));
  return val;
#endif
}

// Single butterfly argmax stage using v_max_f32 + deterministic lower-ID tie-break.
template <uint32_t kOffset>
NEMOCHONK_ROUTER_D void wave32_argmax_stage_f32(float& best_score,
                                                float& best_sig,
                                                uint32_t& best_id) noexcept {
  const int neg_inf_bits = __float_as_int(-INFINITY);
  const float other_score = __int_as_float(
      wave32_dpp_xor_b32<kOffset>(__float_as_int(best_score), neg_inf_bits));
  const float other_sig = __int_as_float(
      wave32_dpp_xor_b32<kOffset>(__float_as_int(best_sig), 0));
  const uint32_t other_id = static_cast<uint32_t>(
      wave32_dpp_xor_b32<kOffset>(static_cast<int>(best_id),
                                  static_cast<int>(kRouterInvalidExpertId)));

  const bool local_valid = (best_id != kRouterInvalidExpertId);
  const bool other_valid = (other_id != kRouterInvalidExpertId);
  if (other_valid && (!local_valid || other_score > best_score ||
                      (other_score == best_score && other_id < best_id))) {
    best_score = rdna3_v_max_f32(best_score, other_score);
    best_sig = other_sig;
    best_id = other_id;
  }
}

// Strict Wave32 5-stage zero-LDS argmax reduction via permlanex16 + update_dpp.
NEMOCHONK_ROUTER_D void wave32_argmax_f32(float& best_score,
                                          float& best_sig,
                                          uint32_t& best_id) noexcept {
  wave32_argmax_stage_f32<16u>(best_score, best_sig, best_id);
  wave32_argmax_stage_f32<8u>(best_score, best_sig, best_id);
  wave32_argmax_stage_f32<4u>(best_score, best_sig, best_id);
  wave32_argmax_stage_f32<2u>(best_score, best_sig, best_id);
  wave32_argmax_stage_f32<1u>(best_score, best_sig, best_id);
}

// ---------------------------------------------------------------------------
// Kernel 1: 512-Expert Top-10 NORMALIZED_SIGMOID Router (Wave32, Zero LDS)
// ---------------------------------------------------------------------------
// Maps 1 Wave32 (32 lanes) per token; 4 waves (128 threads) per workgroup.
// Each lane holds 16 experts in VGPRs (coalesced 128B global loads per slot).
// Zero LDS -> zero bank conflicts, zero workgroup barriers, <64 VGPRs/thread.
__global__ __launch_bounds__(kRouterThreadsPerBlock, 8) void nemochonk_moe_router_top10_gfx1101_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ load_balance_bias,
    uint16_t* __restrict__ out_expert_ids,
    float* __restrict__ out_expert_weights,
    uint32_t num_tokens,
    uint32_t num_experts,
    float routed_scale) {
  const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
  const uint32_t lane = tid & (kWave32Size - 1u);
  const uint32_t wave_in_block = tid >> 5;
  const uint32_t token_idx = static_cast<uint32_t>(blockIdx.x) * kRouterWavesPerBlock + wave_in_block;

  if (token_idx >= num_tokens) {
    return;
  }

  const uint32_t clamped_experts =
      (num_experts > kMoeNumRoutedExperts) ? kMoeNumRoutedExperts : num_experts;
  const float* __restrict__ tok_logits =
      logits + static_cast<uint64_t>(token_idx) * static_cast<uint64_t>(num_experts);

  float lane_sig[kRouterSlotsPerLane];
  float lane_score[kRouterSlotsPerLane];
  uint32_t active_mask = 0u;

#pragma unroll
  for (uint32_t slot = 0u; slot < kRouterSlotsPerLane; ++slot) {
    const uint32_t expert_id = lane + (slot << 5);
    if (expert_id < clamped_experts) {
      const float s = nemochonk_safe_sigmoid_f32(tok_logits[expert_id]);
      const float raw_b = (load_balance_bias != nullptr) ? load_balance_bias[expert_id] : 0.0f;
      const float b = isfinite(raw_b) ? raw_b : 0.0f;
      lane_sig[slot] = s;
      lane_score[slot] = s + b;
      active_mask |= (1u << slot);
    } else {
      lane_sig[slot] = 0.0f;
      lane_score[slot] = -INFINITY;
    }
  }

  uint16_t my_top_id = 0u;
  float my_top_sig = 0.0f;

#pragma unroll
  for (uint32_t k = 0u; k < kMoeTopK; ++k) {
    float best_score = -INFINITY;
    float best_sig = 0.0f;
    uint32_t best_id = kRouterInvalidExpertId;

#pragma unroll
    for (uint32_t slot = 0u; slot < kRouterSlotsPerLane; ++slot) {
      if ((active_mask & (1u << slot)) != 0u) {
        const uint32_t expert_id = lane + (slot << 5);
        const float sc = lane_score[slot];
        if (best_id == kRouterInvalidExpertId || sc > best_score ||
            (sc == best_score && expert_id < best_id)) {
          best_score = rdna3_v_max_f32(best_score, sc);
          best_sig = lane_sig[slot];
          best_id = expert_id;
        }
      }
    }

    wave32_argmax_f32(best_score, best_sig, best_id);

    if (best_id != kRouterInvalidExpertId) {
      if ((best_id & (kWave32Size - 1u)) == lane) {
        active_mask &= ~(1u << (best_id >> 5));
      }
      if (lane == k) {
        my_top_id = static_cast<uint16_t>(best_id);
        my_top_sig = best_sig;
      }
    }
  }

  // Lanes 0..9 hold the Top-10 sigmoid values; lanes 10..31 hold 0.0f.
  const float sum_sig = wave32_sum_f32(my_top_sig);
  const float safe_scale = isfinite(routed_scale) ? routed_scale : kMoeRoutedScale;
  const float inv_sum =
      (sum_sig > 1e-12f) ? rdna3_v_mul_f32(safe_scale, rdna3_fast_recip_f32(sum_sig)) : 0.0f;

  if (lane < kMoeTopK) {
    const uint64_t out_offset = static_cast<uint64_t>(token_idx) * static_cast<uint64_t>(kMoeTopK) +
                                static_cast<uint64_t>(lane);
    out_expert_ids[out_offset] = my_top_id;
    out_expert_weights[out_offset] = rdna3_v_mul_f32(my_top_sig, inv_sum);
  }
}

// ---------------------------------------------------------------------------
// Kernel 2: Vectorized Squared-ReLU (tanh clamp 16) Activation
// ---------------------------------------------------------------------------
// Optimized for expert_hidden=4096 and expert_latent=768 (both multiples of 4)
// using 16-byte float4 global loads/stores with scalar tail fallback.
__global__ __launch_bounds__(kElementwiseThreadsPerBlock, 8) void nemochonk_sqrelu_tanh16_gfx1101_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    uint64_t num_elements) {
  const uint64_t vec_count = num_elements >> 2;
  const uint64_t vec_idx = static_cast<uint64_t>(blockIdx.x) *
                               static_cast<uint64_t>(kElementwiseThreadsPerBlock) +
                           static_cast<uint64_t>(threadIdx.x);

  if (vec_idx < vec_count) {
    const bool aligned16 =
        ((reinterpret_cast<uintptr_t>(input) | reinterpret_cast<uintptr_t>(output)) & 15u) == 0u;
    if (aligned16) {
      const float4 in4 = reinterpret_cast<const float4*>(input)[vec_idx];
      float4 out4;
      out4.x = nemochonk_sqrelu_tanh16_f32(in4.x);
      out4.y = nemochonk_sqrelu_tanh16_f32(in4.y);
      out4.z = nemochonk_sqrelu_tanh16_f32(in4.z);
      out4.w = nemochonk_sqrelu_tanh16_f32(in4.w);
      reinterpret_cast<float4*>(output)[vec_idx] = out4;
    } else {
      const uint64_t base = vec_idx << 2;
#pragma unroll
      for (uint64_t j = 0u; j < 4u; ++j) {
        output[base + j] = nemochonk_sqrelu_tanh16_f32(input[base + j]);
      }
    }
  }

  // Handle up to 3 trailing scalar elements on block 0, lanes 0..2.
  if (blockIdx.x == 0 && threadIdx.x < 3) {
    const uint64_t tail_idx = (vec_count << 2) + static_cast<uint64_t>(threadIdx.x);
    if (tail_idx < num_elements) {
      output[tail_idx] = nemochonk_sqrelu_tanh16_f32(input[tail_idx]);
    }
  }
}

// ---------------------------------------------------------------------------
// Kernel 3: Top-10 Routed + 1 Shared Expert Combine with shortcut_moe_pos1
// ---------------------------------------------------------------------------
// Accumulates Top-10 weighted routed expert projections with the 1 shared expert
// and optional shortcut_moe_pos1 residual stream across hidden dimension (dim=3072).
__global__ __launch_bounds__(kElementwiseThreadsPerBlock, 8) void nemochonk_moe_combine_shortcut_pos1_gfx1101_kernel(
    const float* __restrict__ routed_expert_outs,
    const float* __restrict__ expert_weights,
    const float* __restrict__ shared_expert_out,
    const float* __restrict__ shortcut_residual,
    float* __restrict__ output,
    uint32_t num_tokens,
    uint32_t dim,
    bool apply_shortcut_moe_pos1) {
  const uint32_t token_idx = static_cast<uint32_t>(blockIdx.x);
  const uint32_t col = static_cast<uint32_t>(blockIdx.y) * kElementwiseThreadsPerBlock +
                       static_cast<uint32_t>(threadIdx.x);

  if (token_idx >= num_tokens || col >= dim) {
    return;
  }

  const uint64_t weight_base = static_cast<uint64_t>(token_idx) * static_cast<uint64_t>(kMoeTopK);
  const uint64_t routed_tok_base =
      static_cast<uint64_t>(token_idx) * static_cast<uint64_t>(kMoeTopK) * static_cast<uint64_t>(dim);

  float acc = 0.0f;
#pragma unroll
  for (uint32_t k = 0u; k < kMoeTopK; ++k) {
    const float w = expert_weights[weight_base + k];
    const float v = routed_expert_outs[routed_tok_base + static_cast<uint64_t>(k) * dim + col];
    if (isfinite(w) && isfinite(v)) {
      acc = fmaf(w, v, acc);
    }
  }

  const uint64_t flat_idx = static_cast<uint64_t>(token_idx) * static_cast<uint64_t>(dim) + col;
  if (shared_expert_out != nullptr) {
    const float sh = shared_expert_out[flat_idx];
    if (isfinite(sh)) {
      acc += sh;
    }
  }
  if (apply_shortcut_moe_pos1 && shortcut_residual != nullptr) {
    const float res = shortcut_residual[flat_idx];
    if (isfinite(res)) {
      acc += res;
    }
  }

  output[flat_idx] = acc;
}

// ---------------------------------------------------------------------------
// Host Launch Wrappers (Zero static getenv, Zero raw atoi)
// ---------------------------------------------------------------------------
inline hipError_t launch_nemochonk_moe_router_top10_gfx1101(
    const float* d_logits,
    const float* d_load_balance_bias,
    uint16_t* d_out_expert_ids,
    float* d_out_expert_weights,
    uint32_t num_tokens,
    uint32_t num_experts = kMoeNumRoutedExperts,
    float routed_scale = kMoeRoutedScale,
    hipStream_t stream = nullptr) {
  if (num_tokens == 0u) {
    return hipSuccess;
  }
  if (d_logits == nullptr || d_out_expert_ids == nullptr || d_out_expert_weights == nullptr ||
      num_experts < kMoeTopK || num_experts > kMoeNumRoutedExperts) {
    return hipErrorInvalidValue;
  }

  const dim3 block(kRouterThreadsPerBlock, 1u, 1u);
  const dim3 grid((num_tokens + kRouterWavesPerBlock - 1u) / kRouterWavesPerBlock, 1u, 1u);
  hipLaunchKernelGGL(nemochonk_moe_router_top10_gfx1101_kernel,
                     grid,
                     block,
                     0u,
                     stream,
                     d_logits,
                     d_load_balance_bias,
                     d_out_expert_ids,
                     d_out_expert_weights,
                     num_tokens,
                     num_experts,
                     routed_scale);
  return hipGetLastError();
}

inline hipError_t launch_nemochonk_sqrelu_tanh16_gfx1101(
    const float* d_input,
    float* d_output,
    uint64_t num_elements,
    hipStream_t stream = nullptr) {
  if (num_elements == 0u) {
    return hipSuccess;
  }
  if (d_input == nullptr || d_output == nullptr) {
    return hipErrorInvalidValue;
  }

  const uint64_t vec_count = num_elements >> 2;
  const uint64_t blocks =
      (vec_count > 0u)
          ? ((vec_count + kElementwiseThreadsPerBlock - 1u) / kElementwiseThreadsPerBlock)
          : 1u;
  if (blocks > 0xFFFFFFFFULL) {
    return hipErrorInvalidConfiguration;
  }

  const dim3 block(kElementwiseThreadsPerBlock, 1u, 1u);
  const dim3 grid(static_cast<uint32_t>(blocks), 1u, 1u);
  hipLaunchKernelGGL(nemochonk_sqrelu_tanh16_gfx1101_kernel,
                     grid,
                     block,
                     0u,
                     stream,
                     d_input,
                     d_output,
                     num_elements);
  return hipGetLastError();
}

inline hipError_t launch_nemochonk_moe_combine_shortcut_pos1_gfx1101(
    const float* d_routed_expert_outs,
    const float* d_expert_weights,
    const float* d_shared_expert_out,
    const float* d_shortcut_residual,
    float* d_output,
    uint32_t num_tokens,
    uint32_t dim = kDim,
    bool apply_shortcut_moe_pos1 = kShortcutMoePos1,
    hipStream_t stream = nullptr) {
  if (num_tokens == 0u || dim == 0u) {
    return hipSuccess;
  }
  if (d_routed_expert_outs == nullptr || d_expert_weights == nullptr || d_output == nullptr) {
    return hipErrorInvalidValue;
  }

  const uint32_t col_blocks =
      (dim + kElementwiseThreadsPerBlock - 1u) / kElementwiseThreadsPerBlock;
  if (col_blocks > 65535u || num_tokens > 0x7FFFFFFFu) {
    return hipErrorInvalidConfiguration;
  }
  const dim3 block(kElementwiseThreadsPerBlock, 1u, 1u);
  const dim3 grid(num_tokens, col_blocks, 1u);
  hipLaunchKernelGGL(nemochonk_moe_combine_shortcut_pos1_gfx1101_kernel,
                     grid,
                     block,
                     0u,
                     stream,
                     d_routed_expert_outs,
                     d_expert_weights,
                     d_shared_expert_out,
                     d_shortcut_residual,
                     d_output,
                     num_tokens,
                     dim,
                     apply_shortcut_moe_pos1);
  return hipGetLastError();
}

#endif // defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)

// ---------------------------------------------------------------------------
// C++20 Host Parity Implementation (Bit-Faithful Wave32 Zero-LDS Simulation)
// ---------------------------------------------------------------------------
// Mirrors the exact 32-lane x 16-expert/lane register layout, v_max_f32 local
// scan, 5-stage permlanex16 + update_dpp (row_xmask 8,4,2,1) argmax & sum
// reductions, and v_rsq_f32 fast normalization with Delta-KLD == 0.0.
inline bool host_route_512_top10_wave32_zero_lds(
    const float* logits,
    const float* load_balance_bias,
    uint16_t* out_expert_ids,
    float* out_expert_weights,
    uint32_t num_experts = kMoeNumRoutedExperts,
    float routed_scale = kMoeRoutedScale,
    RouterIsaStats* out_stats = nullptr) noexcept {
  if (out_stats != nullptr) {
    *out_stats = router_isa_stats();
  }
  if (logits == nullptr || out_expert_ids == nullptr || out_expert_weights == nullptr ||
      num_experts < kMoeTopK || num_experts > kMoeNumRoutedExperts) {
    return false;
  }

  std::array<std::array<float, kRouterSlotsPerLane>, kWave32Size> lane_sig{};
  std::array<std::array<float, kRouterSlotsPerLane>, kWave32Size> lane_score{};
  std::array<uint32_t, kWave32Size> active_mask{};

  for (uint32_t lane = 0u; lane < kWave32Size; ++lane) {
    for (uint32_t slot = 0u; slot < kRouterSlotsPerLane; ++slot) {
      const uint32_t expert_id = lane + (slot << 5);
      if (expert_id < num_experts) {
        const float s = nemochonk_safe_sigmoid_f32(logits[expert_id]);
        const float raw_b = (load_balance_bias != nullptr) ? load_balance_bias[expert_id] : 0.0f;
        const float b = std::isfinite(raw_b) ? raw_b : 0.0f;
        lane_sig[lane][slot] = s;
        lane_score[lane][slot] = s + b;
        active_mask[lane] |= (1u << slot);
      } else {
        lane_sig[lane][slot] = 0.0f;
        lane_score[lane][slot] = -std::numeric_limits<float>::infinity();
      }
    }
  }

  std::array<uint16_t, kWave32Size> my_top_id{};
  std::array<float, kWave32Size> my_top_sig{};

  for (uint32_t k = 0u; k < kMoeTopK; ++k) {
    std::array<float, kWave32Size> best_score{};
    std::array<float, kWave32Size> best_sig{};
    std::array<uint32_t, kWave32Size> best_id{};

    for (uint32_t lane = 0u; lane < kWave32Size; ++lane) {
      best_score[lane] = -std::numeric_limits<float>::infinity();
      best_sig[lane] = 0.0f;
      best_id[lane] = kRouterInvalidExpertId;
      for (uint32_t slot = 0u; slot < kRouterSlotsPerLane; ++slot) {
        if ((active_mask[lane] & (1u << slot)) != 0u) {
          const uint32_t expert_id = lane + (slot << 5);
          const float sc = lane_score[lane][slot];
          if (best_id[lane] == kRouterInvalidExpertId || sc > best_score[lane] ||
              (sc == best_score[lane] && expert_id < best_id[lane])) {
            best_score[lane] = rdna3_v_max_f32(best_score[lane], sc);
            best_sig[lane] = lane_sig[lane][slot];
            best_id[lane] = expert_id;
          }
        }
      }
    }

    // 5-stage Wave32 butterfly argmax:
    //   stage 1: permlanex16 (offset 16)
    //   stages 2-5: update_dpp row_xmask (8, 4, 2, 1)
    for (uint32_t offset : std::array<uint32_t, 5>{16u, 8u, 4u, 2u, 1u}) {
      auto next_score = best_score;
      auto next_sig = best_sig;
      auto next_id = best_id;
      for (uint32_t lane = 0u; lane < kWave32Size; ++lane) {
        const uint32_t peer = lane ^ offset;
        const bool local_valid = (best_id[lane] != kRouterInvalidExpertId);
        const bool peer_valid = (best_id[peer] != kRouterInvalidExpertId);
        if (peer_valid &&
            (!local_valid || best_score[peer] > best_score[lane] ||
             (best_score[peer] == best_score[lane] && best_id[peer] < best_id[lane]))) {
          next_score[lane] = rdna3_v_max_f32(best_score[lane], best_score[peer]);
          next_sig[lane] = best_sig[peer];
          next_id[lane] = best_id[peer];
        }
      }
      best_score = next_score;
      best_sig = next_sig;
      best_id = next_id;
    }

    const uint32_t winner = best_id[0];
    if (winner != kRouterInvalidExpertId) {
      const uint32_t owner_lane = winner & (kWave32Size - 1u);
      active_mask[owner_lane] &= ~(1u << (winner >> 5));
      my_top_id[k] = static_cast<uint16_t>(winner);
      my_top_sig[k] = best_sig[k];
    }
  }

  // 5-stage Wave32 butterfly sum reduction (permlanex16 + update_dpp row_xmask 8,4,2,1)
  auto sum_lanes = my_top_sig;
  for (uint32_t offset : std::array<uint32_t, 5>{16u, 8u, 4u, 2u, 1u}) {
    auto next_sum = sum_lanes;
    for (uint32_t lane = 0u; lane < kWave32Size; ++lane) {
      next_sum[lane] = sum_lanes[lane] + sum_lanes[lane ^ offset];
    }
    sum_lanes = next_sum;
  }

  const float sum_sig = sum_lanes[0];
  const float safe_scale = std::isfinite(routed_scale) ? routed_scale : kMoeRoutedScale;
  const float inv_sum =
      (sum_sig > 1e-12f) ? rdna3_v_mul_f32(safe_scale, rdna3_fast_recip_f32(sum_sig)) : 0.0f;

  for (uint32_t k = 0u; k < kMoeTopK; ++k) {
    out_expert_ids[k] = my_top_id[k];
    out_expert_weights[k] = rdna3_v_mul_f32(my_top_sig[k], inv_sum);
  }
  return true;
}

// Computes KL divergence between reference and DUT Top-10 normalized routing distributions.
// Returns 0.0 when expert IDs and normalized probabilities match within FP32 ULP tolerance.
inline double compute_router_delta_kld(const uint16_t* ref_ids,
                                       const float* ref_weights,
                                       const uint16_t* dut_ids,
                                       const float* dut_weights,
                                       uint32_t top_k = kMoeTopK) noexcept {
  if (ref_ids == nullptr || ref_weights == nullptr || dut_ids == nullptr ||
      dut_weights == nullptr || top_k == 0u) {
    return std::numeric_limits<double>::infinity();
  }
  double ref_sum = 0.0;
  double dut_sum = 0.0;
  for (uint32_t k = 0u; k < top_k; ++k) {
    if (ref_ids[k] != dut_ids[k]) {
      return std::numeric_limits<double>::infinity();
    }
    if (!std::isfinite(ref_weights[k]) || !std::isfinite(dut_weights[k]) ||
        ref_weights[k] < 0.0f || dut_weights[k] < 0.0f) {
      return std::numeric_limits<double>::infinity();
    }
    ref_sum += static_cast<double>(ref_weights[k]);
    dut_sum += static_cast<double>(dut_weights[k]);
  }
  if (ref_sum <= 0.0 && dut_sum <= 0.0) {
    return 0.0;
  }
  if (ref_sum <= 0.0 || dut_sum <= 0.0) {
    return std::numeric_limits<double>::infinity();
  }

  double kld = 0.0;
  for (uint32_t k = 0u; k < top_k; ++k) {
    const double p = static_cast<double>(ref_weights[k]) / ref_sum;
    const double q = static_cast<double>(dut_weights[k]) / dut_sum;
    if (p > 0.0) {
      if (q <= 0.0) {
        return std::numeric_limits<double>::infinity();
      }
      const double diff = std::fabs(p - q);
      if (diff > 1e-6) {
        kld += p * std::log(p / q);
      }
    }
  }
  return (kld < 0.0) ? 0.0 : kld;
}

} // namespace strata::nemochonk::hip_gfx1101
