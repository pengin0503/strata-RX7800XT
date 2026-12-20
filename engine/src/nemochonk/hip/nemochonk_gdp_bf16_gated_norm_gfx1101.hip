// Dedicated AMD RDNA 3 (gfx1101 / RX 7800 XT) Wave32 HIP kernels + C++20 host
// reference implementations for NemoChonk-Nano-95B-A7B-Preview:
//   1. ggml-org/llama.cpp#34787 — BF16 Gated Delta Net / GDP Decode Fusions:
//      - gdp_conv_state_bf16_fused: fused concat(conv_state_bf16, x_bf16) ->
//        state_store_bf16 -> SSM_CONV(kernel=4) -> SiLU (decode without rollback;
//        rounds stored window to BF16 identically to unfused path; keeps
//        rollback/replay path in F32).
//      - gdp_prologue_bf16_fused: fused q/k L2-norm + scale + gate + beta,
//        rounding q/k norm and scale to BF16 cleanly.
//   2. ggml-org/llama.cpp#34808 — Bit-Exact Gated Norm & Strided Output Gate:
//      - rms_norm_gated_w32_fused: single-launch RMS_NORM -> MUL(w) ->
//        MUL(UNARY(gate)) supporting SiLU and Sigmoid gates with deterministic
//        Wave32 DPP reduction order.
//      - cont_unary_mul_strided_w32: in-place strided attention output gate view
//        CONT(view) -> UNARY -> MUL with zero intermediate copy.
//      - can_fuse_alias_safe(out_ptr, out_bytes, in_ptr, in_bytes): strict
//        non-overlap / exact-alias fusion safety rule.
//
// RDNA 3 (gfx1101) invariants:
//   - Strict Wave32 (warpSize == 32, active mask 0xffffffffu, zero Wave64 assumptions)
//   - Phase 10 RDNA 3 (__GFX11__) inline ISA: v_rsq_f32 inverse square root,
//     zero-LDS __builtin_amdgcn_update_dpp (bound_ctrl=true) + __builtin_amdgcn_permlanex16
//     variance reductions (NEVER raw __builtin_amdgcn_mov_dpp), and packed BF16/FP32 gated scaling
//   - __launch_bounds__(256, 4) on every __global__ kernel
//   - Zero LDS bank conflicts (16-byte aligned static LDS where used)
//   - Zero static getenv, zero raw atoi, zero graph capture APIs, zero nontemporal loads

#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

#include "../nemochonk_config.hpp"

#if __has_include("strata/gfx1101/arch_and_mem.cuh")
#include "strata/gfx1101/arch_and_mem.cuh"
#include "strata/gfx1101/wave32_dpp.cuh"
#include "strata/gfx1101/fast_math_asm.cuh"
#include "strata/gfx1101/quant_cvt.cuh"
#else
#include "../../../include/strata/gfx1101/arch_and_mem.cuh"
#include "../../../include/strata/gfx1101/wave32_dpp.cuh"
#include "../../../include/strata/gfx1101/fast_math_asm.cuh"
#include "../../../include/strata/gfx1101/quant_cvt.cuh"
#endif

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define NC_BF16_HD __host__ __device__ __forceinline__
#define NC_BF16_DEV __device__ __forceinline__
#else
#define NC_BF16_HD inline
#endif

#if defined(__HIP_DEVICE_COMPILE__)
#if defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE != 32)
#error "nemochonk_gdp_bf16_gated_norm_gfx1101.hip requires Wave32 (__AMDGCN_WAVEFRONT_SIZE == 32) on gfx1101."
#endif
#endif

namespace strata::nemochonk::hip {

using bf16_t = uint16_t;

inline constexpr uint32_t kBf16Wave32Size = 32u;
inline constexpr uint32_t kBf16Wave32Mask = 0xffffffffu;
inline constexpr uint32_t kBf16BlockThreads = 256u; // 8 Wave32 waves per workgroup
inline constexpr uint32_t kBf16WavesPerBlock = kBf16BlockThreads / kBf16Wave32Size; // 8
inline constexpr uint32_t kBf16MinBlocksPerCu = 4u;
inline constexpr uint32_t kBf16ConvKernel = kGdpConvKernel; // 4
inline constexpr uint32_t kBf16ConvStateLen = kBf16ConvKernel - 1u; // 3 stored history taps
inline constexpr float kBf16SoftplusInfClamp = 104.0f;
inline constexpr float kBf16DefaultDecayMin = -20.0f;
inline constexpr float kBf16DefaultRmsEps = 1.0e-6f;

static_assert(kBf16ConvKernel == 4u, "GDP BF16 conv fusion requires kernel size == 4");
static_assert(kBf16BlockThreads == kBf16Wave32Size * kBf16WavesPerBlock,
              "Block size must be an exact multiple of Wave32");
static_assert(kBf16Wave32Mask == 0xffffffffu, "gfx1101 Wave32 active mask must be 0xffffffffu");

// ---------------------------------------------------------------------------
// Enums, View Descriptors & Precision / Alias Guards
// ---------------------------------------------------------------------------

enum class GateUnaryOp : uint8_t {
  SiLU = 0,
  Sigmoid = 1,
};

enum class ConvStatePrecision : uint8_t {
  F32_RollbackSafe = 0,
  BF16_DecodeFused = 1,
};

struct StridedView4D {
  uint32_t ne[4] = {1u, 1u, 1u, 1u};
  uint64_t stride[4] = {1ull, 1ull, 1ull, 1ull}; // element strides
  uint64_t offset = 0ull;                        // element offset from base pointer
};

// llama.cpp#34787 guard: BF16 conv-state fusion is enabled ONLY on single-token
// decode without speculative rollback/replay. Rollback/replay stays strictly F32.
NC_BF16_HD ConvStatePrecision select_gdp_conv_state_precision(
    bool rollback_replay_active,
    uint32_t n_tokens) {
  if (rollback_replay_active || n_tokens != 1u) {
    return ConvStatePrecision::F32_RollbackSafe;
  }
  return ConvStatePrecision::BF16_DecodeFused;
}

NC_BF16_HD bool can_use_bf16_conv_fusion(bool rollback_replay_active, uint32_t n_tokens) {
  return select_gdp_conv_state_precision(rollback_replay_active, n_tokens) ==
         ConvStatePrecision::BF16_DecodeFused;
}

// llama.cpp#34808 strict non-overlap alias safety check:
// Fuses ONLY when output does not partially overlap any input, or is an exact alias
// (identical start address and identical byte span).
inline bool can_fuse_alias_safe(
    const void* out_ptr,
    size_t out_bytes,
    const void* in_ptr,
    size_t in_bytes) {
  if (out_bytes == 0u || in_bytes == 0u) {
    return true;
  }
  if (out_ptr == nullptr || in_ptr == nullptr) {
    return false;
  }
  const uintptr_t out_begin = reinterpret_cast<uintptr_t>(out_ptr);
  const uintptr_t in_begin = reinterpret_cast<uintptr_t>(in_ptr);
  const uintptr_t max_addr = std::numeric_limits<uintptr_t>::max();
  if (out_bytes > (max_addr - out_begin) || in_bytes > (max_addr - in_begin)) {
    return false;
  }
  const uintptr_t out_end = out_begin + out_bytes;
  const uintptr_t in_end = in_begin + in_bytes;

  // Exact alias is safe for elementwise / same-layout in-place fusion.
  if (out_begin == in_begin && out_end == in_end) {
    return true;
  }
  // Strictly disjoint ranges are safe.
  if (out_end <= in_begin || in_end <= out_begin) {
    return true;
  }
  // Any partial overlap (shifted, subset, superset, same base with different span) is rejected.
  return false;
}

// Strided view alias check: if input layout does not match output contiguous layout,
// even an exact base-pointer alias could hazard across elements, so require strict disjointness.
inline bool can_fuse_strided_alias_safe(
    const void* out_ptr,
    size_t out_bytes,
    const void* in_ptr,
    size_t in_bytes,
    bool in_is_contiguous_matching_out) {
  if (!can_fuse_alias_safe(out_ptr, out_bytes, in_ptr, in_bytes)) {
    return false;
  }
  if (out_bytes == 0u || in_bytes == 0u) {
    return true;
  }
  if (!in_is_contiguous_matching_out && out_ptr == in_ptr) {
    return false;
  }
  return true;
}

inline bool is_contiguous_view_4d(const StridedView4D& view) {
  if (view.offset != 0ull) {
    return false;
  }
  uint64_t expected_stride = 1ull;
  for (uint32_t d = 0u; d < 4u; ++d) {
    if (view.ne[d] > 1u && view.stride[d] != expected_stride) {
      return false;
    }
    expected_stride *= static_cast<uint64_t>(view.ne[d]);
  }
  return true;
}

// ---------------------------------------------------------------------------
// IEEE-754 Round-to-Nearest-Even (RNE) BF16 Conversion & Scalar Math Helpers
// ---------------------------------------------------------------------------

NC_BF16_HD uint32_t float_to_bits_u32(float x) {
  uint32_t u = 0u;
#if defined(__HIP_DEVICE_COMPILE__)
  u = __float_as_uint(x);
#else
  std::memcpy(&u, &x, sizeof(u));
#endif
  return u;
}

NC_BF16_HD float bits_u32_to_float(uint32_t u) {
  float x = 0.0f;
#if defined(__HIP_DEVICE_COMPILE__)
  x = __uint_as_float(u);
#else
  std::memcpy(&x, &u, sizeof(x));
#endif
  return x;
}

NC_BF16_HD bf16_t f32_to_bf16_rne(float x) {
  return strata::gfx1101::cvt::f32_to_bf16_rne(x);
}

NC_BF16_HD float bf16_to_f32(bf16_t b) {
  return strata::gfx1101::cvt::bf16_to_f32(b);
}

NC_BF16_HD bool is_finite_f32(float x) {
#if defined(__HIP_DEVICE_COMPILE__)
  return isfinite(x);
#else
  return std::isfinite(x);
#endif
}

NC_BF16_HD bool is_nan_f32(float x) {
#if defined(__HIP_DEVICE_COMPILE__)
  return isnan(x);
#else
  return std::isnan(x);
#endif
}

NC_BF16_HD float fma_f32(float a, float b, float c) {
#if defined(__HIP_DEVICE_COMPILE__)
  return fmaf(a, b, c);
#else
  return std::fma(a, b, c);
#endif
}

NC_BF16_HD float exp_f32(float x) {
#if defined(__HIP_DEVICE_COMPILE__)
  return expf(x);
#else
  return std::exp(x);
#endif
}

NC_BF16_HD float log1p_f32(float x) {
#if defined(__HIP_DEVICE_COMPILE__)
  return log1pf(x);
#else
  return std::log1p(x);
#endif
}

NC_BF16_HD float sqrt_f32(float x) {
#if defined(__HIP_DEVICE_COMPILE__)
  return sqrtf(x);
#else
  return std::sqrt(x);
#endif
}

NC_BF16_HD float fabs_f32(float x) {
#if defined(__HIP_DEVICE_COMPILE__)
  return fabsf(x);
#else
  return std::fabs(x);
#endif
}

NC_BF16_HD float fmax_f32(float a, float b) {
#if defined(__HIP_DEVICE_COMPILE__)
  return fmaxf(a, b);
#else
  return std::fmax(a, b);
#endif
}

NC_BF16_HD float fmin_f32(float a, float b) {
#if defined(__HIP_DEVICE_COMPILE__)
  return fminf(a, b);
#else
  return std::fmin(a, b);
#endif
}

NC_BF16_HD float sanitize_finite_f32(float x) {
  return strata::gfx1101::math::sanitize_finite_f32(x);
}

NC_BF16_HD float safe_sigmoid_f32(float z) {
  return strata::gfx1101::math::safe_sigmoid_f32(z);
}

NC_BF16_HD float safe_silu_f32(float z) {
  if (is_nan_f32(z)) {
    return 0.0f;
  }
  if (!is_finite_f32(z)) {
    return (z > 0.0f) ? kBf16SoftplusInfClamp : 0.0f;
  }
  return z * safe_sigmoid_f32(z);
}

NC_BF16_HD float safe_softplus_f32(float x) {
  if (is_nan_f32(x)) {
    return 0.0f;
  }
  if (!is_finite_f32(x)) {
    return (x > 0.0f) ? kBf16SoftplusInfClamp : 0.0f;
  }
  const float ax = fabs_f32(x);
  return log1p_f32(exp_f32(-ax)) + fmax_f32(x, 0.0f);
}

NC_BF16_HD float apply_gate_unary_f32(float z, GateUnaryOp op) {
  return (op == GateUnaryOp::Sigmoid) ? safe_sigmoid_f32(z) : safe_silu_f32(z);
}

// ---------------------------------------------------------------------------
// Phase 10 RDNA 3 Inline ISA Helpers (v_rsq_f32 + Packed BF16/FP32 Gated Scaling)
// ---------------------------------------------------------------------------

// Single-instruction RDNA 3 inverse square root (`v_rsq_f32`) for RMSNorm / L2-norm.
// Guards non-positive/non-finite inputs to avoid NaN/Inf propagation.
NC_BF16_HD float rdna3_rsq_f32(float var) {
  if (var > 0.0f && !is_finite_f32(var)) {
    return 0.0f;
  }
  const float safe_var = (is_finite_f32(var) && var > 0.0f) ? var : kBf16DefaultRmsEps;
  return strata::gfx1101::math::rsq_f32(safe_var);
}

struct PackedF32x2 {
  float lo;
  float hi;
};

// Packs two FP32 values into a 32-bit BF16x2 word using IEEE-754 RNE rounding.
NC_BF16_HD uint32_t pack_bf16x2_rne(float lo, float hi) {
  return strata::gfx1101::cvt::pack_bf16x2_rne(lo, hi);
}

// Paired FP32 gated RMSNorm scaling (enables RDNA 3 dual-issue VALU pairing while
// preserving exact scalar evaluation order `((v * inv_rms) * w) * g`).
NC_BF16_HD PackedF32x2 packed_gated_norm_scale_f32x2(
    float v0,
    float v1,
    float inv_rms,
    float w0,
    float w1,
    float gate0,
    float gate1,
    GateUnaryOp op) {
  const float s0 = (v0 * inv_rms) * w0;
  const float s1 = (v1 * inv_rms) * w1;
  const float g0 = apply_gate_unary_f32(gate0, op);
  const float g1 = apply_gate_unary_f32(gate1, op);
  return PackedF32x2{s0 * g0, s1 * g1};
}

// Paired BF16 gated RMSNorm scaling returning a packed 32-bit BF16x2 word.
NC_BF16_HD uint32_t packed_gated_norm_scale_bf16x2(
    float v0,
    float v1,
    float inv_rms,
    float w0,
    float w1,
    float gate0,
    float gate1,
    GateUnaryOp op) {
  const PackedF32x2 p = packed_gated_norm_scale_f32x2(v0, v1, inv_rms, w0, w1, gate0, gate1, op);
  return pack_bf16x2_rne(p.lo, p.hi);
}

// ---------------------------------------------------------------------------
// Deterministic Wave32 DPP Reduction (Device + Bit-Exact Host Mirror)
// ---------------------------------------------------------------------------

#if defined(__HIPCC__)
// Strict Wave32 deterministic butterfly sum reduction using RDNA3 DPP
// (row_xmask:1,2,4,8 with bound_ctrl=true) + Wave32 cross-16 shuffle.
// Zero LDS, zero barriers, identical reduction tree order on every launch.
NC_BF16_DEV float wave32_dpp_reduce_sum_f32(float v) {
  return strata::gfx1101::wave32::reduce_sum_f32<
      32, strata::gfx1101::wave32::ReduceOrder::Asc>(v);
}
#endif

// Exact host mirror of wave32_dpp_reduce_sum_f32 over 32 lane accumulators.
inline float host_wave32_dpp_reduce_sum_f32(float lanes[kBf16Wave32Size]) {
  float cur[kBf16Wave32Size];
  for (uint32_t l = 0u; l < kBf16Wave32Size; ++l) {
    cur[l] = lanes[l];
  }
  constexpr uint32_t kStages[5] = {1u, 2u, 4u, 8u, 16u};
  for (uint32_t s = 0u; s < 5u; ++s) {
    const uint32_t mask = kStages[s];
    float next[kBf16Wave32Size];
    for (uint32_t l = 0u; l < kBf16Wave32Size; ++l) {
      next[l] = cur[l] + cur[l ^ mask];
    }
    for (uint32_t l = 0u; l < kBf16Wave32Size; ++l) {
      cur[l] = next[l];
    }
  }
  return cur[0];
}

// ===========================================================================
// PART 1: HIP Device Kernels (__HIPCC__ only, gfx1101 Wave32)
// ===========================================================================
#if defined(__HIPCC__)

// ---------------------------------------------------------------------------
// Kernel 1 (#34787): gdp_conv_state_bf16_fused
//   Fused concat(conv_state_bf16[3], x_bf16) -> state_store_bf16[3] ->
//   SSM_CONV(kernel=4) -> optional SiLU.
//   Grid:  (ceil(batch*channels / 256), 1, 1)
//   Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 4)
void gdp_conv_state_bf16_fused_kernel(
    const float* x_in,                      // [batch, channels] (may alias y_out in-place)
    bf16_t* __restrict__ conv_state_bf16,   // [batch, channels, 3] (in/out)
    const float* __restrict__ weight,       // [channels, 4]
    const float* __restrict__ bias,         // [channels] or nullptr
    float* y_out,                           // [batch, channels]
    uint32_t batch_size,
    uint32_t channels,
    uint32_t apply_silu) {
  const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x) +
                       static_cast<uint64_t>(threadIdx.x);
  const uint64_t total = static_cast<uint64_t>(batch_size) * static_cast<uint64_t>(channels);
  if (idx >= total) {
    return;
  }

  const uint32_t c = static_cast<uint32_t>(idx % static_cast<uint64_t>(channels));
  const uint64_t state_base = idx * kBf16ConvStateLen;
  const uint64_t weight_base = static_cast<uint64_t>(c) * kBf16ConvKernel;

  // Load 3 historical BF16 taps and round incoming x to BF16 identically to unfused path.
  const bf16_t s0_b16 = conv_state_bf16[state_base + 0ull];
  const bf16_t s1_b16 = conv_state_bf16[state_base + 1ull];
  const bf16_t s2_b16 = conv_state_bf16[state_base + 2ull];
  const bf16_t x0_b16 = f32_to_bf16_rne(sanitize_finite_f32(x_in[idx]));

  // Store shifted 3-tap BF16 window back to conv_state.
  conv_state_bf16[state_base + 0ull] = s1_b16;
  conv_state_bf16[state_base + 1ull] = s2_b16;
  conv_state_bf16[state_base + 2ull] = x0_b16;

  // SSM_CONV(kernel=4) in F32 using the exact BF16-rounded window values.
  const float w0 = sanitize_finite_f32(weight[weight_base + 0ull]);
  const float w1 = sanitize_finite_f32(weight[weight_base + 1ull]);
  const float w2 = sanitize_finite_f32(weight[weight_base + 2ull]);
  const float w3 = sanitize_finite_f32(weight[weight_base + 3ull]);

  float acc = (bias != nullptr) ? sanitize_finite_f32(bias[c]) : 0.0f;
  acc = fma_f32(w0, bf16_to_f32(s0_b16), acc);
  acc = fma_f32(w1, bf16_to_f32(s1_b16), acc);
  acc = fma_f32(w2, bf16_to_f32(s2_b16), acc);
  acc = fma_f32(w3, bf16_to_f32(x0_b16), acc);

  y_out[idx] = (apply_silu != 0u) ? safe_silu_f32(acc) : acc;
}

// ---------------------------------------------------------------------------
// Kernel 2 (#34787): gdp_prologue_bf16_fused
//   Fused q/k L2-norm + scale (rounded to BF16) + gate (softplus decay) + beta (sigmoid).
//   1 Wave32 per (batch, head), 8 waves per 256-thread block.
//   Grid:  (ceil(batch * num_heads / 8), 1, 1)
//   Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 4)
void gdp_prologue_bf16_fused_kernel(
    const float* __restrict__ q_in,         // [batch, num_heads, qk_dim]
    const float* __restrict__ k_in,         // [batch, num_heads, qk_dim]
    const float* __restrict__ alpha_in,     // [batch, num_heads]
    const float* __restrict__ dt_bias,      // [num_heads] or nullptr
    const float* __restrict__ a_log,        // [num_heads] or nullptr
    const float* __restrict__ beta_raw,     // [batch, num_heads]
    bf16_t* __restrict__ q_out_bf16,        // [batch, num_heads, qk_dim]
    bf16_t* __restrict__ k_out_bf16,        // [batch, num_heads, qk_dim]
    float* __restrict__ gate_out,           // [batch, num_heads]
    float* __restrict__ beta_out,           // [batch, num_heads]
    uint32_t batch_size,
    uint32_t num_heads,
    uint32_t qk_dim,
    float q_scale,
    float k_scale,
    float norm_eps,
    float decay_min) {
  const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
  const uint32_t wave_id = tid >> 5u;
  const uint32_t lane = tid & (kBf16Wave32Size - 1u);

  const uint64_t bh = static_cast<uint64_t>(blockIdx.x) * kBf16WavesPerBlock + wave_id;
  const uint64_t total_heads = static_cast<uint64_t>(batch_size) * static_cast<uint64_t>(num_heads);
  if (bh >= total_heads || qk_dim == 0u) {
    return;
  }

  const uint64_t vec_base = bh * static_cast<uint64_t>(qk_dim);
  const float safe_eps = (is_finite_f32(norm_eps) && norm_eps > 0.0f) ? norm_eps : kBf16DefaultRmsEps;

  // Deterministic Wave32 DPP L2-norm for q and k.
  float q_sq_acc = 0.0f;
  float k_sq_acc = 0.0f;
  for (uint32_t i = lane; i < qk_dim; i += kBf16Wave32Size) {
    const float qv = sanitize_finite_f32(q_in[vec_base + i]);
    const float kv = sanitize_finite_f32(k_in[vec_base + i]);
    q_sq_acc = fma_f32(qv, qv, q_sq_acc);
    k_sq_acc = fma_f32(kv, kv, k_sq_acc);
  }
  const float q_sum_sq = wave32_dpp_reduce_sum_f32(q_sq_acc);
  const float k_sum_sq = wave32_dpp_reduce_sum_f32(k_sq_acc);

  const float q_inv_norm = rdna3_rsq_f32(q_sum_sq + safe_eps);
  const float k_inv_norm = rdna3_rsq_f32(k_sum_sq + safe_eps);

  if ((qk_dim & 1u) == 0u &&
      ((reinterpret_cast<uintptr_t>(q_out_bf16 + vec_base) & 3u) == 0u) &&
      ((reinterpret_cast<uintptr_t>(k_out_bf16 + vec_base) & 3u) == 0u)) {
    const uint32_t pairs = qk_dim >> 1u;
    uint32_t* __restrict__ q_pk = reinterpret_cast<uint32_t*>(q_out_bf16 + vec_base);
    uint32_t* __restrict__ k_pk = reinterpret_cast<uint32_t*>(k_out_bf16 + vec_base);
    for (uint32_t p = lane; p < pairs; p += kBf16Wave32Size) {
      const uint32_t i0 = p << 1u;
      const float q0 = sanitize_finite_f32(q_in[vec_base + i0]);
      const float q1 = sanitize_finite_f32(q_in[vec_base + i0 + 1u]);
      const float k0 = sanitize_finite_f32(k_in[vec_base + i0]);
      const float k1 = sanitize_finite_f32(k_in[vec_base + i0 + 1u]);
      q_pk[p] = pack_bf16x2_rne((q0 * q_inv_norm) * q_scale, (q1 * q_inv_norm) * q_scale);
      k_pk[p] = pack_bf16x2_rne((k0 * k_inv_norm) * k_scale, (k1 * k_inv_norm) * k_scale);
    }
  } else {
    for (uint32_t i = lane; i < qk_dim; i += kBf16Wave32Size) {
      const float qv = sanitize_finite_f32(q_in[vec_base + i]);
      const float kv = sanitize_finite_f32(k_in[vec_base + i]);
      q_out_bf16[vec_base + i] = f32_to_bf16_rne((qv * q_inv_norm) * q_scale);
      k_out_bf16[vec_base + i] = f32_to_bf16_rne((kv * k_inv_norm) * k_scale);
    }
  }

  if (lane == 0u) {
    const uint32_t h = static_cast<uint32_t>(bh % static_cast<uint64_t>(num_heads));
    const float raw_a = sanitize_finite_f32(alpha_in[bh]);
    const float bias_a = (dt_bias != nullptr) ? sanitize_finite_f32(dt_bias[h]) : 0.0f;
    const float sp = safe_softplus_f32(raw_a + bias_a);
    const float neg_a = (a_log != nullptr) ? -exp_f32(sanitize_finite_f32(a_log[h])) : -1.0f;
    const float raw_g = (sp == 0.0f) ? 0.0f : (sp * neg_a);
    const float g = fmax_f32(fmin_f32(raw_g, 0.0f), decay_min);
    gate_out[bh] = g;
    beta_out[bh] = safe_sigmoid_f32(beta_raw[bh]);
  }
}

// ---------------------------------------------------------------------------
// Kernel 3 (#34808): rms_norm_gated_w32_fused
//   Single-launch RMS_NORM -> MUL(w) -> MUL(UNARY(gate)) supporting SiLU & Sigmoid,
//   deterministic Wave32 DPP reduction order. 1 Wave32 per row, 8 rows per block.
//   Grid:  (ceil(num_rows / 8), 1, 1)
//   Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 4)
void rms_norm_gated_w32_fused_kernel(
    const float* x_in,                      // [num_rows, dim] (may alias out in-place)
    const float* weight,                    // [dim] or nullptr
    const float* gate_in,                   // [num_rows, dim] (may alias out in-place)
    float* out,                             // [num_rows, dim]
    uint32_t num_rows,
    uint32_t dim,
    float rms_eps,
    uint32_t gate_op_u32) {
  const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
  const uint32_t wave_id = tid >> 5u;
  const uint32_t lane = tid & (kBf16Wave32Size - 1u);

  const uint64_t row = static_cast<uint64_t>(blockIdx.x) * kBf16WavesPerBlock + wave_id;
  if (row >= static_cast<uint64_t>(num_rows) || dim == 0u) {
    return;
  }

  const uint64_t row_base = row * static_cast<uint64_t>(dim);
  const float safe_eps = (is_finite_f32(rms_eps) && rms_eps > 0.0f) ? rms_eps : kBf16DefaultRmsEps;
  const GateUnaryOp gate_op = (gate_op_u32 == static_cast<uint32_t>(GateUnaryOp::Sigmoid))
                                  ? GateUnaryOp::Sigmoid
                                  : GateUnaryOp::SiLU;

  float sq_acc = 0.0f;
  for (uint32_t i = lane; i < dim; i += kBf16Wave32Size) {
    const float v = sanitize_finite_f32(x_in[row_base + i]);
    sq_acc = fma_f32(v, v, sq_acc);
  }
  const float sum_sq = wave32_dpp_reduce_sum_f32(sq_acc);
  const float inv_rms = rdna3_rsq_f32(sum_sq / static_cast<float>(dim) + safe_eps);

  if ((dim & 1u) == 0u) {
    const uint32_t pairs = dim >> 1u;
    for (uint32_t p = lane; p < pairs; p += kBf16Wave32Size) {
      const uint32_t i0 = p << 1u;
      const uint32_t i1 = i0 + 1u;
      const float v0 = sanitize_finite_f32(x_in[row_base + i0]);
      const float v1 = sanitize_finite_f32(x_in[row_base + i1]);
      const float w0 = (weight != nullptr) ? sanitize_finite_f32(weight[i0]) : 1.0f;
      const float w1 = (weight != nullptr) ? sanitize_finite_f32(weight[i1]) : 1.0f;
      const PackedF32x2 y = packed_gated_norm_scale_f32x2(
          v0, v1, inv_rms, w0, w1, gate_in[row_base + i0], gate_in[row_base + i1], gate_op);
      out[row_base + i0] = y.lo;
      out[row_base + i1] = y.hi;
    }
  } else {
    for (uint32_t i = lane; i < dim; i += kBf16Wave32Size) {
      const float v = sanitize_finite_f32(x_in[row_base + i]);
      const float w = (weight != nullptr) ? sanitize_finite_f32(weight[i]) : 1.0f;
      const float g = apply_gate_unary_f32(gate_in[row_base + i], gate_op);
      out[row_base + i] = ((v * inv_rms) * w) * g;
    }
  }
}

// ---------------------------------------------------------------------------
// Kernel 4 (#34808): cont_unary_mul_strided_w32
//   Reads strided attention output gate view in-place: CONT(view) -> UNARY -> MUL
//   with zero intermediate copy.
//   Grid:  (ceil(total_elems / 256), 1, 1)
//   Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 4)
void cont_unary_mul_strided_w32_kernel(
    const float* mul_in,                    // contiguous [ne0, ne1, ne2, ne3] (may alias out)
    const float* gate_base,                 // strided view base pointer (may alias out when contiguous)
    StridedView4D gate_view,
    float* out,                             // contiguous [ne0, ne1, ne2, ne3]
    uint32_t gate_op_u32) {
  const uint64_t ne0 = static_cast<uint64_t>(gate_view.ne[0]);
  const uint64_t ne1 = static_cast<uint64_t>(gate_view.ne[1]);
  const uint64_t ne2 = static_cast<uint64_t>(gate_view.ne[2]);
  const uint64_t ne3 = static_cast<uint64_t>(gate_view.ne[3]);
  const uint64_t total = ne0 * ne1 * ne2 * ne3;

  const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total || ne0 == 0ull || ne1 == 0ull || ne2 == 0ull || ne3 == 0ull) {
    return;
  }

  const uint64_t i0 = idx % ne0;
  const uint64_t rem1 = idx / ne0;
  const uint64_t i1 = rem1 % ne1;
  const uint64_t rem2 = rem1 / ne1;
  const uint64_t i2 = rem2 % ne2;
  const uint64_t i3 = rem2 / ne2;

  const uint64_t gate_off = gate_view.offset +
                            i0 * gate_view.stride[0] +
                            i1 * gate_view.stride[1] +
                            i2 * gate_view.stride[2] +
                            i3 * gate_view.stride[3];

  const GateUnaryOp gate_op = (gate_op_u32 == static_cast<uint32_t>(GateUnaryOp::Sigmoid))
                                  ? GateUnaryOp::Sigmoid
                                  : GateUnaryOp::SiLU;
  const float x_val = sanitize_finite_f32(mul_in[idx]);
  const float g_val = apply_gate_unary_f32(gate_base[gate_off], gate_op);
  out[idx] = x_val * g_val;
}

// ---------------------------------------------------------------------------
// HIP Host Launch Wrappers (with alias-safety & rollback guards)
// ---------------------------------------------------------------------------

inline hipError_t launch_gdp_conv_state_bf16_fused(
    const float* x_in,
    bf16_t* conv_state_bf16,
    const float* weight,
    const float* bias,
    float* y_out,
    uint32_t batch_size,
    uint32_t channels,
    bool apply_silu,
    bool rollback_replay_active,
    uint32_t n_tokens,
    hipStream_t stream) {
  if (!can_use_bf16_conv_fusion(rollback_replay_active, n_tokens)) {
    return hipErrorInvalidValue;
  }
  if (x_in == nullptr || conv_state_bf16 == nullptr || weight == nullptr || y_out == nullptr) {
    return hipErrorInvalidValue;
  }
  if (batch_size == 0u || channels == 0u) {
    return hipSuccess;
  }
  const size_t y_bytes = static_cast<size_t>(batch_size) * static_cast<size_t>(channels) * sizeof(float);
  if (!can_fuse_alias_safe(y_out, y_bytes, x_in, y_bytes)) {
    return hipErrorInvalidValue;
  }
  const uint64_t total = static_cast<uint64_t>(batch_size) * static_cast<uint64_t>(channels);
  const uint64_t blocks = (total + kBf16BlockThreads - 1ull) / kBf16BlockThreads;
  if (blocks > 0x7fffffffull) {
    return hipErrorInvalidConfiguration;
  }
  hipLaunchKernelGGL(
      gdp_conv_state_bf16_fused_kernel,
      dim3(static_cast<uint32_t>(blocks), 1u, 1u),
      dim3(kBf16BlockThreads, 1u, 1u),
      0u,
      stream,
      x_in,
      conv_state_bf16,
      weight,
      bias,
      y_out,
      batch_size,
      channels,
      apply_silu ? 1u : 0u);
  return hipGetLastError();
}

inline hipError_t launch_gdp_prologue_bf16_fused(
    const float* q_in,
    const float* k_in,
    const float* alpha_in,
    const float* dt_bias,
    const float* a_log,
    const float* beta_raw,
    bf16_t* q_out_bf16,
    bf16_t* k_out_bf16,
    float* gate_out,
    float* beta_out,
    uint32_t batch_size,
    uint32_t num_heads,
    uint32_t qk_dim,
    float q_scale,
    float k_scale,
    float norm_eps,
    float decay_min,
    hipStream_t stream) {
  if (q_in == nullptr || k_in == nullptr || alpha_in == nullptr || beta_raw == nullptr ||
      q_out_bf16 == nullptr || k_out_bf16 == nullptr || gate_out == nullptr || beta_out == nullptr) {
    return hipErrorInvalidValue;
  }
  if (batch_size == 0u || num_heads == 0u || qk_dim == 0u) {
    return hipSuccess;
  }
  const uint64_t total_heads = static_cast<uint64_t>(batch_size) * static_cast<uint64_t>(num_heads);
  const uint64_t blocks = (total_heads + kBf16WavesPerBlock - 1ull) / kBf16WavesPerBlock;
  if (blocks > 0x7fffffffull) {
    return hipErrorInvalidConfiguration;
  }
  hipLaunchKernelGGL(
      gdp_prologue_bf16_fused_kernel,
      dim3(static_cast<uint32_t>(blocks), 1u, 1u),
      dim3(kBf16BlockThreads, 1u, 1u),
      0u,
      stream,
      q_in,
      k_in,
      alpha_in,
      dt_bias,
      a_log,
      beta_raw,
      q_out_bf16,
      k_out_bf16,
      gate_out,
      beta_out,
      batch_size,
      num_heads,
      qk_dim,
      q_scale,
      k_scale,
      norm_eps,
      decay_min);
  return hipGetLastError();
}

inline hipError_t launch_rms_norm_gated_w32_fused(
    const float* x_in,
    const float* weight,
    const float* gate_in,
    float* out,
    uint32_t num_rows,
    uint32_t dim,
    float rms_eps,
    GateUnaryOp gate_op,
    hipStream_t stream) {
  if (x_in == nullptr || gate_in == nullptr || out == nullptr) {
    return hipErrorInvalidValue;
  }
  if (num_rows == 0u || dim == 0u) {
    return hipSuccess;
  }
  const size_t io_bytes = static_cast<size_t>(num_rows) * static_cast<size_t>(dim) * sizeof(float);
  const size_t w_bytes = static_cast<size_t>(dim) * sizeof(float);
  if (!can_fuse_alias_safe(out, io_bytes, x_in, io_bytes) ||
      !can_fuse_alias_safe(out, io_bytes, gate_in, io_bytes) ||
      (weight != nullptr && !can_fuse_alias_safe(out, io_bytes, weight, w_bytes))) {
    return hipErrorInvalidValue;
  }
  const uint64_t blocks = (static_cast<uint64_t>(num_rows) + kBf16WavesPerBlock - 1ull) / kBf16WavesPerBlock;
  if (blocks > 0x7fffffffull) {
    return hipErrorInvalidConfiguration;
  }
  hipLaunchKernelGGL(
      rms_norm_gated_w32_fused_kernel,
      dim3(static_cast<uint32_t>(blocks), 1u, 1u),
      dim3(kBf16BlockThreads, 1u, 1u),
      0u,
      stream,
      x_in,
      weight,
      gate_in,
      out,
      num_rows,
      dim,
      rms_eps,
      static_cast<uint32_t>(gate_op));
  return hipGetLastError();
}

inline hipError_t launch_cont_unary_mul_strided_w32(
    const float* mul_in,
    const float* gate_base,
    size_t gate_buffer_bytes,
    const StridedView4D& gate_view,
    float* out,
    GateUnaryOp gate_op,
    hipStream_t stream) {
  if (mul_in == nullptr || gate_base == nullptr || out == nullptr) {
    return hipErrorInvalidValue;
  }
  uint64_t total = 1ull;
  for (int d = 0; d < 4; ++d) {
    const uint64_t n = static_cast<uint64_t>(gate_view.ne[d]);
    if (n == 0ull) {
      return hipSuccess;
    }
    if (total > (std::numeric_limits<size_t>::max() / sizeof(float)) / n) {
      return hipErrorInvalidValue;
    }
    total *= n;
  }
  uint64_t max_gate_off = gate_view.offset;
  for (int d = 0; d < 4; ++d) {
    const uint64_t span_n = static_cast<uint64_t>(gate_view.ne[d]) - 1ull;
    if (span_n > 0ull && gate_view.stride[d] > (std::numeric_limits<uint64_t>::max() - max_gate_off) / span_n) {
      return hipErrorInvalidValue;
    }
    max_gate_off += span_n * gate_view.stride[d];
  }
  if (max_gate_off >= std::numeric_limits<size_t>::max() / sizeof(float)) {
    return hipErrorInvalidValue;
  }
  const size_t required_gate_bytes = static_cast<size_t>(max_gate_off + 1ull) * sizeof(float);
  if (gate_buffer_bytes < required_gate_bytes) {
    return hipErrorInvalidValue;
  }
  const size_t out_bytes = static_cast<size_t>(total) * sizeof(float);
  if (!can_fuse_alias_safe(out, out_bytes, mul_in, out_bytes) ||
      !can_fuse_strided_alias_safe(out, out_bytes, gate_base, gate_buffer_bytes,
                                   is_contiguous_view_4d(gate_view))) {
    return hipErrorInvalidValue;
  }
  const uint64_t blocks = (total + kBf16BlockThreads - 1ull) / kBf16BlockThreads;
  if (blocks > 0x7fffffffull) {
    return hipErrorInvalidConfiguration;
  }
  hipLaunchKernelGGL(
      cont_unary_mul_strided_w32_kernel,
      dim3(static_cast<uint32_t>(blocks), 1u, 1u),
      dim3(kBf16BlockThreads, 1u, 1u),
      0u,
      stream,
      mul_in,
      gate_base,
      gate_view,
      out,
      static_cast<uint32_t>(gate_op));
  return hipGetLastError();
}

#endif // defined(__HIPCC__)

// ===========================================================================
// PART 2: C++20 Host Reference Implementations (Bit-Exact Mirror of Device)
// ===========================================================================

// 1. gdp_conv_state_bf16_fused (host reference; returns false if rollback/replay guard triggers)
inline bool gdp_conv_state_bf16_fused(
    const float* x_in,
    bf16_t* conv_state_bf16,
    const float* weight,
    const float* bias,
    float* y_out,
    uint32_t batch_size,
    uint32_t channels,
    bool apply_silu = true,
    bool rollback_replay_active = false,
    uint32_t n_tokens = 1u) {
  if (!can_use_bf16_conv_fusion(rollback_replay_active, n_tokens)) {
    return false;
  }
  if (batch_size == 0u || channels == 0u) {
    return true;
  }
  if (x_in == nullptr || conv_state_bf16 == nullptr || weight == nullptr || y_out == nullptr) {
    return false;
  }
  const size_t y_bytes = static_cast<size_t>(batch_size) * static_cast<size_t>(channels) * sizeof(float);
  if (!can_fuse_alias_safe(y_out, y_bytes, x_in, y_bytes)) {
    return false;
  }

  const uint64_t total = static_cast<uint64_t>(batch_size) * static_cast<uint64_t>(channels);
  for (uint64_t idx = 0ull; idx < total; ++idx) {
    const uint64_t c = idx % static_cast<uint64_t>(channels);
    const uint64_t state_base = idx * kBf16ConvStateLen;
    const uint64_t weight_base = c * kBf16ConvKernel;

    const bf16_t s0_b16 = conv_state_bf16[state_base + 0ull];
    const bf16_t s1_b16 = conv_state_bf16[state_base + 1ull];
    const bf16_t s2_b16 = conv_state_bf16[state_base + 2ull];
    const bf16_t x0_b16 = f32_to_bf16_rne(sanitize_finite_f32(x_in[idx]));

    conv_state_bf16[state_base + 0ull] = s1_b16;
    conv_state_bf16[state_base + 1ull] = s2_b16;
    conv_state_bf16[state_base + 2ull] = x0_b16;

    const float w0 = sanitize_finite_f32(weight[weight_base + 0ull]);
    const float w1 = sanitize_finite_f32(weight[weight_base + 1ull]);
    const float w2 = sanitize_finite_f32(weight[weight_base + 2ull]);
    const float w3 = sanitize_finite_f32(weight[weight_base + 3ull]);

    float acc = (bias != nullptr) ? sanitize_finite_f32(bias[c]) : 0.0f;
    acc = fma_f32(w0, bf16_to_f32(s0_b16), acc);
    acc = fma_f32(w1, bf16_to_f32(s1_b16), acc);
    acc = fma_f32(w2, bf16_to_f32(s2_b16), acc);
    acc = fma_f32(w3, bf16_to_f32(x0_b16), acc);

    y_out[idx] = apply_silu ? safe_silu_f32(acc) : acc;
  }
  return true;
}

// F32 rollback/replay conv-state path (used whenever rollback_replay_active || n_tokens != 1).
inline bool gdp_conv_state_f32_rollback(
    const float* x_in,
    float* conv_state_f32,
    const float* weight,
    const float* bias,
    float* y_out,
    uint32_t batch_size,
    uint32_t channels,
    bool apply_silu = true) {
  if (batch_size == 0u || channels == 0u) {
    return true;
  }
  if (x_in == nullptr || conv_state_f32 == nullptr || weight == nullptr || y_out == nullptr) {
    return false;
  }
  const uint64_t total = static_cast<uint64_t>(batch_size) * static_cast<uint64_t>(channels);
  for (uint64_t idx = 0ull; idx < total; ++idx) {
    const uint64_t c = idx % static_cast<uint64_t>(channels);
    const uint64_t state_base = idx * kBf16ConvStateLen;
    const uint64_t weight_base = c * kBf16ConvKernel;

    const float s0 = sanitize_finite_f32(conv_state_f32[state_base + 0ull]);
    const float s1 = sanitize_finite_f32(conv_state_f32[state_base + 1ull]);
    const float s2 = sanitize_finite_f32(conv_state_f32[state_base + 2ull]);
    const float x0 = sanitize_finite_f32(x_in[idx]);

    conv_state_f32[state_base + 0ull] = s1;
    conv_state_f32[state_base + 1ull] = s2;
    conv_state_f32[state_base + 2ull] = x0;

    float acc = (bias != nullptr) ? sanitize_finite_f32(bias[c]) : 0.0f;
    acc = fma_f32(sanitize_finite_f32(weight[weight_base + 0ull]), s0, acc);
    acc = fma_f32(sanitize_finite_f32(weight[weight_base + 1ull]), s1, acc);
    acc = fma_f32(sanitize_finite_f32(weight[weight_base + 2ull]), s2, acc);
    acc = fma_f32(sanitize_finite_f32(weight[weight_base + 3ull]), x0, acc);

    y_out[idx] = apply_silu ? safe_silu_f32(acc) : acc;
  }
  return true;
}

// 2. gdp_prologue_bf16_fused (host reference)
inline bool gdp_prologue_bf16_fused(
    const float* q_in,
    const float* k_in,
    const float* alpha_in,
    const float* dt_bias,
    const float* a_log,
    const float* beta_raw,
    bf16_t* q_out_bf16,
    bf16_t* k_out_bf16,
    float* gate_out,
    float* beta_out,
    uint32_t batch_size,
    uint32_t num_heads,
    uint32_t qk_dim,
    float q_scale,
    float k_scale,
    float norm_eps = kBf16DefaultRmsEps,
    float decay_min = kBf16DefaultDecayMin) {
  if (batch_size == 0u || num_heads == 0u || qk_dim == 0u) {
    return true;
  }
  if (q_in == nullptr || k_in == nullptr || alpha_in == nullptr || beta_raw == nullptr ||
      q_out_bf16 == nullptr || k_out_bf16 == nullptr || gate_out == nullptr || beta_out == nullptr) {
    return false;
  }

  const float safe_eps = (is_finite_f32(norm_eps) && norm_eps > 0.0f) ? norm_eps : kBf16DefaultRmsEps;
  const uint64_t total_heads = static_cast<uint64_t>(batch_size) * static_cast<uint64_t>(num_heads);

  for (uint64_t bh = 0ull; bh < total_heads; ++bh) {
    const uint64_t vec_base = bh * static_cast<uint64_t>(qk_dim);

    float q_lanes[kBf16Wave32Size];
    float k_lanes[kBf16Wave32Size];
    for (uint32_t lane = 0u; lane < kBf16Wave32Size; ++lane) {
      float q_acc = 0.0f;
      float k_acc = 0.0f;
      for (uint32_t i = lane; i < qk_dim; i += kBf16Wave32Size) {
        const float qv = sanitize_finite_f32(q_in[vec_base + i]);
        const float kv = sanitize_finite_f32(k_in[vec_base + i]);
        q_acc = fma_f32(qv, qv, q_acc);
        k_acc = fma_f32(kv, kv, k_acc);
      }
      q_lanes[lane] = q_acc;
      k_lanes[lane] = k_acc;
    }

    const float q_sum_sq = host_wave32_dpp_reduce_sum_f32(q_lanes);
    const float k_sum_sq = host_wave32_dpp_reduce_sum_f32(k_lanes);

    const float q_inv_norm = rdna3_rsq_f32(q_sum_sq + safe_eps);
    const float k_inv_norm = rdna3_rsq_f32(k_sum_sq + safe_eps);

    for (uint32_t i = 0u; i < qk_dim; ++i) {
      const float qv = sanitize_finite_f32(q_in[vec_base + i]);
      const float kv = sanitize_finite_f32(k_in[vec_base + i]);
      q_out_bf16[vec_base + i] = f32_to_bf16_rne((qv * q_inv_norm) * q_scale);
      k_out_bf16[vec_base + i] = f32_to_bf16_rne((kv * k_inv_norm) * k_scale);
    }

    const uint32_t h = static_cast<uint32_t>(bh % static_cast<uint64_t>(num_heads));
    const float raw_a = sanitize_finite_f32(alpha_in[bh]);
    const float bias_a = (dt_bias != nullptr) ? sanitize_finite_f32(dt_bias[h]) : 0.0f;
    const float sp = safe_softplus_f32(raw_a + bias_a);
    const float neg_a = (a_log != nullptr) ? -exp_f32(sanitize_finite_f32(a_log[h])) : -1.0f;
    gate_out[bh] = fmax_f32(fmin_f32(sp * neg_a, 0.0f), decay_min);
    beta_out[bh] = safe_sigmoid_f32(beta_raw[bh]);
  }
  return true;
}

// 3. rms_norm_gated_w32_fused (host reference; bit-exact Wave32 DPP reduction mirror)
inline bool rms_norm_gated_w32_fused(
    const float* x_in,
    const float* weight,
    const float* gate_in,
    float* out,
    uint32_t num_rows,
    uint32_t dim,
    float rms_eps,
    GateUnaryOp gate_op) {
  if (num_rows == 0u || dim == 0u) {
    return true;
  }
  if (x_in == nullptr || gate_in == nullptr || out == nullptr) {
    return false;
  }
  const size_t io_bytes = static_cast<size_t>(num_rows) * static_cast<size_t>(dim) * sizeof(float);
  const size_t w_bytes = static_cast<size_t>(dim) * sizeof(float);
  if (!can_fuse_alias_safe(out, io_bytes, x_in, io_bytes) ||
      !can_fuse_alias_safe(out, io_bytes, gate_in, io_bytes) ||
      (weight != nullptr && !can_fuse_alias_safe(out, io_bytes, weight, w_bytes))) {
    return false;
  }

  const float safe_eps = (is_finite_f32(rms_eps) && rms_eps > 0.0f) ? rms_eps : kBf16DefaultRmsEps;
  for (uint32_t row = 0u; row < num_rows; ++row) {
    const uint64_t row_base = static_cast<uint64_t>(row) * static_cast<uint64_t>(dim);
    float lanes[kBf16Wave32Size];
    for (uint32_t lane = 0u; lane < kBf16Wave32Size; ++lane) {
      float acc = 0.0f;
      for (uint32_t i = lane; i < dim; i += kBf16Wave32Size) {
        const float v = sanitize_finite_f32(x_in[row_base + i]);
        acc = fma_f32(v, v, acc);
      }
      lanes[lane] = acc;
    }
    const float sum_sq = host_wave32_dpp_reduce_sum_f32(lanes);
    const float inv_rms = rdna3_rsq_f32(sum_sq / static_cast<float>(dim) + safe_eps);

    uint32_t i = 0u;
    for (; i + 1u < dim; i += 2u) {
      const float v0 = sanitize_finite_f32(x_in[row_base + i]);
      const float v1 = sanitize_finite_f32(x_in[row_base + i + 1u]);
      const float w0 = (weight != nullptr) ? sanitize_finite_f32(weight[i]) : 1.0f;
      const float w1 = (weight != nullptr) ? sanitize_finite_f32(weight[i + 1u]) : 1.0f;
      const PackedF32x2 y = packed_gated_norm_scale_f32x2(
          v0, v1, inv_rms, w0, w1, gate_in[row_base + i], gate_in[row_base + i + 1u], gate_op);
      out[row_base + i] = y.lo;
      out[row_base + i + 1u] = y.hi;
    }
    if (i < dim) {
      const float v = sanitize_finite_f32(x_in[row_base + i]);
      const float w = (weight != nullptr) ? sanitize_finite_f32(weight[i]) : 1.0f;
      const float g = apply_gate_unary_f32(gate_in[row_base + i], gate_op);
      out[row_base + i] = ((v * inv_rms) * w) * g;
    }
  }
  return true;
}

// 4. cont_unary_mul_strided_w32 (host reference; zero intermediate copy)
inline bool cont_unary_mul_strided_w32(
    const float* mul_in,
    const float* gate_base,
    size_t gate_buffer_bytes,
    const StridedView4D& gate_view,
    float* out,
    GateUnaryOp gate_op) {
  if (mul_in == nullptr || gate_base == nullptr || out == nullptr) {
    return false;
  }
  const uint64_t ne0 = static_cast<uint64_t>(gate_view.ne[0]);
  const uint64_t ne1 = static_cast<uint64_t>(gate_view.ne[1]);
  const uint64_t ne2 = static_cast<uint64_t>(gate_view.ne[2]);
  const uint64_t ne3 = static_cast<uint64_t>(gate_view.ne[3]);
  uint64_t total = 1ull;
  for (int d = 0; d < 4; ++d) {
    const uint64_t n = static_cast<uint64_t>(gate_view.ne[d]);
    if (n == 0ull) {
      return true;
    }
    if (total > (std::numeric_limits<size_t>::max() / sizeof(float)) / n) {
      return false;
    }
    total *= n;
  }
  uint64_t max_gate_off = gate_view.offset;
  for (int d = 0; d < 4; ++d) {
    const uint64_t span_n = static_cast<uint64_t>(gate_view.ne[d]) - 1ull;
    if (span_n > 0ull && gate_view.stride[d] > (std::numeric_limits<uint64_t>::max() - max_gate_off) / span_n) {
      return false;
    }
    max_gate_off += span_n * gate_view.stride[d];
  }
  if (max_gate_off >= std::numeric_limits<size_t>::max() / sizeof(float)) {
    return false;
  }
  const size_t required_gate_bytes = static_cast<size_t>(max_gate_off + 1ull) * sizeof(float);
  if (gate_buffer_bytes < required_gate_bytes) {
    return false;
  }
  const size_t out_bytes = static_cast<size_t>(total) * sizeof(float);
  if (!can_fuse_alias_safe(out, out_bytes, mul_in, out_bytes) ||
      !can_fuse_strided_alias_safe(out, out_bytes, gate_base, gate_buffer_bytes,
                                   is_contiguous_view_4d(gate_view))) {
    return false;
  }

  for (uint64_t i3 = 0ull; i3 < ne3; ++i3) {
    for (uint64_t i2 = 0ull; i2 < ne2; ++i2) {
      for (uint64_t i1 = 0ull; i1 < ne1; ++i1) {
        for (uint64_t i0 = 0ull; i0 < ne0; ++i0) {
          const uint64_t idx = i0 + ne0 * (i1 + ne1 * (i2 + ne2 * i3));
          const uint64_t gate_off = gate_view.offset +
                                    i0 * gate_view.stride[0] +
                                    i1 * gate_view.stride[1] +
                                    i2 * gate_view.stride[2] +
                                    i3 * gate_view.stride[3];
          const float x_val = sanitize_finite_f32(mul_in[idx]);
          const float g_val = apply_gate_unary_f32(gate_base[gate_off], gate_op);
          out[idx] = x_val * g_val;
        }
      }
    }
  }
  return true;
}

} // namespace strata::nemochonk::hip
