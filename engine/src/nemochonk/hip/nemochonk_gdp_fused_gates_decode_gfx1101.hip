// Dedicated AMD RDNA 3 (gfx1101 / RX 7800 XT) Wave32 HIP kernels + C++20 host
// reference implementations for NemoChonk-Nano-95B-A7B-Preview Phase 7:
//   1. Port of mistral/Mistral5-NemoChonk-Preview#21 — Fused GDP Gates (`gdp_gates_fused`):
//      - Reads strided slices of fused `w_decay_beta` projection (`alpha_logits`, `beta_logits`)
//        + `A_log` + `dt_bias` + optional `decay_lower_bound`.
//      - Computes FP32 `log_decay = -exp(A_log) * softplus(alpha + dt_bias)` using numerically
//        stable softplus (linear `x` for `x > 20.0f`, `log1p(exp(x))` otherwise) and optional
//        clamp `max(log_decay, decay_lower_bound)`.
//      - Computes FP32 `beta = 1.0f / (1.0f + exp(-beta_logits))`.
//      - Eliminates 7-9 small per-layer kernels across 32 GDP layers (+8% c=1, +5% c=4, +2% c=16).
//   2. Port of mistral/Mistral5-NemoChonk-Preview#15 — Register-Resident Fused Recurrent GDP
//      Householder-3 Decode (`fused_recurrent_gdp_decode`):
//      - Keeps state tile `b_h [BV, BK]` resident in FP32 registers across all `n_h = 3`
//        Householder updates AND speculative MTP windows (`spec_len = 1..4`).
//      - Fuses `A_log` / `dt_bias` / `decay_lower_bound` / FP32 `sigmoid(beta_logits)` directly
//        inside the decode kernel (19 -> 1 launches at spec_len=1, 20 -> 1 at spec_len=4).
//      - Preserves `NULL_BLOCK_ID = 0`, `PAD_SLOT_ID = -1`, and MTP per-token snapshot rollback
//        (`snapshot_slot_id` / `rollback_to_step`) with exact Delta-KLD = 0.0 restoration.
//
// RDNA 3 (gfx1101) invariants:
//   - Strict Wave32 (warpSize == 32, __shfl_xor(v, offset, 32), no raw mov_dpp intrinsics)
//   - __launch_bounds__(256, 2) on every __global__ kernel
//   - Explicit 16-byte aligned static LDS (< 4 KiB per workgroup), zero dynamic shared memory
//   - int64_t tensor indexing (zero 32-bit overflow at 1M context)
//   - Zero static getenv, zero raw atoi, zero hipGraph APIs, zero nontemporal/slc=1 loads

#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include <bit>
#include "../nemochonk_config.hpp"

#if __has_include("strata/gfx1101/arch_and_mem.cuh")
#include "strata/gfx1101/arch_and_mem.cuh"
#include "strata/gfx1101/wave32_dpp.cuh"
#include "strata/gfx1101/fast_math_asm.cuh"
#else
#include "../../../include/strata/gfx1101/arch_and_mem.cuh"
#include "../../../include/strata/gfx1101/wave32_dpp.cuh"
#include "../../../include/strata/gfx1101/fast_math_asm.cuh"
#endif

#if defined(__has_include)
#if __has_include("../../kernels/hip/gfx1101_rdna3_isa_primitives.cuh")
#include "../../kernels/hip/gfx1101_rdna3_isa_primitives.cuh"
#define NEMOCHONK_GDP_HAS_RDNA3_ISA_PRIMITIVES 1
#endif
#endif

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define NC_GDP_FUSED_HD __host__ __device__ __forceinline__
#define NC_GDP_FUSED_DEV __device__ __forceinline__
#else
#define NC_GDP_FUSED_HD inline
#endif

#if defined(__HIP_DEVICE_COMPILE__)
#if defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE != 32)
#error "nemochonk_gdp_fused_gates_decode_gfx1101.hip requires Wave32 (__AMDGCN_WAVEFRONT_SIZE == 32) on gfx1101."
#endif
#endif

namespace strata::nemochonk::hip {

// ---------------------------------------------------------------------------
// Hardware & Architecture Constants (gfx1101 Wave32, NemoChonk-Nano GDP)
// ---------------------------------------------------------------------------

inline constexpr uint32_t kGdpFusedWaveSize = 32u;
inline constexpr uint32_t kGdpFusedBlockThreads = 256u; // 8 Wave32 waves per workgroup
inline constexpr uint32_t kGdpFusedWavesPerBlock = kGdpFusedBlockThreads / kGdpFusedWaveSize; // 8
inline constexpr int32_t kGdpFusedQkDim = static_cast<int32_t>(kGdpQkDim);                    // 128
inline constexpr int32_t kGdpFusedVDim = static_cast<int32_t>(kGdpVDim);                      // 64
inline constexpr int32_t kGdpFusedHouseholderOrder = static_cast<int32_t>(kGdpHouseholderOrder); // 3
inline constexpr int32_t kGdpFusedMaxSpecLen = 4;

// Register-resident state tile b_h [BV, BK]:
//   BK = 128 (4 elements per lane across 32 Wave32 lanes)
//   BV = 8 rows per Wave32 wave (8 waves x 8 rows = 64 = v_dim)
//   State registers per thread = BV * (BK / 32) = 8 * 4 = 32 FP32 registers
inline constexpr int32_t kGdpFusedTileBK = kGdpFusedQkDim;
inline constexpr int32_t kGdpFusedQkPerLane = kGdpFusedTileBK / static_cast<int32_t>(kGdpFusedWaveSize); // 4
inline constexpr int32_t kGdpFusedTileBV = kGdpFusedVDim / static_cast<int32_t>(kGdpFusedWavesPerBlock);  // 8

// Upstream slot/block sentinel IDs (Mistral5#15)
inline constexpr int32_t NULL_BLOCK_ID = 0;
inline constexpr int32_t PAD_SLOT_ID = -1;

// Numerical constants (Mistral5#21)
inline constexpr float kGdpSoftplusLinearThreshold = 20.0f;
inline constexpr float kGdpSoftplusUnderflowLimit = -80.0f;
inline constexpr float kGdpSigmoidUnderflowLimit = -80.0f;
inline constexpr float kGdpFusedKeyNormEps = 1.0e-12f;

// Baseline unfused kernel launch counts per GDP layer (Mistral5#15 & #21)
inline constexpr uint32_t kGdpBaselineDecodeLaunchesSpec1 = 19u;
inline constexpr uint32_t kGdpBaselineDecodeLaunchesSpecN = 20u;
inline constexpr uint32_t kGdpBaselineGateLaunchesPerLayer = 8u; // Eliminates 7-9 small per-layer kernels

static_assert(kGdpFusedBlockThreads == kGdpFusedWaveSize * kGdpFusedWavesPerBlock,
              "Block size must be an exact multiple of Wave32");
static_assert(kGdpFusedQkPerLane * static_cast<int32_t>(kGdpFusedWaveSize) == kGdpFusedQkDim,
              "qk_dim must be evenly divisible by Wave32");
static_assert(kGdpFusedTileBV * static_cast<int32_t>(kGdpFusedWavesPerBlock) == kGdpFusedVDim,
              "v_dim must be evenly divisible by waves per block");
static_assert(kGdpFusedHouseholderOrder == 3, "NemoChonk GDP Householder order must be 3");

// ---------------------------------------------------------------------------
// Telemetry & Parameter Structs
// ---------------------------------------------------------------------------

struct KernelLaunchStats {
  uint32_t baseline_launches_per_layer = 0u;
  uint32_t fused_launches_per_layer = 0u;
  uint32_t launches_per_layer = 0u; // Verified == 1 for fused decode
  uint32_t launches_saved_per_layer = 0u;
  uint32_t num_gdp_layers = kNumGdpLayers; // 32
  uint32_t total_baseline_launches = 0u;
  uint32_t total_fused_launches = 0u;
  uint32_t total_launches_saved = 0u;
  int32_t spec_len = 1;
  bool gates_fused = true;
  bool state_register_resident = true;
};

inline KernelLaunchStats compute_gdp_decode_launch_stats(
    int32_t spec_len,
    uint32_t num_layers = kNumGdpLayers) {
  KernelLaunchStats stats{};
  const int32_t clamped_spec = (spec_len < 1) ? 1 : ((spec_len > kGdpFusedMaxSpecLen) ? kGdpFusedMaxSpecLen : spec_len);
  stats.spec_len = clamped_spec;
  stats.num_gdp_layers = num_layers;
  stats.baseline_launches_per_layer =
      (clamped_spec == 1) ? kGdpBaselineDecodeLaunchesSpec1 : kGdpBaselineDecodeLaunchesSpecN;
  stats.fused_launches_per_layer = 1u;
  stats.launches_per_layer = 1u;
  stats.launches_saved_per_layer = stats.baseline_launches_per_layer - stats.fused_launches_per_layer;
  stats.total_baseline_launches = stats.baseline_launches_per_layer * num_layers;
  stats.total_fused_launches = stats.fused_launches_per_layer * num_layers;
  stats.total_launches_saved = stats.launches_saved_per_layer * num_layers;
  stats.gates_fused = true;
  stats.state_register_resident = true;
  return stats;
}

inline KernelLaunchStats compute_gdp_gates_launch_stats(uint32_t num_layers = kNumGdpLayers) {
  KernelLaunchStats stats{};
  stats.spec_len = 1;
  stats.num_gdp_layers = num_layers;
  stats.baseline_launches_per_layer = kGdpBaselineGateLaunchesPerLayer;
  stats.fused_launches_per_layer = 1u;
  stats.launches_per_layer = 1u;
  stats.launches_saved_per_layer = stats.baseline_launches_per_layer - stats.fused_launches_per_layer;
  stats.total_baseline_launches = stats.baseline_launches_per_layer * num_layers;
  stats.total_fused_launches = stats.fused_launches_per_layer * num_layers;
  stats.total_launches_saved = stats.launches_saved_per_layer * num_layers;
  stats.gates_fused = true;
  stats.state_register_resident = false;
  return stats;
}

struct GdpGatesFusedParams {
  int32_t num_tokens = 0;
  int32_t num_heads = static_cast<int32_t>(kGdpNumVHeads); // 24
  int32_t num_beta_per_head = 1;                           // 1 for scalar beta, or 3 for Householder-3
  int64_t w_row_stride = 0;                                // <= 0 defaults to num_heads * (1 + num_beta_per_head)
  int64_t alpha_col_offset = 0;                            // Column offset of alpha_logits inside w_decay_beta
  int64_t alpha_head_stride = 1;                           // Element stride between heads for alpha_logits
  int64_t beta_col_offset = -1;                            // < 0 defaults to alpha_col_offset + num_heads * alpha_head_stride
  int64_t beta_head_stride = 1;                            // Element stride between beta entries inside w_decay_beta
  bool has_decay_lower_bound = false;
  float decay_lower_bound = -20.0f;
  const int32_t* slot_ids = nullptr; // Optional per-token slot IDs (NULL_BLOCK_ID=0 / PAD_SLOT_ID=-1 skipped)
};

struct GdpFusedDecodeParams {
  int32_t batch_size = 0;
  int32_t spec_len = 1;                                    // 1..4 speculative MTP tokens per batch item
  int32_t num_heads = static_cast<int32_t>(kGdpNumVHeads); // 24
  int32_t num_state_slots = 0;                             // Total slots in state_pool (slot 0 is reserved NULL_BLOCK_ID)
  int32_t num_snapshot_slots = 0;                          // Total slots in snapshot_pool (slot 0 is reserved NULL_BLOCK_ID)
  int32_t snapshot_stride_steps = kGdpFusedMaxSpecLen + 1; // Steps per snapshot slot (step 0 = pre-spec, 1..spec_len = post-step)
  int64_t w_row_stride = 0;                                // <= 0 defaults to num_heads * (1 + 3)
  int64_t alpha_col_offset = 0;
  int64_t alpha_head_stride = 1;
  int64_t beta_col_offset = -1; // < 0 defaults to alpha_col_offset + num_heads * alpha_head_stride
  int64_t beta_head_stride = 1;
  bool has_decay_lower_bound = false;
  float decay_lower_bound = -20.0f;
  float q_scale = 0.0f;      // <= 0.0f defaults to 1.0f / sqrt(kGdpFusedQkDim)
  float beta_scale = 1.0f;   // 1.0f for sigmoid in (0,1), or 2.0f for full Householder reflection in (0,2)
  bool l2_norm_keys = true;  // L2-normalize Householder reflection keys
  bool l2_norm_queries = false;
};

// ---------------------------------------------------------------------------
// Portable Math Helpers (HIP Device + Host C++20)
// ---------------------------------------------------------------------------

NC_GDP_FUSED_HD bool gdp_fused_isnan_f32(float x) {
#if defined(__HIP_DEVICE_COMPILE__)
  return isnan(x);
#else
  return std::isnan(x);
#endif
}

NC_GDP_FUSED_HD bool gdp_fused_isfinite_f32(float x) {
#if defined(__HIP_DEVICE_COMPILE__)
  return isfinite(x);
#else
  return std::isfinite(x);
#endif
}

NC_GDP_FUSED_HD float gdp_fused_exp_f32(float x) {
#if defined(__HIP_DEVICE_COMPILE__)
  return expf(x);
#else
  return std::exp(x);
#endif
}

NC_GDP_FUSED_HD float gdp_fused_log1p_f32(float x) {
#if defined(__HIP_DEVICE_COMPILE__)
  return log1pf(x);
#else
  return std::log1p(x);
#endif
}

NC_GDP_FUSED_HD float gdp_fused_sqrt_f32(float x) {
#if defined(__HIP_DEVICE_COMPILE__)
  return sqrtf(x);
#else
  return std::sqrt(x);
#endif
}

NC_GDP_FUSED_HD float gdp_fused_rsqrt_f32(float x) {
#if defined(__HIP_DEVICE_COMPILE__)
  return rsqrtf(x);
#else
  return 1.0f / std::sqrt(x);
#endif
}

NC_GDP_FUSED_HD float gdp_fused_fma_f32(float a, float b, float c) {
#if defined(__HIP_DEVICE_COMPILE__)
  return fmaf(a, b, c);
#else
  return std::fma(a, b, c);
#endif
}

NC_GDP_FUSED_HD float gdp_fused_sanitize_f32(float x) {
  return strata::gfx1101::math::sanitize_finite_f32(x);
}

// Numerically stable softplus (Mistral5#21):
//   - linear `x` for `x > 20.0f` (prevents expf overflow/NaN at x = 25, 80, etc.)
//   - `log1p(exp(x))` otherwise (0.0f below -80.0f underflow floor)
NC_GDP_FUSED_HD float gdp_stable_softplus_f32(float x) {
  if (gdp_fused_isnan_f32(x)) {
    return 0.0f;
  }
  if (x > kGdpSoftplusLinearThreshold) {
    return gdp_fused_isfinite_f32(x) ? x : 104.0f;
  }
  if (x < kGdpSoftplusUnderflowLimit) {
    return 0.0f;
  }
  return gdp_fused_log1p_f32(gdp_fused_exp_f32(x));
}

// Fused FP32 log_decay = -exp(A_log) * softplus(alpha + dt_bias) with optional lower-bound clamp.
NC_GDP_FUSED_HD float gdp_compute_log_decay_f32(
    float alpha_logit,
    float a_log,
    float dt_bias,
    bool has_decay_lower_bound,
    float decay_lower_bound) {
  const float x = gdp_fused_sanitize_f32(alpha_logit) + gdp_fused_sanitize_f32(dt_bias);
  const float sp = gdp_stable_softplus_f32(x);
  const float a_exp = gdp_fused_exp_f32(gdp_fused_sanitize_f32(a_log));
  float log_decay = (sp == 0.0f) ? 0.0f : (-a_exp * sp);
  if (has_decay_lower_bound && log_decay < decay_lower_bound) {
    log_decay = decay_lower_bound;
  }
  return log_decay;
}

// Fused FP32 beta = 1.0f / (1.0f + exp(-beta_logits)), overflow-safe for large negative logits.
NC_GDP_FUSED_HD float gdp_sigmoid_f32(float beta_logit) {
  return strata::gfx1101::math::safe_sigmoid_f32(beta_logit);
}

NC_GDP_FUSED_HD bool gdp_is_valid_slot(int32_t slot_id, int32_t num_slots) {
  return (slot_id != PAD_SLOT_ID) && (slot_id != NULL_BLOCK_ID) && (slot_id > 0) && (slot_id < num_slots);
}

// ---------------------------------------------------------------------------
// 64-bit Offset Helpers (1M+ Context / Large State Pool Safe)
// ---------------------------------------------------------------------------

NC_GDP_FUSED_HD int64_t gdp_state_slot_offset_i64(
    int32_t slot_id,
    int32_t head_idx,
    int32_t num_heads) {
  return (static_cast<int64_t>(slot_id) * static_cast<int64_t>(num_heads) + static_cast<int64_t>(head_idx)) *
         static_cast<int64_t>(kGdpFusedVDim) * static_cast<int64_t>(kGdpFusedQkDim);
}

NC_GDP_FUSED_HD int64_t gdp_snapshot_slot_offset_i64(
    int32_t snapshot_slot_id,
    int32_t step_idx,
    int32_t snapshot_stride_steps,
    int32_t head_idx,
    int32_t num_heads) {
  const int64_t flat_slot =
      static_cast<int64_t>(snapshot_slot_id) * static_cast<int64_t>(snapshot_stride_steps) +
      static_cast<int64_t>(step_idx);
  return (flat_slot * static_cast<int64_t>(num_heads) + static_cast<int64_t>(head_idx)) *
         static_cast<int64_t>(kGdpFusedVDim) * static_cast<int64_t>(kGdpFusedQkDim);
}

NC_GDP_FUSED_HD int64_t gdp_resolve_w_row_stride(
    int64_t w_row_stride,
    int32_t num_heads,
    int32_t num_beta_per_head) {
  if (w_row_stride > 0) {
    return w_row_stride;
  }
  return static_cast<int64_t>(num_heads) * static_cast<int64_t>(1 + num_beta_per_head);
}

NC_GDP_FUSED_HD int64_t gdp_resolve_beta_col_offset(
    int64_t beta_col_offset,
    int64_t alpha_col_offset,
    int64_t alpha_head_stride,
    int32_t num_heads) {
  if (beta_col_offset >= 0) {
    return beta_col_offset;
  }
  return alpha_col_offset + static_cast<int64_t>(num_heads) * alpha_head_stride;
}

// ===========================================================================
// PART 1: HIP Device Kernels (__HIPCC__ only, gfx1101 Wave32)
// ===========================================================================
#if defined(__HIPCC__)

// RDNA3 (gfx1101) MALL-resident 128-bit load (glc=0, slc=0, dlc=0 — strictly NO dlc bypass)
// for hot GDP recurrent state b_h [BV, BK] so state tiles remain resident in 64 MiB MALL.
NC_GDP_FUSED_DEV float4 gdp_rdna3_global_load_b128_mall(const float* addr) noexcept {
  const auto raw = strata::gfx1101::isa::global_load_b128_mall_cached(addr);
  return make_float4(std::bit_cast<float>(raw.w0), std::bit_cast<float>(raw.w1),
                     std::bit_cast<float>(raw.w2), std::bit_cast<float>(raw.w3));
}

// Alignment-safe MALL-resident 128-bit state load for 4 contiguous FP32 elements.
NC_GDP_FUSED_DEV float4 gdp_load_state_vec4_mall(const float* ptr) noexcept {
  if ((reinterpret_cast<uintptr_t>(ptr) & static_cast<uintptr_t>(15u)) == 0u) {
    return gdp_rdna3_global_load_b128_mall(ptr);
  }
  float4 val;
  val.x = ptr[0];
  val.y = ptr[1];
  val.z = ptr[2];
  val.w = ptr[3];
  return val;
}

// Strict Wave32 zero-LDS butterfly sum reduction (16 -> 8 -> 4 -> 2 -> 1):
//   - gfx1101 (__GFX11__): v_permlanex16_b32 + safe __builtin_amdgcn_update_dpp (old=0, bound_ctrl=true)
//   - Non-gfx11 fallback: __shfl_xor (width=32, zero LDS)
NC_GDP_FUSED_DEV float gdp_fused_wave32_reduce_sum(float v) {
  return strata::gfx1101::wave32::reduce_sum_f32<
      32, strata::gfx1101::wave32::ReduceOrder::Desc>(v);
}

// ---------------------------------------------------------------------------
// Kernel 1 (Mistral5#21): gdp_gates_fused_gfx1101_kernel
//   Reads strided slices of fused w_decay_beta projection (alpha_logits, beta_logits),
//   A_log, dt_bias, and optional decay_lower_bound to emit FP32 log_decay and beta.
//   Grid:  (ceil_div(num_tokens * num_heads, 256), 1, 1)
//   Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 2)
void gdp_gates_fused_gfx1101_kernel(
    const float* __restrict__ w_decay_beta,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    const int32_t* __restrict__ slot_ids,
    float* __restrict__ log_decay_out,
    float* __restrict__ beta_out,
    int32_t num_tokens,
    int32_t num_heads,
    int32_t num_beta_per_head,
    int64_t w_row_stride,
    int64_t alpha_col_offset,
    int64_t alpha_head_stride,
    int64_t beta_col_offset,
    int64_t beta_head_stride,
    int32_t has_decay_lower_bound,
    float decay_lower_bound) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) + static_cast<int64_t>(threadIdx.x);
  const int64_t total = static_cast<int64_t>(num_tokens) * static_cast<int64_t>(num_heads);
  if (idx >= total) {
    return;
  }

  const int32_t t = static_cast<int32_t>(idx / static_cast<int64_t>(num_heads));
  const int32_t h = static_cast<int32_t>(idx % static_cast<int64_t>(num_heads));

  if (slot_ids != nullptr) {
    const int32_t sid = slot_ids[t];
    if (sid == PAD_SLOT_ID || sid == NULL_BLOCK_ID || sid < 0) {
      log_decay_out[idx] = 0.0f;
      const int64_t b_base = idx * static_cast<int64_t>(num_beta_per_head);
      for (int32_t r = 0; r < num_beta_per_head; ++r) {
        beta_out[b_base + static_cast<int64_t>(r)] = 0.0f;
      }
      return;
    }
  }

  const int64_t row_base = static_cast<int64_t>(t) * w_row_stride;
  const float alpha_logit =
      w_decay_beta[row_base + alpha_col_offset + static_cast<int64_t>(h) * alpha_head_stride];
  const float a_val = a_log[h];
  const float dt_val = (dt_bias != nullptr) ? dt_bias[h] : 0.0f;

  log_decay_out[idx] = gdp_compute_log_decay_f32(
      alpha_logit, a_val, dt_val, has_decay_lower_bound != 0, decay_lower_bound);

  const int64_t beta_out_base = idx * static_cast<int64_t>(num_beta_per_head);
  for (int32_t r = 0; r < num_beta_per_head; ++r) {
    const int64_t beta_in_idx =
        row_base + beta_col_offset +
        (static_cast<int64_t>(h) * static_cast<int64_t>(num_beta_per_head) + static_cast<int64_t>(r)) *
            beta_head_stride;
    beta_out[beta_out_base + static_cast<int64_t>(r)] = gdp_sigmoid_f32(w_decay_beta[beta_in_idx]);
  }
}

// ---------------------------------------------------------------------------
// Kernel 2 (Mistral5#15): fused_recurrent_gdp_decode_gfx1101_kernel
//   Register-resident recurrent GDP Householder-3 decode kernel:
//     - Loads state tile b_h [BV=8, BK=128] once into FP32 registers (32 regs/lane)
//     - Keeps b_h resident in registers across spec_len = 1..4 AND all n_h = 3 updates
//     - Fuses A_log / dt_bias / decay_lower_bound / FP32 sigmoid(beta_logits) inside kernel
//     - Preserves NULL_BLOCK_ID = 0 and PAD_SLOT_ID = -1 no-op safety
//     - Captures optional MTP per-token snapshots (step 0 = pre-spec, 1..spec_len = post-step)
//   Grid:  (num_heads, batch_size, 1)
//   Block: (256, 1, 1) = 8 Wave32 waves
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 2)
void fused_recurrent_gdp_decode_gfx1101_kernel(
    float* __restrict__ state_pool,             // [num_state_slots, num_heads, V=64, K=128]
    const int32_t* __restrict__ state_slot_ids, // [batch_size]
    const float* __restrict__ q_in,             // [batch_size, spec_len, num_heads, K=128]
    const float* __restrict__ k_h3_in,          // [batch_size, spec_len, num_heads, 3, K=128]
    const float* __restrict__ v_h3_in,          // [batch_size, spec_len, num_heads, 3, V=64]
    const float* __restrict__ w_decay_beta,     // [batch_size * spec_len, w_row_stride]
    const float* __restrict__ a_log,            // [num_heads]
    const float* __restrict__ dt_bias,          // [num_heads] or nullptr
    float* __restrict__ out,                    // [batch_size, spec_len, num_heads, V=64]
    float* __restrict__ snapshot_pool,          // [num_snapshot_slots, stride_steps, num_heads, V=64, K=128] or nullptr
    const int32_t* __restrict__ snapshot_slot_ids, // [batch_size] or nullptr
    int32_t batch_size,
    int32_t spec_len,
    int32_t num_heads,
    int32_t num_state_slots,
    int32_t num_snapshot_slots,
    int32_t snapshot_stride_steps,
    int64_t w_row_stride,
    int64_t alpha_col_offset,
    int64_t alpha_head_stride,
    int64_t beta_col_offset,
    int64_t beta_head_stride,
    int32_t has_decay_lower_bound,
    float decay_lower_bound,
    float q_scale,
    float beta_scale,
    int32_t l2_norm_keys,
    int32_t l2_norm_queries) {
  const int32_t h = static_cast<int32_t>(blockIdx.x);
  const int32_t b = static_cast<int32_t>(blockIdx.y);
  if (h >= num_heads || b >= batch_size || spec_len <= 0 || spec_len > kGdpFusedMaxSpecLen) {
    return;
  }

  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t wave_id = tid >> 5; // 0..7
  const int32_t lane_id = tid & 31; // 0..31

  const int32_t slot_id = state_slot_ids[b];
  if (!gdp_is_valid_slot(slot_id, num_state_slots)) {
    // NULL_BLOCK_ID (0) and PAD_SLOT_ID (-1) strict no-op on state_pool; zero output deterministically.
    for (int32_t t = 0; t < spec_len; ++t) {
      if (tid < kGdpFusedVDim) {
        const int64_t out_off =
            ((static_cast<int64_t>(b) * static_cast<int64_t>(spec_len) + static_cast<int64_t>(t)) *
                 static_cast<int64_t>(num_heads) +
             static_cast<int64_t>(h)) *
            static_cast<int64_t>(kGdpFusedVDim);
        out[out_off + static_cast<int64_t>(tid)] = 0.0f;
      }
    }
    return;
  }

  // 16-byte aligned static LDS (< 3.2 KiB total, zero dynamic shared memory, zero bank conflicts).
  alignas(16) __shared__ float smem_k[kGdpFusedHouseholderOrder][kGdpFusedQkDim];
  alignas(16) __shared__ float smem_q[kGdpFusedQkDim];
  alignas(16) __shared__ float smem_v[kGdpFusedHouseholderOrder][kGdpFusedVDim];
  alignas(16) __shared__ float smem_out[kGdpFusedVDim];
  alignas(16) __shared__ float smem_beta[4];
  alignas(16) __shared__ float smem_decay[4];

  const int64_t state_base = gdp_state_slot_offset_i64(slot_id, h, num_heads);
  const int32_t v_row_base = wave_id * kGdpFusedTileBV;
  const int32_t lane_k_base = lane_id * kGdpFusedQkPerLane; // 4 contiguous FP32 cols/lane (16B aligned)

  // Load hot state tile b_h [BV=8, BK=128] ONCE into FP32 VGPRs (32 VGPRs/lane) via MALL-resident
  // 128-bit loads (global_load_b128 without dlc, keeping GDP state resident in 64 MiB MALL).
  float b_h[kGdpFusedTileBV][kGdpFusedQkPerLane];
#pragma unroll
  for (int32_t cv = 0; cv < kGdpFusedTileBV; ++cv) {
    const int64_t row_off = state_base + static_cast<int64_t>(v_row_base + cv) * static_cast<int64_t>(kGdpFusedQkDim);
    const float4 sv = gdp_load_state_vec4_mall(state_pool + row_off + static_cast<int64_t>(lane_k_base));
    b_h[cv][0] = gdp_fused_sanitize_f32(sv.x);
    b_h[cv][1] = gdp_fused_sanitize_f32(sv.y);
    b_h[cv][2] = gdp_fused_sanitize_f32(sv.z);
    b_h[cv][3] = gdp_fused_sanitize_f32(sv.w);
  }

  const int32_t snap_slot = (snapshot_pool != nullptr && snapshot_slot_ids != nullptr) ? snapshot_slot_ids[b] : PAD_SLOT_ID;
  const bool capture_snap =
      (snapshot_pool != nullptr) && gdp_is_valid_slot(snap_slot, num_snapshot_slots) &&
      (snapshot_stride_steps >= spec_len + 1);

  // Save pre-speculation snapshot (step 0) before any speculative updates.
  if (capture_snap) {
    const int64_t snap0_base =
        gdp_snapshot_slot_offset_i64(snap_slot, 0, snapshot_stride_steps, h, num_heads);
#pragma unroll
    for (int32_t cv = 0; cv < kGdpFusedTileBV; ++cv) {
      const int64_t row_off = snap0_base + static_cast<int64_t>(v_row_base + cv) * static_cast<int64_t>(kGdpFusedQkDim);
#pragma unroll
      for (int32_t mk = 0; mk < kGdpFusedQkPerLane; ++mk) {
        snapshot_pool[row_off + static_cast<int64_t>(lane_k_base + mk)] = b_h[cv][mk];
      }
    }
  }

  const float eff_q_scale =
      (q_scale > 0.0f) ? q_scale : (1.0f / gdp_fused_sqrt_f32(static_cast<float>(kGdpFusedQkDim)));
  const float a_val = a_log[h];
  const float dt_val = (dt_bias != nullptr) ? dt_bias[h] : 0.0f;

  // Keep b_h resident in FP32 registers across all speculative tokens t = 0..spec_len-1.
  for (int32_t t = 0; t < spec_len; ++t) {
    const int64_t tok_idx = static_cast<int64_t>(b) * static_cast<int64_t>(spec_len) + static_cast<int64_t>(t);
    const int64_t th = tok_idx * static_cast<int64_t>(num_heads) + static_cast<int64_t>(h);
    const int64_t q_base = th * static_cast<int64_t>(kGdpFusedQkDim);
    const int64_t k_base = th * static_cast<int64_t>(kGdpFusedHouseholderOrder * kGdpFusedQkDim);
    const int64_t v_base = th * static_cast<int64_t>(kGdpFusedHouseholderOrder * kGdpFusedVDim);
    const int64_t out_base = th * static_cast<int64_t>(kGdpFusedVDim);
    const int64_t w_row_base = tok_idx * w_row_stride;

    // Cooperative wave load:
    //   Waves 0..2: k_h3[0..2] (+ optional exact L2 norm) + fused sigmoid(beta_logits[0..2])
    //   Wave 3:     q (+ optional exact L2 norm)
    //   Wave 4:     v_h3[0..2]
    //   Wave 5:     fused log_decay -> decay = exp(log_decay)
    if (wave_id < kGdpFusedHouseholderOrder) {
      const int32_t r = wave_id;
      float k_local[kGdpFusedQkPerLane];
      float sq_sum = 0.0f;
#pragma unroll
      for (int32_t mk = 0; mk < kGdpFusedQkPerLane; ++mk) {
        const int32_t idx = mk * static_cast<int32_t>(kGdpFusedWaveSize) + lane_id;
        const float val = gdp_fused_sanitize_f32(
            k_h3_in[k_base + static_cast<int64_t>(r) * static_cast<int64_t>(kGdpFusedQkDim) +
                    static_cast<int64_t>(idx)]);
        k_local[mk] = val;
        sq_sum = gdp_fused_fma_f32(val, val, sq_sum);
      }
      float inv_norm = 1.0f;
      bool valid_key = true;
      if (l2_norm_keys != 0) {
        const float norm_sq = gdp_fused_wave32_reduce_sum(sq_sum);
        valid_key = (norm_sq > kGdpFusedKeyNormEps) && gdp_fused_isfinite_f32(norm_sq);
        inv_norm = valid_key ? gdp_fused_rsqrt_f32(norm_sq) : 0.0f;
      }
#pragma unroll
      for (int32_t mk = 0; mk < kGdpFusedQkPerLane; ++mk) {
        const int32_t idx = mk * static_cast<int32_t>(kGdpFusedWaveSize) + lane_id;
        smem_k[r][idx] = k_local[mk] * inv_norm;
      }
      if (lane_id == 0) {
        const int64_t beta_in_idx =
            w_row_base + beta_col_offset +
            (static_cast<int64_t>(h) * static_cast<int64_t>(kGdpFusedHouseholderOrder) +
             static_cast<int64_t>(r)) *
                beta_head_stride;
        const float beta_r = beta_scale * gdp_sigmoid_f32(w_decay_beta[beta_in_idx]);
        smem_beta[r] = valid_key ? beta_r : 0.0f;
      }
    } else if (wave_id == 3) {
      float q_local[kGdpFusedQkPerLane];
      float sq_sum = 0.0f;
#pragma unroll
      for (int32_t mk = 0; mk < kGdpFusedQkPerLane; ++mk) {
        const int32_t idx = mk * static_cast<int32_t>(kGdpFusedWaveSize) + lane_id;
        const float val = gdp_fused_sanitize_f32(q_in[q_base + static_cast<int64_t>(idx)]);
        q_local[mk] = val;
        sq_sum = gdp_fused_fma_f32(val, val, sq_sum);
      }
      float inv_norm = 1.0f;
      if (l2_norm_queries != 0) {
        const float norm_sq = gdp_fused_wave32_reduce_sum(sq_sum);
        inv_norm = ((norm_sq > kGdpFusedKeyNormEps) && gdp_fused_isfinite_f32(norm_sq))
                       ? gdp_fused_rsqrt_f32(norm_sq)
                       : 0.0f;
      }
#pragma unroll
      for (int32_t mk = 0; mk < kGdpFusedQkPerLane; ++mk) {
        const int32_t idx = mk * static_cast<int32_t>(kGdpFusedWaveSize) + lane_id;
        smem_q[idx] = q_local[mk] * inv_norm;
      }
    } else if (wave_id == 4) {
#pragma unroll
      for (int32_t r = 0; r < kGdpFusedHouseholderOrder; ++r) {
        const int32_t c0 = lane_id;
        const int32_t c1 = lane_id + static_cast<int32_t>(kGdpFusedWaveSize);
        if (v_h3_in != nullptr) {
          const int64_t rv_base = v_base + static_cast<int64_t>(r) * static_cast<int64_t>(kGdpFusedVDim);
          smem_v[r][c0] = gdp_fused_sanitize_f32(v_h3_in[rv_base + static_cast<int64_t>(c0)]);
          smem_v[r][c1] = gdp_fused_sanitize_f32(v_h3_in[rv_base + static_cast<int64_t>(c1)]);
        } else {
          smem_v[r][c0] = 0.0f;
          smem_v[r][c1] = 0.0f;
        }
      }
    } else if (wave_id == 5 && lane_id == 0) {
      const float alpha_logit =
          w_decay_beta[w_row_base + alpha_col_offset + static_cast<int64_t>(h) * alpha_head_stride];
      const float log_decay = gdp_compute_log_decay_f32(
          alpha_logit, a_val, dt_val, has_decay_lower_bound != 0, decay_lower_bound);
      smem_decay[0] = gdp_fused_exp_f32(log_decay);
    }

    __syncthreads();

    // 1. In-register state decay
    const float decay = smem_decay[0];
#pragma unroll
    for (int32_t cv = 0; cv < kGdpFusedTileBV; ++cv) {
#pragma unroll
      for (int32_t mk = 0; mk < kGdpFusedQkPerLane; ++mk) {
        b_h[cv][mk] *= decay;
      }
    }

    // 2. Register-resident Householder-3 rank-3 delta updates (r = 0, 1, 2)
#pragma unroll
    for (int32_t r = 0; r < kGdpFusedHouseholderOrder; ++r) {
      const float beta_r = smem_beta[r];
      if (beta_r > 0.0f) {
        float k_hat[kGdpFusedQkPerLane];
#pragma unroll
        for (int32_t mk = 0; mk < kGdpFusedQkPerLane; ++mk) {
          k_hat[mk] = smem_k[r][lane_k_base + mk];
        }
#pragma unroll
        for (int32_t cv = 0; cv < kGdpFusedTileBV; ++cv) {
          float dot = 0.0f;
#pragma unroll
          for (int32_t mk = 0; mk < kGdpFusedQkPerLane; ++mk) {
            dot = gdp_fused_fma_f32(k_hat[mk], b_h[cv][mk], dot);
          }
          const float proj = gdp_fused_wave32_reduce_sum(dot);
          const float delta = beta_r * (smem_v[r][v_row_base + cv] - proj);
#pragma unroll
          for (int32_t mk = 0; mk < kGdpFusedQkPerLane; ++mk) {
            b_h[cv][mk] = gdp_fused_fma_f32(k_hat[mk], delta, b_h[cv][mk]);
          }
        }
      }
    }

    // 3. In-register query readout o[t] = q_scale * (b_h * q_hat)
    float q_reg[kGdpFusedQkPerLane];
#pragma unroll
    for (int32_t mk = 0; mk < kGdpFusedQkPerLane; ++mk) {
      q_reg[mk] = smem_q[lane_k_base + mk];
    }
#pragma unroll
    for (int32_t cv = 0; cv < kGdpFusedTileBV; ++cv) {
      float acc = 0.0f;
#pragma unroll
      for (int32_t mk = 0; mk < kGdpFusedQkPerLane; ++mk) {
        acc = gdp_fused_fma_f32(q_reg[mk], b_h[cv][mk], acc);
      }
      const float o_val = eff_q_scale * gdp_fused_wave32_reduce_sum(acc);
      if (lane_id == 0) {
        smem_out[v_row_base + cv] = o_val;
      }
    }

    __syncthreads();

    // Coalesced global store of o[t, h, 0..63]
    if (tid < kGdpFusedVDim) {
      out[out_base + static_cast<int64_t>(tid)] = smem_out[tid];
    }

    // Optional MTP per-token snapshot after step t (stored at index t + 1)
    if (capture_snap) {
      const int64_t snap_t_base =
          gdp_snapshot_slot_offset_i64(snap_slot, t + 1, snapshot_stride_steps, h, num_heads);
#pragma unroll
      for (int32_t cv = 0; cv < kGdpFusedTileBV; ++cv) {
        const int64_t row_off =
            snap_t_base + static_cast<int64_t>(v_row_base + cv) * static_cast<int64_t>(kGdpFusedQkDim);
#pragma unroll
        for (int32_t mk = 0; mk < kGdpFusedQkPerLane; ++mk) {
          snapshot_pool[row_off + static_cast<int64_t>(lane_k_base + mk)] = b_h[cv][mk];
        }
      }
    }

    if (t + 1 < spec_len) {
      __syncthreads();
    }
  }

  // Write final register-resident state b_h back to state_pool ONCE after the full spec window.
#pragma unroll
  for (int32_t cv = 0; cv < kGdpFusedTileBV; ++cv) {
    const int64_t row_off = state_base + static_cast<int64_t>(v_row_base + cv) * static_cast<int64_t>(kGdpFusedQkDim);
#pragma unroll
    for (int32_t mk = 0; mk < kGdpFusedQkPerLane; ++mk) {
      state_pool[row_off + static_cast<int64_t>(lane_k_base + mk)] = b_h[cv][mk];
    }
  }
}

// ---------------------------------------------------------------------------
// Kernel 3: gdp_mtp_rollback_state_gfx1101_kernel
//   Exact bit-for-bit restoration of state_pool[state_slot] from
//   snapshot_pool[snapshot_slot, rollback_to_step] (Delta-KLD = 0.0).
//   Grid:  (num_heads, batch_size, 1)
//   Block: (256, 1, 1)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 2)
void gdp_mtp_rollback_state_gfx1101_kernel(
    float* __restrict__ state_pool,
    const float* __restrict__ snapshot_pool,
    const int32_t* __restrict__ state_slot_ids,
    const int32_t* __restrict__ snapshot_slot_ids,
    const int32_t* __restrict__ rollback_to_steps,
    int32_t batch_size,
    int32_t num_heads,
    int32_t num_state_slots,
    int32_t num_snapshot_slots,
    int32_t snapshot_stride_steps) {
  const int32_t h = static_cast<int32_t>(blockIdx.x);
  const int32_t b = static_cast<int32_t>(blockIdx.y);
  if (h >= num_heads || b >= batch_size) {
    return;
  }

  const int32_t dst_slot = state_slot_ids[b];
  const int32_t src_snap = snapshot_slot_ids[b];
  const int32_t step = rollback_to_steps[b];
  if (!gdp_is_valid_slot(dst_slot, num_state_slots) ||
      !gdp_is_valid_slot(src_snap, num_snapshot_slots) ||
      step < 0 || step >= snapshot_stride_steps) {
    return;
  }

  const int64_t dst_base = gdp_state_slot_offset_i64(dst_slot, h, num_heads);
  const int64_t src_base =
      gdp_snapshot_slot_offset_i64(src_snap, step, snapshot_stride_steps, h, num_heads);
  const int32_t elems = kGdpFusedVDim * kGdpFusedQkDim;
  for (int32_t i = static_cast<int32_t>(threadIdx.x); i < elems; i += static_cast<int32_t>(kGdpFusedBlockThreads)) {
    state_pool[dst_base + static_cast<int64_t>(i)] = snapshot_pool[src_base + static_cast<int64_t>(i)];
  }
}

// ---------------------------------------------------------------------------
// HIP Host Launch Wrappers
// ---------------------------------------------------------------------------

inline hipError_t launch_gdp_gates_fused_gfx1101(
    const float* w_decay_beta,
    const float* a_log,
    const float* dt_bias,
    float* log_decay_out,
    float* beta_out,
    const GdpGatesFusedParams& params,
    hipStream_t stream,
    KernelLaunchStats* out_stats = nullptr) {
  if (w_decay_beta == nullptr || a_log == nullptr || log_decay_out == nullptr || beta_out == nullptr) {
    return hipErrorInvalidValue;
  }
  if (params.num_tokens < 0 || params.num_heads <= 0 || params.num_beta_per_head <= 0 ||
      params.alpha_col_offset < 0 || params.alpha_head_stride < 0 || params.beta_head_stride < 0) {
    return hipErrorInvalidValue;
  }
  if (params.num_tokens == 0) {
    if (out_stats != nullptr) {
      *out_stats = compute_gdp_gates_launch_stats();
    }
    return hipSuccess;
  }

  const int64_t row_stride =
      gdp_resolve_w_row_stride(params.w_row_stride, params.num_heads, params.num_beta_per_head);
  const int64_t beta_off = gdp_resolve_beta_col_offset(
      params.beta_col_offset, params.alpha_col_offset, params.alpha_head_stride, params.num_heads);
  if (beta_off < 0) {
    return hipErrorInvalidValue;
  }
  const uint64_t total = static_cast<uint64_t>(params.num_tokens) * static_cast<uint64_t>(params.num_heads);
  const uint64_t blocks = (total + static_cast<uint64_t>(kGdpFusedBlockThreads) - 1ull) /
                          static_cast<uint64_t>(kGdpFusedBlockThreads);
  if (blocks > 0x7FFFFFFFull) {
    return hipErrorInvalidConfiguration;
  }

  hipLaunchKernelGGL(
      gdp_gates_fused_gfx1101_kernel,
      dim3(static_cast<uint32_t>(blocks), 1u, 1u),
      dim3(kGdpFusedBlockThreads, 1u, 1u),
      0u,
      stream,
      w_decay_beta,
      a_log,
      dt_bias,
      params.slot_ids,
      log_decay_out,
      beta_out,
      params.num_tokens,
      params.num_heads,
      params.num_beta_per_head,
      row_stride,
      params.alpha_col_offset,
      params.alpha_head_stride,
      beta_off,
      params.beta_head_stride,
      params.has_decay_lower_bound ? 1 : 0,
      params.decay_lower_bound);
  if (out_stats != nullptr) {
    *out_stats = compute_gdp_gates_launch_stats();
  }
  return hipGetLastError();
}

inline hipError_t launch_fused_recurrent_gdp_decode_gfx1101(
    float* state_pool,
    const int32_t* state_slot_ids,
    const float* q_in,
    const float* k_h3_in,
    const float* v_h3_in,
    const float* w_decay_beta,
    const float* a_log,
    const float* dt_bias,
    float* out,
    float* snapshot_pool,
    const int32_t* snapshot_slot_ids,
    const GdpFusedDecodeParams& params,
    hipStream_t stream,
    KernelLaunchStats* out_stats = nullptr) {
  if (state_pool == nullptr || state_slot_ids == nullptr || q_in == nullptr || k_h3_in == nullptr ||
      w_decay_beta == nullptr || a_log == nullptr || out == nullptr) {
    return hipErrorInvalidValue;
  }
  if (params.batch_size < 0 || params.num_heads <= 0 || params.spec_len < 1 ||
      params.spec_len > kGdpFusedMaxSpecLen || params.num_state_slots <= 0 ||
      params.alpha_col_offset < 0 || params.alpha_head_stride < 0 || params.beta_head_stride < 0) {
    return hipErrorInvalidValue;
  }
  if (params.batch_size == 0) {
    if (out_stats != nullptr) {
      *out_stats = compute_gdp_decode_launch_stats(params.spec_len);
    }
    return hipSuccess;
  }
  if (params.num_heads > 65535 || params.batch_size > 65535) {
    return hipErrorInvalidConfiguration;
  }

  const int64_t row_stride =
      gdp_resolve_w_row_stride(params.w_row_stride, params.num_heads, kGdpFusedHouseholderOrder);
  const int64_t beta_off = gdp_resolve_beta_col_offset(
      params.beta_col_offset, params.alpha_col_offset, params.alpha_head_stride, params.num_heads);
  if (beta_off < 0) {
    return hipErrorInvalidValue;
  }

  hipLaunchKernelGGL(
      fused_recurrent_gdp_decode_gfx1101_kernel,
      dim3(static_cast<uint32_t>(params.num_heads), static_cast<uint32_t>(params.batch_size), 1u),
      dim3(kGdpFusedBlockThreads, 1u, 1u),
      0u,
      stream,
      state_pool,
      state_slot_ids,
      q_in,
      k_h3_in,
      v_h3_in,
      w_decay_beta,
      a_log,
      dt_bias,
      out,
      snapshot_pool,
      snapshot_slot_ids,
      params.batch_size,
      params.spec_len,
      params.num_heads,
      params.num_state_slots,
      params.num_snapshot_slots,
      params.snapshot_stride_steps,
      row_stride,
      params.alpha_col_offset,
      params.alpha_head_stride,
      beta_off,
      params.beta_head_stride,
      params.has_decay_lower_bound ? 1 : 0,
      params.decay_lower_bound,
      params.q_scale,
      params.beta_scale,
      params.l2_norm_keys ? 1 : 0,
      params.l2_norm_queries ? 1 : 0);
  if (out_stats != nullptr) {
    *out_stats = compute_gdp_decode_launch_stats(params.spec_len);
  }
  return hipGetLastError();
}

#endif // defined(__HIPCC__)

// ===========================================================================
// PART 2: Bit-Accurate C++20 Host Emulation (Matches gfx1101 Wave32 Order)
// ===========================================================================

// Emulates Wave32 lane-partitioned dot product + butterfly reduction order for exact
// host-vs-device FP32 parity.
inline float gdp_host_wave32_dot128(const float* a, const float* b) {
  float lane_acc[kGdpFusedWaveSize];
  for (uint32_t lane = 0u; lane < kGdpFusedWaveSize; ++lane) {
    float acc = 0.0f;
    for (int32_t mk = 0; mk < kGdpFusedQkPerLane; ++mk) {
      const int32_t idx = mk * static_cast<int32_t>(kGdpFusedWaveSize) + static_cast<int32_t>(lane);
      acc = std::fma(a[idx], b[idx], acc);
    }
    lane_acc[lane] = acc;
  }
  for (uint32_t offset = 16u; offset > 0u; offset >>= 1u) {
    for (uint32_t lane = 0u; lane < offset; ++lane) {
      const float sum = lane_acc[lane] + lane_acc[lane ^ offset];
      lane_acc[lane] = sum;
      lane_acc[lane ^ offset] = sum;
    }
  }
  return lane_acc[0];
}

// Host emulation for Mistral5#21: Fused GDP Gates (`gdp_gates_fused`)
inline bool fused_gdp_gates_host(
    const float* w_decay_beta,
    const float* a_log,
    const float* dt_bias,
    float* log_decay_out,
    float* beta_out,
    const GdpGatesFusedParams& params,
    KernelLaunchStats* out_stats = nullptr) {
  if (w_decay_beta == nullptr || a_log == nullptr || log_decay_out == nullptr || beta_out == nullptr) {
    return false;
  }
  if (params.num_tokens < 0 || params.num_heads <= 0 || params.num_beta_per_head <= 0 ||
      params.alpha_col_offset < 0 || params.alpha_head_stride < 0 || params.beta_head_stride < 0) {
    return false;
  }

  const int64_t row_stride =
      gdp_resolve_w_row_stride(params.w_row_stride, params.num_heads, params.num_beta_per_head);
  const int64_t beta_off = gdp_resolve_beta_col_offset(
      params.beta_col_offset, params.alpha_col_offset, params.alpha_head_stride, params.num_heads);
  if (beta_off < 0) {
    return false;
  }

  for (int32_t t = 0; t < params.num_tokens; ++t) {
    const bool skip_slot = (params.slot_ids != nullptr) &&
                           (params.slot_ids[t] == PAD_SLOT_ID || params.slot_ids[t] == NULL_BLOCK_ID ||
                            params.slot_ids[t] < 0);
    const int64_t row_base = static_cast<int64_t>(t) * row_stride;

    for (int32_t h = 0; h < params.num_heads; ++h) {
      const int64_t th = static_cast<int64_t>(t) * static_cast<int64_t>(params.num_heads) + static_cast<int64_t>(h);
      const int64_t beta_out_base = th * static_cast<int64_t>(params.num_beta_per_head);

      if (skip_slot) {
        log_decay_out[th] = 0.0f;
        for (int32_t r = 0; r < params.num_beta_per_head; ++r) {
          beta_out[beta_out_base + static_cast<int64_t>(r)] = 0.0f;
        }
        continue;
      }

      const float alpha_logit =
          w_decay_beta[row_base + params.alpha_col_offset + static_cast<int64_t>(h) * params.alpha_head_stride];
      const float a_val = a_log[h];
      const float dt_val = (dt_bias != nullptr) ? dt_bias[h] : 0.0f;

      log_decay_out[th] = gdp_compute_log_decay_f32(
          alpha_logit, a_val, dt_val, params.has_decay_lower_bound, params.decay_lower_bound);

      for (int32_t r = 0; r < params.num_beta_per_head; ++r) {
        const int64_t beta_in_idx =
            row_base + beta_off +
            (static_cast<int64_t>(h) * static_cast<int64_t>(params.num_beta_per_head) + static_cast<int64_t>(r)) *
                params.beta_head_stride;
        beta_out[beta_out_base + static_cast<int64_t>(r)] = gdp_sigmoid_f32(w_decay_beta[beta_in_idx]);
      }
    }
  }

  if (out_stats != nullptr) {
    *out_stats = compute_gdp_gates_launch_stats();
  }
  return true;
}

// Host emulation for Mistral5#15: Register-Resident Fused Recurrent GDP Householder-3 Decode
inline bool fused_recurrent_gdp_decode_host(
    float* state_pool,
    const int32_t* state_slot_ids,
    const float* q_in,
    const float* k_h3_in,
    const float* v_h3_in,
    const float* w_decay_beta,
    const float* a_log,
    const float* dt_bias,
    float* out,
    const GdpFusedDecodeParams& params,
    float* snapshot_pool = nullptr,
    const int32_t* snapshot_slot_ids = nullptr,
    KernelLaunchStats* out_stats = nullptr) {
  if (state_pool == nullptr || state_slot_ids == nullptr || q_in == nullptr || k_h3_in == nullptr ||
      w_decay_beta == nullptr || a_log == nullptr || out == nullptr) {
    return false;
  }
  if (params.batch_size < 0 || params.num_heads <= 0 || params.spec_len < 1 ||
      params.spec_len > kGdpFusedMaxSpecLen || params.num_state_slots <= 0 ||
      params.alpha_col_offset < 0 || params.alpha_head_stride < 0 || params.beta_head_stride < 0) {
    return false;
  }

  const int64_t row_stride =
      gdp_resolve_w_row_stride(params.w_row_stride, params.num_heads, kGdpFusedHouseholderOrder);
  const int64_t beta_off = gdp_resolve_beta_col_offset(
      params.beta_col_offset, params.alpha_col_offset, params.alpha_head_stride, params.num_heads);
  if (beta_off < 0) {
    return false;
  }
  const float eff_q_scale =
      (params.q_scale > 0.0f) ? params.q_scale : (1.0f / std::sqrt(static_cast<float>(kGdpFusedQkDim)));

  // Local register-file mirror for state tile b_h [V=64, K=128]
  std::vector<float> b_h(static_cast<size_t>(kGdpFusedVDim) * static_cast<size_t>(kGdpFusedQkDim), 0.0f);
  float k_hat[kGdpFusedHouseholderOrder][kGdpFusedQkDim];
  float v_local[kGdpFusedHouseholderOrder][kGdpFusedVDim];
  float q_hat[kGdpFusedQkDim];
  float beta_r[kGdpFusedHouseholderOrder];

  for (int32_t b = 0; b < params.batch_size; ++b) {
    const int32_t slot_id = state_slot_ids[b];
    if (!gdp_is_valid_slot(slot_id, params.num_state_slots)) {
      // NULL_BLOCK_ID = 0 and PAD_SLOT_ID = -1: strict no-op on state_pool, zero output.
      for (int32_t t = 0; t < params.spec_len; ++t) {
        for (int32_t h = 0; h < params.num_heads; ++h) {
          const int64_t out_off =
              ((static_cast<int64_t>(b) * static_cast<int64_t>(params.spec_len) + static_cast<int64_t>(t)) *
                   static_cast<int64_t>(params.num_heads) +
               static_cast<int64_t>(h)) *
              static_cast<int64_t>(kGdpFusedVDim);
          std::memset(out + out_off, 0, static_cast<size_t>(kGdpFusedVDim) * sizeof(float));
        }
      }
      continue;
    }

    const int32_t snap_slot =
        (snapshot_pool != nullptr && snapshot_slot_ids != nullptr) ? snapshot_slot_ids[b] : PAD_SLOT_ID;
    const bool capture_snap =
        (snapshot_pool != nullptr) && gdp_is_valid_slot(snap_slot, params.num_snapshot_slots) &&
        (params.snapshot_stride_steps >= params.spec_len + 1);

    for (int32_t h = 0; h < params.num_heads; ++h) {
      const int64_t state_base = gdp_state_slot_offset_i64(slot_id, h, params.num_heads);
      const size_t state_elems = static_cast<size_t>(kGdpFusedVDim) * static_cast<size_t>(kGdpFusedQkDim);

      // Load state tile b_h once into register mirror
      for (size_t i = 0u; i < state_elems; ++i) {
        b_h[i] = gdp_fused_sanitize_f32(state_pool[state_base + static_cast<int64_t>(i)]);
      }

      // Pre-speculation snapshot (step 0)
      if (capture_snap) {
        const int64_t snap0_base =
            gdp_snapshot_slot_offset_i64(snap_slot, 0, params.snapshot_stride_steps, h, params.num_heads);
        std::memcpy(snapshot_pool + snap0_base, b_h.data(), state_elems * sizeof(float));
      }

      const float a_val = a_log[h];
      const float dt_val = (dt_bias != nullptr) ? dt_bias[h] : 0.0f;

      for (int32_t t = 0; t < params.spec_len; ++t) {
        const int64_t tok_idx =
            static_cast<int64_t>(b) * static_cast<int64_t>(params.spec_len) + static_cast<int64_t>(t);
        const int64_t th = tok_idx * static_cast<int64_t>(params.num_heads) + static_cast<int64_t>(h);
        const int64_t q_base = th * static_cast<int64_t>(kGdpFusedQkDim);
        const int64_t k_base = th * static_cast<int64_t>(kGdpFusedHouseholderOrder * kGdpFusedQkDim);
        const int64_t v_base = th * static_cast<int64_t>(kGdpFusedHouseholderOrder * kGdpFusedVDim);
        const int64_t out_base = th * static_cast<int64_t>(kGdpFusedVDim);
        const int64_t w_row_base = tok_idx * row_stride;

        // Fused gate computation inside decode
        const float alpha_logit =
            w_decay_beta[w_row_base + params.alpha_col_offset + static_cast<int64_t>(h) * params.alpha_head_stride];
        const float log_decay = gdp_compute_log_decay_f32(
            alpha_logit, a_val, dt_val, params.has_decay_lower_bound, params.decay_lower_bound);
        const float decay = std::exp(log_decay);

        // Prepare Householder-3 keys, values, and fused FP32 sigmoid betas
        for (int32_t r = 0; r < kGdpFusedHouseholderOrder; ++r) {
          float k_raw[kGdpFusedQkDim];
          for (int32_t k = 0; k < kGdpFusedQkDim; ++k) {
            k_raw[k] = gdp_fused_sanitize_f32(
                k_h3_in[k_base + static_cast<int64_t>(r) * static_cast<int64_t>(kGdpFusedQkDim) +
                        static_cast<int64_t>(k)]);
          }
          float inv_norm = 1.0f;
          bool valid_key = true;
          if (params.l2_norm_keys) {
            const float norm_sq = gdp_host_wave32_dot128(k_raw, k_raw);
            valid_key = (norm_sq > kGdpFusedKeyNormEps) && std::isfinite(norm_sq);
            inv_norm = valid_key ? (1.0f / std::sqrt(norm_sq)) : 0.0f;
          }
          for (int32_t k = 0; k < kGdpFusedQkDim; ++k) {
            k_hat[r][k] = k_raw[k] * inv_norm;
          }
          const int64_t beta_in_idx =
              w_row_base + beta_off +
              (static_cast<int64_t>(h) * static_cast<int64_t>(kGdpFusedHouseholderOrder) +
               static_cast<int64_t>(r)) *
                  params.beta_head_stride;
          beta_r[r] = valid_key ? (params.beta_scale * gdp_sigmoid_f32(w_decay_beta[beta_in_idx])) : 0.0f;

          for (int32_t v = 0; v < kGdpFusedVDim; ++v) {
            v_local[r][v] =
                (v_h3_in != nullptr)
                    ? gdp_fused_sanitize_f32(
                          v_h3_in[v_base + static_cast<int64_t>(r) * static_cast<int64_t>(kGdpFusedVDim) +
                                  static_cast<int64_t>(v)])
                    : 0.0f;
          }
        }

        // Prepare query
        float q_raw[kGdpFusedQkDim];
        for (int32_t k = 0; k < kGdpFusedQkDim; ++k) {
          q_raw[k] = gdp_fused_sanitize_f32(q_in[q_base + static_cast<int64_t>(k)]);
        }
        float q_inv_norm = 1.0f;
        if (params.l2_norm_queries) {
          const float norm_sq = gdp_host_wave32_dot128(q_raw, q_raw);
          q_inv_norm = ((norm_sq > kGdpFusedKeyNormEps) && std::isfinite(norm_sq)) ? (1.0f / std::sqrt(norm_sq)) : 0.0f;
        }
        for (int32_t k = 0; k < kGdpFusedQkDim; ++k) {
          q_hat[k] = q_raw[k] * q_inv_norm;
        }

        // 1. State decay
        for (size_t i = 0u; i < state_elems; ++i) {
          b_h[i] *= decay;
        }

        // 2. Householder-3 rank-3 delta updates
        for (int32_t r = 0; r < kGdpFusedHouseholderOrder; ++r) {
          if (beta_r[r] > 0.0f) {
            for (int32_t v = 0; v < kGdpFusedVDim; ++v) {
              float* row = b_h.data() + static_cast<size_t>(v) * static_cast<size_t>(kGdpFusedQkDim);
              const float proj = gdp_host_wave32_dot128(k_hat[r], row);
              const float delta = beta_r[r] * (v_local[r][v] - proj);
              for (int32_t k = 0; k < kGdpFusedQkDim; ++k) {
                row[k] = std::fma(k_hat[r][k], delta, row[k]);
              }
            }
          }
        }

        // 3. Query readout
        for (int32_t v = 0; v < kGdpFusedVDim; ++v) {
          const float* row = b_h.data() + static_cast<size_t>(v) * static_cast<size_t>(kGdpFusedQkDim);
          out[out_base + static_cast<int64_t>(v)] = eff_q_scale * gdp_host_wave32_dot128(q_hat, row);
        }

        // 4. Optional per-token MTP snapshot (step t + 1)
        if (capture_snap) {
          const int64_t snap_t_base =
              gdp_snapshot_slot_offset_i64(snap_slot, t + 1, params.snapshot_stride_steps, h, params.num_heads);
          std::memcpy(snapshot_pool + snap_t_base, b_h.data(), state_elems * sizeof(float));
        }
      }

      // Single write-back of register-resident state b_h to state_pool
      std::memcpy(state_pool + state_base, b_h.data(), state_elems * sizeof(float));
    }
  }

  if (out_stats != nullptr) {
    *out_stats = compute_gdp_decode_launch_stats(params.spec_len);
  }
  return true;
}

// Host MTP Snapshot Rollback: restores exact pre-speculation or accepted-step state (Delta-KLD = 0.0).
inline bool gdp_mtp_rollback_state_host(
    float* state_pool,
    const float* snapshot_pool,
    const int32_t* state_slot_ids,
    const int32_t* snapshot_slot_ids,
    const int32_t* rollback_to_steps,
    int32_t batch_size,
    int32_t num_heads,
    int32_t num_state_slots,
    int32_t num_snapshot_slots,
    int32_t snapshot_stride_steps) {
  if (state_pool == nullptr || snapshot_pool == nullptr || state_slot_ids == nullptr ||
      snapshot_slot_ids == nullptr || rollback_to_steps == nullptr) {
    return false;
  }
  if (batch_size < 0 || num_heads <= 0 || num_state_slots <= 0 || num_snapshot_slots <= 0 ||
      snapshot_stride_steps <= 0) {
    return false;
  }

  const size_t head_bytes =
      static_cast<size_t>(kGdpFusedVDim) * static_cast<size_t>(kGdpFusedQkDim) * sizeof(float);
  for (int32_t b = 0; b < batch_size; ++b) {
    const int32_t dst_slot = state_slot_ids[b];
    const int32_t src_snap = snapshot_slot_ids[b];
    const int32_t step = rollback_to_steps[b];
    if (!gdp_is_valid_slot(dst_slot, num_state_slots) ||
        !gdp_is_valid_slot(src_snap, num_snapshot_slots) ||
        step < 0 || step >= snapshot_stride_steps) {
      continue;
    }
    for (int32_t h = 0; h < num_heads; ++h) {
      const int64_t dst_base = gdp_state_slot_offset_i64(dst_slot, h, num_heads);
      const int64_t src_base =
          gdp_snapshot_slot_offset_i64(src_snap, step, snapshot_stride_steps, h, num_heads);
      std::memcpy(state_pool + dst_base, snapshot_pool + src_base, head_bytes);
    }
  }
  return true;
}

} // namespace strata::nemochonk::hip
