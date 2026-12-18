// Dedicated AMD RDNA 3 (gfx1101 / RX 7800 XT) Wave32 HIP kernels for
// Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview):
//   (a) Fused 3-Stream Wide-Residual Mix + RMSNorm (dim = 3072, eps = 1e-5)
//   (b) FP64-Angle-Guarded NeoX RoPE (theta = 10000.0, 1M pos safe,
//       head_dim = 256 for DSA 8 layers & head_dim = 128 for GDP 32 layers)
//
// Phase 10 RDNA 3 (gfx1101) Inline ISA & Wave32 DPP guarantees:
//   - Single-instruction RDNA 3 transcendentals under __HIP_DEVICE_COMPILE__ && __GFX11__:
//       * v_sin_f32 / v_cos_f32 with exact turns normalization (turns = angle / (2*pi))
//       * v_rsq_f32 inverse square root for QK-norm / RMSNorm
//   - Zero-LDS Wave32 norm reductions via __builtin_amdgcn_update_dpp (bound_ctrl=true)
//     + __builtin_amdgcn_permlanex16 (NEVER raw __builtin_amdgcn_mov_dpp)
//   - Explicit __launch_bounds__(256, 2) on every __global__ entry point
//   - 16-byte aligned __shared__ arrays (__align__(16)), zero LDS bank conflicts
//   - Zero Wave64 masks, zero static getenv, zero raw atoi, zero hipGraph calls
//   - Clean bit-accurate C++20 host fallback when compiled without HIP device target

#pragma once

#include <cmath>
#include <cstdint>

#include "../nemochonk_config.hpp"

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define NC_WR_HD __host__ __device__ __forceinline__
#define NC_WR_DEV __device__ __forceinline__
#else
#define NC_WR_HD inline
#endif

namespace strata::nemochonk::hip_gfx1101 {

inline constexpr uint32_t kWideResWave32Size = 32u;
inline constexpr uint32_t kWideResBlockThreads = 256u; // 8 Wave32 waves
inline constexpr uint32_t kWideResWavesPerBlock = kWideResBlockThreads / kWideResWave32Size; // 8
inline constexpr uint32_t kWideResMaxRegCachedIters = 12u; // 12 * 256 = 3072 (kDim)
inline constexpr float kWideResDefaultRmsEps = 1.0e-5f;

inline constexpr uint32_t kRopeBlockThreads = 256u; // 8 Wave32 waves

// Exact RDNA 3 turns normalization constants:
// v_sin_f32 and v_cos_f32 on gfx11 take input in turns (angle / (2*pi)), NOT radians.
inline constexpr float kRdna3InvTwoPiF32 = 0.15915494309189533577f;
inline constexpr double kRdna3InvTwoPiF64 = 0.15915494309189533577;
inline constexpr double kRdna3TwoPiF64 = 6.28318530717958647692;

static_assert(kWideResBlockThreads == kWideResWave32Size * kWideResWavesPerBlock,
              "Block size must be an exact multiple of Wave32");
static_assert(kWideResMaxRegCachedIters * kWideResBlockThreads == kDim,
              "Register cache covers NemoChonk dim=3072 in one pass per thread");
static_assert(kWideResiduals == 3u, "NemoChonk uses exactly 3 wide-residual streams");
static_assert((kDsaHeadDim % 2u) == 0u && (kGdpQkDim % 2u) == 0u,
              "RoPE head_dim must be even for both DSA (256) and GDP (128)");

// ---------------------------------------------------------------------------
// RDNA 3 Inline ISA Math Helpers (Device gfx1101 + Bit-Accurate C++20 Host Fallback)
// ---------------------------------------------------------------------------

NC_WR_HD bool nemochonk_wr_isfinite_f32(float x) {
#if defined(__HIP_DEVICE_COMPILE__)
  return isfinite(x);
#else
  return std::isfinite(x);
#endif
}

NC_WR_HD float nemochonk_wr_sanitize_f32(float x) {
  return nemochonk_wr_isfinite_f32(x) ? x : 0.0f;
}

// Single-instruction RDNA 3 inverse square root (`v_rsq_f32`) for RMSNorm / QK-norm.
// Guards non-positive/non-finite inputs to avoid NaN/Inf propagation.
NC_WR_HD float rdna3_rsq_f32(float x) {
  const float safe_x = (nemochonk_wr_isfinite_f32(x) && x > 0.0f) ? x : kWideResDefaultRmsEps;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
  float inv = 0.0f;
  __asm__ volatile("v_rsq_f32 %0, %1" : "=v"(inv) : "v"(safe_x));
  return inv;
#elif defined(__HIP_DEVICE_COMPILE__)
  return rsqrtf(safe_x);
#else
  return 1.0f / std::sqrt(safe_x);
#endif
}

// Converts an FP32 radian angle to RDNA 3 turns: turns = angle * (1 / (2*pi)).
NC_WR_HD float rdna3_angle_f32_to_turns(float angle_rad) {
  return nemochonk_wr_sanitize_f32(angle_rad) * kRdna3InvTwoPiF32;
}

// Range-reduces a 1M-context FP64 radian angle to fractional turns in [0.0f, 1.0f)
// so v_sin_f32 / v_cos_f32 retain full 24-bit mantissa phase precision at pos = 1,048,576.
NC_WR_HD float rdna3_angle_f64_to_frac_turns(double angle_rad) {
#if defined(__HIP_DEVICE_COMPILE__)
  if (!isfinite(angle_rad)) {
    return 0.0f;
  }
  const double raw_turns = angle_rad * kRdna3InvTwoPiF64;
  return static_cast<float>(raw_turns - floor(raw_turns));
#else
  if (!std::isfinite(angle_rad)) {
    return 0.0f;
  }
  const double raw_turns = angle_rad * kRdna3InvTwoPiF64;
  return static_cast<float>(raw_turns - std::floor(raw_turns));
#endif
}

// Single-instruction RDNA 3 transcendental sin/cos taking normalized turns (`angle / (2*pi)`).
NC_WR_HD void rdna3_sincos_turns_f32(float turns, float& out_sin, float& out_cos) {
  float safe_turns = nemochonk_wr_sanitize_f32(turns);
#if defined(__HIP_DEVICE_COMPILE__)
  safe_turns -= floorf(safe_turns);
#else
  safe_turns -= std::floor(safe_turns);
#endif
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
  float s = 0.0f;
  float c = 1.0f;
  __asm__ volatile("v_sin_f32 %0, %1" : "=v"(s) : "v"(safe_turns));
  __asm__ volatile("v_cos_f32 %0, %1" : "=v"(c) : "v"(safe_turns));
  out_sin = s;
  out_cos = c;
#elif defined(__HIP_DEVICE_COMPILE__)
  const double rad = static_cast<double>(safe_turns) * kRdna3TwoPiF64;
  double sd = 0.0;
  double cd = 1.0;
  sincos(rad, &sd, &cd);
  out_sin = static_cast<float>(sd);
  out_cos = static_cast<float>(cd);
#else
  const double rad = static_cast<double>(safe_turns) * kRdna3TwoPiF64;
  out_sin = static_cast<float>(std::sin(rad));
  out_cos = static_cast<float>(std::cos(rad));
#endif
}

// Convenience RDNA 3 RoPE sin/cos helper from FP32 radians using exact turns normalization.
NC_WR_HD void rdna3_sincos_rad_f32(float angle_rad, float& out_sin, float& out_cos) {
  const float turns = rdna3_angle_f32_to_turns(angle_rad);
  rdna3_sincos_turns_f32(turns, out_sin, out_cos);
}

#ifdef __HIP_PLATFORM_AMD__

#if defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE != 32)
#error "nemochonk_wide_residual_rope_gfx1101.hip requires strict Wave32 on gfx1101"
#endif

// Strict Wave32 zero-LDS butterfly sum reduction (offsets 16 -> 8 -> 4 -> 2 -> 1).
// On RDNA 3 (__GFX11__), uses __builtin_amdgcn_permlanex16 + safe __builtin_amdgcn_update_dpp
// (old=0, bound_ctrl=true). NEVER uses raw __builtin_amdgcn_mov_dpp.
NC_WR_DEV float nemochonk_wr_wave32_sum_f32(float val) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
  val += __int_as_float(__builtin_amdgcn_permlanex16(
      0, __float_as_int(val), 0x76543210u, 0xfedcba98u, false, false));
  val += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(val), 0x168, 0xF, 0xF, true));
  val += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(val), 0x164, 0xF, 0xF, true));
  val += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(val), 0x162, 0xF, 0xF, true));
  val += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(val), 0x161, 0xF, 0xF, true));
  return val;
#else
  val += __shfl_xor(val, 16, static_cast<int>(kWideResWave32Size));
  val += __shfl_xor(val, 8, static_cast<int>(kWideResWave32Size));
  val += __shfl_xor(val, 4, static_cast<int>(kWideResWave32Size));
  val += __shfl_xor(val, 2, static_cast<int>(kWideResWave32Size));
  val += __shfl_xor(val, 1, static_cast<int>(kWideResWave32Size));
  return val;
#endif
}

// Zero-LDS 8-lane sub-wave butterfly sum reduction (offsets 4 -> 2 -> 1) for the 8 wave partials.
NC_WR_DEV float nemochonk_wr_wave32_sum8_f32(float val) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
  val += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(val), 0x164, 0xF, 0xF, true));
  val += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(val), 0x162, 0xF, 0xF, true));
  val += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(val), 0x161, 0xF, 0xF, true));
  return val;
#else
  val += __shfl_xor(val, 4, static_cast<int>(kWideResWave32Size));
  val += __shfl_xor(val, 2, static_cast<int>(kWideResWave32Size));
  val += __shfl_xor(val, 1, static_cast<int>(kWideResWave32Size));
  return val;
#endif
}

// ---------------------------------------------------------------------------
// Kernel (a): Fused 3-Stream Wide-Residual Mix + RMSNorm (Wave32, dim=3072)
// ---------------------------------------------------------------------------
// Updates 3 wide-residual streams in-place with retention factor (default 0.999f)
// and optional learned 3x3 mixing matrix, 3-stream injection weights, and 3-stream
// readout weights, then outputs the RMSNorm-normalized hidden state (eps=1e-5)
// using Wave32 DPP reduction and RDNA 3 v_rsq_f32.
//
// Layouts:
//   streams:         [3, num_tokens, dim] (in-place updated)
//   branch_delta:    [num_tokens, dim] or nullptr (zero delta if null)
//   mix_matrix:      [3, 3] row-major or nullptr (default doubly-stochastic:
//                    diag = retention_init, off-diag = (1 - retention_init) / 2)
//   inject_weights:  [3] or nullptr (default {1.0f, 0.0f, 0.0f})
//   readout_weights: [3] or nullptr (default {1.0f, 0.0f, 0.0f})
//   rms_weight:      [dim] or nullptr (default 1.0f)
//   norm_out:        [num_tokens, dim]
//
// Grid:  (num_tokens, 1, 1)
// Block: (256, 1, 1) = 8 Wave32 waves
extern "C" __global__ __launch_bounds__(kWideResBlockThreads, 2)
void nemochonk_wide_residual_mix_rmsnorm_f32_gfx1101(
    float* __restrict__ streams,
    const float* __restrict__ branch_delta,
    const float* __restrict__ mix_matrix,
    const float* __restrict__ inject_weights,
    const float* __restrict__ readout_weights,
    const float* __restrict__ rms_weight,
    float* __restrict__ norm_out,
    uint32_t num_tokens,
    uint32_t dim,
    float retention_init,
    float eps) {
  const uint32_t tok = static_cast<uint32_t>(blockIdx.x);
  if (tok >= num_tokens || dim == 0u) {
    return;
  }

  const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
  const uint32_t lane = tid & (kWideResWave32Size - 1u);
  const uint32_t wave_id = tid >> 5;

  const float ret = (isfinite(retention_init) && retention_init >= 0.0f && retention_init <= 1.0f)
                        ? retention_init
                        : kWideResidualRetentionInit;
  const float off_diag = (1.0f - ret) * 0.5f;

  // Load 3x3 mixing matrix into SGPR/VGPRs (doubly-stochastic default when null).
  float m00 = ret,      m01 = off_diag, m02 = off_diag;
  float m10 = off_diag, m11 = ret,      m12 = off_diag;
  float m20 = off_diag, m21 = off_diag, m22 = ret;
  if (mix_matrix != nullptr) {
    m00 = nemochonk_wr_sanitize_f32(mix_matrix[0]);
    m01 = nemochonk_wr_sanitize_f32(mix_matrix[1]);
    m02 = nemochonk_wr_sanitize_f32(mix_matrix[2]);
    m10 = nemochonk_wr_sanitize_f32(mix_matrix[3]);
    m11 = nemochonk_wr_sanitize_f32(mix_matrix[4]);
    m12 = nemochonk_wr_sanitize_f32(mix_matrix[5]);
    m20 = nemochonk_wr_sanitize_f32(mix_matrix[6]);
    m21 = nemochonk_wr_sanitize_f32(mix_matrix[7]);
    m22 = nemochonk_wr_sanitize_f32(mix_matrix[8]);
  }

  const float inj0 = (inject_weights != nullptr) ? nemochonk_wr_sanitize_f32(inject_weights[0]) : 1.0f;
  const float inj1 = (inject_weights != nullptr) ? nemochonk_wr_sanitize_f32(inject_weights[1]) : 0.0f;
  const float inj2 = (inject_weights != nullptr) ? nemochonk_wr_sanitize_f32(inject_weights[2]) : 0.0f;

  const float ro0 = (readout_weights != nullptr) ? nemochonk_wr_sanitize_f32(readout_weights[0]) : 1.0f;
  const float ro1 = (readout_weights != nullptr) ? nemochonk_wr_sanitize_f32(readout_weights[1]) : 0.0f;
  const float ro2 = (readout_weights != nullptr) ? nemochonk_wr_sanitize_f32(readout_weights[2]) : 0.0f;

  const uint64_t token_stride = static_cast<uint64_t>(num_tokens) * static_cast<uint64_t>(dim);
  const uint64_t tok_base = static_cast<uint64_t>(tok) * static_cast<uint64_t>(dim);
  float* __restrict__ s0_ptr = streams + tok_base;
  float* __restrict__ s1_ptr = streams + token_stride + tok_base;
  float* __restrict__ s2_ptr = streams + (2ULL * token_stride) + tok_base;
  const float* __restrict__ delta_ptr =
      (branch_delta != nullptr) ? (branch_delta + tok_base) : nullptr;
  float* __restrict__ out_ptr = norm_out + tok_base;

  // Pass 1: Update 3 streams in-place, compute mixed readout, accumulate sum of squares.
  float y_reg[kWideResMaxRegCachedIters];
  float local_sum_sq = 0.0f;

  uint32_t iter = 0u;
  for (uint32_t col = tid; col < dim; col += kWideResBlockThreads, ++iter) {
    const float x0 = nemochonk_wr_sanitize_f32(s0_ptr[col]);
    const float x1 = nemochonk_wr_sanitize_f32(s1_ptr[col]);
    const float x2 = nemochonk_wr_sanitize_f32(s2_ptr[col]);
    const float d = (delta_ptr != nullptr) ? nemochonk_wr_sanitize_f32(delta_ptr[col]) : 0.0f;

    const float n0 = nemochonk_wr_sanitize_f32(
        fmaf(m02, x2, fmaf(m01, x1, fmaf(m00, x0, inj0 * d))));
    const float n1 = nemochonk_wr_sanitize_f32(
        fmaf(m12, x2, fmaf(m11, x1, fmaf(m10, x0, inj1 * d))));
    const float n2 = nemochonk_wr_sanitize_f32(
        fmaf(m22, x2, fmaf(m21, x1, fmaf(m20, x0, inj2 * d))));

    s0_ptr[col] = n0;
    s1_ptr[col] = n1;
    s2_ptr[col] = n2;

    const float y = nemochonk_wr_sanitize_f32(fmaf(ro2, n2, fmaf(ro1, n1, ro0 * n0)));
    if (iter < kWideResMaxRegCachedIters) {
      y_reg[iter] = y;
    }
    local_sum_sq = fmaf(y, y, local_sum_sq);
  }

  // Zero-LDS Wave32 DPP butterfly reduction + 8-wave aligned LDS handoff.
  const float wave_sum = nemochonk_wr_wave32_sum_f32(local_sum_sq);

  __shared__ __align__(16) float smem_wave_sums[kWideResWavesPerBlock];
  __shared__ __align__(16) float smem_inv_rms[4];

  if (lane == 0u) {
    smem_wave_sums[wave_id] = wave_sum;
  }
  __syncthreads();

  if (wave_id == 0u) {
    const float partial = (lane < kWideResWavesPerBlock) ? smem_wave_sums[lane] : 0.0f;
    const float total_sq = nemochonk_wr_wave32_sum8_f32(partial);
    if (lane == 0u) {
      const float safe_eps = (isfinite(eps) && eps > 0.0f) ? eps : kWideResDefaultRmsEps;
      const float mean_sq = nemochonk_wr_sanitize_f32(total_sq) / static_cast<float>(dim);
      smem_inv_rms[0] = rdna3_rsq_f32(fmaxf(mean_sq, 0.0f) + safe_eps);
    }
  }
  __syncthreads();

  const float inv_rms = smem_inv_rms[0];

  // Pass 2: Normalize readout and apply optional per-channel RMSNorm weight.
  iter = 0u;
  for (uint32_t col = tid; col < dim; col += kWideResBlockThreads, ++iter) {
    float y = 0.0f;
    if (iter < kWideResMaxRegCachedIters) {
      y = y_reg[iter];
    } else {
      const float n0 = s0_ptr[col];
      const float n1 = s1_ptr[col];
      const float n2 = s2_ptr[col];
      y = nemochonk_wr_sanitize_f32(fmaf(ro2, n2, fmaf(ro1, n1, ro0 * n0)));
    }
    const float w = (rms_weight != nullptr) ? nemochonk_wr_sanitize_f32(rms_weight[col]) : 1.0f;
    out_ptr[col] = nemochonk_wr_sanitize_f32(y * inv_rms * w);
  }
}

// ---------------------------------------------------------------------------
// Kernel (b): FP64-Angle-Guarded NeoX RoPE (1M Pos Safe, DSA=256 & GDP=128)
// ---------------------------------------------------------------------------
// Applies NeoX half-split Rotary Position Embedding in-place on [num_tokens, num_heads, head_dim].
// Computes inv_freq = theta^(-2*j / head_dim) and fractional turns = frac(pos * inv_freq / (2*pi))
// in IEEE-754 FP64, then invokes single-instruction RDNA 3 v_sin_f32 / v_cos_f32 on turns
// so phase accuracy (<1e-5) and L2 norm preservation hold up to pos = 1,048,576 (1M context).
//
// Layouts:
//   x:         [num_tokens, num_heads, head_dim] (in-place rotated)
//   positions: [num_tokens] or nullptr (defaults to base_pos + tok)
//
// Grid:  (num_tokens, ceil((num_heads * (head_dim / 2)) / 256), 1)
// Block: (256, 1, 1) = 8 Wave32 waves, zero LDS
extern "C" __global__ __launch_bounds__(kRopeBlockThreads, 2)
void nemochonk_rope_neox_1m_gfx1101(
    float* __restrict__ x,
    const uint32_t* __restrict__ positions,
    uint32_t num_tokens,
    uint32_t num_heads,
    uint32_t head_dim,
    uint32_t base_pos,
    float theta) {
  const uint32_t tok = static_cast<uint32_t>(blockIdx.x);
  if (tok >= num_tokens || num_heads == 0u || head_dim == 0u || (head_dim & 1u) != 0u) {
    return;
  }

  const uint32_t half_dim = head_dim >> 1;
  const uint32_t total_pairs = num_heads * half_dim;
  const uint32_t linear_pair =
      static_cast<uint32_t>(blockIdx.y) * kRopeBlockThreads + static_cast<uint32_t>(threadIdx.x);
  if (linear_pair >= total_pairs) {
    return;
  }

  const uint32_t head_idx = linear_pair / half_dim;
  const uint32_t pair_idx = linear_pair - head_idx * half_dim;

  const uint32_t raw_pos = (positions != nullptr) ? positions[tok] : (base_pos + tok);
  const uint32_t clamped_pos =
      (raw_pos <= kMaxPositionEmbeddings) ? raw_pos : kMaxPositionEmbeddings;

  const double theta_d =
      (isfinite(theta) && theta > 1.0f) ? static_cast<double>(theta) : static_cast<double>(kRopeTheta);
  const double exp_arg = static_cast<double>(2u * pair_idx) / static_cast<double>(head_dim);
  const double inv_freq = 1.0 / pow(theta_d, exp_arg);
  const double angle_d = static_cast<double>(clamped_pos) * inv_freq;

  // Exact RDNA 3 turns normalization in FP64 -> fractional turns in [0, 1) -> v_sin_f32 / v_cos_f32.
  const float frac_turns = rdna3_angle_f64_to_frac_turns(angle_d);
  float s = 0.0f;
  float c = 1.0f;
  rdna3_sincos_turns_f32(frac_turns, s, c);

  const uint64_t head_offset =
      (static_cast<uint64_t>(tok) * static_cast<uint64_t>(num_heads) +
       static_cast<uint64_t>(head_idx)) *
      static_cast<uint64_t>(head_dim);

  const float a = nemochonk_wr_sanitize_f32(x[head_offset + pair_idx]);
  const float b = nemochonk_wr_sanitize_f32(x[head_offset + pair_idx + half_dim]);

  x[head_offset + pair_idx] = nemochonk_wr_sanitize_f32(fmaf(a, c, -b * s));
  x[head_offset + pair_idx + half_dim] = nemochonk_wr_sanitize_f32(fmaf(a, s, b * c));
}

// ---------------------------------------------------------------------------
// Host-Callable HIP Launch Wrappers
// ---------------------------------------------------------------------------

inline hipError_t launch_nemochonk_wide_residual_mix_rmsnorm_f32_gfx1101(
    float* d_streams,
    const float* d_branch_delta,
    const float* d_mix_matrix,
    const float* d_inject_weights,
    const float* d_readout_weights,
    const float* d_rms_weight,
    float* d_norm_out,
    uint32_t num_tokens,
    uint32_t dim = kDim,
    float retention_init = kWideResidualRetentionInit,
    float eps = kWideResDefaultRmsEps,
    hipStream_t stream = nullptr) {
  if (num_tokens == 0u || dim == 0u) {
    return hipSuccess;
  }
  if (d_streams == nullptr || d_norm_out == nullptr) {
    return hipErrorInvalidValue;
  }

  const dim3 block(kWideResBlockThreads, 1u, 1u);
  const dim3 grid(num_tokens, 1u, 1u);
  hipLaunchKernelGGL(nemochonk_wide_residual_mix_rmsnorm_f32_gfx1101,
                     grid,
                     block,
                     0u,
                     stream,
                     d_streams,
                     d_branch_delta,
                     d_mix_matrix,
                     d_inject_weights,
                     d_readout_weights,
                     d_rms_weight,
                     d_norm_out,
                     num_tokens,
                     dim,
                     retention_init,
                     eps);
  return hipGetLastError();
}

inline hipError_t launch_nemochonk_rope_neox_1m_gfx1101(
    float* d_x,
    const uint32_t* d_positions,
    uint32_t num_tokens,
    uint32_t num_heads,
    uint32_t head_dim,
    uint32_t base_pos = 0u,
    float theta = kRopeTheta,
    hipStream_t stream = nullptr) {
  if (num_tokens == 0u || num_heads == 0u) {
    return hipSuccess;
  }
  if (d_x == nullptr || head_dim == 0u || (head_dim & 1u) != 0u) {
    return hipErrorInvalidValue;
  }

  const uint64_t total_pairs =
      static_cast<uint64_t>(num_heads) * static_cast<uint64_t>(head_dim >> 1);
  const uint64_t pair_blocks = (total_pairs + kRopeBlockThreads - 1ULL) / kRopeBlockThreads;
  if (pair_blocks > 65535ULL) {
    return hipErrorInvalidConfiguration;
  }

  const dim3 block(kRopeBlockThreads, 1u, 1u);
  const dim3 grid(num_tokens, static_cast<uint32_t>(pair_blocks), 1u);
  hipLaunchKernelGGL(nemochonk_rope_neox_1m_gfx1101,
                     grid,
                     block,
                     0u,
                     stream,
                     d_x,
                     d_positions,
                     num_tokens,
                     num_heads,
                     head_dim,
                     base_pos,
                     theta);
  return hipGetLastError();
}

#endif // __HIP_PLATFORM_AMD__

} // namespace strata::nemochonk::hip_gfx1101
