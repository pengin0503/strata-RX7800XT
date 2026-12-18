// RDNA3 (gfx1101 / RX 7800 XT) Wave32 HIP kernels for NemoChonk-Nano-95B-A7B GDP Linear-Attention:
// depthwise causal conv4 + NaN/Inf-safe softplus decay + Householder-3 (n_h=3) + Mamba-2 RMSNorm*SiLU.

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

#include "../nemochonk_config.hpp"
#include "gfx1101_rdna3_isa_primitives.cuh"
#if __has_include("strata/gfx1101/wave32_dpp.cuh")
#include "strata/gfx1101/wave32_dpp.cuh"
#include "strata/gfx1101/fast_math_asm.cuh"
#else
#include "../../../include/strata/gfx1101/wave32_dpp.cuh"
#include "../../../include/strata/gfx1101/fast_math_asm.cuh"
#endif

#if defined(__HIP_DEVICE_COMPILE__)
#if defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE != 32)
#error "nemochonk_gdp_householder3_gfx1101.hip requires Wave32 (__AMDGCN_WAVEFRONT_SIZE == 32) on gfx1101."
#endif
#endif

namespace strata::nemochonk::hip {

inline constexpr int kGfx1101WaveSize = 32;
inline constexpr int kGdpBlockThreads = 256; // 8 Wave32 waves
inline constexpr int kGdpWavesPerBlock = kGdpBlockThreads / kGfx1101WaveSize;
inline constexpr int kQkPerLane = static_cast<int>(kGdpQkDim) / kGfx1101WaveSize;
inline constexpr int kVColsPerWave = static_cast<int>(kGdpVDim) / kGdpWavesPerBlock;
inline constexpr float kSoftplusInfClamp = 104.0f;
inline constexpr float kKeyNormEps = 1.0e-12f;

static_assert(kGdpQkDim == 128U && kGdpVDim == 64U && kGdpConvKernel == 4U,
              "Expected NemoChonk GDP dims (qk=128, v=64, conv=4)");
static_assert(kGdpHouseholderOrder == 3U, "Expected NemoChonk GDP Householder order == 3");
static_assert(kGdpBlockThreads % kGfx1101WaveSize == 0 &&
                  kQkPerLane * kGfx1101WaveSize == static_cast<int>(kGdpQkDim) &&
                  kVColsPerWave * kGdpWavesPerBlock == static_cast<int>(kGdpVDim),
              "Wave32 workgroup tiling mismatch");

__device__ __forceinline__ float sanitize_finite(float x) { return strata::gfx1101::math::sanitize_finite_f32(x); }

__device__ __forceinline__ float safe_softplus_f32(float x) {
  if (isnan(x)) return 0.0f;
  if (!isfinite(x)) return (x > 0.0f) ? kSoftplusInfClamp : 0.0f;
  return log1pf(expf(-fabsf(x))) + fmaxf(x, 0.0f);
}

__device__ __forceinline__ float safe_softplus_decay_f32(float raw_decay, float decay_scale) {
  const float sp = safe_softplus_f32(raw_decay);
  const float scale = isfinite(decay_scale) ? fmaxf(decay_scale, 0.0f) : 1.0f;
  return expf(-fminf(sp * scale, kSoftplusInfClamp));
}

__device__ __forceinline__ float safe_silu_f32(float z) {
  if (isnan(z)) return 0.0f;
  if (!isfinite(z)) return (z > 0.0f) ? kSoftplusInfClamp : 0.0f;
  if (z >= 0.0f) return z / (1.0f + expf(-z));
  const float ez = expf(z);
  return z * (ez / (1.0f + ez));
}

__device__ __forceinline__ float wave32_reduce_sum(float v) {
  return strata::gfx1101::wave32::reduce_sum_f32<
      32, strata::gfx1101::wave32::ReduceOrder::Asc>(v);
}

// Kernel 1: Depthwise causal conv4 recurrence [batch, channels] with 4-tap ring buffer.
extern "C" __global__ __launch_bounds__(kGdpBlockThreads, 2)
void nemochonk_gdp_conv4_step_gfx1101_kernel(
    const float* __restrict__ x_in, float* __restrict__ conv_state,
    const float* __restrict__ weight, const float* __restrict__ bias,
    float* __restrict__ y_out, uint32_t batch_size, uint32_t channels, uint32_t apply_silu) {
  const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * static_cast<uint64_t>(blockDim.x) +
                       static_cast<uint64_t>(threadIdx.x);
  if (idx >= static_cast<uint64_t>(batch_size) * static_cast<uint64_t>(channels)) return;

  const uint32_t c = static_cast<uint32_t>(idx % static_cast<uint64_t>(channels));
  const uint64_t sbase = idx * kGdpConvKernel;
  const uint64_t wbase = static_cast<uint64_t>(c) * kGdpConvKernel;

  const float s1 = sanitize_finite(conv_state[sbase + 1U]);
  const float s2 = sanitize_finite(conv_state[sbase + 2U]);
  const float s3 = sanitize_finite(conv_state[sbase + 3U]);
  const float x0 = sanitize_finite(x_in[idx]);

  conv_state[sbase + 0U] = s1;
  conv_state[sbase + 1U] = s2;
  conv_state[sbase + 2U] = s3;
  conv_state[sbase + 3U] = x0;

  float acc = bias ? sanitize_finite(bias[c]) : 0.0f;
  acc = fmaf(sanitize_finite(weight[wbase + 0U]), s1, acc);
  acc = fmaf(sanitize_finite(weight[wbase + 1U]), s2, acc);
  acc = fmaf(sanitize_finite(weight[wbase + 2U]), s3, acc);
  acc = fmaf(sanitize_finite(weight[wbase + 3U]), x0, acc);
  y_out[idx] = (apply_silu != 0U) ? safe_silu_f32(acc) : acc;
}

// Kernel 2: Householder-3 (n_h=3) rank-3 state update + Mamba-2 RMSNorm*SiLU gate.
// Grid: (num_heads, batch_size, 1), Block: (256, 1, 1) = 8 Wave32 waves.
extern "C" __global__ __launch_bounds__(kGdpBlockThreads, 2)
void nemochonk_gdp_householder3_step_gfx1101_kernel(
    float* __restrict__ state, const float* __restrict__ q, const float* __restrict__ k_h3,
    const float* __restrict__ v_h3, const float* __restrict__ beta_h3,
    const float* __restrict__ decay_raw, const float* __restrict__ decay_scale,
    const float* __restrict__ z_gate, const float* __restrict__ rms_weight,
    float* __restrict__ out, uint32_t batch_size, uint32_t num_heads, float rms_eps) {
  const uint32_t h = blockIdx.x, b = blockIdx.y;
  if (h >= num_heads || b >= batch_size) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int wave_id = tid >> 5, lane_id = tid & 31;

  __shared__ __align__(16) float smem_k[kGdpHouseholderOrder][kGdpQkDim];
  __shared__ __align__(16) float smem_q[kGdpQkDim];
  __shared__ __align__(16) float smem_v[kGdpHouseholderOrder][kGdpVDim];
  __shared__ __align__(16) float smem_out[kGdpVDim];
  __shared__ __align__(16) float smem_beta[4];
  __shared__ __align__(16) float smem_alpha[4];

  const uint64_t bh = static_cast<uint64_t>(b) * num_heads + h;
  const uint64_t q_base = bh * kGdpQkDim;
  const uint64_t k_base = bh * (kGdpHouseholderOrder * kGdpQkDim);
  const uint64_t v_base = bh * (kGdpHouseholderOrder * kGdpVDim);
  const uint64_t beta_base = bh * kGdpHouseholderOrder;
  const uint64_t state_base = bh * (static_cast<uint64_t>(kGdpVDim) * kGdpQkDim);
  const uint64_t out_base = bh * kGdpVDim;

  // Stage 1: Cooperative load & L2-normalize k_h3[0..2], load q, v_h3, beta, and softplus decay.
  if (wave_id < static_cast<int>(kGdpHouseholderOrder)) {
    const int r = wave_id;
    float k_local[kQkPerLane];
    float sq_sum = 0.0f;
#pragma unroll
    for (int m = 0; m < kQkPerLane; ++m) {
      const int idx = m * kGfx1101WaveSize + lane_id;
      const float val = sanitize_finite(k_h3[k_base + static_cast<uint64_t>(r) * kGdpQkDim + idx]);
      k_local[m] = val;
      sq_sum = fmaf(val, val, sq_sum);
    }
    const float norm_sq = wave32_reduce_sum(sq_sum);
    const bool valid_key = (norm_sq > kKeyNormEps) && isfinite(norm_sq);
    const float inv_norm = valid_key ? rsqrtf(norm_sq) : 0.0f;
#pragma unroll
    for (int m = 0; m < kQkPerLane; ++m) {
      smem_k[r][m * kGfx1101WaveSize + lane_id] = k_local[m] * inv_norm;
    }
    if (lane_id == 0) {
      const float clamped = fminf(fmaxf(sanitize_finite(beta_h3[beta_base + r]), 0.0f), 2.0f);
      smem_beta[r] = valid_key ? clamped : 0.0f;
    }
  } else if (wave_id == 3) {
#pragma unroll
    for (int m = 0; m < kQkPerLane; ++m) {
      const int idx = m * kGfx1101WaveSize + lane_id;
      smem_q[idx] = sanitize_finite(q[q_base + idx]);
    }
  } else if (wave_id == 4) {
#pragma unroll
    for (int r = 0; r < static_cast<int>(kGdpHouseholderOrder); ++r) {
      const int c0 = lane_id, c1 = lane_id + kGfx1101WaveSize;
      if (v_h3 != nullptr) {
        const uint64_t rv_base = v_base + static_cast<uint64_t>(r) * kGdpVDim;
        smem_v[r][c0] = sanitize_finite(v_h3[rv_base + c0]);
        smem_v[r][c1] = sanitize_finite(v_h3[rv_base + c1]);
      } else {
        smem_v[r][c0] = 0.0f;
        smem_v[r][c1] = 0.0f;
      }
    }
  } else if (wave_id == 5 && lane_id == 0) {
    smem_alpha[0] = safe_softplus_decay_f32(decay_raw[bh], decay_scale ? decay_scale[h] : 1.0f);
  }
  __syncthreads();

  // Stage 2: Load each wave's 8 columns of S_h into registers and apply softplus decay.
  const float alpha = smem_alpha[0];
  float s_reg[kVColsPerWave][kQkPerLane];
  const int v_col_base = wave_id * kVColsPerWave;
#pragma unroll
  for (int c = 0; c < kVColsPerWave; ++c) {
    const uint64_t row_off = state_base + static_cast<uint64_t>(v_col_base + c) * kGdpQkDim;
#pragma unroll
    for (int m = 0; m < kQkPerLane; ++m) {
      s_reg[c][m] = sanitize_finite(state[row_off + m * kGfx1101WaveSize + lane_id]) * alpha;
    }
  }

  // Stage 3: Sequential Householder-3 reflection & delta update.
#pragma unroll
  for (int r = 0; r < static_cast<int>(kGdpHouseholderOrder); ++r) {
    const float beta_r = smem_beta[r];
    if (beta_r <= 0.0f) continue;
    float k_hat[kQkPerLane];
#pragma unroll
    for (int m = 0; m < kQkPerLane; ++m) k_hat[m] = smem_k[r][m * kGfx1101WaveSize + lane_id];
#pragma unroll
    for (int c = 0; c < kVColsPerWave; ++c) {
      float dot = 0.0f;
#pragma unroll
      for (int m = 0; m < kQkPerLane; ++m) dot = fmaf(k_hat[m], s_reg[c][m], dot);
      const float delta = beta_r * (smem_v[r][v_col_base + c] - wave32_reduce_sum(dot));
#pragma unroll
      for (int m = 0; m < kQkPerLane; ++m) s_reg[c][m] = fmaf(k_hat[m], delta, s_reg[c][m]);
    }
  }

  // Stage 4: Coalesced state writeback + query readout o = S^T q.
  float q_reg[kQkPerLane];
#pragma unroll
  for (int m = 0; m < kQkPerLane; ++m) q_reg[m] = smem_q[m * kGfx1101WaveSize + lane_id];
#pragma unroll
  for (int c = 0; c < kVColsPerWave; ++c) {
    const uint64_t row_off = state_base + static_cast<uint64_t>(v_col_base + c) * kGdpQkDim;
    float acc = 0.0f;
#pragma unroll
    for (int m = 0; m < kQkPerLane; ++m) {
      const float s_val = s_reg[c][m];
      state[row_off + m * kGfx1101WaveSize + lane_id] = s_val;
      acc = fmaf(q_reg[m], s_val, acc);
    }
    const float o_val = wave32_reduce_sum(acc);
    if (lane_id == 0) smem_out[v_col_base + c] = sanitize_finite(o_val);
  }
  __syncthreads();

  // Stage 5: Mamba-2 RMSNorm + SiLU gate over v_dim = 64 (Wave 0, 2 elems/lane).
  if (wave_id == 0) {
    const int c0 = lane_id, c1 = lane_id + kGfx1101WaveSize;
    const float o0 = sanitize_finite(smem_out[c0]);
    const float o1 = sanitize_finite(smem_out[c1]);
    const float sum_sq = wave32_reduce_sum(fmaf(o0, o0, o1 * o1));
    const float safe_eps = (isfinite(rms_eps) && rms_eps > 0.0f) ? rms_eps : 1.0e-6f;
    const float mean_sq = isfinite(sum_sq)
                              ? fmaxf(sum_sq * (1.0f / static_cast<float>(kGdpVDim)), 0.0f)
                              : 0.0f;
    const float inv_rms = rsqrtf(mean_sq + safe_eps);
    const float w0 = rms_weight ? sanitize_finite(rms_weight[c0]) : 1.0f;
    const float w1 = rms_weight ? sanitize_finite(rms_weight[c1]) : 1.0f;
    const float g0 = z_gate ? safe_silu_f32(z_gate[out_base + c0]) : 1.0f;
    const float g1 = z_gate ? safe_silu_f32(z_gate[out_base + c1]) : 1.0f;
    out[out_base + c0] = (o0 * inv_rms * w0) * g0;
    out[out_base + c1] = (o1 * inv_rms * w1) * g1;
  }
}

inline hipError_t launch_nemochonk_gdp_conv4_gfx1101(
    const float* x_in, float* conv_state, const float* weight, const float* bias, float* y_out,
    uint32_t batch_size, uint32_t channels, bool apply_silu, hipStream_t stream) {
  if (!x_in || !conv_state || !weight || !y_out) return hipErrorInvalidValue;
  if (batch_size == 0U || channels == 0U) return hipSuccess;
  const uint64_t total = static_cast<uint64_t>(batch_size) * channels;
  const uint64_t blocks = (total + kGdpBlockThreads - 1ULL) / kGdpBlockThreads;
  if (blocks > 0x7FFFFFFFULL) return hipErrorInvalidConfiguration;
  hipLaunchKernelGGL(
      nemochonk_gdp_conv4_step_gfx1101_kernel,
      dim3(static_cast<uint32_t>(blocks), 1U, 1U),
      dim3(static_cast<uint32_t>(kGdpBlockThreads), 1U, 1U), 0U, stream,
      x_in, conv_state, weight, bias, y_out, batch_size, channels, apply_silu ? 1U : 0U);
  return hipGetLastError();
}

inline hipError_t launch_nemochonk_gdp_householder3_step_gfx1101(
    float* state, const float* q, const float* k_h3, const float* v_h3, const float* beta_h3,
    const float* decay_raw, const float* decay_scale, const float* z_gate, const float* rms_weight,
    float* out, uint32_t batch_size, uint32_t num_heads, float rms_eps, hipStream_t stream) {
  if (!state || !q || !k_h3 || !beta_h3 || !decay_raw || !out) return hipErrorInvalidValue;
  if (batch_size == 0U || num_heads == 0U) return hipSuccess;
  if (num_heads > 65535U || batch_size > 65535U) return hipErrorInvalidConfiguration;
  hipLaunchKernelGGL(
      nemochonk_gdp_householder3_step_gfx1101_kernel,
      dim3(num_heads, batch_size, 1U),
      dim3(static_cast<uint32_t>(kGdpBlockThreads), 1U, 1U), 0U, stream,
      state, q, k_h3, v_h3, beta_h3, decay_raw, decay_scale, z_gate, rms_weight, out,
      batch_size, num_heads, rms_eps);
  return hipGetLastError();
}

} // namespace strata::nemochonk::hip
