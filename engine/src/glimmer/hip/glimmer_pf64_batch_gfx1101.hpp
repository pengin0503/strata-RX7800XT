#pragma once
// ============================================================================
// Muse Glimmer 1.5 30B — Batched Non-GEMV PF64 Prefill Kernels (gfx1101)
// Wave32, 0 flat-scratch spills, eliminates 3 * rows * 52 per-row PM4 loops.
// Delegates Wave32 reductions and FP16 conversions to glimmer_device_common.cuh.
// ============================================================================

#include <hip/hip_runtime.h>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "glimmer_device_common.cuh"

namespace strata::glimmer::pf64_batch {

static constexpr float kPf64RcpLn2 = 1.44269504088896340736f;
static constexpr float kPf64InvSqrt128 = 0.08838834764831845f;

} // namespace strata::glimmer::pf64_batch

// ----------------------------------------------------------------------------
// 1. Batched RMSNorm (F32 -> F32)
// Grid: (1, rows, 1), Block: (256, 1, 1)
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256)
void glimmer_pf64_batched_rmsnorm_kernel(
    const float* __restrict__ in,
    const float* __restrict__ w,
    float* __restrict__ out,
    int32_t rows,
    int32_t H,
    float eps) {
  const int row = static_cast<int>(blockIdx.y);
  if (row >= rows || H <= 0 || in == nullptr || out == nullptr) return;

  __shared__ float s_sum[8];
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const size_t row_off = static_cast<size_t>(row) * static_cast<size_t>(H);
  const float* x = in + row_off;
  float* y = out + row_off;

  float ss = 0.0f;
  for (int i = tid; i < H; i += 256) {
    const float v = x[i];
    ss += v * v;
  }
  ss = strata::glimmer::hip_common::wave32_sum(ss);
  if (lane == 0) s_sum[warp] = ss;
  __syncthreads();

  float total = (lane < 8) ? s_sum[lane] : 0.0f;
  total = strata::glimmer::hip_common::wave32_sum(total);
  const float rms_raw = total / static_cast<float>(H) + eps;
  const float inv_rms = isfinite(rms_raw) ? rsqrtf(fmaxf(rms_raw, 1.0e-12f)) : 0.0f;

  for (int i = tid; i < H; i += 256) {
    const float sc = (w != nullptr) ? w[i] : 1.0f;
    y[i] = x[i] * inv_rms * sc;
  }
}

// ----------------------------------------------------------------------------
// 2. Batched QK-Norm + RoPE + KV Store
// Grid: (34, rows, 1), Block: (64, 1, 1)  (blockIdx.x: 0..31 Q, 32..33 KV)
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(64)
void glimmer_pf64_batched_qknorm_rope_kernel(
    float* __restrict__ q,
    float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    uint16_t* __restrict__ k_cache,
    uint16_t* __restrict__ v_cache,
    const int32_t* __restrict__ pos_base_ptr,
    int32_t rows,
    int32_t is_swa,
    int32_t swa_cap,
    float neg_log2_theta_div64,
    float eps) {
  const int row = static_cast<int>(blockIdx.y);
  if (row >= rows || pos_base_ptr == nullptr || (is_swa && swa_cap <= 0)) return;
  const int pos = pos_base_ptr[0] + row;
  if (pos < 0) return;

  __shared__ float s_w[2];
  const bool swa_pow2 = is_swa && ((swa_cap & (swa_cap - 1)) == 0);
  const int kv_slot = is_swa ? (swa_pow2 ? (pos & (swa_cap - 1)) : (pos % swa_cap)) : glimmer_global_store_slot(pos, swa_cap);
  const int b = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const bool is_q = (b < 32);
  const int h = is_q ? b : (b - 32);
  float* vec = is_q
      ? (q + (static_cast<size_t>(row) * 32ULL + static_cast<size_t>(h)) * 128ULL)
      : (k + (static_cast<size_t>(row) * 2ULL + static_cast<size_t>(h)) * 128ULL);
  const float* nw = is_q ? q_norm : k_norm;

  const int d0 = tid * 2;
  const int d1 = tid * 2 + 1;
  const float x0 = vec[d0];
  const float x1 = vec[d1];
  float ss = x0 * x0 + x1 * x1;
  ss = strata::glimmer::hip_common::wave32_sum(ss);
  if (lane == 0) s_w[warp] = ss;
  __syncthreads();
  const float rms_raw = (s_w[0] + s_w[1]) / 128.0f + eps;
  const float inv_rms = isfinite(rms_raw) ? rsqrtf(fmaxf(rms_raw, 1.0e-12f)) : 0.0f;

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
    k_cache[base + d0] = strata::glimmer::hip_common::f32_to_f16_bits(y0);
    k_cache[base + d1] = strata::glimmer::hip_common::f32_to_f16_bits(y1);
    const float* vh = v + (static_cast<size_t>(row) * 2ULL + static_cast<size_t>(h)) * 128ULL;
    v_cache[base + d0] = strata::glimmer::hip_common::f32_to_f16_bits(vh[d0]);
    v_cache[base + d1] = strata::glimmer::hip_common::f32_to_f16_bits(vh[d1]);
  }
}

// ----------------------------------------------------------------------------
// 3. Batched GQA-16 Gated Prefill Attention (rows <= 64)
// Grid: (32, rows, 1), Block: (128, 1, 1)  (4 waves/head)
// ----------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128)
void glimmer_pf64_batched_gqa16_kernel(
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    float* __restrict__ out,
    const int32_t* __restrict__ pos_base_ptr,
    int32_t rows,
    int32_t is_swa,
    int32_t swa_window,
    int32_t swa_cap) {
  const int row = static_cast<int>(blockIdx.y);
  if (row >= rows || pos_base_ptr == nullptr ||
      (is_swa && (swa_window <= 0 || swa_cap < swa_window))) {
    return;
  }
  const int pos = pos_base_ptr[0] + row;
  if (pos < 0) return;

  const bool swa_pow2 = is_swa && ((swa_cap & (swa_cap - 1)) == 0);
  const int qh = static_cast<int>(blockIdx.x);
  const int kvh = qh >> 4;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int t_start = (is_swa && (pos + 1 > swa_window)) ? (pos + 1 - swa_window) : 0;
  const int t_end = pos + 1;
  const float inv_sqrt_d_log2e =
      strata::glimmer::pf64_batch::kPf64InvSqrt128 * strata::glimmer::pf64_batch::kPf64RcpLn2;

  const size_t q_off = (static_cast<size_t>(row) * 32ULL + static_cast<size_t>(qh)) * 128ULL;
  const float* qh_ptr = q + q_off;
  const float q0 = qh_ptr[lane];
  const float q1 = qh_ptr[lane + 32];
  const float q2 = qh_ptr[lane + 64];
  const float q3 = qh_ptr[lane + 96];

  float m_loc = -1e30f;
  float l_loc = 0.0f;
  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

  int kv_slot = t_start + warp;
  if (is_swa) {
    kv_slot = swa_pow2 ? (kv_slot & (swa_cap - 1)) : (kv_slot % swa_cap);
  }
  for (int t = t_start + warp; t < t_end; t += 4) {
    const size_t base = (static_cast<size_t>(kv_slot) * 2ULL + static_cast<size_t>(kvh)) * 128ULL;
    const uint16_t* kc = k_cache + base;
    const uint16_t* vc = v_cache + base;

    const float dot =
        q0 * strata::glimmer::hip_common::f16_bits_to_f32(kc[lane]) +
        q1 * strata::glimmer::hip_common::f16_bits_to_f32(kc[lane + 32]) +
        q2 * strata::glimmer::hip_common::f16_bits_to_f32(kc[lane + 64]) +
        q3 * strata::glimmer::hip_common::f16_bits_to_f32(kc[lane + 96]);
    const float score = strata::glimmer::hip_common::wave32_sum(dot) * inv_sqrt_d_log2e;

    if (isfinite(score)) {
      const float v0 = strata::glimmer::hip_common::f16_bits_to_f32(vc[lane]);
      const float v1 = strata::glimmer::hip_common::f16_bits_to_f32(vc[lane + 32]);
      const float v2 = strata::glimmer::hip_common::f16_bits_to_f32(vc[lane + 64]);
      const float v3 = strata::glimmer::hip_common::f16_bits_to_f32(vc[lane + 96]);
      if (l_loc == 0.0f) {
        m_loc = score;
        l_loc = 1.0f;
        o0 = v0; o1 = v1; o2 = v2; o3 = v3;
      } else if (score > m_loc) {
        const float d_old = m_loc - score;
        const float alpha = (isfinite(d_old) && d_old > -126.9f) ? exp2f(d_old) : 0.0f;
        l_loc = l_loc * alpha + 1.0f;
        o0 = o0 * alpha + v0;
        o1 = o1 * alpha + v1;
        o2 = o2 * alpha + v2;
        o3 = o3 * alpha + v3;
        m_loc = score;
      } else {
        const float d_cur = score - m_loc;
        if (isfinite(d_cur) && d_cur > -126.9f) {
          const float p = exp2f(d_cur);
          l_loc += p;
          o0 = fmaf(p, v0, o0);
          o1 = fmaf(p, v1, o1);
          o2 = fmaf(p, v2, o2);
          o3 = fmaf(p, v3, o3);
        }
      }
    }
    kv_slot += 4;
    if (is_swa && kv_slot >= swa_cap) {
      kv_slot -= swa_cap;
      if (kv_slot >= swa_cap) kv_slot %= swa_cap;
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
        const float c = (isfinite(dm) && dm > -126.9f) ? exp2f(dm) : 0.0f;
        l_all += s_l[w] * c;
        o_all += s_o[w][tid] * c;
      }
    }
    const float val = (l_all > 0.0f) ? (o_all / l_all) : 0.0f;
    const float g = gate[q_off + tid];
    const float sig = !isfinite(g) ? 0.0f
        : ((g < -88.0f) ? 0.0f
            : ((g > 88.0f) ? 1.0f
                : (1.0f / (1.0f + exp2f(-g * strata::glimmer::pf64_batch::kPf64RcpLn2)))));
    out[q_off + tid] = val * sig;
  }
}
