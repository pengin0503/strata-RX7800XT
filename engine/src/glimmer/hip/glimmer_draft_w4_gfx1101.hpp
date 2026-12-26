#pragma once
// SPDX-FileCopyrightText: 2026 pengin0503/strata-RX7800XT contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// dest: engine/src/glimmer/hip/glimmer_draft_w4_gfx1101.hpp
//
// Track 8 (Session 11 Part 18, 10-Parallel Wave 4):
//   Glimmer DFlash-2 Draft Step Fused Epilogue (RMSNorm + SWA KV-Ring Wrap
//   Append) & Calibrated Cumulative-Confidence Early-Exit Controller
//   (RX 7800 XT gfx1101, Wave32, 60 CUs, opt-in STRATA_GLIMMER_DRAFT_W4=0|1).
//
// Target measured hotspot (Muse Glimmer 1.5-30B DFlash-2 Draft):
//   draft = 7.67 ms/r = 12.1% of 63.12 ms/r total round.
//
// Design guarantees:
//   - Opt-in runtime selector STRATA_GLIMMER_DRAFT_W4=0|1 (default: 0).
//   - Zero raw v_dot4_i32_i8 inline ASM.
//   - Zero static float* s_scratch.
//   - Zero hipMalloc / heap allocation during HIP-Graph capture.
//   - Zero host-side per-step synchronization in the fused epilogue kernel.
//   - SCR = 0 B target (32 B fixed LDS for intra-block Wave32 reduction).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "../../kernels/hip/rdna3_gfx1101_common.hpp"

#ifdef __HIPCC__
#include <hip/hip_runtime.h>
#define DRAFTW4_HD __host__ __device__
#else
#define DRAFTW4_HD
#endif

namespace strata::glimmer::df2_hip::draft_w4 {

// --- Opt-in Env Selector: STRATA_GLIMMER_DRAFT_W4=0|1 (default: 0) ---
inline bool draft_w4_parse_env(const char* val) noexcept {
  if (val == nullptr || val[0] == '\0') return false;
  return std::strcmp(val, "1") == 0 ||
         std::strcmp(val, "true") == 0 ||
         std::strcmp(val, "TRUE") == 0 ||
         std::strcmp(val, "yes") == 0 ||
         std::strcmp(val, "on") == 0;
}

inline bool draft_w4_enabled() noexcept {
  static const bool s_enabled = draft_w4_parse_env(std::getenv("STRATA_GLIMMER_DRAFT_W4"));
  return s_enabled;
}

// --- Architectural / Sizing Constants ---
inline constexpr int32_t kDefaultSwaWindow = 1024;
inline constexpr int32_t kMinDraftStepsDefault = 4;
inline constexpr int32_t kMaxDraftStepsDefault = 16;
inline constexpr float kDefaultEarlyExitTau = 0.25f;
inline constexpr int32_t kDraftStepEpilogueLdsBytes = 8 * sizeof(float);  // 32 B

DRAFTW4_HD inline constexpr bool is_power_of_two_u32(uint32_t x) noexcept {
  return x != 0u && (x & (x - 1u)) == 0u;
}

// --- Part A: SWA KV-Ring Wrap Indexing ---
// Computes (pos + step) & (swa_window - 1) for power-of-2 windows (e.g. 1024).
// Uses unsigned 64-bit arithmetic to avoid signed overflow or negative wrap issues.
DRAFTW4_HD inline constexpr int32_t swa_ring_slot_w4(
    int64_t pos, int32_t step, int32_t swa_window) noexcept {
  if (swa_window <= 0) return 0;
  const int64_t idx = pos + static_cast<int64_t>(step);
  if (is_power_of_two_u32(static_cast<uint32_t>(swa_window))) {
    const uint64_t mask = static_cast<uint64_t>(swa_window - 1);
    return static_cast<int32_t>(static_cast<uint64_t>(idx) & mask);
  }
  const int64_t w = static_cast<int64_t>(swa_window);
  int64_t r = idx % w;
  if (r < 0) r += w;
  return static_cast<int32_t>(r);
}

DRAFTW4_HD inline constexpr std::size_t swa_kv_ring_offset_w4(
    int64_t pos, int32_t step, int32_t swa_window, int32_t kv_dim) noexcept {
  return static_cast<std::size_t>(swa_ring_slot_w4(pos, step, swa_window)) *
         static_cast<std::size_t>(kv_dim);
}

// --- Part A: Host Reference for Fused Post-Projection RMSNorm + SWA KV-Ring Append ---
inline void glimmer_draft_step_kv_append_w4_host(
    const float* x_in,
    const float* norm_w,
    const float* k_in,
    const float* v_in,
    float* norm_out,
    float* k_ring,
    float* v_ring,
    int64_t pos,
    int32_t M,
    int32_t H,
    int32_t kv_dim,
    int32_t swa_window = kDefaultSwaWindow,
    float eps = 1e-5f) noexcept {
  if (M <= 0 || H <= 0 || swa_window <= 0 || x_in == nullptr) return;

  for (int32_t step = 0; step < M; ++step) {
    const float* x_row = x_in + static_cast<std::size_t>(step) * static_cast<std::size_t>(H);
    double ss = 0.0;
    for (int32_t c = 0; c < H; ++c) {
      const double v = static_cast<double>(x_row[c]);
      ss += v * v;
    }
    const float inv = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(H)) + eps);
    if (norm_out != nullptr) {
      float* o_row = norm_out + static_cast<std::size_t>(step) * static_cast<std::size_t>(H);
      for (int32_t c = 0; c < H; ++c) {
        const float w = (norm_w != nullptr) ? norm_w[c] : 1.0f;
        o_row[c] = x_row[c] * inv * w;
      }
    }

    if (kv_dim > 0) {
      const std::size_t src_off =
          static_cast<std::size_t>(step) * static_cast<std::size_t>(kv_dim);
      const std::size_t dst_off = swa_kv_ring_offset_w4(pos, step, swa_window, kv_dim);
      if (k_in != nullptr && k_ring != nullptr) {
        for (int32_t d = 0; d < kv_dim; ++d) {
          k_ring[dst_off + static_cast<std::size_t>(d)] =
              k_in[src_off + static_cast<std::size_t>(d)];
        }
      }
      if (v_in != nullptr && v_ring != nullptr) {
        for (int32_t d = 0; d < kv_dim; ++d) {
          v_ring[dst_off + static_cast<std::size_t>(d)] =
              v_in[src_off + static_cast<std::size_t>(d)];
        }
      }
    }
  }
}

// --- Part B: Calibrated Cumulative-Confidence Early-Exit Controller ---
// Halts DFlash-2 draft rollout at step k in [min_steps, max_steps] when the
// running product of top-1 draft probabilities falls below threshold tau.
// Target verify remains lossless/exact under both greedy and sampling decoding.
class GlimmerDraftEarlyExitW4 {
 public:
  struct Config {
    int32_t min_steps = kMinDraftStepsDefault;  // Minimum draft steps before early exit
    int32_t max_steps = kMaxDraftStepsDefault;  // Maximum draft steps (hard cap)
    float tau = kDefaultEarlyExitTau;           // Cumulative confidence halt threshold
  };

  constexpr GlimmerDraftEarlyExitW4() noexcept = default;
  explicit constexpr GlimmerDraftEarlyExitW4(const Config& cfg) noexcept
      : cfg_{
            cfg.min_steps < 1 ? 1 : cfg.min_steps,
            cfg.max_steps < (cfg.min_steps < 1 ? 1 : cfg.min_steps)
                ? (cfg.min_steps < 1 ? 1 : cfg.min_steps)
                : cfg.max_steps,
            (cfg.tau == cfg.tau && cfg.tau >= 0.0f && cfg.tau <= 1.0f)
                ? cfg.tau
                : ((cfg.tau == cfg.tau)
                       ? (cfg.tau < 0.0f ? 0.0f : 1.0f)
                       : kDefaultEarlyExitTau)} {}

  void reset() noexcept {
    cum_prob_ = 1.0f;
    steps_completed_ = 0;
    halted_ = false;
  }

  // Updates running cumulative confidence with the next draft step's top-1 prob.
  // Returns true if draft rollout should halt after this step.
  bool observe_prob(float top1_prob) noexcept {
    if (halted_) return true;

    const float p = std::isnan(top1_prob)
                        ? 0.0f
                        : std::clamp(top1_prob, 0.0f, 1.0f);
    cum_prob_ *= p;
    ++steps_completed_;

    if (steps_completed_ >= cfg_.max_steps) {
      halted_ = true;
    } else if (steps_completed_ >= cfg_.min_steps && cum_prob_ < cfg_.tau) {
      halted_ = true;
    }
    return halted_;
  }

  // Stateless helper: returns step count k in [min(min_steps, count), min(max_steps, count)]
  // where rollout halts for a given sequence of top-1 draft probabilities.
  int32_t decide_num_steps(const float* top1_probs, int32_t count) const noexcept {
    if (count <= 0) return 0;
    const int32_t limit = std::min(count, cfg_.max_steps);
    GlimmerDraftEarlyExitW4 sim(cfg_);
    for (int32_t i = 0; i < limit; ++i) {
      const float p = (top1_probs != nullptr) ? top1_probs[i] : 0.0f;
      if (sim.observe_prob(p)) {
        return sim.steps_completed();
      }
    }
    return limit;
  }

  static constexpr float steps_saved_fraction(
      int32_t executed_steps, int32_t max_steps) noexcept {
    if (max_steps <= 0) return 0.0f;
    const int32_t clamped =
        executed_steps < 0 ? 0 : (executed_steps > max_steps ? max_steps : executed_steps);
    return static_cast<float>(max_steps - clamped) / static_cast<float>(max_steps);
  }

  float cum_prob() const noexcept { return cum_prob_; }
  int32_t steps_completed() const noexcept { return steps_completed_; }
  bool halted() const noexcept { return halted_; }
  const Config& config() const noexcept { return cfg_; }

 private:
  Config cfg_{};
  float cum_prob_ = 1.0f;
  int32_t steps_completed_ = 0;
  bool halted_ = false;
};

#ifdef __HIPCC__
// ============================================================================
// Device Kernel: Fused Post-Projection RMSNorm + SWA KV-Ring Wrap Append
//   - 1 block of 256 threads (8 Wave32) per draft step.
//   - 32 B static shared memory (s_red[8]), SCR = 0 B.
//   - Zero host-side per-step synchronization, HIP-Graph capture safe.
// ============================================================================

namespace draft_w4_detail {

__device__ __forceinline__ float warp_sum32_w4(float v) {
#pragma unroll
  for (int o = 16; o >= 1; o >>= 1) {
    v += __shfl_xor(v, o, 32);
  }
  return v;
}

}  // namespace draft_w4_detail

__global__ void __launch_bounds__(256)
glimmer_draft_step_kv_append_w4_kernel(
    const float* __restrict__ x_in,
    const float* __restrict__ norm_w,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    float* __restrict__ norm_out,
    float* __restrict__ k_ring,
    float* __restrict__ v_ring,
    int64_t pos,
    int32_t M,
    int32_t H,
    int32_t kv_dim,
    int32_t swa_window,
    float eps) {
  const int32_t step = static_cast<int32_t>(blockIdx.x);
  if (step >= M) return;
  const int32_t tid = static_cast<int32_t>(threadIdx.x);

  const std::size_t row_off = static_cast<std::size_t>(step) * static_cast<std::size_t>(H);
  const float* x_row = x_in + row_off;
  const bool x_vec4_ok = ((H & 3) == 0) && ((reinterpret_cast<uintptr_t>(x_row) & 15ULL) == 0ULL);
  const int32_t H4 = x_vec4_ok ? (H & ~3) : 0;

  // Pass 1: float4 vectorized sum-of-squares for RMSNorm
  float ss = 0.0f;
  for (int32_t c = tid * 4; c < H4; c += 256 * 4) {
    const float4 xv = *reinterpret_cast<const float4*>(x_row + c);
    ss = fmaf(xv.x, xv.x, ss);
    ss = fmaf(xv.y, xv.y, ss);
    ss = fmaf(xv.z, xv.z, ss);
    ss = fmaf(xv.w, xv.w, ss);
  }
  for (int32_t c = H4 + tid; c < H; c += 256) {
    const float v = x_row[c];
    ss = fmaf(v, v, ss);
  }

  __shared__ float s_red[8];
  ss = draft_w4_detail::warp_sum32_w4(ss);
  if ((tid & 31) == 0) s_red[tid >> 5] = ss;
  __syncthreads();
  float tot = (tid < 8) ? s_red[tid] : 0.0f;
  if (tid < 32) tot = draft_w4_detail::warp_sum32_w4(tot);
  if (tid == 0) {
    const float raw = tot / static_cast<float>(H) + eps;
    s_red[0] = isfinite(raw) ? rsqrtf(fmaxf(raw, 1.0e-12f)) : 0.0f;
  }
  __syncthreads();
  const float inv = s_red[0];

  // Pass 2: RMSNorm output write
  if (norm_out != nullptr) {
    float* o_row = norm_out + row_off;
    const bool out_vec4_ok = x_vec4_ok &&
        ((reinterpret_cast<uintptr_t>(o_row) & 15ULL) == 0ULL) &&
        (!norm_w || ((reinterpret_cast<uintptr_t>(norm_w) & 15ULL) == 0ULL));
    const int32_t OH4 = out_vec4_ok ? (H & ~3) : 0;
    for (int32_t c = tid * 4; c < OH4; c += 256 * 4) {
      const float4 xv = *reinterpret_cast<const float4*>(x_row + c);
      const float4 wv = norm_w ? *reinterpret_cast<const float4*>(norm_w + c)
                               : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
      const float4 yv = make_float4(
          xv.x * inv * wv.x, xv.y * inv * wv.y, xv.z * inv * wv.z, xv.w * inv * wv.w);
      *reinterpret_cast<float4*>(o_row + c) = yv;
    }
    for (int32_t c = OH4 + tid; c < H; c += 256) {
      const float w = norm_w ? norm_w[c] : 1.0f;
      o_row[c] = x_row[c] * inv * w;
    }
  }

  // Pass 3: SWA KV-ring wrap append (same launch, zero host sync)
  if (kv_dim > 0 && swa_window > 0) {
    const std::size_t src_off =
        static_cast<std::size_t>(step) * static_cast<std::size_t>(kv_dim);
    const std::size_t dst_off = swa_kv_ring_offset_w4(pos, step, swa_window, kv_dim);
    if (k_in != nullptr && k_ring != nullptr) {
      const float* ks = k_in + src_off;
      float* kd = k_ring + dst_off;
      const bool k_vec4_ok = ((kv_dim & 3) == 0) &&
          ((reinterpret_cast<uintptr_t>(ks) & 15ULL) == 0ULL) &&
          ((reinterpret_cast<uintptr_t>(kd) & 15ULL) == 0ULL);
      const int32_t K4 = k_vec4_ok ? (kv_dim & ~3) : 0;
      for (int32_t d = tid * 4; d < K4; d += 256 * 4) {
        *reinterpret_cast<float4*>(kd + d) = *reinterpret_cast<const float4*>(ks + d);
      }
      for (int32_t d = K4 + tid; d < kv_dim; d += 256) {
        kd[d] = ks[d];
      }
    }
    if (v_in != nullptr && v_ring != nullptr) {
      const float* vs = v_in + src_off;
      float* vd = v_ring + dst_off;
      const bool v_vec4_ok = ((kv_dim & 3) == 0) &&
          ((reinterpret_cast<uintptr_t>(vs) & 15ULL) == 0ULL) &&
          ((reinterpret_cast<uintptr_t>(vd) & 15ULL) == 0ULL);
      const int32_t V4 = v_vec4_ok ? (kv_dim & ~3) : 0;
      for (int32_t d = tid * 4; d < V4; d += 256 * 4) {
        *reinterpret_cast<float4*>(vd + d) = *reinterpret_cast<const float4*>(vs + d);
      }
      for (int32_t d = V4 + tid; d < kv_dim; d += 256) {
        vd[d] = vs[d];
      }
    }
  }
}

inline void launch_glimmer_draft_step_kv_append_w4(
    const float* d_x_in,
    const float* d_norm_w,
    const float* d_k_in,
    const float* d_v_in,
    float* d_norm_out,
    float* d_k_ring,
    float* d_v_ring,
    int64_t pos,
    int32_t M,
    int32_t H,
    int32_t kv_dim,
    int32_t swa_window,
    float eps,
    hipStream_t stream) {
  if (M <= 0 || H <= 0 || swa_window <= 0 || d_x_in == nullptr) return;
  glimmer_draft_step_kv_append_w4_kernel<<<M, 256, 0, stream>>>(
      d_x_in, d_norm_w, d_k_in, d_v_in, d_norm_out, d_k_ring, d_v_ring,
      pos, M, H, kv_dim, swa_window, eps);
}

#endif  // __HIPCC__

}  // namespace strata::glimmer::df2_hip::draft_w4
