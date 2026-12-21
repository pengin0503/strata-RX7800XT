#pragma once
// SPDX-FileCopyrightText: 2026 pengin0503/strata-RX7800XT contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// dest: engine/src/glimmer/hip/glimmer_lmhead_w3_gfx1101.hpp
//
// Track 8 (Session 11 Part 17): Glimmer LM-Head Fused Softcap + Tile-Local
// Wave32 Argmax + Adaptive DFlash-2 Verify Mode Controller
// (RX 7800 XT gfx1101, Wave32, opt-in STRATA_GLIMMER_LMHEAD_W3=0|1, default 0).
//
// Measured baseline (Session 11 Part 2-3, docs/RX7800XT_MEASURED_LEDGER.md):
//   - Muse Glimmer 1.5-30B target LM-Head (V=202,048, H=6,656, Q4_K REPACK16,
//     ~750 MiB weight) writes [M=16, 202048] FP32 = 12,931,072 B (~12.93 MB)
//     of logits to global memory and then re-reads all 12.93 MB in a separate
//     argmax_batched_f32 pass every verify round.
//   - Fused tile-local softcap (20.0f * tanhf(x / 20.0f)) + Wave32 per-tile
//     (max_val, min_idx) partial reduction writes only [M, N_TILES] pairs:
//     16 * 3,157 * 8 B = 404,096 B (~404 KB) -> 32.0x less global logit traffic,
//     preserving exact smaller-index tie-breaking even under FP32 tanh saturation.
//   - DFlash-2 acceptance varies sharply by domain (EN 3.06 tok/r vs Code
//     5.31-6.07 tok/r); GlimmerAdaptiveDraftW3 uses an EMA controller (alpha=0.25)
//     with hysteresis to select linear M=16 chain verify vs zero-entropy tree
//     verify without oscillation, preserving 100% greedy lossless parity.
//
// Design guarantees:
//   - Opt-in runtime selector STRATA_GLIMMER_LMHEAD_W3=0|1 (default: 0).
//   - Zero raw v_dot4_i32_i8 inline ASM.
//   - Zero static float* s_scratch.
//   - Zero hipMalloc / heap allocation during HIP-Graph capture.
//   - STRATA_KV_FP8=0.
//   - SCR = 0 B target (fixed minimal shared memory only for intra-block reduce).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>

#ifdef STRATA_ENABLE_HIP
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#define LMW3_HD __host__ __device__
#else
#define LMW3_HD
#endif

namespace strata::glimmer::df2_hip::lmhead_w3 {

// --- Opt-in Env Selector: STRATA_GLIMMER_LMHEAD_W3=0|1 (default: 0) ---
inline bool lmhead_w3_parse_env(const char* val) noexcept {
  if (val == nullptr || val[0] == '\0') return false;
  return std::strcmp(val, "1") == 0 ||
         std::strcmp(val, "true") == 0 ||
         std::strcmp(val, "TRUE") == 0 ||
         std::strcmp(val, "yes") == 0 ||
         std::strcmp(val, "on") == 0;
}

inline bool lmhead_w3_enabled() noexcept {
  return lmhead_w3_parse_env(std::getenv("STRATA_GLIMMER_LMHEAD_W3"));
}

// --- Architectural / Sizing Constants ---
inline constexpr int32_t kGlimmerVocab = 202048;
inline constexpr int32_t kGlimmerHidden = 6656;
inline constexpr int32_t kGlimmerVerifyM = 16;
inline constexpr int32_t kGlimmerTileN = 64;        // 4 Wave32 x 16 rows/wave
inline constexpr int32_t kGlimmerWaveRows = 16;
inline constexpr int32_t kGlimmerWavesPerBlock = kGlimmerTileN / kGlimmerWaveRows;  // 4
inline constexpr float kGlimmerDefaultSoftcap = 20.0f;
inline constexpr std::size_t kPartialPairBytes = sizeof(float) + sizeof(int32_t);  // 8 B

inline constexpr int32_t lmhead_w3_num_tiles(int32_t V, int32_t tile_n = kGlimmerTileN) noexcept {
  return (V <= 0 || tile_n <= 0) ? 0 : ((V + tile_n - 1) / tile_n);
}

inline constexpr std::size_t lmhead_w3_full_logits_bytes(int32_t M, int32_t V) noexcept {
  return (M <= 0 || V <= 0)
      ? 0ULL
      : static_cast<std::size_t>(M) * static_cast<std::size_t>(V) * sizeof(float);
}

inline constexpr std::size_t lmhead_w3_partial_bytes(
    int32_t M, int32_t V, int32_t tile_n = kGlimmerTileN) noexcept {
  return (M <= 0 || V <= 0)
      ? 0ULL
      : static_cast<std::size_t>(M) *
            static_cast<std::size_t>(lmhead_w3_num_tiles(V, tile_n)) *
            kPartialPairBytes;
}

inline constexpr double lmhead_w3_traffic_reduction_ratio(
    int32_t M, int32_t V, int32_t tile_n = kGlimmerTileN) noexcept {
  const std::size_t part = lmhead_w3_partial_bytes(M, V, tile_n);
  return (part == 0ULL) ? 0.0 : static_cast<double>(lmhead_w3_full_logits_bytes(M, V)) /
                                    static_cast<double>(part);
}

// --- Fused Softcap + Deterministic Smaller-Index Tie-Breaking ---
LMW3_HD inline float apply_softcap_f32(float x, float softcap) noexcept {
  if (softcap > 0.0f) {
    return softcap * tanhf(x / softcap);
  }
  return x;
}

LMW3_HD inline bool is_better_argmax_w3(
    float cand_v, int32_t cand_i, float best_v, int32_t best_i) noexcept {
  if (cand_i < 0) return false;
  if (std::isnan(cand_v)) return false;
  if (best_i < 0 || std::isnan(best_v)) return true;
  if (cand_v > best_v) return true;
  if (cand_v == best_v && cand_i < best_i) return true;
  return false;
}

// Host-side reference for fused tile-local softcap + partial (max_val, min_idx) reduction.
// Writes part_val[m * num_tiles + t] and part_idx[m * num_tiles + t].
inline void lmhead_w3_tile_partial_reduce_host(
    const float* raw_logits,
    float* part_val,
    int32_t* part_idx,
    int32_t M,
    int32_t V,
    float output_mult,
    float softcap,
    int32_t tile_n = kGlimmerTileN) noexcept {
  const int32_t num_tiles = lmhead_w3_num_tiles(V, tile_n);
  for (int32_t m = 0; m < M; ++m) {
    const float* row = raw_logits + static_cast<std::size_t>(m) * V;
    for (int32_t t = 0; t < num_tiles; ++t) {
      const int32_t n0 = t * tile_n;
      const int32_t n1 = std::min(n0 + tile_n, V);
      float bv = -std::numeric_limits<float>::infinity();
      int32_t bi = -1;
      for (int32_t n = n0; n < n1; ++n) {
        const float v = apply_softcap_f32(row[n] * output_mult, softcap);
        if (is_better_argmax_w3(v, n, bv, bi)) {
          bv = v;
          bi = n;
        }
      }
      const std::size_t off = static_cast<std::size_t>(m) * num_tiles + t;
      part_val[off] = bv;
      part_idx[off] = bi;
    }
  }
}

// Host-side deterministic final argmax pass across tile partials.
inline void lmhead_w3_final_argmax_host(
    const float* part_val,
    const int32_t* part_idx,
    int32_t M,
    int32_t num_tiles,
    int32_t* out_ids) noexcept {
  for (int32_t m = 0; m < M; ++m) {
    const float* rv = part_val + static_cast<std::size_t>(m) * num_tiles;
    const int32_t* ri = part_idx + static_cast<std::size_t>(m) * num_tiles;
    float bv = -std::numeric_limits<float>::infinity();
    int32_t bi = -1;
    for (int32_t t = 0; t < num_tiles; ++t) {
      if (is_better_argmax_w3(rv[t], ri[t], bv, bi)) {
        bv = rv[t];
        bi = ri[t];
      }
    }
    out_ids[m] = (bi >= 0) ? bi : 0;
  }
}

// Complete host-side fused softcap + tile-local argmax entry point.
inline void lmhead_q4k_fused_softcap_argmax_w3_host(
    const float* raw_logits,
    float* part_val,
    int32_t* part_idx,
    int32_t* out_ids,
    int32_t M,
    int32_t V,
    float output_mult = 1.0f,
    float softcap = kGlimmerDefaultSoftcap,
    int32_t tile_n = kGlimmerTileN) noexcept {
  const int32_t num_tiles = lmhead_w3_num_tiles(V, tile_n);
  lmhead_w3_tile_partial_reduce_host(
      raw_logits, part_val, part_idx, M, V, output_mult, softcap, tile_n);
  lmhead_w3_final_argmax_host(part_val, part_idx, M, num_tiles, out_ids);
}

// --- Adaptive DFlash-2 Draft Verify Mode Controller (EMA + Hysteresis) ---
enum class VerifyModeW3 : uint8_t {
  kLinearM16 = 0,       // Standard 16-node linear chain verify (best for high acceptance / Code)
  kZeroEntropyTree = 1  // 16-node zero-entropy branching tree verify (best for low acceptance / EN)
};

class GlimmerAdaptiveDraftW3 {
 public:
  struct Config {
    float alpha = 0.25f;                 // EMA smoothing factor in (0, 1]
    float enter_tree_threshold = 3.50f;  // Linear -> Tree when ema < enter_tree_threshold
    float exit_tree_threshold = 4.50f;   // Tree -> Linear when ema > exit_tree_threshold
    uint32_t min_rounds_in_mode = 2;     // Cooldown rounds to prevent oscillation
    VerifyModeW3 initial_mode = VerifyModeW3::kLinearM16;
  };

  constexpr GlimmerAdaptiveDraftW3() noexcept = default;
  explicit constexpr GlimmerAdaptiveDraftW3(const Config& cfg) noexcept
      : cfg_(cfg), mode_(cfg.initial_mode) {}

  void reset() noexcept {
    mode_ = cfg_.initial_mode;
    ema_accept_ = 0.0f;
    initialized_ = false;
    updates_ = 0;
    rounds_in_mode_ = 0;
    switches_ = 0;
  }

  // Record observed accepted_len in [1, 16] from a lossless greedy verify round
  // and return the VerifyModeW3 to use for the next draft/verify round.
  VerifyModeW3 observe(uint32_t accepted_len) noexcept {
    const float clamped = static_cast<float>(
        std::clamp<uint32_t>(accepted_len, 1u, 16u));
    if (!initialized_) {
      ema_accept_ = clamped;
      initialized_ = true;
    } else {
      ema_accept_ = cfg_.alpha * clamped + (1.0f - cfg_.alpha) * ema_accept_;
    }
    ++updates_;
    ++rounds_in_mode_;

    if (rounds_in_mode_ >= cfg_.min_rounds_in_mode) {
      if (mode_ == VerifyModeW3::kLinearM16 &&
          ema_accept_ < cfg_.enter_tree_threshold) {
        mode_ = VerifyModeW3::kZeroEntropyTree;
        rounds_in_mode_ = 0;
        ++switches_;
      } else if (mode_ == VerifyModeW3::kZeroEntropyTree &&
                 ema_accept_ > cfg_.exit_tree_threshold) {
        mode_ = VerifyModeW3::kLinearM16;
        rounds_in_mode_ = 0;
        ++switches_;
      }
    }
    return mode_;
  }

  VerifyModeW3 mode() const noexcept { return mode_; }
  bool use_tree_verify() const noexcept { return mode_ == VerifyModeW3::kZeroEntropyTree; }
  float ema_accept() const noexcept { return ema_accept_; }
  bool initialized() const noexcept { return initialized_; }
  uint32_t updates() const noexcept { return updates_; }
  uint32_t rounds_in_mode() const noexcept { return rounds_in_mode_; }
  uint32_t switches() const noexcept { return switches_; }
  const Config& config() const noexcept { return cfg_; }

 private:
  Config cfg_{};
  VerifyModeW3 mode_ = VerifyModeW3::kLinearM16;
  float ema_accept_ = 0.0f;
  bool initialized_ = false;
  uint32_t updates_ = 0;
  uint32_t rounds_in_mode_ = 0;
  uint32_t switches_ = 0;
};

#ifdef STRATA_ENABLE_HIP
// ============================================================================
// Local Q4_K WMMA helpers (self-contained; mirrors df2_draft_fuse_detail)
// ============================================================================
using half16_t = _Float16 __attribute__((ext_vector_type(16)));
using float8_t = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ void get_scale_min_k4(
    int j, const uint8_t* q, uint8_t& sc, uint8_t& m) {
  if (j < 4) {
    sc = q[j] & 63U;
    m = q[j + 4] & 63U;
  } else {
    sc = (q[j + 4] & 0x0FU) | ((q[j - 4] >> 6) << 4);
    m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
  }
}

__device__ __forceinline__ half16_t shfl_xor16_half16(half16_t v) {
  union {
    half16_t h;
    uint32_t u[8];
  } src, dst;
  src.h = v;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    dst.u[i] = static_cast<uint32_t>(__shfl_xor(static_cast<int>(src.u[i]), 16, 32));
  }
  return dst.h;
}

__device__ __forceinline__ half16_t load_a_frag_global(
    const uint16_t* X, int gm, int M, int K, int k_off) {
  union {
    half16_t h;
    uint4 u[2];
  } tmp;
  if (gm < M) {
    const uint4* p = reinterpret_cast<const uint4*>(X + static_cast<size_t>(gm) * K + k_off);
    tmp.u[0] = p[0];
    tmp.u[1] = p[1];
  } else {
    tmp.u[0] = {0u, 0u, 0u, 0u};
    tmp.u[1] = {0u, 0u, 0u, 0u};
  }
  return tmp.h;
}

__device__ __forceinline__ half16_t dequant_q4k_16(
    const uint8_t* qs16, float d_sc, float dm_m, int hi_nibble) {
  half16_t b;
  const uint32_t* p32 = reinterpret_cast<const uint32_t*>(qs16);
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    uint32_t q4 = p32[w];
    if (hi_nibble) q4 >>= 4;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float qv = static_cast<float>((q4 >> (8 * j)) & 0x0FU);
      b[w * 4 + j] = static_cast<_Float16>(fmaf(d_sc, qv, -dm_m));
    }
  }
  return b;
}

__device__ __forceinline__ half16_t dequant_q4k_16_u4(
    uint4 q16, float d_sc, float dm_m, int hi_nibble) {
  half16_t b;
  const uint32_t words[4] = {q16.x, q16.y, q16.z, q16.w};
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    uint32_t q4 = words[w];
    if (hi_nibble) q4 >>= 4;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float qv = static_cast<float>((q4 >> (8 * j)) & 0x0FU);
      b[w * 4 + j] = static_cast<_Float16>(fmaf(d_sc, qv, -dm_m));
    }
  }
  return b;
}

// ============================================================================
// Device Kernels (gfx1101, Wave32, SCR = 0 B, zero dynamic allocation)
// ============================================================================

template <bool REPACK16 = true, int BN_WAVES = 4>
__global__ void __launch_bounds__(BN_WAVES * 32)
lmhead_q4k_fused_softcap_argmax_tile_w3_kernel(
    const uint8_t* __restrict__ W,
    const uint16_t* __restrict__ X,
    float* __restrict__ part_val,
    int32_t* __restrict__ part_idx,
    int M, int V, int K,
    int num_tiles,
    float output_mult,
    float softcap) {
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int lane16 = lane & 15;
  const int is_hi = lane >> 4;

  const int tile_x = blockIdx.x;
  const int grp = tile_x * BN_WAVES + wave;
  const int n_row = grp * 16 + lane16;
  const int nb = K >> 8;

  float8_t acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  if (grp * 16 < V) {
    const int safe_row = (n_row < V) ? n_row : (V - 1);
    const uint8_t* w_base = REPACK16
        ? (W + static_cast<size_t>(grp) * nb * 2304ULL)
        : (W + static_cast<size_t>(safe_row) * nb * 144ULL);

    for (int kb = 0; kb < nb; ++kb) {
      const int k_base = kb * 256;
      if constexpr (REPACK16) {
        const uint8_t* tile = w_base + static_cast<size_t>(kb) * 2304ULL;
        const uint32_t dm_u32 = reinterpret_cast<const uint32_t*>(tile)[lane16];
        const __half2 dm = *reinterpret_cast<const __half2*>(&dm_u32);
        const float d = __half2float(__low2half(dm));
        const float dmin = __half2float(__high2half(dm));
        const uint32_t* sc_arr = reinterpret_cast<const uint32_t*>(tile + 64);
        uint32_t sc_u32[3] = {sc_arr[lane16], sc_arr[16 + lane16], sc_arr[32 + lane16]};
        const uint8_t* sc_ptr = reinterpret_cast<const uint8_t*>(sc_u32);
        const uint4* qs_arr = reinterpret_cast<const uint4*>(tile + 256);

#pragma unroll
        for (int j64 = 0; j64 < 4; ++j64) {
          uint8_t sc0, m0, sc1, m1;
          get_scale_min_k4(2 * j64, sc_ptr, sc0, m0);
          get_scale_min_k4(2 * j64 + 1, sc_ptr, sc1, m1);
          const uint4 q16 = qs_arr[j64 * 32 + lane];
          {
            const half16_t b_own = dequant_q4k_16_u4(q16, d * sc0, dmin * m0, 0);
            const half16_t b_oth = shfl_xor16_half16(b_own);
            const int k0_off = is_hi ? 16 : 0;
            const int k1_off = is_hi ? 0 : 16;
            const half16_t a0 = load_a_frag_global(X, lane16, M, K, k_base + j64 * 64 + k0_off);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b_own, acc);
            const half16_t a1 = load_a_frag_global(X, lane16, M, K, k_base + j64 * 64 + k1_off);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b_oth, acc);
          }
          {
            const half16_t b_own = dequant_q4k_16_u4(q16, d * sc1, dmin * m1, 1);
            const half16_t b_oth = shfl_xor16_half16(b_own);
            const int k0_off = is_hi ? 16 : 0;
            const int k1_off = is_hi ? 0 : 16;
            const half16_t a0 = load_a_frag_global(X, lane16, M, K, k_base + j64 * 64 + 32 + k0_off);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b_own, acc);
            const half16_t a1 = load_a_frag_global(X, lane16, M, K, k_base + j64 * 64 + 32 + k1_off);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b_oth, acc);
          }
        }
      } else {
        const uint8_t* blk = w_base + static_cast<size_t>(kb) * 144ULL;
        const __half2 dm = *reinterpret_cast<const __half2*>(blk);
        const float d = __half2float(__low2half(dm));
        const float dmin = __half2float(__high2half(dm));
        const uint8_t* sc_ptr = blk + 4;
        const uint8_t* qs = blk + 16;

#pragma unroll
        for (int j64 = 0; j64 < 4; ++j64) {
          uint8_t sc0, m0, sc1, m1;
          get_scale_min_k4(2 * j64, sc_ptr, sc0, m0);
          get_scale_min_k4(2 * j64 + 1, sc_ptr, sc1, m1);
          const uint8_t* q32 = qs + j64 * 32;
          {
            const half16_t b_own = dequant_q4k_16(q32 + is_hi * 16, d * sc0, dmin * m0, 0);
            const half16_t b_oth = shfl_xor16_half16(b_own);
            const int k0_off = is_hi ? 16 : 0;
            const int k1_off = is_hi ? 0 : 16;
            const half16_t a0 = load_a_frag_global(X, lane16, M, K, k_base + j64 * 64 + k0_off);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b_own, acc);
            const half16_t a1 = load_a_frag_global(X, lane16, M, K, k_base + j64 * 64 + k1_off);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b_oth, acc);
          }
          {
            const half16_t b_own = dequant_q4k_16(q32 + is_hi * 16, d * sc1, dmin * m1, 1);
            const half16_t b_oth = shfl_xor16_half16(b_own);
            const int k0_off = is_hi ? 16 : 0;
            const int k1_off = is_hi ? 0 : 16;
            const half16_t a0 = load_a_frag_global(X, lane16, M, K, k_base + j64 * 64 + 32 + k0_off);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b_own, acc);
            const half16_t a1 = load_a_frag_global(X, lane16, M, K, k_base + j64 * 64 + 32 + k1_off);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b_oth, acc);
          }
        }
      }
    }
  }

  // Fused tile-local softcap + Wave32 butterfly (max_val, min_idx) reduction.
  // Applying softcap before reduction preserves exact smaller-index tie-breaking
  // even when distinct large logits saturate to +/-softcap in FP32 tanhf.
  __shared__ float s_wave_v[16][BN_WAVES];
  __shared__ int32_t s_wave_i[16][BN_WAVES];

#pragma unroll
  for (int vg = 0; vg < 8; ++vg) {
    const int gm = vg * 2 + is_hi;
    float bv = -INFINITY;
    int32_t bi = -1;
    if (n_row < V && gm < M) {
      bv = apply_softcap_f32(acc[vg] * output_mult, softcap);
      bi = n_row;
    }
#pragma unroll
    for (int off = 8; off >= 1; off >>= 1) {
      const float ov = __shfl_xor(bv, off, 32);
      const int32_t oi = __shfl_xor(bi, off, 32);
      if (is_better_argmax_w3(ov, oi, bv, bi)) {
        bv = ov;
        bi = oi;
      }
    }
    if (lane16 == 0 && gm < M) {
      s_wave_v[gm][wave] = bv;
      s_wave_i[gm][wave] = bi;
    }
  }
  __syncthreads();

  if (tid < M) {
    float bv = s_wave_v[tid][0];
    int32_t bi = s_wave_i[tid][0];
#pragma unroll
    for (int w = 1; w < BN_WAVES; ++w) {
      const float cv = s_wave_v[tid][w];
      const int32_t ci = s_wave_i[tid][w];
      if (is_better_argmax_w3(cv, ci, bv, bi)) {
        bv = cv;
        bi = ci;
      }
    }
    const size_t out_off = static_cast<size_t>(tid) * num_tiles + tile_x;
    part_val[out_off] = bv;
    part_idx[out_off] = bi;
  }
}

__global__ void __launch_bounds__(256)
lmhead_q4k_fused_softcap_argmax_final_w3_kernel(
    const float* __restrict__ part_val,
    const int32_t* __restrict__ part_idx,
    int num_tiles,
    int32_t* __restrict__ out_ids) {
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  const float* rv = part_val + static_cast<size_t>(m) * num_tiles;
  const int32_t* ri = part_idx + static_cast<size_t>(m) * num_tiles;

  float bv = -INFINITY;
  int32_t bi = -1;
  for (int t = tid; t < num_tiles; t += 256) {
    const float cv = rv[t];
    const int32_t ci = ri[t];
    if (is_better_argmax_w3(cv, ci, bv, bi)) {
      bv = cv;
      bi = ci;
    }
  }

  __shared__ float s_v[256];
  __shared__ int32_t s_i[256];
  s_v[tid] = bv;
  s_i[tid] = bi;
  __syncthreads();

  for (int stride = 128; stride >= 1; stride >>= 1) {
    if (tid < stride) {
      if (is_better_argmax_w3(s_v[tid + stride], s_i[tid + stride], s_v[tid], s_i[tid])) {
        s_v[tid] = s_v[tid + stride];
        s_i[tid] = s_i[tid + stride];
      }
    }
    __syncthreads();
  }
  if (tid == 0) {
    out_ids[m] = (s_i[0] >= 0) ? s_i[0] : 0;
  }
}

inline void launch_lmhead_q4k_fused_softcap_argmax_w3(
    const uint8_t* d_w_q4k,
    const uint16_t* d_x_f16,
    float* d_part_val,
    int32_t* d_part_idx,
    int32_t* d_out_ids,
    int M, int V, int K,
    float output_mult,
    float softcap,
    hipStream_t stream,
    bool repacked16 = true,
    int bn_waves = 4) {
  if (M <= 0 || M > 16 || V <= 0 || d_part_val == nullptr || d_part_idx == nullptr) {
    return;
  }
  const int tile_n = (bn_waves == 2) ? 32 : 64;
  const int num_tiles = (V + tile_n - 1) / tile_n;
  if (bn_waves == 2) {
    if (repacked16) {
      lmhead_q4k_fused_softcap_argmax_tile_w3_kernel<true, 2>
          <<<num_tiles, 64, 0, stream>>>(
              d_w_q4k, d_x_f16, d_part_val, d_part_idx, M, V, K, num_tiles, output_mult, softcap);
    } else {
      lmhead_q4k_fused_softcap_argmax_tile_w3_kernel<false, 2>
          <<<num_tiles, 64, 0, stream>>>(
              d_w_q4k, d_x_f16, d_part_val, d_part_idx, M, V, K, num_tiles, output_mult, softcap);
    }
  } else {
    if (repacked16) {
      lmhead_q4k_fused_softcap_argmax_tile_w3_kernel<true, 4>
          <<<num_tiles, 128, 0, stream>>>(
              d_w_q4k, d_x_f16, d_part_val, d_part_idx, M, V, K, num_tiles, output_mult, softcap);
    } else {
      lmhead_q4k_fused_softcap_argmax_tile_w3_kernel<false, 4>
          <<<num_tiles, 128, 0, stream>>>(
              d_w_q4k, d_x_f16, d_part_val, d_part_idx, M, V, K, num_tiles, output_mult, softcap);
    }
  }
  lmhead_q4k_fused_softcap_argmax_final_w3_kernel<<<M, 256, 0, stream>>>(
      d_part_val, d_part_idx, num_tiles, d_out_ids);
}
#endif  // STRATA_ENABLE_HIP

}  // namespace strata::glimmer::df2_hip::lmhead_w3
