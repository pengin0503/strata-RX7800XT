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
#include <type_traits>

#ifdef STRATA_ENABLE_HIP
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#define LMW3_HD __host__ __device__
#else
#include "../glimmer_quant_dequant.hpp"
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
  static const bool enabled =
      lmhead_w3_parse_env(std::getenv("STRATA_GLIMMER_LMHEAD_W3"));
  return enabled;
}

// Wave s11p53: opt-in non-temporal weight streaming for 750 MiB LM-Head (default: OFF).
inline constexpr bool kDefaultLmheadW3NtWeights = false;
inline bool lmhead_w3_nt_weights_enabled() noexcept {
  static const bool enabled = []() noexcept {
    const char* v = std::getenv("STRATA_GLIMMER_LMHEAD_W3_NT");
    if (v == nullptr) return kDefaultLmheadW3NtWeights;
    return lmhead_w3_parse_env(v);
  }();
  return enabled;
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

// --- Wave s11p57 + s11p65: GSQ-RCO LM-Head Quant Support (Q8_0, Q6_K, Q4_K, IQ4_XS, IQ3_S, Q3_K) ---
enum class LmHeadQuantW3 : uint32_t {
  kQ8_0  = 8U,   // 272 B / 256 elems (8 x 34 B; saves 1,202.37 MiB vs BF16)
  kQ6K   = 14U,  // 210 B / 256 elems (saves 1,512.99 MiB vs BF16)
  kQ4K   = 12U,  // 144 B / 256 elems
  kIQ4XS = 23U,  // 136 B / 256 elems (GSQ-RCO IQ3_XXS & IQ3_S output.weight)
  kIQ3S  = 21U,  // 110 B / 256 elems (GSQ-RCO IQ2_S output.weight)
  kQ3K   = 11U,  // 110 B / 256 elems (GSQ-RCO IQ2_XS output.weight)
};

[[nodiscard]] constexpr std::size_t lmhead_w3_block_bytes(LmHeadQuantW3 q) noexcept {
  switch (q) {
    case LmHeadQuantW3::kQ8_0:  return 272U;
    case LmHeadQuantW3::kQ6K:   return 210U;
    case LmHeadQuantW3::kQ4K:   return 144U;
    case LmHeadQuantW3::kIQ4XS: return 136U;
    case LmHeadQuantW3::kIQ3S:  return 110U;
    case LmHeadQuantW3::kQ3K:   return 110U;
  }
  return 0U;
}

[[nodiscard]] constexpr std::size_t lmhead_w3_row_bytes(LmHeadQuantW3 q, int32_t K) noexcept {
  if (K <= 0 || (K & 255) != 0) return 0U;
  const std::size_t bb = lmhead_w3_block_bytes(q);
  if (bb == 0U) return 0U;
  return static_cast<std::size_t>(K / 256) * bb;
}

// --- Fused Softcap + Deterministic Smaller-Index Tie-Breaking ---
LMW3_HD inline float sanitize_logit_w3(float x) noexcept {
  if (std::isnan(x) || (std::isinf(x) && x > 0.0f)) {
    return -std::numeric_limits<float>::infinity();
  }
  return x;
}

LMW3_HD inline float apply_softcap_f32(float x, float softcap) noexcept {
  const float sx = sanitize_logit_w3(x);
  if (softcap > 0.0f && std::isfinite(softcap)) {
#if defined(__HIP_DEVICE_COMPILE__)
    const float z = sx / softcap;
    const float az = fabsf(z);
    const float t = exp2f(-2.8853900817779268f * az);
    return softcap * ((az < 0.004f) ? z : copysignf((1.0f - t) / (1.0f + t), z));
#else
    return softcap * tanhf(sx / softcap);
#endif
  }
  return sx;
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

// --- Wave s11p58: Host & Device Quantized LM-Head (Q4_K, IQ4_XS, IQ3_S, Q3_K) ---
LMW3_HD inline uint16_t lmw3_read_le_u16(const uint8_t* p) noexcept {
  return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) |
                               static_cast<uint16_t>(static_cast<uint16_t>(p[1]) << 8U));
}

LMW3_HD inline float lmw3_fp16_to_f32_safe(uint16_t h) noexcept {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000U) << 16U;
  const uint32_t exp = static_cast<uint32_t>((h >> 10U) & 0x1FU);
  const uint32_t mant = static_cast<uint32_t>(h & 0x03FFU);
  if (exp == 0x1FU) return 0.0f;
  if (exp == 0U) {
    if (mant == 0U) return 0.0f;
    const float v = static_cast<float>(mant) * (1.0f / 16777216.0f);
    return (sign != 0U) ? -v : v;
  }
  const uint32_t bits = sign | ((exp + 112U) << 23U) | (mant << 13U);
#ifdef __HIP_DEVICE_COMPILE__
  return __uint_as_float(bits);
#else
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return std::isfinite(out) ? out : 0.0f;
#endif
}

LMW3_HD inline void lmw3_get_scale_min_k4_safe(
    int j, const uint8_t* q, uint8_t& sc, uint8_t& m) noexcept {
  if (j < 4) {
    sc = static_cast<uint8_t>(q[j] & 63U);
    m = static_cast<uint8_t>(q[j + 4] & 63U);
  } else {
    sc = static_cast<uint8_t>((q[j + 4] & 0x0FU) | ((q[j - 4] >> 6U) << 4U));
    m = static_cast<uint8_t>((q[j + 4] >> 4U) | ((q[j] >> 6U) << 4U));
  }
}

#ifndef STRATA_ENABLE_HIP
[[nodiscard]] constexpr mckp::GgmlType lmhead_w3_to_ggml_type(LmHeadQuantW3 q) noexcept {
  switch (q) {
    case LmHeadQuantW3::kQ8_0:  return mckp::GgmlType::kQ8_0;
    case LmHeadQuantW3::kQ6K:   return mckp::GgmlType::kQ6_K;
    case LmHeadQuantW3::kQ4K:   return mckp::GgmlType::kQ4_K;
    case LmHeadQuantW3::kIQ4XS: return mckp::GgmlType::kIQ4_XS;
    case LmHeadQuantW3::kIQ3S:  return mckp::GgmlType::kIQ3_S;
    case LmHeadQuantW3::kQ3K:   return mckp::GgmlType::kQ3_K;
  }
  return mckp::GgmlType::kQ4_K;
}

// Host-callable single-row quantized LM-Head dot product (Q4_K, IQ4_XS, IQ3_S, Q3_K).
[[nodiscard]] inline bool dequant_lmhead_row_dot_f32_host(
    LmHeadQuantW3 q,
    const uint8_t* w_row,
    const float* x,
    int32_t K,
    float& out) noexcept {
  out = 0.0f;
  if (w_row == nullptr || x == nullptr || K <= 0 || (K & 255) != 0) return false;
  const std::size_t rb = lmhead_w3_row_bytes(q, K);
  if (rb == 0U) return false;
  return quant::vec_dot_quant_f32(
      lmhead_w3_to_ggml_type(q), w_row, rb, x, static_cast<std::size_t>(K), out);
}

// Complete host-callable quantized LM-Head fused softcap + tile-local argmax.
[[nodiscard]] inline bool lmhead_quant_fused_softcap_argmax_w3_host(
    LmHeadQuantW3 q,
    const uint8_t* w_bytes,
    const float* x_f32,
    float* part_val,
    int32_t* part_idx,
    int32_t* out_ids,
    int32_t M,
    int32_t V,
    int32_t K,
    float output_mult = 1.0f,
    float softcap = kGlimmerDefaultSoftcap,
    int32_t tile_n = kGlimmerTileN) noexcept {
  if (w_bytes == nullptr || x_f32 == nullptr || part_val == nullptr ||
      part_idx == nullptr || out_ids == nullptr ||
      M <= 0 || V <= 0 || K <= 0 || (K & 255) != 0 || tile_n <= 0) {
    return false;
  }
  const std::size_t rb = lmhead_w3_row_bytes(q, K);
  if (rb == 0U) return false;
  const int32_t num_tiles = lmhead_w3_num_tiles(V, tile_n);
  if (num_tiles <= 0) return false;

  for (int32_t m = 0; m < M; ++m) {
    const float* xm = x_f32 + static_cast<std::size_t>(m) * static_cast<std::size_t>(K);
    for (int32_t t = 0; t < num_tiles; ++t) {
      const int32_t n0 = t * tile_n;
      const int32_t n1 = std::min(n0 + tile_n, V);
      float bv = -std::numeric_limits<float>::infinity();
      int32_t bi = -1;
      for (int32_t n = n0; n < n1; ++n) {
        float dot = 0.0f;
        const uint8_t* w_row = w_bytes + static_cast<std::size_t>(n) * rb;
        if (!dequant_lmhead_row_dot_f32_host(q, w_row, xm, K, dot)) {
          return false;
        }
        const float v = apply_softcap_f32(dot * output_mult, softcap);
        if (is_better_argmax_w3(v, n, bv, bi)) {
          bv = v;
          bi = n;
        }
      }
      const std::size_t off =
          static_cast<std::size_t>(m) * static_cast<std::size_t>(num_tiles) +
          static_cast<std::size_t>(t);
      part_val[off] = bv;
      part_idx[off] = bi;
    }
  }
  lmhead_w3_final_argmax_host(part_val, part_idx, M, num_tiles, out_ids);
  return true;
}
#endif  // !STRATA_ENABLE_HIP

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
    sc = static_cast<uint8_t>(q[j] & 63U);
    m = static_cast<uint8_t>(q[j + 4] & 63U);
  } else {
    sc = static_cast<uint8_t>((q[j + 4] & 0x0FU) | ((q[j - 4] >> 6) << 4));
    m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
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
    const uint4* p = reinterpret_cast<const uint4*>(
        X + static_cast<size_t>(gm) * static_cast<size_t>(K) + static_cast<size_t>(k_off));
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

template <bool NT>
__device__ __forceinline__ uint32_t lmw3_ld_u32(const uint32_t* p) noexcept {
  if constexpr (NT) {
    return __builtin_nontemporal_load(p);
  } else {
    return *p;
  }
}

template <bool NT>
__device__ __forceinline__ uint4 lmw3_ld_u4(const uint4* p) noexcept {
  if constexpr (NT) {
    const uint64_t* q = reinterpret_cast<const uint64_t*>(p);
    const uint64_t lo = __builtin_nontemporal_load(q);
    const uint64_t hi = __builtin_nontemporal_load(q + 1);
    return make_uint4(static_cast<uint32_t>(lo), static_cast<uint32_t>(lo >> 32),
                      static_cast<uint32_t>(hi), static_cast<uint32_t>(hi >> 32));
  } else {
    return *p;
  }
}

template <bool REPACK16 = true, int BN_WAVES = 4, bool NT_WEIGHTS = false>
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
        ? (W + static_cast<size_t>(grp) * static_cast<size_t>(nb) * 2304ULL)
        : (W + static_cast<size_t>(safe_row) * static_cast<size_t>(nb) * 144ULL);

    const int k0_off = is_hi ? 16 : 0;
    const int k1_off = is_hi ? 0 : 16;
    if constexpr (REPACK16) {
      if (nb > 0) {
        const uint8_t* tile = w_base;
        uint32_t dm_u32 = lmw3_ld_u32<NT_WEIGHTS>(reinterpret_cast<const uint32_t*>(tile) + lane16);
        const uint32_t* sc_arr = reinterpret_cast<const uint32_t*>(tile + 64);
        uint32_t sc_u32[3] = {
            lmw3_ld_u32<NT_WEIGHTS>(sc_arr + lane16),
            lmw3_ld_u32<NT_WEIGHTS>(sc_arr + 16 + lane16),
            lmw3_ld_u32<NT_WEIGHTS>(sc_arr + 32 + lane16)};
        const uint4* qs_arr = reinterpret_cast<const uint4*>(tile + 256);
        uint4 q16_cur = lmw3_ld_u4<NT_WEIGHTS>(qs_arr + lane);

        for (int kb = 0; kb < nb; ++kb) {
          const int k_base = kb * 256;
          const __half2 dm = *reinterpret_cast<const __half2*>(&dm_u32);
          const float d_raw = __half2float(__low2half(dm));
          const float dmin_raw = __half2float(__high2half(dm));
          const float d = isfinite(d_raw) ? d_raw : 0.0f;
          const float dmin = isfinite(dmin_raw) ? dmin_raw : 0.0f;
          const uint8_t* sc_ptr = reinterpret_cast<const uint8_t*>(sc_u32);

          uint32_t next_dm_u32 = 0u;
          uint32_t next_sc_u32[3] = {0u, 0u, 0u};
          const uint4* next_qs_arr = nullptr;
          if (kb + 1 < nb) {
            const uint8_t* next_tile = w_base + static_cast<size_t>(kb + 1) * 2304ULL;
            next_dm_u32 = lmw3_ld_u32<NT_WEIGHTS>(reinterpret_cast<const uint32_t*>(next_tile) + lane16);
            const uint32_t* next_sc_arr = reinterpret_cast<const uint32_t*>(next_tile + 64);
            next_sc_u32[0] = lmw3_ld_u32<NT_WEIGHTS>(next_sc_arr + lane16);
            next_sc_u32[1] = lmw3_ld_u32<NT_WEIGHTS>(next_sc_arr + 16 + lane16);
            next_sc_u32[2] = lmw3_ld_u32<NT_WEIGHTS>(next_sc_arr + 32 + lane16);
            next_qs_arr = reinterpret_cast<const uint4*>(next_tile + 256);
          }

#pragma unroll
          for (int j64 = 0; j64 < 4; ++j64) {
            const uint4 q16 = q16_cur;
            if (j64 + 1 < 4) {
              q16_cur = lmw3_ld_u4<NT_WEIGHTS>(qs_arr + (j64 + 1) * 32 + lane);
            } else if (next_qs_arr != nullptr) {
              q16_cur = lmw3_ld_u4<NT_WEIGHTS>(next_qs_arr + lane);
            }

            uint8_t sc0, m0, sc1, m1;
            get_scale_min_k4(2 * j64, sc_ptr, sc0, m0);
            get_scale_min_k4(2 * j64 + 1, sc_ptr, sc1, m1);

            {
              const int k_sub = k_base + j64 * 64;
              const half16_t a0 = load_a_frag_global(X, lane16, M, K, k_sub + k0_off);
              const half16_t a1 = load_a_frag_global(X, lane16, M, K, k_sub + k1_off);
              const half16_t b_own = dequant_q4k_16_u4(
                  q16, d * static_cast<float>(sc0), dmin * static_cast<float>(m0), 0);
              const half16_t b_oth = shfl_xor16_half16(b_own);
              acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b_own, acc);
              acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b_oth, acc);
            }
            {
              const int k_sub = k_base + j64 * 64 + 32;
              const half16_t a0 = load_a_frag_global(X, lane16, M, K, k_sub + k0_off);
              const half16_t a1 = load_a_frag_global(X, lane16, M, K, k_sub + k1_off);
              const half16_t b_own = dequant_q4k_16_u4(
                  q16, d * static_cast<float>(sc1), dmin * static_cast<float>(m1), 1);
              const half16_t b_oth = shfl_xor16_half16(b_own);
              acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b_own, acc);
              acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b_oth, acc);
            }
          }

          if (kb + 1 < nb) {
            dm_u32 = next_dm_u32;
            sc_u32[0] = next_sc_u32[0];
            sc_u32[1] = next_sc_u32[1];
            sc_u32[2] = next_sc_u32[2];
            qs_arr = next_qs_arr;
          }
        }
      }
    } else {
      for (int kb = 0; kb < nb; ++kb) {
        const int k_base = kb * 256;
        const uint8_t* blk = w_base + static_cast<size_t>(kb) * 144ULL;
        const __half2 dm = *reinterpret_cast<const __half2*>(blk);
        const float d_raw = __half2float(__low2half(dm));
        const float dmin_raw = __half2float(__high2half(dm));
        const float d = isfinite(d_raw) ? d_raw : 0.0f;
        const float dmin = isfinite(dmin_raw) ? dmin_raw : 0.0f;
        const uint8_t* sc_ptr = blk + 4;
        const uint8_t* qs = blk + 16;

#pragma unroll
        for (int j64 = 0; j64 < 4; ++j64) {
          uint8_t sc0, m0, sc1, m1;
          get_scale_min_k4(2 * j64, sc_ptr, sc0, m0);
          get_scale_min_k4(2 * j64 + 1, sc_ptr, sc1, m1);
          const uint8_t* q32 = qs + j64 * 32;
          {
            const int k_sub = k_base + j64 * 64;
            const half16_t a0 = load_a_frag_global(X, lane16, M, K, k_sub + k0_off);
            const half16_t a1 = load_a_frag_global(X, lane16, M, K, k_sub + k1_off);
            const half16_t b_own = dequant_q4k_16(
                q32 + is_hi * 16, d * static_cast<float>(sc0), dmin * static_cast<float>(m0), 0);
            const half16_t b_oth = shfl_xor16_half16(b_own);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b_own, acc);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b_oth, acc);
          }
          {
            const int k_sub = k_base + j64 * 64 + 32;
            const half16_t a0 = load_a_frag_global(X, lane16, M, K, k_sub + k0_off);
            const half16_t a1 = load_a_frag_global(X, lane16, M, K, k_sub + k1_off);
            const half16_t b_own = dequant_q4k_16(
                q32 + is_hi * 16, d * static_cast<float>(sc1), dmin * static_cast<float>(m1), 1);
            const half16_t b_oth = shfl_xor16_half16(b_own);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b_own, acc);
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

  if (tid < M && tid < 16) {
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
    const size_t out_off =
        static_cast<size_t>(tid) * static_cast<size_t>(num_tiles) + static_cast<size_t>(tile_x);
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
  const float* rv = part_val + static_cast<size_t>(m) * static_cast<size_t>(num_tiles);
  const int32_t* ri = part_idx + static_cast<size_t>(m) * static_cast<size_t>(num_tiles);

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

  for (int stride = 128; stride >= 32; stride >>= 1) {
    if (tid < stride) {
      if (is_better_argmax_w3(s_v[tid + stride], s_i[tid + stride], s_v[tid], s_i[tid])) {
        s_v[tid] = s_v[tid + stride];
        s_i[tid] = s_i[tid + stride];
      }
    }
    __syncthreads();
  }
  if (tid < 32) {
    float wv = s_v[tid];
    int32_t wi = s_i[tid];
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
      const float ov = __shfl_xor(wv, off, 32);
      const int32_t oi = __shfl_xor(wi, off, 32);
      if (is_better_argmax_w3(ov, oi, wv, wi)) {
        wv = ov;
        wi = oi;
      }
    }
    if (tid == 0) {
      out_ids[m] = (wi >= 0) ? wi : 0;
    }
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
    int bn_waves = 4,
    bool nt_weights = false) {
  if (M <= 0 || M > 16 || V <= 0 || K < 256 || (K & 255) != 0 || d_w_q4k == nullptr || d_x_f16 == nullptr || d_part_val == nullptr || d_part_idx == nullptr || d_out_ids == nullptr) {
    return;
  }
  const int tile_n = (bn_waves == 2) ? 32 : 64;
  const int num_tiles = (V + tile_n - 1) / tile_n;
  if (bn_waves == 2) {
    if (repacked16) {
      if (nt_weights) {
        lmhead_q4k_fused_softcap_argmax_tile_w3_kernel<true, 2, true>
            <<<num_tiles, 64, 0, stream>>>(
                d_w_q4k, d_x_f16, d_part_val, d_part_idx, M, V, K, num_tiles, output_mult, softcap);
      } else {
        lmhead_q4k_fused_softcap_argmax_tile_w3_kernel<true, 2, false>
            <<<num_tiles, 64, 0, stream>>>(
                d_w_q4k, d_x_f16, d_part_val, d_part_idx, M, V, K, num_tiles, output_mult, softcap);
      }
    } else {
      lmhead_q4k_fused_softcap_argmax_tile_w3_kernel<false, 2, false>
          <<<num_tiles, 64, 0, stream>>>(
              d_w_q4k, d_x_f16, d_part_val, d_part_idx, M, V, K, num_tiles, output_mult, softcap);
    }
  } else {
    if (repacked16) {
      if (nt_weights) {
        lmhead_q4k_fused_softcap_argmax_tile_w3_kernel<true, 4, true>
            <<<num_tiles, 128, 0, stream>>>(
                d_w_q4k, d_x_f16, d_part_val, d_part_idx, M, V, K, num_tiles, output_mult, softcap);
      } else {
        lmhead_q4k_fused_softcap_argmax_tile_w3_kernel<true, 4, false>
            <<<num_tiles, 128, 0, stream>>>(
                d_w_q4k, d_x_f16, d_part_val, d_part_idx, M, V, K, num_tiles, output_mult, softcap);
      }
    } else {
      lmhead_q4k_fused_softcap_argmax_tile_w3_kernel<false, 4, false>
          <<<num_tiles, 128, 0, stream>>>(
              d_w_q4k, d_x_f16, d_part_val, d_part_idx, M, V, K, num_tiles, output_mult, softcap);
    }
  }
  lmhead_q4k_fused_softcap_argmax_final_w3_kernel<<<M, 256, 0, stream>>>(
      d_part_val, d_part_idx, num_tiles, d_out_ids);
}

// --- Wave s11p58: Wave32 Quantized LM-Head Fused Softcap + Tile-Local Argmax ---
// Supports Q4_K (144 B), IQ4_XS (136 B), IQ3_S (110 B), Q3_K (110 B) at K % 256 == 0.
__device__ __forceinline__ float lmw3_wave32_sum(float v) noexcept {
  v += __shfl_xor(v, 16, 32);
  v += __shfl_xor(v, 8, 32);
  v += __shfl_xor(v, 4, 32);
  v += __shfl_xor(v, 2, 32);
  v += __shfl_xor(v, 1, 32);
  return v;
}

template <LmHeadQuantW3 Q>
__device__ __forceinline__ float lmw3_dequant_block_dot(
    const uint8_t* blk, const float* xb) noexcept {
  float bsum = 0.0f;
  if constexpr (Q == LmHeadQuantW3::kQ4K) {
    const float d = lmw3_fp16_to_f32_safe(lmw3_read_le_u16(blk));
    const float dmin = lmw3_fp16_to_f32_safe(lmw3_read_le_u16(blk + 2));
    const uint8_t* sc = blk + 4;
    const uint8_t* qs = blk + 16;
    for (int j64 = 0; j64 < 4; ++j64) {
      uint8_t s0 = 0U, m0 = 0U, s1 = 0U, m1 = 0U;
      lmw3_get_scale_min_k4_safe(2 * j64, sc, s0, m0);
      lmw3_get_scale_min_k4_safe(2 * j64 + 1, sc, s1, m1);
      const float d0 = d * static_cast<float>(s0);
      const float dm0 = dmin * static_cast<float>(m0);
      const float d1 = d * static_cast<float>(s1);
      const float dm1 = dmin * static_cast<float>(m1);
      const uint8_t* q32 = qs + j64 * 32;
      float sum_qx0 = 0.0f, sum_x0 = 0.0f;
      float sum_qx1 = 0.0f, sum_x1 = 0.0f;
#pragma unroll
      for (int l = 0; l < 32; ++l) {
        const uint8_t qb = q32[l];
        const float x0 = xb[j64 * 64 + l];
        const float x1 = xb[j64 * 64 + 32 + l];
        sum_qx0 += static_cast<float>(qb & 0x0FU) * x0;
        sum_x0  += x0;
        sum_qx1 += static_cast<float>(qb >> 4U) * x1;
        sum_x1  += x1;
      }
      bsum += (d0 * sum_qx0 - dm0 * sum_x0) + (d1 * sum_qx1 - dm1 * sum_x1);
    }
  } else if constexpr (Q == LmHeadQuantW3::kQ8_0) {
    // Wave s11p65: 8 x Q8_0 sub-blocks (34 B each = 272 B / 256 elems)
    for (int sb = 0; sb < 8; ++sb) {
      const uint8_t* p = blk + sb * 34;
      const float d = lmw3_fp16_to_f32_safe(lmw3_read_le_u16(p));
      const int8_t* qs = reinterpret_cast<const int8_t*>(p + 2);
      const float* xs = xb + sb * 32;
      float s = 0.0f;
#pragma unroll
      for (int l = 0; l < 32; ++l) {
        s += static_cast<float>(qs[l]) * xs[l];
      }
      bsum += d * s;
    }
  } else if constexpr (Q == LmHeadQuantW3::kQ6K) {
    // Wave s11p65: Q6_K super-block (210 B / 256 elems: ql[128], qh[64], sc[16], d[2])
    const uint8_t* ql = blk;
    const uint8_t* qh = blk + 128;
    const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
    const float d = lmw3_fp16_to_f32_safe(lmw3_read_le_u16(blk + 208));
    for (int n128 = 0; n128 < 256; n128 += 128, ql += 64, qh += 32, sc += 8) {
      for (int l = 0; l < 32; ++l) {
        const int is = l >> 4;
        const int q1 = static_cast<int>((ql[l] & 0x0FU) | (((qh[l] >> 0U) & 3U) << 4U)) - 32;
        const int q2 = static_cast<int>((ql[l + 32] & 0x0FU) | (((qh[l] >> 2U) & 3U) << 4U)) - 32;
        const int q3 = static_cast<int>((ql[l] >> 4U) | (((qh[l] >> 4U) & 3U) << 4U)) - 32;
        const int q4 = static_cast<int>((ql[l + 32] >> 4U) | (((qh[l] >> 6U) & 3U) << 4U)) - 32;
        bsum += d * (static_cast<float>(sc[is + 0]) * static_cast<float>(q1) * xb[n128 + l] +
                     static_cast<float>(sc[is + 2]) * static_cast<float>(q2) * xb[n128 + l + 32] +
                     static_cast<float>(sc[is + 4]) * static_cast<float>(q3) * xb[n128 + l + 64] +
                     static_cast<float>(sc[is + 6]) * static_cast<float>(q4) * xb[n128 + l + 96]);
      }
    }
  } else if constexpr (Q == LmHeadQuantW3::kQ3K) {
    const uint8_t* hmask = blk;
    const uint8_t* qs = blk + 32;
    const uint8_t* sc_raw = blk + 96;
    const float d_all = lmw3_fp16_to_f32_safe(lmw3_read_le_u16(blk + 108));
    uint32_t aux0 = static_cast<uint32_t>(sc_raw[0]) | (static_cast<uint32_t>(sc_raw[1]) << 8U) |
                    (static_cast<uint32_t>(sc_raw[2]) << 16U) | (static_cast<uint32_t>(sc_raw[3]) << 24U);
    uint32_t aux1 = static_cast<uint32_t>(sc_raw[4]) | (static_cast<uint32_t>(sc_raw[5]) << 8U) |
                    (static_cast<uint32_t>(sc_raw[6]) << 16U) | (static_cast<uint32_t>(sc_raw[7]) << 24U);
    uint32_t aux2 = static_cast<uint32_t>(sc_raw[8]) | (static_cast<uint32_t>(sc_raw[9]) << 8U) |
                    (static_cast<uint32_t>(sc_raw[10]) << 16U) | (static_cast<uint32_t>(sc_raw[11]) << 24U);
    const uint32_t kmask1 = 0x03030303U;
    const uint32_t kmask2 = 0x0f0f0f0fU;
    uint32_t sc_u32[4];
    sc_u32[0] = (aux0 & kmask2) | (((aux2 >> 0U) & kmask1) << 4U);
    sc_u32[1] = (aux1 & kmask2) | (((aux2 >> 2U) & kmask1) << 4U);
    sc_u32[2] = ((aux0 >> 4U) & kmask2) | (((aux2 >> 4U) & kmask1) << 4U);
    sc_u32[3] = ((aux1 >> 4U) & kmask2) | (((aux2 >> 6U) & kmask1) << 4U);
    const uint8_t* scales = reinterpret_cast<const uint8_t*>(sc_u32);
    int is = 0;
    uint8_t m = 1U;
    const uint8_t* q = qs;
    for (int n128 = 0; n128 < 256; n128 += 128, q += 32) {
      int shift = 0;
      for (int j = 0; j < 4; ++j, shift += 2) {
        const float dl0 = d_all * static_cast<float>(static_cast<int>(scales[is++]) - 32);
        for (int l = 0; l < 16; ++l) {
          const int qv = static_cast<int>((q[l] >> shift) & 3U) - ((hmask[l] & m) ? 0 : 4);
          bsum += dl0 * static_cast<float>(qv) * xb[n128 + j * 32 + l];
        }
        const float dl1 = d_all * static_cast<float>(static_cast<int>(scales[is++]) - 32);
        for (int l = 0; l < 16; ++l) {
          const int qv = static_cast<int>((q[l + 16] >> shift) & 3U) - ((hmask[l + 16] & m) ? 0 : 4);
          bsum += dl1 * static_cast<float>(qv) * xb[n128 + j * 32 + 16 + l];
        }
        m <<= 1U;
      }
    }
#ifdef GGML_COMMON_IMPL_HIP
  } else if constexpr (Q == LmHeadQuantW3::kIQ4XS) {
    const float d = lmw3_fp16_to_f32_safe(lmw3_read_le_u16(blk));
    const uint16_t scales_h = lmw3_read_le_u16(blk + 2);
    const uint8_t* scales_l = blk + 4;
    const uint8_t* qs = blk + 8;
    for (int ib = 0; ib < 8; ++ib) {
      const int ls = ((scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0F) |
                     (((scales_h >> (2 * ib)) & 3) << 4);
      const float dl = d * static_cast<float>(ls - 32);
      const uint8_t* q = qs + ib * 16;
      const float* xl = xb + ib * 32;
      float gsum = 0.0f;
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        gsum += static_cast<float>(kvalues_iq4nl[q[j] & 0x0FU]) * xl[j];
        gsum += static_cast<float>(kvalues_iq4nl[q[j] >> 4U]) * xl[j + 16];
      }
      bsum += dl * gsum;
    }
  } else if constexpr (Q == LmHeadQuantW3::kIQ3S) {
    const float d = lmw3_fp16_to_f32_safe(lmw3_read_le_u16(blk));
    const uint8_t* qs = blk + 2;
    const uint8_t* qh = blk + 66;
    const uint8_t* signs = blk + 74;
    const uint8_t* scales = blk + 106;
    for (int ib32 = 0; ib32 < 8; ++ib32) {
      const uint8_t sc_b = scales[ib32 >> 1];
      const int sc_n = (ib32 & 1) ? (sc_b >> 4U) : (sc_b & 0x0FU);
      const float db = d * static_cast<float>(1 + 2 * sc_n);
      const uint8_t qh_b = qh[ib32];
      for (int l = 0; l < 4; ++l) {
        const uint32_t idx0 = static_cast<uint32_t>(qs[ib32 * 8 + 2 * l + 0]) |
                              ((static_cast<uint32_t>((qh_b >> (2 * l + 0)) & 1U)) << 8U);
        const uint32_t idx1 = static_cast<uint32_t>(qs[ib32 * 8 + 2 * l + 1]) |
                              ((static_cast<uint32_t>((qh_b >> (2 * l + 1)) & 1U)) << 8U);
        const uint32_t g0 = iq3s_grid[idx0 & 511U];
        const uint32_t g1 = iq3s_grid[idx1 & 511U];
        const uint8_t sg = signs[ib32 * 4 + l];
        const float* xl = xb + ib32 * 32 + l * 8;
        float gsum = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float m0 = static_cast<float>((g0 >> (8 * j)) & 0xFFU);
          const float m1 = static_cast<float>((g1 >> (8 * j)) & 0xFFU);
          gsum += (((sg & (1U << j)) != 0U) ? -m0 : m0) * xl[j];
          gsum += (((sg & (1U << (j + 4))) != 0U) ? -m1 : m1) * xl[j + 4];
        }
        bsum += db * gsum;
      }
    }
#endif
  }
  return bsum;
}

template <LmHeadQuantW3 Q>
__global__ void __launch_bounds__(128)
lmhead_quant_fused_softcap_argmax_tile_w3_kernel(
    const uint8_t* __restrict__ W,
    const float* __restrict__ X_f32,
    float* __restrict__ part_val,
    int32_t* __restrict__ part_idx,
    int32_t M, int32_t V, int32_t K,
    int32_t num_tiles,
    float output_mult,
    float softcap) {
  const int32_t wave = static_cast<int32_t>(threadIdx.x >> 5);
  const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
  const int32_t tile_x = static_cast<int32_t>(blockIdx.x);
  const int32_t m = static_cast<int32_t>(blockIdx.y);
  if (m >= M || tile_x >= num_tiles) return;

  const int32_t nb = K >> 8;
  const std::size_t bb = lmhead_w3_block_bytes(Q);
  const std::size_t row_stride = static_cast<std::size_t>(nb) * bb;
  const float* xm = X_f32 + static_cast<std::size_t>(m) * static_cast<std::size_t>(K);

  float best_v = -INFINITY;
  int32_t best_i = -1;

  // 4 Wave32 per block cover 64 vocab rows (16 rows per wave).
  for (int32_t r = 0; r < kGlimmerWaveRows; ++r) {
    const int32_t n_row = tile_x * kGlimmerTileN + wave * kGlimmerWaveRows + r;
    if (n_row >= V) break;
    const uint8_t* w_row = W + static_cast<std::size_t>(n_row) * row_stride;
    float acc = 0.0f;
    for (int32_t b = lane; b < nb; b += 32) {
      acc += lmw3_dequant_block_dot<Q>(
          w_row + static_cast<std::size_t>(b) * bb,
          xm + static_cast<std::size_t>(b) * 256U);
    }
    acc = lmw3_wave32_sum(acc);
    if (lane == 0) {
      const float cand_v = apply_softcap_f32(acc * output_mult, softcap);
      if (is_better_argmax_w3(cand_v, n_row, best_v, best_i)) {
        best_v = cand_v;
        best_i = n_row;
      }
    }
  }

  __shared__ float s_wv[4];
  __shared__ int32_t s_wi[4];
  if (lane == 0) {
    s_wv[wave] = best_v;
    s_wi[wave] = best_i;
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    float bv = s_wv[0];
    int32_t bi = s_wi[0];
#pragma unroll
    for (int w = 1; w < 4; ++w) {
      if (is_better_argmax_w3(s_wv[w], s_wi[w], bv, bi)) {
        bv = s_wv[w];
        bi = s_wi[w];
      }
    }
    const std::size_t off =
        static_cast<std::size_t>(m) * static_cast<std::size_t>(num_tiles) +
        static_cast<std::size_t>(tile_x);
    part_val[off] = bv;
    part_idx[off] = bi;
  }
}

inline bool launch_lmhead_quant_fused_softcap_argmax_w3(
    LmHeadQuantW3 q,
    const uint8_t* d_w_bytes,
    const float* d_x_f32,
    float* d_part_val,
    int32_t* d_part_idx,
    int32_t* d_out_ids,
    int32_t M, int32_t V, int32_t K,
    float output_mult,
    float softcap,
    hipStream_t stream) noexcept {
  if (M <= 0 || M > kGlimmerVerifyM || V <= 0 || K < 256 || (K & 255) != 0 ||
      d_w_bytes == nullptr || d_x_f32 == nullptr || d_part_val == nullptr ||
      d_part_idx == nullptr || d_out_ids == nullptr) {
    return false;
  }
  const int32_t num_tiles = lmhead_w3_num_tiles(V, kGlimmerTileN);
  const dim3 grid(static_cast<unsigned int>(num_tiles), static_cast<unsigned int>(M));
  const dim3 block(128);
  switch (q) {
    case LmHeadQuantW3::kQ8_0:
      lmhead_quant_fused_softcap_argmax_tile_w3_kernel<LmHeadQuantW3::kQ8_0>
          <<<grid, block, 0, stream>>>(
              d_w_bytes, d_x_f32, d_part_val, d_part_idx, M, V, K, num_tiles, output_mult, softcap);
      break;
    case LmHeadQuantW3::kQ6K:
      lmhead_quant_fused_softcap_argmax_tile_w3_kernel<LmHeadQuantW3::kQ6K>
          <<<grid, block, 0, stream>>>(
              d_w_bytes, d_x_f32, d_part_val, d_part_idx, M, V, K, num_tiles, output_mult, softcap);
      break;
    case LmHeadQuantW3::kQ4K:
      lmhead_quant_fused_softcap_argmax_tile_w3_kernel<LmHeadQuantW3::kQ4K>
          <<<grid, block, 0, stream>>>(
              d_w_bytes, d_x_f32, d_part_val, d_part_idx, M, V, K, num_tiles, output_mult, softcap);
      break;
    case LmHeadQuantW3::kQ3K:
      lmhead_quant_fused_softcap_argmax_tile_w3_kernel<LmHeadQuantW3::kQ3K>
          <<<grid, block, 0, stream>>>(
              d_w_bytes, d_x_f32, d_part_val, d_part_idx, M, V, K, num_tiles, output_mult, softcap);
      break;
#ifdef GGML_COMMON_IMPL_HIP
    case LmHeadQuantW3::kIQ4XS:
      lmhead_quant_fused_softcap_argmax_tile_w3_kernel<LmHeadQuantW3::kIQ4XS>
          <<<grid, block, 0, stream>>>(
              d_w_bytes, d_x_f32, d_part_val, d_part_idx, M, V, K, num_tiles, output_mult, softcap);
      break;
    case LmHeadQuantW3::kIQ3S:
      lmhead_quant_fused_softcap_argmax_tile_w3_kernel<LmHeadQuantW3::kIQ3S>
          <<<grid, block, 0, stream>>>(
              d_w_bytes, d_x_f32, d_part_val, d_part_idx, M, V, K, num_tiles, output_mult, softcap);
      break;
#endif
    default:
      return false;
  }
  lmhead_q4k_fused_softcap_argmax_final_w3_kernel<<<M, 256, 0, stream>>>(
      d_part_val, d_part_idx, num_tiles, d_out_ids);
  return true;
}
#endif  // STRATA_ENABLE_HIP

}  // namespace strata::glimmer::df2_hip::lmhead_w3
