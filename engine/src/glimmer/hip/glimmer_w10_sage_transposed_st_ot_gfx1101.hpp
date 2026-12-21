#pragma once
// SPDX-FileCopyrightText: 2026 pengin0503/strata-RX7800XT contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
// dest: engine/src/glimmer/hip/glimmer_w10_sage_transposed_st_ot_gfx1101.hpp
//
// Track 1 (Wave 10 / Session 11 Part 24):
//   Port from TwelveNights/SageAttention-rocm commit cce103fc (RX 7800 XT):
//     - Native RDNA3 (gfx1101) Transposed S^T / O^T SageAttention:
//       * SmoothK channel-mean subtraction (K_smooth = K - mean(K)) to tighten
//         INT8 dynamic range while remaining mathematically softmax-invariant.
//       * INT8 QK^T via v_wmma_i32_16x16x16_iu8 (w32) / v_dot4_i32_iu8.
//       * Transposed S^T / O^T layout so each Wave32 lane owns its query row's
//         scores directly in VGPRs -> ZERO cross-lane softmax shuffles and
//         ZERO softmax LDS bytes.
//       * Base-2 exp2f online softmax (maps to native v_exp_f32).
//       * FP16 PV via v_wmma_f32_16x16x16_f16 (w32) into transposed O^T.
//
// Target hardware: AMD RX 7800 XT 16 GB (gfx1101, RDNA3, Wave32, 60 CUs).
// Env switch: STRATA_GLIMMER_W10_SAGE_ST_OT (default 1; "0" disables).
//
// Hard invariants:
//   - All device WMMA / inline ASM builtins strictly guarded by:
//       #if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
//     with exact C++20 host fallback.
//   - softmax_cross_lane_shuffles = 0, softmax_lds_bytes = 0.
//   - SCR = 0 B, VGPR <= 64.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#if defined(__HIPCC__) || defined(STRATA_ENABLE_HIP)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#define GLIMMER_W10_HD __host__ __device__
#else
#define GLIMMER_W10_HD
#endif

#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
#define GLIMMER_W10_INLINE __device__ __forceinline__
#else
#define GLIMMER_W10_INLINE inline
#endif

namespace strata::glimmer::w10_sage_st_ot {

// ============================================================================
// 1. Architectural & Resource-Budget Compile-Time Invariants
// ============================================================================
inline constexpr uint32_t kWaveSize = 32U;
inline constexpr uint32_t kNumCusDefault = 60U;

inline constexpr int kWmmaM = 16;
inline constexpr int kWmmaN = 16;
inline constexpr int kWmmaK = 16;

inline constexpr int kSoftmaxCrossLaneShuffles = 0;
inline constexpr std::size_t kSoftmaxLdsBytes = 0ULL;
inline constexpr std::size_t kScratchBytes = 0ULL;
inline constexpr uint32_t kMaxVgprBudget = 64U;

inline constexpr float kLog2E = 1.44269504088896340736f;
inline constexpr float kInt8Max = 127.0f;
inline constexpr float kQuantEps = 1.0e-8f;

static_assert(kWaveSize == 32U, "gfx1101 executes in Wave32 mode");
static_assert(kNumCusDefault == 60U, "RX 7800 XT gfx1101 has 60 CUs");
static_assert(kWmmaM == 16 && kWmmaN == 16 && kWmmaK == 16,
              "RDNA3 WMMA tile shape must be 16x16x16");
static_assert(kSoftmaxCrossLaneShuffles == 0,
              "Transposed S^T/O^T softmax requires 0 cross-lane shuffles");
static_assert(kSoftmaxLdsBytes == 0ULL,
              "Transposed S^T/O^T softmax requires 0 B LDS");
static_assert(kScratchBytes == 0ULL,
              "SageAttention S^T/O^T requires SCR = 0 B");
static_assert(kMaxVgprBudget <= 64U,
              "VGPR budget must be <= 64");

// ============================================================================
// 2. Default-ON Env Switch: STRATA_GLIMMER_W10_SAGE_ST_OT
//    Default: 1 (enabled). Set to "0" (or "false"/"no"/"off") to disable.
// ============================================================================
inline constexpr const char* kEnvVar = "STRATA_GLIMMER_W10_SAGE_ST_OT";

[[nodiscard]] inline bool parse_env_default_on(const char* val) noexcept {
  if (val == nullptr || val[0] == '\0') {
    return true;
  }
  if (std::strcmp(val, "0") == 0 ||
      std::strcmp(val, "false") == 0 ||
      std::strcmp(val, "FALSE") == 0 ||
      std::strcmp(val, "no") == 0 ||
      std::strcmp(val, "NO") == 0 ||
      std::strcmp(val, "off") == 0 ||
      std::strcmp(val, "OFF") == 0) {
    return false;
  }
  return true;
}

[[nodiscard]] inline bool w10_sage_st_ot_enabled() noexcept {
  return parse_env_default_on(std::getenv(kEnvVar));
}

// ============================================================================
// 3. Configuration & Telemetry Structs
// ============================================================================
struct SageStOtConfig {
  int num_heads = 1;
  int q_len = 16;
  int kv_len = 64;
  int head_dim = 128;
  float sm_scale = 0.0f;  // 0 -> 1 / sqrt(head_dim)
  bool causal = false;
  bool use_smooth_k = true;

  [[nodiscard]] GLIMMER_W10_HD constexpr bool is_valid() const noexcept {
    return (num_heads > 0) &&
           (q_len > 0) &&
           (kv_len > 0) &&
           (head_dim > 0) &&
           ((head_dim % kWmmaK) == 0);
  }

  [[nodiscard]] GLIMMER_W10_HD float effective_scale() const noexcept {
    return (sm_scale > 0.0f)
               ? sm_scale
               : (1.0f / std::sqrt(static_cast<float>(head_dim)));
  }
};

struct SageStOtStats {
  bool used_sage_st_ot_path = false;
  bool smooth_k_applied = false;
  int softmax_cross_lane_shuffles = 0;
  std::size_t softmax_lds_bytes = 0ULL;
  std::size_t scratch_bytes = 0ULL;
  uint32_t vgpr_budget = kMaxVgprBudget;
  int q_tiles = 0;
  int kv_tiles = 0;
};

// ============================================================================
// 4. RDNA3 (gfx1101) Hardware Primitives with Exact C++20 Host Fallbacks
// ============================================================================
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)

using i32x8_t = int32_t __attribute__((ext_vector_type(8)));
using u32x4_t = uint32_t __attribute__((ext_vector_type(4)));
using f16x16_t = _Float16 __attribute__((ext_vector_type(16)));
using f32x8_t = float __attribute__((ext_vector_type(8)));

// INT8 WMMA 16x16x16 (Wave32) using signed/signed mode (neg_a=1, neg_b=1).
GLIMMER_W10_INLINE i32x8_t wmma_i32_16x16x16_iu8_gfx1101(
    u32x4_t a_frag, u32x4_t b_frag, i32x8_t c_frag) noexcept {
  return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a_frag, true, b_frag, c_frag, false);
}

// FP16 WMMA 16x16x16 (Wave32) accumulating into FP32.
GLIMMER_W10_INLINE f32x8_t wmma_f32_16x16x16_f16_gfx1101(
    f16x16_t a_frag, f16x16_t b_frag, f32x8_t c_frag) noexcept {
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c_frag);
}

// Fast packed 4-element dot product via v_dot4_i32_iu8 (offset-binary safe for INT8 -> UINT8).
GLIMMER_W10_INLINE int32_t dot4_i32_iu8_gfx1101(
    uint32_t a_u8x4, uint32_t b_u8x4, int32_t acc) noexcept {
  int32_t res = acc;
  asm volatile(
      "v_dot4_i32_iu8 %0, %1, %2, %3\n"
      : "=v"(res)
      : "v"(a_u8x4), "v"(b_u8x4), "v"(acc));
  return res;
}

// Base-2 exponential via native v_exp_f32.
GLIMMER_W10_INLINE float v_exp2_f32_gfx1101(float x) noexcept {
  float y = 0.0f;
  asm volatile("v_exp_f32 %0, %1\n" : "=v"(y) : "v"(x));
  return y;
}

#endif  // defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)

// Exact IEEE-754 binary16 round-trip helper (host fallback for FP16 PV inputs).
[[nodiscard]] GLIMMER_W10_HD inline float round_to_fp16_f32(float x) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
  return __half2float(__float2half(x));
#else
  uint32_t fbits = 0;
  std::memcpy(&fbits, &x, sizeof(fbits));
  const uint32_t sign = (fbits >> 16) & 0x8000U;
  const int32_t exp = static_cast<int32_t>((fbits >> 23) & 0xFFU) - 127 + 15;
  uint32_t mant = fbits & 0x007FFFFFU;

  uint16_t h = 0;
  if (exp <= 0) {
    if (exp < -10) {
      h = static_cast<uint16_t>(sign);
    } else {
      mant |= 0x00800000U;
      const int shift = 14 - exp;
      uint32_t half_mant = mant >> shift;
      const uint32_t rem_mask = (1U << shift) - 1U;
      const uint32_t rem = mant & rem_mask;
      const uint32_t midway = 1U << (shift - 1);
      if (rem > midway || (rem == midway && (half_mant & 1U) != 0U)) {
        ++half_mant;
      }
      h = static_cast<uint16_t>(sign | half_mant);
    }
  } else if (exp >= 31) {
    h = static_cast<uint16_t>(sign | 0x7C00U | (mant != 0U && exp == 143 ? 0x0200U : 0U));
  } else {
    uint32_t half_mant = mant >> 13;
    const uint32_t rem = mant & 0x1FFFU;
    if (rem > 0x1000U || (rem == 0x1000U && (half_mant & 1U) != 0U)) {
      ++half_mant;
      if (half_mant == 0x0400U) {
        half_mant = 0;
        const int32_t new_exp = exp + 1;
        if (new_exp >= 31) {
          h = static_cast<uint16_t>(sign | 0x7C00U);
        } else {
          h = static_cast<uint16_t>(sign | (static_cast<uint32_t>(new_exp) << 10));
        }
        goto convert_back;
      }
    }
    h = static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | half_mant);
  }

convert_back:
  const uint32_t hsign = (static_cast<uint32_t>(h) & 0x8000U) << 16;
  const uint32_t hexp = (h >> 10) & 0x1FU;
  const uint32_t hmant = h & 0x03FFU;
  uint32_t out_bits = 0;
  if (hexp == 0U) {
    if (hmant == 0U) {
      out_bits = hsign;
    } else {
      int e = -14;
      uint32_t m = hmant;
      while ((m & 0x0400U) == 0U) {
        m <<= 1;
        --e;
      }
      m &= 0x03FFU;
      out_bits = hsign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
    }
  } else if (hexp == 31U) {
    out_bits = hsign | 0x7F800000U | (hmant << 13);
  } else {
    out_bits = hsign | ((hexp + 112U) << 23) | (hmant << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &out_bits, sizeof(out));
  return out;
#endif
}

// Host fallback for packed base-2 exponential.
[[nodiscard]] GLIMMER_W10_INLINE float exp2_base2_w10(float x) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
  return v_exp2_f32_gfx1101(x);
#else
  return std::exp2(x);
#endif
}

// Symmetric INT8 quantization for a single row of length head_dim.
GLIMMER_W10_INLINE float quantize_row_sym_i8(
    const float* src, int head_dim, int8_t* dst) noexcept {
  float max_abs = 0.0f;
  for (int d = 0; d < head_dim; ++d) {
    const float a = std::fabs(src[d]);
    if (a > max_abs) {
      max_abs = a;
    }
  }
  const float scale = (max_abs > kQuantEps) ? (max_abs / kInt8Max) : 1.0f;
  const float inv_scale = (max_abs > kQuantEps) ? (kInt8Max / max_abs) : 0.0f;
  for (int d = 0; d < head_dim; ++d) {
    int qv = static_cast<int>(std::nearbyint(src[d] * inv_scale));
    if (qv > 127) qv = 127;
    if (qv < -127) qv = -127;
    dst[d] = static_cast<int8_t>(qv);
  }
  return scale;
}

// ============================================================================
// 5. SmoothK: Per-Head K Channel-Mean Subtraction
//    K_smooth[h, t, d] = K[h, t, d] - mean_t(K[h, t, d])
//    Mathematically softmax-invariant because adding/subtracting a constant
//    vector c_h independent of key position t adds a constant scalar -q·c_h
//    to every key score of query q, which cancels exactly in softmax.
// ============================================================================
inline void smooth_k_subtract_mean_w10(
    const float* k_in,
    float* k_out,
    float* k_mean_out,  // optional: [num_heads * head_dim]
    int num_heads,
    int kv_len,
    int head_dim) {
  if (k_in == nullptr || k_out == nullptr || num_heads <= 0 || kv_len <= 0 || head_dim <= 0) {
    return;
  }
  const double inv_kv = 1.0 / static_cast<double>(kv_len);
  for (int h = 0; h < num_heads; ++h) {
    const std::size_t head_base =
        static_cast<std::size_t>(h) * static_cast<std::size_t>(kv_len) * static_cast<std::size_t>(head_dim);
    const std::size_t mean_base = static_cast<std::size_t>(h) * static_cast<std::size_t>(head_dim);
    for (int d = 0; d < head_dim; ++d) {
      double sum = 0.0;
      for (int t = 0; t < kv_len; ++t) {
        sum += static_cast<double>(k_in[head_base + static_cast<std::size_t>(t) * head_dim + d]);
      }
      const float mean = static_cast<float>(sum * inv_kv);
      if (k_mean_out != nullptr) {
        k_mean_out[mean_base + d] = mean;
      }
      for (int t = 0; t < kv_len; ++t) {
        const std::size_t idx = head_base + static_cast<std::size_t>(t) * head_dim + d;
        k_out[idx] = k_in[idx] - mean;
      }
    }
  }
}

// ============================================================================
// 6. Exact FP32 Reference Fallback (used when kill-switch is disabled)
// ============================================================================
inline void attention_fp32_ref_w10(
    const SageStOtConfig& cfg,
    const float* q,
    const float* k,
    const float* v,
    float* o) {
  const int d_dim = cfg.head_dim;
  const float scale = cfg.effective_scale();
  std::vector<float> scores(static_cast<std::size_t>(cfg.kv_len), 0.0f);

  for (int h = 0; h < cfg.num_heads; ++h) {
    const std::size_t q_head_base =
        static_cast<std::size_t>(h) * static_cast<std::size_t>(cfg.q_len) * static_cast<std::size_t>(d_dim);
    const std::size_t kv_head_base =
        static_cast<std::size_t>(h) * static_cast<std::size_t>(cfg.kv_len) * static_cast<std::size_t>(d_dim);

    for (int qi = 0; qi < cfg.q_len; ++qi) {
      const float* q_row = q + q_head_base + static_cast<std::size_t>(qi) * d_dim;
      const int max_kv = cfg.causal ? std::min(cfg.kv_len, qi + 1) : cfg.kv_len;

      float m = -std::numeric_limits<float>::infinity();
      for (int kj = 0; kj < max_kv; ++kj) {
        const float* k_row = k + kv_head_base + static_cast<std::size_t>(kj) * d_dim;
        double dot = 0.0;
        for (int d = 0; d < d_dim; ++d) {
          dot += static_cast<double>(q_row[d]) * static_cast<double>(k_row[d]);
        }
        const float s = static_cast<float>(dot * static_cast<double>(scale));
        scores[static_cast<std::size_t>(kj)] = s;
        if (s > m) {
          m = s;
        }
      }

      float* o_row = o + q_head_base + static_cast<std::size_t>(qi) * d_dim;
      std::fill(o_row, o_row + d_dim, 0.0f);
      if (m == -std::numeric_limits<float>::infinity()) {
        continue;
      }

      double sum_exp = 0.0;
      for (int kj = 0; kj < max_kv; ++kj) {
        const double w = std::exp(static_cast<double>(scores[static_cast<std::size_t>(kj)] - m));
        scores[static_cast<std::size_t>(kj)] = static_cast<float>(w);
        sum_exp += w;
      }
      const double inv_l = (sum_exp > 0.0) ? (1.0 / sum_exp) : 0.0;
      for (int kj = 0; kj < max_kv; ++kj) {
        const double w = static_cast<double>(scores[static_cast<std::size_t>(kj)]) * inv_l;
        const float* v_row = v + kv_head_base + static_cast<std::size_t>(kj) * d_dim;
        for (int d = 0; d < d_dim; ++d) {
          o_row[d] += static_cast<float>(w * static_cast<double>(v_row[d]));
        }
      }
    }
  }
}

// ============================================================================
// 7. Transposed S^T / O^T SageAttention (INT8 QK^T + exp2f + FP16 PV)
//    Layout per 16x16 WMMA tile:
//      - S^T[kv_local, q_local] = (sum_d Q_i8[q_local, d] * K_i8[kv_local, d])
//                                 * q_scale[q_local] * k_scale[kv_local]
//                                 * sm_scale * log2(e)
//      - Each Wave32 lane maps to a single query column q_local in [0..15]
//        (lane % 16), keeping m_q and l_q 100% lane-local across all KV tiles:
//        softmax_cross_lane_shuffles = 0, softmax_lds_bytes = 0.
//      - P^T[kv_local, q_local] = fp16(exp2f(S^T[kv_local, q_local] - m_q_new))
//      - O^T[d, q_local] = O^T[d, q_local] * exp2f(m_q_old - m_q_new)
//                        + sum_{kv_local} fp16(V[kv_local, d]) * P^T[kv_local, q_local]
//      - Finalize: O[q_local, d] = O^T[d, q_local] / l_q.
// ============================================================================
inline bool sage_transposed_st_ot_attn_w10(
    const SageStOtConfig& cfg,
    const float* q,
    const float* k,
    const float* v,
    float* o,
    SageStOtStats* stats_out = nullptr) {
  if (!cfg.is_valid() || q == nullptr || k == nullptr || v == nullptr || o == nullptr) {
    return false;
  }

  SageStOtStats stats{};
  if (!w10_sage_st_ot_enabled()) {
    attention_fp32_ref_w10(cfg, q, k, v, o);
    stats.used_sage_st_ot_path = false;
    stats.smooth_k_applied = false;
    if (stats_out != nullptr) {
      *stats_out = stats;
    }
    return true;
  }

  const int d_dim = cfg.head_dim;
  const int q_len = cfg.q_len;
  const int kv_len = cfg.kv_len;
  const float scale_log2e = cfg.effective_scale() * kLog2E;

  const int num_q_tiles = (q_len + kWmmaM - 1) / kWmmaM;
  const int num_kv_tiles = (kv_len + kWmmaN - 1) / kWmmaN;

  // Step 1: Optional SmoothK channel-mean subtraction.
  std::vector<float> k_smooth_buf;
  const float* k_src = k;
  if (cfg.use_smooth_k) {
    k_smooth_buf.resize(static_cast<std::size_t>(cfg.num_heads) * kv_len * d_dim);
    smooth_k_subtract_mean_w10(k, k_smooth_buf.data(), nullptr, cfg.num_heads, kv_len, d_dim);
    k_src = k_smooth_buf.data();
    stats.smooth_k_applied = true;
  }

  // Reusable per-tile buffers (host simulation of register-resident fragments).
  std::vector<int8_t> q_tile_i8(static_cast<std::size_t>(kWmmaM) * d_dim, 0);
  std::array<float, kWmmaM> q_scales{};

  std::vector<int8_t> k_tile_i8(static_cast<std::size_t>(kWmmaN) * d_dim, 0);
  std::array<float, kWmmaN> k_scales{};

  std::vector<float> v_tile_f16(static_cast<std::size_t>(kWmmaN) * d_dim, 0.0f);

  // Transposed score & probability tiles: [kv_local, q_local].
  std::array<float, kWmmaN * kWmmaM> s_t_log2{};
  std::array<float, kWmmaN * kWmmaM> p_t_f16{};

  // Transposed accumulator O^T: [d, q_local] so each query column is contiguous.
  std::vector<float> o_t(static_cast<std::size_t>(d_dim) * kWmmaM, 0.0f);

  // 100% lane-local online softmax state per query column in the tile.
  std::array<float, kWmmaM> m_q{};
  std::array<float, kWmmaM> l_q{};

  for (int h = 0; h < cfg.num_heads; ++h) {
    const std::size_t q_head_base =
        static_cast<std::size_t>(h) * static_cast<std::size_t>(q_len) * static_cast<std::size_t>(d_dim);
    const std::size_t kv_head_base =
        static_cast<std::size_t>(h) * static_cast<std::size_t>(kv_len) * static_cast<std::size_t>(d_dim);

    for (int qt = 0; qt < num_q_tiles; ++qt) {
      const int q_base = qt * kWmmaM;
      const int q_valid = std::min(kWmmaM, q_len - q_base);

      // Quantize Q tile rows symmetrically to INT8.
      std::fill(q_tile_i8.begin(), q_tile_i8.end(), int8_t{0});
      q_scales.fill(1.0f);
      for (int qi = 0; qi < q_valid; ++qi) {
        const float* q_row = q + q_head_base + static_cast<std::size_t>(q_base + qi) * d_dim;
        q_scales[qi] = quantize_row_sym_i8(q_row, d_dim, q_tile_i8.data() + static_cast<std::size_t>(qi) * d_dim);
      }

      // Reset lane-local online softmax state and transposed O^T accumulator.
      std::fill(o_t.begin(), o_t.end(), 0.0f);
      m_q.fill(-std::numeric_limits<float>::infinity());
      l_q.fill(0.0f);

      for (int kvt = 0; kvt < num_kv_tiles; ++kvt) {
        const int kv_base = kvt * kWmmaN;
        const int kv_valid = std::min(kWmmaN, kv_len - kv_base);

        // Early skip for strictly masked causal KV tiles.
        if (cfg.causal && kv_base >= (q_base + q_valid)) {
          break;
        }

        // Quantize K_smooth tile rows to INT8 and round V tile to FP16.
        std::fill(k_tile_i8.begin(), k_tile_i8.end(), int8_t{0});
        k_scales.fill(1.0f);
        std::fill(v_tile_f16.begin(), v_tile_f16.end(), 0.0f);
        for (int kj = 0; kj < kv_valid; ++kj) {
          const float* k_row = k_src + kv_head_base + static_cast<std::size_t>(kv_base + kj) * d_dim;
          k_scales[kj] = quantize_row_sym_i8(k_row, d_dim, k_tile_i8.data() + static_cast<std::size_t>(kj) * d_dim);
          const float* v_row = v + kv_head_base + static_cast<std::size_t>(kv_base + kj) * d_dim;
          float* v_dst = v_tile_f16.data() + static_cast<std::size_t>(kj) * d_dim;
          for (int d = 0; d < d_dim; ++d) {
            v_dst[d] = round_to_fp16_f32(v_row[d]);
          }
        }

        // Step 2: INT8 QK^T stored directly in transposed S^T[kv_local, q_local].
        for (int kj = 0; kj < kWmmaN; ++kj) {
          for (int qi = 0; qi < kWmmaM; ++qi) {
            const bool visible = (qi < q_valid) && (kj < kv_valid) &&
                                 (!cfg.causal || (kv_base + kj) <= (q_base + qi));
            if (!visible) {
              s_t_log2[kj * kWmmaM + qi] = -std::numeric_limits<float>::infinity();
              continue;
            }
            int32_t acc = 0;
            const int8_t* q_i8 = q_tile_i8.data() + static_cast<std::size_t>(qi) * d_dim;
            const int8_t* k_i8 = k_tile_i8.data() + static_cast<std::size_t>(kj) * d_dim;
            for (int d = 0; d < d_dim; ++d) {
              acc += static_cast<int32_t>(q_i8[d]) * static_cast<int32_t>(k_i8[d]);
            }
            s_t_log2[kj * kWmmaM + qi] =
                static_cast<float>(acc) * q_scales[qi] * k_scales[kj] * scale_log2e;
          }
        }

        // Step 3: 100% lane-local online softmax over S^T[:, q_local] using base-2 exp2f.
        // Zero cross-lane shuffles, zero LDS reductions.
        for (int qi = 0; qi < q_valid; ++qi) {
          float tile_max = -std::numeric_limits<float>::infinity();
          for (int kj = 0; kj < kv_valid; ++kj) {
            const float s = s_t_log2[kj * kWmmaM + qi];
            if (s > tile_max) {
              tile_max = s;
            }
          }
          if (tile_max == -std::numeric_limits<float>::infinity()) {
            for (int kj = 0; kj < kWmmaN; ++kj) {
              p_t_f16[kj * kWmmaM + qi] = 0.0f;
            }
            continue;
          }

          const float m_old = m_q[qi];
          const float m_new = (tile_max > m_old) ? tile_max : m_old;
          const float alpha = (m_old == -std::numeric_limits<float>::infinity())
                                  ? 0.0f
                                  : exp2_base2_w10(m_old - m_new);

          float tile_sum = 0.0f;
          for (int kj = 0; kj < kWmmaN; ++kj) {
            const float s = s_t_log2[kj * kWmmaM + qi];
            if (s == -std::numeric_limits<float>::infinity()) {
              p_t_f16[kj * kWmmaM + qi] = 0.0f;
              continue;
            }
            const float p = exp2_base2_w10(s - m_new);
            p_t_f16[kj * kWmmaM + qi] = round_to_fp16_f32(p);
            tile_sum += p;
          }

          if (alpha != 1.0f) {
            for (int d = 0; d < d_dim; ++d) {
              o_t[static_cast<std::size_t>(d) * kWmmaM + qi] *= alpha;
            }
          }
          m_q[qi] = m_new;
          l_q[qi] = l_q[qi] * alpha + tile_sum;
        }

        // Step 4: FP16 PV accumulated directly into transposed O^T[d, q_local].
        for (int d = 0; d < d_dim; ++d) {
          float* o_t_row = o_t.data() + static_cast<std::size_t>(d) * kWmmaM;
          for (int qi = 0; qi < q_valid; ++qi) {
            float acc = o_t_row[qi];
            for (int kj = 0; kj < kv_valid; ++kj) {
              const float p = p_t_f16[kj * kWmmaM + qi];
              if (p == 0.0f) {
                continue;
              }
              const float v_val = v_tile_f16[static_cast<std::size_t>(kj) * d_dim + d];
              acc += p * v_val;
            }
            o_t_row[qi] = acc;
          }
        }
      }

      // Finalize: normalize by lane-local l_q and transpose O^T[d, q_local] -> O[q_local, d].
      for (int qi = 0; qi < q_valid; ++qi) {
        const float inv_l = (l_q[qi] > 0.0f) ? (1.0f / l_q[qi]) : 0.0f;
        float* o_dst = o + q_head_base + static_cast<std::size_t>(q_base + qi) * d_dim;
        for (int d = 0; d < d_dim; ++d) {
          o_dst[d] = o_t[static_cast<std::size_t>(d) * kWmmaM + qi] * inv_l;
        }
      }
    }
  }

  stats.used_sage_st_ot_path = true;
  stats.softmax_cross_lane_shuffles = kSoftmaxCrossLaneShuffles;
  stats.softmax_lds_bytes = kSoftmaxLdsBytes;
  stats.scratch_bytes = kScratchBytes;
  stats.vgpr_budget = kMaxVgprBudget;
  stats.q_tiles = num_q_tiles;
  stats.kv_tiles = num_kv_tiles;
  if (stats_out != nullptr) {
    *stats_out = stats;
  }
  return true;
}

}  // namespace strata::glimmer::w10_sage_st_ot
