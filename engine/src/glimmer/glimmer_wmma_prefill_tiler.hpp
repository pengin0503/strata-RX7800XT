#pragma once
// ============================================================================
// Meta Muse Glimmer 1.5 30B — Phase 9: RDNA3 (gfx1101) 16x16x16 WMMA FP16
// Prefill GEMM Tiler, LDS Bank-Conflict-Free Layout Planner & Reference Verifier
//
// Target hardware: AMD Radeon RX 7800 XT (gfx1101)
//   - 60 Compute Units (30 WGPs), Wave32 execution
//   - 64 KiB LDS per CU (65,536 bytes), 32 banks x 4 bytes/bank
//   - 74.6 TFLOPS peak FP16 WMMA (v_wmma_f32_16x16x16_f16)
//
// Target model: Meta Muse Glimmer 1.5 30B (52 layers)
//   - H = 6656, I = 19968, Q = 4096, KV = 256, chunked prefill M = 512
//   - Includes self_attn.gate_proj [Q, H] per glimmer_config.hpp
//
// Warning-clean under:
//   g++ -std=c++20 -O2 -Wall -Wextra -Wconversion -Werror
// ============================================================================

#include "glimmer_config.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string_view>
#include <vector>

namespace strata::glimmer::wmma_prefill {

// ============================================================================
// 1. Hardware Constants — AMD Radeon RX 7800 XT (gfx1101)
// ============================================================================
struct Rx7800XtWmmaSpec {
  static constexpr std::string_view kDeviceName = "AMD Radeon RX 7800 XT";
  static constexpr std::string_view kGfxArch = "gfx1101";
  static constexpr uint32_t kNumCus = 60;
  static constexpr uint32_t kWaveSize = 32;
  static constexpr uint32_t kLdsBytesPerCu = 65536;  // 64 KiB LDS / CU
  static constexpr uint32_t kLdsBanks = 32;
  static constexpr uint32_t kLdsBankWidthBytes = 4;
  static constexpr uint32_t kMaxWavesPerCu = 32;  // Wave32 max per CU
  static constexpr uint32_t kWmmaM = 16;
  static constexpr uint32_t kWmmaN = 16;
  static constexpr uint32_t kWmmaK = 16;
  static constexpr double kPeakFp16WmmaTflops = 74.6;
  static constexpr double kKernelLaunchOverheadUs = 3.5;
  static constexpr double kFp16MaxFinite = 65504.0;
};

// ============================================================================
// 2. Tile Configuration & LDS Bank-Conflict-Free Layout
// ============================================================================
struct WmmaTileConfig {
  uint32_t bm = 64;
  uint32_t bn = 64;
  uint32_t bk = 32;
  uint32_t lds_pad_halfs = 8;  // 8 halfs = 16 B padding to avoid bank conflicts
  bool double_buffer = true;

  [[nodiscard]] constexpr uint32_t a_lds_stride_halfs() const noexcept {
    return bk + lds_pad_halfs;
  }

  [[nodiscard]] constexpr uint32_t b_lds_stride_halfs() const noexcept {
    return bk + lds_pad_halfs;
  }

  [[nodiscard]] constexpr uint32_t a_stage_bytes() const noexcept {
    return bm * a_lds_stride_halfs() * 2U;
  }

  [[nodiscard]] constexpr uint32_t b_stage_bytes() const noexcept {
    return bn * b_lds_stride_halfs() * 2U;
  }

  [[nodiscard]] constexpr uint32_t single_stage_lds_bytes() const noexcept {
    return a_stage_bytes() + b_stage_bytes();
  }

  [[nodiscard]] constexpr uint32_t total_lds_bytes() const noexcept {
    return single_stage_lds_bytes() * (double_buffer ? 2U : 1U);
  }

  [[nodiscard]] constexpr uint32_t wmma_tiles_m() const noexcept {
    return bm / Rx7800XtWmmaSpec::kWmmaM;
  }

  [[nodiscard]] constexpr uint32_t wmma_tiles_n() const noexcept {
    return bn / Rx7800XtWmmaSpec::kWmmaN;
  }

  [[nodiscard]] constexpr uint32_t wmma_tiles_k() const noexcept {
    return bk / Rx7800XtWmmaSpec::kWmmaK;
  }

  // Each Wave32 computes a 2x2 block of 16x16 WMMA tiles (32x32 output tile).
  [[nodiscard]] constexpr uint32_t waves_per_wg() const noexcept {
    const uint32_t wm = (wmma_tiles_m() + 1U) / 2U;
    const uint32_t wn = (wmma_tiles_n() + 1U) / 2U;
    return wm * wn;
  }

  [[nodiscard]] constexpr bool is_valid() const noexcept {
    if (bm == 0 || bn == 0 || bk == 0) {
      return false;
    }
    if ((bm % Rx7800XtWmmaSpec::kWmmaM) != 0 ||
        (bn % Rx7800XtWmmaSpec::kWmmaN) != 0 ||
        (bk % Rx7800XtWmmaSpec::kWmmaK) != 0) {
      return false;
    }
    return total_lds_bytes() <= Rx7800XtWmmaSpec::kLdsBytesPerCu;
  }

  [[nodiscard]] constexpr bool is_bank_conflict_mitigated() const noexcept {
    // 32 banks x 4 B = 128 B = 64 halfs. Unpadded 32-half stride causes
    // stride_dwords=16 (gcd(16,32)=16, severe conflicts). Adding 8 halfs
    // yields stride_dwords=20 (gcd(20,32)=4, 4x fewer collisions).
    const uint32_t stride_dwords = (bk + lds_pad_halfs) / 2U;
    const uint32_t unpadded_dwords = bk / 2U;
    auto gcd_u32 = [](uint32_t a, uint32_t b) constexpr noexcept {
      while (b != 0U) {
        const uint32_t t = a % b;
        a = b;
        b = t;
      }
      return a;
    };
    return (lds_pad_halfs > 0U) &&
           (gcd_u32(stride_dwords, Rx7800XtWmmaSpec::kLdsBanks) <
            gcd_u32(unpadded_dwords, Rx7800XtWmmaSpec::kLdsBanks));
  }
};

// Standard RDNA3 Wave32 WMMA prefill tile schedules
inline constexpr WmmaTileConfig kTile64x64x32{64U, 64U, 32U, 8U, true};
inline constexpr WmmaTileConfig kTile128x64x32{128U, 64U, 32U, 8U, true};

static_assert(kTile64x64x32.is_valid(), "64x64x32 double-buffered tile must fit in 64 KiB LDS");
static_assert(kTile128x64x32.is_valid(), "128x64x32 double-buffered tile must fit in 64 KiB LDS");
static_assert(kTile64x64x32.total_lds_bytes() == 20480U);
static_assert(kTile128x64x32.total_lds_bytes() == 30720U);
static_assert(kTile64x64x32.is_bank_conflict_mitigated());
static_assert(kTile128x64x32.is_bank_conflict_mitigated());

// ============================================================================
// 3. Prefill GEMM Plan & Tile Schedule Selector
// ============================================================================
struct WmmaPrefillPlan {
  uint32_t M = 0;
  uint32_t N = 0;
  uint32_t K = 0;
  WmmaTileConfig tile{};
  uint32_t grid_x = 0;           // Tiles along N
  uint32_t grid_y = 0;           // Tiles along M
  uint32_t total_wgs = 0;        // grid_x * grid_y
  uint32_t lds_bytes = 0;        // <= 65536
  uint32_t wg_per_cu = 0;        // Concurrent WGs per CU bounded by LDS & waves
  uint32_t waves_per_wg = 0;     // Wave32s per WG
  double flops = 0.0;            // 2.0 * M * N * K
  double wave_efficiency = 0.0;  // Grid tail / CU saturation factor
  double achieved_efficiency = 0.0;  // Fraction of 74.6 TFLOPS peak
  double effective_tflops = 0.0;
  double est_latency_ms = 0.0;
};

[[nodiscard]] inline WmmaPrefillPlan evaluate_tile_plan(
    uint32_t M, uint32_t N, uint32_t K, const WmmaTileConfig& tile) noexcept {
  WmmaPrefillPlan plan{};
  plan.M = M;
  plan.N = N;
  plan.K = K;
  plan.tile = tile;

  if (M == 0 || N == 0 || K == 0 || !tile.is_valid()) {
    return plan;
  }

  plan.grid_x = (N + tile.bn - 1U) / tile.bn;
  plan.grid_y = (M + tile.bm - 1U) / tile.bm;
  plan.total_wgs = plan.grid_x * plan.grid_y;
  plan.lds_bytes = tile.total_lds_bytes();
  plan.waves_per_wg = tile.waves_per_wg();

  const uint32_t lds_limit = Rx7800XtWmmaSpec::kLdsBytesPerCu / plan.lds_bytes;
  const uint32_t wave_limit =
      Rx7800XtWmmaSpec::kMaxWavesPerCu / std::max<uint32_t>(1U, plan.waves_per_wg);
  plan.wg_per_cu = std::max<uint32_t>(1U, std::min(lds_limit, wave_limit));

  plan.flops = 2.0 * static_cast<double>(M) * static_cast<double>(N) *
               static_cast<double>(K);

  // Tile efficiency model on RX 7800 XT (gfx1101):
  //   - Base compute utilization reflects double-buffered WMMA pipelining &
  //     data reuse: 128x64x32 reduces B-tile reloads vs 64x64x32.
  //   - Wave quantization factor captures CU tail effects across 60 CUs.
  //   - M/N/K alignment factor penalizes partial tail tiles.
  const double base_eff = (tile.bm >= 128U) ? 0.68 : 0.60;
  const double cu_capacity = static_cast<double>(Rx7800XtWmmaSpec::kNumCus);
  const double num_waves =
      std::ceil(static_cast<double>(plan.total_wgs) / cu_capacity);
  plan.wave_efficiency =
      static_cast<double>(plan.total_wgs) / (num_waves * cu_capacity);

  const double padded_m = static_cast<double>(plan.grid_y * tile.bm);
  const double padded_n = static_cast<double>(plan.grid_x * tile.bn);
  const double padded_k =
      static_cast<double>(((K + tile.bk - 1U) / tile.bk) * tile.bk);
  const double padding_eff =
      (static_cast<double>(M) / padded_m) *
      (static_cast<double>(N) / padded_n) *
      (static_cast<double>(K) / padded_k);

  // Double-buffering hides global->LDS latency when K has multiple stages.
  const uint32_t k_iters = (K + tile.bk - 1U) / tile.bk;
  const double pipeline_eff =
      tile.double_buffer
          ? (static_cast<double>(k_iters) / (static_cast<double>(k_iters) + 0.5))
          : 0.85;

  plan.achieved_efficiency =
      base_eff * plan.wave_efficiency * padding_eff * pipeline_eff;
  plan.effective_tflops =
      Rx7800XtWmmaSpec::kPeakFp16WmmaTflops * plan.achieved_efficiency;

  const double compute_ms =
      (plan.effective_tflops > 0.0)
          ? (plan.flops / (plan.effective_tflops * 1e12)) * 1e3
          : 0.0;
  plan.est_latency_ms =
      compute_ms + (Rx7800XtWmmaSpec::kKernelLaunchOverheadUs * 1e-3);
  return plan;
}

[[nodiscard]] inline WmmaPrefillPlan plan_wmma_prefill_gemm(
    uint32_t M, uint32_t N, uint32_t K) noexcept {
  const WmmaPrefillPlan plan_64 = evaluate_tile_plan(M, N, K, kTile64x64x32);
  const WmmaPrefillPlan plan_128 = evaluate_tile_plan(M, N, K, kTile128x64x32);

  if (M == 0 || N == 0 || K == 0) {
    return plan_64;
  }
  // Prefer the schedule with lower estimated latency; break ties toward
  // 128x64x32 for better arithmetic intensity on large prefill tiles.
  if (plan_128.est_latency_ms <= plan_64.est_latency_ms) {
    return plan_128;
  }
  return plan_64;
}

// ============================================================================
// 4. Portable IEEE-754 Binary16 Conversion & Sanitization Helpers
// ============================================================================
[[nodiscard]] inline float sanitize_for_fp16(float x) noexcept {
  if (!std::isfinite(x)) {
    return 0.0f;
  }
  constexpr float kMaxHalf = static_cast<float>(Rx7800XtWmmaSpec::kFp16MaxFinite);
  if (x > kMaxHalf) {
    return kMaxHalf;
  }
  if (x < -kMaxHalf) {
    return -kMaxHalf;
  }
  return x;
}

// Round-to-nearest-even float32 -> IEEE-754 binary16 bits.
[[nodiscard]] inline uint16_t f32_to_f16_bits(float value) noexcept {
  const float clean = sanitize_for_fp16(value);
  uint32_t bits = 0;
  std::memcpy(&bits, &clean, sizeof(bits));

  const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000U);
  const int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFU) - 127;
  uint32_t mant = bits & 0x007FFFFFU;

  if (exp > 15) {
    // Saturated to max finite FP16 (0x7BFF)
    return static_cast<uint16_t>(sign | 0x7BFFU);
  }
  if (exp >= -14) {
    // Normal FP16
    const uint32_t half_exp = static_cast<uint32_t>(exp + 15);
    const uint32_t round_bit = (mant >> 12) & 1U;
    const uint32_t sticky = ((mant & 0x00000FFFU) != 0U) ? 1U : 0U;
    uint32_t half_mant = mant >> 13;
    if (round_bit != 0U && (sticky != 0U || (half_mant & 1U) != 0U)) {
      ++half_mant;
      if (half_mant == 0x0400U) {
        half_mant = 0U;
        if (half_exp + 1U > 30U) {
          return static_cast<uint16_t>(sign | 0x7BFFU);
        }
        return static_cast<uint16_t>(sign | ((half_exp + 1U) << 10));
      }
    }
    return static_cast<uint16_t>(sign | (half_exp << 10) | half_mant);
  }
  if (exp >= -24) {
    // Subnormal FP16
    mant |= 0x00800000U;
    const uint32_t shift = static_cast<uint32_t>(-14 - exp);
    const uint32_t shifted = mant >> (shift + 13U);
    const uint32_t rem_shift = shift + 13U;
    const uint32_t rem_mask = (1U << rem_shift) - 1U;
    const uint32_t rem = mant & rem_mask;
    const uint32_t halfway = 1U << (rem_shift - 1U);
    uint32_t half_mant = shifted;
    if (rem > halfway || (rem == halfway && (half_mant & 1U) != 0U)) {
      ++half_mant;
    }
    return static_cast<uint16_t>(sign | half_mant);
  }
  // Underflows to signed zero
  return sign;
}

[[nodiscard]] inline float f16_bits_to_f32(uint16_t h) noexcept {
  const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000U) << 16;
  const uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1FU;
  uint32_t mant = static_cast<uint32_t>(h) & 0x03FFU;

  uint32_t out_bits = 0;
  if (exp == 0U) {
    if (mant == 0U) {
      out_bits = sign;
    } else {
      // Subnormal -> normal FP32
      int32_t e = -14;
      while ((mant & 0x0400U) == 0U) {
        mant <<= 1;
        --e;
      }
      mant &= 0x03FFU;
      out_bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (mant << 13);
    }
  } else if (exp == 31U) {
    out_bits = sign | 0x7F800000U | (mant << 13);
  } else {
    out_bits = sign | ((exp + 112U) << 23) | (mant << 13);
  }

  float out = 0.0f;
  std::memcpy(&out, &out_bits, sizeof(out));
  return out;
}

[[nodiscard]] inline float roundtrip_fp16(float x) noexcept {
  return f16_bits_to_f32(f32_to_f16_bits(x));
}

// ============================================================================
// 5. RDNA3 16x16x16 WMMA FP16-Input / FP32-Accumulate Reference GEMM
//    Computes C[M, N] = A[M, K] * B[K, N] in row-major order using:
//      - Macro tiles: (tile_cfg.bm, tile_cfg.bn, tile_cfg.bk)
//      - Micro tiles: v_wmma_f32_16x16x16_f16 (FP16 operands, FP32 accumulator)
//      - NaN/Inf sanitization on inputs before FP16 packing
// ============================================================================
inline void wmma_tiled_gemm_f16_ref(
    const float* A_f32,
    const float* B_f32,
    float* C_out,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    const WmmaTileConfig& tile_cfg = kTile64x64x32) {
  if (A_f32 == nullptr || B_f32 == nullptr || C_out == nullptr ||
      M == 0 || N == 0 || K == 0) {
    return;
  }

  const uint32_t bm = tile_cfg.bm;
  const uint32_t bn = tile_cfg.bn;
  const uint32_t bk = tile_cfg.bk;
  const uint32_t a_stride = tile_cfg.a_lds_stride_halfs();
  const uint32_t b_stride = tile_cfg.b_lds_stride_halfs();

  // Simulated LDS staging buffers with bank-conflict-free padding
  // A_lds: [bm][bk + pad], B_lds: [bn][bk + pad] (transposed for contiguous K)
  std::vector<uint16_t> a_lds(static_cast<std::size_t>(bm) * a_stride, 0U);
  std::vector<uint16_t> b_lds(static_cast<std::size_t>(bn) * b_stride, 0U);

  constexpr uint32_t kWm = Rx7800XtWmmaSpec::kWmmaM;
  constexpr uint32_t kWn = Rx7800XtWmmaSpec::kWmmaN;
  constexpr uint32_t kWk = Rx7800XtWmmaSpec::kWmmaK;

  // Macro-tile grid over (M, N)
  for (uint32_t m0 = 0; m0 < M; m0 += bm) {
    const uint32_t m_tile = std::min(bm, M - m0);
    for (uint32_t n0 = 0; n0 < N; n0 += bn) {
      const uint32_t n_tile = std::min(bn, N - n0);

      // Accumulator tile [bm][bn] in FP32
      std::vector<float> c_acc(static_cast<std::size_t>(bm) * bn, 0.0f);

      for (uint32_t k0 = 0; k0 < K; k0 += bk) {
        const uint32_t k_tile = std::min(bk, K - k0);

        // Stage A_f32 -> FP16 LDS (sanitized, zero-padded on tail)
        for (uint32_t rm = 0; rm < bm; ++rm) {
          uint16_t* dst = a_lds.data() + static_cast<std::size_t>(rm) * a_stride;
          if (rm < m_tile) {
            const float* src = A_f32 + static_cast<std::size_t>(m0 + rm) * K + k0;
            for (uint32_t rk = 0; rk < k_tile; ++rk) {
              dst[rk] = f32_to_f16_bits(src[rk]);
            }
            for (uint32_t rk = k_tile; rk < bk; ++rk) {
              dst[rk] = 0U;
            }
          } else {
            std::fill_n(dst, bk, uint16_t{0U});
          }
        }

        // Stage B_f32 -> FP16 LDS transposed [n][k] (sanitized, zero-padded)
        for (uint32_t rn = 0; rn < bn; ++rn) {
          uint16_t* dst = b_lds.data() + static_cast<std::size_t>(rn) * b_stride;
          if (rn < n_tile) {
            for (uint32_t rk = 0; rk < k_tile; ++rk) {
              const float val = B_f32[static_cast<std::size_t>(k0 + rk) * N + (n0 + rn)];
              dst[rk] = f32_to_f16_bits(val);
            }
            for (uint32_t rk = k_tile; rk < bk; ++rk) {
              dst[rk] = 0U;
            }
          } else {
            std::fill_n(dst, bk, uint16_t{0U});
          }
        }

        // Execute 16x16x16 WMMA sub-tiles matching v_wmma_f32_16x16x16_f16
        for (uint32_t wm0 = 0; wm0 < m_tile; wm0 += kWm) {
          for (uint32_t wn0 = 0; wn0 < n_tile; wn0 += kWn) {
            std::array<float, kWm * kWn> frag_c{};
            // Load current FP32 accumulator fragment
            for (uint32_t i = 0; i < kWm; ++i) {
              for (uint32_t j = 0; j < kWn; ++j) {
                frag_c[i * kWn + j] =
                    c_acc[static_cast<std::size_t>(wm0 + i) * bn + (wn0 + j)];
              }
            }

            // Step through K in 16-element WMMA chunks
            for (uint32_t wk0 = 0; wk0 < k_tile; wk0 += kWk) {
              for (uint32_t i = 0; i < kWm; ++i) {
                const uint16_t* a_row =
                    a_lds.data() + static_cast<std::size_t>(wm0 + i) * a_stride + wk0;
                for (uint32_t j = 0; j < kWn; ++j) {
                  const uint16_t* b_row =
                      b_lds.data() + static_cast<std::size_t>(wn0 + j) * b_stride + wk0;
                  float acc = frag_c[i * kWn + j];
                  for (uint32_t kk = 0; kk < kWk; ++kk) {
                    const float a_val = f16_bits_to_f32(a_row[kk]);
                    const float b_val = f16_bits_to_f32(b_row[kk]);
                    acc += a_val * b_val;
                  }
                  frag_c[i * kWn + j] = acc;
                }
              }
            }

            // Store updated FP32 accumulator fragment
            for (uint32_t i = 0; i < kWm; ++i) {
              for (uint32_t j = 0; j < kWn; ++j) {
                c_acc[static_cast<std::size_t>(wm0 + i) * bn + (wn0 + j)] =
                    frag_c[i * kWn + j];
              }
            }
          }
        }
      }

      // Write back valid output region to C_out
      for (uint32_t rm = 0; rm < m_tile; ++rm) {
        float* dst = C_out + static_cast<std::size_t>(m0 + rm) * N + n0;
        const float* src = c_acc.data() + static_cast<std::size_t>(rm) * bn;
        std::copy_n(src, n_tile, dst);
      }
    }
  }
}

// ============================================================================
// 6. 52-Layer Prefill GEMM Estimator for Meta Muse Glimmer 1.5 30B
// ============================================================================
struct Prefill52LayerEstimate {
  uint32_t chunk_tokens = 0;
  uint32_t num_layers = GlimmerConfig::kNumLayers;
  WmmaPrefillPlan q_proj{};
  WmmaPrefillPlan k_proj{};
  WmmaPrefillPlan v_proj{};
  WmmaPrefillPlan attn_gate_proj{};
  WmmaPrefillPlan o_proj{};
  WmmaPrefillPlan ffn_gate_proj{};
  WmmaPrefillPlan ffn_up_proj{};
  WmmaPrefillPlan ffn_down_proj{};
  double per_layer_gemm_flops = 0.0;
  double total_52_layer_gemm_flops = 0.0;
  double per_layer_gemm_ms = 0.0;
  double total_52_layer_gemm_ms = 0.0;
  double effective_tflops = 0.0;
  double tokens_per_second = 0.0;
};

[[nodiscard]] inline Prefill52LayerEstimate estimate_52_layer_prefill_ms(
    uint32_t chunk_tokens = 512U) noexcept {
  Prefill52LayerEstimate est{};
  est.chunk_tokens = chunk_tokens;
  est.num_layers = GlimmerConfig::kNumLayers;

  constexpr uint32_t H = GlimmerConfig::kHiddenSize;        // 6656
  constexpr uint32_t I = GlimmerConfig::kIntermediateSize;  // 19968
  constexpr uint32_t Q = GlimmerConfig::kQDim;              // 4096
  constexpr uint32_t KV = GlimmerConfig::kKvDim;            // 256

  est.q_proj = plan_wmma_prefill_gemm(chunk_tokens, Q, H);
  est.k_proj = plan_wmma_prefill_gemm(chunk_tokens, KV, H);
  est.v_proj = plan_wmma_prefill_gemm(chunk_tokens, KV, H);
  est.attn_gate_proj = plan_wmma_prefill_gemm(chunk_tokens, Q, H);
  est.o_proj = plan_wmma_prefill_gemm(chunk_tokens, H, Q);
  est.ffn_gate_proj = plan_wmma_prefill_gemm(chunk_tokens, I, H);
  est.ffn_up_proj = plan_wmma_prefill_gemm(chunk_tokens, I, H);
  est.ffn_down_proj = plan_wmma_prefill_gemm(chunk_tokens, H, I);

  est.per_layer_gemm_flops =
      est.q_proj.flops + est.k_proj.flops + est.v_proj.flops +
      est.attn_gate_proj.flops + est.o_proj.flops +
      est.ffn_gate_proj.flops + est.ffn_up_proj.flops + est.ffn_down_proj.flops;

  est.per_layer_gemm_ms =
      est.q_proj.est_latency_ms + est.k_proj.est_latency_ms +
      est.v_proj.est_latency_ms + est.attn_gate_proj.est_latency_ms +
      est.o_proj.est_latency_ms + est.ffn_gate_proj.est_latency_ms +
      est.ffn_up_proj.est_latency_ms + est.ffn_down_proj.est_latency_ms;

  const double layers = static_cast<double>(est.num_layers);
  est.total_52_layer_gemm_flops = est.per_layer_gemm_flops * layers;
  est.total_52_layer_gemm_ms = est.per_layer_gemm_ms * layers;

  if (est.total_52_layer_gemm_ms > 0.0) {
    est.effective_tflops =
        est.total_52_layer_gemm_flops / (est.total_52_layer_gemm_ms * 1e9);
    est.tokens_per_second =
        static_cast<double>(chunk_tokens) / (est.total_52_layer_gemm_ms * 1e-3);
  }
  return est;
}

}  // namespace strata::glimmer::wmma_prefill
