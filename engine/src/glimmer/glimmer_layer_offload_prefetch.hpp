#pragma once

#include "glimmer_config.hpp"
#include "../../include/strata/common/pcie_prefetch_budget.hpp"

#if defined(__has_include)
#if __has_include("strata/quant/fp16.hpp")
#include "strata/quant/fp16.hpp"
#ifndef GGML_COMMON_DECL_CPP
#define GGML_COMMON_DECL_CPP
#endif
#include "strata/quant/strata-quant-common.h"
#include "strata/common/prefetch_nta.hpp"
#include "strata/common/cpu_simd_utils.hpp"
#include "strata/common/static_thread_pool.hpp"
#include "strata/common/zen5_hybrid_scheduler.hpp"
#else
#include "../../include/strata/quant/fp16.hpp"
#ifndef GGML_COMMON_DECL_CPP
#define GGML_COMMON_DECL_CPP
#endif
#include "../../include/strata/quant/strata-quant-common.h"
#include "../../include/strata/common/prefetch_nta.hpp"
#include "../../include/strata/common/cpu_simd_utils.hpp"
#include "../../include/strata/common/static_thread_pool.hpp"
#include "../../include/strata/common/zen5_hybrid_scheduler.hpp"
#endif
#else
#include "../../include/strata/quant/fp16.hpp"
#include "../../include/strata/quant/strata-quant-common.h"
#include "../../include/strata/common/prefetch_nta.hpp"
#include "../../include/strata/common/cpu_simd_utils.hpp"
#include "../../include/strata/common/static_thread_pool.hpp"
#include "../../include/strata/common/zen5_hybrid_scheduler.hpp"
#endif

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>

namespace strata::glimmer::offload {

// ============================================================================
// Quantized Block Layouts (Exact On-Wire Binary Layouts)
// - Native Meta QAD INT4 group-256 block: 132 B / 256 weights (Glimmer-specific)
// - Standard GGML Q4_K / Q3_K / Q4_0 blocks reused directly from strata-quant-common.h
// ============================================================================
struct alignas(2) BlockQadInt4G256 {
  uint16_t scale = 0;   // IEEE-754 FP16
  uint16_t offset = 0;  // IEEE-754 FP16
  uint8_t qs[128]{};    // 256 packed 4-bit nibbles (low=even, high=odd)
};
static_assert(sizeof(BlockQadInt4G256) == 132);

// Standard GGML Q4_K block (144 B / 256 weights) — exact layout alias matching strata-quant-common.h
using BlockQ4K = ::block_q4_K;
using BlockQ3K = ::block_q3_K;
using BlockQ4_0 = ::block_q4_0;
static_assert(sizeof(BlockQ4K) == 144);
static_assert(sizeof(BlockQ3K) == 110);
static_assert(sizeof(BlockQ4_0) == 18);

// ============================================================================
// 0-SSD Hybrid Layer Offload Scheduler (RX 7800 XT + RTX 3060 + Zen 5 DDR5)
// Preserves all RTX 3060 (sm_86) Split Hybrid plans untouched.
// ============================================================================
enum class LayerBackend : uint8_t {
  kResidentGpu = 0,
  kAsyncDmaToGpu = 1,
  kZen5Cpu = 2,
};

struct StepTelemetry {
  double ema_h2d_ms_per_layer = 11.54;
  double ema_gpu_ms_m1 = 0.59;
  double ema_gpu_ms_m16 = 0.74;
  double ema_cpu_ms_m1 = 4.29;
  double ema_cpu_ms_m16 = 9.23;
  double alpha = 0.20;
  // Opt-in planning only. Stage capacity is determined by actual VRAM
  // margin, not assumed unlimited lookahead behind resident GPU compute.
  bool bounded_dma_timeline = false;
  uint32_t staging_slots = 2;

  [[nodiscard]] double safe_alpha() const noexcept {
    if (!std::isfinite(alpha) || alpha < 0.0) return 0.0;
    return std::min(alpha, 1.0);
  }
  void update_h2d(double ms) noexcept {
    if (!std::isfinite(ms) || ms < 0.0) return;
    const double a = safe_alpha();
    if (!std::isfinite(ema_h2d_ms_per_layer) || ema_h2d_ms_per_layer < 0.0) ema_h2d_ms_per_layer = ms;
    else ema_h2d_ms_per_layer += a * (ms - ema_h2d_ms_per_layer);
  }
  void update_gpu(double ms, uint32_t m) noexcept {
    if (!std::isfinite(ms) || ms < 0.0) return;
    const double a = safe_alpha();
    double& dst = (m >= 8U) ? ema_gpu_ms_m16 : ema_gpu_ms_m1;
    if (!std::isfinite(dst) || dst < 0.0) dst = ms;
    else dst += a * (ms - dst);
  }
  void update_cpu(double ms, uint32_t m) noexcept {
    if (!std::isfinite(ms) || ms < 0.0) return;
    const double a = safe_alpha();
    double& dst = (m >= 8U) ? ema_cpu_ms_m16 : ema_cpu_ms_m1;
    if (!std::isfinite(dst) || dst < 0.0) dst = ms;
    else dst += a * (ms - dst);
  }
};

struct DispatchPlan {
  std::array<LayerBackend, GlimmerConfig::kNumLayers> route{};
  uint32_t resident_count = 0;
  uint32_t dma_count = 0;
  uint32_t cpu_count = 0;
  double est_step_ms = 0.0;
  double exposed_dma_ms = 0.0;
};

[[nodiscard]] inline DispatchPlan build_hybrid_dispatch_plan(
    uint32_t num_resident_layers,
    uint32_t batch_m,
    const StepTelemetry& tel = {}) noexcept {
  DispatchPlan plan{};
  const uint32_t k_res = std::min(num_resident_layers, GlimmerConfig::kNumLayers);
  const uint32_t k_off = GlimmerConfig::kNumLayers - k_res;
  plan.resident_count = k_res;

  for (uint32_t l = 0; l < k_res; ++l) {
    plan.route[l] = LayerBackend::kResidentGpu;
  }

  const double raw_gpu = (batch_m >= 8U) ? tel.ema_gpu_ms_m16 : tel.ema_gpu_ms_m1;
  const double raw_cpu = (batch_m >= 8U) ? tel.ema_cpu_ms_m16 : tel.ema_cpu_ms_m1;
  const double raw_h2d = tel.ema_h2d_ms_per_layer;
  const double t_gpu = (std::isfinite(raw_gpu) && raw_gpu >= 0.0) ? raw_gpu : 0.0;
  const double t_cpu = (std::isfinite(raw_cpu) && raw_cpu >= 0.0) ? raw_cpu : 0.0;
  const double t_h2d = (std::isfinite(raw_h2d) && raw_h2d > 0.1) ? raw_h2d : 0.1;
  const double t_res_total = static_cast<double>(k_res) * t_gpu;

  if (k_off == 0) {
    plan.est_step_ms = t_res_total;
    return plan;
  }

  if (tel.bounded_dma_timeline) {
    const uint32_t slots = std::min(2U,tel.staging_slots);
    auto best = strata::common::estimate_serial_dma_pipeline(k_res,0,k_off,slots,t_gpu,t_h2d,t_cpu);
    uint32_t best_count=0;
    // Enumerate every possible prefix of staged layers. Shorter transfers
    // win ties so a capacity-only benefit is not claimed as a speedup.
    if (slots && std::isfinite(raw_h2d) && raw_h2d > 0.0) {
      for(uint32_t k=1;k<=k_off;++k) {
        const auto x=strata::common::estimate_serial_dma_pipeline(k_res,k,k_off-k,slots,t_gpu,raw_h2d,t_cpu);
        if(x.valid && (!best.valid || x.step_ms < best.step_ms)) {
          best=x;
          best_count=k;
        }
      }
    }
    plan.dma_count=best_count;
    plan.cpu_count=k_off-best_count;
    plan.est_step_ms=best.step_ms;
    plan.exposed_dma_ms=best.exposed_dma_ms;
    for(uint32_t i=0;i<k_off;++i)
      plan.route[k_res+i]=(i<best_count)?LayerBackend::kAsyncDmaToGpu:LayerBackend::kZen5Cpu;
    return plan;
  }

  const double raw_ratio = t_res_total / t_h2d;
  const double clamped_ratio =
      (std::isfinite(raw_ratio) && raw_ratio > 0.0)
          ? std::min(std::floor(raw_ratio), static_cast<double>(k_off))
          : 0.0;
  const uint32_t k_hidden_dma = static_cast<uint32_t>(clamped_ratio);

  // Wave s11p64: even during decode (batch_m < 8), hide up to k_hidden_dma overflow
  // layers behind resident GPU compute using pinned DDR5 async H2D prefetch.
  uint32_t k_dma = k_hidden_dma;
  if (batch_m >= 8U) {
    const double t_all_dma =
        std::max(static_cast<double>(GlimmerConfig::kNumLayers) * t_gpu,
                 static_cast<double>(k_off) * t_h2d + t_gpu);
    const double t_all_cpu = t_res_total + static_cast<double>(k_off) * t_cpu;
    k_dma = (t_all_dma <= t_all_cpu) ? k_off : k_hidden_dma;
  }

  for (uint32_t i = 0; i < k_off; ++i) {
    const uint32_t l = k_res + i;
    if (i < k_dma) {
      plan.route[l] = LayerBackend::kAsyncDmaToGpu;
      ++plan.dma_count;
    } else {
      plan.route[l] = LayerBackend::kZen5Cpu;
      ++plan.cpu_count;
    }
  }

  const double t_dma_tail =
      std::max(0.0, static_cast<double>(plan.dma_count) * t_h2d - t_res_total);
  plan.est_step_ms =
      static_cast<double>(k_res + plan.dma_count) * t_gpu + t_dma_tail +
      static_cast<double>(plan.cpu_count) * t_cpu;
  return plan;
}

// ============================================================================
// Double-Buffered Ping-Pong Slot Tracker (Host-Testable State Machine)
// ============================================================================
enum class SlotState : uint8_t {
  kIdle = 0,
  kDmaInFlight = 1,
  kComputeInFlight = 2,
  kReady = 3,
};

struct StagingSlot {
  uint32_t loaded_layer = std::numeric_limits<uint32_t>::max();
  SlotState state = SlotState::kIdle;
  size_t last_bytes = 0;
};

class DoubleBufferedPrefetchTracker {
public:
  static constexpr size_t kNumSlots = 2;

  bool issue_prefetch(uint32_t slot, uint32_t layer_idx, size_t nbytes) noexcept {
    if (slot >= kNumSlots || slots_[slot].state != SlotState::kIdle || nbytes == 0) {
      return false;
    }
    slots_[slot].loaded_layer = layer_idx;
    slots_[slot].last_bytes = nbytes;
    slots_[slot].state = SlotState::kDmaInFlight;
    ++total_prefetches_;
    return true;
  }

  // Caller must observe DMA completion before marking a slot ready.
  bool mark_dma_ready(uint32_t slot, uint32_t expected_layer) noexcept {
    if(slot>=kNumSlots || slots_[slot].state!=SlotState::kDmaInFlight ||
       slots_[slot].loaded_layer!=expected_layer) return false;
    slots_[slot].state=SlotState::kReady;
    return true;
  }

  bool acquire_compute(uint32_t slot, uint32_t expected_layer) noexcept {
    if (slot >= kNumSlots || slots_[slot].state != SlotState::kReady ||
        slots_[slot].loaded_layer != expected_layer) {
      return false;
    }
    slots_[slot].state = SlotState::kComputeInFlight;
    return true;
  }

  // A real caller must wait for the consumer fence before release.
  bool release_compute(uint32_t slot) noexcept {
    if (slot >= kNumSlots || slots_[slot].state != SlotState::kComputeInFlight) {
      return false;
    }
    slots_[slot] = StagingSlot{};
    return true;
  }

  [[nodiscard]] uint64_t total_prefetches() const noexcept { return total_prefetches_; }
  [[nodiscard]] const StagingSlot& slot(uint32_t idx) const noexcept {
    static const StagingSlot kInvalidSlot{};
    return (idx < kNumSlots) ? slots_[idx] : kInvalidSlot;
  }

private:
  std::array<StagingSlot, kNumSlots> slots_{};
  uint64_t total_prefetches_ = 0;
};

// ============================================================================
// Zen 5 / Portable Host QAD INT4 g256, Q4_K, Q3_K & Q4_0 Dot-Product Kernels
// Directly reuses cpu_simd_utils.hpp (prefetch_stream_l2, sanitize_finite_f32)
// and prefetch_nta.hpp (prefetch_block_nta).
// ============================================================================
inline void decode_q4k_scale_min(uint32_t subblock,
                                 const uint8_t scales[12],
                                 uint8_t& sc_out,
                                 uint8_t& mn_out) noexcept {
  if (subblock < 4U) {
    sc_out = static_cast<uint8_t>(scales[subblock] & 63U);
    mn_out = static_cast<uint8_t>(scales[subblock + 4U] & 63U);
  } else {
    sc_out = static_cast<uint8_t>((scales[subblock + 4U] & 0x0FU) |
                                  ((scales[subblock - 4U] >> 6U) << 4U));
    mn_out = static_cast<uint8_t>((scales[subblock + 4U] >> 4U) |
                                  ((scales[subblock] >> 6U) << 4U));
  }
}

[[nodiscard]] inline float dot_qad_int4_g256_f32_nta(
    std::span<const BlockQadInt4G256> w_row,
    std::span<const float> x_fp32) noexcept {
  const size_t nb = w_row.size();
  if (nb == 0 || x_fp32.size() != nb * 256U) return 0.0f;
  float total = 0.0f;

  for (size_t b = 0; b < nb; ++b) {
    if (b + 3 < nb) {
      strata::common::prefetch_block_nta(&w_row[b + 3], sizeof(BlockQadInt4G256));
      strata::common::prefetch_stream_l2(x_fp32.data() + (b + 1U) * 256U);
    }
    const BlockQadInt4G256& blk = w_row[b];
    const float sc = strata::common::sanitize_finite_f32(strata::quant::fp16_to_fp32(blk.scale));
    const float off = strata::common::sanitize_finite_f32(strata::quant::fp16_to_fp32(blk.offset));
    const float bias = off * sc;
    const float* xp = x_fp32.data() + b * 256U;

    float g_dot = 0.0f;
    float g_xsum = 0.0f;
    for (size_t i = 0; i < 128; ++i) {
      const uint8_t packed = blk.qs[i];
      const float q0 = static_cast<float>(packed & 0x0FU);
      const float q1 = static_cast<float>((packed >> 4U) & 0x0FU);
      const float x0 = xp[2 * i];
      const float x1 = xp[2 * i + 1];
      g_dot += q0 * x0 + q1 * x1;
      g_xsum += x0 + x1;
    }
    total += sc * g_dot + bias * g_xsum;
  }
  return strata::common::sanitize_finite_f32(total);
}

[[nodiscard]] inline float dot_q4k_f32_nta(std::span<const BlockQ4K> w_row,
                                           std::span<const float> x_fp32) noexcept {
  const size_t nb = w_row.size();
  if (nb == 0 || x_fp32.size() != nb * 256U) return 0.0f;
  float total = 0.0f;

  for (size_t b = 0; b < nb; ++b) {
    if (b + 3 < nb) {
      strata::common::prefetch_block_nta(&w_row[b + 3], sizeof(BlockQ4K));
      strata::common::prefetch_stream_l2(x_fp32.data() + (b + 1U) * 256U);
    }
    const BlockQ4K& blk = w_row[b];
    uint16_t d_bits = 0U, dmin_bits = 0U;
    const auto* raw_blk = reinterpret_cast<const uint8_t*>(&blk);
    std::memcpy(&d_bits, raw_blk, sizeof(uint16_t));
    std::memcpy(&dmin_bits, raw_blk + 2U, sizeof(uint16_t));
    const float d = strata::common::sanitize_finite_f32(strata::quant::fp16_to_fp32(d_bits));
    const float dmin = strata::common::sanitize_finite_f32(strata::quant::fp16_to_fp32(dmin_bits));
    const float* xp = x_fp32.data() + b * 256U;

    // 4 chunks of 64 weights (2 sub-blocks of 32 per 32 bytes of qs)
    for (uint32_t c = 0; c < 4U; ++c) {
      uint8_t sc0 = 0, mn0 = 0, sc1 = 0, mn1 = 0;
      decode_q4k_scale_min(2U * c, blk.scales, sc0, mn0);
      decode_q4k_scale_min(2U * c + 1U, blk.scales, sc1, mn1);
      const float d0 = d * static_cast<float>(sc0);
      const float m0 = dmin * static_cast<float>(mn0);
      const float d1 = d * static_cast<float>(sc1);
      const float m1 = dmin * static_cast<float>(mn1);
      const uint8_t* q = blk.qs + c * 32U;

      float sum0 = 0.0f;
      float sum1 = 0.0f;
      for (uint32_t i = 0; i < 32U; ++i) {
        const float w0 = d0 * static_cast<float>(q[i] & 0x0FU) - m0;
        const float w1 = d1 * static_cast<float>((q[i] >> 4U) & 0x0FU) - m1;
        sum0 += w0 * xp[c * 64U + i];
        sum1 += w1 * xp[c * 64U + 32U + i];
      }
      total += sum0 + sum1;
    }
  }
  return strata::common::sanitize_finite_f32(total);
}

[[nodiscard]] inline float dot_q3k_f32_nta(std::span<const BlockQ3K> w_row,
                                           std::span<const float> x_fp32) noexcept {
  const size_t nb = w_row.size();
  if (nb == 0 || x_fp32.size() != nb * 256U) return 0.0f;
  float total = 0.0f;

  for (size_t b = 0; b < nb; ++b) {
    if (b + 3 < nb) {
      strata::common::prefetch_block_nta(&w_row[b + 3], sizeof(BlockQ3K));
      strata::common::prefetch_stream_l2(x_fp32.data() + (b + 1U) * 256U);
    }
    const BlockQ3K& blk = w_row[b];
    const float d_all = strata::common::sanitize_finite_f32(strata::quant::fp16_to_fp32(blk.d));
    const float* xp = x_fp32.data() + b * 256U;

    // Unpack 16 x 6-bit scales (align-2 safe via memcpy)
    uint32_t aux[4]{};
    std::memcpy(aux, blk.scales, 12);
    const uint32_t tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & 0x0F0F0F0Fu) | (((tmp >> 4) & 0x03030303u) << 4);
    aux[3] = ((aux[1] >> 4) & 0x0F0F0F0Fu) | (((tmp >> 6) & 0x03030303u) << 4);
    aux[0] = (aux[0] & 0x0F0F0F0Fu) | (((tmp >> 0) & 0x03030303u) << 4);
    aux[1] = (aux[1] & 0x0F0F0F0Fu) | (((tmp >> 2) & 0x03030303u) << 4);
    int8_t scales[16]{};
    std::memcpy(scales, aux, 16);

    int is = 0;
    uint8_t m = 1U;
    size_t x_off = 0U;
    for (int n = 0; n < 2; ++n) {
      const uint8_t* q = blk.qs + n * 32;
      int shift = 0;
      for (int j = 0; j < 4; ++j) {
        const float dl0 = d_all * static_cast<float>(static_cast<int>(scales[is++]) - 32);
        float s0 = 0.0f;
        for (int l = 0; l < 16; ++l) {
          const int qv = static_cast<int>((q[l] >> shift) & 3U) - ((blk.hmask[l] & m) ? 0 : 4);
          s0 += static_cast<float>(qv) * xp[x_off++];
        }
        const float dl1 = d_all * static_cast<float>(static_cast<int>(scales[is++]) - 32);
        float s1 = 0.0f;
        for (int l = 0; l < 16; ++l) {
          const int qv =
              static_cast<int>((q[l + 16] >> shift) & 3U) - ((blk.hmask[l + 16] & m) ? 0 : 4);
          s1 += static_cast<float>(qv) * xp[x_off++];
        }
        total += dl0 * s0 + dl1 * s1;
        shift += 2;
        m = static_cast<uint8_t>(m << 1U);
      }
    }
  }
  return strata::common::sanitize_finite_f32(total);
}

[[nodiscard]] inline float dot_q4_0_f32_nta(std::span<const BlockQ4_0> w_row,
                                            std::span<const float> x_fp32) noexcept {
  const size_t nb = w_row.size();
  if (nb == 0 || x_fp32.size() != nb * 32U) return 0.0f;
  float total = 0.0f;

  const auto* base_bytes = reinterpret_cast<const uint8_t*>(w_row.data());
  const size_t total_bytes = nb * sizeof(BlockQ4_0);
  for (size_t b = 0; b < nb; ++b) {
    strata::common::prefetch_nta_bounds_checked(
        base_bytes, (b + 4U) * sizeof(BlockQ4_0), total_bytes);
    const BlockQ4_0& blk = w_row[b];
    const float d = strata::common::sanitize_finite_f32(strata::quant::fp16_to_fp32(blk.d));
    const float* xp = x_fp32.data() + b * 32U;

    float acc = 0.0f;
    for (uint32_t j = 0; j < 16U; ++j) {
      const float q0 = static_cast<float>(static_cast<int>(blk.qs[j] & 0x0FU) - 8);
      const float q1 = static_cast<float>(static_cast<int>((blk.qs[j] >> 4U) & 0x0FU) - 8);
      acc += q0 * xp[j] + q1 * xp[j + 16U];
    }
    total += d * acc;
  }
  return strata::common::sanitize_finite_f32(total);
}

// ============================================================================
// Zen 5 Row-Tiled Offload Runner (Reuses StaticThreadPool & Ryzen 7 9700X Plan)
// Designed for Glimmer hidden=6656 / FFN=19968 and mmproj Q4_K_M CPU execution
// (avoids MoE ZeroCopyMoeMailboxSlot's kMaxHiddenDim=4096 limit).
// ============================================================================
class Zen5RowTiledOffloadRunner {
 public:
  explicit Zen5RowTiledOffloadRunner(bool is_win11 = false, uint32_t num_threads = 0u)
      : pinning_(strata::common::make_ryzen7_9700x_pinning_plan()),
        spin_policy_(strata::common::plan_zen5_adaptive_spin(is_win11)),
        pool_(num_threads == 0u ? pinning_.worker_core_count : num_threads) {}

  void gemv_q4k_f32(const BlockQ4K* w_rows,
                    std::size_t n_out,
                    std::size_t n_in,
                    std::span<const float> x_fp32,
                    std::span<float> y_out) {
    if (w_rows == nullptr || n_out == 0 || n_in == 0 || (n_in % 256U) != 0 ||
        x_fp32.size() != n_in || y_out.size() < n_out) {
      return;
    }
    const std::size_t blocks_per_row = n_in / 256U;
    const std::size_t row_bytes = blocks_per_row * sizeof(BlockQ4K);
    const std::size_t tile = strata::common::compute_l3_row_tile(
        row_bytes, n_in * sizeof(float), pool_.num_threads());
    (void)tile;

    pool_.parallel_for_static(static_cast<uint32_t>(n_out), [&](std::size_t r_beg, std::size_t r_end) {
      for (std::size_t r = r_beg; r < r_end; ++r) {
        const std::span<const BlockQ4K> row(w_rows + r * blocks_per_row, blocks_per_row);
        y_out[r] = dot_q4k_f32_nta(row, x_fp32);
      }
    });
  }

  void gemv_q3k_f32(const BlockQ3K* w_rows,
                    std::size_t n_out,
                    std::size_t n_in,
                    std::span<const float> x_fp32,
                    std::span<float> y_out) {
    if (w_rows == nullptr || n_out == 0 || n_in == 0 || (n_in % 256U) != 0 ||
        x_fp32.size() != n_in || y_out.size() < n_out) {
      return;
    }
    const std::size_t blocks_per_row = n_in / 256U;
    pool_.parallel_for_static(static_cast<uint32_t>(n_out), [&](std::size_t r_beg, std::size_t r_end) {
      for (std::size_t r = r_beg; r < r_end; ++r) {
        const std::span<const BlockQ3K> row(w_rows + r * blocks_per_row, blocks_per_row);
        y_out[r] = dot_q3k_f32_nta(row, x_fp32);
      }
    });
  }

  static void combine_gpu_cpu_streams(const float* shared_out,
                                      const float* gpu_hot_out,
                                      const float* cpu_cold_out,
                                      float* dst,
                                      std::size_t hidden_dim) noexcept {
    strata::common::deterministic_reduce_layer_outputs(
        shared_out, gpu_hot_out, cpu_cold_out, dst, hidden_dim);
  }

  [[nodiscard]] uint32_t worker_threads() const noexcept { return pool_.num_threads(); }
  [[nodiscard]] const strata::common::Zen5CorePinningPlan& pinning_plan() const noexcept {
    return pinning_;
  }
  [[nodiscard]] const strata::common::Zen5AdaptiveSpinPolicy& spin_policy() const noexcept {
    return spin_policy_;
  }

 private:
  strata::common::Zen5CorePinningPlan pinning_;
  strata::common::Zen5AdaptiveSpinPolicy spin_policy_;
  strata::common::StaticThreadPool pool_;
};

}  // namespace strata::glimmer::offload
