#pragma once

#include "strata/common/rdna3_wave32_primitives.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define STRATA_R22_HD __host__ __device__
#else
#define STRATA_R22_HD
#endif

namespace strata::kernels::r22 {

// Target hardware constants: AMD Radeon RX 7800 XT (gfx1101, RDNA3)
using strata::common::kWave32Size;
inline constexpr std::uint32_t kComputeUnits = 60U;
inline constexpr std::uint64_t kMallCacheBytes = 64ULL * 1024ULL * 1024ULL;
inline constexpr std::size_t kLdsAlignmentBytes = 16U;

// GDN causal depthwise Conv1d + speculative ring-buffer constants
inline constexpr std::uint32_t kConvKernelSize = 4U;
inline constexpr std::uint32_t kConvHistoryLen = kConvKernelSize - 1U;  // 3 slots
inline constexpr std::uint32_t kMaxSpecWindow = 6U;                     // Supports T in {1, 3, 4, 6}
inline constexpr std::uint32_t kRingCapacity = 16U;                     // Power-of-two >= 3 + 6 = 9
inline constexpr std::uint32_t kRingMask = kRingCapacity - 1U;          // 15
inline constexpr std::uint32_t kDefaultGdnLayers = 30U;
inline constexpr std::uint32_t kDefaultDInner = 4096U;

static_assert((kRingCapacity & kRingMask) == 0U,
              "kRingCapacity must be a power of two.");
static_assert(kRingCapacity >= (kConvHistoryLen + kMaxSpecWindow),
              "Ring buffer must hold committed history + max speculative window without aliasing.");

// Default-OFF opt-in environment variable name (never cached in static const).
inline constexpr const char* kEnvGdnConv1dRingFuse = "STRATA_R22_GDN_CONV1D_RING_FUSE";

/// Explicit default-OFF runtime configuration for R22 Lane 02.
struct GdnConv1dRingFuseConfig {
  bool enabled = false;  // Hard invariant: default-OFF opt-in
  std::uint32_t max_window_tokens = kMaxSpecWindow;
  std::uint32_t wave_size = kWave32Size;
};

static_assert(!GdnConv1dRingFuseConfig{}.enabled,
              "R22 L02 GDN Conv1d+SiLU+Ring fusion must default to OFF.");

/// Safe parser for opt-in boolean flag strings without raw numeric conversions.
[[nodiscard]] inline bool parse_opt_in_flag_value(const char* raw_value) noexcept {
  if (raw_value == nullptr) {
    return false;
  }
  const std::string_view sv(raw_value);
  return sv == "1" || sv == "true" || sv == "TRUE" || sv == "on" || sv == "ON" ||
         sv == "yes" || sv == "YES";
}

/// Dynamic opt-in configuration loader reading STRATA_R22_GDN_CONV1D_RING_FUSE on demand.
[[nodiscard]] inline GdnConv1dRingFuseConfig load_gdn_conv1d_ring_fuse_config() noexcept {
  GdnConv1dRingFuseConfig cfg{};
  const char* env_val = std::getenv(kEnvGdnConv1dRingFuse);
  cfg.enabled = parse_opt_in_flag_value(env_val);
  return cfg;
}

/// 16-byte aligned LDS staging tile for Conv1d weights [4][32] and bias [32].
struct alignas(16) GdnConv1dWeightTileLds {
  std::array<std::array<float, kWave32Size>, kConvKernelSize> weights{};
  std::array<float, kWave32Size> bias{};
};

static_assert(alignof(GdnConv1dWeightTileLds) == kLdsAlignmentBytes,
              "GdnConv1dWeightTileLds must enforce 16-byte LDS alignment.");
static_assert(sizeof(GdnConv1dWeightTileLds) % kLdsAlignmentBytes == 0U,
              "GdnConv1dWeightTileLds size must be a multiple of 16 bytes.");

/// 16-byte aligned LDS staging tile for ring-buffer history + speculative tokens
/// across a single Wave32 channel tile (32 channels).
struct alignas(16) GdnConv1dRingTileLds {
  static constexpr std::uint32_t kPaddedSlots = 12U;  // >= 3 + 6, multiple of 4
  std::array<std::array<float, kWave32Size>, kPaddedSlots> ring_window{};
  std::uint32_t committed_write_pos = 0U;
  std::uint32_t window_steps = 0U;
  std::uint32_t accepted_steps = 0U;
  std::uint32_t pad0 = 0U;
};

static_assert(alignof(GdnConv1dRingTileLds) == kLdsAlignmentBytes,
              "GdnConv1dRingTileLds must enforce 16-byte LDS alignment.");
static_assert(sizeof(GdnConv1dRingTileLds) % kLdsAlignmentBytes == 0U,
              "GdnConv1dRingTileLds size must be a multiple of 16 bytes.");

/// Shape parameters for a single GDN layer Conv1d + SiLU speculative window.
struct GdnConv1dWindowShape {
  std::uint32_t d_inner = kDefaultDInner;
  std::uint32_t kernel_size = kConvKernelSize;
  std::uint32_t window_steps = 1U;    // T in [1, kMaxSpecWindow]
  std::uint32_t accepted_steps = 1U;  // Commit point in [0, T]
  bool has_bias = true;
};

/// Ring-buffer state for one GDN layer.
/// Physical layout: [kRingCapacity, d_inner] (row-major by ring slot).
/// Logical history slots prior to a window at write_pos W are:
///   h[0] = data[(W - 3) & kRingMask, c]  (oldest)
///   h[1] = data[(W - 2) & kRingMask, c]
///   h[2] = data[(W - 1) & kRingMask, c]  (most recent)
/// Speculative step t writes x[t, c] into slot (W + t) & kRingMask.
/// Because kRingCapacity (16) >= 3 + 6 (9), writing steps 0..T-1 never clobbers
/// committed history slots (W - 3)..(W - 1), enabling exact O(1) rollback:
///   write_pos = (committed_write_pos + accepted_steps) & kRingMask.
struct GdnConv1dRingState {
  std::uint32_t d_inner = 0U;
  std::uint32_t write_pos = 0U;  // Always in [0, kRingCapacity - 1]
  std::vector<float> slots;      // Size: kRingCapacity * d_inner

  void init_from_linear_history(std::uint32_t channels,
                                std::span<const float> linear_history_3xd,
                                std::uint32_t initial_write_pos = kConvHistoryLen) {
    if (channels == 0U) {
      throw std::invalid_argument("GdnConv1dRingState: channels must be non-zero.");
    }
    if (linear_history_3xd.size() != static_cast<std::size_t>(kConvHistoryLen) * channels) {
      throw std::invalid_argument("GdnConv1dRingState: linear_history size mismatch.");
    }
    d_inner = channels;
    write_pos = initial_write_pos & kRingMask;
    slots.assign(static_cast<std::size_t>(kRingCapacity) * channels, 0.0f);
    for (std::uint32_t k = 0U; k < kConvHistoryLen; ++k) {
      const std::uint32_t slot = (write_pos + kRingCapacity - (kConvHistoryLen - k)) & kRingMask;
      const float* src = linear_history_3xd.data() + static_cast<std::size_t>(k) * channels;
      float* dst = slots.data() + static_cast<std::size_t>(slot) * channels;
      std::copy(src, src + channels, dst);
    }
  }

  /// Extract the 3 active logical history slots [3, d_inner] in chronological order.
  void extract_linear_history(std::span<float> linear_out_3xd) const {
    if (linear_out_3xd.size() != static_cast<std::size_t>(kConvHistoryLen) * d_inner) {
      throw std::invalid_argument("GdnConv1dRingState: linear_out size mismatch.");
    }
    for (std::uint32_t k = 0U; k < kConvHistoryLen; ++k) {
      const std::uint32_t slot = (write_pos + kRingCapacity - (kConvHistoryLen - k)) & kRingMask;
      const float* src = slots.data() + static_cast<std::size_t>(slot) * d_inner;
      float* dst = linear_out_3xd.data() + static_cast<std::size_t>(k) * d_inner;
      std::copy(src, src + d_inner, dst);
    }
  }
};

/// Checkpoint token captured before executing a speculative window.
struct GdnConv1dRollbackCheckpoint {
  std::uint32_t committed_write_pos = 0U;
  std::uint32_t window_steps = 0U;
};

/// Exact O(1) ring-buffer rollback / commit after speculative verification.
/// Zero DRAM reads, zero DRAM writes, zero element copies.
inline void commit_or_rollback_ring_o1(GdnConv1dRingState& ring,
                                       const GdnConv1dRollbackCheckpoint& checkpoint,
                                       std::uint32_t accepted_steps) {
  if (accepted_steps > checkpoint.window_steps) {
    throw std::invalid_argument("accepted_steps cannot exceed checkpoint.window_steps.");
  }
  ring.write_pos = (checkpoint.committed_write_pos + accepted_steps) & kRingMask;
}

/// Non-owning views over Conv1d + SiLU window inputs.
/// Layouts:
/// - x: [T, d_inner]
/// - weights: [4, d_inner] (weights[0..2] for history h0..h2, weights[3] for x[t])
/// - bias: [d_inner] (empty if shape.has_bias == false)
struct GdnConv1dWindowInputs {
  std::span<const float> x;
  std::span<const float> weights;
  std::span<const float> bias;
};

/// Exact per-layer traffic & launch accounting.
struct GdnConv1dFusionMetrics {
  // Baseline (unfused Conv1d + StateShift + SiLU + rollback snapshot)
  std::uint64_t baseline_dram_read_bytes = 0U;
  std::uint64_t baseline_dram_write_bytes = 0U;
  std::uint64_t baseline_launches = 0U;
  std::uint64_t baseline_rollback_bytes = 0U;

  // Executed path (fused when enabled, or baseline when disabled)
  std::uint64_t executed_dram_read_bytes = 0U;
  std::uint64_t executed_dram_write_bytes = 0U;
  std::uint64_t executed_launches = 0U;
  std::uint64_t executed_rollback_bytes = 0U;

  // Savings
  std::uint64_t eliminated_dram_bytes = 0U;
  std::uint64_t eliminated_launches = 0U;
  std::uint64_t eliminated_intermediate_conv_bytes = 0U;
  std::uint64_t eliminated_state_shift_bytes = 0U;
  std::uint64_t eliminated_weight_reload_bytes = 0U;

  std::uint32_t steps_executed = 0U;
  std::uint32_t committed_steps = 0U;
  bool used_ring_fusion = false;
};

/// Multi-layer (default 30 GDN layers) aggregated accounting summary.
struct GdnConv1dModelAccounting {
  std::uint32_t num_layers = kDefaultGdnLayers;
  std::uint32_t d_inner = kDefaultDInner;
  std::uint32_t window_steps = 1U;
  std::uint32_t accepted_steps = 1U;

  std::uint64_t baseline_total_dram_bytes = 0U;
  std::uint64_t fused_total_dram_bytes = 0U;
  std::uint64_t eliminated_total_dram_bytes = 0U;
  double dram_reduction_pct = 0.0;

  std::uint64_t baseline_total_launches = 0U;
  std::uint64_t fused_total_launches = 0U;
  std::uint64_t eliminated_total_launches = 0U;

  std::uint64_t ring_state_footprint_bytes = 0U;
  std::uint64_t linear_state_footprint_bytes = 0U;
  double mall_occupancy_pct = 0.0;
};

namespace detail {

/// Exact deterministic FP32 4-tap causal depthwise convolution dot product.
/// Both unfused and fused paths call this exact sequence so rounding order is
/// bit-identical (0 ULP, Delta-KLD = 0.0).
STRATA_R22_HD [[nodiscard]] inline float conv1d_dot4_fp32(
    float h0, float h1, float h2, float xt,
    float w0, float w1, float w2, float w3,
    float bias) noexcept {
  float acc = bias;
  acc = acc + (h0 * w0);
  acc = acc + (h1 * w1);
  acc = acc + (h2 * w2);
  acc = acc + (xt * w3);
  return acc;
}

/// Exact deterministic FP32 SiLU activation: x * sigmoid(x).
STRATA_R22_HD [[nodiscard]] inline float silu_fp32(float x) noexcept {
  const float sig = 1.0f / (1.0f + std::exp(-x));
  return x * sig;
}

inline void validate_conv1d_args(const GdnConv1dWindowShape& shape,
                                 const GdnConv1dWindowInputs& inputs,
                                 std::span<float> y_out,
                                 std::uint32_t max_window_tokens) {
  if (shape.d_inner == 0U) {
    throw std::invalid_argument("GdnConv1dWindowShape::d_inner must be non-zero.");
  }
  if (shape.kernel_size != kConvKernelSize) {
    throw std::invalid_argument("GdnConv1dWindowShape::kernel_size must be 4.");
  }
  if (shape.window_steps == 0U || shape.window_steps > max_window_tokens ||
      shape.window_steps > kMaxSpecWindow) {
    throw std::invalid_argument("GdnConv1dWindowShape::window_steps out of range.");
  }
  if (shape.accepted_steps > shape.window_steps) {
    throw std::invalid_argument("GdnConv1dWindowShape::accepted_steps exceeds window_steps.");
  }

  const std::size_t t = shape.window_steps;
  const std::size_t d = shape.d_inner;
  if (inputs.x.size() != t * d) {
    throw std::invalid_argument("GdnConv1dWindowInputs::x size mismatch.");
  }
  if (inputs.weights.size() != static_cast<std::size_t>(kConvKernelSize) * d) {
    throw std::invalid_argument("GdnConv1dWindowInputs::weights size mismatch.");
  }
  if (shape.has_bias && inputs.bias.size() != d) {
    throw std::invalid_argument("GdnConv1dWindowInputs::bias size mismatch.");
  }
  if (y_out.size() != t * d) {
    throw std::invalid_argument("y_out span size mismatch.");
  }
}

/// Exact byte and launch accounting model for a single GDN layer window (FP32).
///
/// Unfused baseline per step t in [0, T-1]:
///   1) Conv1d launch:
///      - Reads: 3*D (history) + 1*D (x_t) + 4*D (weights) + bias_D
///      - Writes: 1*D (intermediate conv_out_t)
///   2) State-shift launch:
///      - Reads: 2*D (h1, h2) + 1*D (x_t)
///      - Writes: 3*D (shifted h0, h1, h2)
///   3) SiLU launch:
///      - Reads: 1*D (intermediate conv_out_t)
///      - Writes: 1*D (y_t)
///   4) Speculative rollback (when T > 1):
///      - Snapshot save before window: 3*D read + 3*D write (6*D) if accepted < T,
///        or 3*D write on save + 3*D read on restore (6*D total rollback traffic).
///        For exact conservative accounting, we count snapshot save (3*D read + 3*D write)
///        whenever T > 1 and restore (3*D read + 3*D write) whenever accepted < T.
///
/// Fused R22 L02 single launch for all T steps:
///   - Reads: 3*D (initial ring history once) + T*D (x[0..T-1]) + 4*D (weights once) + bias_D (once)
///   - Writes: T*D (y[0..T-1]) + T*D (ring append slots W..W+T-1)
///   - Launches: 1
///   - Rollback: 0 bytes (O(1) scalar write_pos update)
[[nodiscard]] inline GdnConv1dFusionMetrics compute_layer_metrics(
    const GdnConv1dWindowShape& shape,
    bool fused_executed) noexcept {
  const std::uint64_t d_bytes = static_cast<std::uint64_t>(shape.d_inner) * sizeof(float);
  const std::uint64_t t = shape.window_steps;
  const std::uint64_t bias_bytes = shape.has_bias ? d_bytes : 0U;

  // Baseline per-step DRAM traffic
  const std::uint64_t base_conv_read = (3U + 1U + 4U) * d_bytes + bias_bytes;
  const std::uint64_t base_conv_write = 1U * d_bytes;
  const std::uint64_t base_shift_read = 3U * d_bytes;
  const std::uint64_t base_shift_write = 3U * d_bytes;
  const std::uint64_t base_silu_read = 1U * d_bytes;
  const std::uint64_t base_silu_write = 1U * d_bytes;

  // Rollback snapshot traffic in unfused linear state buffer:
  // When accepted < T, unfused path must restore the committed 3*D history.
  const std::uint64_t rollback_copy_bytes =
      (shape.accepted_steps < shape.window_steps) ? (6U * d_bytes) : 0U;

  const std::uint64_t base_reads =
      t * (base_conv_read + base_shift_read + base_silu_read) +
      ((shape.accepted_steps < shape.window_steps) ? (3U * d_bytes) : 0U);
  const std::uint64_t base_writes =
      t * (base_conv_write + base_shift_write + base_silu_write) +
      ((shape.accepted_steps < shape.window_steps) ? (3U * d_bytes) : 0U);
  const std::uint64_t base_launches =
      3U * t + ((shape.accepted_steps < shape.window_steps) ? 1U : 0U);

  // Fused single-launch DRAM traffic
  const std::uint64_t fused_reads = (3U + t + 4U) * d_bytes + bias_bytes;
  const std::uint64_t fused_writes = (t + t) * d_bytes;  // y_out + ring append
  const std::uint64_t fused_launches = 1U;

  GdnConv1dFusionMetrics m{};
  m.baseline_dram_read_bytes = base_reads;
  m.baseline_dram_write_bytes = base_writes;
  m.baseline_launches = base_launches;
  m.baseline_rollback_bytes = rollback_copy_bytes;
  m.steps_executed = shape.window_steps;
  m.committed_steps = shape.accepted_steps;
  m.used_ring_fusion = fused_executed;

  if (fused_executed) {
    m.executed_dram_read_bytes = fused_reads;
    m.executed_dram_write_bytes = fused_writes;
    m.executed_launches = fused_launches;
    m.executed_rollback_bytes = 0U;
    m.eliminated_dram_bytes = (base_reads + base_writes) - (fused_reads + fused_writes);
    m.eliminated_launches = base_launches - fused_launches;
    m.eliminated_intermediate_conv_bytes = 2U * t * d_bytes;
    m.eliminated_state_shift_bytes =
        (t * (base_shift_read + base_shift_write) + (t - 1U) * 3U * d_bytes + rollback_copy_bytes) -
        (t * d_bytes);
    m.eliminated_weight_reload_bytes = (t - 1U) * (4U * d_bytes + bias_bytes);
  } else {
    m.executed_dram_read_bytes = base_reads;
    m.executed_dram_write_bytes = base_writes;
    m.executed_launches = base_launches;
    m.executed_rollback_bytes = rollback_copy_bytes;
    m.eliminated_dram_bytes = 0U;
    m.eliminated_launches = 0U;
  }
  return m;
}

}  // namespace detail

/// Unfused step-by-step reference: Conv1d -> intermediate DRAM -> SiLU + linear state shift.
/// Handles partial acceptance (accepted_steps < window_steps) by committing the exact
/// linear state snapshot at accepted_steps.
inline GdnConv1dFusionMetrics run_gdn_conv1d_silu_unfused_reference(
    const GdnConv1dWindowShape& shape,
    const GdnConv1dWindowInputs& inputs,
    std::span<const float> linear_state_in_3xd,
    std::span<float> linear_state_commit_out_3xd,
    std::span<float> y_out) {
  detail::validate_conv1d_args(shape, inputs, y_out, kMaxSpecWindow);
  const std::size_t d = shape.d_inner;
  if (linear_state_in_3xd.size() != static_cast<std::size_t>(kConvHistoryLen) * d ||
      linear_state_commit_out_3xd.size() != static_cast<std::size_t>(kConvHistoryLen) * d) {
    throw std::invalid_argument("Linear Conv1d state span size mismatch.");
  }

  std::vector<float> cur_state(linear_state_in_3xd.begin(), linear_state_in_3xd.end());
  std::vector<float> conv_intermediate(d, 0.0f);

  if (shape.accepted_steps == 0U) {
    std::copy(cur_state.begin(), cur_state.end(), linear_state_commit_out_3xd.begin());
  }

  const float* w0 = inputs.weights.data() + 0U * d;
  const float* w1 = inputs.weights.data() + 1U * d;
  const float* w2 = inputs.weights.data() + 2U * d;
  const float* w3 = inputs.weights.data() + 3U * d;
  const float* bias = shape.has_bias ? inputs.bias.data() : nullptr;

  for (std::uint32_t t = 0U; t < shape.window_steps; ++t) {
    const float* xt = inputs.x.data() + static_cast<std::size_t>(t) * d;
    float* yt = y_out.data() + static_cast<std::size_t>(t) * d;

    // Step 1: Conv1d -> intermediate DRAM buffer
    for (std::size_t c = 0U; c < d; ++c) {
      const float b = (bias != nullptr) ? bias[c] : 0.0f;
      conv_intermediate[c] = detail::conv1d_dot4_fp32(
          cur_state[0U * d + c], cur_state[1U * d + c], cur_state[2U * d + c], xt[c],
          w0[c], w1[c], w2[c], w3[c], b);
    }

    // Step 2: Linear state shift in DRAM
    for (std::size_t c = 0U; c < d; ++c) {
      cur_state[0U * d + c] = cur_state[1U * d + c];
      cur_state[1U * d + c] = cur_state[2U * d + c];
      cur_state[2U * d + c] = xt[c];
    }

    // Step 3: Separate SiLU launch reading intermediate DRAM buffer
    for (std::size_t c = 0U; c < d; ++c) {
      yt[c] = detail::silu_fp32(conv_intermediate[c]);
    }

    if ((t + 1U) == shape.accepted_steps) {
      std::copy(cur_state.begin(), cur_state.end(), linear_state_commit_out_3xd.begin());
    }
  }

  return detail::compute_layer_metrics(shape, /*fused_executed=*/false);
}

/// Fused R22 L02 execution: Conv1d (k=4) + SiLU + Ring-Buffer Append + O(1) Rollback.
/// When config.enabled == false (default-OFF), executes the exact unfused fallback path
/// and updates the ring state via O(1) commit/rollback so outputs remain bit-identical.
inline GdnConv1dFusionMetrics run_gdn_conv1d_silu_ring_fused(
    const GdnConv1dRingFuseConfig& config,
    const GdnConv1dWindowShape& shape,
    const GdnConv1dWindowInputs& inputs,
    GdnConv1dRingState& ring_state,
    std::span<float> y_out) {
  detail::validate_conv1d_args(shape, inputs, y_out, config.max_window_tokens);
  const std::size_t d = shape.d_inner;
  if (ring_state.d_inner != shape.d_inner ||
      ring_state.slots.size() != static_cast<std::size_t>(kRingCapacity) * d) {
    throw std::invalid_argument("GdnConv1dRingState dimensions mismatch.");
  }

  const GdnConv1dRollbackCheckpoint checkpoint{ring_state.write_pos, shape.window_steps};

  if (!config.enabled) {
    // Default-OFF safe fallback: run unfused reference and synchronize ring state.
    std::vector<float> linear_in(static_cast<std::size_t>(kConvHistoryLen) * d, 0.0f);
    std::vector<float> linear_out(static_cast<std::size_t>(kConvHistoryLen) * d, 0.0f);
    ring_state.extract_linear_history(linear_in);
    const GdnConv1dFusionMetrics m = run_gdn_conv1d_silu_unfused_reference(
        shape, inputs, linear_in, linear_out, y_out);
    // Append accepted tokens to ring and advance write_pos in O(1).
    for (std::uint32_t t = 0U; t < shape.accepted_steps; ++t) {
      const std::uint32_t slot = (checkpoint.committed_write_pos + t) & kRingMask;
      const float* src = inputs.x.data() + static_cast<std::size_t>(t) * d;
      float* dst = ring_state.slots.data() + static_cast<std::size_t>(slot) * d;
      std::copy(src, src + d, dst);
    }
    commit_or_rollback_ring_o1(ring_state, checkpoint, shape.accepted_steps);
    return m;
  }

  // Fused single-launch Wave32 tile execution:
  // Each channel loads h0, h1, h2, w0..w3, bias ONCE into VGPRs, streams T steps
  // through Conv1d + SiLU in registers, appends x[t] into ring slot (W + t) & 15,
  // and shifts history strictly in VGPRs.
  const std::uint32_t w_base = checkpoint.committed_write_pos;
  const std::uint32_t s0 = (w_base + kRingCapacity - 3U) & kRingMask;
  const std::uint32_t s1 = (w_base + kRingCapacity - 2U) & kRingMask;
  const std::uint32_t s2 = (w_base + kRingCapacity - 1U) & kRingMask;

  const float* hist0_row = ring_state.slots.data() + static_cast<std::size_t>(s0) * d;
  const float* hist1_row = ring_state.slots.data() + static_cast<std::size_t>(s1) * d;
  const float* hist2_row = ring_state.slots.data() + static_cast<std::size_t>(s2) * d;

  const float* w0_row = inputs.weights.data() + 0U * d;
  const float* w1_row = inputs.weights.data() + 1U * d;
  const float* w2_row = inputs.weights.data() + 2U * d;
  const float* w3_row = inputs.weights.data() + 3U * d;
  const float* bias_row = shape.has_bias ? inputs.bias.data() : nullptr;

  // Process in Wave32 channel tiles mirroring gfx1101 lane layout.
  for (std::size_t tile_base = 0U; tile_base < d; tile_base += kWave32Size) {
    const std::size_t tile_len = std::min<std::size_t>(kWave32Size, d - tile_base);
    GdnConv1dWeightTileLds lds_weights{};
    for (std::size_t lane = 0U; lane < tile_len; ++lane) {
      const std::size_t c = tile_base + lane;
      lds_weights.weights[0][lane] = w0_row[c];
      lds_weights.weights[1][lane] = w1_row[c];
      lds_weights.weights[2][lane] = w2_row[c];
      lds_weights.weights[3][lane] = w3_row[c];
      lds_weights.bias[lane] = (bias_row != nullptr) ? bias_row[c] : 0.0f;
    }

    for (std::size_t lane = 0U; lane < tile_len; ++lane) {
      const std::size_t c = tile_base + lane;
      // History held in 3 VGPRs per lane across all T steps.
      float h0 = hist0_row[c];
      float h1 = hist1_row[c];
      float h2 = hist2_row[c];

      const float w0 = lds_weights.weights[0][lane];
      const float w1 = lds_weights.weights[1][lane];
      const float w2 = lds_weights.weights[2][lane];
      const float w3 = lds_weights.weights[3][lane];
      const float b = lds_weights.bias[lane];

      for (std::uint32_t t = 0U; t < shape.window_steps; ++t) {
        const float xt = inputs.x[static_cast<std::size_t>(t) * d + c];
        const float conv_val = detail::conv1d_dot4_fp32(h0, h1, h2, xt, w0, w1, w2, w3, b);
        y_out[static_cast<std::size_t>(t) * d + c] = detail::silu_fp32(conv_val);

        // Append speculative token into non-aliasing ring slot (W + t) & 15.
        const std::uint32_t dst_slot = (w_base + t) & kRingMask;
        ring_state.slots[static_cast<std::size_t>(dst_slot) * d + c] = xt;

        // Register-only shift (zero DRAM traffic).
        h0 = h1;
        h1 = h2;
        h2 = xt;
      }
    }
  }

  // Exact O(1) commit or rollback to accepted_steps.
  commit_or_rollback_ring_o1(ring_state, checkpoint, shape.accepted_steps);
  return detail::compute_layer_metrics(shape, /*fused_executed=*/true);
}

/// Compute exact 30-layer (or configurable) traffic, launch, and MALL footprint accounting.
[[nodiscard]] inline GdnConv1dModelAccounting compute_model_accounting(
    std::uint32_t num_layers,
    std::uint32_t d_inner,
    std::uint32_t window_steps,
    std::uint32_t accepted_steps,
    bool has_bias = true) noexcept {
  GdnConv1dWindowShape shape{};
  shape.d_inner = d_inner;
  shape.window_steps = window_steps;
  shape.accepted_steps = accepted_steps;
  shape.has_bias = has_bias;

  const GdnConv1dFusionMetrics per_layer = detail::compute_layer_metrics(shape, true);

  GdnConv1dModelAccounting acc{};
  acc.num_layers = num_layers;
  acc.d_inner = d_inner;
  acc.window_steps = window_steps;
  acc.accepted_steps = accepted_steps;

  acc.baseline_total_dram_bytes =
      static_cast<std::uint64_t>(num_layers) *
      (per_layer.baseline_dram_read_bytes + per_layer.baseline_dram_write_bytes);
  acc.fused_total_dram_bytes =
      static_cast<std::uint64_t>(num_layers) *
      (per_layer.executed_dram_read_bytes + per_layer.executed_dram_write_bytes);
  acc.eliminated_total_dram_bytes =
      acc.baseline_total_dram_bytes - acc.fused_total_dram_bytes;
  acc.dram_reduction_pct =
      (acc.baseline_total_dram_bytes > 0U)
          ? (100.0 * static_cast<double>(acc.eliminated_total_dram_bytes) /
             static_cast<double>(acc.baseline_total_dram_bytes))
          : 0.0;

  acc.baseline_total_launches =
      static_cast<std::uint64_t>(num_layers) * per_layer.baseline_launches;
  acc.fused_total_launches =
      static_cast<std::uint64_t>(num_layers) * per_layer.executed_launches;
  acc.eliminated_total_launches =
      acc.baseline_total_launches - acc.fused_total_launches;

  acc.ring_state_footprint_bytes =
      static_cast<std::uint64_t>(num_layers) * kRingCapacity * d_inner * sizeof(float);
  acc.linear_state_footprint_bytes =
      static_cast<std::uint64_t>(num_layers) * kConvHistoryLen * d_inner * sizeof(float);
  acc.mall_occupancy_pct =
      100.0 * static_cast<double>(acc.ring_state_footprint_bytes) /
      static_cast<double>(kMallCacheBytes);
  return acc;
}

#if defined(__HIPCC__)
/// HIP Wave32 fused kernel for AMD Radeon RX 7800 XT (gfx1101).
/// Launch grid: dim3((d_inner + 31) / 32), dim3(32).
/// Zero unchecked DPP instructions; 16-byte aligned LDS staging.
__global__ void r22_gdn_conv1d_silu_ring_fuse_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weights,
    const float* __restrict__ bias,
    float* __restrict__ ring_slots,
    float* __restrict__ y_out,
    std::uint32_t d_inner,
    std::uint32_t window_steps,
    std::uint32_t committed_write_pos,
    bool has_bias) {
  __shared__ GdnConv1dWeightTileLds lds_w;

  const std::uint32_t lane = threadIdx.x;
  const std::uint32_t c = blockIdx.x * kWave32Size + lane;
  if (c >= d_inner) {
    return;
  }

  lds_w.weights[0][lane] = weights[0U * d_inner + c];
  lds_w.weights[1][lane] = weights[1U * d_inner + c];
  lds_w.weights[2][lane] = weights[2U * d_inner + c];
  lds_w.weights[3][lane] = weights[3U * d_inner + c];
  lds_w.bias[lane] = has_bias ? bias[c] : 0.0f;

  const std::uint32_t s0 = (committed_write_pos + kRingCapacity - 3U) & kRingMask;
  const std::uint32_t s1 = (committed_write_pos + kRingCapacity - 2U) & kRingMask;
  const std::uint32_t s2 = (committed_write_pos + kRingCapacity - 1U) & kRingMask;

  float h0 = ring_slots[static_cast<std::size_t>(s0) * d_inner + c];
  float h1 = ring_slots[static_cast<std::size_t>(s1) * d_inner + c];
  float h2 = ring_slots[static_cast<std::size_t>(s2) * d_inner + c];

  const float w0 = lds_w.weights[0][lane];
  const float w1 = lds_w.weights[1][lane];
  const float w2 = lds_w.weights[2][lane];
  const float w3 = lds_w.weights[3][lane];
  const float b = lds_w.bias[lane];

  for (std::uint32_t t = 0U; t < window_steps; ++t) {
    const float xt = x[static_cast<std::size_t>(t) * d_inner + c];
    const float conv_val = detail::conv1d_dot4_fp32(h0, h1, h2, xt, w0, w1, w2, w3, b);
    y_out[static_cast<std::size_t>(t) * d_inner + c] = detail::silu_fp32(conv_val);

    const std::uint32_t dst_slot = (committed_write_pos + t) & kRingMask;
    ring_slots[static_cast<std::size_t>(dst_slot) * d_inner + c] = xt;

    h0 = h1;
    h1 = h2;
    h2 = xt;
  }
}
#endif

}  // namespace strata::kernels::r22
