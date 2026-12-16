#pragma once

#include "strata/common/rdna3_wave32_primitives.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace strata::kernels::r21 {

using strata::common::kWave32Size;
inline constexpr std::uint32_t kMaxSpecWindow = 6U;
inline constexpr std::uint32_t kDefaultGdnLayers = 30U;
inline constexpr std::uint32_t kDefaultGdnHeads = 32U;
inline constexpr std::uint32_t kDefaultHeadDimK = 128U;
inline constexpr std::uint32_t kDefaultHeadDimV = 128U;
inline constexpr std::size_t kLdsAlignmentBytes = 16U;

/// Explicit default-OFF runtime configuration for R21 Lane 01 GDN state VGPR fusion.
/// Callers must opt in explicitly via struct fields; no implicit environment reads exist.
struct GdnStateVgprFusionConfig {
  bool enabled = false;
  bool precompute_step_gates = true;
  std::uint32_t max_window_tokens = kMaxSpecWindow;
  std::uint32_t wave_size = kWave32Size;
};

/// 16-byte aligned LDS staging contract for per-step scalar decay and beta values.
/// Holds up to kMaxSpecWindow (6) steps padded to a multiple of 16 bytes.
struct alignas(16) GdnStepGateCacheLds {
  std::array<float, 8> decay{};
  std::array<float, 8> beta{};
  std::uint32_t num_steps = 0U;
  std::uint32_t committed_steps = 0U;
  std::uint32_t pad0 = 0U;
  std::uint32_t pad1 = 0U;
};

static_assert(alignof(GdnStepGateCacheLds) == kLdsAlignmentBytes,
              "GdnStepGateCacheLds must enforce 16-byte LDS alignment.");
static_assert(sizeof(GdnStepGateCacheLds) % kLdsAlignmentBytes == 0U,
              "GdnStepGateCacheLds size must be a multiple of 16 bytes.");

/// 16-byte aligned LDS/VGPR tile staging contract for a single column of S_t
/// (up to 128 FP32 elements = 4 VGPRs/lane across Wave32).
struct alignas(16) GdnStateColumnTileLds {
  std::array<float, kDefaultHeadDimK> state_col{};
};

static_assert(alignof(GdnStateColumnTileLds) == kLdsAlignmentBytes,
              "GdnStateColumnTileLds must enforce 16-byte LDS alignment.");
static_assert(sizeof(GdnStateColumnTileLds) % kLdsAlignmentBytes == 0U,
              "GdnStateColumnTileLds size must be a multiple of 16 bytes.");

/// Shape parameters for a single GDN layer decode window.
struct GdnWindowShape {
  std::uint32_t num_heads = kDefaultGdnHeads;
  std::uint32_t d_k = kDefaultHeadDimK;
  std::uint32_t d_v = kDefaultHeadDimV;
  std::uint32_t window_steps = 1U;     // T in [1, kMaxSpecWindow]
  std::uint32_t accepted_steps = 1U;   // Commit point in [0, T]
};

/// Non-owning view over multi-step GDN decode inputs.
/// Layouts:
/// - q: [T, H, d_k]
/// - k: [T, H, d_k]
/// - v: [T, H, d_v]
/// - log_decay: [T, H]  (g_t scalar per step and head; decay_t = exp(g_t))
/// - beta_logit: [T, H] (raw logit per step and head; beta_t = sigmoid(beta_logit))
struct GdnWindowInputs {
  std::span<const float> q;
  std::span<const float> k;
  std::span<const float> v;
  std::span<const float> log_decay;
  std::span<const float> beta_logit;
};

/// Exact traffic and transcendental operation accounting for a GDN window execution.
struct GdnFusionMetrics {
  std::uint64_t dram_state_read_bytes = 0U;
  std::uint64_t dram_state_write_bytes = 0U;
  std::uint64_t baseline_dram_state_read_bytes = 0U;
  std::uint64_t baseline_dram_state_write_bytes = 0U;
  std::uint64_t eliminated_dram_bytes = 0U;

  std::uint64_t exp_ops_executed = 0U;
  std::uint64_t sigmoid_ops_executed = 0U;
  std::uint64_t baseline_exp_ops = 0U;
  std::uint64_t baseline_sigmoid_ops = 0U;
  std::uint64_t eliminated_exp_ops = 0U;
  std::uint64_t eliminated_sigmoid_ops = 0U;

  std::uint32_t steps_executed = 0U;
  std::uint32_t committed_steps = 0U;
  bool used_vgpr_fusion = false;
};

namespace detail {

[[nodiscard]] inline float compute_decay_fp32(float log_decay) noexcept {
  return std::exp(log_decay);
}

[[nodiscard]] inline float compute_sigmoid_fp32(float logit) noexcept {
  return 1.0f / (1.0f + std::exp(-logit));
}

inline void validate_window_args(const GdnWindowShape& shape,
                                 const GdnWindowInputs& inputs,
                                 std::span<const float> state_in,
                                 std::span<float> state_commit_out,
                                 std::span<float> y_out,
                                 std::uint32_t max_window_tokens) {
  if (shape.num_heads == 0U || shape.d_k == 0U || shape.d_v == 0U) {
    throw std::invalid_argument("GdnWindowShape dimensions must be non-zero.");
  }
  if (shape.window_steps == 0U || shape.window_steps > max_window_tokens ||
      shape.window_steps > kMaxSpecWindow) {
    throw std::invalid_argument("GdnWindowShape::window_steps out of supported range.");
  }
  if (shape.accepted_steps > shape.window_steps) {
    throw std::invalid_argument("GdnWindowShape::accepted_steps cannot exceed window_steps.");
  }

  const std::size_t t = shape.window_steps;
  const std::size_t h = shape.num_heads;
  const std::size_t dk = shape.d_k;
  const std::size_t dv = shape.d_v;

  const std::size_t qk_size = t * h * dk;
  const std::size_t v_size = t * h * dv;
  const std::size_t gate_size = t * h;
  const std::size_t state_size = h * dk * dv;

  if (inputs.q.size() != qk_size || inputs.k.size() != qk_size) {
    throw std::invalid_argument("GdnWindowInputs q/k span size mismatch.");
  }
  if (inputs.v.size() != v_size || y_out.size() != v_size) {
    throw std::invalid_argument("GdnWindowInputs v or y_out span size mismatch.");
  }
  if (inputs.log_decay.size() != gate_size || inputs.beta_logit.size() != gate_size) {
    throw std::invalid_argument("GdnWindowInputs log_decay/beta_logit span size mismatch.");
  }
  if (state_in.size() != state_size || state_commit_out.size() != state_size) {
    throw std::invalid_argument("Gdn state span size mismatch.");
  }
}

/// Exact single-column FP32 GDN recurrence update.
/// Both unfused and VGPR-fused paths invoke this exact operation sequence so FP32
/// rounding order is identical (0 ULP, Delta-KLD = 0.0).
[[nodiscard]] inline float apply_gdn_column_step_fp32(
    float* state_col,
    const float* q_step,
    const float* k_step,
    float v_scalar,
    float decay,
    float beta,
    std::uint32_t d_k) noexcept {
  for (std::uint32_t i = 0U; i < d_k; ++i) {
    state_col[i] = state_col[i] * decay;
  }

  float kv_mem = 0.0f;
  for (std::uint32_t i = 0U; i < d_k; ++i) {
    kv_mem = kv_mem + (state_col[i] * k_step[i]);
  }

  const float delta = (v_scalar - kv_mem) * beta;
  for (std::uint32_t i = 0U; i < d_k; ++i) {
    state_col[i] = state_col[i] + (k_step[i] * delta);
  }

  float y_val = 0.0f;
  for (std::uint32_t i = 0U; i < d_k; ++i) {
    y_val = y_val + (state_col[i] * q_step[i]);
  }
  return y_val;
}

}  // namespace detail

/// Unfused step-by-step global-memory GDN recurrence reference.
/// Models the baseline kernel behavior: for every step t = 0..T-1, reads the full
/// recurrent state S_t from global memory, recomputes exp/sigmoid per column j,
/// emits y_t, and writes the full updated state back to global memory.
/// Supports partial-accept rollback (accepted_steps < window_steps) by committing
/// the state snapshot at accepted_steps.
inline GdnFusionMetrics run_gdn_window_unfused_reference(
    const GdnWindowShape& shape,
    const GdnWindowInputs& inputs,
    std::span<const float> state_in,
    std::span<float> state_commit_out,
    std::span<float> y_out) {
  detail::validate_window_args(shape, inputs, state_in, state_commit_out, y_out, kMaxSpecWindow);

  const std::size_t h_count = shape.num_heads;
  const std::size_t dk = shape.d_k;
  const std::size_t dv = shape.d_v;
  const std::size_t state_elems = h_count * dk * dv;
  const std::uint64_t state_bytes = static_cast<std::uint64_t>(state_elems) * sizeof(float);

  // Global-memory working buffer simulating full DRAM read/write per step.
  std::vector<float> global_state(state_in.begin(), state_in.end());
  if (shape.accepted_steps == 0U) {
    std::copy(state_in.begin(), state_in.end(), state_commit_out.begin());
  }

  std::vector<float> col_scratch(dk, 0.0f);

  std::uint64_t dram_reads = 0U;
  std::uint64_t dram_writes = 0U;
  std::uint64_t exp_ops = 0U;
  std::uint64_t sigmoid_ops = 0U;

  for (std::uint32_t t = 0U; t < shape.window_steps; ++t) {
    // Each unfused step reads S_{t} from DRAM and writes S_{t+1} back to DRAM.
    dram_reads += state_bytes;
    dram_writes += state_bytes;

    for (std::uint32_t h = 0U; h < shape.num_heads; ++h) {
      const std::size_t gate_idx = static_cast<std::size_t>(t) * h_count + h;
      const float g_t = inputs.log_decay[gate_idx];
      const float b_logit_t = inputs.beta_logit[gate_idx];

      const float* q_ptr = inputs.q.data() + (static_cast<std::size_t>(t) * h_count + h) * dk;
      const float* k_ptr = inputs.k.data() + (static_cast<std::size_t>(t) * h_count + h) * dk;
      const float* v_ptr = inputs.v.data() + (static_cast<std::size_t>(t) * h_count + h) * dv;
      float* y_ptr = y_out.data() + (static_cast<std::size_t>(t) * h_count + h) * dv;

      const std::size_t head_state_base = static_cast<std::size_t>(h) * dk * dv;

      for (std::uint32_t j = 0U; j < shape.d_v; ++j) {
        // Baseline recomputes exp/sigmoid per state column.
        const float decay = detail::compute_decay_fp32(g_t);
        const float beta = detail::compute_sigmoid_fp32(b_logit_t);
        ++exp_ops;
        ++sigmoid_ops;

        // Column j is stored contiguously as [h, j, i] for coalesced access.
        const std::size_t col_offset = head_state_base + static_cast<std::size_t>(j) * dk;
        for (std::uint32_t i = 0U; i < shape.d_k; ++i) {
          col_scratch[i] = global_state[col_offset + i];
        }

        y_ptr[j] = detail::apply_gdn_column_step_fp32(
            col_scratch.data(), q_ptr, k_ptr, v_ptr[j], decay, beta, shape.d_k);

        for (std::uint32_t i = 0U; i < shape.d_k; ++i) {
          global_state[col_offset + i] = col_scratch[i];
        }
      }
    }

    if (t + 1U == shape.accepted_steps) {
      std::copy(global_state.begin(), global_state.end(), state_commit_out.begin());
    }
  }

  GdnFusionMetrics metrics{};
  metrics.dram_state_read_bytes = dram_reads;
  metrics.dram_state_write_bytes = dram_writes;
  metrics.baseline_dram_state_read_bytes = dram_reads;
  metrics.baseline_dram_state_write_bytes = dram_writes;
  metrics.eliminated_dram_bytes = 0U;
  metrics.exp_ops_executed = exp_ops;
  metrics.sigmoid_ops_executed = sigmoid_ops;
  metrics.baseline_exp_ops = exp_ops;
  metrics.baseline_sigmoid_ops = sigmoid_ops;
  metrics.eliminated_exp_ops = 0U;
  metrics.eliminated_sigmoid_ops = 0U;
  metrics.steps_executed = shape.window_steps;
  metrics.committed_steps = shape.accepted_steps;
  metrics.used_vgpr_fusion = false;
  return metrics;
}

/// Multi-step GDN recurrent state VGPR fuser.
/// Loads initial state S_0 ONCE into register/tile storage, precomputes per-step
/// scalar decay/beta into the 16-byte aligned LDS cache once per (head, step),
/// executes t = 0..T-1 in exact FP32 order, emits all y_t outputs, and writes back
/// ONLY the final committed state S_commit (supporting partial-accept rollback).
class GdnStateVgprFuser {
 public:
  explicit GdnStateVgprFuser(GdnStateVgprFusionConfig config = {}) noexcept
      : config_(config) {}

  [[nodiscard]] const GdnStateVgprFusionConfig& config() const noexcept { return config_; }

  [[nodiscard]] GdnFusionMetrics execute(
      const GdnWindowShape& shape,
      const GdnWindowInputs& inputs,
      std::span<const float> state_in,
      std::span<float> state_commit_out,
      std::span<float> y_out) const {
    detail::validate_window_args(
        shape, inputs, state_in, state_commit_out, y_out, config_.max_window_tokens);

    if (!config_.enabled) {
      return run_gdn_window_unfused_reference(shape, inputs, state_in, state_commit_out, y_out);
    }

    const std::size_t h_count = shape.num_heads;
    const std::size_t dk = shape.d_k;
    const std::size_t dv = shape.d_v;
    const std::size_t state_elems = h_count * dk * dv;
    const std::uint64_t state_bytes = static_cast<std::uint64_t>(state_elems) * sizeof(float);

    std::uint64_t exp_ops = 0U;
    std::uint64_t sigmoid_ops = 0U;

    // Register/tile column buffer reused across columns (for d_k <= 128 uses aligned tile).
    GdnStateColumnTileLds aligned_tile{};
    GdnStateColumnTileLds aligned_commit_tile{};
    std::vector<float> dynamic_tile;
    std::vector<float> dynamic_commit_tile;
    float* vgpr_col = aligned_tile.state_col.data();
    float* commit_col = aligned_commit_tile.state_col.data();
    if (dk > kDefaultHeadDimK) {
      dynamic_tile.resize(dk, 0.0f);
      dynamic_commit_tile.resize(dk, 0.0f);
      vgpr_col = dynamic_tile.data();
      commit_col = dynamic_commit_tile.data();
    }

    for (std::uint32_t h = 0U; h < shape.num_heads; ++h) {
      // Precompute per-step scalar decay and beta ONCE per head in aligned LDS cache.
      GdnStepGateCacheLds gate_cache{};
      gate_cache.num_steps = shape.window_steps;
      gate_cache.committed_steps = shape.accepted_steps;

      if (config_.precompute_step_gates) {
        for (std::uint32_t t = 0U; t < shape.window_steps; ++t) {
          const std::size_t gate_idx = static_cast<std::size_t>(t) * h_count + h;
          gate_cache.decay[t] = detail::compute_decay_fp32(inputs.log_decay[gate_idx]);
          gate_cache.beta[t] = detail::compute_sigmoid_fp32(inputs.beta_logit[gate_idx]);
          ++exp_ops;
          ++sigmoid_ops;
        }
      }

      const std::size_t head_state_base = static_cast<std::size_t>(h) * dk * dv;

      for (std::uint32_t j = 0U; j < shape.d_v; ++j) {
        const std::size_t col_offset = head_state_base + static_cast<std::size_t>(j) * dk;

        // Single global-memory load of S_0 column j into VGPR tile.
        for (std::uint32_t i = 0U; i < shape.d_k; ++i) {
          vgpr_col[i] = state_in[col_offset + i];
        }

        if (shape.accepted_steps == 0U) {
          for (std::uint32_t i = 0U; i < shape.d_k; ++i) {
            commit_col[i] = vgpr_col[i];
          }
        }

        // Fuse t = 0..T-1 entirely in registers with zero intermediate DRAM traffic.
        for (std::uint32_t t = 0U; t < shape.window_steps; ++t) {
          float decay = 0.0f;
          float beta = 0.0f;
          if (config_.precompute_step_gates) {
            decay = gate_cache.decay[t];
            beta = gate_cache.beta[t];
          } else {
            const std::size_t gate_idx = static_cast<std::size_t>(t) * h_count + h;
            decay = detail::compute_decay_fp32(inputs.log_decay[gate_idx]);
            beta = detail::compute_sigmoid_fp32(inputs.beta_logit[gate_idx]);
            ++exp_ops;
            ++sigmoid_ops;
          }

          const float* q_ptr = inputs.q.data() + (static_cast<std::size_t>(t) * h_count + h) * dk;
          const float* k_ptr = inputs.k.data() + (static_cast<std::size_t>(t) * h_count + h) * dk;
          const float v_scalar = inputs.v[(static_cast<std::size_t>(t) * h_count + h) * dv + j];
          float& y_ref = y_out[(static_cast<std::size_t>(t) * h_count + h) * dv + j];

          y_ref = detail::apply_gdn_column_step_fp32(
              vgpr_col, q_ptr, k_ptr, v_scalar, decay, beta, shape.d_k);

          // Capture S_commit in registers if partial-accept rollback ends at step t+1.
          if (t + 1U == shape.accepted_steps && shape.accepted_steps < shape.window_steps) {
            for (std::uint32_t i = 0U; i < shape.d_k; ++i) {
              commit_col[i] = vgpr_col[i];
            }
          }
        }

        // Single global-memory store of S_commit column j.
        const float* final_col =
            (shape.accepted_steps == shape.window_steps) ? vgpr_col : commit_col;
        for (std::uint32_t i = 0U; i < shape.d_k; ++i) {
          state_commit_out[col_offset + i] = final_col[i];
        }
      }
    }

    const std::uint64_t baseline_reads = state_bytes * shape.window_steps;
    const std::uint64_t baseline_writes = state_bytes * shape.window_steps;
    const std::uint64_t fused_reads = state_bytes;
    const std::uint64_t fused_writes = state_bytes;
    const std::uint64_t baseline_transcendentals =
        static_cast<std::uint64_t>(shape.window_steps) * shape.num_heads * shape.d_v;

    GdnFusionMetrics metrics{};
    metrics.dram_state_read_bytes = fused_reads;
    metrics.dram_state_write_bytes = fused_writes;
    metrics.baseline_dram_state_read_bytes = baseline_reads;
    metrics.baseline_dram_state_write_bytes = baseline_writes;
    metrics.eliminated_dram_bytes =
        (baseline_reads + baseline_writes) - (fused_reads + fused_writes);
    metrics.exp_ops_executed = exp_ops;
    metrics.sigmoid_ops_executed = sigmoid_ops;
    metrics.baseline_exp_ops = baseline_transcendentals;
    metrics.baseline_sigmoid_ops = baseline_transcendentals;
    metrics.eliminated_exp_ops = baseline_transcendentals - exp_ops;
    metrics.eliminated_sigmoid_ops = baseline_transcendentals - sigmoid_ops;
    metrics.steps_executed = shape.window_steps;
    metrics.committed_steps = shape.accepted_steps;
    metrics.used_vgpr_fusion = true;
    return metrics;
  }

  /// Analytical 30-layer (or arbitrary L-layer) projection for RX 7800 XT bandwidth modeling.
  [[nodiscard]] static GdnFusionMetrics project_model_savings(
      std::uint32_t num_gdn_layers,
      std::uint32_t num_heads,
      std::uint32_t d_k,
      std::uint32_t d_v,
      std::uint32_t window_steps,
      std::uint32_t accepted_steps) noexcept {
    const std::uint64_t state_bytes_all_layers =
        static_cast<std::uint64_t>(num_gdn_layers) * num_heads * d_k * d_v * sizeof(float);
    const std::uint64_t baseline_reads = state_bytes_all_layers * window_steps;
    const std::uint64_t baseline_writes = state_bytes_all_layers * window_steps;
    const std::uint64_t fused_reads = state_bytes_all_layers;
    const std::uint64_t fused_writes = state_bytes_all_layers;

    const std::uint64_t baseline_ops =
        static_cast<std::uint64_t>(num_gdn_layers) * window_steps * num_heads * d_v;
    const std::uint64_t fused_ops =
        static_cast<std::uint64_t>(num_gdn_layers) * window_steps * num_heads;

    GdnFusionMetrics m{};
    m.dram_state_read_bytes = fused_reads;
    m.dram_state_write_bytes = fused_writes;
    m.baseline_dram_state_read_bytes = baseline_reads;
    m.baseline_dram_state_write_bytes = baseline_writes;
    m.eliminated_dram_bytes = (baseline_reads + baseline_writes) - (fused_reads + fused_writes);
    m.exp_ops_executed = fused_ops;
    m.sigmoid_ops_executed = fused_ops;
    m.baseline_exp_ops = baseline_ops;
    m.baseline_sigmoid_ops = baseline_ops;
    m.eliminated_exp_ops = baseline_ops - fused_ops;
    m.eliminated_sigmoid_ops = baseline_ops - fused_ops;
    m.steps_executed = window_steps;
    m.committed_steps = accepted_steps;
    m.used_vgpr_fusion = true;
    return m;
  }

 private:
  GdnStateVgprFusionConfig config_;
};

/// Utility checking bit-exact FP32 parity (zero ULP difference, matching NaN/signed-zero bits).
[[nodiscard]] inline bool is_bit_exact_fp32(std::span<const float> a,
                                            std::span<const float> b) noexcept {
  if (a.size() != b.size()) {
    return false;
  }
  for (std::size_t i = 0U; i < a.size(); ++i) {
    if (std::bit_cast<std::uint32_t>(a[i]) != std::bit_cast<std::uint32_t>(b[i])) {
      return false;
    }
  }
  return true;
}

}  // namespace strata::kernels::r21
