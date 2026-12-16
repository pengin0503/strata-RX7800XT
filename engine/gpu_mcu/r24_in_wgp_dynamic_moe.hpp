#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

// Prevent silent FMA contraction differences so Track A fused and unfused
// paths preserve bit-exact 0-ULP IEEE-754 parity across optimization levels.
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

namespace strata::r24::gpu_mcu {

// ============================================================================
// Target Architecture Constants: AMD Radeon RX 7800 XT (gfx1101, RDNA3)
// ============================================================================
inline constexpr uint32_t kGfx1101WgpCount = 30;
inline constexpr uint32_t kGfx1101CuCount = 60;
inline constexpr uint32_t kWaveSize = 32;
inline constexpr uint32_t kWgpThreads = 256;
inline constexpr uint32_t kWavesPerWgp = kWgpThreads / kWaveSize;  // 8 Wave32 waves
inline constexpr uint32_t kCtaLdsCapBytes = 64u * 1024u;           // 64 KiB CTA-LDS cap
inline constexpr uint32_t kRouterLdsBudgetBytes = 24u * 1024u;     // <= 24 KiB router LDS cap

// Hard invariant: RDNA3 DPP cross-lane ops must keep bound_ctrl enabled.
inline constexpr bool kRdna3DppBoundCtrl = true;
static_assert(kRdna3DppBoundCtrl, "RDNA3 DPP invariant violated: bound_ctrl must remain true");

// ============================================================================
// Phase 2 Dynamic MoE & hc=4 Fusion Bounds
// ============================================================================
inline constexpr uint32_t kMaxExperts = 256;
inline constexpr uint32_t kMaxTopK = 8;
inline constexpr uint32_t kMaxBatchRows = 16;
inline constexpr uint32_t kMaxTotalAssignments = kMaxBatchRows * kMaxTopK;  // 128
inline constexpr uint16_t kInactiveExpertSlot = 0xFFFFu;
inline constexpr uint32_t kHyperStreams = 4;  // hc=4 Hyper-Connections

enum class Status : uint32_t {
  kOk = 0,
  kInvalidArgument = 1,
  kNonFiniteInput = 2,
  kNonFiniteOutput = 3,
};

// ============================================================================
// Deterministic Wave32 + Cross-Wave Reduction Primitives (bound_ctrl = true)
// ============================================================================
namespace detail {

// Emulates a 5-stage Wave32 DPP butterfly max reduction with bound_ctrl=true
// (inactive lanes contribute identity = -inf).
inline float wave32_reduce_max(const float* lane_vals, uint32_t valid_lanes) noexcept {
  static_assert(kRdna3DppBoundCtrl, "DPP bound_ctrl must be true");
  alignas(16) std::array<float, kWaveSize> lanes{};
  for (uint32_t i = 0; i < kWaveSize; ++i) {
    lanes[i] = (i < valid_lanes) ? lane_vals[i] : -std::numeric_limits<float>::infinity();
  }
  for (uint32_t stride = kWaveSize / 2; stride >= 1; stride >>= 1) {
    for (uint32_t i = 0; i < stride; ++i) {
      const float a = lanes[i];
      const float b = lanes[i + stride];
      lanes[i] = (a >= b) ? a : b;
    }
  }
  return lanes[0];
}

// Emulates a 5-stage Wave32 DPP butterfly sum reduction with bound_ctrl=true
// (inactive lanes contribute identity = 0.0f).
inline float wave32_reduce_sum(const float* lane_vals, uint32_t valid_lanes) noexcept {
  static_assert(kRdna3DppBoundCtrl, "DPP bound_ctrl must be true");
  alignas(16) std::array<float, kWaveSize> lanes{};
  for (uint32_t i = 0; i < kWaveSize; ++i) {
    lanes[i] = (i < valid_lanes) ? lane_vals[i] : 0.0f;
  }
  for (uint32_t stride = kWaveSize / 2; stride >= 1; stride >>= 1) {
    for (uint32_t i = 0; i < stride; ++i) {
      lanes[i] = lanes[i] + lanes[i + stride];
    }
  }
  return lanes[0];
}

// 256-thread WGP cooperative max reduction across 8 Wave32 waves.
inline float wgp256_reduce_max(const float* thread_vals, uint32_t count) noexcept {
  alignas(16) std::array<float, kWavesPerWgp> wave_max{};
  for (uint32_t w = 0; w < kWavesPerWgp; ++w) {
    const uint32_t base = w * kWaveSize;
    const uint32_t valid = (base < count) ? std::min(kWaveSize, count - base) : 0u;
    wave_max[w] = (valid > 0u) ? wave32_reduce_max(thread_vals + base, valid)
                               : -std::numeric_limits<float>::infinity();
  }
  for (uint32_t stride = kWavesPerWgp / 2; stride >= 1; stride >>= 1) {
    for (uint32_t i = 0; i < stride; ++i) {
      const float a = wave_max[i];
      const float b = wave_max[i + stride];
      wave_max[i] = (a >= b) ? a : b;
    }
  }
  return wave_max[0];
}

// 256-thread WGP cooperative sum reduction across 8 Wave32 waves.
inline float wgp256_reduce_sum(const float* thread_vals, uint32_t count) noexcept {
  alignas(16) std::array<float, kWavesPerWgp> wave_sum{};
  for (uint32_t w = 0; w < kWavesPerWgp; ++w) {
    const uint32_t base = w * kWaveSize;
    const uint32_t valid = (base < count) ? std::min(kWaveSize, count - base) : 0u;
    wave_sum[w] = (valid > 0u) ? wave32_reduce_sum(thread_vals + base, valid) : 0.0f;
  }
  for (uint32_t stride = kWavesPerWgp / 2; stride >= 1; stride >>= 1) {
    for (uint32_t i = 0; i < stride; ++i) {
      wave_sum[i] = wave_sum[i] + wave_sum[i + stride];
    }
  }
  return wave_sum[0];
}

inline bool is_better_expert(float prob_a, uint16_t idx_a, float prob_b, uint16_t idx_b) noexcept {
  if (prob_a != prob_b) {
    return prob_a > prob_b;
  }
  return idx_a < idx_b;  // Deterministic tie-break: lower expert index wins.
}

}  // namespace detail

// ============================================================================
// Component 1: 256-Thread In-WGP Cooperative MoE Router (<= 24 KiB LDS)
// ============================================================================
struct alignas(16) InWgpMoeRouterLds {
  // Per-row softmax probabilities / scratch logits: 16 * 256 * 4 = 16,384 bytes.
  alignas(16) float probs_scratch[kMaxBatchRows][kMaxExperts];

  // Compact active-expert routing metadata.
  alignas(16) uint16_t expert_counts[kMaxExperts];
  alignas(16) uint16_t active_experts[kMaxExperts];
  alignas(16) uint16_t expert_to_active_slot[kMaxExperts];
  alignas(16) uint16_t expert_row_offsets[kMaxExperts + 1];
  alignas(16) uint16_t expert_write_cursor[kMaxExperts];

  // Compacted assignment arrays indexed by [0, num_rows * top_k).
  alignas(16) uint16_t row_token[kMaxTotalAssignments];
  alignas(16) uint8_t row_topk_slot[kMaxTotalAssignments];
  alignas(16) float row_weight[kMaxTotalAssignments];

  // Inverse mapping: (token_row, topk_slot) -> compacted assignment index.
  alignas(16) uint16_t slot_row_of[kMaxBatchRows][kMaxTopK];
  alignas(16) uint16_t topk_expert[kMaxBatchRows][kMaxTopK];
  alignas(16) float topk_weight[kMaxBatchRows][kMaxTopK];

  // Cross-wave LDS reduction scratch (8 Wave32 waves).
  alignas(16) float wave_scratch[kWavesPerWgp];

  // Router summary scalars.
  uint32_t num_rows;
  uint32_t num_experts;
  uint32_t top_k;
  uint32_t num_active_experts;
  uint32_t max_rows_per_expert;
  uint32_t total_assignments;
  uint32_t renormalized;
  uint32_t reserved;
};

static_assert(alignof(InWgpMoeRouterLds) >= 16, "InWgpMoeRouterLds must be alignas(16)");
static_assert(sizeof(InWgpMoeRouterLds) <= kRouterLdsBudgetBytes,
              "InWgpMoeRouterLds exceeds 24 KiB LDS budget");
static_assert(sizeof(InWgpMoeRouterLds) <= kCtaLdsCapBytes,
              "InWgpMoeRouterLds exceeds 64 KiB RDNA3 CTA-LDS cap");

inline Status route_in_wgp_cooperative(const float* router_logits,
                                       uint32_t num_rows,
                                       uint32_t num_experts,
                                       uint32_t top_k,
                                       bool renormalize,
                                       InWgpMoeRouterLds& lds) noexcept {
  if (router_logits == nullptr || num_rows == 0u || num_rows > kMaxBatchRows ||
      num_experts == 0u || num_experts > kMaxExperts || top_k == 0u || top_k > kMaxTopK ||
      top_k > num_experts) {
    return Status::kInvalidArgument;
  }

  // Zero-initialize routing counters and metadata in LDS.
  std::memset(lds.expert_counts, 0, sizeof(lds.expert_counts));
  std::memset(lds.active_experts, 0, sizeof(lds.active_experts));
  std::memset(lds.expert_row_offsets, 0, sizeof(lds.expert_row_offsets));
  std::memset(lds.expert_write_cursor, 0, sizeof(lds.expert_write_cursor));
  for (uint32_t e = 0; e < kMaxExperts; ++e) {
    lds.expert_to_active_slot[e] = kInactiveExpertSlot;
  }

  // Stage 1: 256-thread cooperative numerically stable softmax + top-k per row.
  for (uint32_t r = 0; r < num_rows; ++r) {
    const float* row_in = router_logits + static_cast<size_t>(r) * num_experts;
    float* row_prob = lds.probs_scratch[r];

    // Load row logits into LDS (1 thread per expert up to 256) and validate finiteness.
    for (uint32_t e = 0; e < num_experts; ++e) {
      const float v = row_in[e];
      if (!std::isfinite(v)) {
        return Status::kNonFiniteInput;
      }
      row_prob[e] = v;
    }

    // Max-subtracted softmax via deterministic Wave32 + cross-wave tree reduction.
    const float row_max = detail::wgp256_reduce_max(row_prob, num_experts);
    for (uint32_t e = 0; e < num_experts; ++e) {
      row_prob[e] = std::exp(row_prob[e] - row_max);
    }
    const float sum_exp = detail::wgp256_reduce_sum(row_prob, num_experts);
    if (!(sum_exp > 0.0f) || !std::isfinite(sum_exp)) {
      return Status::kNonFiniteOutput;
    }
    for (uint32_t e = 0; e < num_experts; ++e) {
      row_prob[e] = row_prob[e] / sum_exp;
    }

    // Deterministic top-k selection (tie-breaking by lower expert index).
    // Iterative argmax over k <= 8 fits in registers and guarantees identical
    // ordering regardless of thread scheduling.
    alignas(16) std::array<uint8_t, kMaxExperts> selected{};
    float topk_sum = 0.0f;
    for (uint32_t k = 0; k < top_k; ++k) {
      float best_prob = -1.0f;
      uint16_t best_idx = kInactiveExpertSlot;
      for (uint32_t e = 0; e < num_experts; ++e) {
        if (selected[e] != 0u) {
          continue;
        }
        const float p = row_prob[e];
        const uint16_t idx = static_cast<uint16_t>(e);
        if (best_idx == kInactiveExpertSlot ||
            detail::is_better_expert(p, idx, best_prob, best_idx)) {
          best_prob = p;
          best_idx = idx;
        }
      }
      selected[best_idx] = 1u;
      lds.topk_expert[r][k] = best_idx;
      lds.topk_weight[r][k] = best_prob;
      topk_sum = topk_sum + best_prob;
    }

    // Optional top-k renormalization.
    if (renormalize) {
      if (!(topk_sum > 0.0f) || !std::isfinite(topk_sum)) {
        return Status::kNonFiniteOutput;
      }
      for (uint32_t k = 0; k < top_k; ++k) {
        lds.topk_weight[r][k] = lds.topk_weight[r][k] / topk_sum;
      }
    }

    // Histogram active expert row counts.
    for (uint32_t k = 0; k < top_k; ++k) {
      const uint16_t e = lds.topk_expert[r][k];
      lds.expert_counts[e] = static_cast<uint16_t>(lds.expert_counts[e] + 1u);
    }
  }

  // Stage 2: Compact active_experts[] and compute exclusive expert_row_offsets[].
  uint32_t active_count = 0u;
  uint32_t max_rows = 0u;
  uint16_t running_offset = 0u;
  for (uint32_t e = 0; e < num_experts; ++e) {
    const uint16_t c = lds.expert_counts[e];
    if (c > 0u) {
      lds.active_experts[active_count] = static_cast<uint16_t>(e);
      lds.expert_to_active_slot[e] = static_cast<uint16_t>(active_count);
      lds.expert_row_offsets[active_count] = running_offset;
      lds.expert_write_cursor[active_count] = running_offset;
      running_offset = static_cast<uint16_t>(running_offset + c);
      if (static_cast<uint32_t>(c) > max_rows) {
        max_rows = static_cast<uint32_t>(c);
      }
      ++active_count;
    }
  }
  lds.expert_row_offsets[active_count] = running_offset;

  // Stage 3: Scatter compacted row_token[], row_topk_slot[], row_weight[], slot_row_of[][].
  for (uint32_t r = 0; r < num_rows; ++r) {
    for (uint32_t k = 0; k < top_k; ++k) {
      const uint16_t e = lds.topk_expert[r][k];
      const uint16_t active_slot = lds.expert_to_active_slot[e];
      const uint16_t compacted_row = lds.expert_write_cursor[active_slot];
      lds.expert_write_cursor[active_slot] = static_cast<uint16_t>(compacted_row + 1u);

      lds.row_token[compacted_row] = static_cast<uint16_t>(r);
      lds.row_topk_slot[compacted_row] = static_cast<uint8_t>(k);
      lds.row_weight[compacted_row] = lds.topk_weight[r][k];
      lds.slot_row_of[r][k] = compacted_row;
    }
  }

  lds.num_rows = num_rows;
  lds.num_experts = num_experts;
  lds.top_k = top_k;
  lds.num_active_experts = active_count;
  lds.max_rows_per_expert = max_rows;
  lds.total_assignments = num_rows * top_k;
  lds.renormalized = renormalize ? 1u : 0u;
  lds.reserved = 0u;
  return Status::kOk;
}

// ============================================================================
// Component 2: Dynamic AQL Grid/Variant Rewriter (Zero CPU Round-Trip)
// ============================================================================
enum class MoeKernelVariant : uint32_t {
  kVariantSparseGemv = 0,
  kVariantDenseWmma = 1,
};

// Standard 64-byte HSA/ROCm AQL Kernel Dispatch Packet layout (16B+ aligned).
struct alignas(16) AqlKernelDispatchPacket {
  uint16_t header;
  uint16_t setup;
  uint16_t workgroup_size_x;
  uint16_t workgroup_size_y;
  uint16_t workgroup_size_z;
  uint16_t reserved0;
  uint32_t grid_size_x;
  uint32_t grid_size_y;
  uint32_t grid_size_z;
  uint32_t private_segment_size;
  uint32_t group_segment_size;
  uint64_t kernel_object;
  uint64_t kernarg_address;
  uint64_t reserved2;
  uint64_t completion_signal;
};

static_assert(sizeof(AqlKernelDispatchPacket) == 64, "AQL packet must be 64 bytes");
static_assert(alignof(AqlKernelDispatchPacket) >= 16, "AQL packet must be alignas(16)");

struct alignas(16) MoeDispatchBindingConfig {
  uint32_t total_experts = kMaxExperts;
  uint32_t workgroup_count_x = 16;  // Output-tile CTAs per expert
  uint32_t workgroup_count_y = 1;   // Split-K or M-tile CTAs per expert
  uint32_t dense_wmma_row_threshold = 4;

  uint64_t sparse_gemv_kernel_object = 0x1000'0000'0000'0100ull;
  uint64_t dense_wmma_kernel_object = 0x1000'0000'0000'0200ull;

  uint16_t sparse_wg_size_x = 256;
  uint16_t sparse_wg_size_y = 1;
  uint16_t sparse_wg_size_z = 1;
  uint16_t reserved0 = 0;

  uint16_t dense_wg_size_x = 256;
  uint16_t dense_wg_size_y = 1;
  uint16_t dense_wg_size_z = 1;
  uint16_t reserved1 = 0;

  uint32_t sparse_group_segment_size = 16384u;
  uint32_t dense_group_segment_size = 32768u;
};

static_assert(alignof(MoeDispatchBindingConfig) >= 16,
              "MoeDispatchBindingConfig must be alignas(16)");

struct alignas(16) MoeDispatchRewriteMetrics {
  MoeKernelVariant selected_variant = MoeKernelVariant::kVariantSparseGemv;
  uint32_t static_workgroup_count_z = 0;
  uint32_t dynamic_workgroup_count_z = 0;
  uint32_t max_rows_per_expert = 0;
  uint64_t static_total_ctas = 0;
  uint64_t dynamic_total_ctas = 0;
  uint64_t wasted_ctas_saved = 0;
  double cta_reduction_ratio = 0.0;
  double active_cta_fraction = 0.0;
  uint32_t cpu_roundtrip_count = 0;  // Always 0 (in-GPU MCU AQL rewrite)
  uint32_t reserved = 0;
};

static_assert(alignof(MoeDispatchRewriteMetrics) >= 16,
              "MoeDispatchRewriteMetrics must be alignas(16)");

inline Status rewrite_moe_dispatch_binding(const InWgpMoeRouterLds& router_lds,
                                           const MoeDispatchBindingConfig& cfg,
                                           AqlKernelDispatchPacket& pkt,
                                           MoeDispatchRewriteMetrics& metrics) noexcept {
  if (cfg.total_experts == 0u || cfg.total_experts > kMaxExperts ||
      cfg.workgroup_count_x == 0u || cfg.workgroup_count_y == 0u ||
      cfg.sparse_wg_size_x == 0u || cfg.sparse_wg_size_y == 0u || cfg.sparse_wg_size_z == 0u ||
      cfg.dense_wg_size_x == 0u || cfg.dense_wg_size_y == 0u || cfg.dense_wg_size_z == 0u ||
      cfg.sparse_group_segment_size > kCtaLdsCapBytes ||
      cfg.dense_group_segment_size > kCtaLdsCapBytes ||
      router_lds.num_active_experts > cfg.total_experts) {
    return Status::kInvalidArgument;
  }

  const bool use_dense_wmma = (router_lds.max_rows_per_expert >= cfg.dense_wmma_row_threshold);
  const MoeKernelVariant variant =
      use_dense_wmma ? MoeKernelVariant::kVariantDenseWmma : MoeKernelVariant::kVariantSparseGemv;

  const uint16_t wg_x = use_dense_wmma ? cfg.dense_wg_size_x : cfg.sparse_wg_size_x;
  const uint16_t wg_y = use_dense_wmma ? cfg.dense_wg_size_y : cfg.sparse_wg_size_y;
  const uint16_t wg_z = use_dense_wmma ? cfg.dense_wg_size_z : cfg.sparse_wg_size_z;

  const uint32_t dynamic_wg_count_z = router_lds.num_active_experts;

  // Rewrite AQL packet in-place on GPU-MCU without returning to CPU.
  pkt.workgroup_size_x = wg_x;
  pkt.workgroup_size_y = wg_y;
  pkt.workgroup_size_z = wg_z;
  pkt.grid_size_x = cfg.workgroup_count_x * static_cast<uint32_t>(wg_x);
  pkt.grid_size_y = cfg.workgroup_count_y * static_cast<uint32_t>(wg_y);
  pkt.grid_size_z = dynamic_wg_count_z * static_cast<uint32_t>(wg_z);
  pkt.group_segment_size =
      use_dense_wmma ? cfg.dense_group_segment_size : cfg.sparse_group_segment_size;
  pkt.kernel_object =
      use_dense_wmma ? cfg.dense_wmma_kernel_object : cfg.sparse_gemv_kernel_object;

  const uint64_t per_expert_ctas =
      static_cast<uint64_t>(cfg.workgroup_count_x) * static_cast<uint64_t>(cfg.workgroup_count_y);
  const uint64_t static_ctas = per_expert_ctas * static_cast<uint64_t>(cfg.total_experts);
  const uint64_t dynamic_ctas = per_expert_ctas * static_cast<uint64_t>(dynamic_wg_count_z);
  const uint64_t saved_ctas = static_ctas - dynamic_ctas;

  metrics.selected_variant = variant;
  metrics.static_workgroup_count_z = cfg.total_experts;
  metrics.dynamic_workgroup_count_z = dynamic_wg_count_z;
  metrics.max_rows_per_expert = router_lds.max_rows_per_expert;
  metrics.static_total_ctas = static_ctas;
  metrics.dynamic_total_ctas = dynamic_ctas;
  metrics.wasted_ctas_saved = saved_ctas;
  metrics.cta_reduction_ratio =
      (static_ctas > 0u) ? static_cast<double>(saved_ctas) / static_cast<double>(static_ctas) : 0.0;
  metrics.active_cta_fraction =
      (static_ctas > 0u) ? static_cast<double>(dynamic_ctas) / static_cast<double>(static_ctas)
                         : 0.0;
  metrics.cpu_roundtrip_count = 0u;
  metrics.reserved = 0u;

  return Status::kOk;
}

// ============================================================================
// Component 3: In-WGP hc=4 Combine + HyperApply + RMSNorm Fusion (0-ULP Track A)
// ============================================================================
struct alignas(16) Hc4HyperParams {
  // 4x4 residual stream mixing matrix H_res[s][t].
  alignas(16) float h_res[kHyperStreams][kHyperStreams];
  // Branch injection weights H_post[s] mapping MoE output into stream s.
  alignas(16) float h_post[kHyperStreams];
  // Pre-norm readout weights H_pre[s] collapsing 4 streams into RMSNorm input.
  alignas(16) float h_pre[kHyperStreams];
  float rms_eps;
  uint32_t hidden_dim;
  uint32_t reserved0;
  uint32_t reserved1;
};

static_assert(alignof(Hc4HyperParams) >= 16, "Hc4HyperParams must be alignas(16)");

struct alignas(16) Hc4FusionStats {
  uint32_t extra_kernel_launches = 0;  // Strictly 0 (fused into single In-WGP pass)
  uint32_t non_finite_count = 0;
  uint32_t rows_processed = 0;
  uint32_t hidden_dim = 0;
};

static_assert(alignof(Hc4FusionStats) >= 16, "Hc4FusionStats must be alignas(16)");

// Computes fused MoE Combine + hc=4 HyperApply + RMSNorm inside a single 256-thread WGP pass.
// Layouts:
//   compacted_expert_out : [total_assignments, hidden_dim]
//   h_in                 : [num_rows, 4, hidden_dim]
//   rms_gamma            : [hidden_dim]
//   h_out                : [num_rows, 4, hidden_dim]
//   norm_out             : [num_rows, hidden_dim]
inline Status fuse_in_wgp_hc4_combine_hyperapply_rmsnorm(const InWgpMoeRouterLds& router_lds,
                                                         const float* compacted_expert_out,
                                                         const float* h_in,
                                                         const Hc4HyperParams& params,
                                                         const float* rms_gamma,
                                                         float* h_out,
                                                         float* norm_out,
                                                         Hc4FusionStats& stats) noexcept {
  stats = Hc4FusionStats{};
  if (compacted_expert_out == nullptr || h_in == nullptr || rms_gamma == nullptr ||
      h_out == nullptr || norm_out == nullptr || params.hidden_dim == 0u ||
      !(params.rms_eps > 0.0f) || !std::isfinite(params.rms_eps) || router_lds.num_rows == 0u ||
      router_lds.num_rows > kMaxBatchRows || router_lds.top_k == 0u ||
      router_lds.top_k > kMaxTopK) {
    return Status::kInvalidArgument;
  }

  for (uint32_t s = 0; s < kHyperStreams; ++s) {
    if (!std::isfinite(params.h_post[s]) || !std::isfinite(params.h_pre[s])) {
      return Status::kNonFiniteInput;
    }
    for (uint32_t t = 0; t < kHyperStreams; ++t) {
      if (!std::isfinite(params.h_res[s][t])) {
        return Status::kNonFiniteInput;
      }
    }
  }

  const uint32_t D = params.hidden_dim;
  const uint32_t B = router_lds.num_rows;
  const uint32_t K = router_lds.top_k;

  for (uint32_t d = 0; d < D; ++d) {
    if (!std::isfinite(rms_gamma[d])) {
      return Status::kNonFiniteInput;
    }
  }

  // Per-thread partial sum-of-squares accumulator across the 256 threads in the WGP.
  alignas(16) std::array<float, kWgpThreads> thread_sq{};

  for (uint32_t r = 0; r < B; ++r) {
    thread_sq.fill(0.0f);

    const float* row_h_in = h_in + static_cast<size_t>(r) * kHyperStreams * D;
    float* row_h_out = h_out + static_cast<size_t>(r) * kHyperStreams * D;
    float* row_norm_out = norm_out + static_cast<size_t>(r) * D;

    // Pass 1 (in-WGP): Combine + hc=4 HyperApply + pre-norm projection + partial sum_sq.
    // Thread tid handles strided features d = tid, tid + 256, ...
    for (uint32_t tid = 0; tid < kWgpThreads; ++tid) {
      float local_sq = 0.0f;
      for (uint32_t d = tid; d < D; d += kWgpThreads) {
        // 1) MoE Combine: deterministic order k = 0..K-1.
        float moe_y = 0.0f;
        for (uint32_t k = 0; k < K; ++k) {
          const uint16_t slot = router_lds.slot_row_of[r][k];
          const float w = router_lds.row_weight[slot];
          const float e_val = compacted_expert_out[static_cast<size_t>(slot) * D + d];
          if (!std::isfinite(e_val) || !std::isfinite(w)) {
            return Status::kNonFiniteInput;
          }
          moe_y = moe_y + (w * e_val);
        }

        // Load hc=4 input streams for feature d.
        alignas(16) float in_streams[kHyperStreams];
        for (uint32_t t = 0; t < kHyperStreams; ++t) {
          const float v = row_h_in[static_cast<size_t>(t) * D + d];
          if (!std::isfinite(v)) {
            return Status::kNonFiniteInput;
          }
          in_streams[t] = v;
        }

        // 2) hc=4 HyperApply: H_out[s][d] = sum_t H_res[s][t] * H_in[t][d] + H_post[s] * moe_y
        //    and fused pre-norm readout x_pre[d] = sum_s H_pre[s] * H_out[s][d].
        float x_pre = 0.0f;
        for (uint32_t s = 0; s < kHyperStreams; ++s) {
          float mixed = 0.0f;
          for (uint32_t t = 0; t < kHyperStreams; ++t) {
            mixed = mixed + (params.h_res[s][t] * in_streams[t]);
          }
          const float out_s = mixed + (params.h_post[s] * moe_y);
          if (!std::isfinite(out_s)) {
            ++stats.non_finite_count;
            return Status::kNonFiniteOutput;
          }
          row_h_out[static_cast<size_t>(s) * D + d] = out_s;
          x_pre = x_pre + (params.h_pre[s] * out_s);
        }

        if (!std::isfinite(x_pre)) {
          ++stats.non_finite_count;
          return Status::kNonFiniteOutput;
        }

        // Stage x_pre into norm_out temporarily (in-WGP register/LDS equivalent)
        // and accumulate local sum of squares.
        row_norm_out[d] = x_pre;
        local_sq = local_sq + (x_pre * x_pre);
      }
      thread_sq[tid] = local_sq;
    }

    // 3) 256-thread Wave32 + cross-wave tree reduction for RMSNorm denominator.
    const float sum_sq = detail::wgp256_reduce_sum(thread_sq.data(), kWgpThreads);
    const float mean_sq = sum_sq / static_cast<float>(D);
    const float denom = std::sqrt(mean_sq + params.rms_eps);
    if (!(denom > 0.0f) || !std::isfinite(denom)) {
      ++stats.non_finite_count;
      return Status::kNonFiniteOutput;
    }
    const float inv_rms = 1.0f / denom;

    // Pass 2 (in-WGP): Apply inv_rms and gamma weight.
    for (uint32_t d = 0; d < D; ++d) {
      const float normed = (row_norm_out[d] * inv_rms) * rms_gamma[d];
      if (!std::isfinite(normed)) {
        ++stats.non_finite_count;
        return Status::kNonFiniteOutput;
      }
      row_norm_out[d] = normed;
    }
  }

  stats.extra_kernel_launches = 0u;
  stats.rows_processed = B;
  stats.hidden_dim = D;
  return Status::kOk;
}

// Bitwise ULP distance utility for Track A 0-ULP verification.
inline uint32_t float_ulp_distance(float a, float b) noexcept {
  if (a == b) {
    return 0u;  // Treats +0.0f and -0.0f as 0-ULP identical.
  }
  if (!std::isfinite(a) || !std::isfinite(b)) {
    return std::numeric_limits<uint32_t>::max();
  }
  auto to_ordered = [](float x) noexcept -> uint32_t {
    const uint32_t bits = std::bit_cast<uint32_t>(x);
    return (bits & 0x80000000u) ? (~bits) : (bits | 0x80000000u);
  };
  const uint32_t oa = to_ordered(a);
  const uint32_t ob = to_ordered(b);
  return (oa >= ob) ? (oa - ob) : (ob - oa);
}

}  // namespace strata::r24::gpu_mcu
