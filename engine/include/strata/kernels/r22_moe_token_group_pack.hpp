#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#if defined(__HIPCC__)
#define STRATA_R22_HD __host__ __device__
#else
#define STRATA_R22_HD
#endif

namespace strata::kernels {

inline constexpr std::uint32_t kR22Wave32Size = 32U;
inline constexpr std::uint32_t kR22MaxExperts = 256U;
inline constexpr std::uint32_t kR22MaxBatchTokens = 64U;
inline constexpr std::uint32_t kR22TopK = 8U;
inline constexpr std::uint32_t kR22DefaultMoELayers = 40U;
inline constexpr std::uint32_t kR22WeightTileCols = 32U;
inline constexpr std::uint32_t kR22MaxTileTokens = 8U;
inline constexpr std::size_t kR22MallBytes = 64ULL * 1024ULL * 1024ULL;  // 64 MiB MALL on RX 7800 XT (gfx1101)
inline constexpr const char* kR22MoeTokenGroupPackEnv = "STRATA_R22_MOE_TOKEN_GROUP_PACK";

static_assert(kR22Wave32Size == 32U, "RDNA3 gfx1101 requires Wave32 execution width.");
static_assert(kR22MaxBatchTokens == 64U, "Token bitmask uses uint64_t (up to 64 tokens per micro-batch).");
static_assert(kR22MaxExperts == 256U, "Supports 128-expert and 256-expert MoE topologies.");
static_assert(kR22TopK == 8U, "Targets top-8 routed MoE.");

/// Safe opt-in boolean parser (no raw C-string integer conversion or static env caching).
inline bool parse_r22_optin_flag(const char* raw) noexcept {
  if (raw == nullptr || raw[0] == '\0') {
    return false;
  }
  if (raw[0] == '1' && raw[1] == '\0') {
    return true;
  }
  if ((raw[0] == 't' || raw[0] == 'T') && (raw[1] == 'r' || raw[1] == 'R') &&
      (raw[2] == 'u' || raw[2] == 'U') && (raw[3] == 'e' || raw[3] == 'E') &&
      raw[4] == '\0') {
    return true;
  }
  if ((raw[0] == 'o' || raw[0] == 'O') && (raw[1] == 'n' || raw[1] == 'N') &&
      raw[2] == '\0') {
    return true;
  }
  if ((raw[0] == 'y' || raw[0] == 'Y') && (raw[1] == 'e' || raw[1] == 'E') &&
      (raw[2] == 's' || raw[2] == 'S') && raw[3] == '\0') {
    return true;
  }
  return false;
}

/// Dynamic runtime opt-in check for STRATA_R22_MOE_TOKEN_GROUP_PACK (default-OFF).
/// Intentionally avoids static local caching so env toggles take effect deterministically.
inline bool is_r22_moe_token_group_pack_enabled() noexcept {
  const char* val = std::getenv(kR22MoeTokenGroupPackEnv);
  return parse_r22_optin_flag(val);
}

/// Explicit opt-in configuration (default-OFF until physical RX 7800 XT A/B passes).
struct MoeTokenGroupPackConfig {
  bool enabled = false;
  std::uint32_t num_experts = 256U;
  std::uint32_t top_k = kR22TopK;
  std::uint32_t num_moe_layers = kR22DefaultMoELayers;
  bool deterministic_slot_reduction = true;  // Guarantees 0-ULP / Delta-KLD=0.0 bit-exact FP32 parity.

  static MoeTokenGroupPackConfig from_env(std::uint32_t experts = 256U,
                                          std::uint32_t topk = kR22TopK,
                                          std::uint32_t layers = kR22DefaultMoELayers) noexcept {
    MoeTokenGroupPackConfig cfg{};
    cfg.enabled = is_r22_moe_token_group_pack_enabled();
    cfg.num_experts = experts;
    cfg.top_k = topk;
    cfg.num_moe_layers = layers;
    cfg.deterministic_slot_reduction = true;
    return cfg;
  }
};

/// 16-byte aligned LDS staging contract for a single Wave32 workgroup executing one active expert.
/// Holds the expert's packed token metadata plus a weight-stationary tile staged once from GDDR6
/// and reused across up to kR22MaxTileTokens tokens per tile iteration.
struct alignas(16) MoeTokenGroupLdsStaging {
  alignas(16) std::uint32_t token_ids[kR22MaxBatchTokens];
  alignas(16) std::uint32_t slot_ids[kR22MaxBatchTokens];
  alignas(16) float router_weights[kR22MaxBatchTokens];
  alignas(16) float weight_tile[kR22WeightTileCols];
  alignas(16) float act_tile[kR22MaxTileTokens * kR22WeightTileCols];
};

static_assert(alignof(MoeTokenGroupLdsStaging) >= 16U,
              "LDS staging must satisfy 16-byte alignment contract.");
static_assert(sizeof(MoeTokenGroupLdsStaging) % 16U == 0U,
              "LDS staging size must be a multiple of 16 bytes.");

/// 16-byte aligned packed token-group descriptor for one active expert.
struct alignas(16) MoePackedGroupDescriptor {
  std::uint64_t token_bitmask = 0ULL;
  std::uint32_t expert_id = 0U;
  std::uint32_t token_count = 0U;
  alignas(16) std::array<std::uint8_t, kR22MaxBatchTokens> token_ids{};
  alignas(16) std::array<std::uint8_t, kR22MaxBatchTokens> slot_ids{};
  alignas(16) std::array<float, kR22MaxBatchTokens> router_weights{};
};

static_assert(alignof(MoePackedGroupDescriptor) >= 16U,
              "Packed expert group descriptor must satisfy 16-byte alignment.");
static_assert(sizeof(MoePackedGroupDescriptor) % 16U == 0U,
              "Packed expert group descriptor size must be a multiple of 16 bytes.");

/// Validation status for deterministic token-group packing.
enum class MoePackStatus : std::uint32_t {
  kOk = 0U,
  kInvalidBatchTokens = 1U,
  kInvalidNumExperts = 2U,
  kInvalidTopK = 3U,
  kExpertIdOutOfRange = 4U,
  kDuplicateExpertInToken = 5U,
  kNullPointer = 6U,
};

/// Complete deterministic packing plan for a single MoE layer and T-token batch.
/// Maps `expert_id -> token_bitmask` and compacts all active experts (`bitmask != 0`)
/// into `active_expert_list[0..active_expert_count)` in strict ascending expert_id order.
/// Inactive experts (`bitmask == 0`) are excluded so they incur zero workgroup launches.
struct alignas(16) MoeTokenGroupPackPlan {
  std::uint32_t num_experts = 0U;
  std::uint32_t batch_tokens = 0U;
  std::uint32_t top_k = 0U;
  std::uint32_t active_expert_count = 0U;
  std::uint32_t dead_expert_count = 0U;
  std::uint32_t total_token_expert_pairs = 0U;
  std::uint32_t max_tokens_per_expert = 0U;
  std::uint32_t pad0 = 0U;

  alignas(16) std::array<std::uint64_t, kR22MaxExperts> expert_token_bitmask{};
  alignas(16) std::array<std::uint32_t, kR22MaxExperts> active_expert_list{};
  alignas(16) std::array<std::uint32_t, kR22MaxExperts> active_token_counts{};
  alignas(16) std::array<MoePackedGroupDescriptor, kR22MaxExperts> groups{};
};

static_assert(alignof(MoeTokenGroupPackPlan) >= 16U,
              "Pack plan must satisfy 16-byte alignment.");
static_assert(sizeof(MoeTokenGroupPackPlan) % 16U == 0U,
              "Pack plan size must be a multiple of 16 bytes.");

/// Per-layer and 40-layer aggregated weight-read and launch accounting.
struct MoeTokenGroupAccounting {
  std::uint32_t num_layers = 0U;
  std::uint32_t num_experts = 0U;
  std::uint32_t batch_tokens = 0U;
  std::uint32_t top_k = 0U;

  std::uint64_t naive_per_token_launches = 0ULL;     // sum_L (T * K)
  std::uint64_t naive_full_grid_launches = 0ULL;     // sum_L (E)
  std::uint64_t packed_active_launches = 0ULL;       // sum_L (E_active)
  std::uint64_t dead_experts_elided = 0ULL;          // sum_L (E - E_active)
  std::uint64_t redundant_weight_reads_saved = 0ULL; // sum_L (T * K - E_active)

  std::uint64_t bytes_per_expert = 0ULL;
  std::uint64_t naive_weight_read_bytes = 0ULL;
  std::uint64_t packed_weight_read_bytes = 0ULL;
  std::uint64_t saved_weight_read_bytes = 0ULL;

  std::size_t slot_reduction_buffer_bytes = 0U;
  bool slot_buffer_fits_in_mall = true;

  double avg_active_experts_per_layer = 0.0;
  double weight_reuse_factor = 0.0;               // (T * K) / E_active
  double weight_read_reduction_pct = 0.0;         // 100 * (1 - E_active / (T * K))
  double launch_savings_vs_per_token_pct = 0.0;   // 100 * (1 - E_active / (T * K))
  double launch_savings_vs_full_grid_pct = 0.0;   // 100 * (1 - E_active / E)
};

/// FP32 execution parity and Delta-KLD verification report.
struct MoeParityReport {
  std::size_t total_elements = 0U;
  std::size_t bit_exact_matches = 0U;
  std::uint32_t max_ulp_diff = 0U;
  float max_abs_diff = 0.0f;
  double delta_kld = 0.0;
  std::uint64_t naive_weight_loads = 0ULL;
  std::uint64_t packed_weight_loads = 0ULL;
  std::uint64_t dead_expert_launches = 0ULL;

  bool is_bit_exact() const noexcept {
    return total_elements > 0U && bit_exact_matches == total_elements &&
           max_ulp_diff == 0U && max_abs_diff == 0.0f && delta_kld == 0.0;
  }
};

/// Computes exact bytes for one MoE expert's (gate + up + down) weight matrices.
/// Example for Q4_K_M (~4.5 bits/weight = 9/16 bytes/weight): num=9, den=16.
constexpr std::uint64_t compute_expert_weight_bytes(std::uint64_t d_model,
                                                    std::uint64_t d_ff,
                                                    std::uint64_t bytes_num,
                                                    std::uint64_t bytes_den) noexcept {
  const std::uint64_t params_per_expert = 3ULL * d_model * d_ff;
  return (params_per_expert * bytes_num) / bytes_den;
}

/// Deterministic routed MoE token-group packer and dead-expert zero-work elision engine.
class MoeTokenGroupPacker {
 public:
  /// Packs a T-token x top-K routing table into deterministic weight-stationary expert groups.
  ///
  /// - `routing_expert_ids`: row-major `[batch_tokens * top_k]` expert indices in `[0, num_experts)`.
  /// - `routing_weights`: row-major `[batch_tokens * top_k]` FP32 router gate weights.
  /// - Guarantees ascending `expert_id` order in `plan.active_expert_list` and ascending `token_id`
  ///   order within each `plan.groups[idx]`.
  /// - Guarantees zero inactive experts (`token_bitmask == 0`) enter `active_expert_list`.
  STRATA_R22_HD static MoePackStatus build_plan(const std::uint32_t* routing_expert_ids,
                                                const float* routing_weights,
                                                std::uint32_t batch_tokens,
                                                std::uint32_t num_experts,
                                                std::uint32_t top_k,
                                                MoeTokenGroupPackPlan& plan) noexcept {
    if (routing_expert_ids == nullptr || routing_weights == nullptr) {
      return MoePackStatus::kNullPointer;
    }
    if (batch_tokens == 0U || batch_tokens > kR22MaxBatchTokens) {
      return MoePackStatus::kInvalidBatchTokens;
    }
    if (num_experts == 0U || num_experts > kR22MaxExperts) {
      return MoePackStatus::kInvalidNumExperts;
    }
    if (top_k == 0U || top_k > kR22TopK || top_k > num_experts) {
      return MoePackStatus::kInvalidTopK;
    }

    plan.num_experts = num_experts;
    plan.batch_tokens = batch_tokens;
    plan.top_k = top_k;
    plan.active_expert_count = 0U;
    plan.dead_expert_count = 0U;
    plan.total_token_expert_pairs = batch_tokens * top_k;
    plan.max_tokens_per_expert = 0U;

    for (std::uint32_t e = 0U; e < num_experts; ++e) {
      plan.expert_token_bitmask[e] = 0ULL;
    }

    // Pass 1: Build exact expert -> token_bitmask and validate routing invariants.
    std::array<std::uint8_t, kR22MaxExperts * kR22MaxBatchTokens> expert_token_slot{};
    std::array<float, kR22MaxExperts * kR22MaxBatchTokens> expert_token_weight{};

    for (std::uint32_t t = 0U; t < batch_tokens; ++t) {
      const std::uint64_t token_bit = 1ULL << t;
      for (std::uint32_t k = 0U; k < top_k; ++k) {
        const std::uint32_t idx = t * top_k + k;
        const std::uint32_t e = routing_expert_ids[idx];
        if (e >= num_experts) {
          return MoePackStatus::kExpertIdOutOfRange;
        }
        if ((plan.expert_token_bitmask[e] & token_bit) != 0ULL) {
          return MoePackStatus::kDuplicateExpertInToken;
        }
        plan.expert_token_bitmask[e] |= token_bit;
        const std::size_t flat = static_cast<std::size_t>(e) * kR22MaxBatchTokens + t;
        expert_token_slot[flat] = static_cast<std::uint8_t>(k);
        expert_token_weight[flat] = routing_weights[idx];
      }
    }

    // Pass 2: Deterministic ascending compaction with dead-expert zero-work elision.
    std::uint32_t active_idx = 0U;
    for (std::uint32_t e = 0U; e < num_experts; ++e) {
      const std::uint64_t mask = plan.expert_token_bitmask[e];
      if (mask == 0ULL) {
        continue;  // Dead expert elided: zero block launch, zero GDDR6 weight read.
      }

      MoePackedGroupDescriptor& grp = plan.groups[active_idx];
      grp.token_bitmask = mask;
      grp.expert_id = e;

      std::uint32_t count = 0U;
      std::uint64_t rem = mask;
      while (rem != 0ULL) {
        const std::uint32_t t = static_cast<std::uint32_t>(std::countr_zero(rem));
        rem &= (rem - 1ULL);
        const std::size_t flat = static_cast<std::size_t>(e) * kR22MaxBatchTokens + t;
        grp.token_ids[count] = static_cast<std::uint8_t>(t);
        grp.slot_ids[count] = expert_token_slot[flat];
        grp.router_weights[count] = expert_token_weight[flat];
        ++count;
      }
      grp.token_count = count;

      plan.active_expert_list[active_idx] = e;
      plan.active_token_counts[active_idx] = count;
      if (count > plan.max_tokens_per_expert) {
        plan.max_tokens_per_expert = count;
      }
      ++active_idx;
    }

    plan.active_expert_count = active_idx;
    plan.dead_expert_count = num_experts - active_idx;
    return MoePackStatus::kOk;
  }

  /// Accumulates exact launch and GDDR6 weight-read accounting across one or more layers.
  static MoeTokenGroupAccounting compute_accounting(
      const std::vector<MoeTokenGroupPackPlan>& layer_plans,
      std::uint64_t bytes_per_expert,
      std::uint32_t d_model) noexcept {
    MoeTokenGroupAccounting acc{};
    if (layer_plans.empty()) {
      return acc;
    }

    acc.num_layers = static_cast<std::uint32_t>(layer_plans.size());
    acc.num_experts = layer_plans[0].num_experts;
    acc.batch_tokens = layer_plans[0].batch_tokens;
    acc.top_k = layer_plans[0].top_k;
    acc.bytes_per_expert = bytes_per_expert;

    for (const auto& p : layer_plans) {
      const std::uint64_t tk = static_cast<std::uint64_t>(p.batch_tokens) * p.top_k;
      const std::uint64_t act = static_cast<std::uint64_t>(p.active_expert_count);
      const std::uint64_t exp = static_cast<std::uint64_t>(p.num_experts);
      acc.naive_per_token_launches += tk;
      acc.naive_full_grid_launches += exp;
      acc.packed_active_launches += act;
      acc.dead_experts_elided += (exp - act);
      acc.redundant_weight_reads_saved += (tk - act);
    }

    acc.naive_weight_read_bytes = acc.naive_per_token_launches * bytes_per_expert;
    acc.packed_weight_read_bytes = acc.packed_active_launches * bytes_per_expert;
    acc.saved_weight_read_bytes = acc.redundant_weight_reads_saved * bytes_per_expert;

    acc.slot_reduction_buffer_bytes =
        static_cast<std::size_t>(acc.batch_tokens) * acc.top_k * d_model * sizeof(float);
    acc.slot_buffer_fits_in_mall = (acc.slot_reduction_buffer_bytes <= kR22MallBytes);

    acc.avg_active_experts_per_layer =
        static_cast<double>(acc.packed_active_launches) / static_cast<double>(acc.num_layers);
    if (acc.packed_active_launches > 0ULL) {
      acc.weight_reuse_factor =
          static_cast<double>(acc.naive_per_token_launches) /
          static_cast<double>(acc.packed_active_launches);
    }
    if (acc.naive_per_token_launches > 0ULL) {
      const double ratio = static_cast<double>(acc.packed_active_launches) /
                           static_cast<double>(acc.naive_per_token_launches);
      acc.weight_read_reduction_pct = 100.0 * (1.0 - ratio);
      acc.launch_savings_vs_per_token_pct = acc.weight_read_reduction_pct;
    }
    if (acc.naive_full_grid_launches > 0ULL) {
      const double grid_ratio = static_cast<double>(acc.packed_active_launches) /
                                static_cast<double>(acc.naive_full_grid_launches);
      acc.launch_savings_vs_full_grid_pct = 100.0 * (1.0 - grid_ratio);
    }
    return acc;
  }
};

/// Exact FP32 SiLU activation used identically by both naive and weight-stationary paths.
STRATA_R22_HD inline float r22_silu_fp32(float x) noexcept {
  return x / (1.0f + std::exp(-x));
}

// This host oracle models a separately rounded FP32 multiply and add.
// Loop interchange can otherwise let compilers contract the packed
// projection but not the reference, even with identical accumulation
// order. Keep a local observable rounding boundary, independent of
// the build's -ffp-contract setting (and without changing other kernels).
inline float r22_accumulate_fp32(float sum, float weight, float value) noexcept {
  const volatile float product = weight * value;
  return sum + product;
}

/// Reference naive per-token SwiGLU MoE execution (FP32).
/// Streams each selected expert's gate/up/down weights independently per token (T * K loads).
inline void run_naive_per_token_moe_fp32(const float* hidden_in,             // [T, d_model]
                                         const std::uint32_t* routing_ids,   // [T, K]
                                         const float* routing_weights,       // [T, K]
                                         const float* w_gate,                // [E, d_ff, d_model]
                                         const float* w_up,                  // [E, d_ff, d_model]
                                         const float* w_down,                // [E, d_model, d_ff]
                                         std::uint32_t batch_tokens,
                                         std::uint32_t top_k,
                                         std::uint32_t d_model,
                                         std::uint32_t d_ff,
                                         float* hidden_out,                  // [T, d_model]
                                         std::uint64_t* weight_load_counter = nullptr) {
  std::fill(hidden_out, hidden_out + static_cast<std::size_t>(batch_tokens) * d_model, 0.0f);
  std::vector<float> act(d_ff, 0.0f);

  const std::size_t expert_gu_stride = static_cast<std::size_t>(d_ff) * d_model;
  const std::size_t expert_down_stride = static_cast<std::size_t>(d_model) * d_ff;

  for (std::uint32_t t = 0U; t < batch_tokens; ++t) {
    const float* x = hidden_in + static_cast<std::size_t>(t) * d_model;
    float* out_t = hidden_out + static_cast<std::size_t>(t) * d_model;

    for (std::uint32_t k = 0U; k < top_k; ++k) {
      const std::uint32_t e = routing_ids[t * top_k + k];
      const float rw = routing_weights[t * top_k + k];
      const float* wg = w_gate + static_cast<std::size_t>(e) * expert_gu_stride;
      const float* wu = w_up + static_cast<std::size_t>(e) * expert_gu_stride;
      const float* wd = w_down + static_cast<std::size_t>(e) * expert_down_stride;

      if (weight_load_counter != nullptr) {
        ++(*weight_load_counter);
      }

      for (std::uint32_t j = 0U; j < d_ff; ++j) {
        float g_acc = 0.0f;
        float u_acc = 0.0f;
        const float* wg_row = wg + static_cast<std::size_t>(j) * d_model;
        const float* wu_row = wu + static_cast<std::size_t>(j) * d_model;
        for (std::uint32_t i = 0U; i < d_model; ++i) {
          g_acc = r22_accumulate_fp32(g_acc, wg_row[i], x[i]);
          u_acc = r22_accumulate_fp32(u_acc, wu_row[i], x[i]);
        }
        act[j] = r22_silu_fp32(g_acc) * u_acc;
      }

      for (std::uint32_t d = 0U; d < d_model; ++d) {
        float d_acc = 0.0f;
        const float* wd_row = wd + static_cast<std::size_t>(d) * d_ff;
        for (std::uint32_t j = 0U; j < d_ff; ++j) {
          d_acc = r22_accumulate_fp32(d_acc, wd_row[j], act[j]);
        }
        out_t[d] = r22_accumulate_fp32(out_t[d], rw, d_acc);
      }
    }
  }
}

/// Weight-stationary token-group packed SwiGLU MoE execution (FP32) with dead-expert zero-work elision.
///
/// Execution contract:
/// 1. Iterates strictly over `plan.active_expert_count` active experts (`token_bitmask != 0`).
///    Inactive experts incur zero launches and zero weight loads.
/// 2. For each active expert, each weight element `wg[j, i]`, `wu[j, i]`, `wd[d, j]` is loaded ONCE
///    and applied across all tokens in `grp.token_ids[0..grp.token_count)` in exact `i` / `j` order.
/// 3. Writes each expert-token result to its deterministic routing slot `slot_buf[t, k, d]` (zero atomics,
///    fits in 64 MiB MALL), then reduces slots `k = 0..top_k-1` in exact router order, guaranteeing
///    bit-exact FP32 parity (0 ULP, Delta-KLD = 0.0) against naive per-token MoE.
inline void run_packed_weight_stationary_moe_fp32(
    const MoeTokenGroupPackPlan& plan,
    const float* hidden_in,   // [T, d_model]
    const float* w_gate,      // [E, d_ff, d_model]
    const float* w_up,        // [E, d_ff, d_model]
    const float* w_down,      // [E, d_model, d_ff]
    std::uint32_t d_model,
    std::uint32_t d_ff,
    float* hidden_out,        // [T, d_model]
    std::uint64_t* weight_load_counter = nullptr,
    std::uint64_t* dead_expert_launch_counter = nullptr) {
  const std::uint32_t T = plan.batch_tokens;
  const std::uint32_t K = plan.top_k;
  std::fill(hidden_out, hidden_out + static_cast<std::size_t>(T) * d_model, 0.0f);

  // MALL-resident deterministic slot buffer [T, K, d_model] for atomic-free, 0-ULP reduction.
  std::vector<float> slot_buf(static_cast<std::size_t>(T) * K * d_model, 0.0f);
  std::vector<float> slot_weights(static_cast<std::size_t>(T) * K, 0.0f);

  const std::size_t expert_gu_stride = static_cast<std::size_t>(d_ff) * d_model;
  const std::size_t expert_down_stride = static_cast<std::size_t>(d_model) * d_ff;

  std::vector<float> group_act;
  std::array<float, kR22MaxBatchTokens> g_acc{};
  std::array<float, kR22MaxBatchTokens> u_acc{};
  std::array<float, kR22MaxBatchTokens> d_acc{};

  // Stage 1: Launch strictly active_expert_count weight-stationary workgroups.
  for (std::uint32_t idx = 0U; idx < plan.active_expert_count; ++idx) {
    const MoePackedGroupDescriptor& grp = plan.groups[idx];
    if (grp.token_bitmask == 0ULL || grp.token_count == 0U) {
      if (dead_expert_launch_counter != nullptr) {
        ++(*dead_expert_launch_counter);
      }
      continue;
    }

    const std::uint32_t e = grp.expert_id;
    const std::uint32_t m = grp.token_count;
    const float* wg = w_gate + static_cast<std::size_t>(e) * expert_gu_stride;
    const float* wu = w_up + static_cast<std::size_t>(e) * expert_gu_stride;
    const float* wd = w_down + static_cast<std::size_t>(e) * expert_down_stride;

    if (weight_load_counter != nullptr) {
      ++(*weight_load_counter);
    }

    group_act.assign(static_cast<std::size_t>(m) * d_ff, 0.0f);

    // Weight-stationary gate & up projections: each weight tile loaded ONCE across all m tokens.
    for (std::uint32_t j = 0U; j < d_ff; ++j) {
      for (std::uint32_t ti = 0U; ti < m; ++ti) {
        g_acc[ti] = 0.0f;
        u_acc[ti] = 0.0f;
      }
      const float* wg_row = wg + static_cast<std::size_t>(j) * d_model;
      const float* wu_row = wu + static_cast<std::size_t>(j) * d_model;
      for (std::uint32_t i = 0U; i < d_model; ++i) {
        const float w_g = wg_row[i];  // Loaded once from GDDR6/MALL into VGPR/LDS
        const float w_u = wu_row[i];  // Loaded once from GDDR6/MALL into VGPR/LDS
        for (std::uint32_t ti = 0U; ti < m; ++ti) {
          const std::uint32_t t = grp.token_ids[ti];
          const float x_val = hidden_in[static_cast<std::size_t>(t) * d_model + i];
          g_acc[ti] = r22_accumulate_fp32(g_acc[ti], w_g, x_val);
          u_acc[ti] = r22_accumulate_fp32(u_acc[ti], w_u, x_val);
        }
      }
      for (std::uint32_t ti = 0U; ti < m; ++ti) {
        group_act[static_cast<std::size_t>(ti) * d_ff + j] =
            r22_silu_fp32(g_acc[ti]) * u_acc[ti];
      }
    }

    // Weight-stationary down projection: each wd[d, j] loaded ONCE across all m tokens.
    for (std::uint32_t d = 0U; d < d_model; ++d) {
      for (std::uint32_t ti = 0U; ti < m; ++ti) {
        d_acc[ti] = 0.0f;
      }
      const float* wd_row = wd + static_cast<std::size_t>(d) * d_ff;
      for (std::uint32_t j = 0U; j < d_ff; ++j) {
        const float w_d = wd_row[j];  // Loaded once from GDDR6/MALL into VGPR/LDS
        for (std::uint32_t ti = 0U; ti < m; ++ti) {
          d_acc[ti] = r22_accumulate_fp32(d_acc[ti], w_d, group_act[static_cast<std::size_t>(ti) * d_ff + j]);
        }
      }
      for (std::uint32_t ti = 0U; ti < m; ++ti) {
        const std::uint32_t t = grp.token_ids[ti];
        const std::uint32_t k = grp.slot_ids[ti];
        const std::size_t slot_offset =
            (static_cast<std::size_t>(t) * K + k) * d_model + d;
        slot_buf[slot_offset] = d_acc[ti];
      }
    }

    for (std::uint32_t ti = 0U; ti < m; ++ti) {
      const std::uint32_t t = grp.token_ids[ti];
      const std::uint32_t k = grp.slot_ids[ti];
      slot_weights[static_cast<std::size_t>(t) * K + k] = grp.router_weights[ti];
    }
  }

  // Stage 2: Exact router-order (k = 0..K-1) per-token reduction (0 ULP, Delta-KLD = 0.0).
  for (std::uint32_t t = 0U; t < T; ++t) {
    float* out_t = hidden_out + static_cast<std::size_t>(t) * d_model;
    for (std::uint32_t k = 0U; k < K; ++k) {
      const float rw = slot_weights[static_cast<std::size_t>(t) * K + k];
      const float* s_ptr =
          slot_buf.data() + (static_cast<std::size_t>(t) * K + k) * d_model;
      for (std::uint32_t d = 0U; d < d_model; ++d) {
        out_t[d] = r22_accumulate_fp32(out_t[d], rw, s_ptr[d]);
      }
    }
  }
}

/// Computes exact bit-level ULP distance and FP64 softmax Delta-KLD between reference and test outputs.
inline MoeParityReport evaluate_fp32_parity(const float* ref,
                                            const float* test,
                                            std::uint32_t batch_tokens,
                                            std::uint32_t d_model,
                                            std::uint64_t naive_weight_loads,
                                            std::uint64_t packed_weight_loads,
                                            std::uint64_t dead_expert_launches) noexcept {
  MoeParityReport rep{};
  rep.total_elements = static_cast<std::size_t>(batch_tokens) * d_model;
  rep.naive_weight_loads = naive_weight_loads;
  rep.packed_weight_loads = packed_weight_loads;
  rep.dead_expert_launches = dead_expert_launches;

  auto ordered_bits = [](float f) noexcept -> std::uint32_t {
    const std::uint32_t u = std::bit_cast<std::uint32_t>(f);
    return (u & 0x80000000U) != 0U ? (~u) : (u | 0x80000000U);
  };

  for (std::size_t i = 0U; i < rep.total_elements; ++i) {
    const std::uint32_t br = std::bit_cast<std::uint32_t>(ref[i]);
    const std::uint32_t bt = std::bit_cast<std::uint32_t>(test[i]);
    if (br == bt) {
      ++rep.bit_exact_matches;
    } else {
      const std::uint32_t or_ = ordered_bits(ref[i]);
      const std::uint32_t ot = ordered_bits(test[i]);
      const std::uint32_t ulp = (or_ > ot) ? (or_ - ot) : (ot - or_);
      if (ulp > rep.max_ulp_diff) {
        rep.max_ulp_diff = ulp;
      }
      const float diff = std::fabs(ref[i] - test[i]);
      if (diff > rep.max_abs_diff) {
        rep.max_abs_diff = diff;
      }
    }
  }

  // Exact mean per-token KL(softmax(ref) || softmax(test)) in FP64.
  double total_kld = 0.0;
  for (std::uint32_t t = 0U; t < batch_tokens; ++t) {
    const float* r_row = ref + static_cast<std::size_t>(t) * d_model;
    const float* t_row = test + static_cast<std::size_t>(t) * d_model;

    double r_max = -std::numeric_limits<double>::infinity();
    double t_max = -std::numeric_limits<double>::infinity();
    for (std::uint32_t d = 0U; d < d_model; ++d) {
      r_max = std::max(r_max, static_cast<double>(r_row[d]));
      t_max = std::max(t_max, static_cast<double>(t_row[d]));
    }

    double r_sum = 0.0;
    double t_sum = 0.0;
    for (std::uint32_t d = 0U; d < d_model; ++d) {
      r_sum += std::exp(static_cast<double>(r_row[d]) - r_max);
      t_sum += std::exp(static_cast<double>(t_row[d]) - t_max);
    }

    const double log_r_sum = std::log(r_sum);
    const double log_t_sum = std::log(t_sum);
    double token_kld = 0.0;
    for (std::uint32_t d = 0U; d < d_model; ++d) {
      const double log_p = (static_cast<double>(r_row[d]) - r_max) - log_r_sum;
      const double log_q = (static_cast<double>(t_row[d]) - t_max) - log_t_sum;
      const double p = std::exp(log_p);
      if (p > 0.0) {
        token_kld += p * (log_p - log_q);
      }
    }
    total_kld += token_kld;
  }
  rep.delta_kld = (batch_tokens > 0U) ? (total_kld / static_cast<double>(batch_tokens)) : 0.0;
  return rep;
}

}  // namespace strata::kernels
