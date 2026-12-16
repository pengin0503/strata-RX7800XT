#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

#if defined(__HIPCC__)
#define STRATA_R21_HD __host__ __device__
#else
#define STRATA_R21_HD
#endif

namespace strata::kernels {

inline constexpr std::uint32_t kR21Wave32Size = 32U;
inline constexpr std::uint32_t kR21NumExperts = 256U;
inline constexpr std::uint32_t kR21LogitsPerLane = kR21NumExperts / kR21Wave32Size;
inline constexpr std::uint32_t kR21TopK = 8U;
inline constexpr std::uint32_t kR21DefaultMoELayers = 40U;

static_assert(kR21Wave32Size == 32U, "RDNA3 gfx1101 requires Wave32 execution width.");
static_assert(kR21NumExperts == kR21Wave32Size * kR21LogitsPerLane,
              "256 experts must partition evenly across 32 lanes (8 logits/lane).");
static_assert(kR21TopK == 8U, "Fused router targets exact top-8 selection.");

/// Explicit opt-in configuration (default-OFF until physical RX 7800 XT A/B passes).
struct Wave32RouterTop8Config {
  bool enabled = false;
  bool renormalize_top8 = false;
  std::uint32_t num_moe_layers = kR21DefaultMoELayers;
  float underflow_epsilon = 1e-30f;
  bool deterministic_lowest_id_tiebreak = true;
};

/// 16-byte aligned LDS staging contract for a single Wave32 (2,304 B / wave).
/// Zero global scratch memory is allocated or touched.
struct alignas(16) Wave32RouterLdsStaging {
  alignas(16) float lane_max[kR21Wave32Size];
  alignas(16) float lane_exp_sum[kR21Wave32Size];
  alignas(16) float lane_top_vals[kR21Wave32Size * kR21TopK];
  alignas(16) std::uint32_t lane_top_ids[kR21Wave32Size * kR21TopK];
};

static_assert(alignof(Wave32RouterLdsStaging) >= 16U,
              "LDS staging must satisfy 16-byte alignment contract.");
static_assert(sizeof(Wave32RouterLdsStaging) % 16U == 0U,
              "LDS staging size must be a multiple of 16 bytes.");

/// Per-token numerical health and underflow guard report.
struct RouterGuardReport {
  std::uint32_t zero_contribution_experts = 0U;
  std::uint32_t non_finite_logits_sanitized = 0U;
  bool denominator_underflow_guarded = false;
  float max_logit = 0.0f;
  float full_256_exp_sum = 0.0f;
  float top8_prob_mass = 0.0f;
};

/// Fused top-8 expert selection and normalized gate weights (16-byte aligned).
struct alignas(16) Wave32RouterTop8Result {
  alignas(16) std::array<std::uint32_t, kR21TopK> expert_ids{};
  alignas(16) std::array<float, kR21TopK> weights{};
  RouterGuardReport guard{};
};

static_assert(alignof(Wave32RouterTop8Result) >= 16U,
              "Router output record must satisfy 16-byte alignment.");

/// Launch, memory-pass, and scratch accounting across all MoE layers.
struct RouterLayerAccounting {
  std::uint32_t num_moe_layers = 0U;
  std::uint32_t batch_tokens = 0U;
  std::uint32_t baseline_launches_per_layer = 3U;  // softmax + 256-sort + top8-gather/norm
  std::uint32_t fused_launches_per_layer = 1U;     // single Wave32 fused kernel
  std::uint32_t baseline_total_launches = 0U;
  std::uint32_t fused_total_launches = 0U;
  std::uint32_t saved_launches = 0U;
  std::uint32_t baseline_global_logit_passes = 3U;
  std::uint32_t fused_global_logit_passes = 1U;
  std::size_t baseline_global_scratch_bytes = 0U;
  std::size_t fused_global_scratch_bytes = 0U;
  std::size_t saved_global_scratch_bytes = 0U;
  std::size_t lds_bytes_per_wave = sizeof(Wave32RouterLdsStaging);
};

/// Single-Wave32 fused 256-way router top-8 selector and exact softmax gate emitter.
///
/// Design for RDNA3 gfx1101 (Wave32):
/// - Strided 32-lane partition (`expert_id = lane + 32 * i`, `i in [0, 7]`) maps each
///   iteration to a single coalesced 128-byte cache-line load across the wave.
/// - Each lane maintains its 8 logits in VGPRs, computes lane-local max, and sorts its
///   8 local candidates with deterministic lowest-ID tie-breaking.
/// - A 5-stage binary tree merges 32 sorted 8-element lists into the exact global top-8
///   and reduces the exact global max across all 256 logits.
/// - Without re-reading global memory, each lane evaluates max-shifted exponentials
///   from its resident 8 VGPRs and reduces the full-256 denominator in a 5-stage tree,
///   emitting exact Delta-KLD = 0.0 probabilities (or exact top-8 renormalized weights).
class Wave32RouterTop8Fuser {
 public:
  struct Candidate {
    float value = -std::numeric_limits<float>::infinity();
    std::uint32_t id = 0U;
  };

  /// Deterministic strict weak ordering: higher logit first, then lower expert ID.
  STRATA_R21_HD static constexpr bool is_better(const Candidate& a, const Candidate& b) noexcept {
    return (a.value > b.value) || (a.value == b.value && a.id < b.id);
  }

  /// Computes exact launch and global-scratch savings across all MoE layers.
  static constexpr RouterLayerAccounting compute_accounting(
      std::uint32_t batch_tokens,
      const Wave32RouterTop8Config& cfg = Wave32RouterTop8Config{}) noexcept {
    RouterLayerAccounting acc{};
    acc.num_moe_layers = cfg.num_moe_layers;
    acc.batch_tokens = batch_tokens;
    acc.baseline_total_launches = acc.baseline_launches_per_layer * cfg.num_moe_layers;
    acc.fused_total_launches = acc.fused_launches_per_layer * cfg.num_moe_layers;
    acc.saved_launches = acc.baseline_total_launches - acc.fused_total_launches;

    // Baseline unfused staging per token:
    //   256 floats (softmax probs) + 256 floats (sorted keys) + 256 uint32 (sorted IDs) = 3,072 B.
    constexpr std::size_t kBaselineScratchPerToken =
        static_cast<std::size_t>(kR21NumExperts) * (2U * sizeof(float) + sizeof(std::uint32_t));
    acc.baseline_global_scratch_bytes =
        kBaselineScratchPerToken * static_cast<std::size_t>(batch_tokens);
    acc.fused_global_scratch_bytes = 0U;
    acc.saved_global_scratch_bytes = acc.baseline_global_scratch_bytes;
    acc.lds_bytes_per_wave = sizeof(Wave32RouterLdsStaging);
    return acc;
  }

  /// Executes the fused Wave32 top-8 router pass for one token (256 logits).
  /// Returns false if the optimization is disabled (default-OFF) or input is null.
  static bool execute(const float* logits_256,
                      const Wave32RouterTop8Config& cfg,
                      Wave32RouterTop8Result& out) noexcept {
    if (!cfg.enabled || logits_256 == nullptr) {
      return false;
    }

    Wave32RouterLdsStaging lds{};
    std::array<std::array<float, kR21LogitsPerLane>, kR21Wave32Size> lane_regs{};
    std::array<std::array<Candidate, kR21TopK>, kR21Wave32Size> lane_top{};
    std::uint32_t sanitized_count = 0U;

    // Phase 1: Coalesced Wave32 strided load (32 lanes x 8 logits/lane), local max & local sort.
    for (std::uint32_t lane = 0U; lane < kR21Wave32Size; ++lane) {
      float local_max = -std::numeric_limits<float>::infinity();
      for (std::uint32_t i = 0U; i < kR21LogitsPerLane; ++i) {
        const std::uint32_t expert_id = lane + kR21Wave32Size * i;
        float val = logits_256[expert_id];
        if (!std::isfinite(val)) {
          ++sanitized_count;
          val = (val > 0.0f) ? std::numeric_limits<float>::max()
                             : -std::numeric_limits<float>::infinity();
        }
        lane_regs[lane][i] = val;
        if (val > local_max) {
          local_max = val;
        }
        lane_top[lane][i] = Candidate{val, expert_id};
      }
      lds.lane_max[lane] = local_max;
      sort_8_desc(lane_top[lane]);
      for (std::uint32_t k = 0U; k < kR21TopK; ++k) {
        lds.lane_top_vals[lane * kR21TopK + k] = lane_top[lane][k].value;
        lds.lane_top_ids[lane * kR21TopK + k] = lane_top[lane][k].id;
      }
    }

    // Phase 2: 5-stage Wave32 binary tree reduction for exact global max and exact top-8 merge.
    for (std::uint32_t stride = kR21Wave32Size / 2U; stride > 0U; stride >>= 1U) {
      for (std::uint32_t lane = 0U; lane < stride; ++lane) {
        const std::uint32_t partner = lane + stride;
        if (lds.lane_max[partner] > lds.lane_max[lane]) {
          lds.lane_max[lane] = lds.lane_max[partner];
        }
        std::array<Candidate, kR21TopK> merged{};
        merge_top8(lane_top[lane], lane_top[partner], merged);
        lane_top[lane] = merged;
      }
    }

    const float global_max = lds.lane_max[0];
    const auto& final_top8 = lane_top[0];

    // Phase 3: Single-pass max-shifted exponential sum across all 256 resident logits.
    std::array<double, kR21Wave32Size> lane_sums{};
    if (std::isfinite(global_max)) {
      for (std::uint32_t lane = 0U; lane < kR21Wave32Size; ++lane) {
        double local_sum = 0.0;
        for (std::uint32_t i = 0U; i < kR21LogitsPerLane; ++i) {
          const float v = lane_regs[lane][i];
          if (std::isfinite(v)) {
            const double shifted = static_cast<double>(v) - static_cast<double>(global_max);
            local_sum += std::exp(shifted);
          }
        }
        lane_sums[lane] = local_sum;
        lds.lane_exp_sum[lane] = static_cast<float>(local_sum);
      }
      // 5-stage pairwise tree sum across 32 lanes for reproducible accuracy.
      for (std::uint32_t stride = kR21Wave32Size / 2U; stride > 0U; stride >>= 1U) {
        for (std::uint32_t lane = 0U; lane < stride; ++lane) {
          lane_sums[lane] += lane_sums[lane + stride];
          lds.lane_exp_sum[lane] = static_cast<float>(lane_sums[lane]);
        }
      }
    }

    const double full_exp_sum = lane_sums[0];

    std::array<double, kR21TopK> top8_exp{};
    double top8_exp_sum = 0.0;
    for (std::uint32_t k = 0U; k < kR21TopK; ++k) {
      out.expert_ids[k] = final_top8[k].id;
      if (std::isfinite(global_max) && std::isfinite(final_top8[k].value)) {
        const double shifted =
            static_cast<double>(final_top8[k].value) - static_cast<double>(global_max);
        top8_exp[k] = std::exp(shifted);
      } else {
        top8_exp[k] = 0.0;
      }
      top8_exp_sum += top8_exp[k];
    }

    // Phase 4: Exact probability emission with zero-contribution and underflow guards.
    RouterGuardReport guard{};
    guard.non_finite_logits_sanitized = sanitized_count;
    guard.max_logit = global_max;
    guard.full_256_exp_sum = static_cast<float>(full_exp_sum);

    const double eps = static_cast<double>(cfg.underflow_epsilon);
    const double denom = cfg.renormalize_top8 ? top8_exp_sum : full_exp_sum;

    if (!(denom > eps) || !std::isfinite(denom)) {
      guard.denominator_underflow_guarded = true;
      const float uniform_w = 1.0f / static_cast<float>(kR21TopK);
      for (std::uint32_t k = 0U; k < kR21TopK; ++k) {
        out.weights[k] = uniform_w;
      }
      guard.top8_prob_mass = 1.0f;
      guard.zero_contribution_experts = 0U;
    } else {
      double mass = 0.0;
      for (std::uint32_t k = 0U; k < kR21TopK; ++k) {
        const double w = top8_exp[k] / denom;
        const float wf = static_cast<float>(w);
        out.weights[k] = wf;
        if (full_exp_sum > eps && std::isfinite(full_exp_sum)) {
          mass += top8_exp[k] / full_exp_sum;
        }
        if (wf <= cfg.underflow_epsilon) {
          ++guard.zero_contribution_experts;
        }
      }
      guard.top8_prob_mass = static_cast<float>(mass);
    }

    out.guard = guard;
    return true;
  }

 private:
  /// Insertion sort for 8 elements in descending order with deterministic lowest-ID tiebreak.
  STRATA_R21_HD static void sort_8_desc(std::array<Candidate, kR21TopK>& arr) noexcept {
    for (std::uint32_t i = 1U; i < kR21TopK; ++i) {
      const Candidate key = arr[i];
      std::uint32_t j = i;
      while (j > 0U && is_better(key, arr[j - 1U])) {
        arr[j] = arr[j - 1U];
        --j;
      }
      arr[j] = key;
    }
  }

  /// Exact merge of two descending-sorted 8-element arrays into the top-8 sorted result.
  STRATA_R21_HD static void merge_top8(const std::array<Candidate, kR21TopK>& a,
                                       const std::array<Candidate, kR21TopK>& b,
                                       std::array<Candidate, kR21TopK>& dst) noexcept {
    std::uint32_t ia = 0U;
    std::uint32_t ib = 0U;
    for (std::uint32_t k = 0U; k < kR21TopK; ++k) {
      if (is_better(a[ia], b[ib])) {
        dst[k] = a[ia++];
      } else {
        dst[k] = b[ib++];
      }
    }
  }
};

}  // namespace strata::kernels
