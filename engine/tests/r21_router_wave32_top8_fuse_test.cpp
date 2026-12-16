#include "strata/kernels/r21_router_wave32_top8_fuse.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <vector>

namespace {

using strata::kernels::RouterLayerAccounting;
using strata::kernels::Wave32RouterLdsStaging;
using strata::kernels::Wave32RouterTop8Config;
using strata::kernels::Wave32RouterTop8Fuser;
using strata::kernels::Wave32RouterTop8Result;
using strata::kernels::kR21NumExperts;
using strata::kernels::kR21TopK;

struct RefPair {
  float val;
  std::uint32_t id;
};

struct RefResult {
  std::array<std::uint32_t, kR21TopK> ids{};
  std::array<float, kR21TopK> weights{};
};

RefResult reference_full_sort_router(const std::array<float, kR21NumExperts>& logits,
                                     bool renormalize_top8,
                                     float underflow_epsilon = 1e-30f) {
  std::array<RefPair, kR21NumExperts> pairs{};
  for (std::uint32_t i = 0U; i < kR21NumExperts; ++i) {
    float v = logits[i];
    if (!std::isfinite(v)) {
      v = (v > 0.0f) ? std::numeric_limits<float>::max()
                     : -std::numeric_limits<float>::infinity();
    }
    pairs[i] = RefPair{v, i};
  }

  std::sort(pairs.begin(), pairs.end(), [](const RefPair& a, const RefPair& b) {
    return (a.val > b.val) || (a.val == b.val && a.id < b.id);
  });

  const double max_val = static_cast<double>(pairs[0].val);
  double full_sum = 0.0;
  if (std::isfinite(max_val)) {
    for (const auto& p : pairs) {
      if (std::isfinite(p.val)) {
        full_sum += std::exp(static_cast<double>(p.val) - max_val);
      }
    }
  }

  std::array<double, kR21TopK> top8_exp{};
  double top8_sum = 0.0;
  RefResult res{};
  for (std::uint32_t k = 0U; k < kR21TopK; ++k) {
    res.ids[k] = pairs[k].id;
    if (std::isfinite(max_val) && std::isfinite(pairs[k].val)) {
      top8_exp[k] = std::exp(static_cast<double>(pairs[k].val) - max_val);
    } else {
      top8_exp[k] = 0.0;
    }
    top8_sum += top8_exp[k];
  }

  const double denom = renormalize_top8 ? top8_sum : full_sum;
  if (!(denom > static_cast<double>(underflow_epsilon)) || !std::isfinite(denom)) {
    for (std::uint32_t k = 0U; k < kR21TopK; ++k) {
      res.weights[k] = 1.0f / static_cast<float>(kR21TopK);
    }
  } else {
    for (std::uint32_t k = 0U; k < kR21TopK; ++k) {
      res.weights[k] = static_cast<float>(top8_exp[k] / denom);
    }
  }
  return res;
}

bool fail(const char* msg) {
  std::cerr << "[FAIL] " << msg << "\n";
  return false;
}

}  // namespace

int main() {
  // 1. Verify default-OFF invariant and alignment contracts.
  {
    const Wave32RouterTop8Config default_cfg{};
    if (default_cfg.enabled) {
      return fail("Default config must be OFF.") ? 0 : 1;
    }
    std::array<float, kR21NumExperts> zeros{};
    Wave32RouterTop8Result res{};
    if (Wave32RouterTop8Fuser::execute(zeros.data(), default_cfg, res)) {
      return fail("execute() must return false when config.enabled is false.") ? 0 : 1;
    }
    if (alignof(Wave32RouterLdsStaging) < 16U || (sizeof(Wave32RouterLdsStaging) % 16U) != 0U) {
      return fail("Wave32RouterLdsStaging violates 16-byte alignment contract.") ? 0 : 1;
    }
  }

  // 2. Verify 40-layer launch & scratch accounting.
  {
    Wave32RouterTop8Config cfg{};
    cfg.enabled = true;
    cfg.num_moe_layers = 40U;
    const RouterLayerAccounting acc = Wave32RouterTop8Fuser::compute_accounting(1U, cfg);
    if (acc.baseline_total_launches != 120U || acc.fused_total_launches != 40U ||
        acc.saved_launches != 80U || acc.fused_global_scratch_bytes != 0U ||
        acc.baseline_global_scratch_bytes != 3072U) {
      return fail("40-layer launch/scratch accounting mismatch.") ? 0 : 1;
    }
  }

  // 3. Exhaustive 1,000-distribution parity suite across both full-256 and top-8 renormalized modes.
  std::mt19937 rng(20261216U);
  std::normal_distribution<float> norm_std(0.0f, 1.0f);
  std::normal_distribution<float> norm_wide(0.0f, 6.0f);
  std::uniform_real_distribution<float> unif_10(-10.0f, 10.0f);
  std::uniform_real_distribution<float> unif_01(0.0f, 1.0f);

  std::uint64_t total_id_mismatches = 0U;
  double max_abs_err_full256 = 0.0;
  double max_abs_err_renorm8 = 0.0;
  std::uint64_t zero_contrib_events = 0U;

  constexpr std::uint32_t kTotalDistributions = 1000U;
  for (std::uint32_t t = 0U; t < kTotalDistributions; ++t) {
    std::array<float, kR21NumExperts> logits{};

    if (t < 400U) {
      // Random Gaussian / uniform router distributions.
      for (std::uint32_t i = 0U; i < kR21NumExperts; ++i) {
        if (t % 3U == 0U) {
          logits[i] = norm_std(rng);
        } else if (t % 3U == 1U) {
          logits[i] = norm_wide(rng);
        } else {
          logits[i] = unif_10(rng);
        }
      }
    } else if (t < 600U) {
      // Tied distributions stressing lowest-ID deterministic tie-breaking across lanes.
      if (t == 400U) {
        logits.fill(0.0f);
      } else if (t == 401U) {
        logits.fill(-3.5f);
      } else {
        const std::uint32_t num_buckets = 2U + (t % 7U);
        for (std::uint32_t i = 0U; i < kR21NumExperts; ++i) {
          const std::uint32_t bucket = (i * 17U + t) % num_buckets;
          logits[i] = static_cast<float>(bucket) * 0.5f - 1.0f;
        }
      }
    } else if (t < 800U) {
      // Extreme-magnitude distributions (+1e5, -1e5, sharp spikes triggering underflow guards).
      if (t % 4U == 0U) {
        for (std::uint32_t i = 0U; i < kR21NumExperts; ++i) {
          logits[i] = 1.0e5f + unif_10(rng);
        }
      } else if (t % 4U == 1U) {
        for (std::uint32_t i = 0U; i < kR21NumExperts; ++i) {
          logits[i] = -1.0e5f + unif_10(rng);
        }
      } else if (t % 4U == 2U) {
        for (std::uint32_t i = 0U; i < kR21NumExperts; ++i) {
          logits[i] = -500.0f + unif_01(rng);
        }
        logits[(t * 13U) % kR21NumExperts] = 500.0f;
        logits[(t * 29U + 7U) % kR21NumExperts] = 499.5f;
      } else {
        for (std::uint32_t i = 0U; i < kR21NumExperts; ++i) {
          logits[i] = (unif_01(rng) - 0.5f) * 2.0e4f;
        }
      }
    } else {
      // Near-uniform distributions with tiny perturbations.
      const float base = static_cast<float>(static_cast<int>(t) - 900) * 0.25f;
      const float scale = (t % 2U == 0U) ? 1e-5f : 1e-6f;
      for (std::uint32_t i = 0U; i < kR21NumExperts; ++i) {
        logits[i] = base + scale * unif_01(rng);
      }
    }

    for (bool renorm : {false, true}) {
      Wave32RouterTop8Config cfg{};
      cfg.enabled = true;
      cfg.renormalize_top8 = renorm;

      Wave32RouterTop8Result fused{};
      if (!Wave32RouterTop8Fuser::execute(logits.data(), cfg, fused)) {
        return fail("execute() failed on valid enabled config.") ? 0 : 1;
      }
      const RefResult ref = reference_full_sort_router(logits, renorm, cfg.underflow_epsilon);

      for (std::uint32_t k = 0U; k < kR21TopK; ++k) {
        if (fused.expert_ids[k] != ref.ids[k]) {
          ++total_id_mismatches;
        }
        const double err =
            std::fabs(static_cast<double>(fused.weights[k]) - static_cast<double>(ref.weights[k]));
        if (renorm) {
          if (err > max_abs_err_renorm8) {
            max_abs_err_renorm8 = err;
          }
        } else {
          if (err > max_abs_err_full256) {
            max_abs_err_full256 = err;
          }
        }
      }
      if (!renorm && fused.guard.zero_contribution_experts > 0U) {
        ++zero_contrib_events;
      }
    }
  }

  // 4. Verify explicit underflow / non-finite sanitization guard.
  {
    std::array<float, kR21NumExperts> pathological{};
    pathological.fill(-std::numeric_limits<float>::infinity());
    pathological[42] = std::numeric_limits<float>::quiet_NaN();

    Wave32RouterTop8Config cfg{};
    cfg.enabled = true;
    cfg.renormalize_top8 = false;

    Wave32RouterTop8Result res{};
    if (!Wave32RouterTop8Fuser::execute(pathological.data(), cfg, res)) {
      return fail("execute() failed on pathological guard test.") ? 0 : 1;
    }
    if (!res.guard.denominator_underflow_guarded ||
        res.guard.non_finite_logits_sanitized != kR21NumExperts) {
      return fail("Underflow/non-finite guard failed to trigger as expected.") ? 0 : 1;
    }
    for (std::uint32_t k = 0U; k < kR21TopK; ++k) {
      if (res.expert_ids[k] != k || std::fabs(res.weights[k] - 0.125f) > 1e-6f) {
        return fail("Underflow fallback did not produce deterministic uniform top-8.") ? 0 : 1;
      }
    }
  }

  if (total_id_mismatches != 0U) {
    std::cerr << "[FAIL] ID mismatches: " << total_id_mismatches << "\n";
    return 1;
  }
  if (max_abs_err_full256 >= 1e-6 || max_abs_err_renorm8 >= 1e-6) {
    std::cerr << "[FAIL] Weight error exceeded 1e-6: full256=" << max_abs_err_full256
              << " renorm8=" << max_abs_err_renorm8 << "\n";
    return 1;
  }

  const RouterLayerAccounting acc = Wave32RouterTop8Fuser::compute_accounting(1U);
  std::cout << std::scientific << std::setprecision(3)
            << "[PASS] r21_router_wave32_top8_fuse_test\n"
            << "  distributions_tested : " << kTotalDistributions << " (x2 modes = 2000 checks)\n"
            << "  id_mismatches        : " << total_id_mismatches << "\n"
            << "  max_err_full256      : " << max_abs_err_full256 << " (< 1e-6)\n"
            << "  max_err_renorm8      : " << max_abs_err_renorm8 << " (< 1e-6)\n"
            << "  zero_contrib_guarded : " << zero_contrib_events << " distributions\n"
            << "  launches_40_layers   : " << acc.baseline_total_launches << " -> "
            << acc.fused_total_launches << " (saved " << acc.saved_launches << ")\n"
            << "  global_scratch_bytes : " << acc.baseline_global_scratch_bytes << " -> "
            << acc.fused_global_scratch_bytes << " B/token\n"
            << "  lds_bytes_per_wave   : " << acc.lds_bytes_per_wave << " B (align="
            << alignof(Wave32RouterLdsStaging) << ")\n";
  return 0;
}
