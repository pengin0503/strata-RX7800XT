#include "strata/kernels/r22_moe_token_group_pack.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace strata::kernels;

int g_failures = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "[FAIL] " << msg << "\n";
    ++g_failures;
  }
}

/// Samples K distinct experts per token from either Uniform (alpha == 0.0) or Zipf(alpha)
/// distribution using deterministic weighted sampling without replacement (Gumbel-top-K /
/// cumulative weights) plus normalized FP32 softmax-like gate weights.
void generate_routing_table(std::mt19937_64& rng,
                            std::uint32_t batch_tokens,
                            std::uint32_t num_experts,
                            std::uint32_t top_k,
                            double zipf_alpha,
                            std::vector<std::uint32_t>& out_ids,
                            std::vector<float>& out_weights) {
  out_ids.resize(static_cast<std::size_t>(batch_tokens) * top_k);
  out_weights.resize(static_cast<std::size_t>(batch_tokens) * top_k);

  // Build deterministic expert rank permutation per layer so hot experts vary across layers.
  std::vector<std::uint32_t> rank_to_expert(num_experts);
  std::iota(rank_to_expert.begin(), rank_to_expert.end(), 0U);
  std::shuffle(rank_to_expert.begin(), rank_to_expert.end(), rng);

  std::vector<double> base_probs(num_experts, 0.0);
  for (std::uint32_t r = 0U; r < num_experts; ++r) {
    base_probs[r] = (zipf_alpha == 0.0) ? 1.0 : (1.0 / std::pow(static_cast<double>(r + 1U), zipf_alpha));
  }

  std::uniform_real_distribution<double> u01(0.0, 1.0);
  std::normal_distribution<float> logit_noise(0.0f, 0.75f);

  for (std::uint32_t t = 0U; t < batch_tokens; ++t) {
    std::vector<double> avail = base_probs;
    float w_sum = 0.0f;
    for (std::uint32_t k = 0U; k < top_k; ++k) {
      double total = 0.0;
      for (double p : avail) {
        total += p;
      }
      double target = u01(rng) * total;
      std::uint32_t chosen_rank = num_experts - 1U;
      double running = 0.0;
      for (std::uint32_t r = 0U; r < num_experts; ++r) {
        running += avail[r];
        if (running >= target && avail[r] > 0.0) {
          chosen_rank = r;
          break;
        }
      }
      avail[chosen_rank] = 0.0;  // Without replacement
      out_ids[static_cast<std::size_t>(t) * top_k + k] = rank_to_expert[chosen_rank];

      const float raw_w = std::exp(1.0f - 0.15f * static_cast<float>(k) + 0.1f * logit_noise(rng));
      out_weights[static_cast<std::size_t>(t) * top_k + k] = raw_w;
      w_sum += raw_w;
    }
    for (std::uint32_t k = 0U; k < top_k; ++k) {
      out_weights[static_cast<std::size_t>(t) * top_k + k] /= w_sum;
    }
  }
}

void test_invariants_and_optin_env() {
  // 1. Struct alignment invariants
  check(alignof(MoeTokenGroupLdsStaging) >= 16U, "LDS staging alignas(16)");
  check(sizeof(MoeTokenGroupLdsStaging) % 16U == 0U, "LDS staging multiple of 16B");
  check(alignof(MoePackedGroupDescriptor) >= 16U, "Descriptor alignas(16)");
  check(sizeof(MoePackedGroupDescriptor) % 16U == 0U, "Descriptor multiple of 16B");
  check(alignof(MoeTokenGroupPackPlan) >= 16U, "PackPlan alignas(16)");

  // 2. Default-OFF dynamic env gate (verifies live re-evaluation without static env caching)
  unsetenv(kR22MoeTokenGroupPackEnv);
  check(!is_r22_moe_token_group_pack_enabled(), "Unset env must default OFF");
  check(!MoeTokenGroupPackConfig::from_env().enabled, "Config::from_env must default OFF");

  setenv(kR22MoeTokenGroupPackEnv, "0", 1);
  check(!is_r22_moe_token_group_pack_enabled(), "Env='0' must be OFF");

  setenv(kR22MoeTokenGroupPackEnv, "false", 1);
  check(!is_r22_moe_token_group_pack_enabled(), "Env='false' must be OFF");

  setenv(kR22MoeTokenGroupPackEnv, "1", 1);
  check(is_r22_moe_token_group_pack_enabled(), "Env='1' must be ON");
  check(MoeTokenGroupPackConfig::from_env().enabled, "Config::from_env must reflect Env='1'");

  setenv(kR22MoeTokenGroupPackEnv, "TRUE", 1);
  check(is_r22_moe_token_group_pack_enabled(), "Env='TRUE' must be ON");

  setenv(kR22MoeTokenGroupPackEnv, "on", 1);
  check(is_r22_moe_token_group_pack_enabled(), "Env='on' must be ON");

  setenv(kR22MoeTokenGroupPackEnv, "0", 1);
  check(!is_r22_moe_token_group_pack_enabled(), "Dynamic re-toggle to '0' must be OFF");
  unsetenv(kR22MoeTokenGroupPackEnv);
}

void test_packer_validation_and_edge_cases() {
  MoeTokenGroupPackPlan plan{};

  // Null pointers rejected
  check(MoeTokenGroupPacker::build_plan(nullptr, nullptr, 4U, 128U, 8U, plan) ==
            MoePackStatus::kNullPointer,
        "Null pointers must return kNullPointer");

  // 100% overlap case: T=6 tokens all picking the exact same 8 experts
  std::vector<std::uint32_t> ids(6U * 8U);
  std::vector<float> weights(6U * 8U, 0.125f);
  const std::uint32_t hot8[8] = {120U, 3U, 77U, 15U, 0U, 64U, 127U, 42U};
  for (std::uint32_t t = 0U; t < 6U; ++t) {
    for (std::uint32_t k = 0U; k < 8U; ++k) {
      ids[t * 8U + k] = hot8[k];
    }
  }
  const MoePackStatus st = MoeTokenGroupPacker::build_plan(ids.data(), weights.data(), 6U, 128U, 8U, plan);
  check(st == MoePackStatus::kOk, "100% overlap pack status must be kOk");
  check(plan.active_expert_count == 8U, "100% overlap must have exactly 8 active experts");
  check(plan.dead_expert_count == 120U, "100% overlap must elide 120 dead experts");
  check(plan.max_tokens_per_expert == 6U, "Max tokens per expert must be 6");

  // Strict ascending expert_id order check
  for (std::uint32_t i = 1U; i < plan.active_expert_count; ++i) {
    check(plan.active_expert_list[i] > plan.active_expert_list[i - 1U],
          "active_expert_list must be strictly ascending");
  }
  for (std::uint32_t i = 0U; i < plan.active_expert_count; ++i) {
    check(plan.groups[i].token_bitmask == 0x3FULL, "All 6 token bits must be set");
    check(plan.groups[i].token_count == 6U, "Token count must be 6");
  }

  // Duplicate expert in same token must fail cleanly
  ids[1] = ids[0];
  check(MoeTokenGroupPacker::build_plan(ids.data(), weights.data(), 6U, 128U, 8U, plan) ==
            MoePackStatus::kDuplicateExpertInToken,
        "Duplicate expert in same token must return kDuplicateExpertInToken");

  // Out-of-range expert ID must fail cleanly
  ids[1] = 128U;
  check(MoeTokenGroupPacker::build_plan(ids.data(), weights.data(), 6U, 128U, 8U, plan) ==
            MoePackStatus::kExpertIdOutOfRange,
        "Out-of-range expert ID must return kExpertIdOutOfRange");
}

void test_fp32_rounding_before_router_add() {
  // SiLU(128) rounds to 128; after multiplication by 1/128 both
  // activations are exactly 1. With the second router product rounded
  // before the add, the two contributions cancel to +0. Contracting
  // that product into the add instead gives -2^-12.
  const float x[] = {1.0f};
  const std::uint32_t ids[] = {1U, 0U};
  const float weights[] = {1.0f, 1.0f - 0x1p-13f};
  const float w_gate[] = {128.0f, 128.0f};
  const float w_up[] = {0x1p-7f, 0x1p-7f};
  const float w_down[] = {16386.0f, -16384.0f};
  MoeTokenGroupPackPlan plan{};
  check(MoeTokenGroupPacker::build_plan(ids, weights, 1, 2, 2, plan) == MoePackStatus::kOk,
        "Contraction fixture routing must succeed");
  check(std::fma(weights[1], w_down[0], w_down[1]) == -0x1p-12f,
        "Contraction fixture must distinguish fused from rounded multiplication");
  float ref = 1.0f, packed = 1.0f;
  run_naive_per_token_moe_fp32(x, ids, weights, w_gate, w_up, w_down, 1, 2, 1, 1, &ref);
  run_packed_weight_stationary_moe_fp32(plan, x, w_gate, w_up, w_down, 1, 1, &packed);
  check(std::bit_cast<std::uint32_t>(ref) == 0U &&
        std::bit_cast<std::uint32_t>(packed) == 0U,
        "Both paths must round the product before router addition (positive zero)");
}

void test_bit_exact_fp32_parity_matrix() {
  constexpr std::uint32_t kDModel = 64U;
  constexpr std::uint32_t kDFf = 32U;
  constexpr std::uint32_t kTopK = 8U;

  std::mt19937_64 rng(2026121603ULL);
  std::normal_distribution<float> w_dist(0.0f, 0.12f);
  std::normal_distribution<float> x_dist(0.0f, 1.0f);

  const std::uint32_t expert_counts[] = {128U, 256U};
  const std::uint32_t batch_sizes[] = {3U, 4U, 6U, 16U, 32U};
  struct DistSpec {
    const char* name;
    double alpha;
  };
  const DistSpec dists[] = {
      {"Uniform", 0.0},
      {"Zipf-1.0", 1.0},
      {"Zipf-1.2", 1.2},
  };

  std::cout << "=== FP32 Bit-Exact Parity & Dead-Expert Elision Matrix (d_model=" << kDModel
            << ", d_ff=" << kDFf << ", top-8) ===\n";

  std::uint32_t cases_passed = 0U;
  std::uint32_t total_cases = 0U;

  for (std::uint32_t E : expert_counts) {
    // Allocate shared synthetic expert weights [E, d_ff, d_model] / [E, d_model, d_ff]
    std::vector<float> w_gate(static_cast<std::size_t>(E) * kDFf * kDModel);
    std::vector<float> w_up(static_cast<std::size_t>(E) * kDFf * kDModel);
    std::vector<float> w_down(static_cast<std::size_t>(E) * kDModel * kDFf);
    for (float& v : w_gate) v = w_dist(rng);
    for (float& v : w_up) v = w_dist(rng);
    for (float& v : w_down) v = w_dist(rng);

    for (const DistSpec& dist : dists) {
      for (std::uint32_t T : batch_sizes) {
        ++total_cases;
        std::vector<float> hidden_in(static_cast<std::size_t>(T) * kDModel);
        for (float& v : hidden_in) v = x_dist(rng);

        std::vector<std::uint32_t> routing_ids;
        std::vector<float> routing_weights;
        generate_routing_table(rng, T, E, kTopK, dist.alpha, routing_ids, routing_weights);

        MoeTokenGroupPackPlan plan{};
        const MoePackStatus st =
            MoeTokenGroupPacker::build_plan(routing_ids.data(), routing_weights.data(), T, E, kTopK, plan);
        check(st == MoePackStatus::kOk, "Parity matrix build_plan must succeed");

        std::vector<float> ref_out(static_cast<std::size_t>(T) * kDModel, 0.0f);
        std::vector<float> packed_out(static_cast<std::size_t>(T) * kDModel, 0.0f);
        std::uint64_t naive_loads = 0ULL;
        std::uint64_t packed_loads = 0ULL;
        std::uint64_t dead_launches = 0ULL;

        run_naive_per_token_moe_fp32(hidden_in.data(), routing_ids.data(), routing_weights.data(),
                                     w_gate.data(), w_up.data(), w_down.data(), T, kTopK, kDModel, kDFf,
                                     ref_out.data(), &naive_loads);

        run_packed_weight_stationary_moe_fp32(plan, hidden_in.data(), w_gate.data(), w_up.data(),
                                              w_down.data(), kDModel, kDFf, packed_out.data(),
                                              &packed_loads, &dead_launches);

        const MoeParityReport rep = evaluate_fp32_parity(
            ref_out.data(), packed_out.data(), T, kDModel, naive_loads, packed_loads, dead_launches);

        const bool ok = rep.is_bit_exact() &&
                        (naive_loads == static_cast<std::uint64_t>(T) * kTopK) &&
                        (packed_loads == plan.active_expert_count) &&
                        (dead_launches == 0ULL);
        check(ok, "Bit-exact FP32 parity and single-load weight-stationary contract failed");
        if (ok) {
          ++cases_passed;
        }
      }
    }
  }

  std::cout << "Parity cases passed: " << cases_passed << "/" << total_cases
            << " (max_ulp=0, max_abs_diff=0.0, Delta-KLD=0.0, dead_expert_launches=0)\n\n";
}

void run_40_layer_accounting_benchmark() {
  constexpr std::uint32_t kLayers = 40U;
  constexpr std::uint32_t kTopK = 8U;
  // Realistic RX 7800 XT MoE dimensions (e.g., Qwen3-30B-A3B style: d_model=2048, d_ff=768, Q4_K_M ~4.5 bpw = 9/16 B)
  constexpr std::uint32_t kDModel = 2048U;
  constexpr std::uint32_t kDFf = 768U;
  constexpr std::uint64_t kBytesPerExpertQ4KM = compute_expert_weight_bytes(kDModel, kDFf, 9ULL, 16ULL);

  const std::uint32_t expert_counts[] = {128U, 256U};
  const std::uint32_t batch_sizes[] = {3U, 4U, 6U, 16U, 32U, 64U};
  struct DistSpec {
    const char* name;
    double alpha;
  };
  const DistSpec dists[] = {
      {"Uniform", 0.0},
      {"Zipf-1.0", 1.0},
      {"Zipf-1.2", 1.2},
  };

  std::cout << "=== 40-Layer MoE Weight-Read Reduction & Launch Savings Benchmark ===\n";
  std::cout << "Reference expert footprint (d_model=" << kDModel << ", d_ff=" << kDFf
            << ", Q4_K_M 4.5bpw): " << std::fixed << std::setprecision(3)
            << (static_cast<double>(kBytesPerExpertQ4KM) / (1024.0 * 1024.0)) << " MiB/expert\n\n";

  std::cout << std::left << std::setw(6) << "E"
            << std::setw(10) << "Dist"
            << std::setw(5) << "T"
            << std::setw(10) << "Act/L"
            << std::setw(10) << "WtRed(%)"
            << std::setw(9) << "Reuse"
            << std::setw(10) << "Naive40L"
            << std::setw(10) << "Pack40L"
            << std::setw(11) << "SavePT40L"
            << std::setw(11) << "SaveFG40L"
            << std::setw(11) << "DeadElid"
            << std::setw(10) << "SaveMiB"
            << "MALL\n";

  std::mt19937_64 rng(2026121640ULL);

  for (std::uint32_t E : expert_counts) {
    for (const DistSpec& dist : dists) {
      for (std::uint32_t T : batch_sizes) {
        std::vector<MoeTokenGroupPackPlan> plans(kLayers);
        for (std::uint32_t l = 0U; l < kLayers; ++l) {
          std::vector<std::uint32_t> ids;
          std::vector<float> weights;
          generate_routing_table(rng, T, E, kTopK, dist.alpha, ids, weights);
          const MoePackStatus st =
              MoeTokenGroupPacker::build_plan(ids.data(), weights.data(), T, E, kTopK, plans[l]);
          check(st == MoePackStatus::kOk, "40-layer benchmark build_plan must succeed");
        }

        const MoeTokenGroupAccounting acc =
            MoeTokenGroupPacker::compute_accounting(plans, kBytesPerExpertQ4KM, kDModel);

        const double saved_mib =
            static_cast<double>(acc.saved_weight_read_bytes) / (1024.0 * 1024.0);

        check(acc.packed_active_launches + acc.dead_experts_elided == acc.naive_full_grid_launches,
              "active + dead must equal full grid launches");
        check(acc.packed_active_launches + acc.redundant_weight_reads_saved == acc.naive_per_token_launches,
              "active + saved must equal naive per-token launches");
        check(acc.slot_buffer_fits_in_mall, "Slot reduction buffer must fit in 64 MiB MALL");

        std::cout << std::left << std::setw(6) << E
                  << std::setw(10) << dist.name
                  << std::setw(5) << T
                  << std::setw(10) << std::fixed << std::setprecision(2) << acc.avg_active_experts_per_layer
                  << std::setw(10) << std::setprecision(2) << acc.weight_read_reduction_pct
                  << std::setw(9) << std::setprecision(2) << acc.weight_reuse_factor
                  << std::setw(10) << acc.naive_per_token_launches
                  << std::setw(10) << acc.packed_active_launches
                  << std::setw(11) << acc.redundant_weight_reads_saved
                  << std::setw(11) << (acc.naive_full_grid_launches - acc.packed_active_launches)
                  << std::setw(11) << acc.dead_experts_elided
                  << std::setw(10) << std::setprecision(1) << saved_mib
                  << (acc.slot_buffer_fits_in_mall ? "OK" : "OVER") << "\n";
      }
    }
  }
}

}  // namespace

int main() {
  test_invariants_and_optin_env();
  test_packer_validation_and_edge_cases();
  test_fp32_rounding_before_router_add();
  test_bit_exact_fp32_parity_matrix();
  run_40_layer_accounting_benchmark();

  if (g_failures != 0) {
    std::cerr << "\nR22 L03 TEST SUITE FAILED (" << g_failures << " failures)\n";
    return 1;
  }
  std::cout << "\nALL R22 L03 TESTS PASSED (0 failures, Delta-KLD = 0.0, 0 ULP).\n";
  return 0;
}
