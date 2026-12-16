#include "engine/gpu_mcu/r24_in_wgp_dynamic_moe.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

namespace {

using namespace strata::r24::gpu_mcu;

struct RefRouteResult {
  std::vector<std::array<uint16_t, kMaxTopK>> topk_expert;
  std::vector<std::array<float, kMaxTopK>> topk_weight;
  std::vector<uint16_t> active_experts;
  std::vector<uint16_t> expert_row_offsets;
  uint32_t max_rows_per_expert = 0;
};

// Independent reference router using the same deterministic Wave32 + cross-wave
// reduction order and lower-index tie-breaking.
RefRouteResult reference_route(const std::vector<float>& logits,
                               uint32_t num_rows,
                               uint32_t num_experts,
                               uint32_t top_k,
                               bool renormalize) {
  RefRouteResult res;
  res.topk_expert.resize(num_rows);
  res.topk_weight.resize(num_rows);

  std::vector<uint16_t> counts(num_experts, 0u);

  for (uint32_t r = 0; r < num_rows; ++r) {
    const float* row = logits.data() + static_cast<size_t>(r) * num_experts;
    const float row_max = detail::wgp256_reduce_max(row, num_experts);

    std::vector<float> exps(num_experts, 0.0f);
    for (uint32_t e = 0; e < num_experts; ++e) {
      exps[e] = std::exp(row[e] - row_max);
    }
    const float sum_exp = detail::wgp256_reduce_sum(exps.data(), num_experts);

    std::vector<float> probs(num_experts, 0.0f);
    for (uint32_t e = 0; e < num_experts; ++e) {
      probs[e] = exps[e] / sum_exp;
    }

    std::vector<uint16_t> order(num_experts);
    std::iota(order.begin(), order.end(), static_cast<uint16_t>(0));
    std::stable_sort(order.begin(), order.end(), [&](uint16_t a, uint16_t b) {
      if (probs[a] != probs[b]) {
        return probs[a] > probs[b];
      }
      return a < b;
    });

    float top_sum = 0.0f;
    for (uint32_t k = 0; k < top_k; ++k) {
      res.topk_expert[r][k] = order[k];
      res.topk_weight[r][k] = probs[order[k]];
      top_sum = top_sum + probs[order[k]];
      counts[order[k]] = static_cast<uint16_t>(counts[order[k]] + 1u);
    }
    if (renormalize) {
      for (uint32_t k = 0; k < top_k; ++k) {
        res.topk_weight[r][k] = res.topk_weight[r][k] / top_sum;
      }
    }
  }

  uint16_t offset = 0u;
  for (uint32_t e = 0; e < num_experts; ++e) {
    if (counts[e] > 0u) {
      res.active_experts.push_back(static_cast<uint16_t>(e));
      res.expert_row_offsets.push_back(offset);
      offset = static_cast<uint16_t>(offset + counts[e]);
      res.max_rows_per_expert = std::max<uint32_t>(res.max_rows_per_expert, counts[e]);
    }
  }
  res.expert_row_offsets.push_back(offset);
  return res;
}

// Track A unfused 3-stage reference for hc=4 Combine -> HyperApply -> RMSNorm.
void reference_unfused_hc4(const InWgpMoeRouterLds& router_lds,
                           const std::vector<float>& compacted_expert_out,
                           const std::vector<float>& h_in,
                           const Hc4HyperParams& params,
                           const std::vector<float>& rms_gamma,
                           std::vector<float>& h_out,
                           std::vector<float>& norm_out) {
  const uint32_t B = router_lds.num_rows;
  const uint32_t K = router_lds.top_k;
  const uint32_t D = params.hidden_dim;

  // Stage 1: Separate MoE Combine kernel -> moe_combined[B, D]
  std::vector<float> moe_combined(static_cast<size_t>(B) * D, 0.0f);
  for (uint32_t r = 0; r < B; ++r) {
    for (uint32_t d = 0; d < D; ++d) {
      float acc = 0.0f;
      for (uint32_t k = 0; k < K; ++k) {
        const uint16_t slot = router_lds.slot_row_of[r][k];
        const float w = router_lds.row_weight[slot];
        acc = acc + (w * compacted_expert_out[static_cast<size_t>(slot) * D + d]);
      }
      moe_combined[static_cast<size_t>(r) * D + d] = acc;
    }
  }

  // Stage 2: Separate hc=4 HyperApply + H_pre readout kernel -> h_out[B, 4, D], x_pre[B, D]
  h_out.assign(static_cast<size_t>(B) * kHyperStreams * D, 0.0f);
  std::vector<float> x_pre(static_cast<size_t>(B) * D, 0.0f);
  for (uint32_t r = 0; r < B; ++r) {
    for (uint32_t d = 0; d < D; ++d) {
      const float moe_y = moe_combined[static_cast<size_t>(r) * D + d];
      float pre_acc = 0.0f;
      for (uint32_t s = 0; s < kHyperStreams; ++s) {
        float mixed = 0.0f;
        for (uint32_t t = 0; t < kHyperStreams; ++t) {
          const float in_t = h_in[(static_cast<size_t>(r) * kHyperStreams + t) * D + d];
          mixed = mixed + (params.h_res[s][t] * in_t);
        }
        const float out_s = mixed + (params.h_post[s] * moe_y);
        h_out[(static_cast<size_t>(r) * kHyperStreams + s) * D + d] = out_s;
        pre_acc = pre_acc + (params.h_pre[s] * out_s);
      }
      x_pre[static_cast<size_t>(r) * D + d] = pre_acc;
    }
  }

  // Stage 3: Separate RMSNorm kernel using the identical 256-thread strided Wave32 reduction.
  norm_out.assign(static_cast<size_t>(B) * D, 0.0f);
  for (uint32_t r = 0; r < B; ++r) {
    alignas(16) std::array<float, kWgpThreads> thread_sq{};
    thread_sq.fill(0.0f);
    for (uint32_t tid = 0; tid < kWgpThreads; ++tid) {
      float local_sq = 0.0f;
      for (uint32_t d = tid; d < D; d += kWgpThreads) {
        const float v = x_pre[static_cast<size_t>(r) * D + d];
        local_sq = local_sq + (v * v);
      }
      thread_sq[tid] = local_sq;
    }
    const float sum_sq = detail::wgp256_reduce_sum(thread_sq.data(), kWgpThreads);
    const float inv_rms = 1.0f / std::sqrt((sum_sq / static_cast<float>(D)) + params.rms_eps);
    for (uint32_t d = 0; d < D; ++d) {
      norm_out[static_cast<size_t>(r) * D + d] =
          (x_pre[static_cast<size_t>(r) * D + d] * inv_rms) * rms_gamma[d];
    }
  }
}

bool check(bool cond, const char* msg) {
  if (!cond) {
    std::cerr << "[FAIL] " << msg << "\n";
    return false;
  }
  return true;
}

bool test_router_256_top8_parity() {
  std::mt19937 rng(20261216u);
  std::uniform_real_distribution<float> dist(-6.0f, 6.0f);

  float global_max_abs_err = 0.0f;
  uint32_t exact_index_matches = 0u;
  uint32_t total_index_checks = 0u;

  for (uint32_t num_rows : {1u, 8u, 16u}) {
    for (bool renorm : {false, true}) {
      constexpr uint32_t E = 256u;
      constexpr uint32_t K = 8u;
      std::vector<float> logits(static_cast<size_t>(num_rows) * E);
      for (float& v : logits) {
        v = dist(rng);
      }

      // Inject deliberate exact ties on row 0 to validate lower-index tie-breaking.
      logits[5] = 7.25f;
      logits[19] = 7.25f;
      logits[128] = 7.25f;
      logits[255] = 7.25f;

      // Inject large magnitude offset on last row to test max-subtracted stability.
      const size_t last_base = static_cast<size_t>(num_rows - 1u) * E;
      for (uint32_t e = 0; e < E; ++e) {
        logits[last_base + e] += 80.0f;
      }

      InWgpMoeRouterLds lds{};
      const Status st = route_in_wgp_cooperative(logits.data(), num_rows, E, K, renorm, lds);
      if (!check(st == Status::kOk, "route_in_wgp_cooperative returned kOk")) {
        return false;
      }

      const RefRouteResult ref = reference_route(logits, num_rows, E, K, renorm);

      // Verify exact top-k indices and weights.
      for (uint32_t r = 0; r < num_rows; ++r) {
        float w_sum = 0.0f;
        for (uint32_t k = 0; k < K; ++k) {
          ++total_index_checks;
          if (lds.topk_expert[r][k] == ref.topk_expert[r][k]) {
            ++exact_index_matches;
          } else {
            return check(false, "topk_expert mismatch vs reference");
          }
          const float diff = std::fabs(lds.topk_weight[r][k] - ref.topk_weight[r][k]);
          global_max_abs_err = std::max(global_max_abs_err, diff);
          if (!check(diff == 0.0f, "topk_weight max_abs_err != 0")) {
            return false;
          }
          w_sum = w_sum + lds.topk_weight[r][k];
        }
        if (renorm) {
          if (!check(std::fabs(w_sum - 1.0f) < 1e-6f, "renormalized weights must sum to 1")) {
            return false;
          }
        }
      }

      // Verify tie-breaking order on row 0: 5 < 19 < 128 < 255 must be top 4.
      if (!check(lds.topk_expert[0][0] == 5u && lds.topk_expert[0][1] == 19u &&
                     lds.topk_expert[0][2] == 128u && lds.topk_expert[0][3] == 255u,
                 "tie-breaking did not prefer lower expert indices")) {
        return false;
      }

      // Verify compact active_experts[] and expert_row_offsets[].
      if (!check(lds.num_active_experts == ref.active_experts.size(),
                 "num_active_experts mismatch")) {
        return false;
      }
      if (!check(lds.max_rows_per_expert == ref.max_rows_per_expert,
                 "max_rows_per_expert mismatch")) {
        return false;
      }
      for (uint32_t a = 0; a < lds.num_active_experts; ++a) {
        if (!check(lds.active_experts[a] == ref.active_experts[a], "active_experts mismatch")) {
          return false;
        }
        if (!check(lds.expert_row_offsets[a] == ref.expert_row_offsets[a],
                   "expert_row_offsets mismatch")) {
          return false;
        }
      }
      if (!check(lds.expert_row_offsets[lds.num_active_experts] == num_rows * K,
                 "final expert_row_offsets != num_rows * top_k")) {
        return false;
      }

      // Verify bijection between slot_row_of[r][k] and row_token[] / row_topk_slot[] / row_weight[].
      std::vector<uint8_t> seen(num_rows * K, 0u);
      for (uint32_t r = 0; r < num_rows; ++r) {
        for (uint32_t k = 0; k < K; ++k) {
          const uint16_t slot = lds.slot_row_of[r][k];
          if (!check(slot < num_rows * K && seen[slot] == 0u, "slot_row_of bijection violated")) {
            return false;
          }
          seen[slot] = 1u;
          if (!check(lds.row_token[slot] == r && lds.row_topk_slot[slot] == k &&
                         lds.row_weight[slot] == lds.topk_weight[r][k],
                     "compacted row metadata mismatch")) {
            return false;
          }
          const uint16_t e = lds.topk_expert[r][k];
          const uint16_t a = lds.expert_to_active_slot[e];
          if (!check(slot >= lds.expert_row_offsets[a] && slot < lds.expert_row_offsets[a + 1],
                     "compacted slot outside active expert slice")) {
            return false;
          }
        }
      }
    }
  }

  // Verify non-finite input guard.
  std::vector<float> bad_logits(256u, 0.0f);
  bad_logits[42] = std::numeric_limits<float>::quiet_NaN();
  InWgpMoeRouterLds bad_lds{};
  if (!check(route_in_wgp_cooperative(bad_logits.data(), 1u, 256u, 8u, true, bad_lds) ==
                 Status::kNonFiniteInput,
             "NaN input must return kNonFiniteInput")) {
    return false;
  }

  std::cout << "[PASS] Router 256-expert top-8 parity: "
            << "lds_bytes=" << sizeof(InWgpMoeRouterLds) << "/" << kRouterLdsBudgetBytes
            << ", max_abs_err=" << std::setprecision(9) << global_max_abs_err
            << ", exact_index_matches=" << exact_index_matches << "/" << total_index_checks
            << "\n";
  return true;
}

bool test_dynamic_aql_rewrite() {
  MoeDispatchBindingConfig cfg{};
  cfg.total_experts = 256u;
  cfg.workgroup_count_x = 16u;
  cfg.workgroup_count_y = 1u;
  cfg.dense_wmma_row_threshold = 4u;

  AqlKernelDispatchPacket pkt{};
  pkt.header = 0x1402u;
  pkt.setup = 3u;

  // Case A: Skewed batch (16 tokens x top-8 all hitting experts 0..7 -> 8 active, max_rows=16).
  {
    std::vector<float> logits(16u * 256u, -10.0f);
    for (uint32_t r = 0; r < 16u; ++r) {
      for (uint32_t e = 0; e < 8u; ++e) {
        logits[static_cast<size_t>(r) * 256u + e] = 10.0f - static_cast<float>(e) * 0.1f;
      }
    }
    InWgpMoeRouterLds lds{};
    MoeDispatchRewriteMetrics m{};
    if (!check(route_in_wgp_cooperative(logits.data(), 16u, 256u, 8u, true, lds) == Status::kOk,
               "skewed route failed")) {
      return false;
    }
    if (!check(rewrite_moe_dispatch_binding(lds, cfg, pkt, m) == Status::kOk,
               "skewed rewrite failed")) {
      return false;
    }
    if (!check(m.selected_variant == MoeKernelVariant::kVariantDenseWmma,
               "skewed batch must select kVariantDenseWmma")) {
      return false;
    }
    if (!check(m.dynamic_workgroup_count_z == 8u && m.max_rows_per_expert == 16u &&
                   pkt.grid_size_z == 8u * cfg.dense_wg_size_z &&
                   pkt.kernel_object == cfg.dense_wmma_kernel_object &&
                   pkt.group_segment_size == cfg.dense_group_segment_size &&
                   m.wasted_ctas_saved == 248ull * 16ull && m.cpu_roundtrip_count == 0u,
               "skewed AQL rewrite fields mismatch")) {
      return false;
    }
    std::cout << "[PASS] Dynamic AQL Rewrite (Skewed B=16,E=256,K=8): "
              << "variant=kVariantDenseWmma, active_z=" << m.dynamic_workgroup_count_z << "/"
              << m.static_workgroup_count_z << ", max_rows=" << m.max_rows_per_expert
              << ", ctas=" << m.dynamic_total_ctas << "/" << m.static_total_ctas
              << ", saved=" << m.wasted_ctas_saved << ", reduction=" << std::fixed
              << std::setprecision(3) << (m.cta_reduction_ratio * 100.0) << "%\n";
  }

  // Case B: Uniform / dispersed batch (16 tokens x top-8 across 128 distinct experts -> max_rows=1).
  {
    std::vector<float> logits(16u * 256u, -10.0f);
    for (uint32_t r = 0; r < 16u; ++r) {
      for (uint32_t k = 0; k < 8u; ++k) {
        const uint32_t e = r * 8u + k;
        logits[static_cast<size_t>(r) * 256u + e] = 10.0f - static_cast<float>(k) * 0.1f;
      }
    }
    InWgpMoeRouterLds lds{};
    MoeDispatchRewriteMetrics m{};
    if (!check(route_in_wgp_cooperative(logits.data(), 16u, 256u, 8u, true, lds) == Status::kOk,
               "uniform route failed")) {
      return false;
    }
    if (!check(rewrite_moe_dispatch_binding(lds, cfg, pkt, m) == Status::kOk,
               "uniform rewrite failed")) {
      return false;
    }
    if (!check(m.selected_variant == MoeKernelVariant::kVariantSparseGemv,
               "uniform dispersed batch must select kVariantSparseGemv")) {
      return false;
    }
    if (!check(m.dynamic_workgroup_count_z == 128u && m.max_rows_per_expert == 1u &&
                   pkt.grid_size_z == 128u * cfg.sparse_wg_size_z &&
                   pkt.kernel_object == cfg.sparse_gemv_kernel_object &&
                   pkt.group_segment_size == cfg.sparse_group_segment_size &&
                   m.wasted_ctas_saved == 128ull * 16ull && m.cpu_roundtrip_count == 0u,
               "uniform AQL rewrite fields mismatch")) {
      return false;
    }
    std::cout << "[PASS] Dynamic AQL Rewrite (Uniform B=16,E=256,K=8): "
              << "variant=kVariantSparseGemv, active_z=" << m.dynamic_workgroup_count_z << "/"
              << m.static_workgroup_count_z << ", max_rows=" << m.max_rows_per_expert
              << ", ctas=" << m.dynamic_total_ctas << "/" << m.static_total_ctas
              << ", saved=" << m.wasted_ctas_saved << ", reduction=" << std::fixed
              << std::setprecision(3) << (m.cta_reduction_ratio * 100.0) << "%\n";
  }

  // Case C: Single-token decode (B=1, E=256, K=8 -> 8 active experts, max_rows=1 -> SparseGemv).
  {
    std::vector<float> logits(256u, -5.0f);
    for (uint32_t k = 0; k < 8u; ++k) {
      logits[k * 31u] = 8.0f - static_cast<float>(k) * 0.25f;
    }
    InWgpMoeRouterLds lds{};
    MoeDispatchRewriteMetrics m{};
    if (!check(route_in_wgp_cooperative(logits.data(), 1u, 256u, 8u, true, lds) == Status::kOk,
               "decode route failed")) {
      return false;
    }
    if (!check(rewrite_moe_dispatch_binding(lds, cfg, pkt, m) == Status::kOk,
               "decode rewrite failed")) {
      return false;
    }
    if (!check(m.selected_variant == MoeKernelVariant::kVariantSparseGemv &&
                   m.dynamic_workgroup_count_z == 8u && m.max_rows_per_expert == 1u &&
                   m.wasted_ctas_saved == 248ull * 16ull,
               "decode AQL rewrite mismatch")) {
      return false;
    }
    std::cout << "[PASS] Dynamic AQL Rewrite (Decode B=1,E=256,K=8): "
              << "variant=kVariantSparseGemv, active_z=" << m.dynamic_workgroup_count_z << "/"
              << m.static_workgroup_count_z << ", max_rows=" << m.max_rows_per_expert
              << ", ctas=" << m.dynamic_total_ctas << "/" << m.static_total_ctas
              << ", saved=" << m.wasted_ctas_saved << ", reduction=" << std::fixed
              << std::setprecision(3) << (m.cta_reduction_ratio * 100.0) << "%\n";
  }

  return true;
}

bool test_hc4_combine_hyperapply_rmsnorm_0ulp() {
  std::mt19937 rng(987654321u);
  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
  std::uniform_real_distribution<float> gamma_dist(0.5f, 1.5f);

  uint32_t global_max_ulp = 0u;
  float global_max_abs_err = 0.0f;
  uint64_t total_checked_floats = 0u;

  for (uint32_t D : {768u, 2048u}) {
    constexpr uint32_t B = 16u;
    constexpr uint32_t E = 256u;
    constexpr uint32_t K = 8u;

    std::vector<float> logits(static_cast<size_t>(B) * E);
    for (float& v : logits) {
      v = dist(rng);
    }

    InWgpMoeRouterLds lds{};
    if (!check(route_in_wgp_cooperative(logits.data(), B, E, K, true, lds) == Status::kOk,
               "hc4 router setup failed")) {
      return false;
    }

    std::vector<float> compacted_expert_out(static_cast<size_t>(lds.total_assignments) * D);
    for (float& v : compacted_expert_out) {
      v = dist(rng);
    }

    std::vector<float> h_in(static_cast<size_t>(B) * kHyperStreams * D);
    for (float& v : h_in) {
      v = dist(rng);
    }

    std::vector<float> rms_gamma(D);
    for (float& v : rms_gamma) {
      v = gamma_dist(rng);
    }

    Hc4HyperParams params{};
    params.hidden_dim = D;
    params.rms_eps = 1e-6f;
    // Doubly-stochastic-like residual mixing matrix (hc=4).
    const float h_res_init[4][4] = {
        {0.70f, 0.10f, 0.10f, 0.10f},
        {0.10f, 0.70f, 0.10f, 0.10f},
        {0.10f, 0.10f, 0.70f, 0.10f},
        {0.10f, 0.10f, 0.10f, 0.70f},
    };
    for (uint32_t s = 0; s < kHyperStreams; ++s) {
      params.h_post[s] = 0.25f + 0.05f * static_cast<float>(s);
      params.h_pre[s] = 0.25f;
      for (uint32_t t = 0; t < kHyperStreams; ++t) {
        params.h_res[s][t] = h_res_init[s][t];
      }
    }

    std::vector<float> h_out_fused(static_cast<size_t>(B) * kHyperStreams * D, 0.0f);
    std::vector<float> norm_out_fused(static_cast<size_t>(B) * D, 0.0f);
    Hc4FusionStats stats{};

    const Status st = fuse_in_wgp_hc4_combine_hyperapply_rmsnorm(lds,
                                                                 compacted_expert_out.data(),
                                                                 h_in.data(),
                                                                 params,
                                                                 rms_gamma.data(),
                                                                 h_out_fused.data(),
                                                                 norm_out_fused.data(),
                                                                 stats);
    if (!check(st == Status::kOk, "hc4 fused call returned kOk")) {
      return false;
    }
    if (!check(stats.extra_kernel_launches == 0u && stats.non_finite_count == 0u &&
                   stats.rows_processed == B && stats.hidden_dim == D,
               "hc4 stats invariant violated")) {
      return false;
    }

    std::vector<float> h_out_ref;
    std::vector<float> norm_out_ref;
    reference_unfused_hc4(
        lds, compacted_expert_out, h_in, params, rms_gamma, h_out_ref, norm_out_ref);

    for (size_t i = 0; i < h_out_fused.size(); ++i) {
      if (!check(std::isfinite(h_out_fused[i]), "non-finite h_out_fused")) {
        return false;
      }
      const uint32_t ulp = float_ulp_distance(h_out_fused[i], h_out_ref[i]);
      const float err = std::fabs(h_out_fused[i] - h_out_ref[i]);
      global_max_ulp = std::max(global_max_ulp, ulp);
      global_max_abs_err = std::max(global_max_abs_err, err);
      ++total_checked_floats;
    }
    for (size_t i = 0; i < norm_out_fused.size(); ++i) {
      if (!check(std::isfinite(norm_out_fused[i]), "non-finite norm_out_fused")) {
        return false;
      }
      const uint32_t ulp = float_ulp_distance(norm_out_fused[i], norm_out_ref[i]);
      const float err = std::fabs(norm_out_fused[i] - norm_out_ref[i]);
      global_max_ulp = std::max(global_max_ulp, ulp);
      global_max_abs_err = std::max(global_max_abs_err, err);
      ++total_checked_floats;
    }
  }

  if (!check(global_max_ulp == 0u && global_max_abs_err == 0.0f,
             "hc=4 Combine+HyperApply+RMSNorm failed 0-ULP parity")) {
    return false;
  }

  std::cout << "[PASS] hc=4 Combine+HyperApply+RMSNorm Track-A parity: "
            << "checked_floats=" << total_checked_floats << ", max_ulp=" << global_max_ulp
            << ", max_abs_err=" << std::setprecision(9) << global_max_abs_err
            << ", non_finite=0, extra_kernel_launches=0\n";
  return true;
}

}  // namespace

int main() {
  bool ok = true;
  ok = test_router_256_top8_parity() && ok;
  ok = test_dynamic_aql_rewrite() && ok;
  ok = test_hc4_combine_hyperapply_rmsnorm_0ulp() && ok;

  if (!ok) {
    std::cerr << "OVERALL: FAIL\n";
    return 1;
  }
  std::cout << "OVERALL: ALL TESTS PASS\n";
  return 0;
}
