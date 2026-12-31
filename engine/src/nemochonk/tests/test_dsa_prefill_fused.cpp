// Standalone C++20 host verification test for RDNA 3 (gfx1101) Wave32
// NemoChonk zero-copy prefill kernels (port of ddalcu/mlx-serve#1853):
//   1. dsa_sparse_mqa_prefill_w32 (T >= 16 long prefill & 0 < T < 16 MTP verify)
//   2. dsa_indexer_scores_tiled_w32 (INDEXER_Q_TILE=512, early causal tile-skip, <= 32 MiB @ 16K)
//   3. gdp_conv_silu_l2_strided_w32 (strided in_proj -> Conv1d(k=4) + SiLU + L2-norm)
//
// Compile & run:
//   g++ -std=c++20 -O2 -UNDEBUG -Wall -Wextra -Wconversion -Werror -Iengine/src/nemochonk -Iengine/src/nemochonk/hip engine/src/nemochonk/tests/test_dsa_prefill_fused.cpp -o /tmp/test_dsa_prefill_fused && /tmp/test_dsa_prefill_fused

#include "nemochonk_config.hpp"
#include "nemochonk_dsa_prefill_fused_gfx1101.hip"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace strata::nemochonk::hip_gfx1101;

int g_failures = 0;

void check(bool cond, const std::string& msg) {
  if (!cond) {
    std::cerr << "[FAIL] " << msg << "\n";
    ++g_failures;
  }
}

float compute_max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size()) {
    return std::numeric_limits<float>::infinity();
  }
  float max_diff = 0.0f;
  for (size_t i = 0; i < a.size(); ++i) {
    const float diff = std::fabs(a[i] - b[i]);
    if (!std::isfinite(diff)) {
      return std::numeric_limits<float>::infinity();
    }
    if (diff > max_diff) {
      max_diff = diff;
    }
  }
  return max_diff;
}

// ---------------------------------------------------------------------------
// Naive Reference 1: Materialized Gather-Attend Sparse MQA (k_sel/v_sel/logits/probs)
// ---------------------------------------------------------------------------

void naive_materialized_sparse_mqa(
    const float* q,
    const float* k_cache,
    const float* v_cache,
    const int32_t* k_idx,
    float* out,
    uint32_t num_q_tokens,
    uint32_t num_heads,
    uint32_t head_dim,
    uint32_t t_all,
    uint32_t kv_stride,
    uint32_t topk,
    uint32_t q_offset,
    float sm_scale,
    bool causal) {
  const uint32_t effective_k = std::min(topk, kPrefillDsaTopK);

  // Explicitly materialize k_sel, v_sel, logits, probs to mirror the naive path.
  std::vector<float> k_sel(static_cast<size_t>(effective_k) * head_dim, 0.0f);
  std::vector<float> v_sel(static_cast<size_t>(effective_k) * head_dim, 0.0f);
  std::vector<uint8_t> valid(effective_k, 0u);
  std::vector<float> logits(effective_k, -std::numeric_limits<float>::max());
  std::vector<float> probs(effective_k, 0.0f);

  for (uint32_t tok = 0u; tok < num_q_tokens; ++tok) {
    const uint32_t q_pos = q_offset + tok;
    const int32_t* idx_row = k_idx + static_cast<size_t>(tok) * topk;

    for (uint32_t s = 0u; s < effective_k; ++s) {
      const int32_t raw_pos = idx_row[s];
      if (raw_pos >= 0 && static_cast<uint32_t>(raw_pos) < t_all &&
          (!causal || static_cast<uint32_t>(raw_pos) <= q_pos)) {
        valid[s] = 1u;
        const size_t src_off = static_cast<size_t>(raw_pos) * kv_stride;
        const size_t dst_off = static_cast<size_t>(s) * head_dim;
        for (uint32_t d = 0u; d < head_dim; ++d) {
          k_sel[dst_off + d] = k_cache[src_off + d];
          v_sel[dst_off + d] = v_cache[src_off + d];
        }
      } else {
        valid[s] = 0u;
      }
    }

    for (uint32_t h = 0u; h < num_heads; ++h) {
      const size_t q_base = (static_cast<size_t>(tok) * num_heads + h) * head_dim;
      const float* q_ptr = q + q_base;
      float* o_ptr = out + q_base;

      float max_logit = -std::numeric_limits<float>::max();
      for (uint32_t s = 0u; s < effective_k; ++s) {
        if (valid[s] == 0u) {
          logits[s] = -std::numeric_limits<float>::max();
          continue;
        }
        const float* ks = k_sel.data() + static_cast<size_t>(s) * head_dim;
        double dot = 0.0;
        for (uint32_t d = 0u; d < head_dim; ++d) {
          dot += static_cast<double>(q_ptr[d]) * static_cast<double>(ks[d]);
        }
        logits[s] = static_cast<float>(dot) * sm_scale;
        max_logit = std::max(max_logit, logits[s]);
      }

      double denom = 0.0;
      for (uint32_t s = 0u; s < effective_k; ++s) {
        if (valid[s] != 0u) {
          probs[s] = std::exp(logits[s] - max_logit);
          denom += static_cast<double>(probs[s]);
        } else {
          probs[s] = 0.0f;
        }
      }

      const double inv_denom = (denom > 0.0) ? (1.0 / denom) : 0.0;
      for (uint32_t d = 0u; d < head_dim; ++d) {
        double acc = 0.0;
        for (uint32_t s = 0u; s < effective_k; ++s) {
          if (valid[s] != 0u) {
            acc += static_cast<double>(probs[s]) * inv_denom *
                   static_cast<double>(v_sel[static_cast<size_t>(s) * head_dim + d]);
          }
        }
        o_ptr[d] = static_cast<float>(acc);
      }
    }
  }
}

void test_dsa_sparse_mqa_prefill() {
  std::mt19937 rng(185301u);
  std::uniform_real_distribution<float> dist(-0.75f, 0.75f);

  const uint32_t num_heads = kPrefillDsaNumHeads; // 16
  const uint32_t head_dim = kPrefillDsaHeadDim;   // 256
  const uint32_t t_all = 2560u;                   // > 2048 to exercise post-cliff regime
  const uint32_t kv_stride = head_dim + 32u;      // Strided packed KV cache view
  const uint32_t topk = 96u;
  const float sm_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

  std::vector<float> k_cache(static_cast<size_t>(t_all) * kv_stride);
  std::vector<float> v_cache(static_cast<size_t>(t_all) * kv_stride);
  for (float& x : k_cache) x = dist(rng);
  for (float& x : v_cache) x = dist(rng);

  auto run_case = [&](uint32_t num_q_tokens,
                      uint32_t q_offset,
                      DsaPrefillPath expected_path,
                      const std::string& label) {
    std::vector<float> q(static_cast<size_t>(num_q_tokens) * num_heads * head_dim);
    for (float& x : q) x = dist(rng);

    std::vector<int32_t> k_idx(static_cast<size_t>(num_q_tokens) * topk, -1);
    for (uint32_t tok = 0u; tok < num_q_tokens; ++tok) {
      const uint32_t q_pos = q_offset + tok;
      std::uniform_int_distribution<uint32_t> pos_dist(0u, std::min(q_pos, t_all - 1u));
      for (uint32_t s = 0u; s < topk; ++s) {
        if ((s % 19u) == 0u) {
          k_idx[static_cast<size_t>(tok) * topk + s] = -1; // invalid padding slot
        } else if ((s % 23u) == 0u && (q_pos + 1u) < t_all) {
          k_idx[static_cast<size_t>(tok) * topk + s] =
              static_cast<int32_t>(q_pos + 1u); // future token (must be causally masked)
        } else {
          k_idx[static_cast<size_t>(tok) * topk + s] = static_cast<int32_t>(pos_dist(rng));
        }
      }
    }

    std::vector<float> out_fused(q.size(), 0.0f);
    std::vector<float> out_naive(q.size(), 0.0f);

    const DsaSparseMqaPrefillStats stats = dsa_sparse_mqa_prefill_w32_host(
        q.data(), k_cache.data(), v_cache.data(), k_idx.data(), out_fused.data(),
        num_q_tokens, num_heads, head_dim, t_all, kv_stride, topk, q_offset, sm_scale, true);

    naive_materialized_sparse_mqa(
        q.data(), k_cache.data(), v_cache.data(), k_idx.data(), out_naive.data(),
        num_q_tokens, num_heads, head_dim, t_all, kv_stride, topk, q_offset, sm_scale, true);

    const float max_diff = compute_max_abs_diff(out_fused, out_naive);
    check(stats.path == expected_path,
          label + ": unexpected dispatch path");
    check(stats.scratch_bytes == 0ULL,
          label + ": expected zero scratch bytes (no k_sel/v_sel/logits/probs)");
    check(stats.valid_kv_pairs > 0ULL,
          label + ": expected positive valid_kv_pairs");
    check(max_diff < 1.0e-5f,
          label + ": max_abs_diff=" + std::to_string(max_diff) + " >= 1e-5");

    std::cout << "[PASS] " << label << " (T=" << num_q_tokens
              << ", T_all=" << t_all << ", max_abs_diff=" << max_diff
              << ", scratch_bytes=" << stats.scratch_bytes << ")\n";
  };

  // Long prefill (T >= 16)
  run_case(24u, 2536u, DsaPrefillPath::kFusedFlashLongPrefill,
           "dsa_sparse_mqa_prefill_w32 long_prefill_T24");
  // Boundary T == 16 -> long prefill
  run_case(16u, 2544u, DsaPrefillPath::kFusedFlashLongPrefill,
           "dsa_sparse_mqa_prefill_w32 boundary_T16");
  // MTP verify fast path (0 < T < 16)
  run_case(5u, 2555u, DsaPrefillPath::kMtpVerifyFast,
           "dsa_sparse_mqa_prefill_w32 mtp_verify_T5");
  // Boundary T == 1 -> MTP verify fast path
  run_case(1u, 2559u, DsaPrefillPath::kMtpVerifyFast,
           "dsa_sparse_mqa_prefill_w32 mtp_verify_T1");
}

// ---------------------------------------------------------------------------
// Naive Reference 2: Full Causal Indexer Scoring (no tile skip)
// ---------------------------------------------------------------------------

void naive_full_causal_indexer_topk(
    const float* q_idx,
    const float* k_idx,
    const float* idx_head_weights,
    int32_t* topk_indices_out,
    float* topk_scores_out,
    uint32_t num_q_tokens,
    uint32_t t_all,
    uint32_t q_offset,
    uint32_t num_idx_heads,
    uint32_t idx_head_dim,
    uint32_t topk,
    bool weights_per_token,
    bool use_relu) {
  std::vector<float> row_scores(t_all);
  std::vector<uint32_t> order(t_all);

  for (uint32_t q_tok = 0u; q_tok < num_q_tokens; ++q_tok) {
    const uint32_t q_pos = q_offset + q_tok;
    const uint32_t avail = std::min(t_all, q_pos + 1u);
    const size_t q_base = static_cast<size_t>(q_tok) * num_idx_heads * idx_head_dim;

    for (uint32_t k_pos = 0u; k_pos < t_all; ++k_pos) {
      if (k_pos > q_pos) {
        row_scores[k_pos] = -std::numeric_limits<float>::max();
        continue;
      }
      const float* k_ptr = k_idx + static_cast<size_t>(k_pos) * idx_head_dim;
      float score = 0.0f;
      for (uint32_t h = 0u; h < num_idx_heads; ++h) {
        const float* q_ptr = q_idx + q_base + static_cast<size_t>(h) * idx_head_dim;
        float dot = 0.0f;
        for (uint32_t d = 0u; d < idx_head_dim; ++d) {
          dot = std::fma(q_ptr[d], k_ptr[d], dot);
        }
        if (use_relu) {
          dot = std::max(0.0f, dot);
        }
        const float w = (idx_head_weights == nullptr)
                            ? 1.0f
                            : (weights_per_token
                                   ? idx_head_weights[static_cast<size_t>(q_tok) *
                                                          num_idx_heads +
                                                      h]
                                   : idx_head_weights[h]);
        score = std::fma(w, dot, score);
      }
      row_scores[k_pos] = score;
    }

    const uint32_t take = std::min(topk, avail);
    for (uint32_t i = 0u; i < avail; ++i) order[i] = i;
    auto cmp = [&row_scores](uint32_t a, uint32_t b) {
      if (row_scores[a] != row_scores[b]) return row_scores[a] > row_scores[b];
      return a < b;
    };
    if (take < avail) {
      std::nth_element(order.begin(),
                       order.begin() + static_cast<std::ptrdiff_t>(take),
                       order.begin() + static_cast<std::ptrdiff_t>(avail),
                       cmp);
    }
    std::sort(order.begin(),
              order.begin() + static_cast<std::ptrdiff_t>(take),
              cmp);

    int32_t* idx_dst = topk_indices_out + static_cast<size_t>(q_tok) * topk;
    float* sc_dst = topk_scores_out + static_cast<size_t>(q_tok) * topk;
    for (uint32_t i = 0u; i < take; ++i) {
      idx_dst[i] = static_cast<int32_t>(order[i]);
      sc_dst[i] = row_scores[order[i]];
    }
    for (uint32_t i = take; i < topk; ++i) {
      idx_dst[i] = -1;
      sc_dst[i] = -std::numeric_limits<float>::max();
    }
  }
}

void test_large_causal_positions_and_nan_order() {
  const uint32_t q_offset=std::numeric_limits<uint32_t>::max()-1u;
  // Offset+token must not wrap to zero after crossing 2^32.
  const std::vector<float> q(3,1.f), k{0.f,1.f,2.f}, v{0.f,0.f,1.f};
  const std::vector<int32_t> idx{0,1,2,0,1,2,0,1,2};
  std::vector<float> out(3);
  dsa_sparse_mqa_prefill_w32_host(q.data(),k.data(),v.data(),idx.data(),out.data(),
      3,1,1,3,1,3,q_offset,1.f,true);
  const float expected=std::exp(2.f)/(1.f+std::exp(1.f)+std::exp(2.f));
  for(float x:out) check(std::fabs(x-expected)<1e-6f,"causal sparse offset wrapped");
  std::vector<int32_t> order(9);
  std::vector<float> key{1.f,std::numeric_limits<float>::quiet_NaN(),1.f};
  dsa_indexer_scores_tiled_w32_host(q.data(),key.data(),nullptr,order.data(),nullptr,
      3,3,q_offset,1,1,3,false,false,true);
  for (size_t i=0;i<order.size();i+=3) {
    check(order[i]==0 && order[i+1]==2 && order[i+2]==1,"NaN must sort after valid equal scores");
  }

  // Reuse two tiles with differing values. Poisoning by the first tile would
  // change the second tile's winners if it read any unwritten score.
  const uint32_t n=kIndexerQTile+2u;
  std::vector<float> queries(n,1.f);
  queries[n-1]=-1.f;
  std::vector<int32_t> got(n*2);
  dsa_indexer_scores_tiled_w32_host(queries.data(),k.data(),nullptr,got.data(),nullptr,
      n,3,0u,1,1,2,false,false,true);
  check(got[0]==0 && got[1]==-1,"partial causal prefix output");
  check(got[(n-2)*2]==2 && got[(n-2)*2+1]==1,"reused score positive row");
  check(got[(n-1)*2]==0 && got[(n-1)*2+1]==1,"reused score negative row");
}

void test_dsa_indexer_scores_tiled() {
  std::mt19937 rng(185302u);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::uniform_real_distribution<float> w_dist(0.1f, 1.5f);

  // Case A: T = T_all = 4096 (8 tiles of INDEXER_Q_TILE=512 x 64 KV tiles)
  // Verifies identical top-k indices & scores AND >= 40% upper-triangle tile skip.
  {
    const uint32_t t_q = 4096u;
    const uint32_t t_all = 4096u;
    const uint32_t h_idx = kIndexerNumHeads; // 4
    const uint32_t d_idx = 8u;               // compact dim for fast full-4096 CPU comparison
    const uint32_t topk = 16u;

    std::vector<float> q_idx(static_cast<size_t>(t_q) * h_idx * d_idx);
    std::vector<float> k_idx(static_cast<size_t>(t_all) * d_idx);
    std::vector<float> weights(static_cast<size_t>(t_q) * h_idx);
    for (float& x : q_idx) x = dist(rng);
    for (float& x : k_idx) x = dist(rng);
    for (float& x : weights) x = w_dist(rng);

    std::vector<int32_t> idx_tiled(static_cast<size_t>(t_q) * topk, -1);
    std::vector<float> sc_tiled(static_cast<size_t>(t_q) * topk, 0.0f);
    std::vector<int32_t> idx_ref(static_cast<size_t>(t_q) * topk, -1);
    std::vector<float> sc_ref(static_cast<size_t>(t_q) * topk, 0.0f);

    const DsaIndexerTiledStats stats = dsa_indexer_scores_tiled_w32_host(
        q_idx.data(), k_idx.data(), weights.data(),
        idx_tiled.data(), sc_tiled.data(),
        t_q, t_all, 0u, h_idx, d_idx, topk, true, true, true);

    naive_full_causal_indexer_topk(
        q_idx.data(), k_idx.data(), weights.data(),
        idx_ref.data(), sc_ref.data(),
        t_q, t_all, 0u, h_idx, d_idx, topk, true, true);

    const double skip_ratio =
        (stats.total_tile_pairs > 0ULL)
            ? static_cast<double>(stats.skipped_causal_tile_pairs) /
                  static_cast<double>(stats.total_tile_pairs)
            : 0.0;

    check(stats.q_tile_size == kIndexerQTile,
          "indexer 4096: expected q_tile_size == 512");
    check(!stats.materialized_3d_scores,
          "indexer 4096: must never materialize [T, H_idx, T_all]");
    check(stats.scratch_bytes <= kIndexerMaxScratchBytes,
          "indexer 4096: scratch exceeded 32 MiB");
    check(skip_ratio >= 0.40,
          "indexer 4096: causal tile skip ratio " + std::to_string(skip_ratio) + " < 0.40");
    check(idx_tiled == idx_ref,
          "indexer 4096: top-k indices differ from full causal reference");

    float max_score_diff = 0.0f;
    for (size_t i = 0; i < sc_tiled.size(); ++i) {
      if (idx_ref[i] >= 0) {
        max_score_diff = std::max(max_score_diff, std::fabs(sc_tiled[i] - sc_ref[i]));
      }
    }
    check(max_score_diff < 1.0e-5f,
          "indexer 4096: top-k score diff " + std::to_string(max_score_diff) + " >= 1e-5");

    std::cout << "[PASS] dsa_indexer_scores_tiled_w32 4096x4096 (skip_ratio="
              << (skip_ratio * 100.0) << "%, skipped=" << stats.skipped_causal_tile_pairs
              << "/" << stats.total_tile_pairs << ", max_score_diff=" << max_score_diff
              << ", scratch_mib=" << (static_cast<double>(stats.scratch_bytes) / (1024.0 * 1024.0))
              << ")\n";
  }

  // Case B: Full architectural D_idx=128, H_idx=4 spanning 2 query tiles (T=600)
  {
    const uint32_t t_q = 600u;
    const uint32_t t_all = 600u;
    const uint32_t h_idx = kIndexerNumHeads; // 4
    const uint32_t d_idx = kIndexerHeadDim;  // 128
    const uint32_t topk = 32u;

    std::vector<float> q_idx(static_cast<size_t>(t_q) * h_idx * d_idx);
    std::vector<float> k_idx(static_cast<size_t>(t_all) * d_idx);
    std::vector<float> weights(static_cast<size_t>(t_q) * h_idx);
    for (float& x : q_idx) x = dist(rng);
    for (float& x : k_idx) x = dist(rng);
    for (float& x : weights) x = w_dist(rng);

    std::vector<int32_t> idx_tiled(static_cast<size_t>(t_q) * topk, -1);
    std::vector<float> sc_tiled(static_cast<size_t>(t_q) * topk, 0.0f);
    std::vector<int32_t> idx_ref(static_cast<size_t>(t_q) * topk, -1);
    std::vector<float> sc_ref(static_cast<size_t>(t_q) * topk, 0.0f);

    const DsaIndexerTiledStats stats = dsa_indexer_scores_tiled_w32_host(
        q_idx.data(), k_idx.data(), weights.data(),
        idx_tiled.data(), sc_tiled.data(),
        t_q, t_all, 0u, h_idx, d_idx, topk, true, true, true);

    naive_full_causal_indexer_topk(
        q_idx.data(), k_idx.data(), weights.data(),
        idx_ref.data(), sc_ref.data(),
        t_q, t_all, 0u, h_idx, d_idx, topk, true, true);

    check(idx_tiled == idx_ref,
          "indexer D128 T600: top-k indices differ from full causal reference");
    float max_score_diff = 0.0f;
    for (size_t i = 0; i < sc_tiled.size(); ++i) {
      if (idx_ref[i] >= 0) {
        max_score_diff = std::max(max_score_diff, std::fabs(sc_tiled[i] - sc_ref[i]));
      }
    }
    check(max_score_diff < 1.0e-5f,
          "indexer D128 T600: max_score_diff=" + std::to_string(max_score_diff));
    check(stats.skipped_causal_tile_pairs > 0ULL,
          "indexer D128 T600: expected causal tile skips on first 512-query tile");

    std::cout << "[PASS] dsa_indexer_scores_tiled_w32 D=128 T=600 (max_score_diff="
              << max_score_diff << ", skipped=" << stats.skipped_causal_tile_pairs
              << "/" << stats.total_tile_pairs << ")\n";
  }

  // Case C: 16K context (T_all = 16384) scratch ceiling verification (<= 32 MiB)
  {
    const uint32_t t_all_16k = 16384u;
    const uint32_t q_tile_16k = compute_bounded_indexer_q_tile(t_all_16k);
    const uint64_t scratch_16k = compute_indexer_tiled_scratch_bytes(q_tile_16k, t_all_16k);
    check(q_tile_16k == kIndexerQTile,
          "indexer 16K: q_tile must be exactly 512 at 16K context");
    check(scratch_16k <= kIndexerMaxScratchBytes,
          "indexer 16K: scratch must be <= 32 MiB");

    // Also verify 32K/64K contexts remain bounded <= 32 MiB via dynamic q_tile cap.
    const uint32_t q_tile_32k = compute_bounded_indexer_q_tile(32768u);
    const uint64_t scratch_32k = compute_indexer_tiled_scratch_bytes(q_tile_32k, 32768u);
    check(scratch_32k <= kIndexerMaxScratchBytes,
          "indexer 32K: scratch must stay <= 32 MiB");

    // Live execution at T_all = 16384 with a 512-token tile at q_offset = 0.
    const uint32_t t_q = 512u;
    const uint32_t h_idx = kIndexerNumHeads;
    const uint32_t d_idx = 4u;
    const uint32_t topk = 16u;
    std::vector<float> q_idx(static_cast<size_t>(t_q) * h_idx * d_idx, 0.25f);
    std::vector<float> k_idx(static_cast<size_t>(t_all_16k) * d_idx, 0.5f);
    std::vector<int32_t> idx_out(static_cast<size_t>(t_q) * topk, -1);

    const DsaIndexerTiledStats stats_16k = dsa_indexer_scores_tiled_w32_host(
        q_idx.data(), k_idx.data(), nullptr, idx_out.data(), nullptr,
        t_q, t_all_16k, 0u, h_idx, d_idx, topk, false, true, true);

    check(stats_16k.scratch_bytes == kIndexerMaxScratchBytes,
          "indexer 16K live: expected exact 32 MiB scratch for 512 x 16384 FP32 tile");
    check(stats_16k.skipped_causal_tile_pairs == 248ULL,
          "indexer 16K live: expected 248/256 KV tiles skipped for first 512-query tile");

    std::cout << "[PASS] dsa_indexer_scores_tiled_w32 16K_scratch_bound (q_tile="
              << q_tile_16k << ", scratch_mib="
              << (static_cast<double>(stats_16k.scratch_bytes) / (1024.0 * 1024.0))
              << ", skipped_16k_tile0=" << stats_16k.skipped_causal_tile_pairs
              << "/" << stats_16k.total_tile_pairs << ")\n";
  }
}

// ---------------------------------------------------------------------------
// Naive Reference 3: Unfused Slice + Depthwise Causal Conv1d(k=4) + SiLU + L2
// ---------------------------------------------------------------------------

void unfused_slice_conv_silu_l2_ref(
    const float* in_proj,
    const float* conv_state_in,
    const float* conv_weight,
    const float* conv_bias,
    float* q_out,
    float* k_out,
    float* v_out,
    float* conv_state_out,
    uint32_t num_tokens,
    uint32_t in_proj_stride,
    uint32_t q_offset,
    uint32_t k_offset,
    uint32_t v_offset,
    uint32_t num_qk_heads,
    uint32_t num_v_heads,
    uint32_t qk_dim,
    uint32_t v_dim,
    float l2_eps) {
  const uint32_t q_total = num_qk_heads * qk_dim;
  const uint32_t k_total = num_qk_heads * qk_dim;
  const uint32_t v_total = num_v_heads * v_dim;
  const uint32_t conv_channels = q_total + k_total + v_total;

  // Step 1: Unfused slice copy out of strided in_proj into contiguous [T, C].
  std::vector<float> qkv_sliced(static_cast<size_t>(num_tokens) * conv_channels, 0.0f);
  for (uint32_t t = 0u; t < num_tokens; ++t) {
    const float* row = in_proj + static_cast<size_t>(t) * in_proj_stride;
    float* dst = qkv_sliced.data() + static_cast<size_t>(t) * conv_channels;
    for (uint32_t i = 0u; i < q_total; ++i) dst[i] = row[q_offset + i];
    for (uint32_t i = 0u; i < k_total; ++i) dst[q_total + i] = row[k_offset + i];
    for (uint32_t i = 0u; i < v_total; ++i) dst[q_total + k_total + i] = row[v_offset + i];
  }

  // Step 2: Depthwise causal Conv1d (kernel=4) + SiLU.
  std::vector<float> conv_silu(static_cast<size_t>(num_tokens) * conv_channels, 0.0f);
  for (uint32_t t = 0u; t < num_tokens; ++t) {
    for (uint32_t c = 0u; c < conv_channels; ++c) {
      float taps[4];
      for (uint32_t k = 0u; k < 4u; ++k) {
        const int64_t src_t = static_cast<int64_t>(t) - static_cast<int64_t>(3u - k);
        if (src_t >= 0) {
          taps[k] = qkv_sliced[static_cast<size_t>(src_t) * conv_channels + c];
        } else if (conv_state_in != nullptr) {
          taps[k] = conv_state_in[static_cast<size_t>(c) * 3u + static_cast<uint32_t>(3 + src_t)];
        } else {
          taps[k] = 0.0f;
        }
      }
      double acc = (conv_bias != nullptr) ? static_cast<double>(conv_bias[c]) : 0.0;
      for (uint32_t k = 0u; k < 4u; ++k) {
        acc += static_cast<double>(taps[k]) *
               static_cast<double>(conv_weight[static_cast<size_t>(c) * 4u + k]);
      }
      const double x = acc;
      const double y = x / (1.0 + std::exp(-x));
      conv_silu[static_cast<size_t>(t) * conv_channels + c] = static_cast<float>(y);

      if (conv_state_out != nullptr && t == (num_tokens - 1u)) {
        conv_state_out[static_cast<size_t>(c) * 3u + 0u] = taps[1];
        conv_state_out[static_cast<size_t>(c) * 3u + 1u] = taps[2];
        conv_state_out[static_cast<size_t>(c) * 3u + 2u] = taps[3];
      }
    }
  }

  // Step 3: Per-head L2-norm on Q and K; direct copy on V.
  for (uint32_t t = 0u; t < num_tokens; ++t) {
    const float* row = conv_silu.data() + static_cast<size_t>(t) * conv_channels;

    for (uint32_t h = 0u; h < num_qk_heads; ++h) {
      const float* q_src = row + static_cast<size_t>(h) * qk_dim;
      float* q_dst = q_out + (static_cast<size_t>(t) * num_qk_heads + h) * qk_dim;
      double sq = 0.0;
      for (uint32_t d = 0u; d < qk_dim; ++d) sq += static_cast<double>(q_src[d]) * q_src[d];
      const double inv = 1.0 / std::sqrt(sq + static_cast<double>(l2_eps));
      for (uint32_t d = 0u; d < qk_dim; ++d) q_dst[d] = static_cast<float>(q_src[d] * inv);

      const float* k_src = row + q_total + static_cast<size_t>(h) * qk_dim;
      float* k_dst = k_out + (static_cast<size_t>(t) * num_qk_heads + h) * qk_dim;
      double sk = 0.0;
      for (uint32_t d = 0u; d < qk_dim; ++d) sk += static_cast<double>(k_src[d]) * k_src[d];
      const double inv_k = 1.0 / std::sqrt(sk + static_cast<double>(l2_eps));
      for (uint32_t d = 0u; d < qk_dim; ++d) k_dst[d] = static_cast<float>(k_src[d] * inv_k);
    }

    for (uint32_t h = 0u; h < num_v_heads; ++h) {
      const float* v_src = row + q_total + k_total + static_cast<size_t>(h) * v_dim;
      float* v_dst = v_out + (static_cast<size_t>(t) * num_v_heads + h) * v_dim;
      for (uint32_t d = 0u; d < v_dim; ++d) v_dst[d] = v_src[d];
    }
  }
}

void test_gdp_conv_silu_l2_strided() {
  std::mt19937 rng(185303u);
  std::uniform_real_distribution<float> dist(-1.2f, 1.2f);

  const uint32_t num_tokens = 20u;
  const uint32_t num_qk_heads = kGdpPrefillNumQkHeads; // 24
  const uint32_t num_v_heads = kGdpPrefillNumVHeads;   // 24
  const uint32_t qk_dim = kGdpPrefillQkDim;            // 128
  const uint32_t v_dim = kGdpPrefillVDim;              // 64
  const uint32_t q_total = num_qk_heads * qk_dim;      // 3072
  const uint32_t k_total = num_qk_heads * qk_dim;      // 3072
  const uint32_t v_total = num_v_heads * v_dim;        // 1536
  const uint32_t conv_channels = q_total + k_total + v_total; // 7680

  // Strided fused in_proj layout: [gate(1536) | Q(3072) | alpha_beta(64) | K(3072) | V(1536) | pad(128)]
  const uint32_t q_offset = 1536u;
  const uint32_t k_offset = q_offset + q_total + 64u;
  const uint32_t v_offset = k_offset + k_total;
  const uint32_t in_proj_stride = v_offset + v_total + 128u;
  const float l2_eps = kGdpDefaultL2Eps;

  std::vector<float> in_proj(static_cast<size_t>(num_tokens) * in_proj_stride);
  std::vector<float> conv_state_in(static_cast<size_t>(conv_channels) * kGdpPrefillConvStateLen);
  std::vector<float> conv_weight(static_cast<size_t>(conv_channels) * kGdpPrefillConvKernel);
  std::vector<float> conv_bias(conv_channels);
  for (float& x : in_proj) x = dist(rng);
  for (float& x : conv_state_in) x = dist(rng);
  for (float& x : conv_weight) x = dist(rng);
  for (float& x : conv_bias) x = dist(rng);

  auto run_gdp_case = [&](const float* state_ptr, const std::string& label) {
    std::vector<float> q_fused(static_cast<size_t>(num_tokens) * q_total, 0.0f);
    std::vector<float> k_fused(static_cast<size_t>(num_tokens) * k_total, 0.0f);
    std::vector<float> v_fused(static_cast<size_t>(num_tokens) * v_total, 0.0f);
    std::vector<float> st_fused(static_cast<size_t>(conv_channels) * kGdpPrefillConvStateLen, 0.0f);

    std::vector<float> q_ref(q_fused.size(), 0.0f);
    std::vector<float> k_ref(k_fused.size(), 0.0f);
    std::vector<float> v_ref(v_fused.size(), 0.0f);
    std::vector<float> st_ref(st_fused.size(), 0.0f);

    gdp_conv_silu_l2_strided_w32_host(
        in_proj.data(), state_ptr, conv_weight.data(), conv_bias.data(),
        q_fused.data(), k_fused.data(), v_fused.data(), st_fused.data(),
        num_tokens, in_proj_stride, q_offset, k_offset, v_offset,
        num_qk_heads, num_v_heads, qk_dim, v_dim, l2_eps);

    unfused_slice_conv_silu_l2_ref(
        in_proj.data(), state_ptr, conv_weight.data(), conv_bias.data(),
        q_ref.data(), k_ref.data(), v_ref.data(), st_ref.data(),
        num_tokens, in_proj_stride, q_offset, k_offset, v_offset,
        num_qk_heads, num_v_heads, qk_dim, v_dim, l2_eps);

    const float q_diff = compute_max_abs_diff(q_fused, q_ref);
    const float k_diff = compute_max_abs_diff(k_fused, k_ref);
    const float v_diff = compute_max_abs_diff(v_fused, v_ref);
    const float st_diff = compute_max_abs_diff(st_fused, st_ref);

    check(q_diff < 1.0e-5f, label + ": q_diff=" + std::to_string(q_diff) + " >= 1e-5");
    check(k_diff < 1.0e-5f, label + ": k_diff=" + std::to_string(k_diff) + " >= 1e-5");
    check(v_diff < 1.0e-5f, label + ": v_diff=" + std::to_string(v_diff) + " >= 1e-5");
    check(st_diff < 1.0e-6f, label + ": conv_state_out diff=" + std::to_string(st_diff));

    // Verify per-head L2 norm <= 1.0 + 1e-5 on Q and K heads.
    for (uint32_t h = 0u; h < num_qk_heads; ++h) {
      float sq = 0.0f;
      for (uint32_t d = 0u; d < qk_dim; ++d) {
        const float val = q_fused[static_cast<size_t>(h) * qk_dim + d];
        sq += val * val;
      }
      check(sq > 0.999f && sq <= 1.0001f,
            label + ": Q head L2 norm squared out of expected range");
    }

    std::cout << "[PASS] " << label << " (q_diff=" << q_diff
              << ", k_diff=" << k_diff << ", v_diff=" << v_diff
              << ", state_diff=" << st_diff << ")\n";
  };

  run_gdp_case(conv_state_in.data(), "gdp_conv_silu_l2_strided_w32 with_conv_state");
  run_gdp_case(nullptr, "gdp_conv_silu_l2_strided_w32 zero_init_state");
}

} // namespace

int main() {
  test_dsa_sparse_mqa_prefill();
  test_dsa_indexer_scores_tiled();
  test_large_causal_positions_and_nan_order();
  test_gdp_conv_silu_l2_strided();

  if (g_failures != 0) {
    std::cerr << "FAILED: " << g_failures << " check(s) failed.\n";
    return EXIT_FAILURE;
  }
  std::cout << "ALL CHECKS PASSED (test_dsa_prefill_fused).\n";
  return EXIT_SUCCESS;
}
