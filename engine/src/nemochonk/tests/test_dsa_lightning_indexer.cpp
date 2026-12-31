// engine/src/nemochonk/tests/test_dsa_lightning_indexer.cpp
//
// C++20 host verification suite for upstream ggml-org/llama.cpp#35028
// DSA Lightning Indexer (`build_indexer_mask`) + FP8 E4M3FN cache (5 KiB/tok).
//
// Compile & run:
//   g++ -std=c++20 -O2 -UNDEBUG -Wall -Wextra -Wconversion -Werror -Iengine/src/nemochonk engine/src/nemochonk/tests/test_dsa_lightning_indexer.cpp -o /tmp/test_dsa_lightning_indexer && /tmp/test_dsa_lightning_indexer

#include "nemochonk_config.hpp"
#include "nemochonk_dsa_kv.hpp"
#include "nemochonk_dsa_lightning_indexer.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <vector>

namespace {

using namespace strata::nemochonk;

void require(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "[FAIL] %s\n", msg);
    std::exit(1);
  }
}

// Deterministic xorshift64* PRNG for reproducible tests.
struct SplitRng {
  uint64_t state = 0x9E3779B97F4A7C15ULL;

  explicit SplitRng(uint64_t seed) : state(seed ? seed : 0x9E3779B97F4A7C15ULL) {}

  uint64_t next_u64() {
    uint64_t x = state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    state = x;
    return x * 0x2545F4914F6CDD1DULL;
  }

  float next_uniform(float lo, float hi) {
    const double u = static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    return static_cast<float>(static_cast<double>(lo) + u * static_cast<double>(hi - lo));
  }
};

struct SyntheticLayerWeights {
  std::vector<float> indexer_attn_k;
  std::vector<float> k_norm_w;
  std::vector<float> k_norm_b;
  std::vector<float> q_norm_w;
  std::vector<float> q_norm_b;
  std::vector<float> indexer_attn_q_b;
  std::vector<float> indexer_proj;

  static SyntheticLayerWeights create(uint32_t hidden_dim,
                                      uint32_t indexer_heads,
                                      uint32_t indexer_dim,
                                      uint64_t seed) {
    SplitRng rng(seed);
    SyntheticLayerWeights w;
    const float k_scale = 1.0f / std::sqrt(static_cast<float>(hidden_dim));
    w.indexer_attn_k.resize(static_cast<size_t>(indexer_dim) * static_cast<size_t>(hidden_dim));
    for (float& v : w.indexer_attn_k) v = rng.next_uniform(-k_scale, k_scale);

    w.k_norm_w.resize(static_cast<size_t>(indexer_dim));
    w.k_norm_b.resize(static_cast<size_t>(indexer_dim));
    for (uint32_t i = 0U; i < indexer_dim; ++i) {
      w.k_norm_w[i] = rng.next_uniform(0.75f, 1.25f);
      w.k_norm_b[i] = rng.next_uniform(-0.15f, 0.15f);
    }

    w.q_norm_w.resize(static_cast<size_t>(hidden_dim));
    w.q_norm_b.resize(static_cast<size_t>(hidden_dim));
    for (uint32_t i = 0U; i < hidden_dim; ++i) {
      w.q_norm_w[i] = rng.next_uniform(0.8f, 1.2f);
      w.q_norm_b[i] = rng.next_uniform(-0.1f, 0.1f);
    }

    w.indexer_attn_q_b.resize(
        static_cast<size_t>(indexer_heads) * static_cast<size_t>(indexer_dim) *
        static_cast<size_t>(hidden_dim));
    for (float& v : w.indexer_attn_q_b) v = rng.next_uniform(-k_scale, k_scale);

    w.indexer_proj.resize(static_cast<size_t>(indexer_heads) * static_cast<size_t>(hidden_dim));
    for (float& v : w.indexer_proj) v = rng.next_uniform(-0.5f, 0.5f);

    return w;
  }

  DsaIndexerLayerWeights view() const noexcept {
    DsaIndexerLayerWeights v{};
    v.indexer_attn_k = indexer_attn_k.data();
    v.k_norm_w = k_norm_w.data();
    v.k_norm_b = k_norm_b.data();
    v.q_norm_w = q_norm_w.data();
    v.q_norm_b = q_norm_b.data();
    v.indexer_attn_q_b = indexer_attn_q_b.data();
    v.indexer_proj = indexer_proj.data();
    return v;
  }
};

// Independent reference computation of lightning indexer score for a single query against
// the cached FP8 E4M3 keys, enforcing strict causal masking (t <= q_pos).
std::vector<float> reference_scores_for_query(const DsaLightningIndexerConfig& cfg,
                                              const DsaIndexerKeyCache& cache,
                                              uint32_t layer_idx,
                                              const float* x_q,
                                              uint32_t q_pos,
                                              const DsaIndexerLayerWeights& w) {
  const uint32_t n_kv = cache.seq_len(layer_idx);
  const float neg_inf = -std::numeric_limits<float>::infinity();
  std::vector<float> scores(static_cast<size_t>(n_kv), neg_inf);

  std::vector<float> x_norm(static_cast<size_t>(cfg.hidden_dim));
  layer_norm_f32(x_q, w.q_norm_w, w.q_norm_b, x_norm.data(), cfg.hidden_dim, cfg.norm_eps);

  const uint32_t q_out_dim = cfg.indexer_heads * cfg.indexer_dim;
  std::vector<float> q(static_cast<size_t>(q_out_dim));
  linear_project_f32(
      x_norm.data(), w.indexer_attn_q_b, w.indexer_attn_q_b_bias, q.data(),
      cfg.hidden_dim, q_out_dim);

  std::vector<float> weights(static_cast<size_t>(cfg.indexer_heads));
  linear_project_f32(
      x_q, w.indexer_proj, w.indexer_proj_bias, weights.data(),
      cfg.hidden_dim, cfg.indexer_heads);
  const float scale =
      1.0f / std::sqrt(static_cast<float>(cfg.indexer_dim * cfg.indexer_heads));
  for (float& wh : weights) wh *= scale;

  std::vector<float> k_f32(static_cast<size_t>(cfg.indexer_dim));
  const uint32_t n_visible = (q_pos + 1U < n_kv) ? (q_pos + 1U) : n_kv;
  for (uint32_t t = 0U; t < n_visible; ++t) {
    require(cache.read_key_f32(layer_idx, t, k_f32.data()), "read_key_f32 must succeed");
    double s = 0.0;
    for (uint32_t h = 0U; h < cfg.indexer_heads; ++h) {
      double dot = 0.0;
      const size_t q_off = static_cast<size_t>(h) * static_cast<size_t>(cfg.indexer_dim);
      for (uint32_t d = 0U; d < cfg.indexer_dim; ++d) {
        dot += static_cast<double>(q[q_off + d]) * static_cast<double>(k_f32[d]);
      }
      if (dot > 0.0) {
        s += static_cast<double>(weights[h]) * dot;
      }
    }
    scores[t] = static_cast<float>(s);
  }
  return scores;
}

// ---------------------------------------------------------------------------
// Test 1: FP8 E4M3FN Exhaustive Codec & Indexer Key Round-Trip Accuracy
// ---------------------------------------------------------------------------

void test_fp8_e4m3_indexer_key_roundtrip() {
  // Exhaustive 256-code check.
  uint32_t finite_cnt = 0U;
  uint32_t nan_cnt = 0U;
  for (uint32_t raw = 0U; raw < 256U; ++raw) {
    const uint8_t code = static_cast<uint8_t>(raw);
    const float val = fp8_e4m3_to_f32(code);
    const uint8_t back = f32_to_fp8_e4m3(val);
    if (code == 0x7FU || code == 0xFFU) {
      require(std::isnan(val), "E4M3FN NaN must decode to NaN");
      require((back & 0x7FU) == 0x7FU, "NaN must re-encode to E4M3FN NaN");
      ++nan_cnt;
    } else {
      require(std::isfinite(val), "non-NaN E4M3FN must be finite");
      require(back == code, "finite E4M3FN must round-trip bit-identically");
      ++finite_cnt;
    }
  }
  require(finite_cnt == 254U && nan_cnt == 2U, "expected 254 finite + 2 NaN E4M3FN codes");
  require(fp8_e4m3_to_f32(0x7EU) == 448.0f, "max finite E4M3FN is +448.0f");
  require(fp8_e4m3_to_f32(0xFEU) == -448.0f, "min finite E4M3FN is -448.0f");
  require(f32_to_fp8_e4m3(1000.0f) == 0x7EU, "overflow saturates to +448.0f");
  require(f32_to_fp8_e4m3(-1000.0f) == 0xFEU, "negative overflow saturates to -448.0f");

  // Realistic LayerNorm'd 128-dim indexer key round-trip through DsaLightningIndexer cache.
  DsaLightningIndexerConfig cfg{};
  cfg.hidden_dim = 64U;
  DsaLightningIndexer indexer(cfg);
  const auto weights =
      SyntheticLayerWeights::create(cfg.hidden_dim, cfg.indexer_heads, cfg.indexer_dim, 0x101ULL);
  const auto wview = weights.view();

  SplitRng rng(0x202ULL);
  constexpr uint32_t kNumSamples = 64U;
  std::vector<float> x(static_cast<size_t>(kNumSamples) * static_cast<size_t>(cfg.hidden_dim));
  for (float& v : x) v = rng.next_uniform(-2.0f, 2.0f);

  require(indexer.append_keys(0U, x.data(), kNumSamples, wview), "append_keys must succeed");
  require(indexer.cache().seq_len(0U) == kNumSamples, "seq_len must match appended keys");
  require(indexer.cache().indexer_k_bytes_stored() ==
              static_cast<uint64_t>(kNumSamples) * static_cast<uint64_t>(kDsaIndexerHeadDim),
          "exact 128 B/tok/layer indexer key storage");

  std::vector<float> k_raw(static_cast<size_t>(cfg.indexer_dim));
  std::vector<float> k_norm(static_cast<size_t>(cfg.indexer_dim));
  std::vector<float> k_deq(static_cast<size_t>(cfg.indexer_dim));

  double min_cosine = 1.0;
  double max_rel_err_normal = 0.0;
  for (uint32_t t = 0U; t < kNumSamples; ++t) {
    const float* x_tok = x.data() + static_cast<size_t>(t) * static_cast<size_t>(cfg.hidden_dim);
    linear_project_f32(
        x_tok, wview.indexer_attn_k, nullptr, k_raw.data(), cfg.hidden_dim, cfg.indexer_dim);
    layer_norm_f32(
        k_raw.data(), wview.k_norm_w, wview.k_norm_b, k_norm.data(), cfg.indexer_dim, cfg.norm_eps);
    require(indexer.cache().read_key_f32(0U, t, k_deq.data()), "read_key_f32 must succeed");

    double dot = 0.0;
    double n1 = 0.0;
    double n2 = 0.0;
    for (uint32_t d = 0U; d < cfg.indexer_dim; ++d) {
      const double a = static_cast<double>(k_norm[d]);
      const double b = static_cast<double>(k_deq[d]);
      dot += a * b;
      n1 += a * a;
      n2 += b * b;
      if (std::abs(a) >= 0.015625) {
        const double rel = std::abs(a - b) / std::abs(a);
        if (rel > max_rel_err_normal) max_rel_err_normal = rel;
      }
    }
    const double cos_sim = dot / (std::sqrt(n1) * std::sqrt(n2));
    if (cos_sim < min_cosine) min_cosine = cos_sim;
  }

  // E4M3FN has 3 mantissa bits -> max relative rounding error in normal range is <= 1/16 = 6.25%.
  require(max_rel_err_normal <= 0.0625 + 1e-6, "FP8 E4M3 normal relative error must be <= 6.25%");
  require(min_cosine > 0.998, "FP8 E4M3 indexer key cosine similarity must exceed 0.998");

  std::printf("[PASS] test_fp8_e4m3_indexer_key_roundtrip (max_rel=%.4f, min_cos=%.6f)\n",
              max_rel_err_normal, min_cosine);
}

// ---------------------------------------------------------------------------
// Test 2: Fast Bypass for n_kv <= 2048 & Activation at n_kv = 2049
// ---------------------------------------------------------------------------

void test_fast_bypass_up_to_2048() {
  DsaLightningIndexerConfig cfg{};
  cfg.hidden_dim = 32U;
  require(cfg.topk == 2048U, "default topk must be 2048");

  DsaLightningIndexer indexer(cfg);
  const auto weights =
      SyntheticLayerWeights::create(cfg.hidden_dim, cfg.indexer_heads, cfg.indexer_dim, 0x303ULL);
  const auto wview = weights.view();

  SplitRng rng(0x404ULL);
  std::vector<float> x_tok(static_cast<size_t>(cfg.hidden_dim));
  for (float& v : x_tok) v = rng.next_uniform(-1.0f, 1.0f);

  // Populate 1 token -> bypass = true (even without Q weights, proving zero Q work).
  require(indexer.append_keys(0U, x_tok.data(), 1U, wview), "append 1 key");
  DsaIndexerLayerWeights empty_w{};
  {
    const auto r = indexer.build_indexer_mask(0U, nullptr, 1U, nullptr, empty_w);
    require(r.valid && r.bypass, "n_kv=1 must trigger fast bypass");
    require(r.n_kv == 1U && r.topk == 2048U, "metadata match at n_kv=1");
    require(r.selected_positions.empty() && r.additive_mask.empty(),
            "bypass must not allocate sparse mask");
  }

  // Populate up to 1024 tokens -> bypass = true.
  std::vector<float> batch1023(static_cast<size_t>(1023U) * static_cast<size_t>(cfg.hidden_dim));
  for (float& v : batch1023) v = rng.next_uniform(-1.0f, 1.0f);
  require(indexer.append_keys(0U, batch1023.data(), 1023U, wview), "append to 1024");
  {
    const auto r = indexer.build_indexer_mask(0U, nullptr, 1U, nullptr, empty_w);
    require(r.valid && r.bypass && r.n_kv == 1024U, "n_kv=1024 must trigger fast bypass");
  }

  // Populate to exact boundary 2048 tokens -> bypass = true.
  std::vector<float> batch1024(static_cast<size_t>(1024U) * static_cast<size_t>(cfg.hidden_dim));
  for (float& v : batch1024) v = rng.next_uniform(-1.0f, 1.0f);
  require(indexer.append_keys(0U, batch1024.data(), 1024U, wview), "append to 2048");
  {
    const auto r = indexer.build_indexer_mask(0U, nullptr, 1U, nullptr, empty_w);
    require(r.valid && r.bypass && r.n_kv == 2048U, "n_kv=2048 boundary must trigger fast bypass");
  }

  // Populate 1 more token -> n_kv = 2049 -> bypass = false, exact top-2048 selected.
  require(indexer.append_keys(0U, x_tok.data(), 1U, wview), "append to 2049");
  {
    const auto r = indexer.build_indexer_mask(0U, x_tok.data(), 1U, nullptr, wview);
    require(r.valid && !r.bypass && r.n_kv == 2049U, "n_kv=2049 must disable bypass");
    require(r.selected_positions.size() == 1U && r.selected_positions[0].size() == 2048U,
            "n_kv=2049 must select exact 2048 positions");
  }

  // Verify truncate rollback back to 2048 re-enables fast bypass.
  // Populate remaining 7 layers to 2049 first so truncate succeeds across all 8 layers.
  std::vector<uint8_t> zero_k(static_cast<size_t>(cfg.indexer_dim), 0U);
  for (uint32_t l = 1U; l < cfg.n_dsa_layers; ++l) {
    for (uint32_t t = 0U; t < 2049U; ++t) {
      require(indexer.cache().append_key_fp8(l, zero_k.data()), "fill other layers");
    }
  }
  require(indexer.cache().truncate(2048U), "truncate back to 2048 must succeed");
  {
    const auto r = indexer.build_indexer_mask(0U, nullptr, 1U, nullptr, empty_w);
    require(r.valid && r.bypass && r.n_kv == 2048U, "post-truncate n_kv=2048 must bypass");
  }

  std::printf("[PASS] test_fast_bypass_up_to_2048\n");
}

// ---------------------------------------------------------------------------
// Test 3: Exact Top-2048 Selection & Causal Mask at n_kv = 4096 and 8192
// ---------------------------------------------------------------------------

void run_sparse_selection_and_causal_test(uint32_t n_kv,
                                          uint32_t early_q_pos,
                                          uint32_t mid_q_pos,
                                          uint64_t seed) {
  DsaLightningIndexerConfig cfg{};
  cfg.hidden_dim = 32U; // Fast host execution while keeping exact indexer_heads=4, indexer_dim=128, topk=2048
  require(cfg.indexer_heads == 4U && cfg.indexer_dim == 128U && cfg.topk == 2048U,
          "must test exact upstream DSA indexer dimensions");

  DsaLightningIndexer indexer(cfg);
  indexer.cache().reserve(n_kv);

  const auto weights =
      SyntheticLayerWeights::create(cfg.hidden_dim, cfg.indexer_heads, cfg.indexer_dim, seed);
  const auto wview = weights.view();

  SplitRng rng(seed ^ 0x55AA55AAULL);
  std::vector<float> x_all(static_cast<size_t>(n_kv) * static_cast<size_t>(cfg.hidden_dim));
  for (float& v : x_all) v = rng.next_uniform(-1.5f, 1.5f);

  constexpr uint32_t kLayer = 3U; // Test a non-zero DSA layer
  require(indexer.append_keys(kLayer, x_all.data(), n_kv, wview), "append_keys for n_kv");
  require(indexer.cache().seq_len(kLayer) == n_kv, "cache seq_len must equal n_kv");

  // Craft a query batch of 3 positions:
  //   q0 = early_q_pos (< 2048, so all 0..early_q_pos must be selected, zero future tokens)
  //   q1 = mid_q_pos   (> 2048 and < n_kv - 1, so exact 2048 selected, all <= mid_q_pos)
  //   q2 = n_kv - 1    (full decode position, exact 2048 selected from [0, n_kv - 1])
  const uint32_t q_positions[3] = {early_q_pos, mid_q_pos, n_kv - 1U};
  std::vector<float> x_q(3U * static_cast<size_t>(cfg.hidden_dim));
  for (uint32_t qi = 0U; qi < 3U; ++qi) {
    const float* src =
        x_all.data() + static_cast<size_t>(q_positions[qi]) * static_cast<size_t>(cfg.hidden_dim);
    std::copy_n(src, static_cast<size_t>(cfg.hidden_dim),
                x_q.data() + static_cast<size_t>(qi) * static_cast<size_t>(cfg.hidden_dim));
  }

  BuildIndexerMaskOptions opts{};
  opts.materialize_additive_mask = true;
  opts.return_scores = true;

  const auto res = indexer.build_indexer_mask(kLayer, x_q.data(), 3U, q_positions, wview, opts);
  require(res.valid && !res.bypass, "n_kv > 2048 must produce sparse mask");
  require(res.n_tokens == 3U && res.n_kv == n_kv && res.topk == 2048U, "result metadata");
  require(res.selected_positions.size() == 3U, "3 query rows");
  require(res.additive_mask.size() == 3U * static_cast<size_t>(n_kv), "additive mask size");
  opts.return_scores = false;
  auto fast = indexer.build_indexer_mask(kLayer, x_q.data(), 3U, q_positions, wview, opts);
  require(fast.valid && fast.selected_positions == res.selected_positions &&
          fast.additive_mask == res.additive_mask && fast.scores.empty(), "mixed-window score-free parity");
  require(res.scores.size() == 3U * static_cast<size_t>(n_kv), "scores size");

  for (uint32_t qi = 0U; qi < 3U; ++qi) {
    const uint32_t q_pos = q_positions[qi];
    const uint32_t expected_count = std::min<uint32_t>(q_pos + 1U, cfg.topk);
    const auto& picked = res.selected_positions[qi];
    require(picked.size() == static_cast<size_t>(expected_count),
            "selected count must equal min(q_pos + 1, 2048)");

    // Verify strictly ascending and strict causal bound (pos <= q_pos).
    for (size_t i = 0; i < picked.size(); ++i) {
      require(picked[i] <= q_pos, "causal violation: selected future token > q_pos");
      if (i > 0) {
        require(picked[i - 1] < picked[i], "selected positions must be strictly ascending");
      }
    }

    // Independent reference scores & exact top-K match.
    const float* x_qi = x_q.data() + static_cast<size_t>(qi) * static_cast<size_t>(cfg.hidden_dim);
    const auto ref_scores =
        reference_scores_for_query(cfg, indexer.cache(), kLayer, x_qi, q_pos, wview);

    const float* got_scores = res.scores.data() + static_cast<size_t>(qi) * static_cast<size_t>(n_kv);
    for (uint32_t t = 0U; t < n_kv; ++t) {
      if (t > q_pos) {
        require(std::isinf(got_scores[t]) && got_scores[t] < 0.0f,
                "future score must be -infinity");
      } else {
        require(std::abs(got_scores[t] - ref_scores[t]) <= 1e-5f,
                "indexer score must match upstream reference math");
      }
    }

    std::vector<float> visible_ref(ref_scores.begin(),
                                   ref_scores.begin() + static_cast<std::ptrdiff_t>(q_pos + 1U));
    const auto ref_picked = select_dsa_topk_positions(visible_ref, cfg.topk);
    require(picked == ref_picked, "selected top-K positions must match reference exactly");

    // Verify additive mask has exact 0.0f on selected and -inf everywhere else.
    const float* mask_row =
        res.additive_mask.data() + static_cast<size_t>(qi) * static_cast<size_t>(n_kv);
    uint32_t allowed_cnt = 0U;
    for (uint32_t t = 0U; t < n_kv; ++t) {
      if (mask_row[t] == 0.0f) {
        require(t <= q_pos, "additive mask allowed a future token");
        require(std::binary_search(picked.begin(), picked.end(), t),
                "additive mask 0.0f must be in selected_positions");
        ++allowed_cnt;
      } else {
        require(std::isinf(mask_row[t]) && mask_row[t] < 0.0f,
                "unselected additive mask entry must be -inf");
      }
    }
    require(allowed_cnt == expected_count, "additive mask allowed count must match expected_count");
  }

  std::printf("[PASS] run_sparse_selection_and_causal_test (n_kv=%u, q_pos={%u,%u,%u})\n",
              n_kv, early_q_pos, mid_q_pos, n_kv - 1U);
}

// ---------------------------------------------------------------------------
// Test 4: ReLU Gating, Weight Scaling (1/sqrt(dim*heads)), and Full hidden_dim=3072
// ---------------------------------------------------------------------------

void test_relu_scaling_and_full_hidden_dim() {
  // Part A: Analytic verification of ReLU(dot(q[h], k[t])) and 1/sqrt(dim*heads).
  DsaLightningIndexerConfig cfg{};
  cfg.hidden_dim = 4U;
  cfg.indexer_heads = 4U;
  cfg.indexer_dim = 128U;
  cfg.topk = 2U;

  DsaLightningIndexer indexer(cfg);

  // Directly inject 4 known FP8 keys into layer 0:
  //   t=0: all +1.0f
  //   t=1: all -1.0f  (negative dot with +q -> ReLU must clamp to 0.0)
  //   t=2: all +2.0f  (2x score of t=0)
  //   t=3: all +4.0f  (future token when q_pos=2 -> must be causally masked!)
  std::vector<float> k0(128U, 1.0f);
  std::vector<float> k1(128U, -1.0f);
  std::vector<float> k2(128U, 2.0f);
  std::vector<float> k3(128U, 4.0f);
  require(indexer.cache().append_key_f32(0U, k0.data()), "k0");
  require(indexer.cache().append_key_f32(0U, k1.data()), "k1");
  require(indexer.cache().append_key_f32(0U, k2.data()), "k2");
  require(indexer.cache().append_key_f32(0U, k3.data()), "k3");

  // Query x = [1, -1, 1, -1] (already zero-mean, unit-variance -> LayerNorm(x) == x up to eps).
  const float x_q[4] = {1.0f, -1.0f, 1.0f, -1.0f};
  // Set indexer_attn_q_b so that:
  //   head 0: q[0][d] = +1.0f (dot with +1 key = +128, dot with -1 key = -128 -> ReLU = 0)
  //   head 1: q[1][d] = -1.0f (dot with +1 key = -128 -> ReLU = 0, dot with -1 key = +128)
  //   head 2: q[2][d] = +0.5f
  //   head 3: q[3][d] =  0.0f
  std::vector<float> q_b(static_cast<size_t>(cfg.indexer_heads) * cfg.indexer_dim * cfg.hidden_dim,
                         0.0f);
  for (uint32_t d = 0U; d < cfg.indexer_dim; ++d) {
    q_b[(0U * cfg.indexer_dim + d) * cfg.hidden_dim + 0U] = 1.0f;  // * x_norm[0] (~+1)
    q_b[(1U * cfg.indexer_dim + d) * cfg.hidden_dim + 0U] = -1.0f; // * x_norm[0] (~+1)
    q_b[(2U * cfg.indexer_dim + d) * cfg.hidden_dim + 0U] = 0.5f;  // * x_norm[0] (~+1)
  }
  // Set indexer_proj so raw weights = [2.0, 0.5, 4.0, 1.0] -> divided by sqrt(512).
  std::vector<float> proj(static_cast<size_t>(cfg.indexer_heads) * cfg.hidden_dim, 0.0f);
  proj[0U * cfg.hidden_dim + 0U] = 2.0f;
  proj[1U * cfg.hidden_dim + 0U] = 0.5f;
  proj[2U * cfg.hidden_dim + 0U] = 4.0f;
  proj[3U * cfg.hidden_dim + 0U] = 1.0f;

  DsaIndexerLayerWeights w{};
  w.indexer_attn_q_b = q_b.data();
  w.indexer_proj = proj.data();

  const uint32_t q_pos = 2U; // t=3 (+4.0f) is in the future and MUST be excluded
  BuildIndexerMaskOptions opts{};
  opts.return_scores = true;
  opts.materialize_additive_mask = true;

  const auto res = indexer.build_indexer_mask(0U, x_q, 1U, &q_pos, w, opts);
  require(res.valid && !res.bypass, "analytic test must not bypass");
  require(res.selected_positions[0].size() == 2U, "must select top-2");
  // Expected analytic scores (with x_norm[0] = 1 / sqrt(1 + 1e-5)):
  const double inv_std = 1.0 / std::sqrt(1.0 + 1e-5);
  const double scale = 1.0 / std::sqrt(512.0);
  const double exp_s0 = scale * (2.0 * (128.0 * inv_std) + 4.0 * (64.0 * inv_std));
  const double exp_s1 = scale * (0.5 * (128.0 * inv_std));
  const double exp_s2 = 2.0 * exp_s0;

  require(std::abs(static_cast<double>(res.scores[0]) - exp_s0) < 1e-4, "analytic score[0]");
  require(std::abs(static_cast<double>(res.scores[1]) - exp_s1) < 1e-4, "analytic score[1]");
  require(std::abs(static_cast<double>(res.scores[2]) - exp_s2) < 1e-4, "analytic score[2]");
  require(std::isinf(res.scores[3]) && res.scores[3] < 0.0f, "future token score[3] == -inf");
  // Top-2 among {0, 1, 2} are {0, 2} (t=2 highest, t=0 second, t=3 causally masked).
  require(res.selected_positions[0][0] == 0U && res.selected_positions[0][1] == 2U,
          "analytic top-2 must select {0, 2} and exclude future t=3");

  // Part B: Verify full NemoChonk-Nano default hidden_dim = 3072 end-to-end.
  DsaLightningIndexerConfig full_cfg{};
  require(full_cfg.n_dsa_layers == 8U && full_cfg.hidden_dim == 3072U &&
              full_cfg.n_heads == 16U && full_cfg.n_kv_heads == 1U &&
              full_cfg.head_dim == 256U && full_cfg.indexer_heads == 4U &&
              full_cfg.indexer_dim == 128U && full_cfg.topk == 2048U,
          "default config must match NemoChonk-Nano-95B-A7B DSA spec");
  full_cfg.topk = 4U; // Small topk to exercise full 3072-dim path in <5ms
  DsaLightningIndexer full_indexer(full_cfg);
  const auto full_w = SyntheticLayerWeights::create(
      full_cfg.hidden_dim, full_cfg.indexer_heads, full_cfg.indexer_dim, 0x999ULL);
  SplitRng rng(0xAAAULL);
  std::vector<float> full_x(8U * static_cast<size_t>(full_cfg.hidden_dim));
  for (float& v : full_x) v = rng.next_uniform(-0.5f, 0.5f);
  require(full_indexer.append_keys(7U, full_x.data(), 8U, full_w.view()),
          "full 3072-dim append_keys on layer 7");
  const auto full_res = full_indexer.build_indexer_mask(
      7U, full_x.data() + 7U * static_cast<size_t>(full_cfg.hidden_dim), 1U, nullptr,
      full_w.view());
  require(full_res.valid && !full_res.bypass && full_res.selected_positions[0].size() == 4U,
          "full 3072-dim build_indexer_mask must succeed");

  std::printf("[PASS] test_relu_scaling_and_full_hidden_dim\n");
}

// ---------------------------------------------------------------------------
// Test 5: Exact 5 KiB/tok FP8 KV + Indexer Memory Accounting up to 512K (and 1M)
// ---------------------------------------------------------------------------

void test_exact_5kib_memory_accounting_up_to_512k() {
  const DsaLightningIndexerConfig cfg{};
  require(cfg.validate(), "default config must be valid");

  // Single-token breakdown.
  const auto s1 = compute_dsa_fp8_memory_stats(cfg, 1ULL);
  require(!s1.overflow, "no overflow at 1 token");
  require(s1.kv_bytes_per_layer_per_token == 512ULL, "K(256B)+V(256B) = 512 B/layer/tok");
  require(s1.indexer_k_bytes_per_layer_per_token == 128ULL, "Indexer K = 128 B/layer/tok");
  require(s1.total_bytes_per_layer_per_token == 640ULL, "Total = 640 B/layer/tok");
  require(s1.total_bytes_per_token == 5120ULL, "8 DSA layers = 5,120 B/tok (5 KiB/tok)");
  require(s1.total_bytes_per_token == kDsaFp8KvBytesPerToken,
          "must match nemochonk_config.hpp kDsaFp8KvBytesPerToken");
  require(s1.total_kv_bytes == 4096ULL, "8 layers * 512 B = 4,096 B KV/tok");
  require(s1.total_indexer_k_bytes == 1024ULL, "8 layers * 128 B = 1,024 B Indexer K/tok");
  require(s1.total_cache_bytes == 5120ULL, "total at 1 tok = 5,120 B");

  // Sweep key context lengths up to 512K (and 1M).
  struct Checkpoint {
    uint64_t tokens;
    uint64_t expected_total_bytes;
    uint64_t expected_kv_bytes;
    uint64_t expected_indexer_bytes;
  };
  const Checkpoint checks[] = {
      {2048ULL,    2048ULL * 5120ULL,    2048ULL * 4096ULL,    2048ULL * 1024ULL},    // 10 MiB
      {4096ULL,    4096ULL * 5120ULL,    4096ULL * 4096ULL,    4096ULL * 1024ULL},    // 20 MiB
      {8192ULL,    8192ULL * 5120ULL,    8192ULL * 4096ULL,    8192ULL * 1024ULL},    // 40 MiB
      {131072ULL,  671088640ULL,         536870912ULL,         134217728ULL},         // 640 MiB (128K)
      {262144ULL,  1342177280ULL,        1073741824ULL,        268435456ULL},         // 1.25 GiB (256K)
      {524288ULL,  2684354560ULL,        2147483648ULL,        536870912ULL},         // 2.50 GiB (512K)
      {1048576ULL, 5368709120ULL,        4294967296ULL,        1073741824ULL},        // 5.00 GiB (1M)
  };

  for (const auto& c : checks) {
    const auto st = compute_dsa_fp8_memory_stats(cfg, c.tokens);
    require(!st.overflow, "must not overflow up to 1M tokens");
    require(st.total_cache_bytes == c.expected_total_bytes, "total_cache_bytes mismatch");
    require(st.total_kv_bytes == c.expected_kv_bytes, "total_kv_bytes mismatch");
    require(st.total_indexer_k_bytes == c.expected_indexer_bytes, "total_indexer_k_bytes mismatch");
    require(st.total_kv_bytes + st.total_indexer_k_bytes == st.total_cache_bytes,
            "KV + Indexer K must sum to total");

    // Cross-check against nemochonk_dsa_kv.hpp compute_dsa_kv_layout.
    DsaKvConfig kv_cfg{};
    kv_cfg.max_context_tokens = static_cast<uint32_t>(c.tokens);
    kv_cfg.page_size_tokens = 64U;
    kv_cfg.fp8_cache = true;
    const auto layout = compute_dsa_kv_layout(kv_cfg);
    require(layout.valid && layout.total_bytes == st.total_cache_bytes,
            "must match nemochonk_dsa_kv.hpp layout bytes");
  }

  // Verify live cache byte tracking across all 8 DSA layers.
  DsaIndexerKeyCache live_cache(cfg);
  std::vector<uint8_t> dummy_k(static_cast<size_t>(cfg.indexer_dim), 0x38U); // +1.0f in E4M3FN
  constexpr uint32_t kLiveTokens = 512U;
  for (uint32_t l = 0U; l < cfg.n_dsa_layers; ++l) {
    for (uint32_t t = 0U; t < kLiveTokens; ++t) {
      require(live_cache.append_key_fp8(l, dummy_k.data()), "append live key");
    }
  }
  const auto live_stats = live_cache.memory_stats_for_tokens(kLiveTokens);
  require(live_cache.indexer_k_bytes_stored() == live_stats.total_indexer_k_bytes,
          "live stored indexer bytes must match exact 8*128*n_tokens accounting");
  require(live_cache.indexer_k_bytes_stored() == 524288ULL,
          "512 tokens across 8 layers = 524,288 B (512 KiB) indexer K");

  std::printf("[PASS] test_exact_5kib_memory_accounting_up_to_512k (512K=%llu B = 2.5 GiB)\n",
              static_cast<unsigned long long>(compute_dsa_fp8_memory_stats(cfg, 524288ULL).total_cache_bytes));
}

void test_bounded_selector_exact() {
  std::vector<float> scores(1048576);
  uint32_t rng = 12345U;
  for (auto& score : scores) {
    rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5;
    score = static_cast<float>(rng % 3000U);
  }
  scores[0] = std::numeric_limits<float>::quiet_NaN();
  scores[1] = std::numeric_limits<float>::infinity();
  scores[2] = -std::numeric_limits<float>::infinity();
  std::vector<uint32_t> ref(scores.size());
  std::iota(ref.begin(),ref.end(),0U);
  auto cmp = [&](uint32_t a,uint32_t b) {
    auto normal = [&](uint32_t id) { return std::isfinite(scores[id]) ? scores[id] : -std::numeric_limits<float>::infinity(); };
    return normal(a)!=normal(b) ? normal(a)>normal(b) : a<b;
  };
  std::sort(ref.begin(),ref.end(),cmp);
  std::vector<uint32_t> scratch;
  for (uint32_t k : {1048576U,1U,7U,2048U}) {
    std::vector<uint32_t> expected(ref.begin(),ref.begin()+k);
    std::sort(expected.begin(),expected.end());
    require(select_dsa_topk_positions(scores,k)==expected, "bounded frontier exact oracle");
    select_dsa_topk_positions(scores,k,scratch);
    require(scratch==expected, "bounded frontier reusable scratch exact oracle");
  }
  for (size_t b=0;b<256;++b) {
    const auto got=std::bit_cast<uint32_t>(kFp8E4m3Decode[b]);
    const auto want=std::bit_cast<uint32_t>(fp8_e4m3_to_f32(static_cast<uint8_t>(b)));
    require(got==want,"FP8 decode lookup exact bits");
  }
  std::printf("[PASS] bounded selector 1M tokens, ties/nonfinites, FP8 all 256 bit patterns\n");
}

} // namespace

void test_streaming_score_frontier() {
  std::vector<float> scores(1048576);
  uint32_t rng=17U;
  for(size_t i=0;i<scores.size();++i) {
    rng=rng*1664525U+1013904223U;
    scores[i]=float(int32_t(rng%127U)-63);
    if(i%11U==0U)scores[i]=std::numeric_limits<float>::quiet_NaN();
    if(i%13U==0U)scores[i]=std::numeric_limits<float>::infinity();
    if(i%17U==0U)scores[i]=-std::numeric_limits<float>::infinity();
  }
  for(uint32_t n:{1U,9U,64U,2049U,8192U,1048576U})for(uint32_t k:{1U,3U,64U,2048U}) {
    DsaScoreFrontier f;
    f.reset(std::min(n,k));
    for(uint32_t i=0;i<n;++i)f.push(i,scores[i]);
    std::vector<uint32_t> exact,actual;
    select_dsa_topk_positions(std::span<const float>(scores.data(),n),k,exact);
    f.finish(actual);
    assert(actual==exact);
    assert(f.workspace_bytes()<=size_t(std::min(n,k))*16U);
  }
  DsaLightningIndexerConfig cfg{};
  DsaIndexerKeyCache cache(cfg);
  std::vector<uint8_t> code(cfg.indexer_dim,0x41U);
  assert(cache.append_key_fp8(0,code.data()));
  for(uint32_t i=0;i<2048;++i)assert(cache.append_key_fp8(0,cache.key_fp8(0,0)));
  assert(std::equal(code.begin(),code.end(),cache.key_fp8(0,2048)));
  std::printf("streamed exact selector and aliased key growth: PASS\n");
}

int main() {
  test_bounded_selector_exact();
  test_streaming_score_frontier();
  test_fp8_e4m3_indexer_key_roundtrip();
  test_fast_bypass_up_to_2048();
  run_sparse_selection_and_causal_test(4096U, 1000U, 3000U, 0x1111ULL);
  run_sparse_selection_and_causal_test(8192U, 1500U, 5000U, 0x2222ULL);
  test_relu_scaling_and_full_hidden_dim();
  test_exact_5kib_memory_accounting_up_to_512k();
  std::printf("[ALL PASS] test_dsa_lightning_indexer\n");
  return 0;
}
