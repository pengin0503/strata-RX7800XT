#include "nemochonk_test_util.hpp"
#include "nemochonk_backend.hpp"
#include "nemochonk_dsa_lightning_indexer.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>
#include <type_traits>

namespace {

using namespace strata::nemochonk;
using namespace strata::nemochonk::cpu;

// Deterministic xorshift32 PRNG for reproducible synthetic weights & activations.
struct Rng {
  uint32_t state = 0x13579BDFU;

  uint32_t next_u32() noexcept {
    uint32_t x = state;
    x ^= x << 13U;
    x ^= x >> 17U;
    x ^= x << 5U;
    state = x;
    return x;
  }

  float uniform(float lo, float hi) noexcept {
    const float u = static_cast<float>(next_u32() & 0x00FFFFFFU) / static_cast<float>(0x01000000U);
    return lo + (hi - lo) * u;
  }
};

std::vector<float> make_matrix(Rng& rng, size_t n, float scale) {
  std::vector<float> v(n);
  for (size_t i = 0U; i < n; ++i) {
    v[i] = rng.uniform(-scale, scale);
  }
  return v;
}

// ============================================================================
// Synthetic 72-Sublayer Model Storage (shared across forward & rollback tests)
// ============================================================================

struct SyntheticGdpWeightsStorage {
  std::vector<float> conv_weight;
  std::vector<float> conv_bias;
  std::vector<float> w_q;
  std::vector<float> w_k_h3;
  std::vector<float> w_v_h3;
  std::vector<float> w_beta_h3;
  std::vector<float> w_decay;
  std::vector<float> decay_scale;
  std::vector<float> w_z_gate;
  std::vector<float> rms_weight;
  std::vector<float> w_out;

  GdpStepWeights view() const {
    GdpStepWeights w{};
    w.conv_weight = conv_weight.data();
    w.conv_bias = conv_bias.data();
    w.conv_apply_silu = true;
    w.w_q = w_q.data();
    w.w_k_h3 = w_k_h3.data();
    w.w_v_h3 = w_v_h3.data();
    w.w_beta_h3 = w_beta_h3.data();
    w.w_decay = w_decay.data();
    w.decay_scale = decay_scale.data();
    w.w_z_gate = w_z_gate.data();
    w.rms_weight = rms_weight.data();
    w.w_out = w_out.data();
    w.rms_eps = 1.0e-6f;
    return w;
  }
};

struct SyntheticDsaWeightsStorage {
  std::vector<float> w_q;
  std::vector<float> w_k;
  std::vector<float> w_v;
  std::vector<float> w_o;
  std::vector<float> w_idx_q;
  std::vector<float> w_idx_k;
  std::vector<float> idx_head_weights;

  DsaStepWeights view() const {
    DsaStepWeights w{};
    w.w_q = w_q.data();
    w.w_k = w_k.data();
    w.w_v = w_v.data();
    w.w_o = w_o.data();
    w.w_idx_q = w_idx_q.data();
    w.w_idx_k = w_idx_k.data();
    w.idx_head_weights = idx_head_weights.data();
    w.sm_scale = 0.0f;
    w.indexer_use_relu = true;
    w.apply_rope = true;
    return w;
  }
};

struct SyntheticMoeWeightsStorage {
  std::vector<float> w_router;
  std::vector<float> router_bias;
  std::vector<float> w_latent_down;
  std::vector<float> w_latent_up;
  std::vector<float> w_shared_up;
  std::vector<float> w_shared_down;

  // Quantized routed expert storage (MXFP4)
  std::vector<std::vector<uint8_t>> expert_up_bytes;
  std::vector<std::vector<uint8_t>> expert_down_bytes;
  std::vector<BottleneckExpertWeights> expert_views;

  MoeStepWeights view(const float* shortcut_res) const {
    MoeStepWeights w{};
    w.w_router = w_router.data();
    w.router_load_balance_bias = router_bias.data();
    w.w_latent_down = w_latent_down.data();
    w.w_latent_up = w_latent_up.data();
    w.hot_expert_codec = "MXFP4";
    w.cold_expert_codec = "MXFP4";
    w.routed_experts = expert_views.data();
    w.num_routed_experts = static_cast<uint32_t>(expert_views.size());
    w.w_shared_up = w_shared_up.data();
    w.w_shared_down = w_shared_down.data();
    w.shared_hidden_dim = 0U;
    w.shortcut_residual = shortcut_res;
    w.apply_shortcut_moe_pos1 = true;
    w.routed_scale = kMoeRoutedScale;
    w.promote_threshold = 2U;
    return w;
  }
};

struct SyntheticDenseWeightsStorage {
  std::vector<float> w_up;
  std::vector<float> w_down;

  DenseFfnWeights view() const {
    DenseFfnWeights w{};
    w.w_up = w_up.data();
    w.w_down = w_down.data();
    w.w_gate = nullptr;
    return w;
  }
};

std::vector<uint8_t> make_mxfp4_matrix(Rng& rng, uint32_t rows, uint32_t cols, uint8_t e8m0_exp) {
  const uint32_t blocks_per_row = (cols + kMxfp4BlockSize - 1U) / kMxfp4BlockSize;
  const size_t row_stride = static_cast<size_t>(blocks_per_row) * kMxfp4BytesPerBlock;
  std::vector<uint8_t> buf(static_cast<size_t>(rows) * row_stride, 0U);
  uint8_t codes[32]{};
  for (uint32_t r = 0U; r < rows; ++r) {
    for (uint32_t b = 0U; b < blocks_per_row; ++b) {
      for (uint32_t i = 0U; i < 32U; ++i) {
        codes[i] = static_cast<uint8_t>(rng.next_u32() & 0x0FU);
      }
      pack_mxfp4_block(codes, e8m0_exp,
                       buf.data() + static_cast<size_t>(r) * row_stride +
                           static_cast<size_t>(b) * kMxfp4BytesPerBlock);
    }
  }
  return buf;
}

struct Synthetic72LayerModel {
  NemoChonkModelDims dims;
  std::vector<SublayerKind> sublayers;
  std::vector<float> embed_table; // [vocab_size, dim]
  std::vector<std::vector<float>> norm_weights; // [num_sublayers, dim]
  std::vector<SyntheticGdpWeightsStorage> gdp_layers;
  std::vector<SyntheticDsaWeightsStorage> dsa_layers;
  std::vector<SyntheticMoeWeightsStorage> moe_layers;
  std::vector<SyntheticDenseWeightsStorage> dense_layers;
  std::vector<float> final_norm_weight;
  std::vector<float> lm_head_weight; // [vocab_size, dim]

  explicit Synthetic72LayerModel(const NemoChonkModelDims& d, uint32_t seed = 0xCAFEBABEU)
      : dims(d) {
    auto summary = parse_hybrid_pattern(dims.hybrid_pattern, &sublayers);
    CHECK(summary.valid);
    CHECK(sublayers.size() == kNumSublayers);

    Rng rng{seed};
    const float s = 0.08f;
    embed_table = make_matrix(rng, static_cast<size_t>(dims.vocab_size) * dims.dim, 0.25f);
    norm_weights.resize(dims.num_sublayers);
    for (uint32_t i = 0U; i < dims.num_sublayers; ++i) {
      norm_weights[i].assign(dims.dim, 1.0f);
    }

    gdp_layers.resize(dims.num_gdp_layers);
    for (auto& g : gdp_layers) {
      g.conv_weight = make_matrix(rng, static_cast<size_t>(dims.dim) * dims.gdp_conv_kernel, 0.2f);
      g.conv_bias = make_matrix(rng, dims.dim, 0.02f);
      g.w_q = make_matrix(
          rng, static_cast<size_t>(dims.gdp_num_qk_heads) * dims.gdp_qk_dim * dims.dim, s);
      g.w_k_h3 = make_matrix(rng,
                             static_cast<size_t>(dims.gdp_num_qk_heads) *
                                 dims.gdp_householder_order * dims.gdp_qk_dim * dims.dim,
                             s);
      g.w_v_h3 = make_matrix(rng,
                             static_cast<size_t>(dims.gdp_num_v_heads) *
                                 dims.gdp_householder_order * dims.gdp_v_dim * dims.dim,
                             s);
      g.w_beta_h3 = make_matrix(
          rng, static_cast<size_t>(dims.gdp_num_v_heads) * dims.gdp_householder_order * dims.dim,
          0.15f);
      g.w_decay = make_matrix(rng, static_cast<size_t>(dims.gdp_num_v_heads) * dims.dim, 0.1f);
      g.decay_scale.assign(dims.gdp_num_v_heads, 0.5f);
      g.w_z_gate = make_matrix(
          rng, static_cast<size_t>(dims.gdp_num_v_heads) * dims.gdp_v_dim * dims.dim, s);
      g.rms_weight.assign(dims.gdp_v_dim, 1.0f);
      g.w_out = make_matrix(
          rng, static_cast<size_t>(dims.dim) * dims.gdp_num_v_heads * dims.gdp_v_dim, s);
    }

    dsa_layers.resize(dims.num_dsa_layers);
    for (auto& a : dsa_layers) {
      a.w_q = make_matrix(
          rng, static_cast<size_t>(dims.dsa_num_heads) * dims.dsa_head_dim * dims.dim, s);
      a.w_k = make_matrix(rng, static_cast<size_t>(dims.dsa_head_dim) * dims.dim, s);
      a.w_v = make_matrix(rng, static_cast<size_t>(dims.dsa_head_dim) * dims.dim, s);
      a.w_o = make_matrix(
          rng, static_cast<size_t>(dims.dim) * dims.dsa_num_heads * dims.dsa_head_dim, s);
      a.w_idx_q = make_matrix(
          rng, static_cast<size_t>(dims.dsa_indexer_heads) * dims.dsa_indexer_head_dim * dims.dim,
          s);
      a.w_idx_k = make_matrix(rng, static_cast<size_t>(dims.dsa_indexer_head_dim) * dims.dim, s);
      a.idx_head_weights.assign(dims.dsa_indexer_heads, 0.5f);
    }

    moe_layers.resize(dims.num_moe_layers);
    for (auto& m : moe_layers) {
      m.w_router =
          make_matrix(rng, static_cast<size_t>(dims.moe_num_routed_experts) * dims.dim, 0.1f);
      m.router_bias = make_matrix(rng, dims.moe_num_routed_experts, 0.02f);
      m.w_latent_down =
          make_matrix(rng, static_cast<size_t>(dims.moe_expert_latent_dim) * dims.dim, s);
      m.w_latent_up =
          make_matrix(rng, static_cast<size_t>(dims.dim) * dims.moe_expert_latent_dim, s);
      m.w_shared_up =
          make_matrix(rng, static_cast<size_t>(dims.moe_expert_hidden_dim) * dims.dim, s);
      m.w_shared_down =
          make_matrix(rng, static_cast<size_t>(dims.dim) * dims.moe_expert_hidden_dim, s);

      m.expert_up_bytes.resize(dims.moe_num_routed_experts);
      m.expert_down_bytes.resize(dims.moe_num_routed_experts);
      m.expert_views.resize(dims.moe_num_routed_experts);
      for (uint32_t e = 0U; e < dims.moe_num_routed_experts; ++e) {
        // E8M0 exponent 121 => 2^-6 = 0.015625 keeps activations well-conditioned across 72 sublayers
        m.expert_up_bytes[e] =
            make_mxfp4_matrix(rng, dims.moe_expert_hidden_dim, dims.moe_expert_latent_dim, 121U);
        m.expert_down_bytes[e] =
            make_mxfp4_matrix(rng, dims.moe_expert_latent_dim, dims.moe_expert_hidden_dim, 121U);
        m.expert_views[e].w_up = m.expert_up_bytes[e].data();
        m.expert_views[e].w_down = m.expert_down_bytes[e].data();
      }
    }

    dense_layers.resize(dims.num_dense_layers);
    for (auto& f : dense_layers) {
      f.w_up = make_matrix(rng, static_cast<size_t>(dims.hidden_dim) * dims.dim, s);
      f.w_down = make_matrix(rng, static_cast<size_t>(dims.dim) * dims.hidden_dim, s);
    }

    final_norm_weight.assign(dims.dim, 1.0f);
    lm_head_weight = make_matrix(rng, static_cast<size_t>(dims.vocab_size) * dims.dim, 0.1f);
  }

  // Runs a full 72-sublayer forward pass for one token at `pos`, producing `logits_out [vocab_size]`.
  bool forward_token(INemoChonkBackend& backend,
                     uint32_t token_id,
                     uint32_t pos,
                     std::vector<float>& logits_out,
                     uint32_t* dsa_max_selected_out = nullptr) const {
    if (token_id >= dims.vocab_size) return false;
    const uint32_t dim = dims.dim;
    const uint32_t n_streams = dims.wide_residuals;

    // Initialize all 3 wide residual streams from token embedding
    std::vector<float> streams(static_cast<size_t>(n_streams) * dim, 0.0f);
    const float* emb = embed_table.data() + static_cast<size_t>(token_id) * dim;
    for (uint32_t s = 0U; s < n_streams; ++s) {
      std::memcpy(streams.data() + static_cast<size_t>(s) * dim, emb, dim * sizeof(float));
    }

    std::vector<float> normed(dim, 0.0f);
    std::vector<float> sub_out(dim, 0.0f);
    std::vector<float> prev_mixer_out(dim, 0.0f);

    uint32_t gdp_idx = 0U;
    uint32_t dsa_idx = 0U;
    uint32_t moe_idx = 0U;
    uint32_t dense_idx = 0U;
    uint32_t max_selected = 0U;

    for (uint32_t sl = 0U; sl < dims.num_sublayers; ++sl) {
      // Read stream 0 into RMSNorm
      if (!backend.rmsnorm(streams.data(), norm_weights[sl].data(), normed.data(), dim,
                           dims.rms_eps)) {
        return false;
      }

      switch (sublayers[sl]) {
        case SublayerKind::GdpLinear: {
          if (!backend.gdp_linear_step(gdp_idx, normed.data(), gdp_layers[gdp_idx].view(),
                                       sub_out.data())) {
            return false;
          }
          prev_mixer_out = sub_out;
          ++gdp_idx;
          break;
        }
        case SublayerKind::DsaSparse: {
          DsaStepDiagnostics diag{};
          if (!backend.dsa_sparse_mqa_step(dsa_idx, pos, normed.data(), dsa_layers[dsa_idx].view(),
                                           sub_out.data(), &diag)) {
            return false;
          }
          if (diag.selected_count > max_selected) max_selected = diag.selected_count;
          prev_mixer_out = sub_out;
          ++dsa_idx;
          break;
        }
        case SublayerKind::MoeFfn: {
          if (!backend.moe_512_top10_step(moe_idx, normed.data(),
                                          moe_layers[moe_idx].view(prev_mixer_out.data()),
                                          sub_out.data())) {
            return false;
          }
          ++moe_idx;
          break;
        }
        case SublayerKind::DenseFfn: {
          if (!backend.dense_ffn_step(normed.data(), dense_layers[dense_idx].view(),
                                      sub_out.data())) {
            return false;
          }
          ++dense_idx;
          break;
        }
      }

      if (!backend.wide_residual_mix(streams.data(), n_streams, sub_out.data(), nullptr, nullptr,
                                     dim)) {
        return false;
      }
    }

    CHECK(gdp_idx == dims.num_gdp_layers);
    CHECK(dsa_idx == dims.num_dsa_layers);
    CHECK(moe_idx == dims.num_moe_layers);
    CHECK(dense_idx == dims.num_dense_layers);

    if (dsa_max_selected_out != nullptr) *dsa_max_selected_out = max_selected;

    // Final RMSNorm + LM Head logits
    if (!backend.rmsnorm(streams.data(), final_norm_weight.data(), normed.data(), dim,
                         dims.rms_eps)) {
      return false;
    }
    logits_out.resize(dims.vocab_size);
    return backend.lm_head_logits(normed.data(), lm_head_weight.data(), nullptr, logits_out.data(),
                                  dims.vocab_size);
  }
};

// ============================================================================
// Test 1: Model Dims Validation & Core Primitives (RMSNorm, RoPE, WideResidual)
// ============================================================================

void test_dims_and_core_primitives() {
  std::string err;
  const auto prod = NemoChonkModelDims::production();
  CHECK(prod.validate(&err));
  CHECK(prod.dim == 3072U);
  CHECK(prod.num_sublayers == 72U);
  CHECK(prod.moe_num_routed_experts == 512U);
  CHECK(prod.rope_theta == 10000.0f);
  CHECK(prod.wide_residuals == 3U);

  const auto synth = NemoChonkModelDims::compact_synthetic();
  CHECK(synth.validate(&err));
  CHECK(synth.num_sublayers == 72U);

  auto bad = synth;
  bad.dsa_num_kv_heads = 2U;
  CHECK(!bad.validate(&err));

  auto backend = make_cpu_backend();
  NemoChonkBackendOpts opts{};
  opts.max_context_tokens = 32U;
  opts.vram_hot_experts_per_layer = 8U;
  CHECK(backend->init(synth, opts, &err));
  CHECK(std::string(backend->backend_name()) == "cpu_reference_zen5");
  CHECK(!backend->device_info().empty());

  // RMSNorm check + NaN guard
  const float x[4] = {3.0f, 4.0f, 0.0f, 0.0f}; // mean_sq = 25/4 = 6.25, rms = 2.5
  const float w[4] = {1.0f, 2.0f, 1.0f, 1.0f};
  float out[4]{};
  CHECK(backend->rmsnorm(x, w, out, 4U, 1.0e-12f));
  CHECK(std::fabs(out[0] - 1.2f) < 1.0e-5f);
  CHECK(std::fabs(out[1] - 3.2f) < 1.0e-5f);

  const float x_nan[4] = {std::numeric_limits<float>::quiet_NaN(), 2.0f, 0.0f, 0.0f};
  CHECK(backend->rmsnorm(x_nan, nullptr, out, 4U, 1.0e-6f));
  for (float v : out) CHECK(std::isfinite(v));

  // RoPE check (theta = 10000): identity at pos=0, norm-preserving at pos=17
  std::vector<float> q(2U * 32U);
  Rng rng{42U};
  for (float& v : q) v = rng.uniform(-1.0f, 1.0f);
  const std::vector<float> q_orig = q;
  CHECK(backend->rope_apply(q.data(), 2U, 32U, 0U, kRopeTheta));
  for (size_t i = 0U; i < q.size(); ++i) {
    CHECK(std::fabs(q[i] - q_orig[i]) < 1.0e-6f);
  }
  double norm_before = 0.0;
  for (float v : q) norm_before += static_cast<double>(v) * v;
  CHECK(backend->rope_apply(q.data(), 2U, 32U, 17U, kRopeTheta));
  double norm_after = 0.0;
  double diff_sum = 0.0;
  for (size_t i = 0U; i < q.size(); ++i) {
    norm_after += static_cast<double>(q[i]) * q[i];
    diff_sum += std::fabs(static_cast<double>(q[i] - q_orig[i]));
  }
  CHECK(std::fabs(norm_before - norm_after) < 1.0e-4);
  CHECK(diff_sum > 1.0);

  // Wide residual mix (3 streams, retention init = 0.999)
  float streams[3 * 2] = {
      1.0f, 2.0f, // stream 0
      3.0f, 4.0f, // stream 1
      5.0f, 6.0f, // stream 2
  };
  const float sub[2] = {0.5f, -0.5f};
  CHECK(backend->wide_residual_mix(streams, 3U, sub, nullptr, nullptr, 2U));
  // Expected stream 0[0] = 0.999*1 + 0.0005*3 + 0.0005*5 + 1.0*0.5 = 1.503
  CHECK(std::fabs(streams[0] - 1.503f) < 1.0e-5f);
  // Expected stream 1[0] = 0.0005*1 + 0.999*3 + 0.0005*5 + 0.0*0.5 = 3.000
  CHECK(std::fabs(streams[2] - 3.000f) < 1.0e-5f);

  std::printf("[PASS] test_dims_and_core_primitives\n");
}

// ============================================================================
// Test 2: Full 72-Sublayer Synthetic Forward Pass & DSA Top-K Sparsity
// ============================================================================

void test_full_72_sublayer_forward_pass() {
  const auto dims = NemoChonkModelDims::compact_synthetic(/*max_ctx=*/32U, /*routed_experts=*/16U);
  Synthetic72LayerModel model(dims, 0x11223344U);

  CpuNemoChonkBackend backend;
  NemoChonkBackendOpts opts{};
  opts.max_context_tokens = 32U;
  opts.vram_hot_experts_per_layer = 6U;
  std::string err;
  CHECK(backend.init(dims, opts, &err));

  // Run 12 tokens (> dsa_top_k=8) to verify DSA sparse Top-K cap and 0-SSD tier cache conservation
  std::vector<float> logits;
  for (uint32_t pos = 0U; pos < 12U; ++pos) {
    uint32_t max_sel = 0U;
    CHECK(model.forward_token(backend, (pos * 7U + 3U) % dims.vocab_size, pos, logits, &max_sel));
    CHECK(logits.size() == dims.vocab_size);
    const uint32_t expected_sel = std::min<uint32_t>(pos + 1U, dims.dsa_top_k);
    CHECK(max_sel == expected_sel);

    bool any_nonzero = false;
    for (float l : logits) {
      CHECK(std::isfinite(l));
      if (std::fabs(l) > 1.0e-6f) any_nonzero = true;
    }
    CHECK(any_nonzero);
  }

  CHECK(backend.current_seq_len() == 12U);
  for (uint32_t ml = 0U; ml < dims.num_moe_layers; ++ml) {
    const auto* tc = backend.moe_tier_cache(ml);
    CHECK(tc != nullptr);
    CHECK(tc->verify_zero_ssd_conservation());
  }

  const auto st = backend.stats();
  CHECK(st.current_seq_len == 12U);
  CHECK(st.gdp_state_bytes > 0ULL);
  CHECK(st.dsa_kv_allocated_bytes > 0ULL);
  CHECK(st.moe_vram_hits + st.moe_ram_hits ==
         static_cast<uint64_t>(12U) * dims.num_moe_layers * kMoeTopK);
  CHECK(st.moe_vram_hits > 0ULL); // LRU promotion occurred!

  std::printf("[PASS] test_full_72_sublayer_forward_pass (vram_hits=%llu, ram_hits=%llu)\n",
              static_cast<unsigned long long>(st.moe_vram_hits),
              static_cast<unsigned long long>(st.moe_ram_hits));
}

// ============================================================================
// Test 3: MTP Partial Rollback & Prefix Cache Snapshot Exactness (0.0 Diff)
// ============================================================================

void test_mtp_snapshot_rollback_exactness() {
  const auto dims = NemoChonkModelDims::compact_synthetic(/*max_ctx=*/32U, /*routed_experts=*/16U);
  Synthetic72LayerModel model(dims, 0xABCDEF01U);

  NemoChonkBackendOpts opts{};
  opts.max_context_tokens = 32U;
  opts.vram_hot_experts_per_layer = 6U;

  // Reference backend: runs committed prompt [0..3], then real token A at pos=4, then real token B at pos=5
  CpuNemoChonkBackend ref_full_reject;
  CpuNemoChonkBackend ref_partial_accept;
  CpuNemoChonkBackend spec_backend;
  CHECK(ref_full_reject.init(dims, opts));
  CHECK(ref_partial_accept.init(dims, opts));
  CHECK(spec_backend.init(dims, opts));

  const uint32_t prompt[4] = {5U, 19U, 42U, 77U};
  const uint32_t draft_tok4 = 11U;
  const uint32_t draft_tok5_wrong = 99U;
  const uint32_t draft_tok6_wrong = 103U;
  const uint32_t real_tok4_alt = 64U;
  const uint32_t real_tok5_true = 27U;

  std::vector<float> tmp_logits;
  for (uint32_t p = 0U; p < 4U; ++p) {
    CHECK(model.forward_token(ref_full_reject, prompt[p], p, tmp_logits));
    CHECK(model.forward_token(ref_partial_accept, prompt[p], p, tmp_logits));
    CHECK(model.forward_token(spec_backend, prompt[p], p, tmp_logits));
  }

  // Snapshot after prompt (pos=0..3, seq_len=4)
  NemoChonkStateSnapshot snap_prompt{};
  CHECK(spec_backend.snapshot_state(snap_prompt));
  CHECK(snap_prompt.valid);
  CHECK(snap_prompt.seq_len == 4U);

  // Speculative draft token 4 (accepted in partial-accept scenario), snapshot after tok 4
  CHECK(model.forward_token(spec_backend, draft_tok4, 4U, tmp_logits));
  NemoChonkStateSnapshot snap_after_tok4{};
  CHECK(spec_backend.snapshot_state(snap_after_tok4));
  CHECK(snap_after_tok4.seq_len == 5U);

  // Speculative draft tokens 5 and 6 (both will be rejected!)
  CHECK(model.forward_token(spec_backend, draft_tok5_wrong, 5U, tmp_logits));
  CHECK(model.forward_token(spec_backend, draft_tok6_wrong, 6U, tmp_logits));
  CHECK(spec_backend.current_seq_len() == 7U);

  // Scenario A: Partial accept (accept draft_tok4, reject draft_tok5 & draft_tok6)
  CHECK(spec_backend.restore_state(snap_after_tok4));
  CHECK(spec_backend.current_seq_len() == 5U);

  std::vector<float> logits_spec_partial;
  std::vector<float> logits_ref_partial;
  CHECK(model.forward_token(spec_backend, real_tok5_true, 5U, logits_spec_partial));
  CHECK(model.forward_token(ref_partial_accept, draft_tok4, 4U, tmp_logits));
  CHECK(model.forward_token(ref_partial_accept, real_tok5_true, 5U, logits_ref_partial));

  float max_diff_partial = 0.0f;
  for (size_t i = 0U; i < logits_ref_partial.size(); ++i) {
    const float d = std::fabs(logits_spec_partial[i] - logits_ref_partial[i]);
    if (d > max_diff_partial) max_diff_partial = d;
  }
  CHECK(max_diff_partial == 0.0f);
  CHECK(std::memcmp(logits_spec_partial.data(), logits_ref_partial.data(),
                     logits_ref_partial.size() * sizeof(float)) == 0);

  // Scenario B: Full rollback / Prefix cache reuse (restore snap_prompt, branch into real_tok4_alt)
  CHECK(spec_backend.restore_state(snap_prompt));
  CHECK(spec_backend.current_seq_len() == 4U);

  std::vector<float> logits_spec_branch;
  std::vector<float> logits_ref_branch;
  CHECK(model.forward_token(spec_backend, real_tok4_alt, 4U, logits_spec_branch));
  CHECK(model.forward_token(ref_full_reject, real_tok4_alt, 4U, logits_ref_branch));

  float max_diff_branch = 0.0f;
  for (size_t i = 0U; i < logits_ref_branch.size(); ++i) {
    const float d = std::fabs(logits_spec_branch[i] - logits_ref_branch[i]);
    if (d > max_diff_branch) max_diff_branch = d;
  }
  CHECK(max_diff_branch == 0.0f);
  CHECK(std::memcmp(logits_spec_branch.data(), logits_ref_branch.data(),
                     logits_ref_branch.size() * sizeof(float)) == 0);

  std::printf("[PASS] test_mtp_snapshot_rollback_exactness (partial_diff=%.1f, branch_diff=%.1f)\n",
              static_cast<double>(max_diff_partial), static_cast<double>(max_diff_branch));
}

// ============================================================================
// Test 4: Custom Future-Quant Codec Registration & Execution in MoE
// ============================================================================

// Custom future codec: "FutureTernary_1_58b"
// Layout per 16-element block (8 bytes):
//   [0..3]: float32 block scale
//   [4..7]: 16 x 2-bit codes (00 => 0, 01 => +1, 10 => -1, 11 => 0)
inline constexpr uint32_t kTernaryBlockSize = 16U;
inline constexpr uint32_t kTernaryBytesPerBlock = 8U;

uint64_t g_custom_ternary_calls = 0ULL;

float dot_row_future_ternary_1_58b(const uint8_t* weights, const float* act, uint32_t k) {
  ++g_custom_ternary_calls;
  if (!weights || !act || k == 0U) return 0.0f;
  const uint32_t num_blocks = (k + kTernaryBlockSize - 1U) / kTernaryBlockSize;
  double total = 0.0;
  for (uint32_t b = 0U; b < num_blocks; ++b) {
    const uint8_t* blk = weights + static_cast<size_t>(b) * kTernaryBytesPerBlock;
    float scale = 0.0f;
    std::memcpy(&scale, blk, sizeof(scale));
    if (!std::isfinite(scale) || scale == 0.0f) continue;

    uint32_t packed = 0U;
    std::memcpy(&packed, blk + 4U, sizeof(packed));

    const uint32_t base = b * kTernaryBlockSize;
    const uint32_t count = std::min<uint32_t>(kTernaryBlockSize, k - base);
    double block_acc = 0.0;
    for (uint32_t i = 0U; i < count; ++i) {
      const uint32_t code = (packed >> (2U * i)) & 0x03U;
      const float a = std::isfinite(act[base + i]) ? act[base + i] : 0.0f;
      if (code == 1U) {
        block_acc += static_cast<double>(a);
      } else if (code == 2U) {
        block_acc -= static_cast<double>(a);
      }
    }
    total += block_acc * static_cast<double>(scale);
  }
  return std::isfinite(total) ? static_cast<float>(total) : 0.0f;
}

void pack_ternary_matrix(Rng& rng,
                         uint32_t rows,
                         uint32_t cols,
                         float scale,
                         std::vector<uint8_t>& packed_out,
                         std::vector<float>& dense_ref_out) {
  const uint32_t blocks_per_row = (cols + kTernaryBlockSize - 1U) / kTernaryBlockSize;
  const size_t row_stride = static_cast<size_t>(blocks_per_row) * kTernaryBytesPerBlock;
  packed_out.assign(static_cast<size_t>(rows) * row_stride, 0U);
  dense_ref_out.assign(static_cast<size_t>(rows) * cols, 0.0f);

  for (uint32_t r = 0U; r < rows; ++r) {
    for (uint32_t b = 0U; b < blocks_per_row; ++b) {
      uint32_t word = 0U;
      for (uint32_t i = 0U; i < kTernaryBlockSize; ++i) {
        const uint32_t col = b * kTernaryBlockSize + i;
        if (col >= cols) break;
        const uint32_t code = rng.next_u32() % 3U; // 0 => 0, 1 => +1, 2 => -1
        word |= (code << (2U * i));
        const float w_val = (code == 1U) ? scale : ((code == 2U) ? -scale : 0.0f);
        dense_ref_out[static_cast<size_t>(r) * cols + col] = w_val;
      }
      uint8_t* dst = packed_out.data() + static_cast<size_t>(r) * row_stride +
                     static_cast<size_t>(b) * kTernaryBytesPerBlock;
      std::memcpy(dst, &scale, sizeof(scale));
      std::memcpy(dst + 4U, &word, sizeof(word));
    }
  }
}

void test_custom_future_quant_codec() {
  const auto dims = NemoChonkModelDims::compact_synthetic(/*max_ctx=*/16U, /*routed_experts=*/16U);
  CpuNemoChonkBackend backend;
  NemoChonkBackendOpts opts{};
  opts.max_context_tokens = 16U;
  opts.vram_hot_experts_per_layer = 4U;
  CHECK(backend.init(dims, opts));

  // Register custom future codec in BOTH QuantCodecRegistry and ExpertDequantDotRegistry
  CHECK(backend.quant_codec_registry().register_codec(
      {"FutureTernary_1_58b", kTernaryBlockSize, 1580U, 4U, 32U, true, true, true}));
  CHECK(backend.expert_dot_registry().register_kernel(
      "FutureTernary_1_58b", &dot_row_future_ternary_1_58b, kTernaryBlockSize,
      kTernaryBytesPerBlock, &dot_row_future_ternary_1_58b, "custom_ternary"));

  Rng rng{0x99887766U};
  const uint32_t dim = dims.dim;
  const uint32_t num_experts = dims.moe_num_routed_experts;
  const uint32_t latent = dims.moe_expert_latent_dim;
  const uint32_t hid = dims.moe_expert_hidden_dim;

  const auto x_in = make_matrix(rng, dim, 0.5f);
  const auto shortcut = make_matrix(rng, dim, 0.2f);
  const auto w_router = make_matrix(rng, static_cast<size_t>(num_experts) * dim, 0.2f);
  const auto w_latent_down = make_matrix(rng, static_cast<size_t>(latent) * dim, 0.1f);
  const auto w_latent_up = make_matrix(rng, static_cast<size_t>(dim) * latent, 0.1f);
  const auto w_shared_up = make_matrix(rng, static_cast<size_t>(hid) * dim, 0.1f);
  const auto w_shared_down = make_matrix(rng, static_cast<size_t>(dim) * hid, 0.1f);

  std::vector<std::vector<uint8_t>> up_packed(num_experts);
  std::vector<std::vector<uint8_t>> down_packed(num_experts);
  std::vector<std::vector<float>> up_dense(num_experts);
  std::vector<std::vector<float>> down_dense(num_experts);
  std::vector<BottleneckExpertWeights> views(num_experts);

  for (uint32_t e = 0U; e < num_experts; ++e) {
    pack_ternary_matrix(rng, hid, latent, 0.05f, up_packed[e], up_dense[e]);
    pack_ternary_matrix(rng, latent, hid, 0.05f, down_packed[e], down_dense[e]);
    views[e].w_up = up_packed[e].data();
    views[e].w_down = down_packed[e].data();
  }

  MoeStepWeights w{};
  w.w_router = w_router.data();
  w.w_latent_down = w_latent_down.data();
  w.w_latent_up = w_latent_up.data();
  w.hot_expert_codec = "FutureTernary_1_58b";
  w.cold_expert_codec = "FutureTernary_1_58b";
  w.routed_experts = views.data();
  w.num_routed_experts = num_experts;
  w.w_shared_up = w_shared_up.data();
  w.w_shared_down = w_shared_down.data();
  w.shortcut_residual = shortcut.data();
  w.apply_shortcut_moe_pos1 = true;

  g_custom_ternary_calls = 0ULL;
  std::vector<float> y_backend(dim, 0.0f);
  MoeStepDiagnostics diag{};
  CHECK(backend.moe_512_top10_step(0U, x_in.data(), w, y_backend.data(), &diag));
  CHECK(diag.num_picks == kMoeTopK);
  // Each of the 10 experts invokes dot_row (hid + latent) times
  CHECK(g_custom_ternary_calls == static_cast<uint64_t>(kMoeTopK) * (hid + latent));

  // Independent dense FP32 reference check
  std::vector<float> logits(num_experts, 0.0f);
  for (uint32_t e = 0U; e < num_experts; ++e) {
    double acc = 0.0;
    for (uint32_t d = 0U; d < dim; ++d) {
      acc += static_cast<double>(w_router[static_cast<size_t>(e) * dim + d]) * x_in[d];
    }
    logits[e] = static_cast<float>(acc);
  }
  const auto picks = route_512_top10_normalized_sigmoid(logits.data(), nullptr, num_experts);

  std::vector<float> x_lat(latent, 0.0f);
  for (uint32_t i = 0U; i < latent; ++i) {
    double acc = 0.0;
    for (uint32_t d = 0U; d < dim; ++d) {
      acc += static_cast<double>(w_latent_down[static_cast<size_t>(i) * dim + d]) * x_in[d];
    }
    x_lat[i] = static_cast<float>(acc);
  }

  std::vector<float> y_lat(latent, 0.0f);
  for (uint32_t p = 0U; p < kMoeTopK; ++p) {
    const uint16_t eid = picks[p].expert_id;
    std::vector<float> h(hid, 0.0f);
    for (uint32_t j = 0U; j < hid; ++j) {
      double acc = 0.0;
      for (uint32_t i = 0U; i < latent; ++i) {
        acc += static_cast<double>(up_dense[eid][static_cast<size_t>(j) * latent + i]) * x_lat[i];
      }
      h[j] = squared_relu_tanh_clamp16(static_cast<float>(acc));
    }
    for (uint32_t i = 0U; i < latent; ++i) {
      double acc = 0.0;
      for (uint32_t j = 0U; j < hid; ++j) {
        acc += static_cast<double>(down_dense[eid][static_cast<size_t>(i) * hid + j]) * h[j];
      }
      y_lat[i] += picks[p].weight * static_cast<float>(acc);
    }
  }

  std::vector<float> sh_h(hid, 0.0f);
  for (uint32_t j = 0U; j < hid; ++j) {
    double acc = 0.0;
    for (uint32_t d = 0U; d < dim; ++d) {
      acc += static_cast<double>(w_shared_up[static_cast<size_t>(j) * dim + d]) * x_in[d];
    }
    sh_h[j] = squared_relu_tanh_clamp16(static_cast<float>(acc));
  }

  float max_err = 0.0f;
  for (uint32_t d = 0U; d < dim; ++d) {
    double routed = 0.0;
    for (uint32_t i = 0U; i < latent; ++i) {
      routed += static_cast<double>(w_latent_up[static_cast<size_t>(d) * latent + i]) * y_lat[i];
    }
    double shared = 0.0;
    for (uint32_t j = 0U; j < hid; ++j) {
      shared += static_cast<double>(w_shared_down[static_cast<size_t>(d) * hid + j]) * sh_h[j];
    }
    const float ref = static_cast<float>(routed) + static_cast<float>(shared) + shortcut[d];
    const float diff = std::fabs(y_backend[d] - ref);
    if (diff > max_err) max_err = diff;
  }
  CHECK(max_err < 1.0e-5f);
  CHECK(backend.moe_tier_cache(0U)->verify_zero_ssd_conservation());

  std::printf("[PASS] test_custom_future_quant_codec (calls=%llu, max_err=%.2e)\n",
              static_cast<unsigned long long>(g_custom_ternary_calls),
              static_cast<double>(max_err));
}

void test_router_and_intrusive_lru_reference_parity() {
  Rng rng{0xE6213A01U};
  for (uint32_t count : {10U,16U,512U,1025U,65536U}) {
    std::vector<float> logits(count), bias(count), sig(count), score(count);
    std::vector<uint16_t> idx(count);
    for(uint32_t trial=0;trial<(count>4096U?4U:200U);++trial) {
      for(uint32_t i=0;i<count;++i) {
        logits[i]=trial%7U==0U ? 0.0f : rng.uniform(-100.0f,100.0f);
        bias[i]=trial%3U==0U ? 0.0f : rng.uniform(-1.0f,1.0f);
        if(i%113U==0U) logits[i]=std::numeric_limits<float>::quiet_NaN();
        if(i%307U==0U) bias[i]=std::numeric_limits<float>::infinity();
        const float x=std::isfinite(logits[i])?logits[i]:-80.0f;
        sig[i]=x>=0.0f?1.0f/(1.0f+std::exp(-x)):std::exp(x)/(1.0f+std::exp(x));
        score[i]=sig[i]+(std::isfinite(bias[i])?bias[i]:0.0f);
        idx[i]=static_cast<uint16_t>(i);
      }
      const auto cmp=[&](uint16_t a,uint16_t b){return score[a]!=score[b]?score[a]>score[b]:a<b;};
      std::partial_sort(idx.begin(),idx.begin()+kMoeTopK,idx.end(),cmp);
      float sum=0.0f;
      for(uint32_t k=0;k<kMoeTopK;++k) sum+=sig[idx[k]];
      const float inv=sum>1e-12f?kMoeRoutedScale/sum:0.0f;
      const auto got=route_512_top10_normalized_sigmoid(logits.data(),bias.data(),count);
      for(uint32_t k=0;k<kMoeTopK;++k) {
        CHECK(got[k].expert_id==idx[k]);
        CHECK(std::bit_cast<uint32_t>(got[k].weight)==std::bit_cast<uint32_t>(sig[idx[k]]*inv));
      }
    }
  }
  // Exact slow reference for the ordinary LRU tier. Include capacity 0,
  // single resident, full cache, threshold and promotion-disabled cases.
  for(uint32_t cap:{0U,1U,4U,32U,512U}) {
    ZeroSsdExpertTierCache actual(cap);
    std::array<uint64_t,512> last{};
    std::array<uint32_t,512> hits{};
    std::array<bool,512> hot{};
    uint32_t live=0; uint64_t rh=0,vh=0;
    for(uint64_t t=1;t<=12000;++t) {
      const uint16_t id=static_cast<uint16_t>(rng.next_u32()%512U);
      const uint32_t threshold=1U+rng.next_u32()%4U;
      const bool allow=(rng.next_u32()%5U)!=0U;
      last[id]=t; ++hits[id];
      const bool hit=hot[id];
      if(hit) ++vh; else {
        ++rh;
        if(allow&&cap&&hits[id]>=threshold) {
          if(live>=cap) {
            uint16_t victim=0;uint64_t oldest=UINT64_MAX;
            for(uint16_t i=0;i<512U;++i) if(hot[i]&&last[i]<oldest){victim=i;oldest=last[i];}
            hot[victim]=false; --live;
          }
          hot[id]=true;++live;
        }
      }
      CHECK(actual.access(id,threshold,allow)==hit);
      CHECK(actual.hot_count()==live);
      if(t%64U==0U) for(uint16_t i=0;i<512U;++i)
        CHECK((actual.tier_of(i)==ExpertResidencyTier::VramHot)==hot[i]);
    }
    CHECK(actual.ram_hits()==rh&&actual.vram_hits()==vh&&actual.verify_zero_ssd_conservation());
  }
  std::printf("[PASS] test_router_and_intrusive_lru_reference_parity\n");
}

void test_dsa_lazy_capacity_and_causal_overwrite() {
  const auto dims = NemoChonkModelDims::compact_synthetic(1U << 16, 16U);
  Synthetic72LayerModel model(dims, 0xFEEDU);
  NemoChonkBackendOpts opts{};
  opts.max_context_tokens=1U << 16;
  CpuNemoChonkBackend a, b;
  CHECK(a.init(dims,opts));
  CHECK(b.init(dims,opts));
  // No context-sized allocation before even one DSA token is written.
  CHECK(a.stats().dsa_kv_allocated_bytes==0U);
  std::vector<float> x(dims.dim,0.2f),y(dims.dim),ref(dims.dim);
  auto w=model.dsa_layers[0].view();
  const auto full=w;
  w.w_idx_q=nullptr; // selection is all positions until top-k is exceeded
  w.w_q=nullptr; // one selected value has probability 1 at every head
  DsaStepDiagnostics first{};
  CHECK(a.dsa_sparse_mqa_step(0,0,x.data(),w,y.data(),&first));
  CHECK(first.selected_positions==std::vector<uint32_t>{0U});
  CHECK(!a.dsa_sparse_mqa_step(0,1,x.data(),w,y.data())); // now two candidates need Q
  w.w_q=full.w_q;
  CHECK(b.dsa_sparse_mqa_step(0,0,x.data(),full,ref.data()));
  CHECK(std::memcmp(y.data(),ref.data(),y.size()*sizeof(float))==0);
  CHECK(a.stats().dsa_kv_allocated_bytes < 64*1024U);
  const auto before=a.stats().dsa_kv_allocated_bytes;
  CHECK(!a.dsa_sparse_mqa_step(0,9,x.data(),w,y.data())); // actual causal gap
  CHECK(a.stats().dsa_kv_allocated_bytes==before);
  for(uint32_t pos=1;pos<20;++pos) {
    x[0]=float(pos)*0.012f;
    CHECK(a.dsa_sparse_mqa_step(0,pos,x.data(),full,y.data()));
    CHECK(b.dsa_sparse_mqa_step(0,pos,x.data(),full,ref.data()));
    CHECK(std::memcmp(y.data(),ref.data(),y.size()*sizeof(float))==0);
  }
  // Restore to a fresh stack must grow only to the materialized prefix.
  NemoChonkStateSnapshot snap;
  CHECK(a.snapshot_state(snap));
  CpuNemoChonkBackend c;
  CHECK(c.init(dims,opts)&&c.restore_state(snap));
  CHECK(c.stats().dsa_kv_allocated_bytes < 64*1024U);
  x[0]=0.4f;
  DsaStepDiagnostics diag{};
  CHECK(a.dsa_sparse_mqa_step(0,2,x.data(),w,y.data(),&diag));
  CHECK(diag.seq_len==3U && diag.selected_count==3U);
  CHECK(std::all_of(diag.selected_positions.begin(),diag.selected_positions.end(),
    [](uint32_t p){return p<3;}));
  CHECK(a.snapshot_state(snap));
  CHECK(snap.dsa_layer_seq_lens[0]==3U);
  a.reset_state();
  CHECK(a.current_seq_len()==0U);
  CHECK(a.dsa_sparse_mqa_step(0,0,x.data(),w,y.data()));
  CpuNemoChonkBackend fresh;
  CHECK(fresh.init(dims,opts)&&fresh.dsa_sparse_mqa_step(0,0,x.data(),full,ref.data()));
  CHECK(std::memcmp(y.data(),ref.data(),y.size()*sizeof(float))==0);
  // FP32 reference does not allocate an unused quantized cache and
  // reports the actual stored representation.
  opts.fp8_dsa_kv=false;
  CHECK(fresh.init(dims,opts));
  CHECK(fresh.stats().dsa_kv_allocated_bytes==0U);
  CHECK(fresh.dsa_sparse_mqa_step(0,0,x.data(),full,ref.data()));
  CHECK(fresh.stats().dsa_kv_allocated_bytes >=
    uint64_t(dims.dsa_page_size_tokens)*(2*dims.dsa_head_dim+dims.dsa_indexer_head_dim)*sizeof(float));
  CHECK(fresh.stats().dsa_kv_allocated_bytes < 64*1024U);
  for(bool fp8:{false,true}) {
    auto one=dims;one.dsa_top_k=1;opts.fp8_dsa_kv=fp8;
    CpuNemoChonkBackend tiled,serial;CHECK(tiled.init(one,opts)&&serial.init(one,opts));
    auto no_q=full;no_q.w_q=nullptr;
    std::vector<float> xs(6*one.dim),ys(xs.size()),expected(xs.size());
    for(size_t i=0;i<xs.size();++i)xs[i]=float(int(i%39)-19)/16.f;
    CHECK(tiled.dsa_sparse_mqa_batch(0,0,xs,no_q,ys));
    for(uint32_t t=0;t<6;++t) {
      DsaStepDiagnostics di{};
      CHECK(serial.dsa_sparse_mqa_step(0,t,xs.data()+size_t(t)*one.dim,full,expected.data()+size_t(t)*one.dim,&di));
      CHECK(di.selected_count==1&&di.selected_positions.size()==1&&di.selected_positions[0]<=t);
    }
    CHECK(std::memcmp(ys.data(),expected.data(),ys.size()*sizeof(float))==0);
  }
  // A valid tiny FP32 cache row must not vanish merely because its
  // reciprocal scale exceeds FP32 or its ideal scale is subnormal.
  opts.fp8_dsa_kv=true;
  CpuNemoChonkBackend tiny;CHECK(tiny.init(dims,opts));
  std::vector<float> wv(size_t(dims.dsa_head_dim)*dims.dim,0.f);
  wv[0]=1.f;
  auto tiny_w=full;tiny_w.w_v=wv.data();
  std::fill(x.begin(),x.end(),0.f);
  for(float value:{std::ldexp(448.f,-130),std::numeric_limits<float>::denorm_min()}) {
    x[0]=value;
    CHECK(tiny.dsa_sparse_mqa_step(0,0,x.data(),tiny_w,y.data()));
    CHECK(tiny.snapshot_state(snap));
    const float stored=snap.dsa_v_scales[0][0];
    const auto code=snap.dsa_v_fp8[0][0];
    CHECK(stored>0.f && code!=0U);
    CHECK(strata::nemochonk::kFp8E4m3Decode[code]*stored==value);
  }
  std::printf("[PASS] test_dsa_lazy_capacity_and_causal_overwrite\n");
}

void test_fp32_snapshot_branch_and_logical_clear() {
  auto dims=NemoChonkModelDims::compact_synthetic(32U,16U);
  Synthetic72LayerModel model(dims,0xCFEU);
  NemoChonkBackendOpts opts{};
  opts.max_context_tokens=32;
  opts.fp8_dsa_kv=false;
  CpuNemoChonkBackend a,b,c;
  CHECK(a.init(dims,opts)&&b.init(dims,opts)&&c.init(dims,opts));
  std::vector<float> x,y;
  for(uint32_t p=0;p<7;++p) {
    CHECK(model.forward_token(a,p+3,p,x));
    CHECK(model.forward_token(b,p+3,p,y));
  }
  NemoChonkStateSnapshot snap;
  CHECK(a.snapshot_state(snap)&&!snap.fp8_dsa_kv);
  CHECK(snap.dsa_k_fp8.empty()&&snap.dsa_k_f32.size()==dims.num_dsa_layers);
  for(uint32_t p=7;p<12;++p)CHECK(model.forward_token(a,p,p,x));
  CHECK(a.restore_state(snap)&&c.restore_state(snap));
  CHECK(model.forward_token(a,23,7,x)&&model.forward_token(b,23,7,y));
  CHECK(std::memcmp(x.data(),y.data(),x.size()*sizeof(float))==0);
  CHECK(model.forward_token(c,23,7,y));
  CHECK(std::memcmp(x.data(),y.data(),x.size()*sizeof(float))==0);
  auto malformed=snap; malformed.seq_len=8;
  CHECK(!a.restore_state(malformed));
  CHECK(a.current_seq_len()==8);
  opts.fp8_dsa_kv=true;
  CpuNemoChonkBackend fp8;
  CHECK(fp8.init(dims,opts)&&!fp8.restore_state(snap));
  a.reset_state();b.reset_state();
  CHECK(model.forward_token(a,44,0,x)&&model.forward_token(b,44,0,y));
  CHECK(std::memcmp(x.data(),y.data(),x.size()*sizeof(float))==0);
  CHECK(a.snapshot_state(snap)&&snap.seq_len==1);
  for(auto& layer:snap.dsa_k_f32)CHECK(layer.size()==dims.dsa_head_dim);
  CHECK(fp8.snapshot_state(snap)&&snap.dsa_k_f32.empty());
}
void test_small_valid_moe_geometry() {
  auto dims=NemoChonkModelDims::compact_synthetic(16U,4U);
  dims.moe_top_k=2U;
  Synthetic72LayerModel model(dims,0xACEDU);
  CpuNemoChonkBackend backend;
  NemoChonkBackendOpts opts{};
  opts.max_context_tokens=16;
  CHECK(backend.init(dims,opts));
  std::vector<float> x(dims.dim,0.2f),y(dims.dim);
  MoeStepWeights w=model.moe_layers[0].view(nullptr);
  MoeStepDiagnostics diag{};
  CHECK(backend.moe_512_top10_step(0,x.data(),w,y.data(),&diag));
  CHECK(diag.num_picks==2U);
  CHECK(diag.picks[0].expert_id!=diag.picks[1].expert_id);
  CHECK(diag.picks[0].weight>0&&diag.picks[1].weight>0);
  CHECK(std::fabs(diag.picks[0].weight+diag.picks[1].weight-w.routed_scale)<1e-5f);
  std::printf("[PASS] test_small_valid_moe_geometry\n");
}

} // namespace

void test_append_checkpoint_and_finite_dsa_paths() {
  const auto dims=NemoChonkModelDims::compact_synthetic(64,16);
  Synthetic72LayerModel model(dims,0xA18U);
  for(bool fp8:{false,true}) {
    NemoChonkBackendOpts opts{};opts.max_context_tokens=64;opts.fp8_dsa_kv=fp8;
    CpuNemoChonkBackend a,b;
    CHECK(a.init(dims,opts)&&b.init(dims,opts));
    std::vector<float> x,y;
    for(uint32_t pos=0;pos<20;++pos) {
      CHECK(model.forward_token(a,pos+1,pos,x)&&model.forward_token(b,pos+1,pos,y));
      CHECK(std::memcmp(x.data(),y.data(),x.size()*sizeof(float))==0);
    }
    NemoChonkStateSnapshot saved,after;
    CHECK(b.snapshot_state(saved));
    CHECK(a.supports_append_checkpoint()&&a.begin_append_checkpoint());
    CHECK(!a.begin_append_checkpoint()&&!a.release_append_checkpoint_storage());
    const auto empty_mark=a.stats().append_checkpoint_bytes;
    uint64_t full=0;
    auto add=[&](const auto& outer){for(const auto& row:outer)full+=row.size()*sizeof(typename std::decay_t<decltype(row)>::value_type);};
    add(saved.gdp_conv_states);add(saved.gdp_recurrent_states);
    add(saved.dsa_k_fp8);add(saved.dsa_v_fp8);add(saved.dsa_idx_k_fp8);
    add(saved.dsa_k_scales);add(saved.dsa_v_scales);add(saved.dsa_idx_k_scales);
    add(saved.dsa_k_f32);add(saved.dsa_v_f32);add(saved.dsa_idx_k_f32);
    CHECK(empty_mark<a.stats().gdp_state_bytes);
    for(uint32_t pos=20;pos<25;++pos)CHECK(model.forward_token(a,pos+7,pos,x));
    const auto w=model.dsa_layers[0].view();
    std::vector<float> activation(dims.dim,0.25f),out(dims.dim);
    CHECK(!a.dsa_sparse_mqa_step(0,19,activation.data(),w,out.data()));
    // Only post-mark positions can be overwritten; original prefix stays immutable.
    CHECK(a.dsa_sparse_mqa_step(0,22,activation.data(),w,out.data()));
    CHECK(a.rollback_append_checkpoint()&&!a.rollback_append_checkpoint());
    const auto backup=a.stats().append_checkpoint_bytes;
    CHECK(empty_mark<backup&&backup<full&&a.snapshot_state(after));
    CHECK(after.seq_len==saved.seq_len&&after.state_epoch==saved.state_epoch&&
      after.gdp_conv_states==saved.gdp_conv_states&&after.gdp_recurrent_states==saved.gdp_recurrent_states&&
      after.dsa_layer_seq_lens==saved.dsa_layer_seq_lens&&after.dsa_k_fp8==saved.dsa_k_fp8&&
      after.dsa_v_fp8==saved.dsa_v_fp8&&after.dsa_idx_k_fp8==saved.dsa_idx_k_fp8&&
      after.dsa_k_scales==saved.dsa_k_scales&&after.dsa_v_scales==saved.dsa_v_scales&&after.dsa_idx_k_scales==saved.dsa_idx_k_scales&&
      after.dsa_k_f32==saved.dsa_k_f32&&after.dsa_v_f32==saved.dsa_v_f32&&after.dsa_idx_k_f32==saved.dsa_idx_k_f32);
    CHECK(model.forward_token(a,43,20,x)&&model.forward_token(b,43,20,y));
    CHECK(std::memcmp(x.data(),y.data(),x.size()*sizeof(float))==0);
    CHECK(a.begin_append_checkpoint()&&model.forward_token(a,51,21,x)&&a.commit_append_checkpoint());
    CHECK(model.forward_token(b,51,21,y));
    CHECK(std::memcmp(x.data(),y.data(),x.size()*sizeof(float))==0);
    CHECK(a.release_append_checkpoint_storage()&&a.stats().append_checkpoint_bytes==0);
    CHECK(a.begin_append_checkpoint()&&a.restore_state(saved)&&!a.rollback_append_checkpoint());
    CHECK(a.begin_append_checkpoint());a.reset_state();CHECK(!a.rollback_append_checkpoint());
    std::printf("[PASS] append checkpoint %s: %llu backup bytes vs %llu full snapshot bytes\n",
                fp8?"FP8":"FP32",static_cast<unsigned long long>(backup),static_cast<unsigned long long>(full));
  }

  // A malformed external FP32 snapshot may contain non-finite values.
  // The optimized direct row path must retain bytes but sanitize on reads.
  NemoChonkBackendOpts opts{};opts.fp8_dsa_kv=false;opts.max_context_tokens=64;
  CpuNemoChonkBackend a,b;
  CHECK(a.init(dims,opts)&&b.init(dims,opts));
  std::vector<float> x(dims.dim,0.125f),y(dims.dim),z(dims.dim);
  auto w=model.dsa_layers[0].view();
  for(uint32_t pos=0;pos<12;++pos)CHECK(a.dsa_sparse_mqa_step(0,pos,x.data(),w,y.data()));
  NemoChonkStateSnapshot dirty,clean;
  CHECK(a.snapshot_state(dirty));clean=dirty;
  dirty.dsa_k_f32[0][3]=std::numeric_limits<float>::quiet_NaN();
  dirty.dsa_v_f32[0][5]=std::numeric_limits<float>::infinity();
  dirty.dsa_idx_k_f32[0][7]=-std::numeric_limits<float>::infinity();
  clean.dsa_k_f32[0][3]=clean.dsa_v_f32[0][5]=clean.dsa_idx_k_f32[0][7]=0.0f;
  CHECK(a.restore_state(dirty)&&b.restore_state(clean));
  DsaStepDiagnostics da,db;
  CHECK(a.dsa_sparse_mqa_step(0,12,x.data(),w,y.data(),&da));
  CHECK(b.dsa_sparse_mqa_step(0,12,x.data(),w,z.data(),&db));
  CHECK(da.selected_positions==db.selected_positions&&std::memcmp(y.data(),z.data(),y.size()*sizeof(float))==0);
  std::vector<float> zero(dims.dsa_indexer_heads,0.0f);
  zero[1]=-0.0f;zero[2]=std::numeric_limits<float>::quiet_NaN();
  w.idx_head_weights=zero.data();w.w_idx_q=nullptr;
  CHECK(a.dsa_sparse_mqa_step(0,13,x.data(),w,y.data(),&da));
  CHECK(da.selected_count==dims.dsa_top_k);
  for(uint32_t i=0;i<dims.dsa_top_k;++i)CHECK(da.selected_positions[i]==i);
  std::puts("[PASS] restored nonfinite FP32 guard and zero-weight indexer exact ties");
}

void test_wide_residual_alias_and_dense_pairs() {
  auto dims=NemoChonkModelDims::compact_synthetic(16,16);
  CpuNemoChonkBackend b;CHECK(b.init(dims,NemoChonkBackendOpts{}));
  // Independent old-style full output scratch oracle, including coefficients
  // and update aliased into source stream rows at non-column-aligned offsets.
  std::vector<float> storage(3*17),expected(storage.size());
  for(size_t i=0;i<storage.size();++i)storage[i]=float(int(i%11)-5)*0.125f;
  storage[13]=std::numeric_limits<float>::quiet_NaN();
  auto finite=[](float x){return std::isfinite(x)?x:0.0f;};
  for(uint32_t s=0;s<3;++s)for(uint32_t d=0;d<17;++d) {
    double a=double(finite(storage[2+s]))*double(finite(storage[3+d]));
    for(uint32_t k=0;k<3;++k)a+=double(finite(storage[4+s*3+k]))*double(finite(storage[k*17+d]));
    expected[s*17+d]=std::isfinite(a)?float(a):0.0f;
  }
  CHECK(b.wide_residual_mix(storage.data(),3,storage.data()+3,storage.data()+4,storage.data()+2,17));
  CHECK(std::memcmp(storage.data(),expected.data(),storage.size()*sizeof(float))==0);

  Synthetic72LayerModel model(dims,54321);
  auto f=model.dense_layers[0].view();
  f.w_gate=model.dense_layers[0].w_up.data(); // legal distinct logical projection, same weights
  std::vector<float> x(dims.dim),y(dims.dim),ref(dims.dim),h(dims.hidden_dim);
  for(uint32_t i=0;i<dims.dim;++i)x[i]=float(int(i%17)-8)*0.125f;
  x[2]=std::numeric_limits<float>::infinity();
  const auto dot=[&](const float* w,const float* a,uint32_t n){
    double sum=0.0;
    for(uint32_t i=0;i<n;++i)sum+=double(finite(w[i]))*double(finite(a[i]));
    return std::isfinite(sum)?finite(float(sum)):0.0f;
  };
  for(uint32_t j=0;j<dims.hidden_dim;++j){
    const float up=dot(f.w_up+size_t(j)*dims.dim,x.data(),dims.dim);
    const float gate=dot(f.w_gate+size_t(j)*dims.dim,x.data(),dims.dim);
    h[j]=finite(squared_relu_tanh_clamp16(gate)*up);
  }
  for(uint32_t j=0;j<dims.dim;++j)ref[j]=dot(f.w_down+size_t(j)*dims.hidden_dim,h.data(),dims.hidden_dim);
  CHECK(b.dense_ffn_step(x.data(),f,y.data()));
  CHECK(std::memcmp(ref.data(),y.data(),y.size()*sizeof(float))==0);
  std::puts("[PASS] wide residual overlapping inputs and paired dense dot oracle");
}

void test_window_and_sparse_query_layout() {
  auto dims=NemoChonkModelDims::compact_synthetic(64,16);
  dims.dsa_top_k=2;
  dims.dsa_indexer_heads=4;
  Synthetic72LayerModel model(dims,31337);
  for(bool fp8:{true,false}){
    NemoChonkBackendOpts opts{};opts.fp8_dsa_kv=fp8;opts.max_context_tokens=64;
    CpuNemoChonkBackend tile,one;
    CHECK(tile.init(dims,opts)&&one.init(dims,opts));
    auto w=model.dsa_layers[0].view();
    const float sparse[4]={0,0.75f,0,1.0f};w.idx_head_weights=sparse;
    auto gw=model.gdp_layers[0].view();
    uint32_t base=0;
    for(uint32_t n:{2U,9U,1U,7U}){
      std::vector<float> x(size_t(n)*dims.dim),a(x.size()),b(x.size());
      for(size_t j=0;j<x.size();++j)x[j]=float(int((j*5+base)%23)-13)*0.0625f;
      x[0]=std::numeric_limits<float>::quiet_NaN();
      CHECK(tile.gdp_linear_batch(0,x,gw,a));
      for(uint32_t i=0;i<n;++i)
        CHECK(one.gdp_linear_step(0,x.data()+size_t(i)*dims.dim,gw,b.data()+size_t(i)*dims.dim));
      CHECK(!std::memcmp(a.data(),b.data(),a.size()*sizeof(float)));
      CHECK(tile.dsa_sparse_mqa_batch(0,base,x,w,a));
      for(uint32_t i=0;i<n;++i)
        CHECK(one.dsa_sparse_mqa_step(0,base+i,x.data()+size_t(i)*dims.dim,w,b.data()+size_t(i)*dims.dim));
      CHECK(!std::memcmp(a.data(),b.data(),a.size()*sizeof(float)));
      base+=n;
    }
    auto zero=w;
    std::vector<float> z(size_t(dims.dsa_indexer_heads)*dims.dsa_indexer_head_dim*dims.dim);
    zero.w_idx_q=z.data();
    std::vector<float> x(dims.dim,0.5f),a(dims.dim),b(dims.dim);DsaStepDiagnostics diag;
    CHECK(one.dsa_sparse_mqa_step(0,base,x.data(),zero,b.data(),&diag));
    CHECK((diag.selected_positions==std::vector<uint32_t>{0,1}));
    CHECK(tile.begin_append_checkpoint());
    const auto mark=tile.stats().append_checkpoint_bytes;
    CHECK(tile.dsa_sparse_mqa_step(0,base,x.data(),zero,a.data())&&a==b);
    CHECK(tile.stats().append_checkpoint_bytes==mark&&tile.rollback_append_checkpoint());
    CHECK(tile.begin_append_checkpoint()&&tile.gdp_linear_step(0,x.data(),gw,a.data()));
    const auto one_layer=tile.stats().append_checkpoint_bytes;
    CHECK(one_layer>mark&&one_layer-mark<tile.stats().gdp_state_bytes);
    CHECK(tile.gdp_linear_step(0,x.data(),gw,a.data())&&tile.stats().append_checkpoint_bytes==one_layer);
    CHECK(tile.rollback_append_checkpoint()&&tile.gdp_linear_step(0,x.data(),gw,a.data())&&
          one.gdp_linear_step(0,x.data(),gw,b.data())&&a==b);
  }
}

int main() {
  test_window_and_sparse_query_layout();
  test_append_checkpoint_and_finite_dsa_paths();
  test_wide_residual_alias_and_dense_pairs();
  test_dims_and_core_primitives();
  test_full_72_sublayer_forward_pass();
  test_mtp_snapshot_rollback_exactness();
  test_custom_future_quant_codec();
  test_router_and_intrusive_lru_reference_parity();
  test_dsa_lazy_capacity_and_causal_overwrite();
  test_small_valid_moe_geometry();
  test_fp32_snapshot_branch_and_logical_clear();
  std::printf("ALL CPU BACKEND TESTS PASSED\n");
  return (strata::nemochonk::test_util::g_failures == 0) ? 0 : 1;
}
