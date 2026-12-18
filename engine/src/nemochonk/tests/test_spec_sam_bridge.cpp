// C++20 host verification suite for NemoChonk-95B SAM + CurveK + FR-Spec + blk.40 MTP + GDP Replay Bridge:
//   1. Stage 1 SAM hit path: zero blk.40 MTP calls on repeated code/JSON & Japanese repetitions,
//      plus strict <= 800,096 B host RAM budget enforcement under compaction stress.
//   2. Stage 1 miss -> Stage 2 built-in blk.40 MTP fallback with FR-Spec hot-vocab pruning.
//   3. CurveK adaptive draft depth (K in [1..4]) scaling up on high acceptance and down on low
//      acceptance, plus Huber-EMA + PAV isotonic verify LUT monotonicity.
//   4. FR-Spec MALL byte-budget enforcement (<= 56.62 MiB hot lm_head slice <= 64 MiB RX 7800 XT MALL).
//   5. Stage 3 lossless rejection (Delta-KLD = 0.0) + exact in-place GDP recurrent replay on partial
//      draft rejection (0 checkpoint restores, exact n_rep * 3 updates, bit-accurate state/conv match
//      against non-speculative sequential reference).

#include "nemochonk_spec_sam_bridge.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <string>
#include <vector>

namespace {

using strata::nemochonk::BoundedSamAutomaton;
using strata::nemochonk::BuiltinMtpConfig;
using strata::nemochonk::BuiltinMtpDrafter;
using strata::nemochonk::CascadeDraftResult;
using strata::nemochonk::CascadeStage;
using strata::nemochonk::CascadeVerifyOutcome;
using strata::nemochonk::CurveKAdaptiveController;
using strata::nemochonk::CurveKSelection;
using strata::nemochonk::FrSpecConfig;
using strata::nemochonk::FrSpecMallPruner;
using strata::nemochonk::GdpLayerWeights;
using strata::nemochonk::GdpRecurrentReplayLayer;
using strata::nemochonk::GdpReplayConfig;
using strata::nemochonk::MtpGgufTensorTable;
using strata::nemochonk::NemoChonkSpecSamBridge;
using strata::nemochonk::SamplingConfig;
using strata::nemochonk::SpecDecodePhase;
using strata::nemochonk::SpecSamBridgeConfig;
using strata::nemochonk::Xoshiro256PlusPlus;
using strata::nemochonk::kCurveKMaxDepth;
using strata::nemochonk::kCurveKMinDepth;
using strata::nemochonk::kFrSpecDefaultQ4KRowBytes;
using strata::nemochonk::kFrSpecMaxHotSliceBytes;
using strata::nemochonk::kFrSpecNemoChonkQ4KRowBytes;
using strata::nemochonk::kRx7800XtMallBytes;
using strata::nemochonk::kSamHostRamBudgetBytes;

int g_failures = 0;

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "[FAIL] %s\n", msg);
    ++g_failures;
  }
}

float det_val(uint32_t seed) {
  uint32_t x = seed * 747796405U + 2891336453U;
  x = ((x >> ((x >> 28U) + 4U)) ^ x) * 277803737U;
  x = (x >> 22U) ^ x;
  return (static_cast<float>(x & 0xFFFFU) / 32767.5f) - 1.0f;
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
  if (a.size() != b.size()) return 1.0e9f;
  float m = 0.0f;
  for (size_t i = 0U; i < a.size(); ++i) {
    const float d = std::fabs(a[i] - b[i]);
    if (d > m) m = d;
  }
  return m;
}

std::vector<float> make_det_vec(size_t n, float scale, uint32_t seed) {
  std::vector<float> v(n, 0.0f);
  for (size_t i = 0U; i < n; ++i) {
    v[i] = scale * det_val(seed + static_cast<uint32_t>(i) * 2654435761U);
  }
  return v;
}

// Builds a small deterministic combined GGUF table with blk.40.* built-in MTP weights.
BuiltinMtpConfig make_small_mtp_cfg(uint32_t vocab_size = 64U, uint32_t dim = 16U) {
  BuiltinMtpConfig cfg{};
  cfg.il = 40U;
  cfg.dim = dim;
  cfg.vocab_size = vocab_size;
  cfg.n_heads = 4U;
  cfg.n_kv_heads = 2U;
  cfg.head_dim = 4U;
  cfg.dsa_top_k = 16U;
  cfg.n_routed_experts = 4U;
  cfg.moe_top_k = 2U;
  cfg.moe_expert_dim = 8U;
  cfg.moe_shared_dim = 0U;
  cfg.draft_k = 2U;
  cfg.has_builtin_mtp = true;
  return cfg;
}

MtpGgufTensorTable make_small_mtp_gguf(const BuiltinMtpConfig& cfg, uint32_t seed_base = 100U) {
  MtpGgufTensorTable tbl;
  const size_t dim = cfg.dim;
  const size_t vocab = cfg.vocab_size;
  const size_t q_dim = static_cast<size_t>(cfg.n_heads) * cfg.head_dim;
  const size_t kv_dim = static_cast<size_t>(cfg.n_kv_heads) * cfg.head_dim;
  const size_t n_exp = cfg.n_routed_experts;
  const size_t exp_dim = cfg.moe_expert_dim;
  const std::string pfx = "blk." + std::to_string(cfg.il) + ".";

  tbl.insert("token_embd.weight", make_det_vec(vocab * dim, 0.25f, seed_base + 1U));
  tbl.insert("output.weight", make_det_vec(vocab * dim, 0.25f, seed_base + 2U));

  std::vector<float> ones(dim, 1.0f);
  tbl.insert(pfx + "nextn.enorm.weight", ones);
  tbl.insert(pfx + "nextn.hnorm.weight", ones);
  tbl.insert(pfx + "nextn.eh_proj.weight", make_det_vec(dim * 2U * dim, 0.20f, seed_base + 3U));
  tbl.insert(pfx + "nextn.shared_head_norm.weight", ones);

  tbl.insert(pfx + "attn_norm.weight", ones);
  tbl.insert(pfx + "attn_q.weight", make_det_vec(q_dim * dim, 0.20f, seed_base + 4U));
  tbl.insert(pfx + "attn_k.weight", make_det_vec(kv_dim * dim, 0.20f, seed_base + 5U));
  tbl.insert(pfx + "attn_v.weight", make_det_vec(kv_dim * dim, 0.20f, seed_base + 6U));
  tbl.insert(pfx + "attn_output.weight", make_det_vec(dim * q_dim, 0.20f, seed_base + 7U));

  tbl.insert(pfx + "ffn_norm.weight", ones);
  tbl.insert(pfx + "ffn_gate_inp.weight", make_det_vec(n_exp * dim, 0.25f, seed_base + 8U));
  tbl.insert(pfx + "ffn_up_exps.weight", make_det_vec(n_exp * exp_dim * dim, 0.20f, seed_base + 9U));
  tbl.insert(pfx + "ffn_down_exps.weight", make_det_vec(n_exp * dim * exp_dim, 0.20f, seed_base + 10U));
  return tbl;
}

struct OwnedGdpWeights {
  std::vector<float> conv_weight;
  std::vector<float> conv_bias;
  std::vector<float> w_q;
  std::vector<float> w_k;
  std::vector<float> w_v;
  std::vector<float> w_beta;
  std::vector<float> w_decay;
  std::vector<float> dt_bias;
  std::vector<float> a_log;
  std::vector<float> wo_gate;
  std::vector<float> ssm_norm;
  std::vector<float> w_out;

  static OwnedGdpWeights make_deterministic(const GdpReplayConfig& cfg, uint32_t seed) {
    OwnedGdpWeights ow;
    const size_t dim = cfg.dim;
    const size_t n_qk = cfg.num_qk_heads;
    const size_t n_v = cfg.num_v_heads;
    const size_t qk_dim = cfg.qk_dim;
    const size_t v_dim = cfg.v_dim;
    const size_t n_upd = cfg.n_upd;

    ow.conv_weight = make_det_vec(dim * cfg.conv_kernel, 0.30f, seed + 1U);
    ow.conv_bias = make_det_vec(dim, 0.05f, seed + 2U);
    ow.w_q = make_det_vec(n_qk * qk_dim * dim, 0.25f, seed + 3U);
    ow.w_k = make_det_vec(n_upd * n_qk * qk_dim * dim, 0.25f, seed + 4U);
    ow.w_v = make_det_vec(n_upd * n_v * v_dim * dim, 0.25f, seed + 5U);
    ow.w_beta = make_det_vec(n_upd * n_v * dim, 0.35f, seed + 6U);
    ow.w_decay = make_det_vec(n_v * dim, 0.30f, seed + 7U);
    ow.dt_bias = make_det_vec(n_v, 0.20f, seed + 8U);
    ow.a_log = make_det_vec(n_v, 0.40f, seed + 9U);
    ow.wo_gate = make_det_vec(n_v * v_dim * dim, 0.30f, seed + 10U);
    ow.ssm_norm.assign(v_dim, 1.0f);
    ow.w_out = make_det_vec(dim * n_v * v_dim, 0.20f, seed + 11U);
    return ow;
  }

  GdpLayerWeights view() const noexcept {
    GdpLayerWeights w{};
    w.conv_weight = conv_weight.data();
    w.conv_bias = conv_bias.data();
    w.w_q = w_q.data();
    w.w_k = w_k.data();
    w.w_v = w_v.data();
    w.w_beta = w_beta.data();
    w.w_decay = w_decay.data();
    w.dt_bias = dt_bias.data();
    w.a_log = a_log.data();
    w.wo_gate = wo_gate.data();
    w.ssm_norm = ssm_norm.data();
    w.w_out = w_out.data();
    return w;
  }
};

std::vector<float> make_peaked_logits(uint32_t vocab_size, uint32_t peak_tok) {
  std::vector<float> logits(vocab_size, -8.0f);
  logits[peak_tok] = 12.0f;
  return logits;
}

// ============================================================================
// Test 1: SAM Hit Path (Zero blk.40 Calls on Repeated Code/JSON & Japanese)
//         + Strict <= 800,096 B Host RAM Budget Enforcement
// ============================================================================
void test_sam_hit_path_and_ram_budget() {
  const BuiltinMtpConfig mtp_cfg = make_small_mtp_cfg(64U, 16U);
  const MtpGgufTensorTable gguf = make_small_mtp_gguf(mtp_cfg, 100U);
  BuiltinMtpDrafter mtp;
  std::string err;
  check(mtp.load(mtp_cfg, gguf, nullptr, &err), "BuiltinMtpDrafter load should succeed");
  check(mtp.is_active(), "BuiltinMtpDrafter should be active");

  NemoChonkSpecSamBridge bridge;
  // Repeated JSON/tool-call token sequence:
  // Pattern [10, 11, 12, 13] is followed by [14, 15, 16, 17], then [10, 11, 12, 13] repeats.
  const std::vector<uint32_t> json_prompt = {
      1U, 2U, 10U, 11U, 12U, 13U, 14U, 15U, 16U, 17U, 20U, 21U, 10U, 11U, 12U, 13U};
  bridge.ingest_prompt(json_prompt);

  const std::vector<float> trunk_hidden = make_det_vec(mtp_cfg.dim, 0.5f, 777U);
  SamplingConfig greedy{};
  greedy.temperature = 0.0f;
  Xoshiro256PlusPlus rng(42ULL);

  const CascadeDraftResult draft = bridge.draft_step(
      13U, trunk_hidden, 0U, 1024U, SpecDecodePhase::JsonTool, mtp, greedy, rng);

  check(draft.ok, "SAM hit draft_step should succeed");
  check(draft.stage == CascadeStage::SamSuffix, "Stage should be SamSuffix on repeated JSON");
  check(draft.bypassed_mtp, "SAM hit must bypass blk.40 MTP");
  check(draft.sam_match_len >= 4U, "SAM match_len should be >= 4 for JSON_TOOL");
  check(draft.drafted_k == 4U, "JsonTool phase should draft K=4 tokens from SAM");
  check(draft.draft_tokens == std::vector<uint32_t>({14U, 15U, 16U, 17U}),
        "SAM should propose exact continuation [14, 15, 16, 17]");
  check(bridge.stats().mtp_forward_calls == 0ULL,
        "SAM hit path must invoke ZERO blk.40 MTP forward calls");
  check(bridge.stats().sam_hits == 1ULL, "sam_hits should be 1");
  check(mtp.kv_length() == 0U, "blk.40 MTP KV cache must remain untouched on SAM hit");

  // Japanese repetition test (ja_min_match = 3)
  bridge.reset();
  const std::vector<uint32_t> ja_prompt = {30U, 31U, 32U, 33U, 34U, 35U, 30U, 31U, 32U};
  bridge.ingest_prompt(ja_prompt);
  const CascadeDraftResult ja_draft = bridge.draft_step(
      32U, trunk_hidden, 0U, 512U, SpecDecodePhase::JaAnswer, mtp, greedy, rng);
  check(ja_draft.ok && ja_draft.stage == CascadeStage::SamSuffix && ja_draft.bypassed_mtp,
        "Japanese 3-token suffix match should trigger Stage 1 SAM hit");
  check(ja_draft.sam_match_len >= 3U, "Japanese SAM match_len should be >= 3");
  check(!ja_draft.draft_tokens.empty() && ja_draft.draft_tokens[0] == 33U,
        "Japanese SAM hit should predict next token 33");
  check(bridge.stats().mtp_forward_calls == 0ULL,
        "Japanese SAM hit must invoke ZERO blk.40 MTP forward calls");

  // Strict <= 800,096 B host RAM budget stress test (20,000 tokens ingested)
  BoundedSamAutomaton sam(kSamHostRamBudgetBytes);
  check(sam.ram_budget_bytes() == kSamHostRamBudgetBytes,
        "SAM budget must match 800,096 B contract");
  for (uint32_t i = 0U; i < 20000U; ++i) {
    const uint32_t tok = (i * 131U + (i / 37U) * 17U) % 4096U;
    sam.extend(tok);
    if (!sam.within_ram_budget()) {
      check(false, "SAM exceeded 800,096 B host RAM budget during ingestion");
      break;
    }
  }
  check(sam.memory_bytes() <= kSamHostRamBudgetBytes,
        "Final SAM memory_bytes must remain <= 800,096 B");
  check(sam.compact_count() > 0ULL,
        "Sliding compaction should engage to hold RAM <= 800,096 B over 20K tokens");
}

// ============================================================================
// Test 2: SAM Miss -> Built-in blk.40 MTP Fallback with FR-Spec Pruning
// ============================================================================
void test_sam_miss_to_builtin_mtp_fallback() {
  const BuiltinMtpConfig mtp_cfg = make_small_mtp_cfg(64U, 16U);
  const MtpGgufTensorTable gguf = make_small_mtp_gguf(mtp_cfg, 200U);
  BuiltinMtpDrafter mtp;
  check(mtp.load(mtp_cfg, gguf), "Load built-in MTP drafter for fallback test");

  NemoChonkSpecSamBridge bridge;
  FrSpecConfig fr_cfg{};
  fr_cfg.vocab_size = mtp_cfg.vocab_size;
  fr_cfg.bytes_per_row = kFrSpecNemoChonkQ4KRowBytes;
  fr_cfg.mall_budget_bytes = kRx7800XtMallBytes;
  fr_cfg.hot_slice_limit_bytes = kFrSpecMaxHotSliceBytes;
  check(bridge.configure_fr_spec(fr_cfg), "Configure FR-Spec pruner");

  // Restrict hot vocab to even token IDs [0, 2, 4, ..., 30] (16 tokens)
  std::vector<uint32_t> hot_ids;
  for (uint32_t id = 0U; id < 32U; id += 2U) hot_ids.push_back(id);
  check(bridge.fr_spec().set_hot_vocab_strict(hot_ids), "Set strict hot vocab");
  check(bridge.fr_spec().fits_mall_budget(), "Hot vocab must fit RX 7800 XT MALL");

  // Prompt with strictly unique tokens -> guaranteed SAM miss
  const std::vector<uint32_t> unique_prompt = {1U, 3U, 5U, 7U, 9U, 11U, 13U, 15U};
  bridge.ingest_prompt(unique_prompt);

  const std::vector<float> trunk_hidden = make_det_vec(mtp_cfg.dim, 0.4f, 888U);
  SamplingConfig sampling{};
  sampling.temperature = 0.0f; // deterministic greedy
  Xoshiro256PlusPlus rng(1234ULL);

  const CascadeDraftResult draft = bridge.draft_step(
      15U, trunk_hidden, 0U, 2048U, SpecDecodePhase::CodeAnswer, mtp, sampling, rng);

  check(draft.ok, "Fallback MTP draft_step should succeed");
  check(draft.stage == CascadeStage::BuiltinMtpFrSpec,
        "SAM miss must fall through to BuiltinMtpFrSpec");
  check(!draft.bypassed_mtp, "bypassed_mtp must be false on Stage 2");
  check(draft.fr_spec_applied, "FR-Spec pruning must be applied on Stage 2");
  check(draft.drafted_k >= kCurveKMinDepth && draft.drafted_k <= kCurveKMaxDepth,
        "MTP fallback drafted_k must be in [1..4]");
  check(bridge.stats().sam_misses == 1ULL, "sam_misses should be 1");
  check(bridge.stats().mtp_forward_calls == draft.drafted_k,
        "blk.40 MTP forward calls must equal drafted_k");
  check(draft.draft_logits.size() == draft.drafted_k,
        "draft_logits must have one pruned row per drafted token");

  for (uint32_t i = 0U; i < draft.drafted_k; ++i) {
    const uint32_t tok = draft.draft_tokens[i];
    check(bridge.fr_spec().is_hot(tok), "Every FR-Spec pruned MTP draft token must be in hot vocab");
    // Verify cold token logits were masked to -inf
    check(std::isinf(draft.draft_logits[i][1U]) && draft.draft_logits[i][1U] < 0.0f,
          "Cold token logit must be masked to -inf");
  }
}

// ============================================================================
// Test 3: CurveK Adaptive Depth Adjustment (High vs Low Acceptance, K in [1..4])
// ============================================================================
void test_curvek_adaptive_depth() {
  CurveKAdaptiveController ck;

  // Start in JaThink (prior has low p3/p4, so initial k* < 4)
  const CurveKSelection init_sel = ck.select_optimal_k(SpecDecodePhase::JaThink, 2048U);
  check(init_sel.k_opt >= kCurveKMinDepth && init_sel.k_opt <= kCurveKMaxDepth,
        "Initial CurveK k_opt must be in [1..4]");
  check(init_sel.k_opt <= 2U, "JaThink initial prior should choose conservative K <= 2");

  // Feed sustained 100% acceptance -> CurveK should ramp up to K = 4
  for (int step = 0; step < 32; ++step) {
    const uint32_t k = ck.select_optimal_k(SpecDecodePhase::JaThink, 2048U).k_opt;
    ck.update_acceptance(SpecDecodePhase::JaThink, k, k);
  }
  const CurveKSelection high_sel = ck.select_optimal_k(SpecDecodePhase::JaThink, 2048U);
  check(high_sel.k_opt == 4U, "Sustained high acceptance must ramp CurveK depth up to K=4");

  // Feed sustained 0% acceptance -> CurveK must drop all the way down to K = 1
  for (int step = 0; step < 32; ++step) {
    const uint32_t k = ck.select_optimal_k(SpecDecodePhase::JaThink, 2048U).k_opt;
    ck.update_acceptance(SpecDecodePhase::JaThink, k, 0U);
  }
  const CurveKSelection low_sel = ck.select_optimal_k(SpecDecodePhase::JaThink, 2048U);
  check(low_sel.k_opt == 1U, "Sustained low acceptance must drop CurveK depth down to K=1");

  // Verify PAV isotonic monotonicity after a noisy latency inversion
  ck.update_verify_lut(0U, 2U, 9.0); // artificially inflate T=2
  ck.update_verify_lut(0U, 3U, 4.0); // artificially deflate T=3
  const auto& row = ck.verify_lut_row(0U);
  check(row[0] == 0.0, "T=0 sentinel must remain 0.0");
  for (uint32_t t = 1U; t + 1U < row.size(); ++t) {
    check(row[t] <= row[t + 1U] + 1.0e-12,
          "CurveK verify_lut_ms must stay monotonically non-decreasing after PAV");
  }
}

// ============================================================================
// Test 4: FR-Spec MALL Byte-Budget Enforcement (<= 56.62 MiB <= 64 MiB)
// ============================================================================
void test_fr_spec_mall_budget_enforcement() {
  FrSpecMallPruner pruner;
  std::string err;

  // Reject mall_budget > 64 MiB
  FrSpecConfig bad_mall{};
  bad_mall.vocab_size = 262144U;
  bad_mall.mall_budget_bytes = kRx7800XtMallBytes + 4096ULL;
  check(!pruner.configure(bad_mall, &err), "Must reject mall_budget_bytes > 64 MiB");

  // Reject hot_slice_limit > 56.62 MiB
  FrSpecConfig bad_slice{};
  bad_slice.vocab_size = 262144U;
  bad_slice.mall_budget_bytes = kRx7800XtMallBytes;
  bad_slice.hot_slice_limit_bytes = kFrSpecMaxHotSliceBytes + 1024ULL;
  check(!pruner.configure(bad_slice, &err), "Must reject hot_slice_limit_bytes > 56.62 MiB");

  // Valid RX 7800 XT NemoChonk config (dim=3072 Q4_K -> 1728 B/row)
  FrSpecConfig nc_cfg{};
  nc_cfg.vocab_size = 262144U;
  nc_cfg.bytes_per_row = kFrSpecNemoChonkQ4KRowBytes;
  nc_cfg.mall_budget_bytes = kRx7800XtMallBytes;
  nc_cfg.hot_slice_limit_bytes = kFrSpecMaxHotSliceBytes;
  check(pruner.configure(nc_cfg, &err), "Valid NemoChonk FR-Spec config should succeed");

  const uint32_t max_hot = pruner.max_hot_vocab_size();
  check(static_cast<uint64_t>(max_hot) * kFrSpecNemoChonkQ4KRowBytes <= kFrSpecMaxHotSliceBytes,
        "max_hot_vocab_size * bytes_per_row must be <= 56.62 MiB");
  check(static_cast<uint64_t>(max_hot) * kFrSpecNemoChonkQ4KRowBytes <= kRx7800XtMallBytes,
        "max_hot_vocab_size * bytes_per_row must be <= 64 MiB MALL");

  // Strict rejection of oversized hot vocab list (max_hot + 1 tokens)
  std::vector<uint32_t> oversized(static_cast<size_t>(max_hot) + 1U);
  std::iota(oversized.begin(), oversized.end(), 0U);
  check(!pruner.set_hot_vocab_strict(oversized, &err),
        "set_hot_vocab_strict must reject hot vocab exceeding 56.62 MiB / 64 MiB MALL");

  // Histogram builder auto-caps to MALL budget while keeping mandatory IDs
  std::vector<uint32_t> hist(262144U, 1U);
  hist[100000U] = 99999U;
  hist[200000U] = 88888U;
  const std::vector<uint32_t> mandatory = {0U, 1U, 2U, 3U};
  check(pruner.build_from_histogram(hist, 65536U, mandatory, &err),
        "build_from_histogram should clamp oversized request to MALL budget");
  check(pruner.hot_vocab_size() == max_hot,
        "build_from_histogram must cap hot_vocab_size at max_hot_vocab_size()");
  check(pruner.fits_mall_budget(), "Built FR-Spec hot slice must fit MALL budget");
  check(pruner.hot_slice_bytes() <= kFrSpecMaxHotSliceBytes,
        "Built hot slice bytes must be <= 56.62 MiB");
  check(pruner.hot_slice_bytes() <= kRx7800XtMallBytes,
        "Built hot slice bytes must be <= 64 MiB");
  check(pruner.is_hot(0U) && pruner.is_hot(3U) && pruner.is_hot(100000U) && pruner.is_hot(200000U),
        "Mandatory and top-frequency IDs must be present in hot vocab");

  // Also verify 1208 B/row Q4_K draft head budget (48K-class)
  FrSpecConfig q4k_cfg{};
  q4k_cfg.vocab_size = 248320U;
  q4k_cfg.bytes_per_row = kFrSpecDefaultQ4KRowBytes;
  check(pruner.configure(q4k_cfg), "Configure 1208 B/row FR-Spec pruner");
  check(static_cast<uint64_t>(pruner.max_hot_vocab_size()) * kFrSpecDefaultQ4KRowBytes <=
            kFrSpecMaxHotSliceBytes,
        "1208 B/row max hot slice must be <= 56.62 MiB");
}

// ============================================================================
// Test 5: Exact GDP Replay Integration on Partial Draft Rejection (SAM + MTP)
//         + Lossless Verification (Delta-KLD = 0.0)
// ============================================================================
void test_gdp_replay_on_partial_rejection() {
  constexpr uint32_t kTestVocab = 64U;
  constexpr uint32_t kTestDim = 16U;

  // Setup built-in MTP drafter
  const BuiltinMtpConfig mtp_cfg = make_small_mtp_cfg(kTestVocab, kTestDim);
  const MtpGgufTensorTable gguf = make_small_mtp_gguf(mtp_cfg, 300U);
  BuiltinMtpDrafter mtp;
  check(mtp.load(mtp_cfg, gguf), "Load MTP drafter for GDP replay test");

  // Setup two identical GDP layers: speculative vs sequential ground-truth reference
  GdpReplayConfig gdp_cfg{};
  gdp_cfg.dim = kTestDim;
  gdp_cfg.num_qk_heads = 2U;
  gdp_cfg.num_v_heads = 2U;
  gdp_cfg.qk_dim = 8U;
  gdp_cfg.v_dim = 8U;
  gdp_cfg.conv_kernel = 4U;
  gdp_cfg.n_upd = 3U;
  gdp_cfg.n_rs_seq = 4U; // max_pending_tokens = 5 (supports K <= 4 + anchor)

  const OwnedGdpWeights gdp_ow = OwnedGdpWeights::make_deterministic(gdp_cfg, 555U);
  const GdpLayerWeights gdp_w = gdp_ow.view();

  GdpRecurrentReplayLayer spec_gdp(gdp_cfg);
  GdpRecurrentReplayLayer ref_gdp(gdp_cfg);
  check(spec_gdp.is_valid() && ref_gdp.is_valid(), "GDP layers must be valid");

  // Deterministic embedding table mapping token ID -> hidden vector of size kTestDim
  auto tok_embed = [&](uint32_t tok) -> std::vector<float> {
    return make_det_vec(kTestDim, 0.55f, 9000U + tok * 37U);
  };

  // Warm up both GDP layers with 3 identical prefix tokens
  std::vector<float> y_tmp(kTestDim, 0.0f);
  const std::vector<uint32_t> warmup_toks = {10U, 11U, 12U};
  for (uint32_t tok : warmup_toks) {
    const auto x = tok_embed(tok);
    check(spec_gdp.step_sequential(x.data(), gdp_w, y_tmp.data()), "spec_gdp warmup step");
    check(ref_gdp.step_sequential(x.data(), gdp_w, y_tmp.data()), "ref_gdp warmup step");
  }

  // --- Subtest 5A: Stage 1 SAM draft (K=4), partial rejection at index 2 (accept 2 of 4) ---
  NemoChonkSpecSamBridge bridge;
  const std::vector<uint32_t> repeated_code = {
      10U, 11U, 12U, 13U, 14U, 15U, 16U, 17U, 20U, 10U, 11U, 12U, 13U};
  bridge.ingest_prompt(repeated_code);

  SamplingConfig greedy{};
  greedy.temperature = 0.0f;
  Xoshiro256PlusPlus rng(2026ULL);

  const auto anchor_h = tok_embed(13U);
  const CascadeDraftResult sam_draft = bridge.draft_step(
      13U, anchor_h, 0U, 1024U, SpecDecodePhase::JsonTool, mtp, greedy, rng);
  check(sam_draft.ok && sam_draft.stage == CascadeStage::SamSuffix && sam_draft.drafted_k == 4U,
        "Subtest 5A must produce 4-token SAM draft [14, 15, 16, 17]");

  // Run speculative GDP forward pass for the 4 drafted tokens
  std::vector<float> x_batch(static_cast<size_t>(sam_draft.drafted_k) * kTestDim, 0.0f);
  for (uint32_t i = 0U; i < sam_draft.drafted_k; ++i) {
    const auto emb = tok_embed(sam_draft.draft_tokens[i]);
    std::copy(emb.begin(), emb.end(), x_batch.begin() + static_cast<std::ptrdiff_t>(i * kTestDim));
  }
  std::vector<float> y_batch(x_batch.size(), 0.0f);
  check(spec_gdp.step_speculative(x_batch.data(), sam_draft.drafted_k, gdp_w, y_batch.data()),
        "spec_gdp.step_speculative should succeed for SAM 4-token draft");

  // Target agrees with draft[0]=14, draft[1]=15, rejects draft[2]=16 (wants 25), bonus unused
  const std::vector<std::vector<float>> target_logits_sam = {
      make_peaked_logits(kTestVocab, 14U),
      make_peaked_logits(kTestVocab, 15U),
      make_peaked_logits(kTestVocab, 25U), // rejects 16 -> correction token 25
      make_peaked_logits(kTestVocab, 26U),
      make_peaked_logits(kTestVocab, 27U),
  };

  const CascadeVerifyOutcome sam_out = bridge.verify_and_replay(
      sam_draft, 0U, SpecDecodePhase::JsonTool, 1024U, target_logits_sam, greedy, rng,
      &mtp, &spec_gdp, /*gdp_includes_anchor_token=*/false, /*measured_verify_ms=*/6.2);

  check(sam_out.ok, "Stage 3 SAM verify_and_replay must succeed");
  check(sam_out.verify.num_accepted == 2U, "SAM partial rejection must accept exactly 2 of 4");
  check(sam_out.verify.first_rejected_index == 2, "First rejected index must be 2");
  check(sam_out.verify.emitted_tokens == std::vector<uint32_t>({14U, 15U, 25U}),
        "Emitted tokens must be [14, 15, 25]");
  check(sam_out.gdp_replayed_tokens == 2U, "GDP must replay exactly 2 accepted tokens");
  check(sam_out.gdp_replayed_updates == 6ULL, "GDP must replay exactly 2 * 3 = 6 updates");
  check(sam_out.gdp_checkpoint_restores == 0ULL && spec_gdp.checkpoint_restores() == 0ULL,
        "GDP replay must perform ZERO checkpoint restores");
  check(spec_gdp.pending_tokens() == 0U, "GDP pending_tokens must be cleared after replay");

  // Advance sequential reference GDP by the exact 2 accepted tokens [14, 15]
  for (uint32_t accepted_tok : {14U, 15U}) {
    const auto x = tok_embed(accepted_tok);
    check(ref_gdp.step_sequential(x.data(), gdp_w, y_tmp.data()), "ref_gdp accepted step");
  }
  check(max_abs_diff(spec_gdp.state(), ref_gdp.state()) < 5.0e-6f,
        "GDP state after SAM partial rejection must match sequential reference (< 5e-6)");
  check(max_abs_diff(spec_gdp.conv_window(), ref_gdp.conv_window()) < 5.0e-6f,
        "GDP conv_window after SAM partial rejection must match sequential reference (< 5e-6)");

  // --- Subtest 5B: Stage 2 MTP draft (SAM miss), partial rejection at index 1 (accept 1 of K) ---
  // Feed correction token 25 into both GDP layers so they remain synchronized
  {
    const auto x25 = tok_embed(25U);
    check(spec_gdp.step_sequential(x25.data(), gdp_w, y_tmp.data()), "spec_gdp correction token");
    check(ref_gdp.step_sequential(x25.data(), gdp_w, y_tmp.data()), "ref_gdp correction token");
  }

  // Unique token sequence -> guaranteed SAM miss -> Stage 2 blk.40 MTP
  bridge.observe_committed_tokens(std::vector<uint32_t>({40U, 41U, 42U, 43U}));
  const CascadeDraftResult mtp_draft = bridge.draft_step(
      43U, tok_embed(43U), 0U, 1024U, SpecDecodePhase::CodeAnswer, mtp, greedy, rng);
  check(mtp_draft.ok && mtp_draft.stage == CascadeStage::BuiltinMtpFrSpec && mtp_draft.drafted_k >= 2U,
        "Subtest 5B must fall through to Stage 2 BuiltinMtpFrSpec with K >= 2");

  std::vector<float> x_mtp(static_cast<size_t>(mtp_draft.drafted_k) * kTestDim, 0.0f);
  for (uint32_t i = 0U; i < mtp_draft.drafted_k; ++i) {
    const auto emb = tok_embed(mtp_draft.draft_tokens[i]);
    std::copy(emb.begin(), emb.end(), x_mtp.begin() + static_cast<std::ptrdiff_t>(i * kTestDim));
  }
  std::vector<float> y_mtp(x_mtp.size(), 0.0f);
  check(spec_gdp.step_speculative(x_mtp.data(), mtp_draft.drafted_k, gdp_w, y_mtp.data()),
        "spec_gdp.step_speculative for MTP draft");

  // Target accepts draft[0], rejects draft[1] with a distinct correction token
  const uint32_t corr_tok = (mtp_draft.draft_tokens[1] + 1U) % kTestVocab;
  std::vector<std::vector<float>> target_logits_mtp(mtp_draft.drafted_k + 1U);
  target_logits_mtp[0] = make_peaked_logits(kTestVocab, mtp_draft.draft_tokens[0]);
  for (uint32_t i = 1U; i <= mtp_draft.drafted_k; ++i) {
    target_logits_mtp[i] = make_peaked_logits(kTestVocab, corr_tok);
  }

  const CascadeVerifyOutcome mtp_out = bridge.verify_and_replay(
      mtp_draft, 0U, SpecDecodePhase::CodeAnswer, 1024U, target_logits_mtp, greedy, rng,
      &mtp, &spec_gdp, /*gdp_includes_anchor_token=*/false, /*measured_verify_ms=*/6.5);

  check(mtp_out.ok, "Stage 3 MTP verify_and_replay must succeed");
  check(mtp_out.verify.num_accepted == 1U, "MTP partial rejection must accept exactly 1 token");
  check(mtp_out.committed_mtp_kv_len == 1U && mtp.kv_length() == 1U,
        "blk.40 MTP KV cache must roll back to base_pos + 1");
  check(mtp_out.gdp_replayed_tokens == 1U && mtp_out.gdp_replayed_updates == 3ULL,
        "GDP must replay exactly 1 token (3 updates) on MTP partial rejection");
  check(spec_gdp.checkpoint_restores() == 0ULL,
        "GDP checkpoint_restores must remain 0 after MTP partial rejection");

  // Advance reference GDP by the single accepted token and verify post-rollback output equality
  const auto x_acc = tok_embed(mtp_draft.draft_tokens[0]);
  check(ref_gdp.step_sequential(x_acc.data(), gdp_w, y_tmp.data()), "ref_gdp MTP accepted token");
  check(max_abs_diff(spec_gdp.state(), ref_gdp.state()) < 5.0e-6f,
        "GDP state after MTP partial rejection must match sequential reference (< 5e-6)");

  // Run one more sequential token on both to verify identical future outputs
  std::vector<float> y_spec_next(kTestDim, 0.0f);
  std::vector<float> y_ref_next(kTestDim, 0.0f);
  const auto x_next = tok_embed(corr_tok);
  check(spec_gdp.step_sequential(x_next.data(), gdp_w, y_spec_next.data()), "spec_gdp next step");
  check(ref_gdp.step_sequential(x_next.data(), gdp_w, y_ref_next.data()), "ref_gdp next step");
  check(max_abs_diff(y_spec_next, y_ref_next) < 5.0e-6f,
        "Post-rollback GDP output must match non-speculative sequential output (< 5e-6)");

  // --- Subtest 5C: Stochastic SAM rejection preserves exact target distribution (Delta-KLD = 0.0) ---
  // Target logits over 4 tokens: p = softmax([1.2, 0.4, -0.3, -1.0]); SAM always drafts token 0.
  const std::vector<float> sto_target = {1.2f, 0.4f, -0.3f, -1.0f};
  SamplingConfig sto_cfg{};
  sto_cfg.temperature = 1.0f;
  sto_cfg.top_p = 1.0f;
  sto_cfg.min_p = 0.0f;
  std::vector<float> expected_p;
  check(strata::nemochonk::compute_filtered_probs(sto_target, sto_cfg, expected_p),
        "compute expected target probs");

  CascadeDraftResult sto_sam_draft{};
  sto_sam_draft.ok = true;
  sto_sam_draft.stage = CascadeStage::SamSuffix;
  sto_sam_draft.bypassed_mtp = true;
  sto_sam_draft.requested_k = 1U;
  sto_sam_draft.drafted_k = 1U;
  sto_sam_draft.draft_tokens = {0U};

  const std::vector<std::vector<float>> sto_logits = {sto_target, sto_target};
  constexpr uint32_t kTrials = 20000U;
  std::array<uint32_t, 4U> counts = {0U, 0U, 0U, 0U};
  Xoshiro256PlusPlus sto_rng(987654321ULL);
  NemoChonkSpecSamBridge sto_bridge;

  for (uint32_t t = 0U; t < kTrials; ++t) {
    const CascadeVerifyOutcome vo = sto_bridge.verify_and_replay(
        sto_sam_draft, 0U, SpecDecodePhase::CodeAnswer, 512U, sto_logits, sto_cfg, sto_rng);
    if (!vo.ok || vo.verify.emitted_tokens.empty()) {
      check(false, "Stochastic SAM verification failed");
      break;
    }
    ++counts[vo.verify.emitted_tokens[0]];
  }

  double kl_div = 0.0;
  for (size_t v = 0U; v < 4U; ++v) {
    const double emp = static_cast<double>(counts[v]) / static_cast<double>(kTrials);
    const double ref = static_cast<double>(expected_p[v]);
    if (emp > 0.0 && ref > 0.0) {
      kl_div += emp * std::log(emp / ref);
    }
  }
  check(kl_div < 0.002, "Stochastic SAM rejection must preserve exact target distribution (Delta-KLD ~ 0)");
}

} // namespace

int main() {
  test_sam_hit_path_and_ram_budget();
  test_sam_miss_to_builtin_mtp_fallback();
  test_curvek_adaptive_depth();
  test_fr_spec_mall_budget_enforcement();
  test_gdp_replay_on_partial_rejection();

  if (g_failures == 0) {
    std::printf("[PASS] test_spec_sam_bridge: all 5 test suites passed.\n");
    return 0;
  }
  std::fprintf(stderr, "[FAIL] test_spec_sam_bridge: %d failure(s).\n", g_failures);
  return 1;
}
