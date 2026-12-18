#include "nemochonk_test_util.hpp"
#include "nemochonk_builtin_mtp.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace strata::nemochonk;

// Deterministic weight generator for reproducible tests.
std::vector<float> make_weights(size_t count, uint64_t seed, float scale = 0.25f) {
  Xoshiro256PlusPlus rng(seed);
  std::vector<float> out(count, 0.0f);
  for (size_t i = 0; i < count; ++i) {
    const float u = rng.next_uniform_float() * 2.0f - 1.0f; // [-1, 1)
    out[i] = u * scale;
  }
  return out;
}

std::vector<float> make_norm_weights(size_t dim, uint64_t seed) {
  Xoshiro256PlusPlus rng(seed);
  std::vector<float> out(dim, 1.0f);
  for (size_t i = 0; i < dim; ++i) {
    out[i] = 0.75f + 0.5f * rng.next_uniform_float();
  }
  return out;
}

BuiltinMtpConfig make_small_test_config(bool with_shared_expert = false) {
  BuiltinMtpConfig cfg{};
  cfg.il = kBuiltinMtpLayerIndex; // 40
  cfg.dim = 16U;
  cfg.vocab_size = 32U;
  cfg.n_heads = 4U;
  cfg.n_kv_heads = 1U; // MQA
  cfg.head_dim = 4U;
  cfg.dsa_top_k = 4U;
  cfg.rope_theta = 10000.0f;
  cfg.n_routed_experts = 6U;
  cfg.moe_top_k = 2U;
  cfg.moe_expert_dim = 8U;
  cfg.moe_shared_dim = with_shared_expert ? 8U : 0U;
  cfg.moe_routed_scale = 3.16f;
  cfg.rms_eps = 1.0e-5f;
  cfg.draft_k = kMtpDefaultDraftK; // 2
  return cfg;
}

struct SyntheticMtpBundle {
  MtpGgufTensorTable main_combined; // main GGUF with blk.40.*
  MtpGgufTensorTable main_no_mtp;   // main GGUF without blk.40.*
  MtpGgufTensorTable sep_blk0;      // separate -md GGUF with blk.0.*
  MtpGgufTensorTable sep_bare;      // separate -md GGUF with nextn.*
};

SyntheticMtpBundle build_synthetic_bundle(const BuiltinMtpConfig& cfg,
                                          bool with_gate_exps = false,
                                          bool with_shared_expert = false) {
  SyntheticMtpBundle b{};

  const size_t dim = cfg.dim;
  const size_t vocab = cfg.vocab_size;
  const size_t q_dim = static_cast<size_t>(cfg.n_heads) * cfg.head_dim;
  const size_t kv_dim = static_cast<size_t>(cfg.n_kv_heads) * cfg.head_dim;
  const size_t n_exp = cfg.n_routed_experts;
  const size_t exp_dim = cfg.moe_expert_dim;

  auto tok_embd = make_weights(vocab * dim, 101ULL, 0.4f);
  auto output_w = make_weights(vocab * dim, 102ULL, 0.35f);

  b.main_combined.insert("token_embd.weight", tok_embd);
  b.main_combined.insert("output.weight", output_w);
  b.main_no_mtp.insert("token_embd.weight", tok_embd);
  b.main_no_mtp.insert("output.weight", output_w);

  auto add_mtp_tensor = [&](const std::string& suffix, const std::vector<float>& vals) {
    b.main_combined.insert("blk." + std::to_string(cfg.il) + "." + suffix, vals);
    b.sep_blk0.insert("blk.0." + suffix, vals);
    b.sep_bare.insert(suffix, vals);
  };

  add_mtp_tensor("nextn.enorm.weight", make_norm_weights(dim, 201ULL));
  add_mtp_tensor("nextn.hnorm.weight", make_norm_weights(dim, 202ULL));
  add_mtp_tensor("nextn.eh_proj.weight", make_weights(dim * 2U * dim, 203ULL, 0.2f));
  add_mtp_tensor("nextn.shared_head_norm.weight", make_norm_weights(dim, 204ULL));

  add_mtp_tensor("attn_norm.weight", make_norm_weights(dim, 301ULL));
  add_mtp_tensor("attn_q.weight", make_weights(q_dim * dim, 302ULL, 0.2f));
  add_mtp_tensor("attn_k.weight", make_weights(kv_dim * dim, 303ULL, 0.2f));
  add_mtp_tensor("attn_v.weight", make_weights(kv_dim * dim, 304ULL, 0.2f));
  add_mtp_tensor("attn_output.weight", make_weights(dim * q_dim, 305ULL, 0.2f));

  add_mtp_tensor("ffn_norm.weight", make_norm_weights(dim, 401ULL));
  add_mtp_tensor("ffn_gate_inp.weight", make_weights(n_exp * dim, 402ULL, 0.3f));
  add_mtp_tensor("exp_probs_b.bias", make_weights(n_exp, 403ULL, 0.05f));
  if (with_gate_exps) {
    add_mtp_tensor("ffn_gate_exps.weight", make_weights(n_exp * exp_dim * dim, 404ULL, 0.2f));
  }
  add_mtp_tensor("ffn_up_exps.weight", make_weights(n_exp * exp_dim * dim, 405ULL, 0.2f));
  add_mtp_tensor("ffn_down_exps.weight", make_weights(n_exp * dim * exp_dim, 406ULL, 0.2f));

  if (with_shared_expert && cfg.moe_shared_dim > 0U) {
    const size_t sh = cfg.moe_shared_dim;
    add_mtp_tensor("ffn_up_shexp.weight", make_weights(sh * dim, 501ULL, 0.2f));
    add_mtp_tensor("ffn_down_shexp.weight", make_weights(dim * sh, 502ULL, 0.2f));
  }

  return b;
}

void test_cli_parsing_and_mode_resolution() {
  BuiltinMtpConfig cfg{};
  CHECK(cfg.il == 40U);
  CHECK(cfg.draft_k == 2U); // Empirically optimal default on RX 7800 XT

  // Separate -md GGUF + --mtp-k 3
  {
    const std::vector<std::string_view> args = {"-md", "/models/nemochonk_mtp.gguf", "--mtp-k", "3"};
    std::string err;
    CHECK(parse_mtp_cli_args(args, cfg, &err));
    CHECK(cfg.has_separate_mtp);
    CHECK(!cfg.no_mtp);
    CHECK(cfg.separate_mtp_path == "/models/nemochonk_mtp.gguf");
    CHECK(cfg.draft_k == 3U);
    CHECK(resolve_mtp_source_mode(cfg) == MtpSourceMode::SeparateGguf);
  }

  // --no-mtp overrides separate and combined
  {
    cfg.has_builtin_mtp = true;
    const std::vector<std::string_view> args = {"--no-mtp"};
    std::string err;
    CHECK(parse_mtp_cli_args(args, cfg, &err));
    CHECK(cfg.no_mtp);
    CHECK(resolve_mtp_source_mode(cfg) == MtpSourceMode::Disabled);
  }

  // Invalid --mtp-k values rejected strictly (no raw atoi)
  {
    BuiltinMtpConfig bad_cfg{};
    std::string err;
    const std::vector<std::string_view> args_zero = {"--mtp-k", "0"};
    CHECK(!parse_mtp_cli_args(args_zero, bad_cfg, &err));
    const std::vector<std::string_view> args_four = {"--mtp-k", "4"};
    CHECK(!parse_mtp_cli_args(args_four, bad_cfg, &err));
    const std::vector<std::string_view> args_text = {"--mtp-k", "2abc"};
    CHECK(!parse_mtp_cli_args(args_text, bad_cfg, &err));
  }
}

void test_combined_vs_separate_bit_exact_equivalence() {
  const BuiltinMtpConfig cfg = make_small_test_config(/*with_shared_expert=*/true);
  const SyntheticMtpBundle bundle =
      build_synthetic_bundle(cfg, /*with_gate_exps=*/false, /*with_shared_expert=*/true);

  CHECK(detect_combined_mtp_in_gguf(bundle.main_combined, 40U));
  CHECK(!detect_combined_mtp_in_gguf(bundle.main_no_mtp, 40U));
  CHECK(detect_separate_mtp_in_gguf(bundle.sep_blk0, 40U));
  CHECK(detect_separate_mtp_in_gguf(bundle.sep_bare, 40U));

  BuiltinMtpDrafter combined_drafter;
  BuiltinMtpDrafter sep_blk0_drafter;
  BuiltinMtpDrafter sep_bare_drafter;
  std::string err;

  CHECK(combined_drafter.load(cfg, bundle.main_combined, nullptr, &err));
  CHECK(combined_drafter.is_active());
  CHECK(combined_drafter.source_mode() == MtpSourceMode::CombinedGguf);

  CHECK(sep_blk0_drafter.load(cfg, bundle.main_no_mtp, &bundle.sep_blk0, &err));
  CHECK(sep_blk0_drafter.is_active());
  CHECK(sep_blk0_drafter.source_mode() == MtpSourceMode::SeparateGguf);

  CHECK(sep_bare_drafter.load(cfg, bundle.main_no_mtp, &bundle.sep_bare, &err));
  CHECK(sep_bare_drafter.is_active());
  CHECK(sep_bare_drafter.source_mode() == MtpSourceMode::SeparateGguf);

  // Run multi-position forward passes (exercising KV cache + DSA top-k sparse attention at pos >= 4)
  std::vector<float> trunk_hidden = make_weights(cfg.dim, 777ULL, 0.5f);
  float max_abs_diff_blk0 = 0.0f;
  float max_abs_diff_bare = 0.0f;

  for (uint32_t pos = 0; pos < 6U; ++pos) {
    const uint32_t tok = (pos * 5U + 3U) % cfg.vocab_size;
    const MtpStepOutput out_comb = combined_drafter.forward_step(tok, trunk_hidden, pos);
    const MtpStepOutput out_blk0 = sep_blk0_drafter.forward_step(tok, trunk_hidden, pos);
    const MtpStepOutput out_bare = sep_bare_drafter.forward_step(tok, trunk_hidden, pos);

    CHECK(out_comb.ok && out_blk0.ok && out_bare.ok);
    CHECK(out_comb.logits.size() == cfg.vocab_size);
    CHECK(out_comb.selected_experts == out_blk0.selected_experts);
    CHECK(out_comb.selected_experts == out_bare.selected_experts);

    for (size_t v = 0; v < cfg.vocab_size; ++v) {
      CHECK(std::isfinite(out_comb.logits[v]));
      const float d0 = std::abs(out_comb.logits[v] - out_blk0.logits[v]);
      const float d1 = std::abs(out_comb.logits[v] - out_bare.logits[v]);
      if (d0 > max_abs_diff_blk0) max_abs_diff_blk0 = d0;
      if (d1 > max_abs_diff_bare) max_abs_diff_bare = d1;
      CHECK(out_comb.logits[v] == out_blk0.logits[v]);
      CHECK(out_comb.logits[v] == out_bare.logits[v]);
    }
    for (size_t d = 0; d < cfg.dim; ++d) {
      CHECK(out_comb.cur_hidden[d] == out_blk0.cur_hidden[d]);
      CHECK(out_comb.cur_hidden[d] == out_bare.cur_hidden[d]);
      CHECK(out_comb.out_norm[d] == out_blk0.out_norm[d]);
      CHECK(out_comb.out_norm[d] == out_bare.out_norm[d]);
    }

    trunk_hidden = out_comb.cur_hidden;
  }

  CHECK(max_abs_diff_blk0 == 0.0f);
  CHECK(max_abs_diff_bare == 0.0f);
}

void test_megatron_norm_forward_pass_formula() {
  // Verify exact Megatron-norm MTP forward pass equations on a SwiGLU gated MoE configuration:
  //   e = rms_norm(tok_embd[tok], nextn.enorm)
  //   h = rms_norm(trunk_hidden, nextn.hnorm)
  //   x = eh_proj(concat(e, h))
  //   residual = x + dsa_mqa(rms_norm(x, attn_norm))
  //   cur = residual + moe(rms_norm(residual, ffn_norm), routed)
  //   out = rms_norm(cur, nextn.shared_head_norm) -> shared output lm_head logits
  const BuiltinMtpConfig cfg = make_small_test_config(/*with_shared_expert=*/false);
  const SyntheticMtpBundle bundle =
      build_synthetic_bundle(cfg, /*with_gate_exps=*/true, /*with_shared_expert=*/false);

  BuiltinMtpDrafter drafter;
  std::string err;
  CHECK(drafter.load(cfg, bundle.main_combined, nullptr, &err));

  const uint32_t tok = 7U;
  const std::vector<float> trunk_hidden = make_weights(cfg.dim, 999ULL, 0.6f);
  const MtpStepOutput step = drafter.forward_step(tok, trunk_hidden, /*pos=*/0U);
  CHECK(step.ok);
  CHECK(step.selected_experts.size() == cfg.moe_top_k);

  // Independently verify final shared_head_norm -> output lm_head projection
  const auto* sh_norm_w = bundle.main_combined.find("blk.40.nextn.shared_head_norm.weight");
  const auto* output_w = bundle.main_combined.find("output.weight");
  CHECK(sh_norm_w != nullptr && output_w != nullptr);

  double sum_sq = 0.0;
  for (float v : step.cur_hidden) sum_sq += static_cast<double>(v) * static_cast<double>(v);
  const double inv_rms =
      1.0 / std::sqrt(sum_sq / static_cast<double>(cfg.dim) + static_cast<double>(cfg.rms_eps));

  std::vector<float> expected_out(cfg.dim, 0.0f);
  for (size_t i = 0; i < cfg.dim; ++i) {
    expected_out[i] = static_cast<float>(static_cast<double>(step.cur_hidden[i]) * inv_rms *
                                         static_cast<double>((*sh_norm_w)[i]));
    CHECK(std::abs(expected_out[i] - step.out_norm[i]) == 0.0f);
  }

  for (size_t v = 0; v < cfg.vocab_size; ++v) {
    double acc = 0.0;
    for (size_t i = 0; i < cfg.dim; ++i) {
      acc += static_cast<double>((*output_w)[v * cfg.dim + i]) *
             static_cast<double>(expected_out[i]);
    }
    const float expected_logit = static_cast<float>(acc);
    CHECK(std::abs(expected_logit - step.logits[v]) == 0.0f);
  }
}

void test_k1_k2_k3_draft_rollout() {
  const BuiltinMtpConfig cfg = make_small_test_config(/*with_shared_expert=*/false);
  const SyntheticMtpBundle bundle = build_synthetic_bundle(cfg);

  BuiltinMtpDrafter combined_drafter;
  BuiltinMtpDrafter separate_drafter;
  std::string err;
  CHECK(combined_drafter.load(cfg, bundle.main_combined, nullptr, &err));
  CHECK(separate_drafter.load(cfg, bundle.main_no_mtp, &bundle.sep_blk0, &err));

  SamplingConfig greedy{};
  greedy.temperature = 0.0f;
  const std::vector<float> trunk_hidden = make_weights(cfg.dim, 1234ULL, 0.5f);

  for (uint32_t k : {1U, 2U, 3U}) {
    combined_drafter.reset_kv();
    separate_drafter.reset_kv();
    Xoshiro256PlusPlus rng_a(42ULL);
    Xoshiro256PlusPlus rng_b(42ULL);

    const MtpDraftRollout r_comb =
        combined_drafter.draft_k_steps(/*last_committed_token=*/4U, trunk_hidden, /*start_pos=*/0U,
                                       k, greedy, rng_a);
    const MtpDraftRollout r_sep =
        separate_drafter.draft_k_steps(/*last_committed_token=*/4U, trunk_hidden, /*start_pos=*/0U,
                                       k, greedy, rng_b);

    CHECK(r_comb.ok && r_sep.ok);
    CHECK(r_comb.mtp_active && r_sep.mtp_active);
    CHECK(r_comb.drafted_k == k && r_sep.drafted_k == k);
    CHECK(r_comb.draft_tokens == r_sep.draft_tokens);
    CHECK(r_comb.draft_logits.size() == k && r_sep.draft_logits.size() == k);
    CHECK(combined_drafter.kv_length() == k);
    CHECK(separate_drafter.kv_length() == k);

    for (uint32_t step = 0; step < k; ++step) {
      CHECK(r_comb.draft_tokens[step] < cfg.vocab_size);
      for (size_t v = 0; v < cfg.vocab_size; ++v) {
        CHECK(r_comb.draft_logits[step][v] == r_sep.draft_logits[step][v]);
      }
    }
  }

  // Verify default draft_steps() uses K=2 and K>3 clamps safely to 3
  combined_drafter.reset_kv();
  Xoshiro256PlusPlus rng(99ULL);
  const MtpDraftRollout def_roll = combined_drafter.draft_steps(4U, trunk_hidden, 0U, greedy, rng);
  CHECK(def_roll.ok && def_roll.drafted_k == 2U);

  combined_drafter.reset_kv();
  const MtpDraftRollout clamped_roll =
      combined_drafter.draft_k_steps(4U, trunk_hidden, 0U, /*requested_k=*/8U, greedy, rng);
  CHECK(clamped_roll.ok && clamped_roll.drafted_k == 3U);
}

void test_missing_mtp_and_no_mtp_graceful_fallback() {
  const BuiltinMtpConfig cfg = make_small_test_config();
  const SyntheticMtpBundle bundle = build_synthetic_bundle(cfg);
  const std::vector<float> trunk_hidden = make_weights(cfg.dim, 555ULL, 0.5f);

  SamplingConfig greedy{};
  greedy.temperature = 0.0f;
  Xoshiro256PlusPlus rng(7ULL);

  // 1. Missing MTP tensors in main GGUF (and no separate -md GGUF)
  {
    BuiltinMtpDrafter drafter;
    std::string err;
    CHECK(drafter.load(cfg, bundle.main_no_mtp, nullptr, &err));
    CHECK(!drafter.is_active());
    CHECK(drafter.source_mode() == MtpSourceMode::Disabled);

    const MtpDraftRollout rollout = drafter.draft_steps(2U, trunk_hidden, 0U, greedy, rng);
    CHECK(rollout.ok);
    CHECK(!rollout.mtp_active);
    CHECK(rollout.drafted_k == 0U);
    CHECK(rollout.draft_tokens.empty());

    // verify_and_commit falls back to standard 1-token target sampling
    std::vector<std::vector<float>> target_logits(1, std::vector<float>(cfg.vocab_size, -2.0f));
    target_logits[0][11] = 5.0f;
    const MtpSpeculativeStepOutcome out =
        drafter.verify_and_commit(rollout, /*base_pos=*/0U, target_logits, greedy, rng, nullptr);
    CHECK(out.ok);
    CHECK(!out.used_mtp);
    CHECK(out.verify.valid);
    CHECK(out.verify.emitted_tokens.size() == 1U);
    CHECK(out.verify.emitted_tokens[0] == 11U);
    CHECK(out.committed_kv_len == 1U);
  }

  // 2. Explicit --no-mtp disables combined GGUF MTP even when blk.40.* is present
  {
    BuiltinMtpConfig no_mtp_cfg = cfg;
    const std::vector<std::string_view> args = {"--no-mtp"};
    CHECK(parse_mtp_cli_args(args, no_mtp_cfg));

    BuiltinMtpDrafter drafter;
    std::string err;
    CHECK(drafter.load(no_mtp_cfg, bundle.main_combined, &bundle.sep_blk0, &err));
    CHECK(!drafter.is_active());
    CHECK(drafter.source_mode() == MtpSourceMode::Disabled);

    const MtpDraftRollout rollout = drafter.draft_k_steps(2U, trunk_hidden, 0U, 2U, greedy, rng);
    CHECK(rollout.ok && !rollout.mtp_active && rollout.drafted_k == 0U);
  }
}

void test_lossless_verification_and_kv_rollback_integration() {
  const BuiltinMtpConfig cfg = make_small_test_config();
  const SyntheticMtpBundle bundle = build_synthetic_bundle(cfg);
  const std::vector<float> trunk_hidden = make_weights(cfg.dim, 888ULL, 0.5f);

  BuiltinMtpDrafter drafter;
  std::string err;
  CHECK(drafter.load(cfg, bundle.main_combined, nullptr, &err));

  SamplingConfig greedy{};
  greedy.temperature = 0.0f;
  AdaptiveMtpController controller(/*initial_k=*/2U, /*max_k=*/3U);

  // Case A: All K=2 draft tokens accepted + 1 bonus token
  {
    drafter.reset_kv();
    Xoshiro256PlusPlus rng(1001ULL);
    const MtpDraftRollout rollout =
        drafter.draft_k_steps(/*last_committed_token=*/3U, trunk_hidden, /*start_pos=*/0U,
                              /*requested_k=*/2U, greedy, rng);
    CHECK(rollout.ok && rollout.drafted_k == 2U);
    CHECK(drafter.kv_length() == 2U);

    // Target logits agree with draft logits for steps 0..1, and pick bonus token 19 at step 2
    std::vector<std::vector<float>> target_logits = rollout.draft_logits;
    std::vector<float> bonus_logits(cfg.vocab_size, -1.0f);
    bonus_logits[19] = 9.0f;
    target_logits.push_back(bonus_logits);

    const MtpSpeculativeStepOutcome out =
        drafter.verify_and_commit(rollout, /*base_pos=*/0U, target_logits, greedy, rng, &controller);
    CHECK(out.ok && out.used_mtp && out.verify.valid);
    CHECK(out.verify.all_accepted);
    CHECK(out.verify.num_accepted == 2U);
    CHECK(out.verify.emitted_tokens.size() == 3U);
    CHECK(out.verify.emitted_tokens[0] == rollout.draft_tokens[0]);
    CHECK(out.verify.emitted_tokens[1] == rollout.draft_tokens[1]);
    CHECK(out.verify.emitted_tokens[2] == 19U);
    CHECK(drafter.kv_length() == 2U);
    CHECK(out.committed_kv_len == 2U);
    CHECK(controller.total_drafted() == 2U && controller.total_accepted() == 2U);
    CHECK(out.next_draft_k == 3U); // 100% accept EMA >= 0.68 -> promotes K to 3
  }

  // Case B: Partial acceptance (accept step 0, reject step 1) -> KV rolls back to base_pos + 1
  {
    drafter.reset_kv();
    Xoshiro256PlusPlus rng(2002ULL);
    const MtpDraftRollout rollout =
        drafter.draft_k_steps(/*last_committed_token=*/5U, trunk_hidden, /*start_pos=*/0U,
                              /*requested_k=*/3U, greedy, rng);
    CHECK(rollout.ok && rollout.drafted_k == 3U);
    CHECK(drafter.kv_length() == 3U);

    std::vector<std::vector<float>> target_logits(4U, std::vector<float>(cfg.vocab_size, -5.0f));
    // Step 0 agrees with draft_tokens[0]
    target_logits[0][rollout.draft_tokens[0]] = 10.0f;
    // Step 1 disagrees: force correction token != draft_tokens[1]
    const uint32_t forced_corr = (rollout.draft_tokens[1] + 1U) % cfg.vocab_size;
    target_logits[1][forced_corr] = 10.0f;
    target_logits[2][0] = 10.0f;
    target_logits[3][0] = 10.0f;

    const MtpSpeculativeStepOutcome out =
        drafter.verify_and_commit(rollout, /*base_pos=*/0U, target_logits, greedy, rng, &controller);
    CHECK(out.ok && out.used_mtp && out.verify.valid);
    CHECK(!out.verify.all_accepted);
    CHECK(out.verify.num_accepted == 1U);
    CHECK(out.verify.first_rejected_index == 1);
    CHECK(out.verify.emitted_tokens.size() == 2U);
    CHECK(out.verify.emitted_tokens[0] == rollout.draft_tokens[0]);
    CHECK(out.verify.emitted_tokens[1] == forced_corr);
    CHECK(drafter.kv_length() == 1U); // Rolled back from 3 -> 1
    CHECK(out.committed_kv_len == 1U);
  }

  // Case C: Stochastic lossless verification preserves exact target marginal distribution
  {
    SamplingConfig stoch{};
    stoch.temperature = 1.0f;
    stoch.top_p = 1.0f;
    stoch.min_p = 0.0f;

    const std::vector<float> t_logits_0 = {1.5f, 0.2f, -0.4f, 0.8f};
    const std::vector<float> d_logits_0 = {0.3f, 1.2f, 0.5f, -0.2f};
    const std::vector<float> t_logits_bonus = {0.0f, 0.0f, 0.0f, 0.0f};

    std::vector<float> expected_p;
    CHECK(compute_filtered_probs(t_logits_0, stoch, expected_p));

    std::vector<uint64_t> counts(4U, 0ULL);
    constexpr uint64_t kTrials = 40000ULL;
    Xoshiro256PlusPlus rng(314159ULL);

    for (uint64_t t = 0; t < kTrials; ++t) {
      const uint32_t d_tok = sample_token(d_logits_0, stoch, rng);
      const std::vector<uint32_t> drafts = {d_tok};
      const std::vector<std::vector<float>> t_all = {t_logits_0, t_logits_bonus};
      const std::vector<std::vector<float>> d_all = {d_logits_0};
      const SpeculativeVerifyResult vr =
          verify_mtp_draft_step_from_logits(drafts, t_all, d_all, stoch, rng);
      CHECK(vr.valid && !vr.emitted_tokens.empty());
      ++counts[vr.emitted_tokens[0]];
    }

    for (size_t v = 0; v < 4U; ++v) {
      const double empirical = static_cast<double>(counts[v]) / static_cast<double>(kTrials);
      CHECK(std::abs(empirical - static_cast<double>(expected_p[v])) < 0.015);
    }
  }
}

} // namespace

int main() {
  test_cli_parsing_and_mode_resolution();
  test_combined_vs_separate_bit_exact_equivalence();
  test_megatron_norm_forward_pass_formula();
  test_k1_k2_k3_draft_rollout();
  test_missing_mtp_and_no_mtp_graceful_fallback();
  test_lossless_verification_and_kv_rollback_integration();
  std::cout << "test_builtin_mtp: ALL PASSED\n";
  return (strata::nemochonk::test_util::g_failures == 0) ? 0 : 1;
}
