#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "engine/src/mix/mix_track1_4_runtime_facade.hpp"

namespace {

using namespace strata::mix;

void require(bool cond, const char* msg) {
  if (!cond) {
    throw std::runtime_error(std::string("ASSERTION FAILED: ") + msg);
  }
}

std::vector<float> make_one_hot(std::size_t vocab, int32_t tok) {
  std::vector<float> p(vocab, 0.0f);
  p[static_cast<std::size_t>(tok)] = 1.0f;
  return p;
}

void test_default_off_exact_baseline_mode() {
  Track14RuntimeConfig default_cfg;
  require(!default_cfg.enable_lossless_sampler, "lossless sampler default OFF");
  require(default_cfg.enable_composite_drafter, "composite drafter default ON (Gold winner)");
  require(default_cfg.enable_quality_guards, "quality guards default ON (Gold winner)");
  require(!default_cfg.enable_serve_session, "serve session default OFF");
  require(!default_cfg.enable_yarn_leansparse, "yarn leansparse default OFF");
  require(!default_cfg.is_exact_baseline_mode(), "default config has Gold winners ON");

  const EnvParseResult empty_env = parse_config_from_env(EnvMap{});
  require(empty_env.validation.ok, "empty env validates cleanly");
  require(empty_env.config.enable_composite_drafter, "empty env keeps composite drafter ON");
  require(empty_env.config.enable_quality_guards, "empty env keeps quality guards ON");
  require(!empty_env.config.is_exact_baseline_mode(), "empty env is not exact baseline");

  // Explicit opt-out (=0 / false / off) restores exact baseline mode cleanly.
  const EnvParseResult optout_false = parse_config_from_env({
      {"STRATA_MIX_ENABLE_COMPOSITE_DRAFTER", "false"},
      {"STRATA_MIX_ENABLE_QUALITY_GUARDS", "off"},
  });
  require(optout_false.validation.ok, "false/off opt-out validates cleanly");
  require(!optout_false.config.enable_composite_drafter, "composite drafter opts out with false");
  require(!optout_false.config.enable_quality_guards, "quality guards opts out with off");
  require(optout_false.config.is_exact_baseline_mode(), "false/off opt-out is exact baseline");

  const EnvParseResult baseline_env = parse_config_from_env({
      {"STRATA_MIX_ENABLE_COMPOSITE_DRAFTER", "0"},
      {"STRATA_MIX_ENABLE_QUALITY_GUARDS", "0"},
  });
  require(baseline_env.validation.ok, "explicit 0 opt-out validates cleanly");
  require(baseline_env.config.is_exact_baseline_mode(), "explicit 0 opt-out is exact baseline");

  Track14RuntimeFacade facade(baseline_env.config);
  require(facade.is_exact_baseline_mode(), "facade reports exact baseline");

  const std::vector<TokenId> prompt = {1, 2, 3, 4, 1, 2, 3};
  const TurnBeginResult begin = facade.begin_turn("日本語テスト", prompt);
  require(begin.exact_baseline_mode, "turn begin reports exact baseline");
  require(begin.resume_plan.action == ResumeAction::ColdPrefill, "baseline cold prefill");
  require(begin.active_lora_scale == 0.0f, "baseline lora scale 0.0");
  require(begin.active_preset == SamplerPreset::ExactGreedy, "baseline exact_greedy");
  require(begin.active_sampler_config.temperature == 0.0f, "baseline temp 0.0");
  require(begin.active_sampler_config.top_k == 1, "baseline top_k 1");
  require(std::fabs(begin.active_yarn_scale - 1.0) < 1e-12, "baseline yarn scale 1.0");

  const SpeculativeProposal prop = facade.propose_speculative_step(3);
  require(prop.decision.drafter == DrafterKind::None, "baseline drafter None");
  require(prop.decision.k == 0, "baseline K == 0");
  require(!prop.tree_verify_allowed, "tree verify always false");
  require(prop.proposed_tokens.empty(), "baseline no proposed tokens");

  std::mt19937 rng(42);
  const std::vector<std::vector<float>> draft_probs;
  const std::vector<std::vector<float>> target_probs = {make_one_hot(16, 7)};
  const VerifyStepResult vres =
      facade.verify_and_observe_step(DrafterKind::None, {}, draft_probs, target_probs, rng);
  require(vres.speculative.tokens.size() == 1 && vres.speculative.tokens[0] == 7,
          "baseline greedy emits exact argmax token");

  const bool committed = facade.commit_turn(1, {1, 2, 3, 7}, {0x01, 0x02});
  require(!committed, "commit_turn is no-op when serve_session is disabled");

  const RuntimeStatusSummary st = facade.status_summary();
  require(st.exact_baseline_mode, "status exact_baseline_mode");
  require(!st.tree_verify_allowed, "status tree_verify_allowed false");
  require(st.cached_tokens_len == 0 && st.saved_checkpoints == 0,
          "status no session state in baseline mode");
  require(std::fabs(st.yarn_scale - 1.0) < 1e-12, "status yarn_scale == 1.0");
  std::cout << "[PASS] test_default_off_exact_baseline_mode\n";
}

void test_hard_lock_rejections() {
  // 1. STRATA_HC_Q8=1
  {
    const auto parsed = parse_config_from_env({{"STRATA_HC_Q8", "1"}});
    require(!parsed.validation.ok, "HC_Q8=1 must fail");
    require(parsed.validation.has_error(ValidationErrorCode::HardLockHcQ8Enabled),
            "HC_Q8 error code");
    bool threw = false;
    try {
      Track14RuntimeFacade f(parsed.config);
      (void)f;
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    require(threw, "facade constructor rejects HC_Q8=1");
  }

  // 2. STRATA_KV_FP8=1
  {
    const auto parsed = parse_config_from_env({{"STRATA_KV_FP8", "1"}});
    require(!parsed.validation.ok, "KV_FP8=1 must fail");
    require(parsed.validation.has_error(ValidationErrorCode::HardLockKvFp8Enabled),
            "KV_FP8 error code");
  }

  // 3. STRATA_DRIVE_TEMP set/non-empty
  {
    const auto parsed =
        parse_config_from_env({{"STRATA_DRIVE_TEMP", "/mnt/ssd/cache"}});
    require(!parsed.validation.ok, "DRIVE_TEMP non-empty must fail");
    require(parsed.validation.has_error(ValidationErrorCode::HardLockDriveTempSet),
            "DRIVE_TEMP error code");
  }

  // 4. STRATA_MIX_TREE_VERIFY=1
  {
    const auto parsed = parse_config_from_env({{"STRATA_MIX_TREE_VERIFY", "1"}});
    require(!parsed.validation.ok, "TREE_VERIFY=1 must fail");
    require(
        parsed.validation.has_error(ValidationErrorCode::HardLockTreeVerifyEnabled),
        "TREE_VERIFY error code");
  }

  // 5. LoRA stacking LPFchan + OS-Software (case-insensitive substring)
  {
    const auto parsed = parse_config_from_env(
        {{"STRATA_LORA_ADAPTERS", "adapters/lpfchan_v3.gguf, /opt/OS-Software-r16.gguf"}});
    require(!parsed.validation.ok, "LPFchan + OS-Software stacking must fail");
    require(
        parsed.validation.has_error(ValidationErrorCode::HardLockLoraStackConflict),
        "LoRA stack conflict error code");
  }

  // 5b. Single adapter alone is permitted
  {
    const auto ok_lpf =
        parse_config_from_env({{"STRATA_LORA_ADAPTERS", "LPFchan_v3.gguf"}});
    require(ok_lpf.validation.ok, "LPFchan alone is valid");

    const auto ok_os =
        parse_config_from_env({{"STRATA_LORA_ADAPTERS", "OS-Software.gguf"}});
    require(ok_os.validation.ok, "OS-Software alone is valid");
  }

  // 6. Invalid preset and invalid YaRN context
  {
    const auto bad_preset =
        parse_config_from_env({{"STRATA_MIX_SAMPLER_PRESET", "unknown_mode"}});
    require(!bad_preset.validation.ok, "invalid sampler preset fails");
    require(bad_preset.validation.has_error(ValidationErrorCode::InvalidSamplerPreset),
            "invalid preset error code");

    const auto bad_yarn =
        parse_config_from_env({{"STRATA_MIX_YARN_TARGET_CTX", "300000"}});
    require(!bad_yarn.validation.ok, "invalid yarn target ctx fails");
    require(bad_yarn.validation.has_error(ValidationErrorCode::InvalidYarnTargetCtx),
            "invalid yarn ctx error code");
  }

  // 7. Valid presets and YaRN contexts
  for (const char* preset_str :
       {"exact_greedy", "code_json", "ja_chat", "think_reasoning"}) {
    const auto res =
        parse_config_from_env({{"STRATA_MIX_SAMPLER_PRESET", preset_str}});
    require(res.validation.ok, "valid sampler preset accepted");
  }
  for (const char* ctx_str : {"262144", "524288", "1048576"}) {
    const auto res =
        parse_config_from_env({{"STRATA_MIX_YARN_TARGET_CTX", ctx_str}});
    require(res.validation.ok, "valid yarn target ctx accepted");
  }

  std::cout << "[PASS] test_hard_lock_rejections\n";
}

void test_lora_auto_lang_gating_ja_vs_en_code() {
  const auto parsed = parse_config_from_env({
      {"STRATA_MIX_ENABLE_QUALITY_GUARDS", "1"},
      {"STRATA_MIX_ENABLE_LOSSLESS_SAMPLER", "1"},
      {"STRATA_MIX_SAMPLER_PRESET", "ja_chat"},
  });
  require(parsed.validation.ok, "quality guards env valid");

  Track14RuntimeFacade facade(parsed.config);
  require(!facade.is_exact_baseline_mode(), "not baseline when opted in");

  // Japanese prompt -> scale 1.0
  const TurnBeginResult ja_turn =
      facade.begin_turn("量子力学の基礎について日本語で説明してください。", {10, 11, 12});
  require(ja_turn.lang_scan.is_japanese(), "Japanese detected");
  require(ja_turn.active_lora_scale == 1.0f, "JA prompt sets lora_scale == 1.0");
  require(ja_turn.active_preset == SamplerPreset::JaChat, "ja_chat preset active");
  require(facade.status_summary().lora_scale == 1.0f, "status reflects JA lora_scale");

  // English / Code prompt -> bypass scale 0.0
  const TurnBeginResult en_turn = facade.begin_turn(
      "Implement a C++17 constexpr ring buffer with zero heap allocations.",
      {20, 21, 22});
  require(!en_turn.lang_scan.is_japanese(), "EN/Code detected as non-Japanese");
  require(en_turn.active_lora_scale == 0.0f, "EN/Code prompt bypasses LoRA (0.0)");
  require(facade.status_summary().lora_scale == 0.0f, "status reflects EN bypass");

  std::cout << "[PASS] test_lora_auto_lang_gating_ja_vs_en_code\n";
}

void test_multiturn_e2e_session_spec_think_json_yarn512k() {
  EnvParseResult parsed = parse_config_from_env({
      {"STRATA_MIX_ENABLE_LOSSLESS_SAMPLER", "1"},
      {"STRATA_MIX_ENABLE_COMPOSITE_DRAFTER", "1"},
      {"STRATA_MIX_ENABLE_QUALITY_GUARDS", "1"},
      {"STRATA_MIX_ENABLE_SERVE_SESSION", "1"},
      {"STRATA_MIX_ENABLE_YARN_LEANSPARSE", "1"},
      {"STRATA_MIX_ENABLE_JSON_MASK", "1"},
      {"STRATA_MIX_SAMPLER_PRESET", "code_json"},
      {"STRATA_MIX_YARN_TARGET_CTX", "524288"},
      {"STRATA_HC_Q8", "0"},
      {"STRATA_KV_FP8", "0"},
      {"STRATA_MIX_TREE_VERIFY", "0"},
      {"STRATA_LORA_ADAPTERS", "LPFchan_v2.gguf"},
  });
  require(parsed.validation.ok, "full opt-in env valid");

  // Configure ThinkLoopGuard token IDs and budget for deterministic loop trigger.
  parsed.config.think_guard_config.think_start_token = 50;
  parsed.config.think_guard_config.think_end_token = 51;
  parsed.config.think_guard_config.min_ngram = 4;
  parsed.config.think_guard_config.max_ngram = 8;
  parsed.config.think_guard_config.min_consecutive_repeats = 3;
  parsed.config.think_guard_config.think_budget = 256;

  Track14RuntimeFacade facade(parsed.config);
  require(!facade.is_exact_baseline_mode(), "full opt-in is not baseline");

  // Verify YaRN 512K schedule (orig=262144, target=524288 -> scale=2.0)
  require(std::fabs(facade.yarn_schedule().scale - 2.0) < 1e-12, "YaRN 512K scale == 2.0");
  require(facade.yarn_schedule().mscale > 1.0, "YaRN 512K mscale > 1.0");
  require(facade.yarn_schedule().inv_freqs.size() == 32, "YaRN inv_freqs dim/2 == 32");

  // -------------------------------------------------------------------------
  // Turn 1: ColdPrefill + SuffixV3 speculative verify + ThinkLoopGuard + JSON
  // -------------------------------------------------------------------------
  // Prompt contains [10, 11, 12, 13, 14, 15] earlier and ends with [10, 11, 12]
  // so SuffixV3 can propose [13, 14, 15].
  const std::vector<TokenId> turn1_prompt = {1, 2, 10, 11, 12, 13, 14, 15, 9, 10, 11, 12};
  const TurnBeginResult t1_begin =
      facade.begin_turn("Return JSON output for this C++ module.", turn1_prompt);
  require(t1_begin.resume_plan.action == ResumeAction::ColdPrefill,
          "Turn 1 is ColdPrefill");
  require(t1_begin.active_lora_scale == 0.0f, "Turn 1 EN prompt bypasses LoRA");
  require(t1_begin.active_preset == SamplerPreset::CodeJson, "code_json active");
  require(t1_begin.json_mask_active, "JSON mask active");
  require(std::fabs(t1_begin.active_yarn_scale - 2.0) < 1e-12, "Turn 1 YaRN scale 2.0");

  const SpeculativeProposal prop = facade.propose_speculative_step(3);
  require(prop.suffix_match.matched, "SuffixV3 matched prompt repetition");
  require(prop.decision.drafter == DrafterKind::SuffixV3,
          "CompositeDrafterPolicy selects zero-cost SuffixV3");
  require(prop.decision.k == 3, "SuffixV3 proposes K=3");
  require(!prop.tree_verify_allowed, "Tree-Verify remains strictly disallowed");
  require(prop.proposed_tokens == std::vector<TokenId>({13, 14, 15}),
          "SuffixV3 proposed exact continuation [13, 14, 15]");

  // Verify step with LosslessSampler::speculative_verify_probs (all 3 accepted + bonus 16)
  constexpr std::size_t kVocab = 64;
  std::mt19937 rng(12345);
  const std::vector<std::vector<float>> draft_probs = {
      make_one_hot(kVocab, 13),
      make_one_hot(kVocab, 14),
      make_one_hot(kVocab, 15),
  };
  const std::vector<std::vector<float>> target_probs = {
      make_one_hot(kVocab, 13),
      make_one_hot(kVocab, 14),
      make_one_hot(kVocab, 15),
      make_one_hot(kVocab, 16),
  };
  const VerifyStepResult v1 = facade.verify_and_observe_step(
      prop.decision.drafter, prop.proposed_tokens, draft_probs, target_probs, rng);
  require(v1.speculative.all_accepted, "all 3 draft tokens accepted");
  require(v1.speculative.num_accepted == 3, "num_accepted == 3");
  require(v1.speculative.tokens == std::vector<TokenId>({13, 14, 15, 16}),
          "emitted 3 draft + 1 bonus token");
  require(facade.status_summary().suffix_v3_stats.updates == 1,
          "SuffixV3 EMA observation recorded");

  // Exercise ThinkLoopGuard via verify_and_observe_step:
  // Emit <think> (50), then repeat 4-gram [21, 22, 23, 24] 3 times consecutively.
  {
    const auto enter_think = facade.verify_and_observe_step(
        DrafterKind::None, {}, {}, {make_one_hot(kVocab, 50)}, rng);
    require(!enter_think.think_close_triggered, "entering <think> does not trigger");
    require(facade.think_guard().state() == ThinkState::Thinking, "in Thinking state");

    bool triggered = false;
    for (int rep = 0; rep < 3; ++rep) {
      for (TokenId tid : {21, 22, 23, 24}) {
        const auto step = facade.verify_and_observe_step(
            DrafterKind::None, {}, {}, {make_one_hot(kVocab, tid)}, rng);
        if (step.think_close_triggered) {
          triggered = true;
          require(step.triggered_think_result.reason == ThinkTriggerReason::LoopDetected,
                  "ThinkLoopGuard detected loop");
          require(step.triggered_think_result.injection_text == "\n</think>\n",
                  "ThinkLoopGuard emits clean </think> injection");
        }
      }
    }
    require(triggered, "ThinkLoopGuard triggered on 3x consecutive 4-gram");
    require(facade.status_summary().think_state == ThinkState::ClosingInjected,
            "status reports ClosingInjected");
  }

  // Exercise JsonGrammarMask through facade helpers
  {
    std::vector<std::string_view> cands = {"{", "invalid", "["};
    std::vector<float> logits = {1.0f, 5.0f, 2.0f};
    const std::size_t allowed = facade.mask_json_top_k(cands, logits);
    require(allowed == 1, "only '{' allowed at RootOpen");
    require(std::isfinite(logits[0]) && !std::isfinite(logits[1]) &&
                !std::isfinite(logits[2]),
            "invalid JSON root tokens masked to -inf");

    require(facade.advance_json_mask("{"), "advance '{'");
    require(facade.advance_json_mask("\"ok\""), "advance key");
    require(facade.advance_json_mask(":"), "advance ':'");
    require(facade.advance_json_mask("true"), "advance value");
    require(facade.advance_json_mask("}"), "advance '}'");
    require(facade.status_summary().json_complete, "JSON object complete");
  }

  // Commit Turn 1 with GDN checkpoint
  std::vector<TokenId> turn1_full = turn1_prompt;
  turn1_full.insert(turn1_full.end(), {13, 14, 15, 16});
  const bool c1 = facade.commit_turn(1, turn1_full, std::vector<std::uint8_t>(1024, 0xA1));
  require(c1, "Turn 1 committed to MixServeSession");

  // -------------------------------------------------------------------------
  // Turn 2: Exact prefix extension -> ResumeLive
  // -------------------------------------------------------------------------
  std::vector<TokenId> turn2_prompt = turn1_full;
  turn2_prompt.insert(turn2_prompt.end(), {30, 31, 32});
  const TurnBeginResult t2_begin =
      facade.begin_turn("日本語で続けてください", turn2_prompt);
  require(t2_begin.resume_plan.action == ResumeAction::ResumeLive,
          "Turn 2 is ResumeLive");
  require(t2_begin.resume_plan.resume_token_pos == turn1_full.size(),
          "Turn 2 resumes at end of Turn 1");
  require(t2_begin.resume_plan.tokens_to_prefill == 3, "Turn 2 prefills 3 delta tokens");
  require(t2_begin.active_lora_scale == 1.0f, "Turn 2 JA prompt enables LoRA 1.0");

  std::vector<TokenId> turn2_full = turn2_prompt;
  turn2_full.push_back(33);
  const bool c2 = facade.commit_turn(2, turn2_full, std::vector<std::uint8_t>(1024, 0xB2));
  require(c2, "Turn 2 committed to MixServeSession");

  // -------------------------------------------------------------------------
  // Turn 3: Edited prompt diverging after Turn 1 -> RollbackAndResume to Turn 1
  // -------------------------------------------------------------------------
  std::vector<TokenId> turn3_prompt = turn1_full;
  turn3_prompt.insert(turn3_prompt.end(), {40, 41});  // Diverges from {30, 31, 32, 33}
  const TurnBeginResult t3_begin =
      facade.begin_turn("Regenerate with new instructions.", turn3_prompt);
  require(t3_begin.resume_plan.action == ResumeAction::RollbackAndResume,
          "Turn 3 triggers RollbackAndResume");
  require(t3_begin.resume_plan.rollback_checkpoint != nullptr,
          "Turn 3 found rollback checkpoint");
  require(t3_begin.resume_plan.rollback_checkpoint->turn_id == 1,
          "Turn 3 rolled back to Turn 1 checkpoint");
  require(t3_begin.resume_plan.resume_token_pos == turn1_full.size(),
          "Turn 3 resumes at Turn 1 token_pos");
  require(t3_begin.resume_plan.tokens_to_prefill == 2,
          "Turn 3 prefills only 2 diverged tokens");

  const RuntimeStatusSummary final_st = facade.status_summary();
  require(final_st.last_resume_action == ResumeAction::RollbackAndResume,
          "status records RollbackAndResume");
  require(final_st.saved_checkpoints == 2, "2 checkpoints stored");
  require(std::fabs(final_st.yarn_scale - 2.0) < 1e-12, "status yarn_scale == 2.0");
  require(final_st.yarn_target_ctx == 524288u, "status yarn_target_ctx == 524288");
  require(final_st.verify_steps >= 14, "verify_steps tracked");
  require(final_st.emitted_tokens >= 17, "emitted_tokens tracked");

  std::cout << "[PASS] test_multiturn_e2e_session_spec_think_json_yarn512k\n";
}

}  // namespace

int main() {
  try {
    test_default_off_exact_baseline_mode();
    test_hard_lock_rejections();
    test_lora_auto_lang_gating_ja_vs_en_code();
    test_multiturn_e2e_session_spec_think_json_yarn512k();
    std::cout << "ALL_TESTS_PASSED (4/4)\n";
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << "TEST FAILURE: " << ex.what() << "\n";
    return 1;
  }
}
