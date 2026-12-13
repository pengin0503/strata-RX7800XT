// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// engine/tests/sota_session_hook_test.cpp
//
// Standalone C++20 unit test suite for Pack 23 Lane 9:
// SotaSessionHook + Minimal Zero-Overhead Hook in `engine/src/core/session.cpp`.

#include "strata/core/sota_session_hook.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string>
#include <type_traits>

namespace {

using namespace strata::core;

void set_env_var(const char* name, const char* value) {
#if defined(_WIN32)
  _putenv_s(name, value ? value : "");
#else
  if (value == nullptr) {
    unsetenv(name);
  } else {
    setenv(name, value, 1);
  }
#endif
}

void clear_all_sota_session_test_envs() {
  static constexpr const char* kVars[] = {
      "STRATA_SOTA_PROFILE",
      "STRATA_SOTA_AUTOPILOT",
      "STRATA_KV_FP8",
      "STRATA_HC_Q8",
      "STRATA_ALLOW_SSD_KV_SPILL",
      "STRATA_GDN_QUANT_UNSAFE",
      "STRATA_CHUNKED_PREFILL_SCHED",
      "STRATA_RADIX_PREFIX_CACHE",
      "STRATA_CACHEBLEND_RAG",
      "STRATA_DUO_TURBO_QUEST",
      "STRATA_DUO_ATTENTION",
      "STRATA_TURBOQUANT_KV",
      "STRATA_SHADOWKV_QUEST",
      "STRATA_PAGED_KV_MANAGER",
      "STRATA_ROPE_AWARE_KV_QUANT",
      "STRATA_DEEPSEEK_NSA",
      "STRATA_GDN_HYBRID_CACHE",
      "STRATA_MALLPIN_SPEC_MOE",
      "STRATA_RDNA3_WMMA_PLANNER",
      "STRATA_INFINITY_CACHE_TILER",
      "STRATA_PREGATED_MOE_SCHED",
      "STRATA_WAVE32_DPP_REDUCE",
      "STRATA_GRAMMAR_SPEC_TREE",
      "STRATA_EAGLE3_DYNAMIC_TREE",
      "STRATA_LOOKAHEAD_DECODING",
      "STRATA_XGRAMMAR_BITMASK",
      "STRATA_ENTROPY_ADAPTIVE_SPEC",
      "STRATA_HETERO_ZEROBUBBLE",
      "STRATA_FLASH_SPLITKV_PLANNER",
      "STRATA_OVERLAP_SCHEDULER",
      "STRATA_THERMAL_SUSTAIN_GOV",
      "STRATA_ADV_SAMPLER",
  };
  for (const char* v : kVars) {
    set_env_var(v, nullptr);
  }
  sota_session_reset_startup_banner_for_test();
}

std::string read_tmpfile_all(std::FILE* fp) {
  std::fflush(fp);
  std::rewind(fp);
  std::string out;
  char buf[512];
  for (;;) {
    const std::size_t n = std::fread(buf, 1, sizeof(buf), fp);
    if (n == 0u) {
      break;
    }
    out.append(buf, n);
  }
  return out;
}

int g_tests_passed = 0;

#define RUN_TEST(fn)                                 \
  do {                                               \
    clear_all_sota_session_test_envs();              \
    fn();                                            \
    clear_all_sota_session_test_envs();              \
    ++g_tests_passed;                                \
    std::cout << "[PASS] " << #fn << "\n";           \
  } while (false)

void test_default_off_zero_overhead_noop() {
  static_assert(std::is_trivially_copyable_v<SotaPrefillHint>);
  static_assert(std::is_trivially_copyable_v<SotaDecodeStepHint>);

  SotaSessionHook hook;
  assert(!hook.any_hook_active());
  assert(hook.active_profile_id() == SotaProfileId::BaselineOff);
  assert(hook.effective_flags().enabled_count() == 0u);
  assert(!hook.banner_logged());

  std::FILE* cap = std::tmpfile();
  assert(cap != nullptr);
  const bool emitted = hook.refresh_and_log_once("session", false, cap);
  assert(!emitted);
  assert(!hook.banner_logged());
  assert(read_tmpfile_all(cap).empty());
  std::fclose(cap);

  // Prefill hint must be bit-exact baseline no-op when OFF.
  const SotaPrefillHint ph = hook.on_prefill_hint(2048u, 1024u, 2u, 512u);
  assert(!ph.active);
  assert(ph.invariants_ok);
  assert(!ph.use_radix_prefix_reuse);
  assert(!ph.use_chunked_prefill);
  assert(ph.effective_prefill_tokens == 2048u);
  assert(ph.chunk_size_tokens == 2048u);
  assert(ph.scheduled_chunks == 1u);

  // Decode-step hint must be bit-exact baseline no-op when OFF.
  const SotaDecodeStepHint dh = hook.on_decode_step_hint(32768ULL, 32u, 0.2, 0.9, true, 90.0);
  assert(!dh.active);
  assert(dh.invariants_ok);
  assert(dh.zero_ssd_pass_enforced);
  assert(dh.gdn_linear_only_enforced);
  assert(!dh.use_mallpin_moe);
  assert(!dh.use_duo_turbo_quest);
  assert(!dh.overlap_host_device_launch);
  assert(!dh.thermal_throttle_active);
  assert(dh.wmma_mode == SotaWmmaDispatchMode::ScalarValu);
  assert(dh.spec_strategy == SotaSpecStrategy::BaselineNone);
  assert(dh.split_kv_partitions == 1u);
  assert(dh.mall_pinned_bytes == 0ULL);
  assert(std::fabs(dh.primary_thermal_scale - 1.0) < 1e-9);
}

void test_active_profile_banner_and_log_once() {
  set_env_var("STRATA_SOTA_PROFILE", "rx7800xt_low_latency");

  SotaSessionHook hook;
  assert(hook.any_hook_active());
  assert(hook.active_profile_id() == SotaProfileId::Rx7800XtLowLatency);
  assert(hook.effective_flags().enabled_count() == 7u);

  std::FILE* cap = std::tmpfile();
  assert(cap != nullptr);

  const bool first = hook.refresh_and_log_once("session", false, cap);
  assert(first);
  assert(hook.banner_logged());

  const std::string output_after_first = read_tmpfile_all(cap);
  assert(output_after_first.rfind("[strata-sota] ", 0) == 0);
  assert(output_after_first.find("tag=session") != std::string::npos);
  assert(output_after_first.find("profile=rx7800xt_low_latency") != std::string::npos);
  assert(output_after_first.find("modules=7") != std::string::npos);
  assert(output_after_first.find("hw=RX7800XT(gfx1101)") != std::string::npos);
  assert(output_after_first.find("dual_gpu_ready=1") != std::string::npos);
  assert(output_after_first.find("invariants=PASS(KV_FP8=0, HC_Q8=0, 0-SSD_PASS, GDN_LINEAR_ONLY)") !=
         std::string::npos);

  // Single-line verification (exactly one trailing newline).
  const std::size_t nl_pos = output_after_first.find('\n');
  assert(nl_pos == output_after_first.size() - 1u);

  // Second call must be a strict no-op (log once!).
  const bool second = hook.refresh_and_log_once("session", false, cap);
  assert(!second);
  const std::string output_after_second = read_tmpfile_all(cap);
  assert(output_after_second == output_after_first);

  std::fclose(cap);
}

void test_hard_invariants_fail_closed() {
  set_env_var("STRATA_SOTA_PROFILE", "rx7800xt_low_latency");
  set_env_var("STRATA_KV_FP8", "1");
  set_env_var("STRATA_HC_Q8", "1");

  SotaSessionHook hook;
  assert(hook.any_hook_active());

  const SotaHardInvariantReport inv = hook.verify_invariants();
  assert(!inv.ok);
  assert(!inv.kv_fp8_zero_ok);
  assert(!inv.hc_q8_zero_ok);

  std::FILE* cap = std::tmpfile();
  assert(cap != nullptr);
  assert(hook.refresh_and_log_once("session_inv", false, cap));
  const std::string banner = read_tmpfile_all(cap);
  assert(banner.find("invariants=FAIL(") != std::string::npos);
  assert(banner.find("STRATA_KV_FP8!=0") != std::string::npos);
  assert(banner.find("STRATA_HC_Q8!=0") != std::string::npos);
  std::fclose(cap);

  // Prefill and decode hints must fail closed when invariants are violated.
  const SotaPrefillHint ph = hook.on_prefill_hint(4096u, 512u, 1u, 512u);
  assert(!ph.active);
  assert(!ph.invariants_ok);

  const SotaDecodeStepHint dh = hook.on_decode_step_hint(16384ULL, 32u, 0.3, 0.85, false, 65.0);
  assert(!dh.active);
  assert(!dh.invariants_ok);
  assert(dh.wmma_mode == SotaWmmaDispatchMode::ScalarValu);
  assert(dh.mall_pinned_bytes == 0ULL);

  // Clear env violations and verify request-level SSD spill & GDN quant fail closed.
  set_env_var("STRATA_KV_FP8", "0");
  set_env_var("STRATA_HC_Q8", "0");
  hook.refresh_from_env(false);

  SotaDecodeStepHintInput bad_ssd;
  bad_ssd.kv_context_tokens = 131072ULL;
  bad_ssd.request_ssd_spill = true;
  const SotaDecodeStepHint dh_ssd = hook.on_decode_step_hint(bad_ssd);
  assert(!dh_ssd.active);
  assert(!dh_ssd.invariants_ok);
  assert(!dh_ssd.zero_ssd_pass_enforced);

  SotaDecodeStepHintInput bad_gdn;
  bad_gdn.kv_context_tokens = 131072ULL;
  bad_gdn.request_gdn_quant_or_evict = true;
  const SotaDecodeStepHint dh_gdn = hook.on_decode_step_hint(bad_gdn);
  assert(!dh_gdn.active);
  assert(!dh_gdn.invariants_ok);
  assert(!dh_gdn.gdn_linear_only_enforced);
}

void test_prefill_hints_chunked_radix_and_cacheblend() {
  // 1. Rx7800Xt1MContext enables chunked_prefill_sched
  set_env_var("STRATA_SOTA_PROFILE", "rx7800xt_1m_context");
  SotaSessionHook hook;
  assert(hook.any_hook_active());

  const SotaPrefillHint ph_chunk = hook.on_prefill_hint(2048u, 0u, 3u, 512u);
  assert(ph_chunk.active);
  assert(ph_chunk.invariants_ok);
  assert(ph_chunk.use_chunked_prefill);
  assert(ph_chunk.chunk_size_tokens == 512u);
  assert(ph_chunk.scheduled_chunks == 4u);
  assert(ph_chunk.interleave_decode_slices);

  // 2. AgenticToolCallJson enables causal_radix_cacheblend (Radix + CacheBlend RAG)
  set_env_var("STRATA_SOTA_PROFILE", "agentic_tool_call_json");
  hook.refresh_from_env(false);

  SotaPrefillHintInput rag_in;
  rag_in.prompt_tokens = 4000u;
  rag_in.radix_prefix_matched_tokens = 1000u;
  rag_in.rag_chunk_count = 4u;
  rag_in.rag_reusable_tokens = 2000u;
  rag_in.rag_hkvd_recompute_ratio = 0.15;
  const SotaPrefillHint ph_rag = hook.on_prefill_hint(rag_in);
  assert(ph_rag.active);
  assert(ph_rag.invariants_ok);
  assert(ph_rag.use_radix_prefix_reuse);
  assert(ph_rag.reused_prefix_tokens == 1000u);
  assert(ph_rag.use_cacheblend_rag_fusion);
  assert(ph_rag.rag_recomputed_tokens == 300u);
  // 4000 - 1000 (radix) - 1700 (saved by CacheBlend) = 1300
  assert(ph_rag.effective_prefill_tokens == 1300u);
}

void test_decode_hints_low_latency_1m_dual_gpu_and_agentic() {
  // 1. Rx7800XtLowLatency: MALL pin <= 52 MiB, RDNA3 WMMA threshold, Overlap, Entropy-Spec
  set_env_var("STRATA_SOTA_PROFILE", "rx7800xt_low_latency");
  SotaSessionHook hook(false);

  const SotaDecodeStepHint dh_wmma = hook.on_decode_step_hint(8192ULL, 16u, 0.3, 0.85, false, 68.0);
  assert(dh_wmma.active);
  assert(dh_wmma.invariants_ok);
  assert(dh_wmma.use_mallpin_moe);
  assert(dh_wmma.mall_pinned_bytes > 0ULL);
  assert(dh_wmma.mall_pinned_bytes <= kSotaSafeMallPinCapBytes);
  assert(dh_wmma.wmma_mode == SotaWmmaDispatchMode::Rdna3WmmaWave32);
  assert(dh_wmma.overlap_host_device_launch);
  assert(dh_wmma.spec_strategy == SotaSpecStrategy::EntropyAdaptiveLinear);
  assert(dh_wmma.target_draft_depth == 8u);

  const SotaDecodeStepHint dh_scalar = hook.on_decode_step_hint(8192ULL, 4u, 3.5, 0.15, false, 68.0);
  assert(dh_scalar.wmma_mode == SotaWmmaDispatchMode::ScalarValu);
  assert(dh_scalar.target_draft_depth == 2u);

  // 2. Rx7800Xt1MContext: Duo-Turbo-Quest + Pinned DDR5 tier (0-SSD PASS) + Split-KV
  set_env_var("STRATA_SOTA_PROFILE", "rx7800xt_1m_context");
  hook.refresh_from_env(false);
  const SotaDecodeStepHint dh_1m = hook.on_decode_step_hint(262144ULL, 1u, 1.0, 0.65, false, 70.0);
  assert(dh_1m.active);
  assert(dh_1m.invariants_ok);
  assert(dh_1m.zero_ssd_pass_enforced);
  assert(dh_1m.use_duo_turbo_quest);
  assert(!dh_1m.use_dual_gpu_kv_tier);
  assert(dh_1m.use_pinned_ddr5_tier);
  assert(dh_1m.split_kv_partitions > 1u);

  // 3. DualGpuDreamTeam28G with secondary GPU (RTX 3060 sm_86) + Thermal Sustain Governor
  set_env_var("STRATA_SOTA_PROFILE", "dual_gpu_dream_team_28g");
  hook.refresh_from_env(true);
  const SotaDecodeStepHint dh_dual = hook.on_decode_step_hint(262144ULL, 1u, 1.0, 0.65, false, 89.0);
  assert(dh_dual.active);
  assert(dh_dual.invariants_ok);
  assert(dh_dual.use_dual_gpu_kv_tier);
  assert(dh_dual.thermal_throttle_active);
  assert(dh_dual.primary_thermal_scale < 1.0);
  assert(dh_dual.primary_thermal_scale >= 0.5);

  // 4. AgenticToolCallJson: Grammar-Guided SpecTree
  set_env_var("STRATA_SOTA_PROFILE", "agentic_tool_call_json");
  hook.refresh_from_env(false);
  const SotaDecodeStepHint dh_gram = hook.on_decode_step_hint(4096ULL, 1u, 0.4, 0.8, true, 65.0);
  assert(dh_gram.active);
  assert(dh_gram.spec_strategy == SotaSpecStrategy::GrammarGuidedSpecTree);
  assert(dh_gram.enable_jump_forward);
  assert(dh_gram.enable_bitmask_pruning);
  assert(dh_gram.target_tree_width >= 2u);
}

void test_dynamic_env_toggle_and_autopilot() {
  SotaSessionHook hook;
  assert(!hook.any_hook_active());

  set_env_var("STRATA_SOTA_AUTOPILOT", "1");
  hook.refresh_from_env(false);
  assert(hook.any_hook_active());
  assert(hook.orchestrator().flags().autopilot);
  assert(hook.effective_flags().enabled_count() >= 26u);

  // Verify dynamic disable works (never static-const cached).
  set_env_var("STRATA_SOTA_AUTOPILOT", "0");
  hook.refresh_from_env(false);
  assert(!hook.any_hook_active());
  assert(hook.effective_flags().enabled_count() == 0u);
}

void test_dual_gpu_ready_banner_indicator() {
  set_env_var("STRATA_SOTA_PROFILE", "dual_gpu_dream_team_28g");

  SotaSessionHook single_gpu_hook(false);
  const std::string line_single = single_gpu_hook.format_banner_line("session");
  assert(line_single.find("dual_gpu_ready=0") != std::string::npos);

  SotaSessionHook dual_gpu_hook(true);
  const std::string line_dual = dual_gpu_hook.format_banner_line("session");
  assert(line_dual.find("dual_gpu_ready=1") != std::string::npos);
  assert(line_dual.find("RX7800XT(gfx1101)+RTX3060(sm_86)") != std::string::npos);
}

void test_process_wide_startup_banner_helper() {
  std::FILE* cap = std::tmpfile();
  assert(cap != nullptr);

  // Default OFF: returns false, 0 bytes emitted.
  assert(!sota_session_emit_startup_banner_if_active("session", false, cap));
  assert(read_tmpfile_all(cap).empty());

  // Enable profile: emits banner once and returns true.
  set_env_var("STRATA_SOTA_PROFILE", "rx7800xt_lora_boost");
  assert(sota_session_emit_startup_banner_if_active("session", false, cap));
  const std::string first_out = read_tmpfile_all(cap);
  assert(first_out.find("[strata-sota] ") == 0);
  assert(first_out.find("profile=rx7800xt_lora_boost") != std::string::npos);

  // Subsequent call in same process: fast-path returns false, no duplicate line.
  assert(!sota_session_emit_startup_banner_if_active("session", false, cap));
  assert(read_tmpfile_all(cap) == first_out);

  std::fclose(cap);
}


void test_adversarial_overflow_clamp_ub_and_nan_inputs() {
  // Regression #7: uint32_t overflow in chunked prefill scheduled_chunks
  set_env_var("STRATA_CHUNKED_PREFILL_SCHED", "1");
  SotaSessionHook hook(false);
  assert(hook.any_hook_active());

  const std::uint32_t huge_tokens = UINT32_MAX;
  const SotaPrefillHint ph = hook.on_prefill_hint(huge_tokens, 0u, 1u, 512u);
  assert(ph.active);
  assert(ph.use_chunked_prefill);
  assert(ph.chunk_size_tokens == 512u);
  // ceil(UINT32_MAX / 512) == 8388608 (previously wrapped to 0!)
  assert(ph.scheduled_chunks == 8388608u);

  // Regression #8: Eagle3DynamicTree std::clamp UB when max_tree_width <= 1
  clear_all_sota_session_test_envs();
  set_env_var("STRATA_EAGLE3_DYNAMIC_TREE", "1");
  hook.refresh_from_env(false);
  {
    SotaDecodeStepHintInput in;
    in.has_eagle3_draft_head = true;
    in.max_draft_depth = 4u;
    in.max_tree_width = 1u;  // previously caused std::clamp(..., 2u, 1u) UB!
    in.token_entropy_nats = std::numeric_limits<double>::quiet_NaN();
    in.recent_acceptance_rate = std::numeric_limits<double>::infinity();
    const SotaDecodeStepHint dh = hook.on_decode_step_hint(in);
    assert(dh.active);
    assert(dh.spec_strategy == SotaSpecStrategy::Eagle3DynamicTree);
    assert(dh.target_tree_width == 1u);
    assert(dh.target_draft_depth >= 1u && dh.target_draft_depth <= 4u);
  }
  {
    SotaDecodeStepHintInput in;
    in.has_eagle3_draft_head = true;
    in.max_draft_depth = 4u;
    in.max_tree_width = 0u;  // clamped to max_width=1 -> must not trigger UB
    const SotaDecodeStepHint dh = hook.on_decode_step_hint(in);
    assert(dh.active);
    assert(dh.target_tree_width == 1u);
  }

  // Regression #9: depth * 2u uint32_t wrap in GrammarGuidedSpecTree
  clear_all_sota_session_test_envs();
  set_env_var("STRATA_GRAMMAR_SPEC_TREE", "1");
  hook.refresh_from_env(false);
  {
    SotaDecodeStepHintInput in;
    in.grammar_constrained = true;
    in.token_entropy_nats = 0.2;
    in.recent_acceptance_rate = 0.9;  // depth_scale = 1.0 -> depth = 0x80000000u
    in.max_draft_depth = 0x80000000u;
    in.max_tree_width = 16u;
    const SotaDecodeStepHint dh = hook.on_decode_step_hint(in);
    assert(dh.active);
    assert(dh.spec_strategy == SotaSpecStrategy::GrammarGuidedSpecTree);
    assert(dh.target_draft_depth == 0x80000000u);
    // Previously depth * 2u wrapped to 0u -> target_tree_width became 0u!
    assert(dh.target_tree_width == 16u);
  }

  // Regression: NaN/Inf temperatures and oversized MALL pin budget (> 52 MiB)
  clear_all_sota_session_test_envs();
  set_env_var("STRATA_SOTA_PROFILE", "rx7800xt_low_latency");
  set_env_var("STRATA_THERMAL_SUSTAIN_GOV", "1");
  hook.refresh_from_env(false);
  {
    SotaDecodeStepHintInput in;
    in.mall_pin_budget_bytes = 256ULL * kSotaOrchMiB;  // Exceeds 52 MiB cap
    in.unique_experts_touched = 32u;
    in.expert_weight_bytes = 6ULL * kSotaOrchMiB;
    in.primary_gpu_temp_c = std::numeric_limits<double>::quiet_NaN();
    const SotaDecodeStepHint dh = hook.on_decode_step_hint(in);
    assert(dh.active);
    assert(dh.mall_pinned_bytes <= kSotaSafeMallPinCapBytes);
    assert(dh.mall_pinned_expert_count == 8u);  // floor(52 / 6) == 8
    assert(std::isfinite(dh.primary_thermal_scale));
  }
}

}  // namespace

int main() {
  RUN_TEST(test_default_off_zero_overhead_noop);
  RUN_TEST(test_active_profile_banner_and_log_once);
  RUN_TEST(test_hard_invariants_fail_closed);
  RUN_TEST(test_prefill_hints_chunked_radix_and_cacheblend);
  RUN_TEST(test_decode_hints_low_latency_1m_dual_gpu_and_agentic);
  RUN_TEST(test_dynamic_env_toggle_and_autopilot);
  RUN_TEST(test_dual_gpu_ready_banner_indicator);
  RUN_TEST(test_process_wide_startup_banner_helper);
  RUN_TEST(test_adversarial_overflow_clamp_ub_and_nan_inputs);

  std::cout << "ALL SOTA SESSION HOOK TESTS PASSED (" << g_tests_passed << "/"
            << g_tests_passed << ")\n";
  return 0;
}
