// engine/tests/sota_runtime_orchestrator_test.cpp
//
// Standalone C++20 unit test suite for Pack 22 Lane 9 + Pack 25 Lane 9:
// Unified SOTA Runtime Orchestrator & Zero-Overhead Hook Facade (Waves 1-6).

#include "strata/core/sota_inference_harvest.hpp"
#include "strata/core/sota_runtime_orchestrator.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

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

void clear_all_sota_test_envs() {
  static constexpr const char* kVars[] = {
      "STRATA_SOTA_AUTOPILOT",
      "STRATA_KV_FP8",
      "STRATA_HC_Q8",
      "STRATA_ALLOW_SSD_KV_SPILL",
      "STRATA_GDN_QUANT_UNSAFE",
      "STRATA_ZERO_SSD_PASS",
      "STRATA_GDN_LINEAR_ONLY",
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
      // Wave 5 (Pack 23)
      "STRATA_SINK_SOFTCAP_ATTN",
      "STRATA_SPEC_CASCADE_ROUTER",
      "STRATA_INCOHERENCE_DEQUANT",
      "STRATA_PLE_MALL_PREFETCH",
      "STRATA_SPEC_KV_COW_ROLLBACK",
      // Wave 6 (Pack 24)
      "STRATA_CASCADE_PREFIX_ATTN",
      "STRATA_SNAPKV_HEAVY_HITTER",
      "STRATA_PARALLEL_TREE_VERIFY",
      "STRATA_ZEN5_MALL_SHADOW_CACHE",
      "STRATA_ADAPTIVE_SOFTCAP_KV",
  };
  for (const char* v : kVars) {
    set_env_var(v, nullptr);
  }
}

int g_tests_passed = 0;

#define RUN_TEST(fn)                                          \
  do {                                                        \
    clear_all_sota_test_envs();                               \
    fn();                                                     \
    clear_all_sota_test_envs();                               \
    ++g_tests_passed;                                         \
    std::cout << "[PASS] " << #fn << "\n";                    \
  } while (false)

void test_zero_overhead_default_off_fast_path() {
  assert(!sota_autopilot_enabled());

  SotaRuntimeOrchestrator orch(SotaHardwareProfile::rx7800xt_single_gpu());
  assert(!orch.any_hook_active());
  assert(orch.flags().enabled_module_count() == 0u);
  assert(orch.flags().enabled_wave56_module_count() == 0u);
  assert(!orch.flags().any_wave56_active());

  const SotaHardInvariantReport inv = orch.verify_hard_invariants();
  assert(inv.ok);
  assert(inv.kv_fp8_zero_ok);
  assert(inv.hc_q8_zero_ok);
  assert(inv.zero_ssd_pass_ok);
  assert(inv.gdn_linear_only_ok);

  // All 5 planning hooks must preserve bit-exact baseline when OFF.
  SotaPrefillStageRequest preq;
  preq.prompt_tokens = 2048u;
  preq.radix_prefix_matched_tokens = 1024u;
  const auto pdec = orch.plan_prefill_stage(preq);
  assert(!pdec.hook_applied);
  assert(pdec.invariants_ok);
  assert(pdec.effective_prefill_tokens == 2048u);
  assert(pdec.scheduled_chunks == 1u);

  SotaKvResidencyRequest kreq;
  kreq.context_tokens = 32768ULL;
  const auto kdec = orch.plan_kv_residency_stage(kreq);
  assert(!kdec.hook_applied);
  assert(kdec.invariants_ok);
  assert(kdec.ssd_spill_bytes == 0ULL);

  SotaMoeVerifyRequest mreq;
  mreq.verify_token_rows = 32u;
  const auto mdec = orch.plan_moe_verify_stage(mreq);
  assert(!mdec.hook_applied);
  assert(mdec.wmma_mode == SotaWmmaDispatchMode::ScalarValu);

  SotaSpeculativeRequest sreq;
  sreq.grammar_constrained = true;
  const auto sdec = orch.plan_speculative_stage(sreq);
  assert(!sdec.hook_applied);
  assert(sdec.strategy == SotaSpecStrategy::BaselineNone);

  SotaHeteroDispatchRequest hreq;
  hreq.total_work_units = 100ULL;
  const auto hdec = orch.plan_hetero_dispatch_stage(hreq);
  assert(!hdec.hook_applied);
  assert(hdec.rx7800xt_work_units == 100ULL);
  assert(hdec.rtx3060_work_units == 0ULL);
  assert(hdec.zen5_work_units == 0ULL);
}

void test_dynamic_env_toggle_and_module_overrides() {
  assert(!sota_autopilot_enabled());

  // Non-"1" values must not enable autopilot.
  set_env_var("STRATA_SOTA_AUTOPILOT", "true");
  assert(!sota_autopilot_enabled());
  set_env_var("STRATA_SOTA_AUTOPILOT", "0");
  assert(!sota_autopilot_enabled());

  // Dynamic toggle ON -> verify never static-const cached.
  set_env_var("STRATA_SOTA_AUTOPILOT", "1");
  assert(sota_autopilot_enabled());

  SotaRuntimeOrchestrator orch;
  assert(orch.any_hook_active());
  assert(orch.flags().enabled_module_count() == SotaOrchestratorFlags::kTrackedModules);
  assert(orch.flags().enabled_wave56_module_count() ==
         SotaOrchestratorFlags::kWave56TrackedModules);

  // Explicit "0" on one module overrides autopilot for that module only.
  set_env_var("STRATA_CACHEBLEND_RAG", "0");
  orch.refresh_from_env();
  assert(orch.any_hook_active());
  assert(!orch.flags().cacheblend_rag);
  assert(orch.flags().radix_prefix_cache);
  assert(orch.flags().enabled_module_count() ==
         SotaOrchestratorFlags::kTrackedModules - 1u);

  // Dynamic toggle back OFF.
  set_env_var("STRATA_SOTA_AUTOPILOT", "0");
  set_env_var("STRATA_CACHEBLEND_RAG", nullptr);
  assert(!sota_autopilot_enabled());
  orch.refresh_from_env();
  assert(!orch.any_hook_active());
  assert(orch.flags().enabled_module_count() == 0u);

  // Individual module opt-in while autopilot is OFF.
  set_env_var("STRATA_MALLPIN_SPEC_MOE", "1");
  orch.refresh_from_env();
  assert(!sota_autopilot_enabled());
  assert(orch.any_hook_active());
  assert(orch.flags().mallpin_spec_moe);
  assert(orch.flags().any_moe_verify_active());
  assert(!orch.flags().any_prefill_active());
  assert(orch.flags().enabled_module_count() == 1u);
}

void test_hard_invariant_enforcement() {
  set_env_var("STRATA_SOTA_AUTOPILOT", "1");
  SotaRuntimeOrchestrator orch;
  assert(orch.any_hook_active());

  // Explicit 0s must pass.
  set_env_var("STRATA_KV_FP8", "0");
  set_env_var("STRATA_HC_Q8", "0");
  const auto pass_rep = orch.verify_hard_invariants();
  assert(pass_rep.ok);
  assert(pass_rep.violation_mask == 0u);
  assert(pass_rep.diagnostic_summary.find("PASS") != std::string::npos);

  // Reject STRATA_KV_FP8=1
  set_env_var("STRATA_KV_FP8", "1");
  const auto fp8_rep = orch.verify_hard_invariants();
  assert(!fp8_rep.ok);
  assert(!fp8_rep.kv_fp8_zero_ok);
  assert(fp8_rep.hc_q8_zero_ok);
  assert(fp8_rep.diagnostic_summary.find("STRATA_KV_FP8!=0") != std::string::npos);

  // Hooks fail-closed when STRATA_KV_FP8=1
  SotaPrefillStageRequest preq;
  preq.prompt_tokens = 2048u;
  preq.radix_prefix_matched_tokens = 512u;
  const auto pdec = orch.plan_prefill_stage(preq);
  assert(!pdec.invariants_ok);
  assert(!pdec.hook_applied);

  // Reject STRATA_HC_Q8=1
  set_env_var("STRATA_KV_FP8", "0");
  set_env_var("STRATA_HC_Q8", "1");
  const auto hcq8_rep = orch.verify_hard_invariants();
  assert(!hcq8_rep.ok);
  assert(hcq8_rep.kv_fp8_zero_ok);
  assert(!hcq8_rep.hc_q8_zero_ok);
  assert(hcq8_rep.diagnostic_summary.find("STRATA_HC_Q8!=0") != std::string::npos);

  SotaMoeVerifyRequest mreq;
  mreq.verify_token_rows = 32u;
  const auto mdec = orch.plan_moe_verify_stage(mreq);
  assert(!mdec.invariants_ok);
  assert(!mdec.hook_applied);

  // Reject 0-SSD PASS violation and GDN Linear-Only violation
  set_env_var("STRATA_HC_Q8", "0");
  const auto ssd_gdn_rep = orch.verify_hard_invariants(/*request_ssd_spill=*/true,
                                                       /*request_gdn_quant_or_evict=*/true);
  assert(!ssd_gdn_rep.ok);
  assert(!ssd_gdn_rep.zero_ssd_pass_ok);
  assert(!ssd_gdn_rep.gdn_linear_only_ok);

  SotaKvResidencyRequest bad_kreq;
  bad_kreq.context_tokens = 65536ULL;
  bad_kreq.request_ssd_spill = true;
  const auto bad_kdec = orch.plan_kv_residency_stage(bad_kreq);
  assert(!bad_kdec.invariants_ok);
  assert(!bad_kdec.hook_applied);
  assert(bad_kdec.ssd_spill_bytes == 0ULL);

  SotaKvResidencyRequest bad_gdn_req;
  bad_gdn_req.context_tokens = 65536ULL;
  bad_gdn_req.num_gdn_linear_layers = 18u;
  bad_gdn_req.request_gdn_quant_or_evict = true;
  const auto bad_gdn_dec = orch.plan_kv_residency_stage(bad_gdn_req);
  assert(!bad_gdn_dec.invariants_ok);
  assert(!bad_gdn_dec.hook_applied);
  assert(!bad_gdn_dec.gdn_linear_only_enforced);
}

void test_stage1_prefill_radix_cacheblend_chunked() {
  set_env_var("STRATA_SOTA_AUTOPILOT", "1");
  SotaRuntimeOrchestrator orch(SotaHardwareProfile::rx7800xt_single_gpu());

  SotaPrefillStageRequest req;
  req.prompt_tokens = 4096u;
  req.radix_prefix_matched_tokens = 1024u;
  req.rag_chunk_count = 4u;
  req.rag_reusable_tokens = 2000u;
  req.rag_hkvd_recompute_ratio = 0.15;
  req.active_decode_requests = 2u;
  req.max_chunk_budget_tokens = 512u;

  const auto dec = orch.plan_prefill_stage(req);
  assert(dec.hook_applied);
  assert(dec.invariants_ok);
  assert(dec.use_radix_prefix_reuse);
  assert(dec.reused_prefix_tokens == 1024u);
  assert(dec.use_cacheblend_rag_fusion);
  assert(dec.rag_recomputed_tokens == 300u);  // ceil(2000 * 0.15)
  // 4096 - 1024 (radix) - 1700 (cacheblend saved) = 1372 tokens left
  assert(dec.effective_prefill_tokens == 1372u);
  assert(dec.use_chunked_prefill);
  assert(dec.chunk_size_tokens == 512u);
  assert(dec.scheduled_chunks == 3u);  // ceil(1372 / 512)
  assert(dec.interleave_decode_slices);
}

void test_stage2_kv_residency_single_vs_dual_gpu() {
  set_env_var("STRATA_SOTA_AUTOPILOT", "1");

  // Long context (512K tokens) with hybrid GDN layers to exercise VRAM + DDR5 tiers.
  SotaKvResidencyRequest req;
  req.context_tokens = 524288ULL;
  req.num_attention_layers = 16u;
  req.num_gdn_linear_layers = 16u;
  req.kv_heads = 8u;
  req.head_dim = 128u;
  req.rx7800xt_available_kv_bytes = 4ULL * kSotaOrchGiB;
  req.rtx3060_available_kv_bytes = 6ULL * kSotaOrchGiB;
  req.pinned_ddr5_available_bytes = 16ULL * kSotaOrchGiB;
  req.retrieval_head_ratio = 0.25;

  // Single-GPU RX 7800 XT + Zen 5 DDR5
  SotaRuntimeOrchestrator single_orch(SotaHardwareProfile::rx7800xt_single_gpu());
  const auto sdec = single_orch.plan_kv_residency_stage(req);
  assert(sdec.hook_applied);
  assert(sdec.invariants_ok);
  assert(sdec.zero_ssd_pass_enforced);
  assert(sdec.gdn_linear_only_enforced);
  assert(sdec.use_duo_turbo_quest);
  assert(sdec.gdn_recurrent_state_bytes > 0ULL);
  assert(sdec.rx7800xt_hot_kv_bytes > 0ULL);
  assert(!sdec.use_dual_gpu_kv_tier);
  assert(sdec.rtx3060_warm_kv_bytes == 0ULL);
  assert(sdec.use_pinned_ddr5_tier);
  assert(sdec.pinned_ddr5_cold_kv_bytes > 0ULL);
  assert(sdec.ssd_spill_bytes == 0ULL);
  assert(sdec.fits_without_ssd);
  assert(sdec.active_tier_count == 2u);

  // Dual-GPU RX 7800 XT + RTX 3060 + Zen 5 DDR5
  SotaRuntimeOrchestrator dual_orch(SotaHardwareProfile::rx7800xt_rtx3060_dual_gpu());
  const auto ddec = dual_orch.plan_kv_residency_stage(req);
  assert(ddec.hook_applied);
  assert(ddec.invariants_ok);
  assert(ddec.use_dual_gpu_kv_tier);
  assert(ddec.rtx3060_warm_kv_bytes > 0ULL);
  assert(ddec.pinned_ddr5_cold_kv_bytes < sdec.pinned_ddr5_cold_kv_bytes);
  assert(ddec.ssd_spill_bytes == 0ULL);
  assert(ddec.fits_without_ssd);
  assert(ddec.active_tier_count >= 2u);
}

void test_stage3_moe_verify_mallpin_wmma_zen5() {
  set_env_var("STRATA_SOTA_AUTOPILOT", "1");

  // Single-GPU RX 7800 XT
  SotaRuntimeOrchestrator single_orch(SotaHardwareProfile::rx7800xt_single_gpu());

  SotaMoeVerifyRequest decode_req;
  decode_req.verify_token_rows = 4u;  // < 16 -> ScalarValu
  decode_req.unique_experts_touched = 12u;
  decode_req.expert_weight_bytes = 6ULL * kSotaOrchMiB;
  decode_req.mall_pin_budget_bytes = 64ULL * kSotaOrchMiB;  // must clamp to 52 MiB!
  decode_req.cold_cpu_experts = 12u;

  const auto dec_small = single_orch.plan_moe_verify_stage(decode_req);
  assert(dec_small.hook_applied);
  assert(dec_small.use_mallpin_moe);
  assert(dec_small.mall_pinned_bytes <= kSotaSafeMallPinCapBytes);
  assert(dec_small.mall_pinned_expert_count == 8u);  // floor(52 / 6) = 8
  assert(dec_small.wmma_mode == SotaWmmaDispatchMode::ScalarValu);
  assert(!dec_small.use_rtx3060_cold_spill);
  assert(dec_small.rtx3060_spilled_experts == 0u);
  assert(dec_small.zen5_overlap_expert_cap == kSotaZen5DefaultCores);
  assert(dec_small.zen5_threads_assigned == kSotaZen5DefaultCores);

  // Speculative verify batch M=32 -> RDNA3 Wave32 WMMA
  SotaMoeVerifyRequest verify_req = decode_req;
  verify_req.verify_token_rows = 32u;
  const auto dec_wmma = single_orch.plan_moe_verify_stage(verify_req);
  assert(dec_wmma.wmma_mode == SotaWmmaDispatchMode::Rdna3WmmaWave32);

  // Dual-GPU RX 7800 XT + RTX 3060: cold experts spill to RTX 3060 first
  SotaRuntimeOrchestrator dual_orch(SotaHardwareProfile::rx7800xt_rtx3060_dual_gpu());
  verify_req.rtx3060_spill_budget_bytes = 60ULL * kSotaOrchMiB;  // fits 10 experts
  const auto dec_dual = dual_orch.plan_moe_verify_stage(verify_req);
  assert(dec_dual.use_rtx3060_cold_spill);
  assert(dec_dual.rtx3060_spilled_experts == 10u);
  assert(dec_dual.zen5_overlap_expert_cap == 2u);
  assert(dec_dual.zen5_threads_assigned == 2u);
}

void test_stage4_speculative_entropy_and_strategy() {
  set_env_var("STRATA_SOTA_AUTOPILOT", "1");
  SotaRuntimeOrchestrator orch;

  // Grammar-constrained low entropy -> GrammarGuidedSpecTree, deep draft
  SotaSpeculativeRequest gram_req;
  gram_req.token_entropy_nats = 0.25;
  gram_req.recent_acceptance_rate = 0.85;
  gram_req.grammar_constrained = true;
  gram_req.has_eagle3_draft_head = true;
  gram_req.max_draft_depth = 8u;
  gram_req.max_tree_width = 16u;
  const auto gdec = orch.plan_speculative_stage(gram_req);
  assert(gdec.hook_applied);
  assert(gdec.strategy == SotaSpecStrategy::GrammarGuidedSpecTree);
  assert(gdec.target_draft_depth == 8u);
  assert(gdec.enable_jump_forward);
  assert(gdec.enable_bitmask_pruning);

  // Unconstrained + EAGLE-3 head + high entropy -> shallow EAGLE-3 tree
  SotaSpeculativeRequest e3_req;
  e3_req.token_entropy_nats = 3.2;
  e3_req.recent_acceptance_rate = 0.30;
  e3_req.grammar_constrained = false;
  e3_req.has_eagle3_draft_head = true;
  e3_req.max_draft_depth = 8u;
  e3_req.max_tree_width = 16u;
  const auto e3dec = orch.plan_speculative_stage(e3_req);
  assert(e3dec.hook_applied);
  assert(e3dec.strategy == SotaSpecStrategy::Eagle3DynamicTree);
  assert(e3dec.target_draft_depth <= 2u);
  assert(e3dec.target_draft_depth < gdec.target_draft_depth);

  // No EAGLE-3, Lookahead N-gram hit -> LookaheadNgram
  SotaSpeculativeRequest la_req;
  la_req.token_entropy_nats = 0.8;
  la_req.recent_acceptance_rate = 0.6;
  la_req.has_lookahead_ngram_hit = true;
  const auto ladec = orch.plan_speculative_stage(la_req);
  assert(ladec.hook_applied);
  assert(ladec.strategy == SotaSpecStrategy::LookaheadNgram);

  // Fallback to EntropyAdaptiveLinear
  SotaSpeculativeRequest lin_req;
  lin_req.token_entropy_nats = 0.4;
  lin_req.recent_acceptance_rate = 0.8;
  const auto lindec = orch.plan_speculative_stage(lin_req);
  assert(lindec.hook_applied);
  assert(lindec.strategy == SotaSpecStrategy::EntropyAdaptiveLinear);
  assert(lindec.target_tree_width == 1u);
}

void test_stage5_hetero_dispatch_single_dual_and_thermal() {
  set_env_var("STRATA_SOTA_AUTOPILOT", "1");

  SotaHeteroDispatchRequest req;
  req.total_work_units = 1000ULL;
  req.kv_seq_len = 16384u;
  req.num_kv_heads = 8u;
  req.rx7800xt_temp_c = 68.0;
  req.rtx3060_temp_c = 62.0;

  // Single-GPU RX 7800 XT + Zen 5
  SotaRuntimeOrchestrator single_orch(SotaHardwareProfile::rx7800xt_single_gpu());
  const auto sdec = single_orch.plan_hetero_dispatch_stage(req);
  assert(sdec.hook_applied);
  assert(!sdec.thermal_throttle_active);
  assert(sdec.rtx3060_work_units == 0ULL);
  assert(sdec.rx7800xt_work_units + sdec.zen5_work_units == req.total_work_units);
  assert(sdec.rx7800xt_work_units > sdec.zen5_work_units);
  assert(sdec.split_kv_partitions_rx7800xt > 1u);
  assert(sdec.split_kv_partitions_rtx3060 == 0u);
  assert(sdec.overlap_host_device_launch);

  // Dual-GPU RX 7800 XT + RTX 3060 + Zen 5 (cool)
  SotaRuntimeOrchestrator dual_orch(SotaHardwareProfile::rx7800xt_rtx3060_dual_gpu());
  const auto ddec = dual_orch.plan_hetero_dispatch_stage(req);
  assert(ddec.hook_applied);
  assert(!ddec.thermal_throttle_active);
  assert(ddec.rtx3060_work_units > 0ULL);
  assert(ddec.rx7800xt_work_units + ddec.rtx3060_work_units + ddec.zen5_work_units ==
         req.total_work_units);
  assert(ddec.split_kv_partitions_rx7800xt > 1u);
  assert(ddec.split_kv_partitions_rtx3060 > 1u);

  // Thermal-Sustain governor: RX 7800 XT hot (92C > 88C limit) shifts work off RX 7800 XT
  SotaHeteroDispatchRequest hot_req = req;
  hot_req.rx7800xt_temp_c = 92.0;
  const auto hot_dec = dual_orch.plan_hetero_dispatch_stage(hot_req);
  assert(hot_dec.thermal_throttle_active);
  assert(hot_dec.rx7800xt_thermal_scale < 0.75);
  assert(hot_dec.rx7800xt_work_units < ddec.rx7800xt_work_units);
  assert(hot_dec.rtx3060_work_units > ddec.rtx3060_work_units);
  assert(hot_dec.rx7800xt_work_units + hot_dec.rtx3060_work_units +
             hot_dec.zen5_work_units ==
         hot_req.total_work_units);
}

void test_stage6_telemetry_summary_output() {
  // Default OFF single-GPU
  SotaRuntimeOrchestrator single_off(SotaHardwareProfile::rx7800xt_single_gpu());
  const std::string s_off = single_off.format_runtime_telemetry_summary();
  assert(s_off.find("autopilot=OFF") != std::string::npos);
  assert(s_off.find("active=NO") != std::string::npos);
  assert(s_off.find("modules=0/36") != std::string::npos);
  assert(s_off.find("wave56=0/10") != std::string::npos);
  assert(s_off.find("RX7800XT(gfx1101)") != std::string::npos);
  assert(s_off.find("mall_cap=52MiB") != std::string::npos);
  assert(s_off.find("PASS(") != std::string::npos);

  // Autopilot ON dual-GPU
  set_env_var("STRATA_SOTA_AUTOPILOT", "1");
  SotaRuntimeOrchestrator dual_on(SotaHardwareProfile::rx7800xt_rtx3060_dual_gpu());
  const std::string s_dual = dual_on.format_runtime_telemetry_summary();
  assert(s_dual.find("autopilot=ON") != std::string::npos);
  assert(s_dual.find("active=YES") != std::string::npos);
  assert(s_dual.find("modules=36/36") != std::string::npos);
  assert(s_dual.find("wave56=10/10") != std::string::npos);
  assert(s_dual.find("RX7800XT(gfx1101)+RTX3060(sm_86)") != std::string::npos);
  assert(s_dual.find("PASS(") != std::string::npos);

  // Invariant failure reflected in telemetry summary
  set_env_var("STRATA_KV_FP8", "1");
  const std::string s_fail = dual_on.format_runtime_telemetry_summary();
  assert(s_fail.find("FAIL(") != std::string::npos);
  assert(s_fail.find("STRATA_KV_FP8!=0") != std::string::npos);
}

void test_coexistence_with_sota_inference_harvest() {
  // Ensures zero ODR/symbol collisions when both headers are included together.
  const auto harvest = SotaInferenceHarvestFlags::from_env();
  const auto orch_flags = SotaOrchestratorFlags::from_env();
  assert(harvest.enabled_count() == 0u);
  assert(orch_flags.enabled_module_count() == 0u);
}

void test_adversarial_overflow_and_ub_edges() {
  set_env_var("STRATA_SOTA_AUTOPILOT", "1");
  SotaRuntimeOrchestrator dual_orch(SotaHardwareProfile::rx7800xt_rtx3060_dual_gpu());

  // 1. Prefill chunk count near UINT32_MAX must not overflow to 0 chunks.
  SotaPrefillStageRequest huge_preq;
  huge_preq.prompt_tokens = UINT32_MAX;
  huge_preq.max_chunk_budget_tokens = 512u;
  const auto pdec = dual_orch.plan_prefill_stage(huge_preq);
  assert(pdec.use_chunked_prefill);
  assert(pdec.scheduled_chunks == 1u + (UINT32_MAX - 1u) / 512u);

  // 2. KV residency with saturated tok_heads_layers == UINT64_MAX and ret_ratio=1.0
  // must not invoke double-to-uint64 UB or falsely report fits_without_ssd.
  SotaKvResidencyRequest huge_kreq;
  huge_kreq.context_tokens = UINT64_MAX;
  huge_kreq.num_attention_layers = 32u;
  huge_kreq.kv_heads = 8u;
  huge_kreq.head_dim = 128u;
  huge_kreq.retrieval_head_ratio = 1.0;
  const auto kdec = dual_orch.plan_kv_residency_stage(huge_kreq);
  assert(kdec.hook_applied);
  assert(!kdec.fits_without_ssd);
  assert(kdec.ssd_spill_bytes == 0ULL);

  // 3. Speculative EAGLE-3 with max_tree_width == 0 or 1 must not trigger std::clamp(2, 1) UB.
  SotaSpeculativeRequest tiny_e3;
  tiny_e3.has_eagle3_draft_head = true;
  tiny_e3.max_draft_depth = 4u;
  tiny_e3.max_tree_width = 1u;
  const auto sdec1 = dual_orch.plan_speculative_stage(tiny_e3);
  assert(sdec1.strategy == SotaSpecStrategy::Eagle3DynamicTree);
  assert(sdec1.target_tree_width == 1u);

  tiny_e3.max_tree_width = 0u;
  const auto sdec0 = dual_orch.plan_speculative_stage(tiny_e3);
  assert(sdec0.strategy == SotaSpecStrategy::Eagle3DynamicTree);
  assert(sdec0.target_tree_width == 1u);

  // 4. Grammar-guided spec with huge max_draft_depth must not overflow depth * 2u.
  SotaSpeculativeRequest huge_gram;
  huge_gram.grammar_constrained = true;
  huge_gram.token_entropy_nats = 0.1;
  huge_gram.recent_acceptance_rate = 0.9;
  huge_gram.max_draft_depth = UINT32_MAX;
  huge_gram.max_tree_width = UINT32_MAX;
  const auto gdec = dual_orch.plan_speculative_stage(huge_gram);
  assert(gdec.strategy == SotaSpecStrategy::GrammarGuidedSpecTree);
  assert(gdec.target_tree_width == UINT32_MAX);

  // 5. Hetero dispatch with total_work_units == UINT64_MAX and huge kv_heads
  // must preserve exact work conservation with zero overflow/underflow.
  SotaHeteroDispatchRequest huge_hreq;
  huge_hreq.total_work_units = UINT64_MAX;
  huge_hreq.kv_seq_len = 16384u;
  huge_hreq.num_kv_heads = UINT32_MAX;
  const auto hdec = dual_orch.plan_hetero_dispatch_stage(huge_hreq);
  assert(hdec.hook_applied);
  assert(hdec.split_kv_partitions_rx7800xt == 1u);
  assert(hdec.rx7800xt_work_units <= UINT64_MAX - hdec.rtx3060_work_units);
  assert(hdec.rx7800xt_work_units + hdec.rtx3060_work_units <=
         UINT64_MAX - hdec.zen5_work_units);
  assert(hdec.rx7800xt_work_units + hdec.rtx3060_work_units + hdec.zen5_work_units ==
         UINT64_MAX);
}

// ============================================================================
// Pack 25 Lane 9: Wave 5 & Wave 6 Tracking, Routing & Conflict Resolution Tests
// ============================================================================

void test_wave56_dynamic_env_toggles_and_overrides() {
  struct Wave56Entry {
    const char* env_name;
    bool SotaOrchestratorFlags::*field;
  };
  static constexpr Wave56Entry kWave56Vars[] = {
      {"STRATA_SINK_SOFTCAP_ATTN", &SotaOrchestratorFlags::sink_softcap_attn},
      {"STRATA_SPEC_CASCADE_ROUTER", &SotaOrchestratorFlags::spec_cascade_router},
      {"STRATA_INCOHERENCE_DEQUANT", &SotaOrchestratorFlags::incoherence_dequant},
      {"STRATA_PLE_MALL_PREFETCH", &SotaOrchestratorFlags::ple_mall_prefetch},
      {"STRATA_SPEC_KV_COW_ROLLBACK", &SotaOrchestratorFlags::spec_kv_cow_rollback},
      {"STRATA_CASCADE_PREFIX_ATTN", &SotaOrchestratorFlags::cascade_prefix_attn},
      {"STRATA_SNAPKV_HEAVY_HITTER", &SotaOrchestratorFlags::snapkv_heavy_hitter},
      {"STRATA_PARALLEL_TREE_VERIFY", &SotaOrchestratorFlags::parallel_tree_verify},
      {"STRATA_ZEN5_MALL_SHADOW_CACHE", &SotaOrchestratorFlags::zen5_mall_shadow_cache},
      {"STRATA_ADAPTIVE_SOFTCAP_KV", &SotaOrchestratorFlags::adaptive_softcap_kv},
  };

  SotaRuntimeOrchestrator orch;
  assert(!orch.any_hook_active());
  assert(orch.flags().enabled_wave56_module_count() == 0u);

  // Each of the 10 Wave 5-6 flags toggles dynamically (exact "1" only).
  for (const auto& entry : kWave56Vars) {
    set_env_var(entry.env_name, "true");
    orch.refresh_from_env();
    assert(!(orch.flags().*(entry.field)));
    assert(orch.flags().enabled_wave56_module_count() == 0u);

    set_env_var(entry.env_name, "1");
    orch.refresh_from_env();
    assert(orch.any_hook_active());
    assert(orch.flags().*(entry.field));
    assert(orch.flags().any_wave56_active());
    assert(orch.flags().enabled_wave56_module_count() == 1u);
    assert(orch.flags().enabled_module_count() == 1u);

    set_env_var(entry.env_name, "0");
    orch.refresh_from_env();
    assert(!(orch.flags().*(entry.field)));
    assert(!orch.any_hook_active());
    set_env_var(entry.env_name, nullptr);
  }

  // Autopilot enables all 10 Wave 5-6 modules, and explicit "0" overrides each.
  set_env_var("STRATA_SOTA_AUTOPILOT", "1");
  orch.refresh_from_env();
  assert(orch.flags().enabled_module_count() == 36u);
  assert(orch.flags().enabled_wave56_module_count() == 10u);

  set_env_var("STRATA_SNAPKV_HEAVY_HITTER", "0");
  set_env_var("STRATA_ZEN5_MALL_SHADOW_CACHE", "0");
  orch.refresh_from_env();
  assert(!orch.flags().snapkv_heavy_hitter);
  assert(!orch.flags().zen5_mall_shadow_cache);
  assert(orch.flags().enabled_wave56_module_count() == 8u);
  assert(orch.flags().enabled_module_count() == 34u);
}

void test_wave56_gdn_linear_only_bypass() {
  set_env_var("STRATA_CASCADE_PREFIX_ATTN", "1");
  set_env_var("STRATA_SNAPKV_HEAVY_HITTER", "1");
  set_env_var("STRATA_ADAPTIVE_SOFTCAP_KV", "1");
  set_env_var("STRATA_SINK_SOFTCAP_ATTN", "1");

  SotaRuntimeOrchestrator orch(SotaHardwareProfile::rx7800xt_single_gpu());
  assert(orch.any_hook_active());
  assert(orch.flags().enabled_wave56_module_count() == 4u);

  // 1. Stage 1 Cascade Prefix Attention: bypassed on GDN linear layer, active on Softmax layer.
  SotaPrefillStageRequest gdn_preq;
  gdn_preq.prompt_tokens = 2048u;
  gdn_preq.cascade_shared_prefix_tokens = 1024u;
  gdn_preq.cascade_batch_cohort_size = 4u;
  gdn_preq.is_gdn_linear_layer = true;
  const auto gdn_pdec = orch.plan_prefill_stage(gdn_preq);
  assert(gdn_pdec.invariants_ok);
  assert(!gdn_pdec.use_cascade_prefix_attn);
  assert(gdn_pdec.cascade_prefix_bypassed_gdn);
  assert(gdn_pdec.cascade_shared_prefix_tokens == 0u);

  SotaPrefillStageRequest attn_preq = gdn_preq;
  attn_preq.is_gdn_linear_layer = false;
  const auto attn_pdec = orch.plan_prefill_stage(attn_preq);
  assert(attn_pdec.invariants_ok);
  assert(attn_pdec.hook_applied);
  assert(attn_pdec.use_cascade_prefix_attn);
  assert(!attn_pdec.cascade_prefix_bypassed_gdn);
  assert(attn_pdec.cascade_shared_prefix_tokens == 1024u);

  // 2. Stage 2 SnapKV & Adaptive-Softcap-KV: strictly bypassed on GDN linear layer.
  SotaKvResidencyRequest gdn_kreq;
  gdn_kreq.context_tokens = 65536ULL;
  gdn_kreq.num_attention_layers = 0u;
  gdn_kreq.num_gdn_linear_layers = 24u;
  gdn_kreq.is_gdn_linear_layer = true;
  gdn_kreq.snapkv_target_budget_tokens = 8192ULL;
  gdn_kreq.attn_logit_softcap = 50.0f;
  const auto gdn_kdec = orch.plan_kv_residency_stage(gdn_kreq);
  assert(gdn_kdec.invariants_ok);
  assert(gdn_kdec.gdn_linear_only_enforced);
  assert(!gdn_kdec.use_snapkv_heavy_hitter);
  assert(!gdn_kdec.use_adaptive_softcap_kv);
  assert(!gdn_kdec.use_sink_softcap_attn);
  assert(gdn_kdec.snapkv_bypassed_gdn);
  assert(gdn_kdec.adaptive_softcap_kv_bypassed_gdn);
  assert(gdn_kdec.gdn_recurrent_state_bytes > 0ULL);

  // On Softmax attention layers, SnapKV + Adaptive-Softcap-KV + Sink-Softcap all activate.
  SotaKvResidencyRequest attn_kreq;
  attn_kreq.context_tokens = 65536ULL;
  attn_kreq.num_attention_layers = 24u;
  attn_kreq.num_gdn_linear_layers = 0u;
  attn_kreq.is_gdn_linear_layer = false;
  attn_kreq.snapkv_target_budget_tokens = 8192ULL;
  attn_kreq.attn_logit_softcap = 50.0f;
  attn_kreq.use_virtual_attn_sink = true;
  const auto attn_kdec = orch.plan_kv_residency_stage(attn_kreq);
  assert(attn_kdec.invariants_ok);
  assert(attn_kdec.hook_applied);
  assert(attn_kdec.use_snapkv_heavy_hitter);
  assert(attn_kdec.snapkv_retained_tokens == 8192ULL);
  assert(attn_kdec.use_adaptive_softcap_kv);
  assert(attn_kdec.use_sink_softcap_attn);
  assert(!attn_kdec.snapkv_bypassed_gdn);
  assert(!attn_kdec.adaptive_softcap_kv_bypassed_gdn);

  // 3. Unified conflict resolver reports all 3 GDN Linear-Only bypasses together.
  SotaWave56ArbitrationRequest arb;
  arb.is_gdn_linear_layer = true;
  const auto rep = orch.resolve_wave56_conflicts(arb);
  assert(rep.invariants_ok);
  assert(rep.snapkv_bypassed_gdn);
  assert(rep.cascade_prefix_bypassed_gdn);
  assert(rep.adaptive_softcap_kv_bypassed_gdn);
}

void test_wave56_mall_52mib_budget_sharing() {
  set_env_var("STRATA_MALLPIN_SPEC_MOE", "1");
  set_env_var("STRATA_PLE_MALL_PREFETCH", "1");
  set_env_var("STRATA_ZEN5_MALL_SHADOW_CACHE", "1");

  SotaRuntimeOrchestrator orch(SotaHardwareProfile::rx7800xt_single_gpu());

  // 1. Contention across MallPin-MoE (48 MiB) + PLE (20 MiB) + Zen5 Shadow (20 MiB)
  //    must share the strict 52 MiB RX 7800 XT MALL cap with zero overshoot.
  SotaMoeVerifyRequest mreq;
  mreq.verify_token_rows = 16u;
  mreq.unique_experts_touched = 8u;
  mreq.expert_weight_bytes = 6ULL * kSotaOrchMiB;         // 48 MiB requested
  mreq.mall_pin_budget_bytes = 64ULL * kSotaOrchMiB;      // must clamp to 52 MiB
  mreq.ple_mall_requested_bytes = 20ULL * kSotaOrchMiB;
  mreq.zen5_shadow_mall_requested_bytes = 20ULL * kSotaOrchMiB;

  const auto mdec = orch.plan_moe_verify_stage(mreq);
  assert(mdec.invariants_ok);
  assert(mdec.hook_applied);
  assert(mdec.mall_budget_arbitrated);
  assert(mdec.use_mallpin_moe);
  assert(mdec.use_ple_mall_prefetch);
  assert(mdec.use_zen5_mall_shadow_cache);
  assert(mdec.ple_mall_allocated_bytes == 13ULL * kSotaOrchMiB);
  assert(mdec.zen5_shadow_mall_allocated_bytes == 13ULL * kSotaOrchMiB);
  assert(mdec.mall_pinned_expert_count == 4u);  // floor(26 / 6) = 4 experts = 24 MiB
  assert(mdec.mall_pinned_bytes == 24ULL * kSotaOrchMiB);
  assert(mdec.total_mall_allocated_bytes == 50ULL * kSotaOrchMiB);
  assert(mdec.total_mall_allocated_bytes <= kSotaSafeMallPinCapBytes);

  // 2. Only PLE + Zen5 Shadow contending (MoE disabled): splits full 52 MiB cleanly.
  set_env_var("STRATA_MALLPIN_SPEC_MOE", "0");
  orch.refresh_from_env();
  SotaWave56ArbitrationRequest arb;
  arb.mall_cap_override_bytes = 128ULL * kSotaOrchMiB;  // clamped to 52 MiB
  arb.ple_mall_requested_bytes = 30ULL * kSotaOrchMiB;
  arb.zen5_shadow_mall_requested_bytes = 30ULL * kSotaOrchMiB;
  const auto rep = orch.resolve_wave56_conflicts(arb);
  assert(rep.invariants_ok);
  assert(rep.mall_budget_arbitrated);
  assert(rep.effective_mall_cap_bytes == kSotaSafeMallPinCapBytes);
  assert(rep.moe_mall_allocated_bytes == 0ULL);
  assert(rep.ple_mall_allocated_bytes == 26ULL * kSotaOrchMiB);
  assert(rep.zen5_shadow_mall_allocated_bytes == 26ULL * kSotaOrchMiB);
  assert(rep.total_mall_allocated_bytes == kSotaSafeMallPinCapBytes);

  // 3. Adversarial overflow edge: UINT64_MAX requests must never wrap or exceed 52 MiB.
  SotaWave56ArbitrationRequest huge_arb;
  huge_arb.ple_mall_requested_bytes = UINT64_MAX;
  huge_arb.zen5_shadow_mall_requested_bytes = UINT64_MAX;
  const auto huge_rep = orch.resolve_wave56_conflicts(huge_arb);
  assert(huge_rep.invariants_ok);
  assert(huge_rep.total_mall_allocated_bytes <= kSotaSafeMallPinCapBytes);
  assert(huge_rep.ple_mall_allocated_bytes > 0ULL);
  assert(huge_rep.zen5_shadow_mall_allocated_bytes > 0ULL);
}

void test_wave56_fp8_rejection_incoherence_and_adaptive_kv() {
  set_env_var("STRATA_INCOHERENCE_DEQUANT", "1");
  set_env_var("STRATA_ADAPTIVE_SOFTCAP_KV", "1");

  SotaRuntimeOrchestrator orch(SotaHardwareProfile::rx7800xt_single_gpu());

  // 1. Valid 3-bit incoherence dequant succeeds when FP8 is OFF.
  SotaMoeVerifyRequest ok_mreq;
  ok_mreq.incoherence_weight_bits = 3u;
  ok_mreq.request_fp8_dequant = false;
  const auto ok_mdec = orch.plan_moe_verify_stage(ok_mreq);
  assert(ok_mdec.invariants_ok);
  assert(ok_mdec.hook_applied);
  assert(ok_mdec.use_incoherence_dequant);
  assert(!ok_mdec.fp8_dequant_rejected);

  // 2. Request-level FP8 dequant is strictly rejected (fail-closed).
  SotaMoeVerifyRequest bad_mreq = ok_mreq;
  bad_mreq.request_fp8_dequant = true;
  const auto bad_mdec = orch.plan_moe_verify_stage(bad_mreq);
  assert(!bad_mdec.invariants_ok);
  assert(!bad_mdec.hook_applied);
  assert(!bad_mdec.use_incoherence_dequant);
  assert(bad_mdec.fp8_dequant_rejected);

  // 3. Request-level FP8 KV for Adaptive-Softcap-KV is strictly rejected (fail-closed).
  SotaKvResidencyRequest bad_kreq;
  bad_kreq.context_tokens = 32768ULL;
  bad_kreq.request_fp8_kv = true;
  const auto bad_kdec = orch.plan_kv_residency_stage(bad_kreq);
  assert(!bad_kdec.invariants_ok);
  assert(!bad_kdec.hook_applied);
  assert(!bad_kdec.use_adaptive_softcap_kv);
  assert(bad_kdec.fp8_kv_rejected);

  // 4. Env-level STRATA_KV_FP8=1 rejects BOTH incoherence_dequant and adaptive_softcap_kv.
  set_env_var("STRATA_KV_FP8", "1");
  SotaWave56ArbitrationRequest arb;
  const auto fp8_rep = orch.resolve_wave56_conflicts(arb);
  assert(!fp8_rep.invariants_ok);
  assert(fp8_rep.fp8_rejected_incoherence_dequant);
  assert(fp8_rep.fp8_rejected_adaptive_softcap_kv);
}

void test_wave56_speculative_cascade_cow_and_parallel_tree_verify() {
  set_env_var("STRATA_SPEC_CASCADE_ROUTER", "1");
  set_env_var("STRATA_SPEC_KV_COW_ROLLBACK", "1");
  set_env_var("STRATA_PARALLEL_TREE_VERIFY", "1");
  set_env_var("STRATA_ZEN5_MALL_SHADOW_CACHE", "1");

  SotaRuntimeOrchestrator orch(SotaHardwareProfile::rx7800xt_single_gpu());

  // 1. Tier 0 Zero-Cost N-gram hit -> CoW rollback + Wave32 parallel tree verify.
  SotaSpeculativeRequest t0_req;
  t0_req.has_lookahead_ngram_hit = true;
  t0_req.verify_tree_nodes = 16u;
  const auto t0_dec = orch.plan_speculative_stage(t0_req);
  assert(t0_dec.invariants_ok);
  assert(t0_dec.hook_applied);
  assert(t0_dec.use_spec_cascade_router);
  assert(t0_dec.cascade_tier == SotaSpecCascadeTier::Tier0ZeroCostNgram);
  assert(t0_dec.use_spec_kv_cow_rollback);
  assert(t0_dec.use_parallel_tree_verify);
  assert(t0_dec.parallel_verify_wave_lanes == 32u);

  // 2. Tier 1 Fast MTP/EAGLE-3 with good speedup (> 1.05).
  SotaSpeculativeRequest t1_req;
  t1_req.has_eagle3_draft_head = true;
  t1_req.cascade_expected_speedup = 1.65;
  t1_req.verify_tree_nodes = 32u;
  const auto t1_dec = orch.plan_speculative_stage(t1_req);
  assert(t1_dec.use_spec_cascade_router);
  assert(t1_dec.cascade_tier == SotaSpecCascadeTier::Tier1FastMtpEagle);
  assert(t1_dec.use_spec_kv_cow_rollback);
  assert(t1_dec.use_parallel_tree_verify);

  // 3. Tier 2 Direct Autoregressive demotion when expected speedup < 1.05.
  SotaSpeculativeRequest t2_req;
  t2_req.has_eagle3_draft_head = true;
  t2_req.cascade_expected_speedup = 0.92;
  t2_req.verify_tree_nodes = 0u;
  const auto t2_dec = orch.plan_speculative_stage(t2_req);
  assert(t2_dec.use_spec_cascade_router);
  assert(t2_dec.cascade_tier == SotaSpecCascadeTier::Tier2DirectAutoregressive);
  assert(t2_dec.target_draft_depth == 0u);
  assert(!t2_dec.use_spec_kv_cow_rollback);
  assert(!t2_dec.use_parallel_tree_verify);

  // 4. Parallel tree verify rejects >64-node trees safely.
  SotaSpeculativeRequest big_tree_req = t1_req;
  big_tree_req.verify_tree_nodes = 65u;
  const auto big_dec = orch.plan_speculative_stage(big_tree_req);
  assert(!big_dec.use_parallel_tree_verify);
  assert(big_dec.parallel_verify_wave_lanes == 0u);

  // 5. Stage 5 Hetero Dispatch surfaces Zen5-MALL-ShadowCache clean-mirror flag.
  SotaHeteroDispatchRequest hreq;
  hreq.total_work_units = 64ULL;
  const auto hdec = orch.plan_hetero_dispatch_stage(hreq);
  assert(hdec.invariants_ok);
  assert(hdec.hook_applied);
  assert(hdec.use_zen5_mall_shadow_cache);

  // 6. Telemetry summary reflects partial Wave 5-6 activation cleanly.
  const std::string summary = orch.format_runtime_telemetry_summary();
  assert(summary.find("modules=4/36") != std::string::npos);
  assert(summary.find("wave56=4/10") != std::string::npos);
  assert(summary.find("PASS(KV_FP8=0, HC_Q8=0, 0-SSD_PASS, GDN_LINEAR_ONLY)") !=
         std::string::npos);
}

}  // namespace

int main() {
  RUN_TEST(test_zero_overhead_default_off_fast_path);
  RUN_TEST(test_dynamic_env_toggle_and_module_overrides);
  RUN_TEST(test_hard_invariant_enforcement);
  RUN_TEST(test_stage1_prefill_radix_cacheblend_chunked);
  RUN_TEST(test_stage2_kv_residency_single_vs_dual_gpu);
  RUN_TEST(test_stage3_moe_verify_mallpin_wmma_zen5);
  RUN_TEST(test_stage4_speculative_entropy_and_strategy);
  RUN_TEST(test_stage5_hetero_dispatch_single_dual_and_thermal);
  RUN_TEST(test_stage6_telemetry_summary_output);
  RUN_TEST(test_coexistence_with_sota_inference_harvest);
  RUN_TEST(test_adversarial_overflow_and_ub_edges);
  RUN_TEST(test_wave56_dynamic_env_toggles_and_overrides);
  RUN_TEST(test_wave56_gdn_linear_only_bypass);
  RUN_TEST(test_wave56_mall_52mib_budget_sharing);
  RUN_TEST(test_wave56_fp8_rejection_incoherence_and_adaptive_kv);
  RUN_TEST(test_wave56_speculative_cascade_cow_and_parallel_tree_verify);
  RUN_TEST([]() {
    set_env_var("STRATA_SOTA_AUTOPILOT", "1");
    SotaRuntimeOrchestrator orch;

    // 1. STRATA_ZERO_SSD_PASS=0 fails closed
    set_env_var("STRATA_ZERO_SSD_PASS", "0");
    const auto zrep = orch.verify_hard_invariants();
    assert(!zrep.ok && !zrep.zero_ssd_pass_ok);
    SotaKvResidencyRequest kreq;
    kreq.context_tokens = 4096ULL;
    const auto kdec_z = orch.plan_kv_residency_stage(kreq);
    assert(!kdec_z.invariants_ok && !kdec_z.zero_ssd_pass_enforced && !kdec_z.hook_applied);
    set_env_var("STRATA_ZERO_SSD_PASS", "1");

    // 2. STRATA_GDN_LINEAR_ONLY=0 fails closed
    set_env_var("STRATA_GDN_LINEAR_ONLY", "0");
    const auto grep = orch.verify_hard_invariants();
    assert(!grep.ok && !grep.gdn_linear_only_ok);
    const auto kdec_g = orch.plan_kv_residency_stage(kreq);
    assert(!kdec_g.invariants_ok && !kdec_g.gdn_linear_only_enforced && !kdec_g.hook_applied);
    set_env_var("STRATA_GDN_LINEAR_ONLY", "1");

    // 3. Subnormal attn_logit_softcap must not trigger sink_softcap_attn; subnormal clamp_finite flushes to 0
    kreq.attn_logit_softcap = std::numeric_limits<float>::denorm_min();
    kreq.use_virtual_attn_sink = false;
    const auto kdec_sub = orch.plan_kv_residency_stage(kreq);
    assert(kdec_sub.invariants_ok && !kdec_sub.use_sink_softcap_attn);
    assert(sota_orch_detail::clamp_finite(
               std::numeric_limits<double>::denorm_min(), 0.0, 1.0, 0.5) == 0.0);
  });

  std::cout << "ALL_TESTS_PASSED=" << g_tests_passed << "\n";
  return 0;
}
