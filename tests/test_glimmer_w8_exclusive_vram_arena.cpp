#include "../engine/src/glimmer/glimmer_w8_exclusive_vram_arena_gfx1101.hpp"

#include <cstdlib>
#include <iostream>
#include <string>

namespace {

using strata::glimmer::w8_arena::ArenaBufferKind;
using strata::glimmer::w8_arena::ExclusivePromptArenaPlan;
using strata::glimmer::w8_arena::ExclusivePromptArenaPlanner;
using strata::glimmer::w8_arena::GateUpPathMode;
using strata::glimmer::w8_arena::GlimmerPromptShape;
using strata::glimmer::w8_arena::StartupVramBudgetDiagnostic;
using strata::glimmer::w8_arena::StartupVramBudgetGuard;
using strata::glimmer::w8_arena::StartupVramComponentsMiB;
using strata::glimmer::w8_arena::kEnvExclusiveArena;
using strata::glimmer::w8_arena::kGiB;
using strata::glimmer::w8_arena::kMiB;
using strata::glimmer::w8_arena::kRx7800XtTtmSafeCapMiB;
using strata::glimmer::w8_arena::env_exclusive_arena_enabled;

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* msg) {
  if (cond) {
    ++g_pass;
  } else {
    ++g_fail;
    std::cerr << "[FAIL] " << msg << "\n";
  }
}

void set_env_var(const char* name, const char* value) {
  if (value == nullptr) {
    unsetenv(name);
  } else {
    setenv(name, value, 1);
  }
}

void test_fused_batch512_savings_and_exclusivity() {
  GlimmerPromptShape shape{};
  shape.batch = 512U;

  // Compile-time sanity check
  constexpr auto ct_plan =
      ExclusivePromptArenaPlanner::plan(GateUpPathMode::kFusedSwiGlu, GlimmerPromptShape{}, true);
  static_assert(ct_plan.saved_bytes >= kGiB, "batch=512 fused path must save >= 1.0 GiB");
  static_assert(ct_plan.is_all_aligned_256(), "compile-time plan must be 256-byte aligned");
  static_assert(ct_plan.is_pairwise_disjoint(), "compile-time plan must have zero overlap");

  const ExclusivePromptArenaPlan plan =
      ExclusivePromptArenaPlanner::plan(GateUpPathMode::kFusedSwiGlu, shape, true);

  check(plan.exclusive_enabled, "fused plan reports exclusive_enabled=true");
  check(plan.saved_bytes >= kGiB, "fused batch=512 saves >= 1.0 GiB vs legacy all-paths");
  check(plan.total_reserved_bytes < plan.legacy_all_paths_bytes,
        "fused reserved bytes < legacy all-paths bytes");
  check(plan.is_all_aligned_256(), "fused batch=512 all offsets/sizes 256-byte MALL aligned");
  check(plan.is_pairwise_disjoint(), "fused batch=512 pairwise disjoint (zero overlap)");

  // Active buffers for kFusedSwiGlu
  check(plan.has_buffer(ArenaBufferKind::kCoreHiddenAct), "fused has core_hidden_act");
  check(plan.has_buffer(ArenaBufferKind::kCoreQkv), "fused has core_qkv");
  check(plan.has_buffer(ArenaBufferKind::kCoreAttnOut), "fused has core_attn_out");
  check(plan.has_buffer(ArenaBufferKind::kCoreResidual), "fused has core_residual");
  check(plan.has_buffer(ArenaBufferKind::kFusedGateUpAct), "fused has fused_gate_up_act");
  check(plan.active_buffer_count == 5U, "fused reserves exactly 5 buffers");

  // Eliminated unused buffers for kFusedSwiGlu
  check(!plan.has_buffer(ArenaBufferKind::kUnfusedGate), "fused excludes unfused_gate");
  check(!plan.has_buffer(ArenaBufferKind::kUnfusedUp), "fused excludes unfused_up");
  check(!plan.has_buffer(ArenaBufferKind::kUnfusedProd), "fused excludes unfused_prod");
  check(!plan.has_buffer(ArenaBufferKind::kUnfusedSiluTmp), "fused excludes unfused_silu_tmp");
  check(!plan.has_buffer(ArenaBufferKind::kSwiGluStats), "fused excludes swiglu_stats");
  check(!plan.has_buffer(ArenaBufferKind::kVerifyLogitsPeak), "fused excludes verify_logits_peak");
  check(!plan.has_buffer(ArenaBufferKind::kVerifyProbsPeak), "fused excludes verify_probs_peak");
  check(!plan.has_buffer(ArenaBufferKind::kVerifyLogProbsPeak),
        "fused excludes verify_logprobs_peak");
  check(!plan.has_buffer(ArenaBufferKind::kVerifyTopKScratch),
        "fused excludes verify_topk_scratch");

  std::cout << "[INFO] batch=512 kFusedSwiGlu: reserved=" << plan.reserved_mib()
            << " MiB, legacy=" << plan.legacy_mib()
            << " MiB, saved=" << (static_cast<double>(plan.saved_bytes) / static_cast<double>(kMiB))
            << " MiB (" << plan.saved_gib() << " GiB)\n";
}

void test_unfused_and_verify_paths() {
  GlimmerPromptShape shape{};
  shape.batch = 512U;

  const auto unfused =
      ExclusivePromptArenaPlanner::plan(GateUpPathMode::kUnfusedSplit, shape, true);
  check(unfused.is_all_aligned_256(), "unfused 256-byte aligned");
  check(unfused.is_pairwise_disjoint(), "unfused pairwise disjoint");
  check(!unfused.has_buffer(ArenaBufferKind::kFusedGateUpAct), "unfused excludes fused_gate_up_act");
  check(unfused.has_buffer(ArenaBufferKind::kUnfusedGate), "unfused has unfused_gate");
  check(unfused.has_buffer(ArenaBufferKind::kUnfusedUp), "unfused has unfused_up");
  check(unfused.has_buffer(ArenaBufferKind::kUnfusedProd), "unfused has unfused_prod");
  check(unfused.has_buffer(ArenaBufferKind::kUnfusedSiluTmp), "unfused has unfused_silu_tmp");
  check(unfused.has_buffer(ArenaBufferKind::kSwiGluStats), "unfused has swiglu_stats");
  check(!unfused.has_buffer(ArenaBufferKind::kVerifyLogitsPeak),
        "unfused excludes verify_logits_peak");
  check(unfused.saved_bytes > 0ULL, "unfused saves verify-peak bytes vs legacy");

  const auto verify =
      ExclusivePromptArenaPlanner::plan(GateUpPathMode::kVerifyOnly, shape, true);
  check(verify.is_all_aligned_256(), "verify 256-byte aligned");
  check(verify.is_pairwise_disjoint(), "verify pairwise disjoint");
  check(!verify.has_buffer(ArenaBufferKind::kFusedGateUpAct), "verify excludes fused_gate_up_act");
  check(!verify.has_buffer(ArenaBufferKind::kUnfusedProd), "verify excludes unfused_prod");
  check(!verify.has_buffer(ArenaBufferKind::kSwiGluStats), "verify excludes swiglu_stats");
  check(verify.has_buffer(ArenaBufferKind::kVerifyLogitsPeak), "verify has verify_logits_peak");
  check(verify.has_buffer(ArenaBufferKind::kVerifyProbsPeak), "verify has verify_probs_peak");
  check(verify.has_buffer(ArenaBufferKind::kVerifyLogProbsPeak), "verify has verify_logprobs_peak");
  check(verify.has_buffer(ArenaBufferKind::kVerifyTopKScratch), "verify has verify_topk_scratch");
  check(verify.saved_bytes > 0ULL, "verify saves fused+unfused+stats bytes vs legacy");
}

void test_odd_batch_alignment_and_disjointness() {
  for (uint32_t batch : {1U, 17U, 33U, 127U}) {
    GlimmerPromptShape shape{};
    shape.batch = batch;
    for (GateUpPathMode mode :
         {GateUpPathMode::kFusedSwiGlu, GateUpPathMode::kUnfusedSplit, GateUpPathMode::kVerifyOnly}) {
      const auto p = ExclusivePromptArenaPlanner::plan(mode, shape, true);
      check(p.is_all_aligned_256(), "odd batch 256-byte aligned");
      check(p.is_pairwise_disjoint(), "odd batch pairwise disjoint");
    }
  }
}

void test_env_kill_switch() {
  set_env_var(kEnvExclusiveArena, nullptr);
  check(env_exclusive_arena_enabled(), "env unset defaults to ON");

  set_env_var(kEnvExclusiveArena, "1");
  check(env_exclusive_arena_enabled(), "env=1 enables exclusive arena");

  set_env_var(kEnvExclusiveArena, "0");
  check(!env_exclusive_arena_enabled(), "env=0 disables exclusive arena");

  GlimmerPromptShape shape{};
  shape.batch = 512U;
  const auto legacy = ExclusivePromptArenaPlanner::plan(GateUpPathMode::kFusedSwiGlu, shape);
  check(!legacy.exclusive_enabled, "kill-switch propagates exclusive_enabled=false");
  check(legacy.active_buffer_count == static_cast<uint32_t>(ArenaBufferKind::kCount),
        "kill-switch reserves all 14 buffers");
  check(legacy.saved_bytes == 0ULL, "kill-switch reports saved_bytes == 0");
  check(legacy.total_reserved_bytes == legacy.legacy_all_paths_bytes,
        "kill-switch total equals legacy all-paths");
  check(legacy.is_all_aligned_256(), "kill-switch plan still 256-byte aligned");
  check(legacy.is_pairwise_disjoint(), "kill-switch plan still pairwise disjoint");

  // Restore default
  set_env_var(kEnvExclusiveArena, nullptr);
}

void test_startup_vram_budget_guard() {
  check(kRx7800XtTtmSafeCapMiB == 13926ULL, "TTM safe cap is 13926 MiB (16384 * 0.85)");

  GlimmerPromptShape shape{};
  shape.batch = 512U;
  const auto fused =
      ExclusivePromptArenaPlanner::plan(GateUpPathMode::kFusedSwiGlu, shape, true);
  const auto legacy =
      ExclusivePromptArenaPlanner::plan(GateUpPathMode::kFusedSwiGlu, shape, false);

  // Typical RX 7800 XT fit: IQ3_S/KLDQ ~11660 MiB + KV 468 MiB + DFlash2 1515 MiB + arena + vision CPU 0
  const StartupVramBudgetDiagnostic pass_diag =
      StartupVramBudgetGuard::check_with_arena(11660ULL, 468ULL, 1515ULL, fused, 0ULL);
  check(pass_diag.fit_ok, "exclusive fused arena PASS under 13926 MiB cap");
  check(pass_diag.overflow_mib == 0ULL, "PASS has overflow_mib == 0");
  check(pass_diag.headroom_mib == 13926ULL - pass_diag.total_required_mib,
        "PASS headroom matches cap - total");
  check(!pass_diag.used_queried_free_vram, "default cap reports used_queried_free_vram=false");

  // Same config with legacy all-paths arena overflows and triggers fail-fast!
  const StartupVramBudgetDiagnostic fail_legacy =
      StartupVramBudgetGuard::check_with_arena(11660ULL, 468ULL, 1515ULL, legacy, 0ULL);
  check(!fail_legacy.fit_ok, "legacy all-paths arena FAIL-FAST over 13926 MiB cap");
  check(fail_legacy.overflow_mib > 1000ULL, "legacy overflow > 1000 MiB");
  check(fail_legacy.suggestion.find("drafter") != std::string::npos,
        "overflow suggestion mentions disabling drafter");
  check(fail_legacy.message.find("GTT") != std::string::npos,
        "overflow diagnostic mentions preventing GTT spill");

  // Queried free VRAM lower than TTM cap (e.g. desktop compositor using VRAM)
  StartupVramComponentsMiB comp{};
  comp.weights_mib = 11660ULL;
  comp.kv_cache_mib = 512ULL;
  comp.drafter_mib = 0ULL;
  comp.prompt_arena_mib = 82ULL;
  comp.vision_cpu_0gib_mib = 0ULL;
  const auto tight_free = StartupVramBudgetGuard::check(comp, 12000ULL);
  check(!tight_free.fit_ok, "queried free VRAM 12000 MiB triggers fail-fast");
  check(tight_free.used_queried_free_vram, "reports used_queried_free_vram=true");
  check(tight_free.budget_cap_mib == 12000ULL, "uses queried free VRAM cap");
  check(tight_free.overflow_mib == 254ULL, "exact overflow against queried free VRAM");
  check(tight_free.suggestion.find("reduce context") != std::string::npos,
        "no-drafter overflow suggestion mentions reduce context");

  // Vision accidentally placed on GPU (11660 + 1024 + 0 + 82 + 1588 = 14354 MiB > 13926 MiB)
  comp.kv_cache_mib = 1024ULL;
  comp.vision_cpu_0gib_mib = 1588ULL;
  const auto vis_fail = StartupVramBudgetGuard::check(comp);
  check(!vis_fail.fit_ok, "vision on GPU triggers fail-fast");
  check(vis_fail.suggestion.find("CPU") != std::string::npos,
        "vision overflow suggestion mentions moving vision to CPU");

  std::cout << "[INFO] StartupVramBudgetGuard PASS: " << pass_diag.message << "\n";
  std::cout << "[INFO] StartupVramBudgetGuard FAIL: " << fail_legacy.message << "\n";
  std::cout << "[INFO] StartupVramBudgetGuard SUGG: " << fail_legacy.suggestion << "\n";
}

}  // namespace

int main() {
  test_fused_batch512_savings_and_exclusivity();
  test_unfused_and_verify_paths();
  test_odd_batch_alignment_and_disjointness();
  test_env_kill_switch();
  test_startup_vram_budget_guard();

  std::cout << "[SUMMARY] pass=" << g_pass << " fail=" << g_fail << "\n";
  return (g_fail == 0) ? 0 : 1;
}
