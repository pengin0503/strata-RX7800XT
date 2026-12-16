#include "engine/gpu_mcu/r24_gpu_mcu_runtime_flags.hpp"

// Compile all nine lanes together: separate test executables used to hide
// conflicting packet types and multiple definitions of topology constants.
#include "engine/gpu_mcu/r24_aql_doorbell_chain.hpp"
#include "engine/gpu_mcu/r24_autonomous_decode_burst.hpp"
#include "engine/gpu_mcu/r24_gfx1101_cu_partition.hpp"
#include "engine/gpu_mcu/r24_in_wgp_constrained_sampling.hpp"
#include "engine/gpu_mcu/r24_in_wgp_dynamic_moe.hpp"
#include "engine/gpu_mcu/r24_micro_fsm_lifecycle.hpp"
#include "engine/gpu_mcu/r24_online_hidden_monitor_steering.hpp"
#include "engine/gpu_mcu/r24_spec_autonomous_loop.hpp"

namespace mcu = strata::r24::gpu_mcu;
static_assert(std::is_same_v<decltype(mcu::FsmLdsArena::retained_packets),
                             mcu::AqlKernelDispatchPacket[mcu::kMaxRetainedPackets]>);
static_assert(mcu::kRequiredWgps == strata::gpu_mcu::kRx7800XtTotalWgp);
static_assert(mcu::kWorkerWgpCount == strata::gpu_mcu::kRx7800XtExclusiveWorkerWgp);

#include <cstdlib>
#include <iostream>
#include <string>
#include <string_view>

namespace {

using namespace strata::gpu_mcu;

int g_failures = 0;

void check(bool cond, std::string_view expr, int line) {
  if (!cond) {
    ++g_failures;
    std::cerr << "[FAIL] line " << line << ": " << expr << "\n";
  }
}

#define EXPECT_TRUE(x) check(static_cast<bool>(x), #x, __LINE__)
#define EXPECT_EQ(a, b) check((a) == (b), #a " == " #b, __LINE__)

void clear_all_r24_env() {
  for (const auto& spec : kFlagRegistry) {
    std::string key(spec.env_name);
    unsetenv(key.c_str());
  }
}

void set_env(const char* key, const char* val) {
  setenv(key, val, 1);
}

void test_alignment_and_registry_counts() {
  EXPECT_EQ(alignof(GpuMcuRuntimeFlags), 16U);
  EXPECT_EQ(sizeof(GpuMcuRuntimeFlags) % 16U, 0U);
  EXPECT_EQ(kGpuMcuFlagCount, 13U);
  EXPECT_EQ(kTotalRegistryFlagCount, 14U);
  EXPECT_EQ(kFlagRegistry.size(), 14U);
}

void test_all_default_off() {
  clear_all_r24_env();
  const auto res = load_runtime_flags_from_env();
  EXPECT_TRUE(res.is_valid());
  EXPECT_EQ(res.flags.allow_track_b, 0U);
  EXPECT_EQ(res.flags.enable, 0U);
  EXPECT_EQ(res.flags.shared_wgp, 0U);
  EXPECT_EQ(res.flags.doorbell(), DoorbellMode::kOff);
  EXPECT_EQ(res.flags.burst, 0U);
  EXPECT_EQ(res.flags.dynamic_moe, 0U);
  EXPECT_EQ(res.flags.constrained_sampling, 0U);
  EXPECT_EQ(res.flags.spec_loop, 0U);
  EXPECT_EQ(res.flags.dyn_k, 0U);
  EXPECT_EQ(res.flags.shadow_ngram, 0U);
  EXPECT_EQ(res.flags.top2_tree, 0U);
  EXPECT_EQ(res.flags.monitor, 0U);
  EXPECT_EQ(res.flags.steering, 0U);
  EXPECT_EQ(res.flags.safe_cap_mib, 0U);
  EXPECT_EQ(res.flags.effective_safe_cap_mib, 15872U);
  EXPECT_EQ(res.flags.effective_wgp_count, 30U);
  EXPECT_EQ(res.flags.track(), FlagTrack::kDisabled);
}

void test_dynamic_getenv_no_static_cache() {
  clear_all_r24_env();
  auto r1 = load_runtime_flags_from_env();
  EXPECT_EQ(r1.flags.enable, 0U);
  EXPECT_EQ(r1.flags.effective_wgp_count, 30U);

  set_env("STRATA_GPU_MCU_ENABLE", "1");
  set_env("STRATA_GPU_MCU_BURST", "8");
  auto r2 = load_runtime_flags_from_env();
  EXPECT_TRUE(r2.is_valid());
  EXPECT_EQ(r2.flags.enable, 1U);
  EXPECT_EQ(r2.flags.burst, 8U);
  EXPECT_EQ(r2.flags.effective_wgp_count, 29U);
  EXPECT_EQ(r2.flags.track(), FlagTrack::kTrackA);

  set_env("STRATA_GPU_MCU_SHARED_WGP", "1");
  set_env("STRATA_GPU_MCU_BURST", "16");
  auto r3 = load_runtime_flags_from_env();
  EXPECT_TRUE(r3.is_valid());
  EXPECT_EQ(r3.flags.shared_wgp, 1U);
  EXPECT_EQ(r3.flags.burst, 16U);
  EXPECT_EQ(r3.flags.effective_wgp_count, 30U);

  unsetenv("STRATA_GPU_MCU_ENABLE");
  unsetenv("STRATA_GPU_MCU_SHARED_WGP");
  unsetenv("STRATA_GPU_MCU_BURST");
  auto r4 = load_runtime_flags_from_env();
  EXPECT_TRUE(r4.is_valid());
  EXPECT_EQ(r4.flags.enable, 0U);
  EXPECT_EQ(r4.flags.burst, 0U);
  EXPECT_EQ(r4.flags.effective_wgp_count, 30U);
}

void test_track_a_full_configuration() {
  clear_all_r24_env();
  set_env("STRATA_GPU_MCU_ENABLE", "true");
  set_env("STRATA_GPU_MCU_SHARED_WGP", "0");
  set_env("STRATA_GPU_MCU_DOORBELL_MODE", "hybrid");
  set_env("STRATA_GPU_MCU_BURST", "12");
  set_env("STRATA_GPU_MCU_DYNAMIC_MOE", "1");
  set_env("STRATA_GPU_MCU_CONSTRAINED_SAMPLING", "1");
  set_env("STRATA_GPU_MCU_MONITOR", "yes");
  set_env("STRATA_GPU_MCU_SAFE_CAP_MIB", "15360");

  const auto res = load_runtime_flags_from_env();
  EXPECT_TRUE(res.is_valid());
  EXPECT_EQ(res.flags.track(), FlagTrack::kTrackA);
  EXPECT_EQ(res.flags.doorbell(), DoorbellMode::kHybrid);
  EXPECT_EQ(res.flags.burst, 12U);
  EXPECT_EQ(res.flags.dynamic_moe, 1U);
  EXPECT_EQ(res.flags.constrained_sampling, 1U);
  EXPECT_EQ(res.flags.monitor, 1U);
  EXPECT_EQ(res.flags.safe_cap_mib, 15360U);
  EXPECT_EQ(res.flags.effective_safe_cap_mib, 15360U);
  EXPECT_EQ(res.flags.effective_wgp_count, 29U);
}

void test_track_b_requires_explicit_opt_in() {
  clear_all_r24_env();
  set_env("STRATA_GPU_MCU_ENABLE", "1");
  set_env("STRATA_GPU_MCU_SPEC_LOOP", "1");
  set_env("STRATA_GPU_MCU_DYN_K", "1");
  set_env("STRATA_GPU_MCU_SHADOW_NGRAM", "1");
  set_env("STRATA_GPU_MCU_TOP2_TREE", "1");
  set_env("STRATA_GPU_MCU_STEERING", "1");

  const auto res = load_runtime_flags_from_env();
  EXPECT_TRUE(!res.is_valid());
  EXPECT_EQ(res.flags.spec_loop, 0U);
  EXPECT_EQ(res.flags.dyn_k, 0U);
  EXPECT_EQ(res.flags.shadow_ngram, 0U);
  EXPECT_EQ(res.flags.top2_tree, 0U);
  EXPECT_EQ(res.flags.steering, 0U);
  EXPECT_EQ(res.flags.track(), FlagTrack::kTrackA);
  EXPECT_EQ(res.violations.size(), 5U);
  for (const auto& v : res.violations) {
    EXPECT_EQ(v.code, ViolationCode::kTrackBGateRequired);
  }
}

void test_track_b_opt_in_and_top2_constrained_conflict() {
  clear_all_r24_env();
  set_env("STRATA_ALLOW_TRACK_B", "1");
  set_env("STRATA_GPU_MCU_ENABLE", "1");
  set_env("STRATA_GPU_MCU_SPEC_LOOP", "1");
  set_env("STRATA_GPU_MCU_DYN_K", "1");
  set_env("STRATA_GPU_MCU_SHADOW_NGRAM", "1");
  set_env("STRATA_GPU_MCU_TOP2_TREE", "1");
  set_env("STRATA_GPU_MCU_STEERING", "1");

  const auto ok_res = load_runtime_flags_from_env();
  EXPECT_TRUE(ok_res.is_valid());
  EXPECT_EQ(ok_res.flags.track(), FlagTrack::kTrackB);
  EXPECT_EQ(ok_res.flags.spec_loop, 1U);
  EXPECT_EQ(ok_res.flags.top2_tree, 1U);
  EXPECT_EQ(ok_res.flags.steering, 1U);

  // Now add incompatible CONSTRAINED_SAMPLING
  set_env("STRATA_GPU_MCU_CONSTRAINED_SAMPLING", "1");
  const auto conflict_res = load_runtime_flags_from_env();
  EXPECT_TRUE(!conflict_res.is_valid());
  EXPECT_EQ(conflict_res.flags.constrained_sampling, 1U);
  EXPECT_EQ(conflict_res.flags.top2_tree, 0U);
  EXPECT_EQ(conflict_res.violations.size(), 1U);
  EXPECT_EQ(conflict_res.violations[0].code, ViolationCode::kTop2TreeConstrainedConflict);
}

void test_master_enable_gate_and_clamping_and_invalid_parsing() {
  clear_all_r24_env();
  set_env("STRATA_GPU_MCU_ENABLE", "0");
  set_env("STRATA_GPU_MCU_DOORBELL_MODE", "mmio");
  set_env("STRATA_GPU_MCU_BURST", "4");
  set_env("STRATA_GPU_MCU_DYNAMIC_MOE", "1");

  const auto gated = load_runtime_flags_from_env();
  EXPECT_TRUE(!gated.is_valid());
  EXPECT_EQ(gated.flags.doorbell(), DoorbellMode::kOff);
  EXPECT_EQ(gated.flags.burst, 0U);
  EXPECT_EQ(gated.flags.dynamic_moe, 0U);
  EXPECT_EQ(gated.violations.size(), 3U);

  clear_all_r24_env();
  set_env("STRATA_GPU_MCU_ENABLE", "1");
  set_env("STRATA_GPU_MCU_BURST", "999");
  set_env("STRATA_GPU_MCU_SAFE_CAP_MIB", "24000");
  set_env("STRATA_GPU_MCU_DOORBELL_MODE", "bogus_mode");
  set_env("STRATA_GPU_MCU_MONITOR", "not_a_bool");

  const auto clamped = load_runtime_flags_from_env();
  EXPECT_TRUE(!clamped.is_valid());
  EXPECT_EQ(clamped.flags.burst, kMaxBurstCount);
  EXPECT_EQ(clamped.flags.safe_cap_mib, kRx7800XtDefaultSafeCapMib);
  EXPECT_EQ(clamped.flags.effective_safe_cap_mib, kRx7800XtDefaultSafeCapMib);
  EXPECT_EQ(clamped.flags.doorbell(), DoorbellMode::kOff);
  EXPECT_EQ(clamped.flags.monitor, 0U);
  EXPECT_EQ(clamped.violations.size(), 4U);
}

void test_abba_receipt_json_serialization() {
  clear_all_r24_env();
  set_env("STRATA_GPU_MCU_ENABLE", "1");
  set_env("STRATA_GPU_MCU_SHARED_WGP", "1");
  set_env("STRATA_GPU_MCU_DOORBELL_MODE", "mmio");
  set_env("STRATA_GPU_MCU_DYNAMIC_MOE", "1");

  const auto res = load_runtime_flags_from_env();
  AbbaReceiptContext ctx;
  ctx.receipt_id = "rcpt-001";
  ctx.scenario = "T1 Decode \"quoted\"";
  ctx.commit_sha = "3252e445";
  ctx.timestamp_utc = "2026-12-16T07:33:00Z";

  const std::string json = serialize_abba_receipt_json(res, ctx);
  EXPECT_TRUE(json.find("\"schema\":\"r22.abba.receipt.v1\"") != std::string::npos);
  EXPECT_TRUE(json.find("\"track\":\"track_a\"") != std::string::npos);
  EXPECT_TRUE(json.find("\"delta_kld_invariant\":\"0.0_required\"") != std::string::npos);
  EXPECT_TRUE(json.find("\"effective_wgp_count\":30") != std::string::npos);
  EXPECT_TRUE(json.find("\"STRATA_GPU_MCU_DOORBELL_MODE\":\"mmio\"") != std::string::npos);
  EXPECT_TRUE(json.find("\"STRATA_GPU_MCU_SAFE_CAP_MIB\":0") != std::string::npos);
  EXPECT_TRUE(json.find("\"scenario\":\"T1 Decode \\\"quoted\\\"\"") != std::string::npos);
  EXPECT_TRUE(json.find("\"violations\":[]") != std::string::npos);
}

}  // namespace

int main() {
  test_alignment_and_registry_counts();
  test_all_default_off();
  test_dynamic_getenv_no_static_cache();
  test_track_a_full_configuration();
  test_track_b_requires_explicit_opt_in();
  test_track_b_opt_in_and_top2_constrained_conflict();
  test_master_enable_gate_and_clamping_and_invalid_parsing();
  test_abba_receipt_json_serialization();

  clear_all_r24_env();

  if (g_failures == 0) {
    std::cout << "ALL R24 GPU-MCU RUNTIME FLAGS TESTS PASSED (8/8 suites)\n";
    return 0;
  }
  std::cerr << "FAILED: " << g_failures << " assertions failed\n";
  return 1;
}
