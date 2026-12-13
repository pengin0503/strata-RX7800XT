// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// engine/tests/pcie_dual_gpu_kv_pipeline_planner_test.cpp
//
// Unit tests for Wave 9 Novel Hybrid #20:
// engine/include/strata/core/pcie_dual_gpu_kv_pipeline_planner.hpp

#include "strata/core/pcie_dual_gpu_kv_pipeline_planner.hpp"

#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <new>

#if defined(__has_feature)
#if __has_feature(address_sanitizer)
#define STRATA_TEST_HAS_ASAN 1
#endif
#endif
#if defined(__SANITIZE_ADDRESS__)
#define STRATA_TEST_HAS_ASAN 1
#endif

#if !defined(STRATA_TEST_HAS_ASAN)
namespace {
std::atomic<std::uint64_t> g_alloc_count{0};
}  // namespace

void* operator new(std::size_t sz) {
  g_alloc_count.fetch_add(1, std::memory_order_relaxed);
  void* p = std::malloc(sz == 0 ? 1 : sz);
  if (!p) throw std::bad_alloc();
  return p;
}

void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
#endif

namespace {

using namespace strata::core;

constexpr std::uint64_t kMiB = 1024ULL * 1024ULL;
constexpr std::uint64_t kGiB = 1024ULL * kMiB;

void set_env(const char* name, const char* value) {
  if (value == nullptr) {
    ::unsetenv(name);
  } else {
    ::setenv(name, value, 1);
  }
}

void clear_env() {
  set_env("STRATA_DUAL_GPU_KV_PIPELINE", nullptr);
  set_env("STRATA_HC_Q8", nullptr);
  set_env("STRATA_KV_FP8", nullptr);
  set_env("STRATA_ALLOW_SSD_KV_SPILL", nullptr);
  set_env("STRATA_ZERO_SSD_PASS", nullptr);
  set_env("STRATA_GDN_LINEAR_ONLY", nullptr);
}

DualGpuKvPipeWorkload make_20gb_48layer_workload() {
  DualGpuKvPipeWorkload w{};
  w.num_layers = 48u;
  w.weight_bytes_per_layer = 360ULL * kMiB;      // ~16.875 GiB weights (exceeds 16 GiB solo!)
  w.kv_bytes_per_layer_per_token = 16ULL * 1024ULL;  // 16 KiB/layer/token
  w.hidden_dim = 5120u;
  w.activation_dtype_bytes = 2u;                 // FP16/BF16
  w.context_tokens = 4096u;                      // 64 MiB KV/layer -> 3.0 GiB total KV
  w.batch_tokens = 64u;                          // Prefill/batched decode chunk
  w.active_sequences = 1u;
  w.kv_dtype = DualGpuKvPipeKvDtype::FP16;
  w.compute_blend = 0.0;
  w.max_micro_batches = 16u;
  w.bounce_ring_depth = 2u;
  w.allow_ssd_spill = false;
  return w;
}

void test_dynamic_env_toggle_no_caching() {
  clear_env();
  assert(!dual_gpu_kv_pipeline_enabled());

  const auto topo = DualGpuKvPipeTopology::rx7800xt_plus_rtx3060();
  const auto work = make_20gb_48layer_workload();
  auto disabled_plan = DualGpuKvPipePlanner::plan(topo, work);
  assert(disabled_plan.status == DualGpuKvPipeStatus::DisabledByEnv);
  assert(!disabled_plan.dual_gpu_active);

  set_env("STRATA_DUAL_GPU_KV_PIPELINE", "1");
  assert(dual_gpu_kv_pipeline_enabled());
  auto enabled_plan = DualGpuKvPipePlanner::plan(topo, work);
  assert(enabled_plan.status == DualGpuKvPipeStatus::PlannedDualGpu);

  set_env("STRATA_DUAL_GPU_KV_PIPELINE", "0");
  assert(!dual_gpu_kv_pipeline_enabled());

  set_env("STRATA_DUAL_GPU_KV_PIPELINE", "  TrUe ");
  assert(dual_gpu_kv_pipeline_enabled());

  set_env("STRATA_DUAL_GPU_KV_PIPELINE", "off");
  assert(!dual_gpu_kv_pipeline_enabled());

  set_env("STRATA_DUAL_GPU_KV_PIPELINE", "YES");
  assert(dual_gpu_kv_pipeline_enabled());

  clear_env();
  assert(!dual_gpu_kv_pipeline_enabled());
}

void test_runtime_invariants_fail_closed() {
  clear_env();
  set_env("STRATA_DUAL_GPU_KV_PIPELINE", "1");
  const auto topo = DualGpuKvPipeTopology::rx7800xt_plus_rtx3060();
  const auto work = make_20gb_48layer_workload();

  const char* bad_on_vars[] = {
      "STRATA_HC_Q8",
      "STRATA_KV_FP8",
      "STRATA_ALLOW_SSD_KV_SPILL",
  };
  for (const char* var : bad_on_vars) {
    clear_env();
    set_env("STRATA_DUAL_GPU_KV_PIPELINE", "1");
    set_env(var, "1");
    assert(!dual_gpu_kv_pipeline_enabled());
    auto p = DualGpuKvPipePlanner::plan(topo, work, /*respect_env_toggle=*/false);
    assert(p.status == DualGpuKvPipeStatus::InvariantsViolated);
    assert(!p.dual_gpu_active);
    assert(!p.zero_ssd_pass_ok);
  }

  const char* bad_off_vars[] = {
      "STRATA_ZERO_SSD_PASS",
      "STRATA_GDN_LINEAR_ONLY",
  };
  for (const char* var : bad_off_vars) {
    clear_env();
    set_env("STRATA_DUAL_GPU_KV_PIPELINE", "1");
    set_env(var, "0");
    assert(!dual_gpu_kv_pipeline_enabled());
    auto p = DualGpuKvPipePlanner::plan(topo, work, /*respect_env_toggle=*/false);
    assert(p.status == DualGpuKvPipeStatus::InvariantsViolated);
    assert(!p.zero_ssd_pass_ok);
  }

  // Explicit FP8 KV dtype rejection and SSD spill rejection.
  clear_env();
  set_env("STRATA_DUAL_GPU_KV_PIPELINE", "1");
  auto fp8_work = work;
  fp8_work.kv_dtype = DualGpuKvPipeKvDtype::FP8_UNSUPPORTED;
  auto fp8_plan = DualGpuKvPipePlanner::plan(topo, fp8_work);
  assert(fp8_plan.status == DualGpuKvPipeStatus::Fp8KvRejected);
  assert(!fp8_plan.dual_gpu_active);

  auto ssd_work = work;
  ssd_work.allow_ssd_spill = true;
  auto ssd_plan = DualGpuKvPipePlanner::plan(topo, ssd_work);
  assert(ssd_plan.status == DualGpuKvPipeStatus::SsdSpillRejected);
  assert(!ssd_plan.zero_ssd_pass_ok);
}

void test_single_gpu_auto_bypass() {
  clear_env();
  set_env("STRATA_DUAL_GPU_KV_PIPELINE", "1");

  auto solo_topo = DualGpuKvPipeTopology::rx7800xt_solo();
  auto work = make_20gb_48layer_workload();
  work.weight_bytes_per_layer = 200ULL * kMiB;

  auto plan = DualGpuKvPipePlanner::plan(solo_topo, work);
  assert(plan.status == DualGpuKvPipeStatus::SingleGpuBypass);
  assert(plan.single_gpu_bypass);
  assert(!plan.dual_gpu_active);
  assert(plan.zero_ssd_pass_ok);
  assert(plan.layers_gpu0 == work.num_layers);
  assert(plan.layers_gpu1 == 0u);
  assert(plan.micro_batch_count == 1u);
  assert(plan.host_bounce_bytes == 0u);
  assert(std::fabs(plan.bubble_fraction) < 1e-12);
  assert(std::fabs(plan.effective_speedup - 1.0) < 1e-12);
  assert(plan.combined_vram_capacity_bytes == sota_common::kRx7800XtVramBytes);

  // Even if gpu_count==2, absent gpu1 cleanly auto-bypasses.
  solo_topo.gpu_count = 2u;
  solo_topo.gpu1.present = false;
  auto plan2 = DualGpuKvPipePlanner::plan(solo_topo, work);
  assert(plan2.status == DualGpuKvPipeStatus::SingleGpuBypass);
  assert(plan2.single_gpu_bypass);
}

void test_heterogeneous_rx7800xt_rtx3060_optimal_split_and_overlap() {
  clear_env();
  set_env("STRATA_DUAL_GPU_KV_PIPELINE", "1");

  const auto topo = DualGpuKvPipeTopology::rx7800xt_plus_rtx3060();
  const auto work = make_20gb_48layer_workload();
  const auto plan = DualGpuKvPipePlanner::plan(topo, work);

  assert(plan.status == DualGpuKvPipeStatus::PlannedDualGpu);
  assert(plan.dual_gpu_active);
  assert(!plan.single_gpu_bypass);
  assert(plan.zero_ssd_pass_ok);
  assert(plan.combined_vram_capacity_bytes == 28ULL * kGiB);
  assert(plan.layers_gpu0 + plan.layers_gpu1 == work.num_layers);

  // 624 / (624 + 360) = 0.6341 -> ~30/48 layers on RX 7800 XT, ~18/48 on RTX 3060.
  assert(plan.layers_gpu0 >= 29u && plan.layers_gpu0 <= 31u);
  assert(plan.layers_gpu0 > plan.layers_gpu1);

  // Respects per-GPU headroom (1 GiB each).
  assert(plan.gpu0_vram_used_bytes <= topo.gpu0.vram_bytes - topo.gpu0.vram_headroom_bytes);
  assert(plan.gpu1_vram_used_bytes <= topo.gpu1.vram_bytes - topo.gpu1.vram_headroom_bytes);

  // Micro-batching hides PCIe 4.0 x16 bounce transfer and beats naive 50/50 split.
  assert(plan.micro_batch_count > 1u);
  assert(plan.pcie_overlap_hidden);
  assert(plan.host_bounce_bytes > 0u);
  assert(plan.host_bounce_bytes <= sota_common::kHostPinnedSafeCapBytes);
  assert(plan.bubble_fraction >= 0.0 && plan.bubble_fraction < 0.25);
  assert(plan.effective_speedup > 1.25);
  assert(plan.effective_speedup > plan.naive_50_50_speedup);

  // Model-agnostic check across arbitrary N-layer models (32, 64, 80 layers).
  const std::uint32_t layer_counts[] = {32u, 64u, 80u};
  for (std::uint32_t n : layer_counts) {
    auto w = work;
    w.num_layers = n;
    w.weight_bytes_per_layer = (18ULL * kGiB) / n;
    w.kv_bytes_per_layer_per_token = 8ULL * 1024ULL;
    auto p = DualGpuKvPipePlanner::plan(topo, w);
    assert(p.status == DualGpuKvPipeStatus::PlannedDualGpu);
    assert(p.layers_gpu0 + p.layers_gpu1 == n);
    assert(p.layers_gpu0 > p.layers_gpu1);
    assert(p.effective_speedup > p.naive_50_50_speedup);
  }
}

void test_vram_clamping_and_insufficient_dual_vram() {
  clear_env();
  set_env("STRATA_DUAL_GPU_KV_PIPELINE", "1");

  auto topo = DualGpuKvPipeTopology::rx7800xt_plus_rtx3060();
  // Reserve 5 GiB non-layer overhead on GPU 0 so GPU 0 usable = 10 GiB, GPU 1 usable = 11 GiB.
  // Bandwidth ratio wants ~63% on GPU 0, but VRAM constraint must clamp GPU 0 layers safely!
  topo.gpu0.non_layer_vram_bytes = 5ULL * kGiB;

  auto work = make_20gb_48layer_workload();
  work.num_layers = 40u;
  work.weight_bytes_per_layer = 440ULL * kMiB;
  work.kv_bytes_per_layer_per_token = 16ULL * 1024ULL;
  work.context_tokens = 4096u;  // 64 MiB KV/layer -> 504 MiB/layer (~19.69 GiB total < 21 GiB usable)

  auto clamped = DualGpuKvPipePlanner::plan(topo, work);
  assert(clamped.status == DualGpuKvPipeStatus::PlannedDualGpu);
  assert(clamped.layers_gpu0 + clamped.layers_gpu1 == work.num_layers);
  assert(clamped.gpu0_vram_used_bytes <= topo.gpu0.vram_bytes - topo.gpu0.vram_headroom_bytes);
  assert(clamped.gpu1_vram_used_bytes <= topo.gpu1.vram_bytes - topo.gpu1.vram_headroom_bytes);
  // Clamped below ideal 25 layers (~63%) because GPU 0 only fits 20 layers.
  assert(clamped.layers_gpu0 <= 20u);

  // Exceeding 28 GiB combined VRAM fails closed with InsufficientDualVram (never SSD spill).
  auto huge_work = work;
  huge_work.weight_bytes_per_layer = 800ULL * kMiB;  // 40 * 800 MiB = 31.25 GiB > 28 GiB
  auto oom = DualGpuKvPipePlanner::plan(DualGpuKvPipeTopology::rx7800xt_plus_rtx3060(), huge_work);
  assert(oom.status == DualGpuKvPipeStatus::InsufficientDualVram);
  assert(!oom.dual_gpu_active);
  assert(oom.zero_ssd_pass_ok);
}

void test_host_bounce_20gib_hard_cap_and_compute_blend() {
  clear_env();
  set_env("STRATA_DUAL_GPU_KV_PIPELINE", "1");

  auto topo = DualGpuKvPipeTopology::rx7800xt_plus_rtx3060();
  // Even if caller passes a 64 GiB host cap, planner hard-clamps to 20 GiB safe cap.
  topo.host_pinned_cap_bytes = 64ULL * kGiB;

  auto work = make_20gb_48layer_workload();
  work.extra_kv_xfer_bytes_per_mb = 6ULL * kGiB;  // 6 GiB * 4 bounce slots = 24 GiB > 20 GiB cap
  auto cap_fail = DualGpuKvPipePlanner::plan(topo, work);
  assert(cap_fail.status == DualGpuKvPipeStatus::HostBounceCapExceeded);
  assert(!cap_fail.dual_gpu_active);
  assert(cap_fail.zero_ssd_pass_ok);

  // Pure compute blend (37.3 / (37.3 + 25.5) = 59.4%) shifts fewer layers to GPU 0 than
  // pure BW blend (624 / 984 = 63.4%).
  auto bw_work = make_20gb_48layer_workload();
  bw_work.num_layers = 100u;
  bw_work.weight_bytes_per_layer = 160ULL * kMiB;
  bw_work.kv_bytes_per_layer_per_token = 4ULL * 1024ULL;
  bw_work.compute_blend = 0.0;
  auto comp_work = bw_work;
  comp_work.compute_blend = 1.0;

  auto p_bw = DualGpuKvPipePlanner::plan(DualGpuKvPipeTopology::rx7800xt_plus_rtx3060(), bw_work);
  auto p_cp = DualGpuKvPipePlanner::plan(DualGpuKvPipeTopology::rx7800xt_plus_rtx3060(), comp_work);
  assert(p_bw.status == DualGpuKvPipeStatus::PlannedDualGpu);
  assert(p_cp.status == DualGpuKvPipeStatus::PlannedDualGpu);
  assert(p_bw.layers_gpu0 > p_cp.layers_gpu0);
}

void test_sanitization_overflow_and_zero_heap_allocations() {
  clear_env();
  set_env("STRATA_DUAL_GPU_KV_PIPELINE", "1");

  auto topo = DualGpuKvPipeTopology::rx7800xt_plus_rtx3060();
  auto work = make_20gb_48layer_workload();

  // NaN GPU0 bandwidth -> InvalidConfig.
  auto nan_topo = topo;
  nan_topo.gpu0.mem_bw_gbps = std::numeric_limits<double>::quiet_NaN();
  assert(DualGpuKvPipePlanner::plan(nan_topo, work).status == DualGpuKvPipeStatus::InvalidConfig);

  // Overflowing KV calculation -> InvalidConfig.
  auto ovf_work = work;
  ovf_work.kv_bytes_per_layer_per_token = (std::numeric_limits<std::uint64_t>::max)() / 2u;
  ovf_work.context_tokens = 1024u;
  assert(DualGpuKvPipePlanner::plan(topo, ovf_work).status == DualGpuKvPipeStatus::InvalidConfig);

  // NaN compute_blend / PCIe overhead sanitize cleanly.
  auto dirty_topo = topo;
  dirty_topo.pcie_hop_overhead_us = std::numeric_limits<double>::infinity();
  auto dirty_work = work;
  dirty_work.compute_blend = std::numeric_limits<double>::quiet_NaN();
  auto sane = DualGpuKvPipePlanner::plan(dirty_topo, dirty_work);
  assert(sane.status == DualGpuKvPipeStatus::PlannedDualGpu);
  assert(std::isfinite(sane.effective_speedup));
  assert(std::isfinite(sane.bubble_fraction));

#if !defined(STRATA_TEST_HAS_ASAN)
  const std::uint64_t before = g_alloc_count.load(std::memory_order_relaxed);
  for (int i = 0; i < 64; ++i) {
    volatile auto p = DualGpuKvPipePlanner::plan(topo, work);
    (void)p.layers_gpu0;
  }
  const std::uint64_t after = g_alloc_count.load(std::memory_order_relaxed);
  assert(before == after);
#endif
}

void test_adversarial_regressions() {
  clear_env();
  set_env("STRATA_DUAL_GPU_KV_PIPELINE", "1");

  const auto topo = DualGpuKvPipeTopology::rx7800xt_plus_rtx3060();
  const auto work = make_20gb_48layer_workload();

  // 1. batch_tokens == UINT32_MAX must NOT wrap tok_mb=(eff_batch+m-1)/m to 0!
  auto huge_batch = work;
  huge_batch.batch_tokens = (std::numeric_limits<std::uint32_t>::max)();
  auto huge_plan = DualGpuKvPipePlanner::plan(topo, huge_batch);
  assert(huge_plan.status == DualGpuKvPipeStatus::HostBounceCapExceeded);
  assert(!huge_plan.dual_gpu_active);

  // 2. Unvalidated kv_dtype enum cast -> InvalidConfig
  auto bad_dtype = work;
  bad_dtype.kv_dtype = static_cast<DualGpuKvPipeKvDtype>(99u);
  assert(DualGpuKvPipePlanner::plan(topo, bad_dtype).status == DualGpuKvPipeStatus::InvalidConfig);

  // 3. Extreme bandwidth values: 1e308 scale-invariant (no bw0+bw1 Inf), tiny 1e-305 -> InvalidConfig (no NaN)
  auto huge_bw_topo = topo;
  huge_bw_topo.gpu0.mem_bw_gbps = 1e308;
  huge_bw_topo.gpu1.mem_bw_gbps = 1e308;
  auto huge_bw_plan = DualGpuKvPipePlanner::plan(huge_bw_topo, work);
  assert(huge_bw_plan.status == DualGpuKvPipeStatus::PlannedDualGpu);
  assert(huge_bw_plan.layers_gpu0 == work.num_layers / 2u);
  assert(std::isfinite(huge_bw_plan.effective_speedup));

  auto tiny_bw_topo = topo;
  tiny_bw_topo.gpu0.mem_bw_gbps = 1e-305;
  tiny_bw_topo.gpu1.mem_bw_gbps = 1e-305;
  auto tiny_bw_plan = DualGpuKvPipePlanner::plan(tiny_bw_topo, work);
  assert(tiny_bw_plan.status == DualGpuKvPipeStatus::InvalidConfig);

  // 4. Single-sided VRAM exhaustion (gpu1 cannot fit even 1 layer) -> InsufficientDualVram
  auto one_sided = topo;
  one_sided.gpu1.non_layer_vram_bytes = one_sided.gpu1.vram_bytes - one_sided.gpu1.vram_headroom_bytes;
  auto small_work = work;
  small_work.num_layers = 8u;
  small_work.weight_bytes_per_layer = 100ULL * kMiB;
  auto os_plan = DualGpuKvPipePlanner::plan(one_sided, small_work);
  assert(os_plan.status == DualGpuKvPipeStatus::InsufficientDualVram);
}

}  // namespace

int main() {
  test_dynamic_env_toggle_no_caching();
  test_runtime_invariants_fail_closed();
  test_single_gpu_auto_bypass();
  test_heterogeneous_rx7800xt_rtx3060_optimal_split_and_overlap();
  test_vram_clamping_and_insufficient_dual_vram();
  test_host_bounce_20gib_hard_cap_and_compute_blend();
  test_sanitization_overflow_and_zero_heap_allocations();
  test_adversarial_regressions();
  clear_env();
  std::printf("PASS: pcie_dual_gpu_kv_pipeline_planner_test (all assertions passed)\n");
  return 0;
}
