// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
#pragma once

// ============================================================================
// Wave 9 Novel Hybrid #20: Heterogeneous Dual-GPU Micro-Batch & PCIe 4.0 x16
// Activation/KV-Transfer Overlap Pipeline Planner (100% Model-Agnostic)
//
// Targets heterogeneous dual-vendor configurations such as:
//   - GPU 0: AMD RX 7800 XT (gfx1101, 16 GiB VRAM, 624 GB/s)
//   - GPU 1: NVIDIA RTX 3060 (sm_86, 12 GiB VRAM, 360 GB/s)
//   - Combined VRAM: 28 GiB with pinned DDR5 bounce staging (<= 20 GiB cap).
//
// Guarantees:
//   - Auto-bypasses cleanly (SingleGpuBypass) when only 1 GPU is present.
//   - Dynamic env toggle STRATA_DUAL_GPU_KV_PIPELINE (default OFF, never cached).
//   - Hard invariants: STRATA_HC_Q8=0, STRATA_KV_FP8=0 (FP8 KV rejected),
//     0-SSD PASS, fail-closed on runtime_invariants_violated(), host-guarded
//     under __CUDA_ARCH__ / __HIP_DEVICE_COMPILE__.
// ============================================================================

#include "strata/core/sota_common_primitives.hpp"
#include "strata/core/hetero_link_cost.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace strata::core {

// Dynamic runtime env toggle (default OFF, NEVER static-const cached).
inline bool dual_gpu_kv_pipeline_enabled() noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
  return false;
#else
  if (sota_common::runtime_invariants_violated()) return false;
  return sota_common::env_flag_enabled("STRATA_DUAL_GPU_KV_PIPELINE");
#endif
}

enum class DualGpuKvPipeVendor : std::uint8_t {
  Unknown = 0,
  AmdRocmGfx1101 = 1,
  NvidiaCudaSm86 = 2,
  GenericGpu = 3
};

enum class DualGpuKvPipeKvDtype : std::uint8_t {
  FP16 = 0,
  BF16 = 1,
  Q8_0 = 2,
  Q4_0 = 3,
  FP8_UNSUPPORTED = 4
};

enum class DualGpuKvPipeStatus : std::uint8_t {
  DisabledByEnv = 0,
  SingleGpuBypass = 1,
  PlannedDualGpu = 2,
  InvariantsViolated = 3,
  Fp8KvRejected = 4,
  SsdSpillRejected = 5,
  InvalidConfig = 6,
  InsufficientDualVram = 7,
  HostBounceCapExceeded = 8
};

struct DualGpuKvPipeDevice {
  bool present = false;
  DualGpuKvPipeVendor vendor = DualGpuKvPipeVendor::Unknown;
  std::uint64_t vram_bytes = 0u;
  std::uint64_t vram_headroom_bytes = 1024ULL * 1024ULL * 1024ULL;  // 1 GiB headroom
  std::uint64_t non_layer_vram_bytes = 0u;  // Embeddings, lm_head, or scratch buffers
  double mem_bw_gbps = 0.0;
  double compute_tflops = 0.0;
  double pcie_bw_gbps = 24.0;  // legacy effective rate; explicit directional profile overrides
  std::uint64_t live_scratch_bytes_per_token = 0; // extra scratch at actual micro-batch size

  static constexpr DualGpuKvPipeDevice rx7800xt_default() noexcept {
    DualGpuKvPipeDevice d{};
    d.present = true;
    d.vendor = DualGpuKvPipeVendor::AmdRocmGfx1101;
    d.vram_bytes = sota_common::kRx7800XtVramBytes;
    d.mem_bw_gbps = 624.0;
    d.compute_tflops = 37.3;
    return d;
  }

  static constexpr DualGpuKvPipeDevice rtx3060_default() noexcept {
    DualGpuKvPipeDevice d{};
    d.present = true;
    d.vendor = DualGpuKvPipeVendor::NvidiaCudaSm86;
    d.vram_bytes = sota_common::kRtx3060VramBytes;
    d.mem_bw_gbps = 360.0;
    d.compute_tflops = 25.5;
    return d;
  }

  static constexpr DualGpuKvPipeDevice absent() noexcept { return DualGpuKvPipeDevice{}; }
};

struct DualGpuKvPipeTopology {
  std::uint32_t gpu_count = 1u;
  DualGpuKvPipeDevice gpu0 = DualGpuKvPipeDevice::rx7800xt_default();
  DualGpuKvPipeDevice gpu1 = DualGpuKvPipeDevice::absent();
  std::uint64_t host_pinned_cap_bytes = sota_common::kHostPinnedSafeCapBytes;  // 20 GiB cap
  double pcie_hop_overhead_us = 18.0;  // D2H + H2D event sync & bounce overhead
  HeteroTransferProfile transfer{};
  std::uint64_t host_other_live_pinned_bytes = 0;

  static constexpr DualGpuKvPipeTopology rx7800xt_solo() noexcept {
    return DualGpuKvPipeTopology{};
  }

  static constexpr DualGpuKvPipeTopology rx7800xt_plus_rtx3060() noexcept {
    DualGpuKvPipeTopology t{};
    t.gpu_count = 2u;
    t.gpu1 = DualGpuKvPipeDevice::rtx3060_default();
    return t;
  }
  static constexpr DualGpuKvPipeTopology rx7800xt_plus_rtx3060_oculink_gen3x4() noexcept {
    auto t=rx7800xt_plus_rtx3060();
    t.transfer=HeteroTransferProfile::gen3x4();
    t.gpu1.pcie_bw_gbps=kPcieGen3x4ObservedLowGBps;
    return t;
  }
};

// 100% model-agnostic workload descriptor for any N-layer model.
struct DualGpuKvPipeWorkload {
  std::uint32_t num_layers = 0u;
  std::uint64_t weight_bytes_per_layer = 0u;
  std::uint64_t kv_bytes_per_layer_per_token = 0u;
  std::uint32_t hidden_dim = 0u;
  std::uint32_t activation_dtype_bytes = 2u;  // FP16/BF16 default
  std::uint32_t context_tokens = 1u;
  std::uint32_t batch_tokens = 1u;
  std::uint32_t active_sequences = 1u;
  std::uint64_t extra_kv_xfer_bytes_per_mb = 0u;
  DualGpuKvPipeKvDtype kv_dtype = DualGpuKvPipeKvDtype::FP16;
  double compute_blend = 0.0;  // 0.0 = memory-BW decode, 1.0 = compute-bound prefill
  std::uint32_t max_micro_batches = 16u;
  std::uint32_t bounce_ring_depth = 2u;  // Double-buffered ping-pong staging
  bool allow_ssd_spill = false;          // Hard invariant: must remain false (0-SSD PASS)
  std::uint64_t return_bytes_per_mb = 0; // explicit return payload, not implied full logits
};

struct DualGpuKvPipePlan {
  DualGpuKvPipeStatus status = DualGpuKvPipeStatus::DisabledByEnv;
  bool dual_gpu_active = false;
  bool single_gpu_bypass = false;
  bool zero_ssd_pass_ok = true;
  bool pcie_overlap_hidden = false;

  std::uint32_t layers_gpu0 = 0u;
  std::uint32_t layers_gpu1 = 0u;
  std::uint32_t micro_batch_count = 1u;
  std::uint32_t tokens_per_micro_batch = 0u;

  std::uint64_t gpu0_vram_used_bytes = 0u;
  std::uint64_t gpu1_vram_used_bytes = 0u;
  std::uint64_t combined_vram_capacity_bytes = 0u;
  std::uint64_t activation_bytes_per_mb = 0u;
  std::uint64_t host_bounce_bytes = 0u;

  double stage0_ms = 0.0;
  double stage1_ms = 0.0;
  double pcie_xfer_ms_per_mb = 0.0;
  double pipeline_total_ms = 0.0;
  double baseline_gpu0_ms = 0.0;
  double bubble_fraction = 0.0;
  double effective_speedup = 1.0;
  double naive_50_50_speedup = 1.0;
  std::uint64_t nv_h2d_bytes = 0,nv_d2h_bytes = 0;
  std::uint64_t amd_d2h_bytes = 0,amd_h2d_bytes = 0;
  std::uint64_t host_handoffs = 0;
  bool directional_profile = false;
  bool amd_leg_unmeasured = false;
  bool naive_50_50_feasible = false;
};

class DualGpuKvPipePlanner {
 public:
  static DualGpuKvPipePlan plan(const DualGpuKvPipeTopology& topo,
                                const DualGpuKvPipeWorkload& work,
                                bool respect_env_toggle = true) noexcept {
    DualGpuKvPipePlan out{};
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    (void)topo;
    (void)work;
    (void)respect_env_toggle;
    out.status = DualGpuKvPipeStatus::DisabledByEnv;
    return out;
#else
    if (sota_common::runtime_invariants_violated()) {
      out.status = DualGpuKvPipeStatus::InvariantsViolated;
      out.zero_ssd_pass_ok = false;
      return out;
    }
    if (work.kv_dtype == DualGpuKvPipeKvDtype::FP8_UNSUPPORTED) {
      out.status = DualGpuKvPipeStatus::Fp8KvRejected;
      return out;
    }
    if (work.kv_dtype != DualGpuKvPipeKvDtype::FP16 &&
        work.kv_dtype != DualGpuKvPipeKvDtype::BF16 &&
        work.kv_dtype != DualGpuKvPipeKvDtype::Q8_0 &&
        work.kv_dtype != DualGpuKvPipeKvDtype::Q4_0) {
      out.status = DualGpuKvPipeStatus::InvalidConfig;
      return out;
    }
    if (work.allow_ssd_spill) {
      out.status = DualGpuKvPipeStatus::SsdSpillRejected;
      out.zero_ssd_pass_ok = false;
      return out;
    }
    if (respect_env_toggle && !dual_gpu_kv_pipeline_enabled()) {
      out.status = DualGpuKvPipeStatus::DisabledByEnv;
      return out;
    }

    const double bw0 = sota_common::sanitize_finite_f64(topo.gpu0.mem_bw_gbps, 0.0);
    if (work.num_layers == 0u || work.weight_bytes_per_layer == 0u || work.hidden_dim == 0u ||
        work.activation_dtype_bytes == 0u || !topo.gpu0.present || topo.gpu0.vram_bytes == 0u ||
        bw0 <= 0.0) {
      out.status = DualGpuKvPipeStatus::InvalidConfig;
      return out;
    }

    const std::uint64_t ctx_tokens = std::max<std::uint64_t>(1u, work.context_tokens);
    const std::uint64_t seqs = std::max<std::uint64_t>(1u, work.active_sequences);
    std::uint64_t total_kv_tokens = 0u, kv_bytes_per_layer = 0u, per_layer_bytes = 0u;
    if (!sota_common::checked_mul_u64(ctx_tokens, seqs, total_kv_tokens) ||
        !sota_common::checked_mul_u64(work.kv_bytes_per_layer_per_token, total_kv_tokens,
                                      kv_bytes_per_layer) ||
        !sota_common::checked_add_u64(work.weight_bytes_per_layer, kv_bytes_per_layer,
                                      per_layer_bytes) ||
        per_layer_bytes == 0u) {
      out.status = DualGpuKvPipeStatus::InvalidConfig;
      return out;
    }

    const double bw1 = sota_common::sanitize_finite_f64(topo.gpu1.mem_bw_gbps, 0.0);
    const bool has_second_gpu = (topo.gpu_count >= 2u && topo.gpu1.present &&
                                 topo.gpu1.vram_bytes > 0u && bw1 > 0.0);

    // Cleanly auto-bypass when only 1 GPU (e.g., RX 7800 XT solo) or 1 layer is present.
    if (!has_second_gpu || work.num_layers < 2u) {
      std::uint64_t layers_bytes = 0u, used0 = 0u;
      if (!sota_common::checked_mul_u64(per_layer_bytes, work.num_layers, layers_bytes) ||
          !sota_common::checked_add_u64(layers_bytes, topo.gpu0.non_layer_vram_bytes, used0)) {
        out.status = DualGpuKvPipeStatus::InvalidConfig;
        return out;
      }
      const double base_ms = (static_cast<double>(per_layer_bytes) * work.num_layers) / (bw0 * 1.0e6);
      if (!std::isfinite(base_ms)) {
        out.status = DualGpuKvPipeStatus::InvalidConfig;
        return out;
      }
      const auto batch=std::max<uint32_t>(1u,work.batch_tokens);
      std::uint64_t scratch=0,required=0;
      if(!sota_common::checked_mul_u64(batch,topo.gpu0.live_scratch_bytes_per_token,scratch) ||
         !sota_common::checked_add_u64(used0,scratch,used0) ||
         !sota_common::checked_add_u64(used0,topo.gpu0.vram_headroom_bytes,required) ||
         required>topo.gpu0.vram_bytes) {
        // No actual split exists. Report a capacity deficit rather than an
        // impossible speed estimate; caller may use its explicit RAM path.
        out.status=DualGpuKvPipeStatus::InsufficientDualVram;
        out.gpu0_vram_used_bytes=used0;
        out.combined_vram_capacity_bytes=topo.gpu0.vram_bytes;
        return out;
      }
      out.status = DualGpuKvPipeStatus::SingleGpuBypass;
      out.single_gpu_bypass = true;
      out.layers_gpu0 = work.num_layers;
      out.tokens_per_micro_batch = std::max<std::uint32_t>(1u, work.batch_tokens);
      out.gpu0_vram_used_bytes = used0;
      out.combined_vram_capacity_bytes = topo.gpu0.vram_bytes;
      out.stage0_ms = base_ms;
      out.pipeline_total_ms = base_ms;
      out.baseline_gpu0_ms = base_ms;
      return out;
    }

    std::uint64_t combined_vram = 0u, reserved0 = 0u, reserved1 = 0u;
    if (!sota_common::checked_add_u64(topo.gpu0.vram_bytes, topo.gpu1.vram_bytes, combined_vram) ||
        !sota_common::checked_add_u64(topo.gpu0.vram_headroom_bytes, topo.gpu0.non_layer_vram_bytes, reserved0) ||
        !sota_common::checked_add_u64(topo.gpu1.vram_headroom_bytes, topo.gpu1.non_layer_vram_bytes, reserved1)) {
      out.status = DualGpuKvPipeStatus::InvalidConfig;
      return out;
    }

    const std::uint64_t usable0 = (topo.gpu0.vram_bytes > reserved0) ? (topo.gpu0.vram_bytes - reserved0) : 0u;
    const std::uint64_t usable1 = (topo.gpu1.vram_bytes > reserved1) ? (topo.gpu1.vram_bytes - reserved1) : 0u;
    const std::uint64_t max_l0_u64 = usable0 / per_layer_bytes;
    const std::uint64_t max_l1_u64 = usable1 / per_layer_bytes;

    if (sota_common::saturating_add_u64(max_l0_u64, max_l1_u64) < work.num_layers) {
      out.status = DualGpuKvPipeStatus::InsufficientDualVram;
      out.combined_vram_capacity_bytes = combined_vram;
      return out;
    }

    const auto max_l0_cap = static_cast<std::uint32_t>(std::min<std::uint64_t>(work.num_layers, max_l0_u64));
    const auto max_l1_cap = static_cast<std::uint32_t>(std::min<std::uint64_t>(work.num_layers, max_l1_u64));
    if (max_l0_cap == 0u || max_l1_cap == 0u) {
      out.status = DualGpuKvPipeStatus::InsufficientDualVram;
      out.combined_vram_capacity_bytes = combined_vram;
      return out;
    }
    std::uint32_t lo_l0 = (work.num_layers > max_l1_cap) ? (work.num_layers - max_l1_cap) : 0u;
    std::uint32_t hi_l0 = max_l0_cap;
    if (lo_l0 > hi_l0) {
      out.status = DualGpuKvPipeStatus::InsufficientDualVram;
      out.combined_vram_capacity_bytes = combined_vram;
      return out;
    }
    lo_l0 = std::max<std::uint32_t>(lo_l0, 1u);
    hi_l0 = std::min<std::uint32_t>(hi_l0, work.num_layers - 1u);

    // Joint memory-bandwidth & compute throughput ratio (scale-invariant, overflow-safe).
    const double bw_max = (std::max)(bw0, bw1);
    const double bw_share0 = (bw0 / bw_max) / ((bw0 / bw_max) + (bw1 / bw_max));
    const double blend = std::clamp(sota_common::sanitize_finite_f64(work.compute_blend, 0.0), 0.0, 1.0);
    const double tf0 = sota_common::sanitize_finite_f64(topo.gpu0.compute_tflops, 0.0);
    const double tf1 = sota_common::sanitize_finite_f64(topo.gpu1.compute_tflops, 0.0);
    double tf_share0 = bw_share0;
    if (tf0 > 0.0 && tf1 > 0.0) {
      const double tf_max = (std::max)(tf0, tf1);
      tf_share0 = (tf0 / tf_max) / ((tf0 / tf_max) + (tf1 / tf_max));
    }
    double share0 = (blend > 0.0 && tf0 > 0.0 && tf1 > 0.0)
                        ? ((1.0 - blend) * bw_share0 + blend * tf_share0)
                        : bw_share0;
    share0 = std::clamp(sota_common::sanitize_finite_f64(share0, 0.5), 1.0e-3, 1.0 - 1.0e-3);

    const double layer_ms_gpu0 = static_cast<double>(per_layer_bytes) / (bw0 * 1.0e6);
    const double layer_ms_gpu1 = layer_ms_gpu0 * (share0 / (1.0 - share0));

    const double ideal_l0 = std::clamp(
        static_cast<double>(work.num_layers) * share0,
        static_cast<double>(lo_l0), static_cast<double>(hi_l0));
    const auto cand_a = std::clamp(static_cast<std::uint32_t>(std::floor(ideal_l0)), lo_l0, hi_l0);
    const auto cand_b = std::clamp(static_cast<std::uint32_t>(std::ceil(ideal_l0)), lo_l0, hi_l0);
    const double bottleneck_a = (std::max)(cand_a * layer_ms_gpu0, (work.num_layers - cand_a) * layer_ms_gpu1);
    const double bottleneck_b = (std::max)(cand_b * layer_ms_gpu0, (work.num_layers - cand_b) * layer_ms_gpu1);
    std::uint32_t best_l0 = (bottleneck_b <= bottleneck_a) ? cand_b : cand_a;
    std::uint32_t best_l1 = work.num_layers - best_l0;

    double stage0_ms = static_cast<double>(best_l0) * layer_ms_gpu0;
    double stage1_ms = static_cast<double>(best_l1) * layer_ms_gpu1;
    const double baseline_gpu0_ms = static_cast<double>(work.num_layers) * layer_ms_gpu0;
    if (!std::isfinite(layer_ms_gpu0) || !std::isfinite(layer_ms_gpu1) ||
        !std::isfinite(stage0_ms) || !std::isfinite(stage1_ms) || !std::isfinite(baseline_gpu0_ms)) {
      out.status = DualGpuKvPipeStatus::InvalidConfig;
      return out;
    }

    // Plan micro-batch count M to hide PCIe 4.0 x16 bounce transfer via pinned DDR5 staging.
    const double pcie0 = sota_common::sanitize_finite_f64(topo.gpu0.pcie_bw_gbps, 24.0);
    const double pcie1 = sota_common::sanitize_finite_f64(topo.gpu1.pcie_bw_gbps, 24.0);
    const double eff_pcie_gbps = (std::max)(1.0, (std::min)(pcie0 > 0.0 ? pcie0 : 24.0,
                                                        pcie1 > 0.0 ? pcie1 : 24.0));
    const double hop_ms =
        (std::max)(0.0, sota_common::sanitize_finite_f64(topo.pcie_hop_overhead_us, 18.0)) * 1.0e-3;
    const bool directional=topo.transfer.enabled&&topo.transfer.valid();
    const auto& tr=topo.transfer;
    const std::uint64_t total_pin_cap=(std::min)(topo.host_pinned_cap_bytes,sota_common::kHostPinnedSafeCapBytes);
    const std::uint64_t pinned_cap=total_pin_cap>topo.host_other_live_pinned_bytes?
        total_pin_cap-topo.host_other_live_pinned_bytes:0;
    out.directional_profile=directional;
    out.amd_leg_unmeasured=directional&&(!tr.amd_d2h_gbs||(work.return_bytes_per_mb&&!tr.amd_h2d_gbs));
    const std::uint32_t ring_depth = std::clamp(work.bounce_ring_depth, 2u, 4u);
    const std::uint32_t eff_batch = std::max<std::uint32_t>(1u, work.batch_tokens);
    const std::uint32_t max_m =
        std::min<std::uint32_t>(std::clamp(work.max_micro_batches, 1u, 64u), eff_batch);

    bool found_valid_m = false, found_capacity = false;
    uint64_t best_scratch0=0,best_scratch1=0;
    std::uint32_t selected_l0=best_l0;
    HeteroWireCost best_wire{};
    double naive_pipe_ms=0;
    std::uint32_t best_m = 1u, best_tok_mb = eff_batch;
    std::uint64_t best_act_bytes = 0u, best_bounce_bytes = 0u;
    double best_tc_ms = 0.0, best_pipe_ms = (std::numeric_limits<double>::max)();

    for (std::uint32_t m = 1u; m <= max_m; ++m) {
      const std::uint32_t tok_mb = (eff_batch / m) + ((eff_batch % m) != 0u ? 1u : 0u);
      uint64_t sc0=0,sc1=0;
      if(!sota_common::checked_mul_u64(tok_mb,topo.gpu0.live_scratch_bytes_per_token,sc0) ||
         !sota_common::checked_mul_u64(tok_mb,topo.gpu1.live_scratch_bytes_per_token,sc1) ||
         sc0>usable0 || sc1>usable1)continue;
      const auto cap0=uint32_t(std::min<uint64_t>(work.num_layers,(usable0-sc0)/per_layer_bytes));
      const auto cap1=uint32_t(std::min<uint64_t>(work.num_layers,(usable1-sc1)/per_layer_bytes));
      const auto lo=std::max<uint32_t>(1,work.num_layers-cap1);
      const auto hi=std::min<uint32_t>(work.num_layers-1,cap0);
      if(lo>hi)continue;
      found_capacity=true;
      const auto candidate_l0=std::clamp(best_l0,lo,hi);
      std::uint64_t act_elems = 0u, act_bytes = 0u, payload_mb = 0u, bounce_slots = 0u, bounce_bytes = 0u;
      if (!sota_common::checked_mul_u64(tok_mb, work.hidden_dim, act_elems) ||
          !sota_common::checked_mul_u64(act_elems, work.activation_dtype_bytes, act_bytes) ||
          !sota_common::checked_add_u64(act_bytes, work.extra_kv_xfer_bytes_per_mb, payload_mb) ||
          !sota_common::checked_mul_u64(ring_depth, directional?1u:2u, bounce_slots) ||
          !sota_common::checked_add_u64(payload_mb,directional?work.return_bytes_per_mb:0,payload_mb) ||
          !sota_common::checked_mul_u64(payload_mb, bounce_slots, bounce_bytes) ||
          bounce_bytes > pinned_cap) {
        continue;
      }

      double tc_mb = (2.0 * static_cast<double>(payload_mb)) / (eff_pcie_gbps * 1.0e6) + hop_ms;
      HeteroWireCost total_wire{};
      double tc_short=0,tc_long=0,reverse_ms=0;
      const uint32_t short_rows=eff_batch/m, longer=eff_batch%m;
      if(directional) {
        // Only two different payload sizes. Price them once and retain the
        // fixed cost of each transfer, including a non-overlapped reverse leg.
        const uint64_t row=uint64_t(work.hidden_dim)*work.activation_dtype_bytes;
        const uint64_t small=short_rows*row+work.extra_kv_xfer_bytes_per_mb;
        const uint64_t large=small+(longer?row:0);
        const HeteroWireCost fwd{small,0,small,0,1,0,1,true};
        auto big=fwd;big.nv_h2d_bytes=big.amd_d2h_bytes=large;
        tc_short=fwd.ms(tr);tc_long=longer?big.ms(tr):tc_short;tc_mb=tc_long;
        const auto back=work.return_bytes_per_mb;
        reverse_ms=back?HeteroWireCost{0,back,0,back,0,1,0,true}.ms(tr)*m:0;
        uint64_t act_total=0,kv_total=0,forward=0,reverse=0;
        if(!sota_common::checked_mul_u64(eff_batch,row,act_total) ||
           !sota_common::checked_mul_u64(work.extra_kv_xfer_bytes_per_mb,m,kv_total) ||
           !sota_common::checked_add_u64(act_total,kv_total,forward) ||
           !sota_common::checked_mul_u64(back,m,reverse))continue;
        total_wire={forward,reverse,forward,reverse,m,back?m:0u,m,true};
      }
      const auto schedule=[&](uint32_t cut){
        const double s0=cut*layer_ms_gpu0,s1=(work.num_layers-cut)*layer_ms_gpu1;
        if(!directional) {
          const double a=s0/m,b=s1/m;
          return a+tc_mb+b+double(m-1)*std::max({a,b,tc_mb});
        }
        double end0=0,end_link=0,end1=0;
        // There are at most two runs of identical jobs. For n equal
        // (stage0, link, stage1) jobs, the finishing time is the maximum
        // over the three possible starting resources. Repeated copies
        // are bottlenecked by the slowest remaining stage. Carry the
        // first run's end times into the second; no padded token or
        // fictitious overlap across reverse transfers is introduced.
        const auto run=[&](uint32_t count,uint32_t n,double link) {
          if(!count)return;
          const double a=s0*(double(n)/eff_batch),c=s1*(double(n)/eff_batch);
          const double span=double(count-1u);
          end1=std::max({end1+count*c,end_link+link+c+span*std::max(link,c),
                         end0+a+link+c+span*std::max({a,link,c})});
          end_link=std::max(end_link+count*link,end0+a+link+span*std::max(a,link));
          end0+=count*a;
        };
        run(longer,short_rows+(longer?1u:0u),tc_long);
        run(m-longer,short_rows,tc_short);
        return end1+reverse_ms;
      };
      // End times are maxima of affine functions in the integer layer
      // cut: search the convex actual schedule, not just balanced peaks.
      // This is a planner estimate, not a native GPU execution decision.
      uint32_t cut=candidate_l0;
      if(directional) {
        uint32_t low=lo,high=hi;
        while(low<high) {
          const uint32_t mid=low+(high-low)/2;
          if(schedule(mid)<=schedule(mid+1))high=mid;else low=mid+1;
        }
        cut=low;
      }
      const double pipe_ms=schedule(cut);
      if (!std::isfinite(tc_mb) || !std::isfinite(pipe_ms)) {
        continue;
      }

      if (!found_valid_m || pipe_ms < best_pipe_ms) {
        found_valid_m = true;
        best_m = m;
        selected_l0=cut;
        const uint32_t naive=work.num_layers/2;
        out.naive_50_50_feasible=naive>=lo && naive<=hi;
        naive_pipe_ms=out.naive_50_50_feasible?schedule(naive):0;
        best_scratch0=sc0;best_scratch1=sc1;
        best_wire=total_wire;
        best_tok_mb = tok_mb;
        best_act_bytes = act_bytes;
        best_bounce_bytes = bounce_bytes;
        best_tc_ms = tc_mb;
        best_pipe_ms = pipe_ms;
      }
    }

    if (!found_valid_m) {
      out.status = found_capacity?DualGpuKvPipeStatus::HostBounceCapExceeded:DualGpuKvPipeStatus::InsufficientDualVram;
      out.combined_vram_capacity_bytes = combined_vram;
      return out;
    }

    best_l0=selected_l0;best_l1=work.num_layers-best_l0;
    stage0_ms=best_l0*layer_ms_gpu0;stage1_ms=best_l1*layer_ms_gpu1;
    out.nv_h2d_bytes=best_wire.nv_h2d_bytes;out.nv_d2h_bytes=best_wire.nv_d2h_bytes;
    out.amd_d2h_bytes=best_wire.amd_d2h_bytes;out.amd_h2d_bytes=best_wire.amd_h2d_bytes;
    out.host_handoffs=best_wire.layer_fences;
    const double t0_best = stage0_ms / static_cast<double>(best_m);
    const double t1_best = stage1_ms / static_cast<double>(best_m);

    out.status = DualGpuKvPipeStatus::PlannedDualGpu;
    out.dual_gpu_active = true;
    out.pcie_overlap_hidden = (best_tc_ms <= (std::max)(t0_best, t1_best)) &&
        (!directional||!work.return_bytes_per_mb);
    out.layers_gpu0 = best_l0;
    out.layers_gpu1 = best_l1;
    out.micro_batch_count = best_m;
    out.tokens_per_micro_batch = best_tok_mb;
    out.gpu0_vram_used_bytes = sota_common::saturating_add_u64(
        sota_common::saturating_mul_u64(per_layer_bytes,best_l0),topo.gpu0.non_layer_vram_bytes+best_scratch0);
    out.gpu1_vram_used_bytes = sota_common::saturating_add_u64(
        sota_common::saturating_mul_u64(per_layer_bytes,best_l1),topo.gpu1.non_layer_vram_bytes+best_scratch1);
    out.combined_vram_capacity_bytes = combined_vram;
    out.activation_bytes_per_mb = best_act_bytes;
    out.host_bounce_bytes = best_bounce_bytes;
    out.stage0_ms = stage0_ms;
    out.stage1_ms = stage1_ms;
    out.pcie_xfer_ms_per_mb = best_tc_ms;
    out.pipeline_total_ms = best_pipe_ms;
    out.baseline_gpu0_ms = baseline_gpu0_ms;
    out.bubble_fraction = (best_pipe_ms > 0.0 && std::isfinite(best_pipe_ms))
                              ? std::clamp(sota_common::sanitize_finite_f64(
                                               1.0 - (stage0_ms + stage1_ms) / (2.0 * best_pipe_ms), 0.0),
                                           0.0, 1.0)
                              : 0.0;
    out.effective_speedup = (best_pipe_ms > 0.0 && std::isfinite(best_pipe_ms))
                                ? sota_common::sanitize_finite_f64(baseline_gpu0_ms / best_pipe_ms, 1.0)
                                : 1.0;
    out.naive_50_50_speedup = (naive_pipe_ms > 0.0 && std::isfinite(naive_pipe_ms))
                                  ? sota_common::sanitize_finite_f64(baseline_gpu0_ms / naive_pipe_ms, 0.0)
                                  : 0.0;
    return out;
#endif
  }
};

}  // namespace strata::core
