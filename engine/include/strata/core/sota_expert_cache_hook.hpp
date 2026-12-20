#pragma once
#ifndef STRATA_CORE_SOTA_EXPERT_CACHE_HOOK_HPP
#define STRATA_CORE_SOTA_EXPERT_CACHE_HOOK_HPP

// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// engine/include/strata/core/sota_expert_cache_hook.hpp
// Host-guarded, default-OFF SOTA execution-loop hook for expert_cache.cpp.
// Bridges MallPin-MoE, Pre-Gated MoE, and PLE-MALL joint prefetch.
// Hard invariants: Default OFF, 0-SSD PASS, MALL <= 52 MiB (gfx1101) / 2.4 MiB (sm_86), FP8/HC_Q8 rejected.

#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)

#include "strata/core/mallpin_speculative_moe.hpp"
#include "strata/core/ple_mall_joint_prefetch.hpp"
#include "strata/core/pregated_moe_scheduler.hpp"
#include "strata/core/sota_common_primitives.hpp"
#include "strata/core/strata_opt_common.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <unordered_set>
#include <vector>

namespace strata::core {

inline constexpr const char* kEnvSotaEcAutopilot = "STRATA_SOTA_AUTOPILOT";
inline constexpr const char* kEnvSotaEcKvFp8Guard = "STRATA_KV_FP8";
inline constexpr const char* kEnvSotaEcExpertFp8Guard = "STRATA_EXPERT_FP8";
inline constexpr const char* kEnvSotaEcHcQ8Guard = "STRATA_HC_Q8";
inline constexpr const char* kEnvSotaEcAllowSsdSpill = "STRATA_ALLOW_SSD_KV_SPILL";
inline constexpr const char* kEnvSotaEcGdnQuantUnsafe = "STRATA_GDN_QUANT_UNSAFE";

inline constexpr std::uint64_t kSotaEcRx7800XtMallCapBytes = sota_common::kRx7800XtMallSafePinBytes;
inline constexpr std::uint64_t kSotaEcRtx3060L2CapBytes = kPleMallRtx3060L2SafePinBytes;

enum class SotaExpertCacheTargetGpu : std::uint8_t {
    Rx7800XtGfx1101 = 0,
    Rtx3060Sm86 = 1,
    DualRx7800XtRtx3060 = 2,
};

enum class SotaExpertCacheHookStatus : std::uint8_t {
    DisabledOff = 0,
    Ok = 1,
    Fp8Rejected = 2,
    SsdOffloadBlocked = 3,
    EmptyWorkload = 4,
};

struct SotaExpertCacheFlags {
    bool autopilot = false;
    bool mallpin_spec_moe = false;
    bool pregated_moe_sched = false;
    bool ple_mall_prefetch = false;

    constexpr bool any_active() const noexcept {
        return mallpin_spec_moe || pregated_moe_sched || ple_mall_prefetch;
    }
};

namespace sota_ec_detail {

inline bool is_explicit_zero(const char* name) noexcept {
    return sota_common::env_flag_explicitly_disabled(name);
}

inline bool is_unset_or_zero(const char* name) noexcept {
    const char* v = opt::detail::read_env_cstr(name);
    return v == nullptr || v[0] == '\0' || (v[0] == '0' && v[1] == '\0');
}

inline bool fp8_env_violation() noexcept {
    return !is_unset_or_zero(kEnvSotaEcKvFp8Guard) || !is_unset_or_zero(kEnvSotaEcExpertFp8Guard);
}

inline bool ssd_env_violation() noexcept {
    return !is_unset_or_zero(kEnvSotaEcAllowSsdSpill);
}

inline std::atomic<bool>& telemetry_emitted_flag() noexcept {
    static std::atomic<bool> emitted{false};
    return emitted;
}

inline std::uint64_t cap_bytes_for_target(SotaExpertCacheTargetGpu target) noexcept {
    return (target == SotaExpertCacheTargetGpu::Rtx3060Sm86) ? kSotaEcRtx3060L2CapBytes
                                                             : kSotaEcRx7800XtMallCapBytes;
}

inline const char* target_gpu_name(SotaExpertCacheTargetGpu target) noexcept {
    switch (target) {
        case SotaExpertCacheTargetGpu::Rx7800XtGfx1101: return "RX7800XT(gfx1101)";
        case SotaExpertCacheTargetGpu::Rtx3060Sm86: return "RTX3060(sm_86)";
        case SotaExpertCacheTargetGpu::DualRx7800XtRtx3060: return "RX7800XT(gfx1101)+RTX3060(sm_86)";
    }
    return "UNKNOWN";
}

}  // namespace sota_ec_detail

inline constexpr SotaExpertCacheTargetGpu sota_expert_cache_default_target_gpu() noexcept {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    return SotaExpertCacheTargetGpu::Rx7800XtGfx1101;
#elif defined(__CUDACC__) || defined(STRATA_USE_CUDA)
    return SotaExpertCacheTargetGpu::Rtx3060Sm86;
#else
    return SotaExpertCacheTargetGpu::Rx7800XtGfx1101;
#endif
}

inline SotaExpertCacheFlags sota_expert_cache_read_flags() noexcept {
    SotaExpertCacheFlags f{};
    f.autopilot = env_flag_enabled(kEnvSotaEcAutopilot);
    f.mallpin_spec_moe =
        mallpin_spec_moe_enabled() || (f.autopilot && !sota_ec_detail::is_explicit_zero("STRATA_MALLPIN_SPEC_MOE"));
    f.pregated_moe_sched =
        pregated_moe_sched_enabled() || (f.autopilot && !sota_ec_detail::is_explicit_zero(kEnvPregatedMoeSched));
    f.ple_mall_prefetch =
        ple_mall_prefetch_enabled() || (f.autopilot && !sota_ec_detail::is_explicit_zero(kEnvPleMallPrefetch));
    return f;
}

inline bool sota_expert_cache_hook_active() noexcept {
    return sota_expert_cache_read_flags().any_active();
}

struct SotaExpertCachePrefetchRequest {
    SotaExpertCacheTargetGpu target_gpu = sota_expert_cache_default_target_gpu();
    std::uint32_t layer_index = 0u;
    std::uint32_t num_layers = 40u;
    std::uint32_t num_experts = 128u;
    std::uint64_t expert_blob_bytes = kDefaultMoeExpertBytes;
    std::uint64_t requested_mall_budget_bytes = kSotaEcRx7800XtMallCapBytes;
    std::uint32_t batch_tokens = 1u;
    std::uint64_t ple_row_bytes = 0u;
    double layer_l_compute_us = 0.0;
    double prefetch_overlap_ratio = 0.5;
    std::uint32_t lookahead_top_k = 4u;
    std::vector<SpeculativeDraftNode> draft_nodes;
    std::vector<std::uint32_t> current_layer_experts;
    std::vector<std::uint32_t> layer_l_tokens;
    std::vector<std::uint32_t> layer_l1_prefetch_tokens;
    std::vector<PredictedMoeExpert> layer_l1_predicted_experts;
    bool enable_zen5_cpu_spillover = true;
    bool request_fp8 = false;
    bool request_ssd_offload = false;
    bool force_plan_when_env_off = false;
};

struct SotaExpertCachePrefetchPlan {
    bool active = false;
    bool invariants_ok = true;
    bool zero_ssd_pass_verified = true;
    bool ssd_offload_blocked = false;
    bool fp8_rejected = false;
    SotaExpertCacheHookStatus status = SotaExpertCacheHookStatus::DisabledOff;
    SotaExpertCacheTargetGpu target_gpu = SotaExpertCacheTargetGpu::Rx7800XtGfx1101;
    SotaExpertCacheFlags flags{};
    std::uint64_t effective_cache_pin_cap_bytes = 0u;
    std::uint64_t total_pinned_bytes = 0u;
    std::uint64_t ssd_io_bytes = 0u;
    std::uint32_t ssd_writes_issued = 0u;
    bool mallpin_ran = false;
    MallPinExecutionPlan mallpin_plan{};
    bool pregated_ran = false;
    std::vector<PrefetchCandidate> predicted_next_experts;
    LayerSchedulePlan hetero_schedule{};
    bool ple_mall_ran = false;
    PleMallJointPlan ple_mall_plan{};
};

inline SotaExpertCachePrefetchPlan sota_expert_cache_plan_prefetch(
    const SotaExpertCachePrefetchRequest& req,
    const CrossLayerCoactivationPredictor* predictor = nullptr) {
    SotaExpertCachePrefetchPlan out{};
    out.target_gpu = req.target_gpu;

    if (req.request_fp8) {
        out.fp8_rejected = true;
        out.invariants_ok = false;
        out.status = SotaExpertCacheHookStatus::Fp8Rejected;
        return out;
    }
    const SotaExpertCacheFlags env_flags = sota_expert_cache_read_flags();
    if (!req.force_plan_when_env_off && !env_flags.any_active()) return out;

    if (sota_ec_detail::fp8_env_violation()) {
        out.fp8_rejected = true;
        out.invariants_ok = false;
        out.status = SotaExpertCacheHookStatus::Fp8Rejected;
        return out;
    }
    if (sota_ec_detail::ssd_env_violation()) {
        out.ssd_offload_blocked = true;
        out.invariants_ok = false;
        out.status = SotaExpertCacheHookStatus::SsdOffloadBlocked;
        return out;
    }
    if (!sota_ec_detail::is_unset_or_zero(kEnvSotaEcHcQ8Guard) ||
        !sota_ec_detail::is_unset_or_zero(kEnvSotaEcGdnQuantUnsafe) ||
        sota_common::runtime_invariants_violated()) {
        out.invariants_ok = false;
        out.status = SotaExpertCacheHookStatus::DisabledOff;
        return out;
    }

    out.flags = env_flags;
    if (req.force_plan_when_env_off && !out.flags.any_active()) {
        out.flags.mallpin_spec_moe = true;
        out.flags.pregated_moe_sched = true;
        out.flags.ple_mall_prefetch = true;
    }

    out.active = true;
    out.ssd_offload_blocked = req.request_ssd_offload;

    const std::uint64_t hw_cap = sota_ec_detail::cap_bytes_for_target(req.target_gpu);
    out.effective_cache_pin_cap_bytes =
        (std::min)(req.requested_mall_budget_bytes == 0u ? hw_cap : req.requested_mall_budget_bytes, hw_cap);

    if (req.draft_nodes.empty() && req.current_layer_experts.empty() &&
        req.layer_l_tokens.empty() && req.layer_l1_predicted_experts.empty()) {
        if (out.ssd_offload_blocked) out.invariants_ok = false;
        out.status = out.ssd_offload_blocked ? SotaExpertCacheHookStatus::SsdOffloadBlocked
                                             : SotaExpertCacheHookStatus::EmptyWorkload;
        return out;
    }

    if (out.flags.mallpin_spec_moe && !req.draft_nodes.empty()) {
        MallPinConfig mp_cfg{};
        mp_cfg.mall_pin_budget_bytes = out.effective_cache_pin_cap_bytes;
        mp_cfg.default_expert_bytes = req.expert_blob_bytes;
        mp_cfg.enable_rtx3060_spillover = (req.target_gpu == SotaExpertCacheTargetGpu::DualRx7800XtRtx3060);
        mp_cfg.enable_zen5_cpu_spillover = req.enable_zen5_cpu_spillover;
        out.mallpin_plan = MallPinSpeculativeMoePlanner(mp_cfg).plan(req.draft_nodes);
        out.mallpin_ran = true;
        out.total_pinned_bytes = (std::max)(out.total_pinned_bytes, out.mallpin_plan.stats.max_microbatch_mall_bytes);
    }

    if (out.flags.pregated_moe_sched) {
        if (predictor != nullptr && !req.current_layer_experts.empty() && req.lookahead_top_k > 0u) {
            out.predicted_next_experts =
                predictor->predict_next_layer(req.layer_index, req.current_layer_experts, req.lookahead_top_k);
        }

        HeteroHardwareProfile hw_prof =
            (req.target_gpu == SotaExpertCacheTargetGpu::DualRx7800XtRtx3060)
                ? HeteroHardwareProfile::rx7800xt_plus_rtx3060_dual_gpu()
                : HeteroHardwareProfile::rx7800xt_single_gpu();
        if (req.target_gpu == SotaExpertCacheTargetGpu::Rtx3060Sm86) {
            hw_prof.primary_gpu_physical_gib = 12.0;
            hw_prof.primary_gpu_safe_vram_mib = 11264.0;
            hw_prof.primary_gpu_bw_gbps = 280.8;
            hw_prof.primary_gpu_tflops = 24.0;
            hw_prof.primary_gpu_launch_us = 18.0;
            hw_prof.has_secondary_gpu = false;
        }
        hw_prof.nvme_write_allowed = false;

        const double safe_overlap =
            std::clamp(sota_common::sanitize_finite_f64(req.prefetch_overlap_ratio, 0.5), 0.0, 1.0);
        const std::uint32_t next_layer =
            (req.layer_index < (std::numeric_limits<std::uint32_t>::max)()) ? (req.layer_index + 1u)
                                                                            : req.layer_index;
        std::vector<ExpertPlacementRequest> place_reqs;
        auto push_req = [&](std::uint32_t layer, std::uint32_t eid, double conf) {
            ExpertPlacementRequest pr{};
            pr.layer = layer;
            pr.expert_id = eid;
            pr.residency = ExpertResidency::HostRamDdr5;
            pr.expert_bytes = req.expert_blob_bytes;
            pr.batch_tokens = req.batch_tokens;
            pr.prefetch_overlap_ratio = safe_overlap;
            pr.lookahead_confidence = conf;
            place_reqs.push_back(pr);
        };
        if (!out.predicted_next_experts.empty()) {
            place_reqs.reserve(out.predicted_next_experts.size());
            for (const auto& c : out.predicted_next_experts) {
                push_req(next_layer, c.expert_id,
                         std::isfinite(c.confidence) ? static_cast<double>(c.confidence) : 0.0);
            }
        } else if (!req.current_layer_experts.empty()) {
            place_reqs.reserve(req.current_layer_experts.size());
            for (std::uint32_t eid : req.current_layer_experts) push_req(req.layer_index, eid, 0.0);
        }

        if (!place_reqs.empty()) {
            out.hetero_schedule = HeteroExpertPlacementPlanner(hw_prof).plan_layer(place_reqs);
            out.pregated_ran = true;
            out.ssd_writes_issued = out.hetero_schedule.total_ssd_writes;
        }
    }

    if (out.flags.ple_mall_prefetch) {
        PleMallPlannerConfig ple_cfg = (req.target_gpu == SotaExpertCacheTargetGpu::Rtx3060Sm86)
                                           ? PleMallPlannerConfig::for_rtx3060()
                                           : PleMallPlannerConfig::for_rx7800xt();
        ple_cfg.safe_pin_budget_bytes = out.effective_cache_pin_cap_bytes;
        ple_cfg.enforce_zero_ssd_pass = true;
        ple_cfg.spill_tier = PleMallStorageTier::HostDdr5Pinned;

        PleMallLayerRequest ple_req{};
        ple_req.layer_index = req.layer_index;
        ple_req.ple_row_bytes = req.ple_row_bytes;
        ple_req.layer_l_tokens = req.layer_l_tokens;
        ple_req.layer_l1_prefetch_tokens = req.layer_l1_prefetch_tokens;
        ple_req.layer_l_compute_us = (std::max)(0.0, sota_common::sanitize_finite_f64(req.layer_l_compute_us, 0.0));
        ple_req.request_ssd_offload = req.request_ssd_offload;

        if (!req.layer_l1_predicted_experts.empty()) {
            ple_req.layer_l1_experts = req.layer_l1_predicted_experts;
        } else if (!out.predicted_next_experts.empty()) {
            ple_req.layer_l1_experts.reserve(out.predicted_next_experts.size());
            for (const auto& c : out.predicted_next_experts) {
                ple_req.layer_l1_experts.push_back(PredictedMoeExpert{
                    c.expert_id, req.expert_blob_bytes,
                    std::isfinite(c.confidence) ? static_cast<double>(c.confidence) : 0.0, false});
            }
        } else if (!req.draft_nodes.empty()) {
            std::unordered_set<std::uint32_t> seen;
            for (const auto& node : req.draft_nodes) {
                for (std::uint32_t eid : node.expert_ids) {
                    if (seen.insert(eid).second) {
                        ple_req.layer_l1_experts.push_back(
                            PredictedMoeExpert{eid, req.expert_blob_bytes, 1.0, false});
                    }
                }
            }
        }

        if (ple_req.ple_row_bytes > 0u || !ple_req.layer_l1_experts.empty()) {
            out.ple_mall_plan = PleMallJointPrefetchPlanner(ple_cfg).plan(ple_req);
            out.ple_mall_ran = true;
            out.ssd_offload_blocked = out.ssd_offload_blocked || out.ple_mall_plan.ssd_offload_blocked;
            out.ssd_io_bytes = out.ple_mall_plan.ssd_io_bytes;
            out.total_pinned_bytes = (std::max)(out.total_pinned_bytes, out.ple_mall_plan.total_pinned_bytes);
        }
    }

    if (out.total_pinned_bytes > out.effective_cache_pin_cap_bytes || out.ssd_offload_blocked) {
        out.invariants_ok = false;
    }
    out.status = out.ssd_offload_blocked ? SotaExpertCacheHookStatus::SsdOffloadBlocked
                                         : SotaExpertCacheHookStatus::Ok;
    return out;
}

inline bool sota_expert_cache_emit_telemetry_once(
    const char* tag = "expert_cache",
    std::int64_t n_layers = 0,
    std::int64_t n_experts = 0,
    std::int64_t n_slots = 0,
    std::int64_t blob_bytes = 0,
    SotaExpertCacheTargetGpu target_gpu = sota_expert_cache_default_target_gpu(),
    std::FILE* out = stderr) noexcept {
    if (!sota_expert_cache_hook_active()) return false;
    auto& emitted = sota_ec_detail::telemetry_emitted_flag();
    if (emitted.load(std::memory_order_relaxed)) return false;
    bool expected = false;
    if (!emitted.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) return false;

    const SotaExpertCacheFlags f = sota_expert_cache_read_flags();
    const double cap_mib = static_cast<double>(sota_ec_detail::cap_bytes_for_target(target_gpu)) / (1024.0 * 1024.0);
    std::FILE* stream = (out != nullptr) ? out : stderr;
    std::fprintf(
        stream,
        "[strata-sota-ec] tag=%s arch=%s cache_pin_cap=%.2fMiB "
        "flags(autopilot=%d,mallpin=%d,pregated=%d,ple_mall=%d) "
        "cache(L=%lld,E=%lld,slots=%lld,blob=%lldB) "
        "zero_ssd=%s fp8=%s\n",
        (tag != nullptr && tag[0] != '\0') ? tag : "expert_cache",
        sota_ec_detail::target_gpu_name(target_gpu), cap_mib,
        f.autopilot ? 1 : 0, f.mallpin_spec_moe ? 1 : 0, f.pregated_moe_sched ? 1 : 0,
        f.ple_mall_prefetch ? 1 : 0, static_cast<long long>(n_layers), static_cast<long long>(n_experts),
        static_cast<long long>(n_slots), static_cast<long long>(blob_bytes),
        sota_ec_detail::ssd_env_violation() ? "BLOCKED_0SSD" : "PASS",
        sota_ec_detail::fp8_env_violation() ? "REJECTED" : "OFF_OK");
    std::fflush(stream);
    return true;
}

inline void sota_expert_cache_reset_telemetry_for_test() noexcept {
    sota_ec_detail::telemetry_emitted_flag().store(false, std::memory_order_release);
}

}  // namespace strata::core

#endif  // !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
#endif  // STRATA_CORE_SOTA_EXPERT_CACHE_HOOK_HPP
