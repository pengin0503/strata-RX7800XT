#pragma once
#ifndef STRATA_CORE_SOTA_PREFILL_HOOK_HPP
#define STRATA_CORE_SOTA_PREFILL_HOOK_HPP

// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// engine/include/strata/core/sota_prefill_hook.hpp
// Host-guarded, default-OFF SOTA execution-loop hook for prefill chunking,
// Cascade Shared-Prefix Attention, and RDNA3/Ampere WMMA tile planning.
// Hard invariants: Default OFF, dynamic env reads, 0-SSD PASS, FP8/HC_Q8 rejected, GDN Linear-Only.

#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)

#include "strata/core/cascade_shared_prefix_attention.hpp"
#include "strata/core/chunked_prefill_scheduler.hpp"
#include "strata/core/rdna3_wmma_tile_planner.hpp"
#include "strata/core/sota_common_primitives.hpp"
#include "strata/core/strata_opt_common.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <type_traits>
#include <vector>

namespace strata::core {

inline constexpr const char* kEnvSotaPrefillAutopilot = "STRATA_SOTA_AUTOPILOT";
inline constexpr const char* kEnvSotaPrefillCascade = "STRATA_CASCADE_PREFIX_ATTN";
inline constexpr const char* kEnvSotaPrefillChunked = "STRATA_CHUNKED_PREFILL_SCHED";
inline constexpr const char* kEnvSotaPrefillWmma = "STRATA_RDNA3_WMMA_PLANNER";
inline constexpr const char* kEnvSotaPrefillKvFp8 = "STRATA_KV_FP8";
inline constexpr const char* kEnvSotaPrefillHcQ8 = "STRATA_HC_Q8";
inline constexpr const char* kEnvSotaPrefillAllowSsdKvSpill = "STRATA_ALLOW_SSD_KV_SPILL";
inline constexpr const char* kEnvSotaPrefillZeroSsdPass = "STRATA_ZERO_SSD_PASS";
inline constexpr const char* kEnvSotaPrefillGdnQuantUnsafe = "STRATA_GDN_QUANT_UNSAFE";
inline constexpr const char* kEnvSotaPrefillGdnLinearOnly = "STRATA_GDN_LINEAR_ONLY";

inline constexpr std::uint32_t kSotaPrefillRx7800XtSafeVramMiB = kChunkedPrefillRx7800XtSafeHipCapMiB;
inline constexpr std::uint32_t kSotaPrefillRtx3060SafeVramMiB = 11264u;
inline constexpr std::uint32_t kSotaPrefillDualGpuSafeVramMiB =
    kSotaPrefillRx7800XtSafeVramMiB + kSotaPrefillRtx3060SafeVramMiB;

enum class SotaPrefillTargetArch : std::uint8_t {
    Rx7800XtGfx1101 = 0,
    Rtx3060Sm86 = 1,
    DualGpu28G = 2,
};

inline constexpr const char* sota_prefill_arch_name(SotaPrefillTargetArch arch) noexcept {
    switch (arch) {
        case SotaPrefillTargetArch::Rx7800XtGfx1101: return "gfx1101";
        case SotaPrefillTargetArch::Rtx3060Sm86: return "sm_86";
        case SotaPrefillTargetArch::DualGpu28G: return "gfx1101+sm_86";
    }
    return "gfx1101";
}

namespace sota_prefill_hook_detail {

inline bool is_env_char_or_unset(const char* name, char expected) noexcept {
    const char* v = opt::detail::read_env_cstr(name);
    return v == nullptr || v[0] == '\0' || (v[0] == expected && v[1] == '\0');
}

inline bool is_explicit_zero(const char* name) noexcept {
    return sota_common::env_flag_explicitly_disabled(name);
}

struct PrefillInvariantStatus {
    bool fp8_viol = false;
    bool hc_q8_viol = false;
    bool ssd_viol = false;
    bool gdn_viol = false;
    bool ok = true;
};

inline PrefillInvariantStatus check_invariants(
    bool request_fp8_kv, bool request_hc_q8, bool request_ssd_spill,
    std::uint64_t ssd_spill_bytes, bool request_gdn_quant,
    CascadeKvDtype kv_dtype, WmmaDType wmma_dtype) noexcept {
    PrefillInvariantStatus s{};
    s.fp8_viol = request_fp8_kv || is_fp8_kv_dtype(kv_dtype) || wmma_dtype_is_fp8(wmma_dtype) ||
                 !is_env_char_or_unset(kEnvSotaPrefillKvFp8, '0');
    s.hc_q8_viol = request_hc_q8 || !is_env_char_or_unset(kEnvSotaPrefillHcQ8, '0');
    s.ssd_viol = request_ssd_spill || (ssd_spill_bytes > 0u) ||
                 !is_env_char_or_unset(kEnvSotaPrefillAllowSsdKvSpill, '0') ||
                 !is_env_char_or_unset(kEnvSotaPrefillZeroSsdPass, '1');
    s.gdn_viol = request_gdn_quant ||
                 !is_env_char_or_unset(kEnvSotaPrefillGdnQuantUnsafe, '0') ||
                 !is_env_char_or_unset(kEnvSotaPrefillGdnLinearOnly, '1');
    s.ok = !s.fp8_viol && !s.hc_q8_viol && !s.ssd_viol && !s.gdn_viol &&
           !sota_common::runtime_invariants_violated() && kChunkedPrefillZeroSsdPass;
    return s;
}

inline CascadeHardwareTarget to_cascade_target(SotaPrefillTargetArch arch) noexcept {
    switch (arch) {
        case SotaPrefillTargetArch::Rx7800XtGfx1101: return CascadeHardwareTarget::Rx7800Xt;
        case SotaPrefillTargetArch::Rtx3060Sm86: return CascadeHardwareTarget::Rtx3060;
        case SotaPrefillTargetArch::DualGpu28G: return CascadeHardwareTarget::DualGpu28G;
    }
    return CascadeHardwareTarget::Rx7800Xt;
}

inline constexpr WmmaArchProfile to_wmma_arch(SotaPrefillTargetArch arch) noexcept {
    return (arch == SotaPrefillTargetArch::Rtx3060Sm86) ? WmmaArchProfile::rtx3060_sm86()
                                                        : WmmaArchProfile::rx7800xt_gfx1101();
}

inline constexpr std::uint32_t default_safe_vram_cap_mib(SotaPrefillTargetArch arch) noexcept {
    switch (arch) {
        case SotaPrefillTargetArch::Rx7800XtGfx1101: return kSotaPrefillRx7800XtSafeVramMiB;
        case SotaPrefillTargetArch::Rtx3060Sm86: return kSotaPrefillRtx3060SafeVramMiB;
        case SotaPrefillTargetArch::DualGpu28G: return kSotaPrefillDualGpuSafeVramMiB;
    }
    return kSotaPrefillRx7800XtSafeVramMiB;
}

inline std::atomic<bool>& telemetry_emitted_flag() noexcept {
    static std::atomic<bool> emitted{false};
    return emitted;
}

}  // namespace sota_prefill_hook_detail

struct SotaPrefillEffectiveFlags {
    bool autopilot = false;
    bool cascade_prefix_attn = false;
    bool chunked_prefill_sched = false;
    bool rdna3_wmma_planner = false;

    [[nodiscard]] constexpr bool any_active() const noexcept {
        return autopilot || cascade_prefix_attn || chunked_prefill_sched || rdna3_wmma_planner;
    }

    [[nodiscard]] constexpr std::uint32_t enabled_count() const noexcept {
        return static_cast<std::uint32_t>(cascade_prefix_attn) +
               static_cast<std::uint32_t>(chunked_prefill_sched) +
               static_cast<std::uint32_t>(rdna3_wmma_planner);
    }
};

static_assert(std::is_trivially_copyable_v<SotaPrefillEffectiveFlags>,
              "SotaPrefillEffectiveFlags must remain trivially copyable.");

[[nodiscard]] inline SotaPrefillEffectiveFlags sota_prefill_read_effective_flags() noexcept {
    SotaPrefillEffectiveFlags flags{};
    flags.autopilot = env_flag_enabled(kEnvSotaPrefillAutopilot);
    flags.cascade_prefix_attn =
        cascade_prefix_attn_enabled() ||
        (flags.autopilot && !sota_prefill_hook_detail::is_explicit_zero(kEnvSotaPrefillCascade));
    flags.chunked_prefill_sched =
        chunked_prefill_sched_enabled() ||
        (flags.autopilot && !sota_prefill_hook_detail::is_explicit_zero(kEnvSotaPrefillChunked));
    flags.rdna3_wmma_planner =
        rdna3_wmma_planner_enabled() ||
        (flags.autopilot && !sota_prefill_hook_detail::is_explicit_zero(kEnvSotaPrefillWmma));
    return flags;
}

[[nodiscard]] inline bool sota_prefill_hook_active() noexcept {
    return sota_prefill_read_effective_flags().any_active();
}

[[nodiscard]] inline bool sota_prefill_invariants_ok(
    bool request_fp8_kv = false,
    bool request_hc_q8 = false,
    bool request_ssd_spill = false,
    std::uint64_t ssd_spill_bytes = 0u,
    bool request_gdn_quant = false,
    CascadeKvDtype kv_dtype = CascadeKvDtype::Fp16,
    WmmaDType wmma_dtype = WmmaDType::FP16) noexcept {
    return sota_prefill_hook_detail::check_invariants(
               request_fp8_kv, request_hc_q8, request_ssd_spill,
               ssd_spill_bytes, request_gdn_quant, kv_dtype, wmma_dtype)
        .ok;
}

struct SotaPrefillChunkInput {
    std::uint64_t request_id = 1u;
    std::uint32_t prompt_tokens = 0u;
    std::uint32_t prefill_done_tokens = 0u;
    std::uint32_t active_decode_tokens = 0u;
    std::uint32_t requested_token_budget = kChunkedPrefillDefaultBudget;
    std::uint32_t vram_used_mib = 0u;
    std::uint32_t vram_cap_mib = 0u;
    std::uint32_t vram_safety_floor_mib = 512u;
    double kv_mib_per_token = 0.0625;
    std::uint64_t gemm_n = 4096u;
    std::uint64_t gemm_k = 4096u;
    std::uint32_t num_q_heads = 16u;
    std::uint32_t num_kv_heads = 2u;
    std::uint32_t head_dim = 128u;
    std::uint32_t page_align_tokens = 1u;
    std::uint32_t min_shared_tokens = 1u;
    SotaPrefillTargetArch target_arch = SotaPrefillTargetArch::Rx7800XtGfx1101;
    CascadeLayerKind layer_kind = CascadeLayerKind::SoftmaxAttention;
    CascadeKvDtype kv_dtype = CascadeKvDtype::Fp16;
    WmmaDType wmma_dtype = WmmaDType::FP16;
    const std::vector<CascadeRequestTokens>* batch_requests = nullptr;
    std::uint64_t pinned_host_ram_budget_bytes = 0u;
    bool request_fp8_kv = false;
    bool request_hc_q8 = false;
    bool request_ssd_spill = false;
    std::uint64_t ssd_spill_bytes = 0u;
    bool request_gdn_quant = false;
};

struct SotaPrefillChunkPlan {
    bool active = false;
    bool invariants_ok = true;
    bool zero_ssd_pass_enforced = true;
    bool fp8_rejected = false;
    bool hc_q8_rejected = false;
    bool ssd_spill_rejected = false;
    bool gdn_linear_bypassed = false;
    SotaPrefillTargetArch target_arch = SotaPrefillTargetArch::Rx7800XtGfx1101;
    bool chunked_prefill_active = false;
    std::uint32_t effective_token_budget = 0u;
    std::uint32_t planned_chunk_tokens = 0u;
    std::uint32_t remaining_prompt_tokens = 0u;
    std::uint32_t vram_headroom_mib = 0u;
    bool vram_throttled = false;
    bool finishes_prefill = false;
    std::uint64_t ssd_spill_bytes = 0u;
    bool cascade_attention_active = false;
    CascadePlanStatus cascade_status = CascadePlanStatus::DisabledByEnv;
    std::uint32_t cascade_active_levels = 0u;
    std::uint64_t cascade_bytes_saved = 0u;
    double cascade_savings_ratio = 0.0;
    std::uint32_t cascade_total_workgroups = 0u;
    bool cascade_requires_lse_merge = false;
    bool cascade_l0_fits_fast_cache = true;
    bool wmma_planner_active = false;
    WmmaPlanStatus wmma_status = WmmaPlanStatus::Ok;
    WmmaKernelPath wmma_path = WmmaKernelPath::Invalid;
    std::uint32_t wmma_tile_m = 0u;
    std::uint32_t wmma_tile_n = 0u;
    std::uint32_t wmma_tile_k = 0u;
    std::uint32_t wmma_threads_per_wg = 0u;
    std::uint32_t wmma_lds_bytes = 0u;
    std::uint32_t wmma_estimated_vgprs = 0u;
    std::uint32_t wmma_waves_per_simd = 0u;
    std::uint32_t wmma_grid_x = 0u;
    std::uint32_t wmma_grid_y = 0u;
    bool wmma_use_lds_xor_swizzle = false;
    float wmma_zero_cancel_ulp_eps = 0.0f;
};

static_assert(std::is_trivially_copyable_v<SotaPrefillChunkPlan>,
              "SotaPrefillChunkPlan must remain a trivially copyable POD struct.");

[[nodiscard]] inline SotaPrefillChunkPlan sota_prefill_plan_chunk(
    const SotaPrefillChunkInput& input,
    ChunkedPrefillScheduler* custom_scheduler = nullptr) noexcept {
    SotaPrefillChunkPlan plan{};
    const std::uint32_t remaining = (input.prompt_tokens > input.prefill_done_tokens)
                                        ? (input.prompt_tokens - input.prefill_done_tokens)
                                        : 0u;
    plan.target_arch = input.target_arch;
    plan.remaining_prompt_tokens = remaining;
    plan.planned_chunk_tokens = remaining;
    plan.finishes_prefill = (remaining > 0u);
    plan.zero_ssd_pass_enforced = kChunkedPrefillZeroSsdPass;
    plan.gdn_linear_bypassed = (input.layer_kind == CascadeLayerKind::GdnLinearRecurrence);

    const auto inv = sota_prefill_hook_detail::check_invariants(
        input.request_fp8_kv, input.request_hc_q8, input.request_ssd_spill,
        input.ssd_spill_bytes, input.request_gdn_quant, input.kv_dtype, input.wmma_dtype);
    plan.invariants_ok = inv.ok;
    plan.fp8_rejected = inv.fp8_viol;
    plan.hc_q8_rejected = inv.hc_q8_viol;
    plan.ssd_spill_rejected = inv.ssd_viol;
    if (inv.ssd_viol) {
        plan.zero_ssd_pass_enforced = false;
        plan.ssd_spill_bytes = input.ssd_spill_bytes;
    }

    const SotaPrefillEffectiveFlags flags = sota_prefill_read_effective_flags();
    if (!flags.any_active() || !inv.ok) return plan;
    plan.active = true;

    if (flags.chunked_prefill_sched) {
        const std::uint32_t hw_safe_vram_cap =
            sota_prefill_hook_detail::default_safe_vram_cap_mib(input.target_arch);
        const std::uint32_t vram_cap =
            (input.vram_cap_mib > 0u) ? (std::min)(input.vram_cap_mib, hw_safe_vram_cap) : hw_safe_vram_cap;
        const std::uint32_t aligned_budget = align_token_budget_to_tile(
            (input.requested_token_budget > 0u) ? input.requested_token_budget : kChunkedPrefillDefaultBudget,
            kChunkedPrefillWmmaTile);

        plan.chunked_prefill_active = true;
        plan.effective_token_budget = aligned_budget;

        if (custom_scheduler != nullptr) {
            try {
                const StepPlan step = custom_scheduler->schedule_step(input.vram_used_mib);
                plan.effective_token_budget = step.token_budget;
                plan.vram_headroom_mib = step.vram_headroom_mib_before;
                plan.vram_throttled = step.vram_throttled;
                plan.zero_ssd_pass_enforced = (custom_scheduler->stats().total_ssd_spills == 0u);
                if (!plan.zero_ssd_pass_enforced) {
                    plan.invariants_ok = false;
                    plan.ssd_spill_rejected = true;
                    plan.active = false;
                    plan.chunked_prefill_active = false;
                    return plan;
                }
                std::uint32_t req_chunk = 0u;
                bool req_finished = false;
                bool matched_req = false;
                for (const ScheduledSlice& sl : step.prefill_slices) {
                    if (sl.request_id == input.request_id) {
                        req_chunk = static_cast<std::uint32_t>((std::min<std::uint64_t>)(
                            sota_common::saturating_add_u64(req_chunk, sl.num_tokens),
                            (std::numeric_limits<std::uint32_t>::max)()));
                        req_finished = req_finished || sl.finishes_prefill;
                        matched_req = true;
                    }
                }
                plan.planned_chunk_tokens = matched_req ? req_chunk : 0u;
                plan.finishes_prefill = matched_req ? req_finished : false;
            } catch (...) {
                plan.chunked_prefill_active = false;
                plan.effective_token_budget = 0u;
                plan.vram_headroom_mib = 0u;
            }
        } else {
            const std::uint32_t headroom =
                (vram_cap > input.vram_used_mib) ? (vram_cap - input.vram_used_mib) : 0u;
            plan.vram_headroom_mib = headroom;
            const std::uint32_t floor_mib = input.vram_safety_floor_mib;
            const std::uint32_t soft_mib = static_cast<std::uint32_t>((std::min<std::uint64_t>)(
                sota_common::saturating_mul_u64(floor_mib, 2ULL),
                (std::numeric_limits<std::uint32_t>::max)()));
            const std::uint32_t avail_after_decode =
                (aligned_budget > input.active_decode_tokens) ? (aligned_budget - input.active_decode_tokens) : 0u;

            std::uint32_t vram_cap_tokens = avail_after_decode;
            if (headroom <= floor_mib) {
                plan.vram_throttled = true;
                vram_cap_tokens = 0u;
            } else {
                const double above_floor = static_cast<double>(headroom - floor_mib);
                if (headroom < soft_mib && soft_mib > floor_mib) {
                    plan.vram_throttled = true;
                    const double ratio = above_floor / static_cast<double>(soft_mib - floor_mib);
                    const auto scaled = static_cast<std::uint32_t>(
                        std::floor(static_cast<double>(avail_after_decode) * ratio));
                    const std::uint32_t min_quantum =
                        (std::min<std::uint32_t>)(kChunkedPrefillWmmaTile, avail_after_decode);
                    vram_cap_tokens = (std::min)(avail_after_decode, (std::max)(scaled, min_quantum));
                }
                if (!std::isfinite(input.kv_mib_per_token) || input.kv_mib_per_token < 0.0 ||
                    std::fpclassify(input.kv_mib_per_token) == FP_SUBNORMAL) {
                    plan.vram_throttled = true;
                    vram_cap_tokens = 0u;
                } else if (input.kv_mib_per_token > 0.0) {
                    const double allowed_d = std::floor(above_floor / input.kv_mib_per_token);
                    if (!std::isfinite(allowed_d) || allowed_d < 1.0) {
                        plan.vram_throttled = true;
                        vram_cap_tokens = 0u;
                    } else if (allowed_d < static_cast<double>(vram_cap_tokens)) {
                        plan.vram_throttled = true;
                        vram_cap_tokens = static_cast<std::uint32_t>(allowed_d);
                    }
                }
            }
            plan.planned_chunk_tokens = (std::min)(remaining, vram_cap_tokens);
            plan.finishes_prefill = (remaining > 0u) && (plan.planned_chunk_tokens >= remaining);
        }
    }

    if (flags.cascade_prefix_attn) {
        if (input.layer_kind == CascadeLayerKind::GdnLinearRecurrence) {
            plan.gdn_linear_bypassed = true;
            plan.cascade_status = CascadePlanStatus::BypassedGdnLinearLayer;
        } else if (!is_cascade_eligible_layer(input.layer_kind)) {
            plan.cascade_status = CascadePlanStatus::BypassedUnsupportedLayer;
        } else if (input.batch_requests != nullptr && !input.batch_requests->empty()) {
            try {
                CascadeModelConfig ccfg{};
                ccfg.hardware = sota_prefill_hook_detail::to_cascade_target(input.target_arch);
                ccfg.layer_kind = input.layer_kind;
                ccfg.kv_dtype = input.kv_dtype;
                ccfg.num_q_heads = input.num_q_heads;
                ccfg.num_kv_heads = input.num_kv_heads;
                ccfg.head_dim = input.head_dim;
                ccfg.page_align_tokens = input.page_align_tokens;
                ccfg.min_shared_tokens = input.min_shared_tokens;
                ccfg.pinned_host_ram_budget_bytes = input.pinned_host_ram_budget_bytes;
                ccfg.check_runtime_env_guardrails = true;

                const CascadeAttentionPlan cplan = plan_cascade_shared_prefix_attention(
                    *input.batch_requests, ccfg, /*bypass_env_gate=*/true);
                plan.cascade_status = cplan.status;
                plan.cascade_attention_active = cplan.cascade_active;
                plan.gdn_linear_bypassed = cplan.gdn_linear_bypassed;
                plan.cascade_active_levels = cplan.prefix_tree.active_levels;
                plan.cascade_bytes_saved = cplan.bandwidth.bytes_saved;
                plan.cascade_savings_ratio = cplan.bandwidth.savings_ratio;
                plan.cascade_total_workgroups = cplan.dispatch.total_workgroups;
                plan.cascade_requires_lse_merge = cplan.dispatch.requires_lse_merge_pass;
                plan.cascade_l0_fits_fast_cache = cplan.bandwidth.l0_fits_fast_cache;

                if (cplan.status == CascadePlanStatus::RejectedZeroSsdViolation) {
                    plan.zero_ssd_pass_enforced = false;
                    plan.ssd_spill_rejected = true;
                    plan.invariants_ok = false;
                } else if (cplan.status == CascadePlanStatus::RejectedFp8Kv) {
                    plan.fp8_rejected = true;
                    plan.invariants_ok = false;
                } else if (cplan.status == CascadePlanStatus::RejectedHcQ8) {
                    plan.hc_q8_rejected = true;
                    plan.invariants_ok = false;
                }
                if (!plan.invariants_ok) {
                    plan.active = false;
                    plan.chunked_prefill_active = false;
                    plan.cascade_attention_active = false;
                    plan.wmma_planner_active = false;
                    return plan;
                }
            } catch (...) {
                plan.cascade_attention_active = false;
                plan.cascade_status = CascadePlanStatus::RejectedInvalidConfig;
            }
        } else {
            plan.cascade_status = CascadePlanStatus::FallbackNoSharedPrefix;
        }
    }

    if (flags.rdna3_wmma_planner) {
        const std::uint64_t m_rows =
            (plan.planned_chunk_tokens > 0u)
                ? static_cast<std::uint64_t>(plan.planned_chunk_tokens)
                : static_cast<std::uint64_t>((std::max<std::uint32_t>)(1u, input.active_decode_tokens));
        const WmmaDispatchPlan wplan = plan_wmma_dispatch(
            m_rows, input.gemm_n, input.gemm_k, sota_prefill_hook_detail::to_wmma_arch(input.target_arch),
            input.wmma_dtype);
        plan.wmma_status = wplan.status;
        plan.wmma_planner_active = wplan.valid();
        plan.wmma_path = wplan.path;
        plan.wmma_tile_m = wplan.tile_m;
        plan.wmma_tile_n = wplan.tile_n;
        plan.wmma_tile_k = wplan.tile_k;
        plan.wmma_threads_per_wg = wplan.threads_per_wg;
        plan.wmma_lds_bytes = wplan.lds_bytes;
        plan.wmma_estimated_vgprs = wplan.estimated_vgprs;
        plan.wmma_waves_per_simd = wplan.waves_per_simd_occupancy;
        plan.wmma_grid_x = wplan.grid_x;
        plan.wmma_grid_y = wplan.grid_y;
        plan.wmma_use_lds_xor_swizzle = wplan.use_lds_xor_swizzle;
        plan.wmma_zero_cancel_ulp_eps = wplan.zero_cancel_ulp_eps;
    }
    return plan;
}

inline bool sota_prefill_emit_telemetry_once(
    const char* tag = "prefill",
    const SotaPrefillChunkPlan* plan_ptr = nullptr,
    std::FILE* out = stderr) noexcept {
    if (out == nullptr) return false;
    auto& emitted = sota_prefill_hook_detail::telemetry_emitted_flag();
    if (emitted.load(std::memory_order_acquire) || !sota_prefill_hook_active()) return false;
    bool expected = false;
    if (!emitted.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) return false;

    const SotaPrefillChunkPlan fallback_plan =
        (plan_ptr != nullptr) ? *plan_ptr : sota_prefill_plan_chunk(SotaPrefillChunkInput{});
    const SotaPrefillChunkPlan& plan = (plan_ptr != nullptr) ? *plan_ptr : fallback_plan;
    const SotaPrefillEffectiveFlags flags = sota_prefill_read_effective_flags();
    if (out != nullptr) {
        std::fprintf(
            out,
            "[strata-sota-prefill] tag=%s arch=%s active=%d invariants_ok=%d autopilot=%d "
            "chunked=%d cascade=%d(%s) wmma=%d(path=%u,tile=%ux%ux%u,swizzle=%d) "
            "chunk_toks=%u/%u gdn_bypass=%d 0-SSD-PASS=%d ssd_bytes=%llu fp8_rej=%d hc_q8_rej=%d\n",
            (tag != nullptr && tag[0] != '\0') ? tag : "prefill",
            sota_prefill_arch_name(plan.target_arch), plan.active ? 1 : 0, plan.invariants_ok ? 1 : 0,
            flags.autopilot ? 1 : 0, plan.chunked_prefill_active ? 1 : 0,
            plan.cascade_attention_active ? 1 : 0, cascade_plan_status_name(plan.cascade_status),
            plan.wmma_planner_active ? 1 : 0, static_cast<unsigned>(plan.wmma_path),
            plan.wmma_tile_m, plan.wmma_tile_n, plan.wmma_tile_k,
            plan.wmma_use_lds_xor_swizzle ? 1 : 0, plan.planned_chunk_tokens,
            plan.remaining_prompt_tokens, plan.gdn_linear_bypassed ? 1 : 0,
            plan.zero_ssd_pass_enforced ? 1 : 0, static_cast<unsigned long long>(plan.ssd_spill_bytes),
            plan.fp8_rejected ? 1 : 0, plan.hc_q8_rejected ? 1 : 0);
        std::fflush(out);
    }
    return true;
}

inline void sota_prefill_reset_telemetry_once_for_test() noexcept {
    sota_prefill_hook_detail::telemetry_emitted_flag().store(false, std::memory_order_release);
}

}  // namespace strata::core

#endif  // !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
#endif  // STRATA_CORE_SOTA_PREFILL_HOOK_HPP
