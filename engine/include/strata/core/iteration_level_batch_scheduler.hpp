// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// Iteration-Level Continuous Batching & Swap-Free Admission Scheduler (Orca / vLLM V1).
// Invariants: dynamic STRATA_ITER_BATCH_SCHED (default OFF), 0-SSD PASS,
// STRATA_HC_Q8=0, STRATA_KV_FP8=0.
#pragma once

#include "strata/core/sota_common_primitives.hpp"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>
#include "strata/gfx1101/rdna3_external_wave5_adapt.hpp"

namespace strata::core {

inline constexpr const char* kIterBatchEnvVar       = "STRATA_ITER_BATCH_SCHED";
inline constexpr const char* kIterBatchHcQ8EnvVar   = "STRATA_HC_Q8";
inline constexpr const char* kIterBatchKvFp8EnvVar  = "STRATA_KV_FP8";

inline constexpr bool kIterBatchZeroSsdPass         = true;
inline constexpr bool kIterBatchEnforceHcQ8Zero     = true;
inline constexpr bool kIterBatchEnforceKvFp8Zero    = true;

inline constexpr std::uint64_t kIterBatchMiB        = 1024ULL * 1024ULL;
inline constexpr std::uint64_t kIterBatchGiB        = 1024ULL * 1024ULL * 1024ULL;

inline constexpr std::uint32_t kIterBatchRx7800XtPhysicalVramMiB  = 16384u;
inline constexpr std::uint32_t kIterBatchRx7800XtSafeVramCapMiB   = 14848u;
inline constexpr std::uint32_t kIterBatchRtx3060PhysicalVramMiB   = 12288u;
inline constexpr std::uint32_t kIterBatchRtx3060SafeVramCapMiB    = 10752u;
inline constexpr std::uint32_t kIterBatchDualGpuPhysicalVramMiB   =
    kIterBatchRx7800XtPhysicalVramMiB + kIterBatchRtx3060PhysicalVramMiB;
inline constexpr std::uint32_t kIterBatchDualGpuSafeVramCapMiB    =
    kIterBatchRx7800XtSafeVramCapMiB + kIterBatchRtx3060SafeVramCapMiB;

inline constexpr std::uint32_t kIterBatchDefaultBlockTokens       = 16u;
inline constexpr std::uint32_t kIterBatchMaxBlockPoolCap          = 1u << 24;
inline constexpr std::uint64_t kIterBatchInvalidRequestId         = 0u;

namespace iter_batch_detail {

inline bool env_zero_or_unset(const char* name) noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    (void)name;
    return true;
#else
    if (!name || name[0] == '\0') return true;
    const char* raw = std::getenv(name);
    if (!raw) return true;
    std::string_view sv(raw);
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.front()))) sv.remove_prefix(1);
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.back()))) sv.remove_suffix(1);
    return sv.empty() || sv == "0" || sota_common::ascii_iequals(sv, "false") ||
           sota_common::ascii_iequals(sv, "off") || sota_common::ascii_iequals(sv, "no");
#endif
}

inline std::uint32_t saturating_add_u32(std::uint32_t a, std::uint32_t b) noexcept {
    const std::uint64_t sum = static_cast<std::uint64_t>(a) + static_cast<std::uint64_t>(b);
    constexpr std::uint64_t hi = (std::numeric_limits<std::uint32_t>::max)();
    return static_cast<std::uint32_t>(sum > hi ? hi : sum);
}

inline std::uint32_t saturating_mul_u32(std::uint32_t a, std::uint32_t b) noexcept {
    const std::uint64_t prod = static_cast<std::uint64_t>(a) * static_cast<std::uint64_t>(b);
    constexpr std::uint64_t hi = (std::numeric_limits<std::uint32_t>::max)();
    return static_cast<std::uint32_t>(prod > hi ? hi : prod);
}

inline std::uint32_t blocks_for_tokens(std::uint32_t tokens, std::uint32_t tokens_per_block) noexcept {
    if (tokens == 0u || tokens_per_block == 0u) return 0u;
    const std::uint64_t b = tokens_per_block;
    const std::uint64_t blocks = (static_cast<std::uint64_t>(tokens) + b - 1ULL) / b;
    constexpr std::uint64_t hi = (std::numeric_limits<std::uint32_t>::max)();
    return static_cast<std::uint32_t>(blocks > hi ? hi : blocks);
}

}  // namespace iter_batch_detail

inline bool iter_batch_sched_enabled() noexcept {
    return sota_common::env_flag_enabled(kIterBatchEnvVar);
}
inline bool iter_batch_hc_q8_zero_compliant() noexcept {
    return iter_batch_detail::env_zero_or_unset(kIterBatchHcQ8EnvVar);
}
inline bool iter_batch_kv_fp8_zero_compliant() noexcept {
    return iter_batch_detail::env_zero_or_unset(kIterBatchKvFp8EnvVar);
}
inline bool iter_batch_ssd_zero_compliant() noexcept {
    return kIterBatchZeroSsdPass &&
           !sota_common::env_flag_enabled("STRATA_ALLOW_SSD_KV_SPILL") &&
           !sota_common::env_flag_explicitly_disabled("STRATA_ZERO_SSD_PASS");
}
inline bool iter_batch_policy_compliant() noexcept {
    return iter_batch_ssd_zero_compliant() &&
           iter_batch_hc_q8_zero_compliant() &&
           iter_batch_kv_fp8_zero_compliant();
}
inline bool iter_batch_sched_active() noexcept {
    return iter_batch_sched_enabled() && iter_batch_policy_compliant();
}

enum class IterBatchStatus : std::uint8_t {
    Ok                     = 0,
    InvalidConfig          = 1,
    SsdSwapForbidden       = 2,
    HcQ8Forbidden          = 3,
    KvFp8Forbidden         = 4,
    InvalidRequest         = 5,
    DuplicateRequestId     = 6,
    RequestNotFound        = 7,
    InvalidStateTransition = 8,
    ExceedsVramCapacity    = 9,
    Overflow               = 10,
};

inline constexpr const char* iter_batch_status_name(IterBatchStatus status) noexcept {
    switch (status) {
        case IterBatchStatus::Ok:                     return "Ok";
        case IterBatchStatus::InvalidConfig:          return "InvalidConfig";
        case IterBatchStatus::SsdSwapForbidden:       return "SsdSwapForbidden";
        case IterBatchStatus::HcQ8Forbidden:          return "HcQ8Forbidden";
        case IterBatchStatus::KvFp8Forbidden:         return "KvFp8Forbidden";
        case IterBatchStatus::InvalidRequest:         return "InvalidRequest";
        case IterBatchStatus::DuplicateRequestId:     return "DuplicateRequestId";
        case IterBatchStatus::RequestNotFound:        return "RequestNotFound";
        case IterBatchStatus::InvalidStateTransition: return "InvalidStateTransition";
        case IterBatchStatus::ExceedsVramCapacity:    return "ExceedsVramCapacity";
        case IterBatchStatus::Overflow:               return "Overflow";
    }
    return "Unknown";
}

enum class IterBatchHardwareProfile : std::uint8_t {
    Rx7800Xt16GiB = 0,
    DualGpu28GiB  = 1,
    Custom        = 2,
};

enum class IterBatchRequestState : std::uint8_t {
    Waiting            = 0,
    Running            = 1,
    PreemptedInRam     = 2,
    PreemptedRecompute = 3,
    Completed          = 4,
    Aborted            = 5,
};

enum class IterBatchPreemptPolicy : std::uint8_t {
    AutoPreferRamThenRecompute = 0,
    PinnedDdr5RamOnly          = 1,
    RecomputeOnly              = 2,
    SsdForbidden               = 3,
};

enum class IterBatchPreemptAction : std::uint8_t {
    None          = 0,
    OffloadToDdr5 = 1,
    Recompute     = 2,
};

enum class IterBatchTokenPhase : std::uint8_t {
    PrefillChunk = 0,
    DecodeStep   = 1,
};

struct IterBatchHardwareSpec {
    IterBatchHardwareProfile profile              = IterBatchHardwareProfile::Rx7800Xt16GiB;
    std::uint32_t            primary_vram_mib     = kIterBatchRx7800XtPhysicalVramMiB;
    std::uint32_t            secondary_vram_mib   = 0u;
    std::uint32_t            total_vram_mib       = kIterBatchRx7800XtPhysicalVramMiB;
    std::uint32_t            safe_vram_cap_mib    = kIterBatchRx7800XtSafeVramCapMiB;
    std::uint32_t            pinned_ddr5_cap_mib  = 12288u;
    std::uint64_t            ssd_swap_cap_bytes   = 0u;
};

struct IterBatchConfig {
    IterBatchHardwareSpec  hardware{};
    std::uint32_t          tokens_per_block           = kIterBatchDefaultBlockTokens;
    std::uint32_t          bytes_per_kv_block         = 262144u;
    std::uint32_t          total_gpu_kv_blocks        = 8192u;
    std::uint32_t          total_ram_kv_blocks        = 16384u;
    std::uint32_t          max_running_seqs           = 16u;
    std::uint32_t          max_tokens_per_iter        = 512u;
    std::uint32_t          max_prefill_chunk_tokens   = 256u;
    std::uint32_t          min_prefill_chunk_tokens   = 16u;
    std::uint32_t          age_boost_per_iter         = 4u;
    std::uint32_t          max_age_boost              = 500u;
    std::uint32_t          starvation_threshold_iters = 16u;
    bool                   enforce_runtime_env_policy = true;
    bool                   reject_if_total_exceeds_vram = true;
    bool                   allow_ssd_swap             = false;
    bool                   allow_hc_q8                = false;
    bool                   allow_kv_fp8               = false;
};

inline IterBatchConfig iter_batch_default_config(IterBatchHardwareProfile profile) noexcept {
    IterBatchConfig cfg{};
    cfg.hardware.profile = profile;
    if (profile == IterBatchHardwareProfile::DualGpu28GiB) {
        cfg.hardware.secondary_vram_mib  = kIterBatchRtx3060PhysicalVramMiB;
        cfg.hardware.total_vram_mib      = kIterBatchDualGpuPhysicalVramMiB;
        cfg.hardware.safe_vram_cap_mib   = kIterBatchDualGpuSafeVramCapMiB;
        cfg.hardware.pinned_ddr5_cap_mib = 16384u;
        cfg.total_gpu_kv_blocks          = 16384u;
        cfg.total_ram_kv_blocks          = 32768u;
        cfg.max_running_seqs             = 32u;
        cfg.max_tokens_per_iter          = 1024u;
        cfg.max_prefill_chunk_tokens     = 512u;
    }
    return cfg;
}

inline IterBatchStatus iter_batch_validate_config(const IterBatchConfig& cfg) noexcept {
    if (cfg.allow_ssd_swap || cfg.hardware.ssd_swap_cap_bytes != 0u) return IterBatchStatus::SsdSwapForbidden;
    if (cfg.allow_hc_q8) return IterBatchStatus::HcQ8Forbidden;
    if (cfg.allow_kv_fp8) return IterBatchStatus::KvFp8Forbidden;
    if (!cfg.enforce_runtime_env_policy ||
        static_cast<std::uint8_t>(cfg.hardware.profile) >
            static_cast<std::uint8_t>(IterBatchHardwareProfile::Custom) ||
        cfg.tokens_per_block == 0u || cfg.bytes_per_kv_block == 0u ||
        cfg.total_gpu_kv_blocks == 0u || cfg.total_gpu_kv_blocks > kIterBatchMaxBlockPoolCap ||
        cfg.total_ram_kv_blocks > kIterBatchMaxBlockPoolCap ||
        cfg.max_running_seqs == 0u || cfg.max_running_seqs > kIterBatchMaxBlockPoolCap || cfg.max_tokens_per_iter == 0u ||
        cfg.max_prefill_chunk_tokens == 0u || cfg.min_prefill_chunk_tokens == 0u ||
        cfg.min_prefill_chunk_tokens > cfg.max_prefill_chunk_tokens ||
        cfg.hardware.total_vram_mib == 0u || cfg.hardware.safe_vram_cap_mib == 0u ||
        cfg.hardware.safe_vram_cap_mib > cfg.hardware.total_vram_mib) {
        return IterBatchStatus::InvalidConfig;
    }
    const std::uint64_t gpu_pool =
        static_cast<std::uint64_t>(cfg.total_gpu_kv_blocks) * cfg.bytes_per_kv_block;
    const std::uint64_t gpu_cap = static_cast<std::uint64_t>(cfg.hardware.safe_vram_cap_mib) * kIterBatchMiB;
    const std::uint64_t ram_pool =
        static_cast<std::uint64_t>(cfg.total_ram_kv_blocks) * cfg.bytes_per_kv_block;
    const std::uint64_t ram_cap = static_cast<std::uint64_t>(cfg.hardware.pinned_ddr5_cap_mib) * kIterBatchMiB;
    if (gpu_pool > gpu_cap || ram_pool > ram_cap) return IterBatchStatus::InvalidConfig;
    return IterBatchStatus::Ok;
}

struct IterBatchRequestSpec {
    std::uint64_t          request_id        = kIterBatchInvalidRequestId;
    std::uint32_t          prompt_tokens     = 0u;
    std::uint32_t          max_decode_tokens = 0u;
    std::uint32_t          base_priority     = 0u;
    IterBatchPreemptPolicy preempt_policy    = IterBatchPreemptPolicy::AutoPreferRamThenRecompute;
};

struct IterBatchRequest {
    std::uint64_t          request_id          = kIterBatchInvalidRequestId;
    std::uint32_t          prompt_tokens       = 0u;
    std::uint32_t          max_decode_tokens   = 0u;
    std::uint32_t          prefill_done_tokens = 0u;
    std::uint32_t          decode_done_tokens  = 0u;
    std::uint32_t          base_priority       = 0u;
    std::uint64_t          arrival_iter        = 0u;
    std::uint64_t          last_scheduled_iter = 0u;
    std::uint32_t          wait_iterations     = 0u;
    std::uint32_t          gpu_kv_blocks       = 0u;
    std::uint32_t          ram_kv_blocks       = 0u;
    std::uint32_t          ssd_kv_blocks       = 0u;
    std::uint32_t          preemption_count    = 0u;
    IterBatchPreemptPolicy preempt_policy      = IterBatchPreemptPolicy::AutoPreferRamThenRecompute;
    IterBatchRequestState  state               = IterBatchRequestState::Waiting;

    [[nodiscard]] std::uint32_t remaining_prefill() const noexcept {
        return prompt_tokens > prefill_done_tokens ? (prompt_tokens - prefill_done_tokens) : 0u;
    }
    [[nodiscard]] std::uint32_t remaining_decode() const noexcept {
        return max_decode_tokens > decode_done_tokens ? (max_decode_tokens - decode_done_tokens) : 0u;
    }
    [[nodiscard]] std::uint32_t computed_tokens() const noexcept {
        return iter_batch_detail::saturating_add_u32(prefill_done_tokens, decode_done_tokens);
    }
    [[nodiscard]] bool is_prefill_complete() const noexcept { return prefill_done_tokens >= prompt_tokens; }
    [[nodiscard]] bool is_decode_phase() const noexcept { return is_prefill_complete() && remaining_decode() > 0u; }
};

struct IterBatchScheduledTokenSlice {
    std::uint64_t       request_id          = kIterBatchInvalidRequestId;
    IterBatchTokenPhase phase               = IterBatchTokenPhase::PrefillChunk;
    std::uint32_t       token_offset        = 0u;
    std::uint32_t       token_count         = 0u;
    std::uint32_t       effective_priority  = 0u;
    bool                starvation_promoted = false;
    bool                admitted_this_iter  = false;
    bool                reloaded_from_ram   = false;
    bool                completed_this_iter = false;
};

struct IterBatchPreemptionEvent {
    std::uint64_t          request_id         = kIterBatchInvalidRequestId;
    IterBatchPreemptAction action             = IterBatchPreemptAction::None;
    std::uint32_t          freed_gpu_blocks   = 0u;
    std::uint32_t          ram_blocks_used    = 0u;
    std::uint32_t          recompute_tokens   = 0u;
};

struct IterBatchStepResult {
    IterBatchStatus                           status                     = IterBatchStatus::Ok;
    std::uint64_t                             iteration                  = 0u;
    bool                                      idle                       = false;
    std::uint32_t                             scheduled_decode_tokens    = 0u;
    std::uint32_t                             scheduled_prefill_tokens   = 0u;
    std::uint32_t                             total_scheduled_tokens     = 0u;
    std::uint32_t                             gpu_kv_blocks_used         = 0u;
    std::uint32_t                             gpu_kv_blocks_free         = 0u;
    std::uint32_t                             ram_kv_blocks_used         = 0u;
    std::uint32_t                             ram_kv_blocks_free         = 0u;
    std::uint64_t                             ssd_swap_bytes_this_iter   = 0u;
    std::vector<IterBatchScheduledTokenSlice> scheduled_slices{};
    std::vector<IterBatchPreemptionEvent>     preemptions{};
    std::vector<std::uint64_t>                completed_request_ids{};
};

struct IterBatchSchedulerStats {
    std::uint64_t total_iterations            = 0u;
    std::uint64_t total_submitted             = 0u;
    std::uint64_t total_completed             = 0u;
    std::uint64_t total_aborted               = 0u;
    std::uint64_t total_prefill_tokens        = 0u;
    std::uint64_t total_decode_tokens         = 0u;
    std::uint64_t interleaved_iterations      = 0u;
    std::uint64_t starvation_promotions       = 0u;
    std::uint64_t ram_offload_events          = 0u;
    std::uint64_t ram_offload_blocks_total    = 0u;
    std::uint64_t ram_offload_bytes_total     = 0u;
    std::uint64_t ram_reload_events           = 0u;
    std::uint64_t ram_reload_blocks_total     = 0u;
    std::uint64_t recompute_preempt_events    = 0u;
    std::uint64_t recompute_tokens_total      = 0u;
    std::uint64_t ssd_swap_events             = 0u;
    std::uint64_t ssd_swap_bytes_total        = 0u;
    std::uint32_t peak_running_seqs           = 0u;
    std::uint32_t peak_gpu_kv_blocks          = 0u;
    std::uint32_t peak_ram_kv_blocks          = 0u;
};

class IterBatchScheduler {
public:
    explicit IterBatchScheduler(const IterBatchConfig& cfg =
                                    iter_batch_default_config(IterBatchHardwareProfile::Rx7800Xt16GiB)) noexcept
        : cfg_(cfg), config_status_(iter_batch_validate_config(cfg)) {}

    [[nodiscard]] bool valid() const noexcept { return config_status_ == IterBatchStatus::Ok; }
    [[nodiscard]] IterBatchStatus config_status() const noexcept { return config_status_; }
    [[nodiscard]] const IterBatchConfig& config() const noexcept { return cfg_; }
    [[nodiscard]] const IterBatchSchedulerStats& stats() const noexcept { return stats_; }
    [[nodiscard]] std::uint64_t current_iteration() const noexcept { return current_iter_; }
    [[nodiscard]] std::uint32_t used_gpu_kv_blocks() const noexcept { return used_gpu_kv_blocks_; }

    // Wave s11p76: Zero-copy mixed speculative-decode + prefill slice plan.
    [[nodiscard]] static constexpr ::strata::gfx1101::ext_wave5::MixedBatchSlicePlan
    plan_mixed_batch_slice(
        const IterBatchStepResult& step_res,
        std::uint32_t num_spec_decodes,
        std::uint32_t num_spec_steps,
        bool all_prefix_masks_true) noexcept {
        return ::strata::gfx1101::ext_wave5::MixedBatchSlicePlan::plan(
            num_spec_decodes,
            step_res.scheduled_decode_tokens,
            step_res.scheduled_prefill_tokens,
            step_res.total_scheduled_tokens,
            num_spec_steps,
            all_prefix_masks_true);
    }
    [[nodiscard]] std::uint32_t free_gpu_kv_blocks() const noexcept {
        return cfg_.total_gpu_kv_blocks > used_gpu_kv_blocks_ ? (cfg_.total_gpu_kv_blocks - used_gpu_kv_blocks_) : 0u;
    }
    [[nodiscard]] std::uint32_t used_ram_kv_blocks() const noexcept { return used_ram_kv_blocks_; }
    [[nodiscard]] std::uint32_t free_ram_kv_blocks() const noexcept {
        return cfg_.total_ram_kv_blocks > used_ram_kv_blocks_ ? (cfg_.total_ram_kv_blocks - used_ram_kv_blocks_) : 0u;
    }
    [[nodiscard]] std::size_t waiting_count() const noexcept { return count_by_state(IterBatchRequestState::Waiting); }
    [[nodiscard]] std::size_t running_count() const noexcept { return running_seqs_; }
    [[nodiscard]] std::size_t preempted_in_ram_count() const noexcept {
        return count_by_state(IterBatchRequestState::PreemptedInRam);
    }
    [[nodiscard]] std::size_t preempted_recompute_count() const noexcept {
        return count_by_state(IterBatchRequestState::PreemptedRecompute);
    }

    [[nodiscard]] bool has_active_requests() const noexcept {
        for (const auto& kv : requests_) {
            const auto st = kv.second.state;
            if (st != IterBatchRequestState::Completed && st != IterBatchRequestState::Aborted) return true;
        }
        return false;
    }

    [[nodiscard]] const IterBatchRequest* find_request(std::uint64_t request_id) const noexcept {
        const auto it = requests_.find(request_id);
        return it == requests_.end() ? nullptr : &it->second;
    }

    [[nodiscard]] std::uint32_t effective_priority(const IterBatchRequest& req) const noexcept {
        const std::uint32_t raw_boost =
            iter_batch_detail::saturating_mul_u32(req.wait_iterations, cfg_.age_boost_per_iter);
        return iter_batch_detail::saturating_add_u32(req.base_priority, std::min(raw_boost, cfg_.max_age_boost));
    }

    [[nodiscard]] bool is_starvation_promoted(const IterBatchRequest& req) const noexcept {
        return cfg_.starvation_threshold_iters > 0u && req.wait_iterations >= cfg_.starvation_threshold_iters;
    }

    [[nodiscard]] IterBatchStatus submit_request(const IterBatchRequestSpec& spec) {
        if (!valid()) return config_status_;
        if (spec.preempt_policy == IterBatchPreemptPolicy::SsdForbidden) return IterBatchStatus::SsdSwapForbidden;
        if (static_cast<std::uint8_t>(spec.preempt_policy) >
                static_cast<std::uint8_t>(IterBatchPreemptPolicy::RecomputeOnly) ||
            spec.request_id == kIterBatchInvalidRequestId || spec.prompt_tokens == 0u) {
            return IterBatchStatus::InvalidRequest;
        }
        if (requests_.find(spec.request_id) != requests_.end()) return IterBatchStatus::DuplicateRequestId;

        const std::uint64_t total_tokens =
            static_cast<std::uint64_t>(spec.prompt_tokens) + static_cast<std::uint64_t>(spec.max_decode_tokens);
        if (total_tokens > (std::numeric_limits<std::uint32_t>::max)()) return IterBatchStatus::Overflow;

        const std::uint32_t prompt_blocks =
            iter_batch_detail::blocks_for_tokens(spec.prompt_tokens, cfg_.tokens_per_block);
        const std::uint32_t total_blocks = iter_batch_detail::blocks_for_tokens(
            static_cast<std::uint32_t>(total_tokens), cfg_.tokens_per_block);
        if (prompt_blocks > cfg_.total_gpu_kv_blocks ||
            (cfg_.reject_if_total_exceeds_vram && total_blocks > cfg_.total_gpu_kv_blocks)) {
            return IterBatchStatus::ExceedsVramCapacity;
        }

        IterBatchRequest req{};
        req.request_id          = spec.request_id;
        req.prompt_tokens       = spec.prompt_tokens;
        req.max_decode_tokens   = spec.max_decode_tokens;
        req.base_priority       = spec.base_priority;
        req.arrival_iter        = current_iter_;
        req.last_scheduled_iter = current_iter_;
        req.preempt_policy      = spec.preempt_policy;
        req.state               = IterBatchRequestState::Waiting;
        requests_.emplace(spec.request_id, req);
        ++stats_.total_submitted;
        return IterBatchStatus::Ok;
    }

    [[nodiscard]] IterBatchStatus finish_request(std::uint64_t request_id) noexcept {
        return terminate_request(request_id, IterBatchRequestState::Completed, stats_.total_completed);
    }

    [[nodiscard]] IterBatchStatus abort_request(std::uint64_t request_id) noexcept {
        return terminate_request(request_id, IterBatchRequestState::Aborted, stats_.total_aborted);
    }

    [[nodiscard]] IterBatchStepResult step() {
        IterBatchStepResult result{};
        if (!valid()) { result.status = config_status_; return result; }
        if (!iter_batch_ssd_zero_compliant()) { result.status = IterBatchStatus::SsdSwapForbidden; return result; }
        if (!iter_batch_hc_q8_zero_compliant()) { result.status = IterBatchStatus::HcQ8Forbidden; return result; }
        if (!iter_batch_kv_fp8_zero_compliant()) { result.status = IterBatchStatus::KvFp8Forbidden; return result; }

        ++current_iter_;
        ++stats_.total_iterations;
        result.iteration = current_iter_;

        if (!has_active_requests()) {
            result.idle = true;
            populate_pool_snapshot(result);
            return result;
        }

        std::uint32_t remaining_budget = cfg_.max_tokens_per_iter;
        std::vector<std::uint64_t> scheduled_this_iter;
        scheduled_this_iter.reserve(cfg_.max_running_seqs);

        // Phase A: Running Decode Sequences
        std::vector<IterBatchRequest*> running_decodes;
        running_decodes.reserve(running_seqs_);
        for (auto& kv : requests_) {
            if (kv.second.state == IterBatchRequestState::Running && kv.second.is_decode_phase()) {
                running_decodes.push_back(&kv.second);
            }
        }
        sort_requests(running_decodes, false);

        for (IterBatchRequest* req_p : running_decodes) {
            if (remaining_budget == 0u) break;
            IterBatchRequest& req = *req_p;
            if (req.state != IterBatchRequestState::Running) continue;
            const std::uint32_t needed_total =
                iter_batch_detail::blocks_for_tokens(req.computed_tokens() + 1u, cfg_.tokens_per_block);
            if (needed_total > cfg_.total_gpu_kv_blocks) {
                release_all_blocks(req);
                if (running_seqs_ > 0u) --running_seqs_;
                req.state = IterBatchRequestState::Completed;
                result.status = IterBatchStatus::ExceedsVramCapacity;
                continue;
            }
            const std::uint32_t extra = needed_total > req.gpu_kv_blocks ? (needed_total - req.gpu_kv_blocks) : 0u;
            if (extra > free_gpu_kv_blocks() &&
                !try_preempt_for_blocks(extra, req.request_id, effective_priority(req),
                                        is_starvation_promoted(req), true, scheduled_this_iter, result)) {
                continue;
            }
            if (extra > 0u) allocate_gpu_blocks(req, extra);
            commit_slice(req, IterBatchTokenPhase::DecodeStep, 1u, effective_priority(req),
                         is_starvation_promoted(req), false, false, remaining_budget, scheduled_this_iter, result);
        }

        // Phase B: Re-admission & Waiting Admission
        auto was_preempted_this_iter = [&result](std::uint64_t id) noexcept {
            for (const auto& ev : result.preemptions) {
                if (ev.request_id == id) return true;
            }
            return false;
        };
        std::vector<IterBatchRequest*> admission_candidates;
        for (auto& kv : requests_) {
            const auto st = kv.second.state;
            if ((st == IterBatchRequestState::Waiting ||
                 st == IterBatchRequestState::PreemptedInRam ||
                 st == IterBatchRequestState::PreemptedRecompute) &&
                !was_preempted_this_iter(kv.first)) {
                admission_candidates.push_back(&kv.second);
            }
        }
        sort_requests(admission_candidates, true);

        for (IterBatchRequest* req_p : admission_candidates) {
            if (remaining_budget == 0u) break;
            IterBatchRequest& req = *req_p;
            const bool promoted = is_starvation_promoted(req);
            const std::uint32_t eff_prio = effective_priority(req);
            const bool need_slot = (running_seqs_ >= cfg_.max_running_seqs);
            if (need_slot && !promoted) continue;

            if (req.state == IterBatchRequestState::PreemptedInRam) {
                const bool decode_next = req.is_decode_phase();
                const std::uint32_t chunk = decode_next ? 1u
                    : std::min({req.remaining_prefill(), cfg_.max_prefill_chunk_tokens, remaining_budget});
                const std::uint32_t needed_gpu = std::max(
                    req.ram_kv_blocks,
                    iter_batch_detail::blocks_for_tokens(req.computed_tokens() + chunk, cfg_.tokens_per_block));

                if (need_slot &&
                    (!can_preempt_slot_and_blocks(needed_gpu, req.request_id, eff_prio, true, scheduled_this_iter) ||
                     !try_preempt_one_victim(req.request_id, eff_prio, true, scheduled_this_iter, result))) {
                    continue;
                }
                if (needed_gpu > free_gpu_kv_blocks() &&
                    (!promoted || !try_preempt_for_blocks(needed_gpu, req.request_id, eff_prio, true, false,
                                                          scheduled_this_iter, result))) {
                    continue;
                }

                const std::uint32_t reloaded = req.ram_kv_blocks;
                used_ram_kv_blocks_ -= reloaded;
                req.ram_kv_blocks = 0u;
                allocate_gpu_blocks(req, needed_gpu);
                set_state(req, IterBatchRequestState::Running);
                ++stats_.ram_reload_events;
                stats_.ram_reload_blocks_total += reloaded;
                if (promoted) ++stats_.starvation_promotions;

                if (decode_next) {
                    commit_slice(req, IterBatchTokenPhase::DecodeStep, 1u, eff_prio, promoted,
                                 true, true, remaining_budget, scheduled_this_iter, result);
                } else if (chunk > 0u) {
                    commit_slice(req, IterBatchTokenPhase::PrefillChunk, chunk, eff_prio, promoted,
                                 true, true, remaining_budget, scheduled_this_iter, result);
                }
            } else {
                const std::uint32_t desired_chunk =
                    std::min({req.remaining_prefill(), cfg_.max_prefill_chunk_tokens, remaining_budget});
                if (desired_chunk == 0u) continue;
                const std::uint32_t min_chunk =
                    std::min({req.remaining_prefill(), cfg_.min_prefill_chunk_tokens, desired_chunk});
                std::uint32_t chunk = desired_chunk;
                std::uint32_t needed_blocks =
                    iter_batch_detail::blocks_for_tokens(req.prefill_done_tokens + chunk, cfg_.tokens_per_block);
                const std::uint32_t min_blocks =
                    iter_batch_detail::blocks_for_tokens(req.prefill_done_tokens + min_chunk, cfg_.tokens_per_block);

                if (need_slot &&
                    (!can_preempt_slot_and_blocks(min_blocks, req.request_id, eff_prio, true, scheduled_this_iter) ||
                     !try_preempt_one_victim(req.request_id, eff_prio, true, scheduled_this_iter, result))) {
                    continue;
                }
                if (needed_blocks > free_gpu_kv_blocks()) {
                    const std::uint32_t max_fit =
                        iter_batch_detail::saturating_mul_u32(free_gpu_kv_blocks(), cfg_.tokens_per_block);
                    if (max_fit >= min_chunk && max_fit > 0u) {
                        chunk = std::min(desired_chunk, max_fit);
                        needed_blocks = iter_batch_detail::blocks_for_tokens(
                            req.prefill_done_tokens + chunk, cfg_.tokens_per_block);
                    } else if (promoted &&
                               try_preempt_for_blocks(min_blocks, req.request_id, eff_prio, true, false,
                                                      scheduled_this_iter, result)) {
                        const std::uint32_t now_fit =
                            iter_batch_detail::saturating_mul_u32(free_gpu_kv_blocks(), cfg_.tokens_per_block);
                        chunk = std::min(desired_chunk, std::max(min_chunk, now_fit));
                        needed_blocks = iter_batch_detail::blocks_for_tokens(
                            req.prefill_done_tokens + chunk, cfg_.tokens_per_block);
                        if (needed_blocks > free_gpu_kv_blocks()) continue;
                    } else {
                        continue;
                    }
                }

                allocate_gpu_blocks(req, needed_blocks);
                set_state(req, IterBatchRequestState::Running);
                if (promoted) ++stats_.starvation_promotions;
                commit_slice(req, IterBatchTokenPhase::PrefillChunk, chunk, eff_prio, promoted,
                             true, false, remaining_budget, scheduled_this_iter, result);
            }
        }

        // Phase C: Continue Chunked Prefill for Already-Running Prefill Seqs
        std::vector<IterBatchRequest*> running_prefills;
        running_prefills.reserve(running_seqs_);
        for (auto& kv : requests_) {
            if (kv.second.state == IterBatchRequestState::Running &&
                !kv.second.is_prefill_complete() &&
                !is_scheduled(scheduled_this_iter, kv.first)) {
                running_prefills.push_back(&kv.second);
            }
        }
        sort_requests(running_prefills, false);

        for (IterBatchRequest* req_p : running_prefills) {
            if (remaining_budget == 0u) break;
            IterBatchRequest& req = *req_p;
            if (req.state != IterBatchRequestState::Running) continue;
            std::uint32_t chunk =
                std::min({req.remaining_prefill(), cfg_.max_prefill_chunk_tokens, remaining_budget});
            if (chunk == 0u) continue;
            std::uint32_t needed_total =
                iter_batch_detail::blocks_for_tokens(req.prefill_done_tokens + chunk, cfg_.tokens_per_block);
            std::uint32_t extra = needed_total > req.gpu_kv_blocks ? (needed_total - req.gpu_kv_blocks) : 0u;

            if (extra > free_gpu_kv_blocks()) {
                const std::uint32_t total_block_cap =
                    iter_batch_detail::saturating_add_u32(req.gpu_kv_blocks, free_gpu_kv_blocks());
                const std::uint32_t max_tokens_total =
                    iter_batch_detail::saturating_mul_u32(total_block_cap, cfg_.tokens_per_block);
                if (max_tokens_total > req.prefill_done_tokens) {
                    chunk = std::min(chunk, max_tokens_total - req.prefill_done_tokens);
                    needed_total =
                        iter_batch_detail::blocks_for_tokens(req.prefill_done_tokens + chunk, cfg_.tokens_per_block);
                    extra = needed_total > req.gpu_kv_blocks ? (needed_total - req.gpu_kv_blocks) : 0u;
                } else if (!try_preempt_for_blocks(extra, req.request_id, effective_priority(req),
                                                   is_starvation_promoted(req), true, scheduled_this_iter, result)) {
                    continue;
                }
            }
            if (extra > free_gpu_kv_blocks()) continue;
            if (extra > 0u) allocate_gpu_blocks(req, extra);
            commit_slice(req, IterBatchTokenPhase::PrefillChunk, chunk, effective_priority(req),
                         is_starvation_promoted(req), false, false, remaining_budget, scheduled_this_iter, result);
        }

        // Phase D: Age Unscheduled Active Requests & Update Telemetry
        for (auto& kv : requests_) {
            IterBatchRequest& req = kv.second;
            if (req.state == IterBatchRequestState::Completed || req.state == IterBatchRequestState::Aborted) continue;
            if (is_scheduled(scheduled_this_iter, req.request_id)) {
                req.wait_iterations = 0u;
                req.last_scheduled_iter = current_iter_;
            } else {
                req.wait_iterations = iter_batch_detail::saturating_add_u32(req.wait_iterations, 1u);
            }
        }

        result.total_scheduled_tokens = result.scheduled_decode_tokens + result.scheduled_prefill_tokens;
        if (result.scheduled_decode_tokens > 0u && result.scheduled_prefill_tokens > 0u) {
            ++stats_.interleaved_iterations;
        }
        stats_.peak_running_seqs  = std::max(stats_.peak_running_seqs, static_cast<std::uint32_t>(running_seqs_));
        stats_.peak_gpu_kv_blocks = std::max(stats_.peak_gpu_kv_blocks, used_gpu_kv_blocks_);
        stats_.peak_ram_kv_blocks = std::max(stats_.peak_ram_kv_blocks, used_ram_kv_blocks_);
        populate_pool_snapshot(result);
        return result;
    }

    [[nodiscard]] bool verify_invariants() const noexcept {
        if (!valid() ||
            used_gpu_kv_blocks_ > cfg_.total_gpu_kv_blocks ||
            used_ram_kv_blocks_ > cfg_.total_ram_kv_blocks ||
            stats_.ssd_swap_events != 0u || stats_.ssd_swap_bytes_total != 0u) {
            return false;
        }
        std::uint64_t sum_gpu = 0u;
        std::uint64_t sum_ram = 0u;
        std::size_t active_running = 0u;
        for (const auto& kv : requests_) {
            const IterBatchRequest& req = kv.second;
            if (req.ssd_kv_blocks != 0u) return false;
            sum_gpu += req.gpu_kv_blocks;
            sum_ram += req.ram_kv_blocks;
            if (req.state == IterBatchRequestState::Running) {
                ++active_running;
                if (req.ram_kv_blocks != 0u ||
                    req.gpu_kv_blocks <
                        iter_batch_detail::blocks_for_tokens(req.computed_tokens(), cfg_.tokens_per_block)) {
                    return false;
                }
            } else if (req.state == IterBatchRequestState::PreemptedInRam) {
                if (req.gpu_kv_blocks != 0u || req.ram_kv_blocks == 0u) return false;
            } else if (req.gpu_kv_blocks != 0u || req.ram_kv_blocks != 0u) {
                return false;
            }
        }
        return sum_gpu == used_gpu_kv_blocks_ && sum_ram == used_ram_kv_blocks_ &&
               active_running == running_seqs_ && active_running <= cfg_.max_running_seqs;
    }

private:
    IterBatchConfig                                     cfg_{};
    IterBatchStatus                                     config_status_{IterBatchStatus::Ok};
    std::uint64_t                                       current_iter_{0u};
    std::uint32_t                                       used_gpu_kv_blocks_{0u};
    std::uint32_t                                       used_ram_kv_blocks_{0u};
    std::size_t                                         running_seqs_{0u};
    std::unordered_map<std::uint64_t, IterBatchRequest> requests_{};
    IterBatchSchedulerStats                             stats_{};

    static bool is_scheduled(const std::vector<std::uint64_t>& ids, std::uint64_t id) noexcept {
        return std::find(ids.begin(), ids.end(), id) != ids.end();
    }

    void set_state(IterBatchRequest& req, IterBatchRequestState next) noexcept {
        if (req.state == IterBatchRequestState::Running && next != IterBatchRequestState::Running) {
            if (running_seqs_ > 0u) --running_seqs_;
        } else if (req.state != IterBatchRequestState::Running && next == IterBatchRequestState::Running) {
            ++running_seqs_;
        }
        req.state = next;
    }

    [[nodiscard]] IterBatchStatus terminate_request(std::uint64_t request_id,
                                                    IterBatchRequestState target,
                                                    std::uint64_t& counter) noexcept {
        if (!valid()) return config_status_;
        auto it = requests_.find(request_id);
        if (it == requests_.end()) return IterBatchStatus::RequestNotFound;
        IterBatchRequest& req = it->second;
        if (req.state == IterBatchRequestState::Completed || req.state == IterBatchRequestState::Aborted) {
            return IterBatchStatus::InvalidStateTransition;
        }
        release_all_blocks(req);
        set_state(req, target);
        ++counter;
        return IterBatchStatus::Ok;
    }

    [[nodiscard]] std::size_t count_by_state(IterBatchRequestState state) const noexcept {
        std::size_t n = 0u;
        for (const auto& kv : requests_) {
            if (kv.second.state == state) ++n;
        }
        return n;
    }

    void allocate_gpu_blocks(IterBatchRequest& req, std::uint32_t blocks) noexcept {
        used_gpu_kv_blocks_ += blocks;
        req.gpu_kv_blocks   += blocks;
    }

    void release_all_blocks(IterBatchRequest& req) noexcept {
        used_gpu_kv_blocks_ -= req.gpu_kv_blocks;
        req.gpu_kv_blocks = 0u;
        used_ram_kv_blocks_ -= req.ram_kv_blocks;
        req.ram_kv_blocks = 0u;
        req.ssd_kv_blocks = 0u;
    }

    void populate_pool_snapshot(IterBatchStepResult& result) const noexcept {
        result.gpu_kv_blocks_used       = used_gpu_kv_blocks_;
        result.gpu_kv_blocks_free       = free_gpu_kv_blocks();
        result.ram_kv_blocks_used       = used_ram_kv_blocks_;
        result.ram_kv_blocks_free       = free_ram_kv_blocks();
        result.ssd_swap_bytes_this_iter = 0u;
    }

    void commit_slice(IterBatchRequest& req,
                      IterBatchTokenPhase phase,
                      std::uint32_t token_count,
                      std::uint32_t eff_prio,
                      bool promoted,
                      bool admitted,
                      bool reloaded,
                      std::uint32_t& remaining_budget,
                      std::vector<std::uint64_t>& scheduled_this_iter,
                      IterBatchStepResult& result) {
        IterBatchScheduledTokenSlice slice{};
        slice.request_id          = req.request_id;
        slice.phase               = phase;
        slice.token_offset        = (phase == IterBatchTokenPhase::DecodeStep) ? req.computed_tokens()
                                                                               : req.prefill_done_tokens;
        slice.token_count         = token_count;
        slice.effective_priority  = eff_prio;
        slice.starvation_promoted = promoted;
        slice.admitted_this_iter  = admitted;
        slice.reloaded_from_ram   = reloaded;

        if (phase == IterBatchTokenPhase::DecodeStep) {
            req.decode_done_tokens += token_count;
            result.scheduled_decode_tokens += token_count;
            stats_.total_decode_tokens += token_count;
        } else {
            req.prefill_done_tokens += token_count;
            result.scheduled_prefill_tokens += token_count;
            stats_.total_prefill_tokens += token_count;
        }
        remaining_budget -= token_count;
        scheduled_this_iter.push_back(req.request_id);

        if (req.is_prefill_complete() && req.remaining_decode() == 0u) {
            slice.completed_this_iter = true;
            release_all_blocks(req);
            set_state(req, IterBatchRequestState::Completed);
            ++stats_.total_completed;
            result.completed_request_ids.push_back(req.request_id);
        }
        result.scheduled_slices.push_back(slice);
    }

    void sort_requests(std::vector<IterBatchRequest*>& reqs, bool prefer_ram_tiebreak) const noexcept {
        std::sort(reqs.begin(), reqs.end(),
                  [this, prefer_ram_tiebreak](const IterBatchRequest* a, const IterBatchRequest* b) noexcept {
                      const bool a_starv = is_starvation_promoted(*a);
                      const bool b_starv = is_starvation_promoted(*b);
                      if (a_starv != b_starv) return a_starv > b_starv;
                      const std::uint32_t a_prio = effective_priority(*a);
                      const std::uint32_t b_prio = effective_priority(*b);
                      if (a_prio != b_prio) return a_prio > b_prio;
                      if (prefer_ram_tiebreak) {
                          const bool a_ram = (a->state == IterBatchRequestState::PreemptedInRam);
                          const bool b_ram = (b->state == IterBatchRequestState::PreemptedInRam);
                          if (a_ram != b_ram) return a_ram > b_ram;
                      }
                      if (a->arrival_iter != b->arrival_iter) return a->arrival_iter < b->arrival_iter;
                      return a->request_id < b->request_id;
                  });
    }

    [[nodiscard]] bool can_preempt_slot_and_blocks(
        std::uint32_t required_free_blocks,
        std::uint64_t requester_id,
        std::uint32_t requester_eff_prio,
        bool requester_starvation_promoted,
        const std::vector<std::uint64_t>& scheduled_this_iter) const noexcept {
        bool has_slot_victim = false;
        std::uint64_t reclaimable = free_gpu_kv_blocks();
        for (const auto& kv : requests_) {
            const IterBatchRequest& cand = kv.second;
            if (cand.state != IterBatchRequestState::Running || cand.request_id == requester_id) continue;
            if (!requester_starvation_promoted && is_scheduled(scheduled_this_iter, cand.request_id)) continue;
            const std::uint32_t cand_prio = effective_priority(cand);
            const bool cand_starv = is_starvation_promoted(cand);
            if (!cand_starv && (cand_prio < requester_eff_prio || requester_starvation_promoted)) {
                has_slot_victim = true;
            }
            if (cand.gpu_kv_blocks > 0u &&
                (requester_starvation_promoted || (!cand_starv && cand_prio < requester_eff_prio))) {
                reclaimable += cand.gpu_kv_blocks;
            }
        }
        return has_slot_victim && reclaimable >= required_free_blocks;
    }

    bool try_preempt_one_victim(
        std::uint64_t requester_id,
        std::uint32_t requester_eff_prio,
        bool requester_starvation_promoted,
        const std::vector<std::uint64_t>& scheduled_this_iter,
        IterBatchStepResult& result) {
        IterBatchRequest* best = nullptr;
        std::uint32_t best_prio = (std::numeric_limits<std::uint32_t>::max)();
        for (auto& kv : requests_) {
            IterBatchRequest& cand = kv.second;
            if (cand.state != IterBatchRequestState::Running || cand.request_id == requester_id) continue;
            if (!requester_starvation_promoted && is_scheduled(scheduled_this_iter, cand.request_id)) continue;
            if (is_starvation_promoted(cand)) continue;
            const std::uint32_t cand_prio = effective_priority(cand);
            if (!(cand_prio < requester_eff_prio || requester_starvation_promoted)) continue;
            if (!best || cand_prio < best_prio ||
                (cand_prio == best_prio && cand.arrival_iter > best->arrival_iter) ||
                (cand_prio == best_prio && cand.arrival_iter == best->arrival_iter &&
                 cand.request_id > best->request_id)) {
                best = &cand;
                best_prio = cand_prio;
            }
        }
        if (!best) return false;
        preempt_victim(*best, result);
        return true;
    }

    bool try_preempt_for_blocks(
        std::uint32_t required_free_blocks,
        std::uint64_t requester_id,
        std::uint32_t requester_eff_prio,
        bool requester_starvation_promoted,
        bool allow_equal_priority_lifo,
        const std::vector<std::uint64_t>& scheduled_this_iter,
        IterBatchStepResult& result) {
        if (free_gpu_kv_blocks() >= required_free_blocks) return true;

        std::vector<IterBatchRequest*> candidates;
        std::uint64_t reclaimable = free_gpu_kv_blocks();
        for (auto& kv : requests_) {
            IterBatchRequest& cand = kv.second;
            if (cand.state != IterBatchRequestState::Running ||
                cand.request_id == requester_id || cand.gpu_kv_blocks == 0u) {
                continue;
            }
            if (!requester_starvation_promoted && is_scheduled(scheduled_this_iter, cand.request_id)) continue;
            if (is_starvation_promoted(cand) && !requester_starvation_promoted) continue;
            const std::uint32_t cand_prio = effective_priority(cand);
            if (!requester_starvation_promoted &&
                (cand_prio > requester_eff_prio ||
                 (cand_prio == requester_eff_prio && !allow_equal_priority_lifo))) {
                continue;
            }
            reclaimable += cand.gpu_kv_blocks;
            candidates.push_back(&cand);
        }
        if (reclaimable < required_free_blocks) return false;

        std::sort(candidates.begin(), candidates.end(),
                  [this](const IterBatchRequest* a, const IterBatchRequest* b) noexcept {
                      const std::uint32_t pa = effective_priority(*a);
                      const std::uint32_t pb = effective_priority(*b);
                      if (pa != pb) return pa < pb;
                      if (a->arrival_iter != b->arrival_iter) return a->arrival_iter > b->arrival_iter;
                      return a->request_id > b->request_id;
                  });
        for (IterBatchRequest* v : candidates) {
            if (free_gpu_kv_blocks() >= required_free_blocks) break;
            preempt_victim(*v, result);
        }
        return free_gpu_kv_blocks() >= required_free_blocks;
    }

    void preempt_victim(IterBatchRequest& victim, IterBatchStepResult& result) {
        const std::uint32_t blocks = victim.gpu_kv_blocks;
        used_gpu_kv_blocks_ -= blocks;
        victim.gpu_kv_blocks = 0u;
        victim.ssd_kv_blocks = 0u;
        ++victim.preemption_count;

        IterBatchPreemptionEvent ev{};
        ev.request_id       = victim.request_id;
        ev.freed_gpu_blocks = blocks;

        if (victim.preempt_policy != IterBatchPreemptPolicy::RecomputeOnly &&
            blocks > 0u && free_ram_kv_blocks() >= blocks) {
            used_ram_kv_blocks_ += blocks;
            victim.ram_kv_blocks = blocks;
            set_state(victim, IterBatchRequestState::PreemptedInRam);
            ev.action          = IterBatchPreemptAction::OffloadToDdr5;
            ev.ram_blocks_used = blocks;
            ++stats_.ram_offload_events;
            stats_.ram_offload_blocks_total += blocks;
            stats_.ram_offload_bytes_total = sota_common::saturating_add_u64(
                stats_.ram_offload_bytes_total,
                static_cast<std::uint64_t>(blocks) * cfg_.bytes_per_kv_block);
        } else {
            const std::uint32_t computed = victim.computed_tokens();
            victim.prompt_tokens =
                iter_batch_detail::saturating_add_u32(victim.prompt_tokens, victim.decode_done_tokens);
            victim.max_decode_tokens   = victim.remaining_decode();
            victim.prefill_done_tokens = 0u;
            victim.decode_done_tokens  = 0u;
            victim.ram_kv_blocks       = 0u;
            set_state(victim, IterBatchRequestState::PreemptedRecompute);
            ev.action           = IterBatchPreemptAction::Recompute;
            ev.recompute_tokens = computed;
            ++stats_.recompute_preempt_events;
            stats_.recompute_tokens_total += computed;
        }
        result.preemptions.push_back(ev);
    }
};


// Wave s11p76: Free-function mixed-batch slice planner for zero-copy spec prefix slicing.
[[nodiscard]] constexpr ::strata::gfx1101::ext_wave5::MixedBatchSlicePlan
iter_batch_plan_mixed_slice(
    std::uint32_t num_spec_decodes,
    std::uint32_t num_spec_decode_tokens,
    std::uint32_t num_prefill_tokens,
    std::uint32_t num_actual_tokens,
    std::uint32_t num_spec_steps,
    bool all_prefix_masks_true) noexcept {
    return ::strata::gfx1101::ext_wave5::MixedBatchSlicePlan::plan(
        num_spec_decodes,
        num_spec_decode_tokens,
        num_prefill_tokens,
        num_actual_tokens,
        num_spec_steps,
        all_prefix_masks_true);
}

}  // namespace strata::core
