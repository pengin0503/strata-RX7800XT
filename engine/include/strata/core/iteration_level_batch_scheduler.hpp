// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// engine/include/strata/core/iteration_level_batch_scheduler.hpp
//
// SOTA Inference Import (Wave 7-2):
// Iteration-Level Continuous Batching & Swap-Free Admission Scheduler
// (Orca / vLLM V1 continuous batching without SSD swap).
//
// Design Summary:
//   1. Dynamic Runtime Environment Toggle:
//        `STRATA_ITER_BATCH_SCHED` via `iter_batch_sched_enabled()`
//        (default OFF; reads std::getenv on every invocation, NEVER cached).
//   2. Hard Safety Policy Invariants:
//        - Strictly swap-free (`0-SSD PASS`): `kIterBatchZeroSsdPass == true`.
//          Preemption NEVER swaps KV blocks to SSD; victims are either
//          offloaded to pinned DDR5 host RAM (`PreemptedInRam`) or reclaimed
//          for zero-I/O recomputation (`PreemptedRecompute`).
//        - Enforces `STRATA_HC_Q8=0` and `STRATA_KV_FP8=0` at both config and
//          runtime environment layers.
//   3. Iteration-Level Continuous Batching (Orca / vLLM V1):
//        - Explicit Waiting, Running, PreemptedInRam, PreemptedRecompute,
//          Completed, and Aborted lifecycle states.
//        - Immediate iteration-level slot & KV-block reclamation on EOS /
//          completion or abort.
//   4. Chunked-Prefill + Decode Token Budget Interleaving:
//        - Protects active decode ITL/TPOT by prioritizing decode tokens (1
//          token per active decode sequence) within `max_tokens_per_iter`,
//          then interleaving chunked prefill tokens across remaining budget.
//   5. Age-Boosted Anti-Starvation Priority:
//        - `effective_priority = base_priority + min(max_age_boost,
//          wait_iterations * age_boost_per_iter)` with a bounded
//          `starvation_threshold_iters` promotion tier.
//   6. Hardware Presets:
//        - AMD Radeon RX 7800 XT (gfx1101, 16 GiB VRAM, 14848 MiB safe cap).
//        - Dual-GPU (RX 7800 XT 16 GiB + RTX 3060 12 GiB = 28 GiB VRAM,
//          25600 MiB combined safe cap).
//
// All public symbols, enums, and constants use unique `IterBatch*`,
// `kIterBatch*`, or `iter_batch_*` names to guarantee zero ODR collisions in
// `namespace strata::core`.
#pragma once

#include "strata/core/sota_common_primitives.hpp"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strata::core {

// ---------------------------------------------------------------------------
// Compile-Time Constants & Environment Names
// ---------------------------------------------------------------------------

inline constexpr const char* kIterBatchEnvVar       = "STRATA_ITER_BATCH_SCHED";
inline constexpr const char* kIterBatchHcQ8EnvVar   = "STRATA_HC_Q8";
inline constexpr const char* kIterBatchKvFp8EnvVar  = "STRATA_KV_FP8";

inline constexpr bool kIterBatchZeroSsdPass         = true;
inline constexpr bool kIterBatchEnforceHcQ8Zero     = true;
inline constexpr bool kIterBatchEnforceKvFp8Zero    = true;

inline constexpr std::uint64_t kIterBatchMiB        = 1024ULL * 1024ULL;
inline constexpr std::uint64_t kIterBatchGiB        = 1024ULL * 1024ULL * 1024ULL;

// Hardware VRAM ceilings (RX 7800 XT 16 GiB & Dual-GPU 28 GiB: RX 7800 XT + RTX 3060)
inline constexpr std::uint32_t kIterBatchRx7800XtPhysicalVramMiB  = 16384u;
inline constexpr std::uint32_t kIterBatchRx7800XtSafeVramCapMiB   = 14848u;
inline constexpr std::uint32_t kIterBatchRtx3060PhysicalVramMiB   = 12288u;
inline constexpr std::uint32_t kIterBatchRtx3060SafeVramCapMiB    = 10752u;
inline constexpr std::uint32_t kIterBatchDualGpuPhysicalVramMiB   =
    kIterBatchRx7800XtPhysicalVramMiB + kIterBatchRtx3060PhysicalVramMiB;  // 28672 MiB (28 GiB)
inline constexpr std::uint32_t kIterBatchDualGpuSafeVramCapMiB    =
    kIterBatchRx7800XtSafeVramCapMiB + kIterBatchRtx3060SafeVramCapMiB;    // 25600 MiB (25 GiB)

inline constexpr std::uint32_t kIterBatchDefaultBlockTokens       = 16u;
inline constexpr std::uint32_t kIterBatchMaxBlockPoolCap          = 1u << 24;
inline constexpr std::uint64_t kIterBatchInvalidRequestId         = 0u;

// ---------------------------------------------------------------------------
// Internal Environment & Arithmetic Helpers
// ---------------------------------------------------------------------------

namespace iter_batch_detail {

inline bool env_zero_or_unset(const char* name) noexcept {
    const char* raw = (name != nullptr && name[0] != '\0') ? std::getenv(name) : nullptr;
    if (raw == nullptr) return true;
    while (*raw != '\0' && std::isspace(static_cast<unsigned char>(*raw))) ++raw;
    return *raw == '\0' || sota_common::env_flag_explicitly_disabled(name);
}

inline std::uint32_t saturating_add_u32(std::uint32_t a, std::uint32_t b) noexcept {
    const std::uint64_t sum = static_cast<std::uint64_t>(a) + static_cast<std::uint64_t>(b);
    const std::uint64_t hi = static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max());
    return static_cast<std::uint32_t>(sum > hi ? hi : sum);
}

inline std::uint32_t saturating_mul_u32(std::uint32_t a, std::uint32_t b) noexcept {
    const std::uint64_t prod = static_cast<std::uint64_t>(a) * static_cast<std::uint64_t>(b);
    const std::uint64_t hi = static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max());
    return static_cast<std::uint32_t>(prod > hi ? hi : prod);
}

inline std::uint32_t blocks_for_tokens(std::uint32_t tokens,
                                       std::uint32_t tokens_per_block) noexcept {
    if (tokens == 0u || tokens_per_block == 0u) {
        return 0u;
    }
    const std::uint64_t t = static_cast<std::uint64_t>(tokens);
    const std::uint64_t b = static_cast<std::uint64_t>(tokens_per_block);
    const std::uint64_t blocks = (t + b - 1ULL) / b;
    const std::uint64_t hi = static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max());
    return static_cast<std::uint32_t>(blocks > hi ? hi : blocks);
}

}  // namespace iter_batch_detail

// ---------------------------------------------------------------------------
// Dynamic Runtime Environment Toggles & Policy Checks (NEVER Cached)
// ---------------------------------------------------------------------------

// Reads STRATA_ITER_BATCH_SCHED on every invocation. Default OFF (false).
inline bool iter_batch_sched_enabled() noexcept {
    return sota_common::env_flag_enabled(kIterBatchEnvVar);
}

// Verifies STRATA_HC_Q8 is unset or explicitly disabled (0/false/off/no).
inline bool iter_batch_hc_q8_zero_compliant() noexcept {
    return iter_batch_detail::env_zero_or_unset(kIterBatchHcQ8EnvVar);
}

// Verifies STRATA_KV_FP8 is unset or explicitly disabled (0/false/off/no).
inline bool iter_batch_kv_fp8_zero_compliant() noexcept {
    return iter_batch_detail::env_zero_or_unset(kIterBatchKvFp8EnvVar);
}

// Verifies all hard safety invariants: 0-SSD PASS, STRATA_HC_Q8=0, STRATA_KV_FP8=0.
inline bool iter_batch_policy_compliant() noexcept {
    return kIterBatchZeroSsdPass &&
           iter_batch_hc_q8_zero_compliant() &&
           iter_batch_kv_fp8_zero_compliant();
}

// True only when the runtime toggle is ON and all safety policies are satisfied.
inline bool iter_batch_sched_active() noexcept {
    return iter_batch_sched_enabled() && iter_batch_policy_compliant();
}

// ---------------------------------------------------------------------------
// Public Enums
// ---------------------------------------------------------------------------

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
    Rx7800Xt16GiB = 0,  // AMD Radeon RX 7800 XT (gfx1101, 16 GiB VRAM)
    DualGpu28GiB  = 1,  // RX 7800 XT (16 GiB) + RTX 3060 (12 GiB) = 28 GiB VRAM
    Custom        = 2,
};

enum class IterBatchRequestState : std::uint8_t {
    Waiting            = 0,
    Running            = 1,
    PreemptedInRam     = 2,  // Parked in pinned DDR5 host RAM (NEVER SSD)
    PreemptedRecompute = 3,  // KV freed; will recompute on re-admission (0-SSD)
    Completed          = 4,
    Aborted            = 5,
};

enum class IterBatchPreemptPolicy : std::uint8_t {
    AutoPreferRamThenRecompute = 0,  // Prefer pinned DDR5 RAM; fall back to recompute
    PinnedDdr5RamOnly          = 1,  // Park in pinned DDR5 RAM if space exists, else recompute
    RecomputeOnly              = 2,  // Always recompute (0 RAM offload bytes)
    SsdForbidden               = 3,  // Explicitly rejected (0-SSD PASS invariant)
};

enum class IterBatchPreemptAction : std::uint8_t {
    None            = 0,
    OffloadToDdr5   = 1,
    Recompute       = 2,
};

enum class IterBatchTokenPhase : std::uint8_t {
    PrefillChunk = 0,
    DecodeStep   = 1,
};

// ---------------------------------------------------------------------------
// Public Configuration & Descriptor Structs
// ---------------------------------------------------------------------------

struct IterBatchHardwareSpec {
    IterBatchHardwareProfile profile              = IterBatchHardwareProfile::Rx7800Xt16GiB;
    std::uint32_t            primary_vram_mib     = kIterBatchRx7800XtPhysicalVramMiB;
    std::uint32_t            secondary_vram_mib   = 0u;
    std::uint32_t            total_vram_mib       = kIterBatchRx7800XtPhysicalVramMiB;
    std::uint32_t            safe_vram_cap_mib    = kIterBatchRx7800XtSafeVramCapMiB;
    std::uint32_t            pinned_ddr5_cap_mib  = 12288u;  // 12 GiB pinned DDR5 preemption pool
    std::uint64_t            ssd_swap_cap_bytes   = 0u;      // MUST remain 0 (0-SSD PASS)
};

struct IterBatchConfig {
    IterBatchHardwareSpec  hardware{};
    std::uint32_t          tokens_per_block           = kIterBatchDefaultBlockTokens;
    std::uint32_t          bytes_per_kv_block         = 262144u;  // 256 KiB per 16-token KV block
    std::uint32_t          total_gpu_kv_blocks        = 8192u;    // GPU VRAM KV block pool
    std::uint32_t          total_ram_kv_blocks        = 16384u;   // Pinned DDR5 RAM KV block pool
    std::uint32_t          max_running_seqs           = 16u;      // Max concurrent running sequences
    std::uint32_t          max_tokens_per_iter        = 512u;     // Total token budget per iteration
    std::uint32_t          max_prefill_chunk_tokens   = 256u;     // Max prefill chunk per seq/iter
    std::uint32_t          min_prefill_chunk_tokens   = 16u;      // Min prefill chunk for admission
    std::uint32_t          age_boost_per_iter         = 4u;       // Priority boost per waited iter
    std::uint32_t          max_age_boost              = 500u;     // Cap on linear age boost
    std::uint32_t          starvation_threshold_iters = 16u;      // Promotion threshold
    bool                   enforce_runtime_env_policy = true;     // Check STRATA_HC_Q8/KV_FP8 at step
    bool                   reject_if_total_exceeds_vram = true;   // Reject reqs > total_gpu_kv_blocks
    bool                   allow_ssd_swap             = false;    // MUST be false (0-SSD PASS)
    bool                   allow_hc_q8                = false;    // MUST be false (STRATA_HC_Q8=0)
    bool                   allow_kv_fp8               = false;    // MUST be false (STRATA_KV_FP8=0)
};

inline IterBatchConfig iter_batch_default_config(IterBatchHardwareProfile profile) noexcept {
    IterBatchConfig cfg{};
    cfg.tokens_per_block           = kIterBatchDefaultBlockTokens;
    cfg.bytes_per_kv_block         = 262144u;  // 256 KiB/block
    cfg.age_boost_per_iter         = 4u;
    cfg.max_age_boost              = 500u;
    cfg.starvation_threshold_iters = 16u;
    cfg.enforce_runtime_env_policy = true;
    cfg.reject_if_total_exceeds_vram = true;
    cfg.allow_ssd_swap             = false;
    cfg.allow_hc_q8                = false;
    cfg.allow_kv_fp8               = false;

    if (profile == IterBatchHardwareProfile::DualGpu28GiB) {
        cfg.hardware.profile             = IterBatchHardwareProfile::DualGpu28GiB;
        cfg.hardware.primary_vram_mib    = kIterBatchRx7800XtPhysicalVramMiB;
        cfg.hardware.secondary_vram_mib  = kIterBatchRtx3060PhysicalVramMiB;
        cfg.hardware.total_vram_mib      = kIterBatchDualGpuPhysicalVramMiB;
        cfg.hardware.safe_vram_cap_mib   = kIterBatchDualGpuSafeVramCapMiB;
        cfg.hardware.pinned_ddr5_cap_mib = 16384u;  // 16 GiB pinned DDR5 pool
        cfg.hardware.ssd_swap_cap_bytes  = 0u;
        cfg.total_gpu_kv_blocks          = 16384u;  // ~4 GiB KV pool across 28 GiB Dual-GPU
        cfg.total_ram_kv_blocks          = 32768u;  // ~8 GiB pinned DDR5 preemption pool
        cfg.max_running_seqs             = 32u;
        cfg.max_tokens_per_iter          = 1024u;
        cfg.max_prefill_chunk_tokens     = 512u;
        cfg.min_prefill_chunk_tokens     = 16u;
    } else {
        cfg.hardware.profile             = profile;
        cfg.hardware.primary_vram_mib    = kIterBatchRx7800XtPhysicalVramMiB;
        cfg.hardware.secondary_vram_mib  = 0u;
        cfg.hardware.total_vram_mib      = kIterBatchRx7800XtPhysicalVramMiB;
        cfg.hardware.safe_vram_cap_mib   = kIterBatchRx7800XtSafeVramCapMiB;
        cfg.hardware.pinned_ddr5_cap_mib = 12288u;  // 12 GiB pinned DDR5 pool
        cfg.hardware.ssd_swap_cap_bytes  = 0u;
        cfg.total_gpu_kv_blocks          = 8192u;   // ~2 GiB KV pool on RX 7800 XT 16 GiB
        cfg.total_ram_kv_blocks          = 16384u;  // ~4 GiB pinned DDR5 preemption pool
        cfg.max_running_seqs             = 16u;
        cfg.max_tokens_per_iter          = 512u;
        cfg.max_prefill_chunk_tokens     = 256u;
        cfg.min_prefill_chunk_tokens     = 16u;
    }
    return cfg;
}

inline IterBatchStatus iter_batch_validate_config(const IterBatchConfig& cfg) noexcept {
    if (cfg.allow_ssd_swap || cfg.hardware.ssd_swap_cap_bytes != 0u) {
        return IterBatchStatus::SsdSwapForbidden;
    }
    if (cfg.allow_hc_q8) {
        return IterBatchStatus::HcQ8Forbidden;
    }
    if (cfg.allow_kv_fp8) {
        return IterBatchStatus::KvFp8Forbidden;
    }
    if (!cfg.enforce_runtime_env_policy) {
        return IterBatchStatus::InvalidConfig;
    }
    if (cfg.hardware.profile != IterBatchHardwareProfile::Rx7800Xt16GiB &&
        cfg.hardware.profile != IterBatchHardwareProfile::DualGpu28GiB &&
        cfg.hardware.profile != IterBatchHardwareProfile::Custom) {
        return IterBatchStatus::InvalidConfig;
    }
    if (cfg.tokens_per_block == 0u ||
        cfg.bytes_per_kv_block == 0u ||
        cfg.total_gpu_kv_blocks == 0u ||
        cfg.total_gpu_kv_blocks > kIterBatchMaxBlockPoolCap ||
        cfg.total_ram_kv_blocks > kIterBatchMaxBlockPoolCap ||
        cfg.max_running_seqs == 0u ||
        cfg.max_tokens_per_iter == 0u ||
        cfg.max_prefill_chunk_tokens == 0u ||
        cfg.min_prefill_chunk_tokens == 0u ||
        cfg.min_prefill_chunk_tokens > cfg.max_prefill_chunk_tokens) {
        return IterBatchStatus::InvalidConfig;
    }
    if (cfg.hardware.total_vram_mib == 0u ||
        cfg.hardware.safe_vram_cap_mib == 0u ||
        cfg.hardware.safe_vram_cap_mib > cfg.hardware.total_vram_mib) {
        return IterBatchStatus::InvalidConfig;
    }
    const std::uint64_t gpu_pool_bytes =
        static_cast<std::uint64_t>(cfg.total_gpu_kv_blocks) *
        static_cast<std::uint64_t>(cfg.bytes_per_kv_block);
    const std::uint64_t gpu_cap_bytes =
        static_cast<std::uint64_t>(cfg.hardware.safe_vram_cap_mib) * kIterBatchMiB;
    if (gpu_pool_bytes > gpu_cap_bytes) {
        return IterBatchStatus::InvalidConfig;
    }
    const std::uint64_t ram_pool_bytes =
        static_cast<std::uint64_t>(cfg.total_ram_kv_blocks) *
        static_cast<std::uint64_t>(cfg.bytes_per_kv_block);
    const std::uint64_t ram_cap_bytes =
        static_cast<std::uint64_t>(cfg.hardware.pinned_ddr5_cap_mib) * kIterBatchMiB;
    if (ram_pool_bytes > ram_cap_bytes) {
        return IterBatchStatus::InvalidConfig;
    }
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
    std::uint32_t          ssd_kv_blocks       = 0u;  // Invariant: always strictly 0
    std::uint32_t          preemption_count    = 0u;
    IterBatchPreemptPolicy preempt_policy      = IterBatchPreemptPolicy::AutoPreferRamThenRecompute;
    IterBatchRequestState  state               = IterBatchRequestState::Waiting;

    [[nodiscard]] std::uint32_t remaining_prefill() const noexcept {
        return prompt_tokens > prefill_done_tokens ? (prompt_tokens - prefill_done_tokens) : 0u;
    }

    [[nodiscard]] std::uint32_t remaining_decode() const noexcept {
        return max_decode_tokens > decode_done_tokens
                   ? (max_decode_tokens - decode_done_tokens)
                   : 0u;
    }

    [[nodiscard]] std::uint32_t computed_tokens() const noexcept {
        return iter_batch_detail::saturating_add_u32(prefill_done_tokens, decode_done_tokens);
    }

    [[nodiscard]] bool is_prefill_complete() const noexcept {
        return prefill_done_tokens >= prompt_tokens;
    }

    [[nodiscard]] bool is_decode_phase() const noexcept {
        return is_prefill_complete() && remaining_decode() > 0u;
    }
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
    std::uint64_t                             ssd_swap_bytes_this_iter   = 0u;  // Always 0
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
    std::uint64_t interleaved_iterations      = 0u;  // Iterations with BOTH prefill & decode
    std::uint64_t starvation_promotions       = 0u;
    std::uint64_t ram_offload_events          = 0u;
    std::uint64_t ram_offload_blocks_total    = 0u;
    std::uint64_t ram_offload_bytes_total     = 0u;
    std::uint64_t ram_reload_events           = 0u;
    std::uint64_t ram_reload_blocks_total     = 0u;
    std::uint64_t recompute_preempt_events    = 0u;
    std::uint64_t recompute_tokens_total      = 0u;
    std::uint64_t ssd_swap_events             = 0u;  // Invariant: always strictly 0
    std::uint64_t ssd_swap_bytes_total        = 0u;  // Invariant: always strictly 0
    std::uint32_t peak_running_seqs           = 0u;
    std::uint32_t peak_gpu_kv_blocks          = 0u;
    std::uint32_t peak_ram_kv_blocks          = 0u;
};

// ---------------------------------------------------------------------------
// Iteration-Level Continuous Batching & Swap-Free Admission Scheduler
// ---------------------------------------------------------------------------

class IterBatchScheduler {
public:
    explicit IterBatchScheduler(const IterBatchConfig& cfg =
                                    iter_batch_default_config(
                                        IterBatchHardwareProfile::Rx7800Xt16GiB)) noexcept
        : cfg_(cfg), config_status_(iter_batch_validate_config(cfg)) {}

    [[nodiscard]] bool valid() const noexcept {
        return config_status_ == IterBatchStatus::Ok;
    }

    [[nodiscard]] IterBatchStatus config_status() const noexcept {
        return config_status_;
    }

    [[nodiscard]] const IterBatchConfig& config() const noexcept {
        return cfg_;
    }

    [[nodiscard]] const IterBatchSchedulerStats& stats() const noexcept {
        return stats_;
    }

    [[nodiscard]] std::uint64_t current_iteration() const noexcept {
        return current_iter_;
    }

    [[nodiscard]] std::uint32_t used_gpu_kv_blocks() const noexcept {
        return used_gpu_kv_blocks_;
    }

    [[nodiscard]] std::uint32_t free_gpu_kv_blocks() const noexcept {
        return cfg_.total_gpu_kv_blocks > used_gpu_kv_blocks_
                   ? (cfg_.total_gpu_kv_blocks - used_gpu_kv_blocks_)
                   : 0u;
    }

    [[nodiscard]] std::uint32_t used_ram_kv_blocks() const noexcept {
        return used_ram_kv_blocks_;
    }

    [[nodiscard]] std::uint32_t free_ram_kv_blocks() const noexcept {
        return cfg_.total_ram_kv_blocks > used_ram_kv_blocks_
                   ? (cfg_.total_ram_kv_blocks - used_ram_kv_blocks_)
                   : 0u;
    }

    [[nodiscard]] std::size_t waiting_count() const noexcept {
        return count_by_state(IterBatchRequestState::Waiting);
    }

    [[nodiscard]] std::size_t running_count() const noexcept {
        return count_by_state(IterBatchRequestState::Running);
    }

    [[nodiscard]] std::size_t preempted_in_ram_count() const noexcept {
        return count_by_state(IterBatchRequestState::PreemptedInRam);
    }

    [[nodiscard]] std::size_t preempted_recompute_count() const noexcept {
        return count_by_state(IterBatchRequestState::PreemptedRecompute);
    }

    [[nodiscard]] bool has_active_requests() const noexcept {
        for (const auto& kv : requests_) {
            const auto st = kv.second.state;
            if (st == IterBatchRequestState::Waiting ||
                st == IterBatchRequestState::Running ||
                st == IterBatchRequestState::PreemptedInRam ||
                st == IterBatchRequestState::PreemptedRecompute) {
                return true;
            }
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
        const std::uint32_t capped_boost = std::min(raw_boost, cfg_.max_age_boost);
        return iter_batch_detail::saturating_add_u32(req.base_priority, capped_boost);
    }

    [[nodiscard]] bool is_starvation_promoted(const IterBatchRequest& req) const noexcept {
        return cfg_.starvation_threshold_iters > 0u &&
               req.wait_iterations >= cfg_.starvation_threshold_iters;
    }

    // Submit a new inference request into the Waiting queue.
    [[nodiscard]] IterBatchStatus submit_request(const IterBatchRequestSpec& spec) {
        if (!valid()) {
            return config_status_;
        }
        if (spec.preempt_policy == IterBatchPreemptPolicy::SsdForbidden) {
            return IterBatchStatus::SsdSwapForbidden;
        }
        if (spec.preempt_policy != IterBatchPreemptPolicy::AutoPreferRamThenRecompute &&
            spec.preempt_policy != IterBatchPreemptPolicy::PinnedDdr5RamOnly &&
            spec.preempt_policy != IterBatchPreemptPolicy::RecomputeOnly) {
            return IterBatchStatus::InvalidRequest;
        }
        if (spec.request_id == kIterBatchInvalidRequestId || spec.prompt_tokens == 0u) {
            return IterBatchStatus::InvalidRequest;
        }
        if (requests_.find(spec.request_id) != requests_.end()) {
            return IterBatchStatus::DuplicateRequestId;
        }
        const std::uint64_t total_tokens =
            static_cast<std::uint64_t>(spec.prompt_tokens) +
            static_cast<std::uint64_t>(spec.max_decode_tokens);
        if (total_tokens >
            static_cast<std::uint64_t>(std::numeric_limits<std::uint32_t>::max())) {
            return IterBatchStatus::Overflow;
        }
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
        req.prefill_done_tokens = 0u;
        req.decode_done_tokens  = 0u;
        req.base_priority       = spec.base_priority;
        req.arrival_iter        = current_iter_;
        req.last_scheduled_iter = current_iter_;
        req.wait_iterations     = 0u;
        req.gpu_kv_blocks       = 0u;
        req.ram_kv_blocks       = 0u;
        req.ssd_kv_blocks       = 0u;
        req.preemption_count    = 0u;
        req.preempt_policy      = spec.preempt_policy;
        req.state               = IterBatchRequestState::Waiting;

        requests_.emplace(spec.request_id, req);
        ++stats_.total_submitted;
        return IterBatchStatus::Ok;
    }

    // Mark an active request finished early (e.g., EOS token hit), immediately
    // reclaiming any GPU VRAM or pinned DDR5 RAM KV blocks.
    [[nodiscard]] IterBatchStatus finish_request(std::uint64_t request_id) noexcept {
        if (!valid()) {
            return config_status_;
        }
        auto it = requests_.find(request_id);
        if (it == requests_.end()) {
            return IterBatchStatus::RequestNotFound;
        }
        IterBatchRequest& req = it->second;
        if (req.state == IterBatchRequestState::Completed ||
            req.state == IterBatchRequestState::Aborted) {
            return IterBatchStatus::InvalidStateTransition;
        }
        release_all_blocks(req);
        req.state = IterBatchRequestState::Completed;
        ++stats_.total_completed;
        return IterBatchStatus::Ok;
    }

    // Abort/cancel a Waiting, Running, or Preempted request and reclaim blocks.
    [[nodiscard]] IterBatchStatus abort_request(std::uint64_t request_id) noexcept {
        if (!valid()) {
            return config_status_;
        }
        auto it = requests_.find(request_id);
        if (it == requests_.end()) {
            return IterBatchStatus::RequestNotFound;
        }
        IterBatchRequest& req = it->second;
        if (req.state == IterBatchRequestState::Completed ||
            req.state == IterBatchRequestState::Aborted) {
            return IterBatchStatus::InvalidStateTransition;
        }
        release_all_blocks(req);
        req.state = IterBatchRequestState::Aborted;
        ++stats_.total_aborted;
        return IterBatchStatus::Ok;
    }

    // Execute one iteration-level scheduling step:
    //   Phase A: Schedule active Running decode sequences (1 token each).
    //   Phase B: Re-admit PreemptedInRam / PreemptedRecompute & admit Waiting
    //            sequences using age-boosted anti-starvation priority.
    //   Phase C: Interleave chunked prefill for Running prefill sequences with
    //            remaining token budget.
    //   Phase D: Commit token progress, reclaim completed requests immediately,
    //            and age unscheduled requests.
    [[nodiscard]] IterBatchStepResult step() {
        IterBatchStepResult result{};
        if (!valid()) {
            result.status = config_status_;
            return result;
        }
        if (!iter_batch_hc_q8_zero_compliant()) {
            result.status = IterBatchStatus::HcQ8Forbidden;
            return result;
        }
        if (!iter_batch_kv_fp8_zero_compliant()) {
            result.status = IterBatchStatus::KvFp8Forbidden;
            return result;
        }

        ++current_iter_;
        ++stats_.total_iterations;
        result.iteration = current_iter_;

        if (!has_active_requests()) {
            result.idle = true;
            populate_pool_snapshot(result);
            return result;
        }

        std::uint32_t remaining_budget = cfg_.max_tokens_per_iter;
        std::unordered_map<std::uint64_t, bool> scheduled_this_iter;

        // -------------------------------------------------------------------
        // Phase A: Running Decode Sequences (ITL/TPOT protection)
        // -------------------------------------------------------------------
        std::vector<std::uint64_t> running_decodes;
        for (const auto& kv : requests_) {
            if (kv.second.state == IterBatchRequestState::Running &&
                kv.second.is_decode_phase()) {
                running_decodes.push_back(kv.first);
            }
        }
        sort_by_priority_desc(running_decodes);

        for (std::uint64_t req_id : running_decodes) {
            if (remaining_budget == 0u) {
                break;
            }
            IterBatchRequest& req = requests_.at(req_id);
            if (req.state != IterBatchRequestState::Running) {
                // May have been preempted earlier in this same step.
                continue;
            }
            const std::uint32_t next_tokens = req.computed_tokens() + 1u;
            const std::uint32_t needed_total_blocks =
                iter_batch_detail::blocks_for_tokens(next_tokens, cfg_.tokens_per_block);
            const std::uint32_t extra_blocks =
                needed_total_blocks > req.gpu_kv_blocks
                    ? (needed_total_blocks - req.gpu_kv_blocks)
                    : 0u;

            if (extra_blocks > free_gpu_kv_blocks()) {
                if (!try_preempt_for_blocks(extra_blocks,
                                            req_id,
                                            effective_priority(req),
                                            is_starvation_promoted(req),
                                            /*allow_equal_priority_lifo=*/true,
                                            scheduled_this_iter,
                                            result)) {
                    continue;
                }
            }

            if (extra_blocks > 0u) {
                allocate_gpu_blocks(req, extra_blocks);
            }

            IterBatchScheduledTokenSlice slice{};
            slice.request_id          = req_id;
            slice.phase               = IterBatchTokenPhase::DecodeStep;
            slice.token_offset        = req.computed_tokens();
            slice.token_count         = 1u;
            slice.effective_priority  = effective_priority(req);
            slice.starvation_promoted = is_starvation_promoted(req);
            slice.admitted_this_iter  = false;
            slice.reloaded_from_ram   = false;

            req.decode_done_tokens += 1u;
            remaining_budget -= 1u;
            result.scheduled_decode_tokens += 1u;
            stats_.total_decode_tokens += 1u;
            scheduled_this_iter[req_id] = true;

            if (req.remaining_decode() == 0u) {
                slice.completed_this_iter = true;
                release_all_blocks(req);
                req.state = IterBatchRequestState::Completed;
                ++stats_.total_completed;
                result.completed_request_ids.push_back(req_id);
            }
            result.scheduled_slices.push_back(slice);
        }

        // -------------------------------------------------------------------
        // Phase B: Re-admission (PreemptedInRam / PreemptedRecompute) &
        //          Admission (Waiting) with Age-Boosted Anti-Starvation
        // -------------------------------------------------------------------
        auto was_preempted_this_iter = [&result](std::uint64_t id) noexcept {
            for (const auto& ev : result.preemptions) {
                if (ev.request_id == id) {
                    return true;
                }
            }
            return false;
        };
        std::vector<std::uint64_t> admission_candidates;
        for (const auto& kv : requests_) {
            if (was_preempted_this_iter(kv.first)) {
                // Prevent same-iteration preemption -> immediate re-admission thrashing.
                continue;
            }
            const auto st = kv.second.state;
            if (st == IterBatchRequestState::Waiting ||
                st == IterBatchRequestState::PreemptedInRam ||
                st == IterBatchRequestState::PreemptedRecompute) {
                admission_candidates.push_back(kv.first);
            }
        }
        sort_admission_candidates(admission_candidates);

        for (std::uint64_t req_id : admission_candidates) {
            if (remaining_budget == 0u) {
                break;
            }
            IterBatchRequest& req = requests_.at(req_id);
            const bool promoted = is_starvation_promoted(req);
            const std::uint32_t eff_prio = effective_priority(req);

            const bool need_slot = (running_count() >= cfg_.max_running_seqs);
            if (need_slot && !promoted) {
                continue;
            }

            if (req.state == IterBatchRequestState::PreemptedInRam) {
                const bool decode_next = req.is_decode_phase();
                const std::uint32_t next_tokens =
                    decode_next
                        ? (req.computed_tokens() + 1u)
                        : (req.computed_tokens() +
                           std::min({req.remaining_prefill(),
                                     cfg_.max_prefill_chunk_tokens,
                                     remaining_budget}));
                const std::uint32_t needed_gpu_blocks = std::max(
                    req.ram_kv_blocks,
                    iter_batch_detail::blocks_for_tokens(next_tokens, cfg_.tokens_per_block));

                if (need_slot) {
                    if (!can_preempt_slot_and_blocks(needed_gpu_blocks,
                                                     req_id,
                                                     eff_prio,
                                                     true,
                                                     scheduled_this_iter) ||
                        !try_preempt_one_victim(req_id, eff_prio, true, scheduled_this_iter, result)) {
                        continue;
                    }
                }

                if (needed_gpu_blocks > free_gpu_kv_blocks()) {
                    if (!promoted ||
                        !try_preempt_for_blocks(needed_gpu_blocks,
                                                req_id,
                                                eff_prio,
                                                true,
                                                /*allow_equal_priority_lifo=*/false,
                                                scheduled_this_iter,
                                                result)) {
                        continue;
                    }
                }

                // Reload KV blocks from pinned DDR5 RAM back to GPU VRAM.
                const std::uint32_t reloaded_blocks = req.ram_kv_blocks;
                used_ram_kv_blocks_ -= reloaded_blocks;
                req.ram_kv_blocks = 0u;
                allocate_gpu_blocks(req, needed_gpu_blocks);
                req.state = IterBatchRequestState::Running;
                ++stats_.ram_reload_events;
                stats_.ram_reload_blocks_total += reloaded_blocks;
                if (promoted) {
                    ++stats_.starvation_promotions;
                }

                if (decode_next) {
                    IterBatchScheduledTokenSlice slice{};
                    slice.request_id          = req_id;
                    slice.phase               = IterBatchTokenPhase::DecodeStep;
                    slice.token_offset        = req.computed_tokens();
                    slice.token_count         = 1u;
                    slice.effective_priority  = eff_prio;
                    slice.starvation_promoted = promoted;
                    slice.admitted_this_iter  = true;
                    slice.reloaded_from_ram   = true;

                    req.decode_done_tokens += 1u;
                    remaining_budget -= 1u;
                    result.scheduled_decode_tokens += 1u;
                    stats_.total_decode_tokens += 1u;
                    scheduled_this_iter[req_id] = true;

                    if (req.remaining_decode() == 0u) {
                        slice.completed_this_iter = true;
                        release_all_blocks(req);
                        req.state = IterBatchRequestState::Completed;
                        ++stats_.total_completed;
                        result.completed_request_ids.push_back(req_id);
                    }
                    result.scheduled_slices.push_back(slice);
                } else {
                    const std::uint32_t chunk = std::min({
                        req.remaining_prefill(),
                        cfg_.max_prefill_chunk_tokens,
                        remaining_budget
                    });
                    if (chunk > 0u) {
                        IterBatchScheduledTokenSlice slice{};
                        slice.request_id          = req_id;
                        slice.phase               = IterBatchTokenPhase::PrefillChunk;
                        slice.token_offset        = req.prefill_done_tokens;
                        slice.token_count         = chunk;
                        slice.effective_priority  = eff_prio;
                        slice.starvation_promoted = promoted;
                        slice.admitted_this_iter  = true;
                        slice.reloaded_from_ram   = true;

                        req.prefill_done_tokens += chunk;
                        remaining_budget -= chunk;
                        result.scheduled_prefill_tokens += chunk;
                        stats_.total_prefill_tokens += chunk;
                        scheduled_this_iter[req_id] = true;

                        if (req.is_prefill_complete() && req.remaining_decode() == 0u) {
                            slice.completed_this_iter = true;
                            release_all_blocks(req);
                            req.state = IterBatchRequestState::Completed;
                            ++stats_.total_completed;
                            result.completed_request_ids.push_back(req_id);
                        }
                        result.scheduled_slices.push_back(slice);
                    }
                }
            } else {
                // Waiting or PreemptedRecompute: admit with first prefill chunk.
                std::uint32_t desired_chunk = std::min({
                    req.remaining_prefill(),
                    cfg_.max_prefill_chunk_tokens,
                    remaining_budget
                });
                if (desired_chunk == 0u) {
                    continue;
                }
                const std::uint32_t min_chunk =
                    std::min({req.remaining_prefill(), cfg_.min_prefill_chunk_tokens, desired_chunk});
                std::uint32_t chunk = desired_chunk;
                std::uint32_t needed_blocks = iter_batch_detail::blocks_for_tokens(
                    req.prefill_done_tokens + chunk, cfg_.tokens_per_block);
                const std::uint32_t min_blocks = iter_batch_detail::blocks_for_tokens(
                    req.prefill_done_tokens + min_chunk, cfg_.tokens_per_block);

                if (need_slot) {
                    if (!can_preempt_slot_and_blocks(min_blocks,
                                                     req_id,
                                                     eff_prio,
                                                     true,
                                                     scheduled_this_iter) ||
                        !try_preempt_one_victim(req_id, eff_prio, true, scheduled_this_iter, result)) {
                        continue;
                    }
                }

                if (needed_blocks > free_gpu_kv_blocks()) {
                    // Try shrinking chunk down to what fits in free GPU blocks.
                    const std::uint32_t max_tokens_fitting =
                        iter_batch_detail::saturating_mul_u32(free_gpu_kv_blocks(),
                                                              cfg_.tokens_per_block);
                    if (max_tokens_fitting >= min_chunk && max_tokens_fitting > 0u) {
                        chunk = std::min(desired_chunk, max_tokens_fitting);
                        needed_blocks = iter_batch_detail::blocks_for_tokens(
                            req.prefill_done_tokens + chunk, cfg_.tokens_per_block);
                    } else if (promoted) {
                        if (!try_preempt_for_blocks(min_blocks,
                                                    req_id,
                                                    eff_prio,
                                                    true,
                                                    /*allow_equal_priority_lifo=*/false,
                                                    scheduled_this_iter,
                                                    result)) {
                            continue;
                        }
                        const std::uint32_t now_fit = iter_batch_detail::saturating_mul_u32(
                            free_gpu_kv_blocks(), cfg_.tokens_per_block);
                        chunk = std::min(desired_chunk, std::max(min_chunk, now_fit));
                        needed_blocks = iter_batch_detail::blocks_for_tokens(
                            req.prefill_done_tokens + chunk, cfg_.tokens_per_block);
                        if (needed_blocks > free_gpu_kv_blocks()) {
                            continue;
                        }
                    } else {
                        continue;
                    }
                }

                allocate_gpu_blocks(req, needed_blocks);
                req.state = IterBatchRequestState::Running;
                if (promoted) {
                    ++stats_.starvation_promotions;
                }

                IterBatchScheduledTokenSlice slice{};
                slice.request_id          = req_id;
                slice.phase               = IterBatchTokenPhase::PrefillChunk;
                slice.token_offset        = req.prefill_done_tokens;
                slice.token_count         = chunk;
                slice.effective_priority  = eff_prio;
                slice.starvation_promoted = promoted;
                slice.admitted_this_iter  = true;
                slice.reloaded_from_ram   = false;

                req.prefill_done_tokens += chunk;
                remaining_budget -= chunk;
                result.scheduled_prefill_tokens += chunk;
                stats_.total_prefill_tokens += chunk;
                scheduled_this_iter[req_id] = true;

                if (req.is_prefill_complete() && req.remaining_decode() == 0u) {
                    slice.completed_this_iter = true;
                    release_all_blocks(req);
                    req.state = IterBatchRequestState::Completed;
                    ++stats_.total_completed;
                    result.completed_request_ids.push_back(req_id);
                }
                result.scheduled_slices.push_back(slice);
            }
        }

        // -------------------------------------------------------------------
        // Phase C: Continue Chunked Prefill for Already-Running Prefill Seqs
        // -------------------------------------------------------------------
        std::vector<std::uint64_t> running_prefills;
        for (const auto& kv : requests_) {
            if (kv.second.state == IterBatchRequestState::Running &&
                !kv.second.is_prefill_complete() &&
                scheduled_this_iter.find(kv.first) == scheduled_this_iter.end()) {
                running_prefills.push_back(kv.first);
            }
        }
        sort_by_priority_desc(running_prefills);

        for (std::uint64_t req_id : running_prefills) {
            if (remaining_budget == 0u) {
                break;
            }
            IterBatchRequest& req = requests_.at(req_id);
            if (req.state != IterBatchRequestState::Running) {
                continue;
            }
            std::uint32_t chunk = std::min({
                req.remaining_prefill(),
                cfg_.max_prefill_chunk_tokens,
                remaining_budget
            });
            if (chunk == 0u) {
                continue;
            }
            std::uint32_t needed_total_blocks = iter_batch_detail::blocks_for_tokens(
                req.prefill_done_tokens + chunk, cfg_.tokens_per_block);
            std::uint32_t extra_blocks = needed_total_blocks > req.gpu_kv_blocks
                                             ? (needed_total_blocks - req.gpu_kv_blocks)
                                             : 0u;

            if (extra_blocks > free_gpu_kv_blocks()) {
                // Shrink chunk to fit free GPU blocks + slack inside current last block.
                const std::uint32_t total_block_cap = iter_batch_detail::saturating_add_u32(
                    req.gpu_kv_blocks, free_gpu_kv_blocks());
                const std::uint32_t max_tokens_total = iter_batch_detail::saturating_mul_u32(
                    total_block_cap, cfg_.tokens_per_block);
                if (max_tokens_total > req.prefill_done_tokens) {
                    chunk = std::min(chunk, max_tokens_total - req.prefill_done_tokens);
                    needed_total_blocks = iter_batch_detail::blocks_for_tokens(
                        req.prefill_done_tokens + chunk, cfg_.tokens_per_block);
                    extra_blocks = needed_total_blocks > req.gpu_kv_blocks
                                       ? (needed_total_blocks - req.gpu_kv_blocks)
                                       : 0u;
                } else {
                    if (!try_preempt_for_blocks(extra_blocks,
                                                req_id,
                                                effective_priority(req),
                                                is_starvation_promoted(req),
                                                /*allow_equal_priority_lifo=*/true,
                                                scheduled_this_iter,
                                                result)) {
                        continue;
                    }
                }
            }

            if (extra_blocks > free_gpu_kv_blocks()) {
                continue;
            }
            if (extra_blocks > 0u) {
                allocate_gpu_blocks(req, extra_blocks);
            }

            IterBatchScheduledTokenSlice slice{};
            slice.request_id          = req_id;
            slice.phase               = IterBatchTokenPhase::PrefillChunk;
            slice.token_offset        = req.prefill_done_tokens;
            slice.token_count         = chunk;
            slice.effective_priority  = effective_priority(req);
            slice.starvation_promoted = is_starvation_promoted(req);
            slice.admitted_this_iter  = false;
            slice.reloaded_from_ram   = false;

            req.prefill_done_tokens += chunk;
            remaining_budget -= chunk;
            result.scheduled_prefill_tokens += chunk;
            stats_.total_prefill_tokens += chunk;
            scheduled_this_iter[req_id] = true;

            if (req.is_prefill_complete() && req.remaining_decode() == 0u) {
                slice.completed_this_iter = true;
                release_all_blocks(req);
                req.state = IterBatchRequestState::Completed;
                ++stats_.total_completed;
                result.completed_request_ids.push_back(req_id);
            }
            result.scheduled_slices.push_back(slice);
        }

        // -------------------------------------------------------------------
        // Phase D: Age Unscheduled Active Requests & Update Telemetry
        // -------------------------------------------------------------------
        for (auto& kv : requests_) {
            IterBatchRequest& req = kv.second;
            const auto st = req.state;
            if (st == IterBatchRequestState::Completed ||
                st == IterBatchRequestState::Aborted) {
                continue;
            }
            if (scheduled_this_iter.find(req.request_id) != scheduled_this_iter.end()) {
                req.wait_iterations     = 0u;
                req.last_scheduled_iter = current_iter_;
            } else {
                req.wait_iterations = iter_batch_detail::saturating_add_u32(req.wait_iterations, 1u);
            }
        }

        result.total_scheduled_tokens =
            result.scheduled_decode_tokens + result.scheduled_prefill_tokens;
        if (result.scheduled_decode_tokens > 0u && result.scheduled_prefill_tokens > 0u) {
            ++stats_.interleaved_iterations;
        }

        const auto cur_running = static_cast<std::uint32_t>(running_count());
        stats_.peak_running_seqs  = std::max(stats_.peak_running_seqs, cur_running);
        stats_.peak_gpu_kv_blocks = std::max(stats_.peak_gpu_kv_blocks, used_gpu_kv_blocks_);
        stats_.peak_ram_kv_blocks = std::max(stats_.peak_ram_kv_blocks, used_ram_kv_blocks_);

        populate_pool_snapshot(result);
        return result;
    }

    // Verifies all internal accounting and 0-SSD PASS invariants.
    [[nodiscard]] bool verify_invariants() const noexcept {
        if (!valid()) {
            return false;
        }
        if (used_gpu_kv_blocks_ > cfg_.total_gpu_kv_blocks ||
            used_ram_kv_blocks_ > cfg_.total_ram_kv_blocks) {
            return false;
        }
        if (stats_.ssd_swap_events != 0u || stats_.ssd_swap_bytes_total != 0u) {
            return false;
        }

        std::uint64_t sum_gpu = 0u;
        std::uint64_t sum_ram = 0u;
        std::uint32_t active_running = 0u;

        for (const auto& kv : requests_) {
            const IterBatchRequest& req = kv.second;
            if (req.ssd_kv_blocks != 0u) {
                return false;
            }
            sum_gpu += req.gpu_kv_blocks;
            sum_ram += req.ram_kv_blocks;

            switch (req.state) {
                case IterBatchRequestState::Waiting:
                case IterBatchRequestState::PreemptedRecompute:
                case IterBatchRequestState::Completed:
                case IterBatchRequestState::Aborted:
                    if (req.gpu_kv_blocks != 0u || req.ram_kv_blocks != 0u) {
                        return false;
                    }
                    break;
                case IterBatchRequestState::Running: {
                    ++active_running;
                    if (req.ram_kv_blocks != 0u) {
                        return false;
                    }
                    const std::uint32_t min_blocks = iter_batch_detail::blocks_for_tokens(
                        req.computed_tokens(), cfg_.tokens_per_block);
                    if (req.gpu_kv_blocks < min_blocks) {
                        return false;
                    }
                    break;
                }
                case IterBatchRequestState::PreemptedInRam:
                    if (req.gpu_kv_blocks != 0u || req.ram_kv_blocks == 0u) {
                        return false;
                    }
                    break;
            }
        }

        return sum_gpu == used_gpu_kv_blocks_ &&
               sum_ram == used_ram_kv_blocks_ &&
               active_running <= cfg_.max_running_seqs;
    }

private:
    IterBatchConfig                                    cfg_{};
    IterBatchStatus                                    config_status_{IterBatchStatus::Ok};
    std::uint64_t                                      current_iter_{0u};
    std::uint32_t                                      used_gpu_kv_blocks_{0u};
    std::uint32_t                                      used_ram_kv_blocks_{0u};
    std::unordered_map<std::uint64_t, IterBatchRequest> requests_{};
    IterBatchSchedulerStats                            stats_{};

    [[nodiscard]] std::size_t count_by_state(IterBatchRequestState state) const noexcept {
        std::size_t n = 0u;
        for (const auto& kv : requests_) {
            if (kv.second.state == state) {
                ++n;
            }
        }
        return n;
    }

    void allocate_gpu_blocks(IterBatchRequest& req, std::uint32_t blocks) noexcept {
        used_gpu_kv_blocks_ += blocks;
        req.gpu_kv_blocks   += blocks;
    }

    void release_all_blocks(IterBatchRequest& req) noexcept {
        if (req.gpu_kv_blocks > 0u) {
            used_gpu_kv_blocks_ -= req.gpu_kv_blocks;
            req.gpu_kv_blocks = 0u;
        }
        if (req.ram_kv_blocks > 0u) {
            used_ram_kv_blocks_ -= req.ram_kv_blocks;
            req.ram_kv_blocks = 0u;
        }
        req.ssd_kv_blocks = 0u;
    }

    void populate_pool_snapshot(IterBatchStepResult& result) const noexcept {
        result.gpu_kv_blocks_used       = used_gpu_kv_blocks_;
        result.gpu_kv_blocks_free       = free_gpu_kv_blocks();
        result.ram_kv_blocks_used       = used_ram_kv_blocks_;
        result.ram_kv_blocks_free       = free_ram_kv_blocks();
        result.ssd_swap_bytes_this_iter = 0u;  // Strictly 0-SSD PASS
    }

    void sort_by_priority_desc(std::vector<std::uint64_t>& ids) const {
        std::sort(ids.begin(), ids.end(), [this](std::uint64_t a_id, std::uint64_t b_id) {
            const IterBatchRequest& a = requests_.at(a_id);
            const IterBatchRequest& b = requests_.at(b_id);
            const bool a_starv = is_starvation_promoted(a);
            const bool b_starv = is_starvation_promoted(b);
            if (a_starv != b_starv) {
                return a_starv > b_starv;
            }
            const std::uint32_t a_prio = effective_priority(a);
            const std::uint32_t b_prio = effective_priority(b);
            if (a_prio != b_prio) {
                return a_prio > b_prio;
            }
            if (a.arrival_iter != b.arrival_iter) {
                return a.arrival_iter < b.arrival_iter;
            }
            return a.request_id < b.request_id;
        });
    }

    void sort_admission_candidates(std::vector<std::uint64_t>& ids) const {
        std::sort(ids.begin(), ids.end(), [this](std::uint64_t a_id, std::uint64_t b_id) {
            const IterBatchRequest& a = requests_.at(a_id);
            const IterBatchRequest& b = requests_.at(b_id);
            const bool a_starv = is_starvation_promoted(a);
            const bool b_starv = is_starvation_promoted(b);
            if (a_starv != b_starv) {
                return a_starv > b_starv;
            }
            const std::uint32_t a_prio = effective_priority(a);
            const std::uint32_t b_prio = effective_priority(b);
            if (a_prio != b_prio) {
                return a_prio > b_prio;
            }
            // Prefer draining PreemptedInRam ahead of brand-new Waiting at equal priority
            // so pinned DDR5 RAM is recycled promptly.
            const bool a_ram = (a.state == IterBatchRequestState::PreemptedInRam);
            const bool b_ram = (b.state == IterBatchRequestState::PreemptedInRam);
            if (a_ram != b_ram) {
                return a_ram > b_ram;
            }
            if (a.arrival_iter != b.arrival_iter) {
                return a.arrival_iter < b.arrival_iter;
            }
            return a.request_id < b.request_id;
        });
    }

    // Read-only pre-check: verify both a Running slot victim AND enough
    // reclaimable GPU KV blocks exist before mutating scheduler state.
    [[nodiscard]] bool can_preempt_slot_and_blocks(
        std::uint32_t required_free_blocks,
        std::uint64_t requester_id,
        std::uint32_t requester_eff_prio,
        bool requester_starvation_promoted,
        const std::unordered_map<std::uint64_t, bool>& scheduled_this_iter) const noexcept {
        bool has_slot_victim = false;
        std::uint64_t reclaimable = free_gpu_kv_blocks();
        for (const auto& kv : requests_) {
            const IterBatchRequest& cand = kv.second;
            if (cand.state != IterBatchRequestState::Running ||
                cand.request_id == requester_id) {
                continue;
            }
            if (!requester_starvation_promoted &&
                scheduled_this_iter.find(cand.request_id) != scheduled_this_iter.end()) {
                continue;
            }
            const std::uint32_t cand_prio = effective_priority(cand);
            if (!is_starvation_promoted(cand) &&
                (cand_prio < requester_eff_prio || requester_starvation_promoted)) {
                has_slot_victim = true;
            }
            if (cand.gpu_kv_blocks > 0u) {
                if (is_starvation_promoted(cand) && !requester_starvation_promoted) {
                    continue;
                }
                if (cand_prio > requester_eff_prio && !requester_starvation_promoted) {
                    continue;
                }
                if (cand_prio == requester_eff_prio && !requester_starvation_promoted) {
                    continue;
                }
                reclaimable += cand.gpu_kv_blocks;
            }
        }
        return has_slot_victim && reclaimable >= required_free_blocks;
    }

    // Preempt a single lowest-priority Running victim (never SSD!).
    bool try_preempt_one_victim(
        std::uint64_t requester_id,
        std::uint32_t requester_eff_prio,
        bool requester_starvation_promoted,
        const std::unordered_map<std::uint64_t, bool>& scheduled_this_iter,
        IterBatchStepResult& result) {
        std::uint64_t best_victim_id = kIterBatchInvalidRequestId;
        std::uint32_t best_victim_prio = std::numeric_limits<std::uint32_t>::max();
        std::uint64_t best_victim_arrival = 0u;

        for (const auto& kv : requests_) {
            const IterBatchRequest& cand = kv.second;
            if (cand.state != IterBatchRequestState::Running ||
                cand.request_id == requester_id) {
                continue;
            }
            if (!requester_starvation_promoted &&
                scheduled_this_iter.find(cand.request_id) != scheduled_this_iter.end()) {
                // Do not preempt a sequence that already executed in this iteration
                // unless a starvation-promoted request requires immediate admission.
                continue;
            }
            if (is_starvation_promoted(cand)) {
                continue;
            }
            const std::uint32_t cand_prio = effective_priority(cand);
            const bool strictly_lower = cand_prio < requester_eff_prio;
            const bool allowed = strictly_lower || requester_starvation_promoted;
            if (!allowed) {
                continue;
            }
            // Pick lowest priority; tie-break LIFO (newest arrival, highest request_id).
            if (best_victim_id == kIterBatchInvalidRequestId ||
                cand_prio < best_victim_prio ||
                (cand_prio == best_victim_prio && cand.arrival_iter > best_victim_arrival) ||
                (cand_prio == best_victim_prio && cand.arrival_iter == best_victim_arrival &&
                 cand.request_id > best_victim_id)) {
                best_victim_id      = cand.request_id;
                best_victim_prio    = cand_prio;
                best_victim_arrival = cand.arrival_iter;
            }
        }

        if (best_victim_id == kIterBatchInvalidRequestId) {
            return false;
        }
        preempt_victim(requests_.at(best_victim_id), result);
        return true;
    }

    // Preempt one or more lowest-priority Running victims until at least
    // `required_free_blocks` GPU KV blocks are free (strictly swap-free: DDR5
    // RAM offload or recomputation, NEVER SSD).
    bool try_preempt_for_blocks(
        std::uint32_t required_free_blocks,
        std::uint64_t requester_id,
        std::uint32_t requester_eff_prio,
        bool requester_starvation_promoted,
        bool allow_equal_priority_lifo,
        const std::unordered_map<std::uint64_t, bool>& scheduled_this_iter,
        IterBatchStepResult& result) {
        if (free_gpu_kv_blocks() >= required_free_blocks) {
            return true;
        }

        std::vector<std::uint64_t> candidates;
        for (const auto& kv : requests_) {
            const IterBatchRequest& cand = kv.second;
            if (cand.state != IterBatchRequestState::Running ||
                cand.request_id == requester_id ||
                cand.gpu_kv_blocks == 0u) {
                continue;
            }
            if (!requester_starvation_promoted &&
                scheduled_this_iter.find(cand.request_id) != scheduled_this_iter.end()) {
                continue;
            }
            if (is_starvation_promoted(cand) && !requester_starvation_promoted) {
                continue;
            }
            const std::uint32_t cand_prio = effective_priority(cand);
            if (cand_prio > requester_eff_prio && !requester_starvation_promoted) {
                continue;
            }
            if (cand_prio == requester_eff_prio &&
                !requester_starvation_promoted &&
                !allow_equal_priority_lifo) {
                continue;
            }
            candidates.push_back(cand.request_id);
        }

        // Order victims: lowest priority first, then newest arrival (LIFO), then highest id.
        std::sort(candidates.begin(), candidates.end(),
                  [this](std::uint64_t a_id, std::uint64_t b_id) {
                      const IterBatchRequest& a = requests_.at(a_id);
                      const IterBatchRequest& b = requests_.at(b_id);
                      const std::uint32_t pa = effective_priority(a);
                      const std::uint32_t pb = effective_priority(b);
                      if (pa != pb) {
                          return pa < pb;
                      }
                      if (a.arrival_iter != b.arrival_iter) {
                          return a.arrival_iter > b.arrival_iter;
                      }
                      return a.request_id > b.request_id;
                  });

        // Verify total reclaimable blocks BEFORE mutating state so we never
        // unnecessarily preempt victims when the target still cannot fit.
        std::uint64_t reclaimable = free_gpu_kv_blocks();
        for (std::uint64_t vid : candidates) {
            reclaimable += requests_.at(vid).gpu_kv_blocks;
        }
        if (reclaimable < required_free_blocks) {
            return false;
        }

        for (std::uint64_t vid : candidates) {
            if (free_gpu_kv_blocks() >= required_free_blocks) {
                break;
            }
            preempt_victim(requests_.at(vid), result);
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

        const bool can_use_ram =
            (victim.preempt_policy != IterBatchPreemptPolicy::RecomputeOnly) &&
            blocks > 0u &&
            free_ram_kv_blocks() >= blocks;

        if (can_use_ram) {
            used_ram_kv_blocks_ += blocks;
            victim.ram_kv_blocks = blocks;
            victim.state         = IterBatchRequestState::PreemptedInRam;

            ev.action          = IterBatchPreemptAction::OffloadToDdr5;
            ev.ram_blocks_used = blocks;

            ++stats_.ram_offload_events;
            stats_.ram_offload_blocks_total += blocks;
            stats_.ram_offload_bytes_total  +=
                static_cast<std::uint64_t>(blocks) *
                static_cast<std::uint64_t>(cfg_.bytes_per_kv_block);
        } else {
            // Zero-I/O recomputation fallback: fold already-decoded tokens into
            // prompt tokens so KV cache can be regenerated on re-admission
            // without touching SSD or DDR5 swap.
            const std::uint32_t computed = victim.computed_tokens();
            victim.prompt_tokens       = iter_batch_detail::saturating_add_u32(
                victim.prompt_tokens, victim.decode_done_tokens);
            victim.max_decode_tokens   = victim.remaining_decode();
            victim.prefill_done_tokens = 0u;
            victim.decode_done_tokens  = 0u;
            victim.ram_kv_blocks       = 0u;
            victim.state               = IterBatchRequestState::PreemptedRecompute;

            ev.action           = IterBatchPreemptAction::Recompute;
            ev.recompute_tokens = computed;

            ++stats_.recompute_preempt_events;
            stats_.recompute_tokens_total += computed;
        }

        result.preemptions.push_back(ev);
    }
};

}  // namespace strata::core
