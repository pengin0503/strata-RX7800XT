// engine/include/strata/core/zero_copy_moe_mailbox.hpp
// PR #16 Wave 2 Package I2: Persistent Coherent Zero-Copy MoE SPSC Mailbox.
// Opt-in via STRATA_ZERO_COPY_MOE_MAILBOX=1 (default OFF -> Delta-KLD = 0.0).
#pragma once
#ifndef STRATA_CORE_ZERO_COPY_MOE_MAILBOX_HPP
#define STRATA_CORE_ZERO_COPY_MOE_MAILBOX_HPP

#include <algorithm>
#include <cmath>
#include <limits>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <thread>

#include "strata/common/rx7800xt_env_guard.hpp"
#include "strata/common/zen5_hybrid_scheduler.hpp"

namespace strata::core {

inline constexpr const char* kZeroCopyMoeMailboxEnvVar = "STRATA_ZERO_COPY_MOE_MAILBOX";
inline constexpr std::size_t kMailboxCacheLineBytes = strata::common::kZen5CacheLineBytes;
inline constexpr std::size_t kQwen4HiddenDim = 2048;
#ifndef STRATA_CORE_KQWEN4_TOPK_DEFINED
#define STRATA_CORE_KQWEN4_TOPK_DEFINED
inline constexpr std::size_t kQwen4TopK = 8;
#endif
#ifndef STRATA_CORE_KQWEN4_NUM_LAYERS_DEFINED
#define STRATA_CORE_KQWEN4_NUM_LAYERS_DEFINED
inline constexpr uint32_t kQwen4NumLayers = 40;
#endif

using strata::common::Zen5CorePinningPlan;
using strata::common::make_ryzen7_9700x_pinning_plan;
using strata::common::deterministic_reduce_layer_outputs;
using CommonDoorbellSlab = strata::common::ZeroCopyDoorbellSlab;

inline constexpr Zen5CorePinningPlan default_mailbox_pinning_plan() noexcept {
    return strata::common::make_ryzen7_9700x_pinning_plan();
}

inline bool is_zero_copy_moe_mailbox_enabled() noexcept {
    return strata::common::is_exact_one(
        strata::common::default_env_lookup(kZeroCopyMoeMailboxEnvVar));
}

inline void mailbox_cpu_relax() noexcept {
    strata::common::cpu_relax_pause();
}

struct HipCoherentMailboxSpec {
    static constexpr bool kRequiresCoherentHostMemory = true;
    static constexpr bool kRequiresMappedDevicePointer = true;
    static constexpr std::size_t kAlignmentBytes = kMailboxCacheLineBytes;
    static constexpr std::size_t kHiddenDim = kQwen4HiddenDim;
    static constexpr std::size_t kMaxColdExperts = kQwen4TopK;
};

/// 64B cache-line-padded SPSC mailbox slot for GPU <-> CPU MoE cold-expert offload.
/// 4x64B cache-line-isolated GPU<->CPU doorbell slab for Verifier (Win11 WDDM coherent mapped).
struct alignas(kMailboxCacheLineBytes) ZeroCopyDoorbellSlab {
    alignas(kMailboxCacheLineBytes) uint32_t seq;    // GPU -> CPU doorbell counter
    alignas(kMailboxCacheLineBytes) uint32_t flag;   // CPU -> GPU cold-expert rows ready
    alignas(kMailboxCacheLineBytes) uint32_t flagA;  // CPU -> GPU plan ready
    alignas(kMailboxCacheLineBytes) uint32_t flagB;  // CPU -> GPU PCIe DMA ready
};
static_assert(sizeof(ZeroCopyDoorbellSlab) == 4 * kMailboxCacheLineBytes,
              "ZeroCopyDoorbellSlab must place each doorbell word on its own 64B cache line");
static_assert(sizeof(ZeroCopyDoorbellSlab) == sizeof(strata::common::ZeroCopyDoorbellSlab),
              "ZeroCopyDoorbellSlab must match strata::common::ZeroCopyDoorbellSlab size");
static_assert(alignof(ZeroCopyDoorbellSlab) == alignof(strata::common::ZeroCopyDoorbellSlab),
              "ZeroCopyDoorbellSlab must match strata::common::ZeroCopyDoorbellSlab alignment");

inline void bridge_to_common_doorbell_slab(
    const ZeroCopyDoorbellSlab& src,
    strata::common::ZeroCopyDoorbellSlab& dst) noexcept {
    dst.seq.store(static_cast<uint64_t>(src.seq), std::memory_order_release);
    dst.flag.store(src.flag, std::memory_order_release);
    dst.flagA.store(src.flagA, std::memory_order_release);
    dst.flagB.store(src.flagB, std::memory_order_release);
}

inline void bridge_from_common_doorbell_slab(
    const strata::common::ZeroCopyDoorbellSlab& src,
    ZeroCopyDoorbellSlab& dst) noexcept {
    const uint64_t raw_seq = src.seq.load(std::memory_order_acquire);
    constexpr uint64_t kMaxU32 = (std::numeric_limits<uint32_t>::max)();
    dst.seq = static_cast<uint32_t>(raw_seq > kMaxU32 ? kMaxU32 : raw_seq);
    dst.flag = src.flag.load(std::memory_order_acquire);
    dst.flagA = src.flagA.load(std::memory_order_acquire);
    dst.flagB = src.flagB.load(std::memory_order_acquire);
}

static_assert(kQwen4HiddenDim <= strata::common::ZeroCopyMoeMailboxSlot::kMaxHiddenDim,
              "kQwen4HiddenDim must fit within strata::common::ZeroCopyMoeMailboxSlot::kMaxHiddenDim");
static_assert(kQwen4TopK <= strata::common::ZeroCopyMoeMailboxSlot::kMaxTopK,
              "kQwen4TopK must fit within strata::common::ZeroCopyMoeMailboxSlot::kMaxTopK");

struct alignas(kMailboxCacheLineBytes) ZeroCopyMoeMailboxSlot {
    alignas(kMailboxCacheLineBytes) std::atomic<uint64_t> gpu_req_seq{0};
    alignas(kMailboxCacheLineBytes) std::atomic<uint64_t> cpu_done_seq{0};

    alignas(kMailboxCacheLineBytes) uint32_t layer_id = 0;
    uint32_t n_cold_experts = 0;
    int32_t cold_expert_ids[kQwen4TopK]{};
    float cold_expert_weights[kQwen4TopK]{};

    alignas(kMailboxCacheLineBytes) float hidden_in[kQwen4HiddenDim]{};
    alignas(kMailboxCacheLineBytes) float cold_out[kQwen4HiddenDim]{};

    void reset() noexcept {
        gpu_req_seq.store(0, std::memory_order_relaxed);
        cpu_done_seq.store(0, std::memory_order_relaxed);
        layer_id = 0;
        n_cold_experts = 0;
        std::memset(cold_expert_ids, 0, sizeof(cold_expert_ids));
        std::memset(cold_expert_weights, 0, sizeof(cold_expert_weights));
        std::memset(hidden_in, 0, sizeof(hidden_in));
        std::memset(cold_out, 0, sizeof(cold_out));
    }

    uint64_t publish_request(
        uint32_t layer,
        uint32_t n_cold,
        const int32_t* expert_ids,
        const float* expert_weights,
        const float* hidden,
        std::size_t hidden_dim = kQwen4HiddenDim) noexcept {
        const uint32_t clamped_cold = (std::min)(n_cold, static_cast<uint32_t>(kQwen4TopK));
        const std::size_t copy_dim = (hidden != nullptr) ? (std::min)(hidden_dim, kQwen4HiddenDim) : 0u;

        layer_id = layer;
        n_cold_experts = clamped_cold;
        for (uint32_t i = 0; i < clamped_cold; ++i) {
            cold_expert_ids[i] = (expert_ids != nullptr) ? expert_ids[i] : 0;
            cold_expert_weights[i] = (expert_weights != nullptr) ? expert_weights[i] : 0.0f;
        }
        for (uint32_t i = clamped_cold; i < static_cast<uint32_t>(kQwen4TopK); ++i) {
            cold_expert_ids[i] = -1;
            cold_expert_weights[i] = 0.0f;
        }
        if (copy_dim > 0) std::memcpy(hidden_in, hidden, copy_dim * sizeof(float));
        if (copy_dim < kQwen4HiddenDim) {
            std::memset(hidden_in + copy_dim, 0, (kQwen4HiddenDim - copy_dim) * sizeof(float));
        }

        const uint64_t next_seq = gpu_req_seq.load(std::memory_order_relaxed) + 1ULL;
        gpu_req_seq.store(next_seq, std::memory_order_release);
        return next_seq;
    }

    bool poll_completion(uint64_t expected_seq) const noexcept {
        return cpu_done_seq.load(std::memory_order_acquire) >= expected_seq;
    }

    void wait_completion(uint64_t expected_seq, uint32_t spin_before_yield = 256) const noexcept {
        uint32_t spins = 0;
        while (cpu_done_seq.load(std::memory_order_acquire) < expected_seq) {
            spin_or_yield(spins, spin_before_yield);
        }
    }

    bool try_acquire_request(uint64_t last_seen_seq, uint64_t& out_seq) const noexcept {
        const uint64_t seq = gpu_req_seq.load(std::memory_order_acquire);
        if (seq > last_seen_seq) {
            out_seq = seq;
            return true;
        }
        return false;
    }

    uint64_t wait_request(uint64_t last_seen_seq, uint32_t spin_before_yield = 256) const noexcept {
        uint32_t spins = 0;
        for (;;) {
            const uint64_t seq = gpu_req_seq.load(std::memory_order_acquire);
            if (seq > last_seen_seq) return seq;
            spin_or_yield(spins, spin_before_yield);
        }
    }

    void publish_completion(uint64_t completed_seq) noexcept {
        cpu_done_seq.store(completed_seq, std::memory_order_release);
    }

private:
    static void spin_or_yield(uint32_t& spins, uint32_t spin_before_yield) noexcept {
        if (spins < spin_before_yield) {
            mailbox_cpu_relax();
            ++spins;
        } else {
            std::this_thread::yield();
        }
    }
};

static_assert(alignof(ZeroCopyMoeMailboxSlot) == kMailboxCacheLineBytes,
              "ZeroCopyMoeMailboxSlot must be 64-byte cacheline aligned");
static_assert(sizeof(ZeroCopyMoeMailboxSlot) % kMailboxCacheLineBytes == 0,
              "ZeroCopyMoeMailboxSlot size must be a multiple of 64 bytes");

inline void merge_shared_and_routed_deterministic(
    const float* shared_out,
    const float* const* gpu_hot_expert_outs,
    const float* gpu_hot_weights,
    std::size_t n_hot_experts,
    const float* cpu_cold_out,
    float* merged_out,
    std::size_t n_embd = kQwen4HiddenDim) noexcept {
    if (!merged_out || n_embd == 0) return;
    for (std::size_t d = 0; d < n_embd; ++d) {
        float acc = shared_out ? shared_out[d] : 0.0f;
        if (gpu_hot_expert_outs) {
            for (std::size_t h = 0; h < n_hot_experts; ++h) {
                if (const float* hot_vec = gpu_hot_expert_outs[h]) {
                    const float w = gpu_hot_weights ? gpu_hot_weights[h] : 1.0f;
                    acc = acc + (hot_vec[d] * w);
                }
            }
        }
        if (cpu_cold_out) acc = acc + cpu_cold_out[d];
        merged_out[d] = acc;
    }
}

inline void merge_shared_and_routed_deterministic(
    const float* shared_out,
    const float* gpu_hot_sum,
    const float* cpu_cold_out,
    float* merged_out,
    std::size_t n_embd = kQwen4HiddenDim) noexcept {
    strata::common::deterministic_reduce_layer_outputs(
        shared_out, gpu_hot_sum, cpu_cold_out, merged_out, n_embd);
}

struct OverlapLatencyConfig {
    uint32_t num_layers = kQwen4NumLayers;
    double wddm_sync_overhead_us = 35.0;
    double mailbox_doorbell_overhead_us = 1.5;
    double gpu_shared_expert_us = 45.0;
    double gpu_hot_experts_us = 65.0;
    double cpu_cold_experts_us = 55.0;
    double deterministic_merge_us = 2.0;
};

struct OverlapLatencyEstimate {
    uint32_t num_layers = 0;
    double wddm_per_layer_us = 0.0;
    double mailbox_overlap_per_layer_us = 0.0;
    double wddm_total_ms = 0.0;
    double mailbox_overlap_total_ms = 0.0;
    double wddm_sync_only_saved_ms = 0.0;
    double overlap_hidden_cpu_us_per_layer = 0.0;
    double residual_cpu_wait_us_per_layer = 0.0;
    double saved_per_layer_us = 0.0;
    double saved_total_ms = 0.0;
    double speedup_ratio = 1.0;
};

inline OverlapLatencyEstimate estimate_dual_stream_overlap_latency(
    const OverlapLatencyConfig& cfg = OverlapLatencyConfig{}) noexcept {
    OverlapLatencyEstimate out{};
    out.num_layers = cfg.num_layers;

    auto nonneg_finite = [](double v) noexcept -> double {
        return (std::isfinite(v) && v > 0.0) ? v : 0.0;
    };
    const double wddm_us = nonneg_finite(cfg.wddm_sync_overhead_us);
    const double doorbell_us = nonneg_finite(cfg.mailbox_doorbell_overhead_us);
    const double gpu_compute_us = nonneg_finite(cfg.gpu_shared_expert_us) + nonneg_finite(cfg.gpu_hot_experts_us);
    const double cpu_cold_us = nonneg_finite(cfg.cpu_cold_experts_us);
    const double merge_us = nonneg_finite(cfg.deterministic_merge_us);
    const double cpu_mailbox_path_us = cpu_cold_us + 2.0 * doorbell_us;

    out.wddm_per_layer_us = gpu_compute_us + wddm_us + cpu_cold_us + merge_us;
    out.mailbox_overlap_per_layer_us = (std::max)(gpu_compute_us, cpu_mailbox_path_us) + merge_us;
    out.overlap_hidden_cpu_us_per_layer = (std::min)(gpu_compute_us, cpu_cold_us);
    out.residual_cpu_wait_us_per_layer = (std::max)(0.0, cpu_mailbox_path_us - gpu_compute_us);
    out.saved_per_layer_us = out.wddm_per_layer_us - out.mailbox_overlap_per_layer_us;

    const double layers_d = static_cast<double>(cfg.num_layers);
    out.wddm_total_ms = (out.wddm_per_layer_us * layers_d) / 1000.0;
    out.mailbox_overlap_total_ms = (out.mailbox_overlap_per_layer_us * layers_d) / 1000.0;
    out.wddm_sync_only_saved_ms = ((wddm_us - 2.0 * doorbell_us) * layers_d) / 1000.0;
    out.saved_total_ms = out.wddm_total_ms - out.mailbox_overlap_total_ms;
    out.speedup_ratio = (out.mailbox_overlap_per_layer_us > 0.0)
                            ? (out.wddm_per_layer_us / out.mailbox_overlap_per_layer_us)
                            : 1.0;
    return out;
}

}  // namespace strata::core

#endif  // STRATA_CORE_ZERO_COPY_MOE_MAILBOX_HPP
