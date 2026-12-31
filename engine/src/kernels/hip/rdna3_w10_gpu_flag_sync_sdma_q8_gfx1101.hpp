// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// engine/src/kernels/hip/rdna3_w10_gpu_flag_sync_sdma_q8_gfx1101.hpp
//
// Track 6 (Wave 10 / Session 11 Part 24):
// Port from jaseyou/tela-rocm commit 953d5189:
//   Pure-GPU Atomic Flag Synchronization + `sdma_q8_overlap` Async Ring Descriptor.
//
// Design:
//   - Eliminates host-CPU polling bubbles between compute and SDMA Q8 transfers
//     using `buffer_gl0_inv` + bounded `s_sleep` GPU-side release/acquire flags.
//   - HIP-Graph capture-safe: fixed pre-allocated 64-byte cacheline-isolated
//     monotonic epoch flag ring (kMaxSlots = 16, 0 B dynamic allocation during
//     capture, host_poll_syncs = 0, SCR = 0 B, extra LDS = 0 B).
//   - Default-ON env switch: STRATA_W10_GPU_FLAG_SYNC_SDMA_Q8
//     (default 1, "0" disables).
//   - Device inline ASM strictly guarded with:
//       #if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
//     with exact C++20 host fallback.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include "rdna3_gfx1101_common.hpp"

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define STRATA_W10_GFS_HD __host__ __device__ __forceinline__
#define STRATA_W10_GFS_D  __device__ __forceinline__
#else
#define STRATA_W10_GFS_HD inline
#define STRATA_W10_GFS_D  inline
#endif

namespace strata::kernels::w10_gpu_flag_sync_sdma_q8 {

// ============================================================================
// Architecture & Resource Budget Constants (RX 7800 XT / gfx1101 / Wave32)
// ============================================================================
inline constexpr int kWaveSize = 32;
inline constexpr int kGfx1101Cus = 60;
inline constexpr std::size_t kCachelineBytes = 64u;
inline constexpr std::size_t kMaxSlots = 16u;
inline constexpr std::size_t kExtraLdsBytes = 0u;
inline constexpr std::size_t kScratchBytes = 0u;
inline constexpr std::size_t kCaptureAllocBytes = 0u;
inline constexpr uint32_t kHostPollSyncs = 0u;
inline constexpr uint32_t kAsyncQueues = 2u;       // compute + SDMA Q8
inline constexpr uint32_t kDoubleBufferDepth = 2u; // ping/pong staging slots

// Bounded exponential s_sleep backoff schedule: 1 -> 2 -> 4 -> 8 (capped at 8).
inline constexpr uint32_t kInitialBackoffTicks = 1u;
inline constexpr uint32_t kMaxBackoffTicks = 8u;
inline constexpr uint32_t kDefaultMaxWaitSpins = 1024u;

// ============================================================================
// Default-ON Runtime Kill Switch: STRATA_W10_GPU_FLAG_SYNC_SDMA_Q8
//   - Unset / empty / anything other than "0" -> enabled (default = 1 / ON).
//   - "0" -> disabled (falls back to serial host-synchronized path).
// ============================================================================
inline bool env_enabled() noexcept {
    return strata::rdna3::env_enabled("STRATA_W10_GPU_FLAG_SYNC_SDMA_Q8", true);
}

// ============================================================================
// Device-Guarded gfx1101 Primitives (`buffer_gl0_inv`, `s_sleep`)
//   Strictly guarded with #if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__).
// ============================================================================
STRATA_W10_GFS_HD void gfx1101_buffer_gl0_inv_w10() noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    strata::rdna3::gl0_inv();
#else
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
#endif
}

STRATA_W10_GFS_HD void gfx1101_s_sleep_w10(uint32_t ticks) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__gfx1101__)
    // RDNA3 `s_sleep` requires a literal immediate operand.
    if (ticks <= 1u) {
        strata::rdna3::sleep_wave();
    } else if (ticks <= 2u) {
        asm volatile("s_sleep 2" ::: "memory");
    } else if (ticks <= 4u) {
        asm volatile("s_sleep 4" ::: "memory");
    } else {
        asm volatile("s_sleep 8" ::: "memory");
    }
#else
    (void)ticks;
#endif
}

STRATA_W10_GFS_HD constexpr uint32_t next_backoff_ticks_w10(uint32_t cur) noexcept {
    if (cur < kInitialBackoffTicks) return kInitialBackoffTicks;
    if (cur >= kMaxBackoffTicks) return kMaxBackoffTicks;
    const uint32_t doubled = cur << 1u;
    return (doubled > kMaxBackoffTicks) ? kMaxBackoffTicks : doubled;
}

// ============================================================================
// 64-Byte Cacheline-Isolated Monotonic Epoch Flag Slot
// ============================================================================
struct alignas(kCachelineBytes) CachelineFlagSlot {
    uint64_t epoch = 0u;
    uint8_t pad[kCachelineBytes - sizeof(uint64_t)] = {};
};

static_assert(sizeof(CachelineFlagSlot) == kCachelineBytes,
              "CachelineFlagSlot must be exactly 64 bytes");
static_assert(alignof(CachelineFlagSlot) == kCachelineBytes,
              "CachelineFlagSlot must be 64-byte aligned");

// ============================================================================
// GpuAtomicFlagRing:
//   Fixed pre-allocated 64-byte cacheline-isolated monotonic epoch flag array.
//   - kMaxSlots = 16 (total footprint = 16 * 64 = 1024 B, inline/fixed storage)
//   - 0 B dynamic allocation during HIP-Graph capture
//   - host_poll_syncs = 0
// ============================================================================
struct alignas(kCachelineBytes) GpuAtomicFlagRing {
    std::array<CachelineFlagSlot, kMaxSlots> slots{};
    uint32_t host_poll_syncs = kHostPollSyncs;
    std::size_t capture_alloc_bytes = kCaptureAllocBytes;

    STRATA_W10_GFS_HD void reset() noexcept {
        for (std::size_t i = 0u; i < kMaxSlots; ++i) {
            __atomic_store_n(&slots[i].epoch, uint64_t{0u}, __ATOMIC_RELAXED);
        }
        host_poll_syncs = kHostPollSyncs;
        capture_alloc_bytes = kCaptureAllocBytes;
    }

    STRATA_W10_GFS_HD static constexpr std::size_t slot_index(uint32_t idx) noexcept {
        return static_cast<std::size_t>(idx) & (kMaxSlots - 1u);
    }

    STRATA_W10_GFS_HD uint64_t* slot_ptr(uint32_t idx) noexcept {
        return &slots[slot_index(idx)].epoch;
    }

    STRATA_W10_GFS_HD const uint64_t* slot_ptr(uint32_t idx) const noexcept {
        return &slots[slot_index(idx)].epoch;
    }

    STRATA_W10_GFS_HD uint64_t load_epoch_relaxed(uint32_t idx) const noexcept {
        return __atomic_load_n(&slots[slot_index(idx)].epoch, __ATOMIC_RELAXED);
    }

    STRATA_W10_GFS_HD static constexpr std::size_t total_flag_bytes() noexcept {
        return kMaxSlots * kCachelineBytes;
    }

    STRATA_W10_GFS_HD static constexpr bool is_capture_safe() noexcept {
        return (kCaptureAllocBytes == 0u) && (kScratchBytes == 0u) &&
               (kExtraLdsBytes == 0u) && (kHostPollSyncs == 0u);
    }
};

static_assert((kMaxSlots & (kMaxSlots - 1u)) == 0u,
              "kMaxSlots must be a power of two for branchless mask indexing");

// ============================================================================
// Pure-GPU Release/Acquire Epoch Flag Protocol
// ============================================================================
struct FlagWaitResult {
    bool acquired = false;
    uint64_t observed_epoch = 0u;
    uint32_t iterations = 0u;
    uint32_t sleep_ticks_total = 0u;
    uint32_t final_backoff_ticks = 0u;
    uint32_t gl0_inv_count = 0u;
    uint32_t host_poll_syncs = kHostPollSyncs;
};

// Signals completion of producer work up to `target_epoch` with release semantics.
// Preserves monotonicity: only advances if `target_epoch` > current epoch.
STRATA_W10_GFS_HD bool gpu_flag_signal_release_w10(
    GpuAtomicFlagRing& ring,
    uint32_t slot,
    uint64_t target_epoch,
    bool enabled) noexcept {
    if (!enabled) {
        return false;
    }
    uint64_t* ptr = ring.slot_ptr(slot);
    uint64_t cur = __atomic_load_n(ptr, __ATOMIC_RELAXED);
    // A separate compare and store could regress a slot when two
    // producers race. A successful release CAS publishes the epoch and
    // all earlier writes; the failed CAS refreshes cur without advancing.
    while (target_epoch > cur) {
        if (__atomic_compare_exchange_n(ptr, &cur, target_epoch, false,
                                        __ATOMIC_RELEASE, __ATOMIC_RELAXED)) return true;
    }
    return false;
}

inline bool gpu_flag_signal_release_w10(
    GpuAtomicFlagRing& ring,
    uint32_t slot,
    uint64_t target_epoch) noexcept {
    return gpu_flag_signal_release_w10(ring, slot, target_epoch, env_enabled());
}

// Waits on `slot` until its epoch reaches at least `expected_epoch` using
// `buffer_gl0_inv` L0 invalidation and bounded `s_sleep` backoff (1 -> 2 -> 4 -> 8).
// Returns FlagWaitResult with host_poll_syncs == 0 on the GPU-flag path.
STRATA_W10_GFS_HD FlagWaitResult gpu_flag_wait_acquire_w10(
    const GpuAtomicFlagRing& ring,
    uint32_t slot,
    uint64_t expected_epoch,
    uint32_t max_spins = kDefaultMaxWaitSpins,
    bool enabled = true) noexcept {
    FlagWaitResult res{};
    if (!enabled) {
        res.host_poll_syncs = 1u;
        return res;
    }
    const uint64_t* ptr = ring.slot_ptr(slot);
    uint32_t backoff = kInitialBackoffTicks;
    for (uint32_t spin = 0u; spin < max_spins; ++spin) {
        gfx1101_buffer_gl0_inv_w10();
        ++res.gl0_inv_count;
        const uint64_t obs = __atomic_load_n(ptr, __ATOMIC_ACQUIRE);
        res.observed_epoch = obs;
        res.iterations = spin + 1u;
        if (obs >= expected_epoch) {
            res.acquired = true;
            res.final_backoff_ticks = backoff;
            res.host_poll_syncs = kHostPollSyncs;
            return res;
        }
        gfx1101_s_sleep_w10(backoff);
        res.sleep_ticks_total += backoff;
        res.final_backoff_ticks = backoff;
        backoff = next_backoff_ticks_w10(backoff);
    }
    return res;
}

// A monotonic completion fence may accept >= expected_epoch, but a
// reusable ping/pong payload belongs to one exact generation. Never read
// or acknowledge it using a later epoch as if it were the requested one.
STRATA_W10_GFS_HD FlagWaitResult gpu_flag_wait_exact_w10(
    const GpuAtomicFlagRing& ring, uint32_t slot, uint64_t expected_epoch,
    uint32_t max_spins = kDefaultMaxWaitSpins, bool enabled = true) noexcept {
    auto r = gpu_flag_wait_acquire_w10(ring, slot, expected_epoch, max_spins, enabled);
    r.acquired = r.acquired && expected_epoch != 0u && r.observed_epoch == expected_epoch;
    return r;
}

// ============================================================================
// SdmaQ8OverlapPlan:
//   Models a 2-queue compute + SDMA Q8 double-buffered async overlap schedule.
//   Computes exact overlap-hidden transfer time, host bubble elimination, and
//   verifies SCR = 0 B / capture_alloc_bytes = 0 B / host_poll_syncs = 0.
// ============================================================================
struct SdmaQ8OverlapMetrics {
    uint32_t num_chunks = 0u;
    uint32_t num_queues = kAsyncQueues;
    uint32_t double_buffer_depth = kDoubleBufferDepth;
    bool overlap_enabled = true;

    double compute_total_us = 0.0;
    double sdma_q8_total_us = 0.0;
    double serial_total_us = 0.0;
    double overlap_total_us = 0.0;
    double hidden_transfer_us = 0.0;
    double host_bubble_saved_us = 0.0;
    double total_saved_us = 0.0;
    double hidden_transfer_ratio = 0.0;
    double speedup_vs_serial = 1.0;

    uint32_t host_poll_syncs = kHostPollSyncs;
    std::size_t scratch_bytes = kScratchBytes;
    std::size_t extra_lds_bytes = kExtraLdsBytes;
    std::size_t capture_alloc_bytes = kCaptureAllocBytes;
};

struct SdmaQ8OverlapPlan {
    uint32_t num_chunks = 0u;
    double compute_us_per_chunk = 0.0;
    double sdma_q8_us_per_chunk = 0.0;
    double host_poll_bubble_us = 0.0;
    bool overlap_enabled = true;

    STRATA_W10_GFS_HD static constexpr uint32_t ring_slot_for_chunk(
        uint32_t chunk_idx) noexcept {
        return static_cast<uint32_t>(GpuAtomicFlagRing::slot_index(chunk_idx));
    }

    STRATA_W10_GFS_HD static constexpr uint32_t buffer_idx_for_chunk(
        uint32_t chunk_idx) noexcept {
        return chunk_idx & (kDoubleBufferDepth - 1u);
    }

    STRATA_W10_GFS_HD SdmaQ8OverlapMetrics evaluate() const noexcept {
        SdmaQ8OverlapMetrics m{};
        m.num_chunks = num_chunks;
        m.num_queues = overlap_enabled ? kAsyncQueues : 1u;
        m.double_buffer_depth = overlap_enabled ? kDoubleBufferDepth : 1u;
        m.overlap_enabled = overlap_enabled;
        m.scratch_bytes = kScratchBytes;
        m.extra_lds_bytes = kExtraLdsBytes;
        m.capture_alloc_bytes = kCaptureAllocBytes;

        if (num_chunks == 0u) {
            m.host_poll_syncs = 0u;
            return m;
        }

        const double n = static_cast<double>(num_chunks);
        const double c = (compute_us_per_chunk > 0.0) ? compute_us_per_chunk : 0.0;
        const double s = (sdma_q8_us_per_chunk > 0.0) ? sdma_q8_us_per_chunk : 0.0;
        const double b = (host_poll_bubble_us > 0.0) ? host_poll_bubble_us : 0.0;

        m.compute_total_us = n * c;
        m.sdma_q8_total_us = n * s;
        m.serial_total_us = n * (c + s + b);

        if (!overlap_enabled) {
            m.overlap_total_us = m.serial_total_us;
            m.hidden_transfer_us = 0.0;
            m.host_bubble_saved_us = 0.0;
            m.total_saved_us = 0.0;
            m.hidden_transfer_ratio = 0.0;
            m.speedup_vs_serial = 1.0;
            m.host_poll_syncs = num_chunks;
            return m;
        }

        // 2-queue double-buffered pipeline:
        //   prologue: chunk 0 SDMA Q8 transfer (s)
        //   steady state: (n - 1) overlapped stages of max(c, s)
        //   epilogue: last chunk compute (c)
        const double stage_us = (c >= s) ? c : s;
        const double hidden_per_stage_us = (c <= s) ? c : s;
        m.overlap_total_us = s + static_cast<double>(num_chunks - 1u) * stage_us + c;
        m.hidden_transfer_us =
            static_cast<double>(num_chunks - 1u) * hidden_per_stage_us;
        m.host_bubble_saved_us = n * b;
        m.total_saved_us = m.serial_total_us - m.overlap_total_us;
        m.hidden_transfer_ratio =
            (m.sdma_q8_total_us > 0.0)
                ? (m.hidden_transfer_us / m.sdma_q8_total_us)
                : 0.0;
        m.speedup_vs_serial =
            (m.overlap_total_us > 0.0)
                ? (m.serial_total_us / m.overlap_total_us)
                : 1.0;
        m.host_poll_syncs = kHostPollSyncs;
        return m;
    }

    static SdmaQ8OverlapPlan make(uint32_t chunks,
                                  double compute_us,
                                  double sdma_q8_us,
                                  double host_bubble_us,
                                  bool enabled) noexcept {
        SdmaQ8OverlapPlan p{};
        p.num_chunks = chunks;
        p.compute_us_per_chunk = compute_us;
        p.sdma_q8_us_per_chunk = sdma_q8_us;
        p.host_poll_bubble_us = host_bubble_us;
        p.overlap_enabled = enabled;
        return p;
    }

    static SdmaQ8OverlapPlan make(uint32_t chunks,
                                  double compute_us,
                                  double sdma_q8_us,
                                  double host_bubble_us) noexcept {
        return make(chunks, compute_us, sdma_q8_us, host_bubble_us, env_enabled());
    }
};

}  // namespace strata::kernels::w10_gpu_flag_sync_sdma_q8
