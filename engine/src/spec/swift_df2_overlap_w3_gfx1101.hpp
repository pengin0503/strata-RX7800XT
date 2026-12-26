// SPDX-FileCopyrightText: 2026 pengin0503 and the strata-RX7800XT contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
//
// Track 3 (Session 11 Part 17 — Swift & Glimmer ONLY, RX 7800 XT / gfx1101):
//   - STRATA_SWIFT_DF2_OVERLAP_W3=0|1 (default 0, opt-in)
//   - WaitFlagBackoffPolicy & wait_flag_backoff_w3_kernel:
//       Single-lane poll with bounded exponential __builtin_amdgcn_s_sleep
//       backoff (1 -> 2 -> 4 -> 8 units) preventing L2/PCIe bus saturation
//       while waiting on PLE / commit host-written completion flags.
//   - Df2ScreenTop16FusedPlan & df2_rescore_topk16_fused_w32:
//       Single-pass Wave32 register Top-16 selector directly consuming
//       K in {64, 128, 256} rescored logits with exact deterministic
//       tie-breaking (smaller token ID wins) and token-ID deduplication.
//
// Locked constraints:
//   - Zero raw v_dot4_i32_i8 inline ASM
//   - Zero static float* s_scratch
//   - Zero hipMalloc during HIP-Graph capture
//   - SCR = 0 B, LDS = 0 B, dynamic alloc = 0 B
//   - STRATA_KV_FP8=0, STRATA_HC_Q8=0
#pragma once

#include "../kernels/hip/rdna3_gfx1101_common.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>

#if defined(__HIPCC__) || defined(__CUDACC__)
#include <hip/hip_runtime.h>
#endif

namespace strata::spec {

/// Opt-in environment gate: STRATA_SWIFT_DF2_OVERLAP_W3=0|1 (default 0 / false).
inline bool swift_df2_overlap_w3_enabled() noexcept {
    static const bool cached = strata::rdna3::env_enabled("STRATA_SWIFT_DF2_OVERLAP_W3", false);
    return cached;
}

/// Bounded exponential backoff policy for single-lane host-flag polling.
/// Schedule (in s_sleep units): 1 -> 2 -> 4 -> 8 -> 8 -> ...
struct WaitFlagBackoffPolicy {
    static constexpr uint32_t kMinSleepUnits = 1u;
    static constexpr uint32_t kMaxSleepUnits = 8u;
    static constexpr uint32_t kMaxShift = 3u;  // 1u << 3u == 8u
    static constexpr int kScratchBytes = 0;
    static constexpr int kLdsBytes = 0;
    static constexpr int kDynamicAllocBytes = 0;

    static constexpr uint32_t clamp_max(uint32_t max_units) noexcept {
        if (max_units < kMinSleepUnits) return kMinSleepUnits;
        if (max_units > kMaxSleepUnits) return kMaxSleepUnits;
        return max_units;
    }

    /// Returns the s_sleep unit count for zero-based poll iteration `iter`:
    ///   iter=0 -> 1, iter=1 -> 2, iter=2 -> 4, iter>=3 -> 8 (clamped to max_units).
    static constexpr uint32_t sleep_units_for_iter(
        uint32_t iter, uint32_t max_units = kMaxSleepUnits) noexcept {
        const uint32_t cap = clamp_max(max_units);
        const uint32_t shift = (iter < kMaxShift) ? iter : kMaxShift;
        const uint32_t units = 1u << shift;
        return (units < cap) ? units : cap;
    }

    /// Monotonic step transition for bounded exponential backoff.
    static constexpr uint32_t next_sleep_units(
        uint32_t current, uint32_t max_units = kMaxSleepUnits) noexcept {
        const uint32_t cap = clamp_max(max_units);
        if (current < kMinSleepUnits) return kMinSleepUnits;
        if (current >= cap) return cap;
        const uint32_t doubled = current << 1u;
        return (doubled < cap) ? doubled : cap;
    }

    static constexpr bool is_valid_sleep_units(uint32_t units) noexcept {
        return units >= kMinSleepUnits && units <= kMaxSleepUnits;
    }
};

#if defined(__HIPCC__) || defined(__CUDACC__)

__device__ __forceinline__ void w3_sleep_units(uint32_t units) {
#if defined(__HIP_PLATFORM_AMD__)
    // Hardware s_sleep operand must be an immediate in [0, 127] on gfx1101.
    // Bounded explicitly to {1, 2, 4, 8} units to prevent bus saturation while
    // keeping wake-up latency tight.
    switch (units) {
        case 1u: __builtin_amdgcn_s_sleep(1); break;
        case 2u: __builtin_amdgcn_s_sleep(2); break;
        case 4u: __builtin_amdgcn_s_sleep(4); break;
        default: __builtin_amdgcn_s_sleep(8); break;
    }
#else
    (void)units;
#endif
}

/// Single-lane flag poll kernel with bounded exponential backoff (SCR = 0 B).
/// Replaces tight spinning in wait_flag_ge_kernel when STRATA_SWIFT_DF2_OVERLAP_W3=1.
static __global__ void __launch_bounds__(1)
wait_flag_backoff_w3_kernel(const volatile uint32_t* flag,
                            uint32_t value,
                            uint32_t max_sleep_units = WaitFlagBackoffPolicy::kMaxSleepUnits) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    const uint32_t cap = WaitFlagBackoffPolicy::clamp_max(max_sleep_units);
    uint32_t sleep_units = WaitFlagBackoffPolicy::kMinSleepUnits;
#if defined(__HIPCC__) && defined(_WIN32)
    constexpr unsigned long long kWddmTdrEscapeNs = 1'200'000'000ull;
    const unsigned long long t0 = wall_clock64() * 10ull;
    uint32_t iter = 0u;
    while (*flag < value) {
        w3_sleep_units(sleep_units);
        sleep_units = WaitFlagBackoffPolicy::next_sleep_units(sleep_units, cap);
        if ((++iter & 255u) == 0u && (wall_clock64() * 10ull - t0) > kWddmTdrEscapeNs) {
            break;
        }
    }
#else
    uint32_t iter = 0u;
    constexpr uint32_t kLinuxMaxPollIters = 1u << 24;
#if defined(__HIP_PLATFORM_AMD__)
    while (static_cast<int32_t>(__hip_atomic_load(
               const_cast<uint32_t*>(flag), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - value) < 0) {
#else
    while (static_cast<int32_t>(__atomic_load_n(
               const_cast<const uint32_t*>(flag), __ATOMIC_ACQUIRE) - value) < 0) {
#endif
        w3_sleep_units(sleep_units);
        sleep_units = WaitFlagBackoffPolicy::next_sleep_units(sleep_units, cap);
        if (++iter >= kLinuxMaxPollIters) {
            break;
        }
    }
#endif
    __threadfence_system();
}

#endif  // defined(__HIPCC__) || defined(__CUDACC__)

/// Plan metadata for single-pass Wave32 register Top-16 selection over
/// DFlash2 2-bit screened rescored candidates (K in {64, 128, 256}, M_slots in 1..15).
struct Df2ScreenTop16FusedPlan {
    static constexpr int kOutK = 16;
    static constexpr int kWaveSize = 32;
    static constexpr int kMaxK = 256;
    static constexpr int kMaxItemsPerLane = kMaxK / kWaveSize;  // 8
    static constexpr int kMaxSlots = 15;
    static constexpr int kScratchBytes = 0;
    static constexpr int kLdsBytes = 0;
    static constexpr int kDynamicAllocBytes = 0;

    int top_k = 256;
    int m_slots = 1;
    bool enabled = false;

    static constexpr bool is_supported_k(int k) noexcept {
        return k == 64 || k == 128 || k == 256;
    }

    static constexpr bool is_supported_slots(int slots) noexcept {
        return slots >= 1 && slots <= kMaxSlots;
    }

    static constexpr Df2ScreenTop16FusedPlan make(int top_k, int m_slots, bool enabled) noexcept {
        Df2ScreenTop16FusedPlan plan{};
        plan.top_k = top_k;
        plan.m_slots = m_slots;
        plan.enabled = enabled && is_supported_k(top_k) && is_supported_slots(m_slots);
        return plan;
    }

    constexpr bool valid() const noexcept {
        return is_supported_k(top_k) && is_supported_slots(m_slots);
    }

    constexpr int items_per_lane() const noexcept {
        return top_k / kWaveSize;
    }

    constexpr int grid_x() const noexcept {
        return m_slots;
    }

    constexpr int block_x() const noexcept {
        return kWaveSize;
    }
};

namespace detail {

/// Exact deterministic comparator matching head_rescore_topk16_kernel:
/// higher logit wins; ties break deterministically by smaller token ID.
inline constexpr bool top16_better(float av, int32_t ai, float bv, int32_t bi) noexcept {
    return (av > bv) || (av == bv && ai < bi);
}

inline bool top16_is_valid(float s, int32_t id) noexcept {
    return (id >= 0) && !std::isnan(s) && !std::isinf(s);
}

}  // namespace detail

#if defined(__HIPCC__) || defined(__CUDACC__)

__device__ __forceinline__ void w32_topk16_shfl_step(float& bv, int32_t& bi, int offset) {
#if defined(__HIP_PLATFORM_AMD__)
    const float ov = __shfl_xor(bv, offset, 32);
    const int32_t oi = __shfl_xor(bi, offset, 32);
#else
    const float ov = __shfl_xor_sync(0xffffffffu, bv, offset, 32);
    const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, offset, 32);
#endif
    if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
    }
}

/// Single-pass Wave32 register Top-16 selector directly consuming K in {64, 128, 256}
/// rescored logits per slot (0 B LDS, 0 B flat scratch, 0 B dynamic alloc).
/// Exact deterministic tie-breaking by smaller token ID + token-ID deduplication.
template <int NItems>
__global__ void __launch_bounds__(32, 1)
df2_rescore_topk16_fused_w32_kernel(const float* __restrict__ top_scores,
                                    const int32_t* __restrict__ top_ids,
                                    float* __restrict__ out_val,
                                    int32_t* __restrict__ out_tok,
                                    int top_k) {
    constexpr int kOutK = Df2ScreenTop16FusedPlan::kOutK;
    constexpr int kWave = Df2ScreenTop16FusedPlan::kWaveSize;
    constexpr int32_t kInvalidId = 0x7fffffff;

    const int slot = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    const size_t in_base = static_cast<size_t>(slot) * static_cast<size_t>(top_k);
    const size_t out_base = static_cast<size_t>(slot) * static_cast<size_t>(kOutK);

    float reg_v[NItems];
    int32_t reg_i[NItems];

    #pragma unroll
    for (int j = 0; j < NItems; ++j) {
        const int idx = lane + j * kWave;
        const float s = top_scores[in_base + static_cast<size_t>(idx)];
        const int32_t id = top_ids[in_base + static_cast<size_t>(idx)];
        const bool ok = (id >= 0) && !isnan(s) && !isinf(s);
        reg_v[j] = ok ? s : -INFINITY;
        reg_i[j] = ok ? id : kInvalidId;
    }

    for (int k = 0; k < kOutK; ++k) {
        float bv = -INFINITY;
        int32_t bi = kInvalidId;
        #pragma unroll
        for (int j = 0; j < NItems; ++j) {
            if (reg_i[j] != kInvalidId) {
                if (reg_v[j] > bv || (reg_v[j] == bv && reg_i[j] < bi)) {
                    bv = reg_v[j];
                    bi = reg_i[j];
                }
            }
        }

        w32_topk16_shfl_step(bv, bi, 16);
        w32_topk16_shfl_step(bv, bi, 8);
        w32_topk16_shfl_step(bv, bi, 4);
        w32_topk16_shfl_step(bv, bi, 2);
        w32_topk16_shfl_step(bv, bi, 1);

        if (lane == 0) {
            out_val[out_base + static_cast<size_t>(k)] = bv;
            out_tok[out_base + static_cast<size_t>(k)] = (bi != kInvalidId) ? bi : 0;
        }

#if defined(__HIP_PLATFORM_AMD__)
        const int32_t picked = __shfl(bi, 0, 32);
#else
        const int32_t picked = __shfl_sync(0xffffffffu, bi, 0, 32);
#endif
        if (picked != kInvalidId) {
            #pragma unroll
            for (int j = 0; j < NItems; ++j) {
                if (reg_i[j] == picked) {
                    reg_i[j] = kInvalidId;
                    reg_v[j] = -INFINITY;
                }
            }
        }
    }
}

#endif  // defined(__HIPCC__) || defined(__CUDACC__)

/// Host-executable exact mirror of `df2_rescore_topk16_fused_w32_kernel`
/// using identical Wave32 lane partitioning, register layout (<= 8 items/lane),
/// xor-butterfly reduction (16 -> 8 -> 4 -> 2 -> 1), deterministic tie-breaking
/// (smaller token ID wins), and token-ID deduplication.
/// Returns false if arguments violate Df2ScreenTop16FusedPlan constraints.
inline bool df2_rescore_topk16_fused_w32(const float* top_scores,
                                         const int32_t* top_ids,
                                         float* out_val,
                                         int32_t* out_tok,
                                         int top_k,
                                         int m_slots) noexcept {
    if (!top_scores || !top_ids || !out_val || !out_tok) return false;
    if (!Df2ScreenTop16FusedPlan::is_supported_k(top_k)) return false;
    if (!Df2ScreenTop16FusedPlan::is_supported_slots(m_slots)) return false;

    constexpr int kOutK = Df2ScreenTop16FusedPlan::kOutK;
    constexpr int kWave = Df2ScreenTop16FusedPlan::kWaveSize;
    constexpr int kMaxItems = Df2ScreenTop16FusedPlan::kMaxItemsPerLane;
    constexpr int32_t kInvalidId = 0x7fffffff;
    constexpr float kNegInf = -std::numeric_limits<float>::infinity();

    const int n_items = top_k / kWave;

    for (int slot = 0; slot < m_slots; ++slot) {
        const size_t in_base = static_cast<size_t>(slot) * static_cast<size_t>(top_k);
        const size_t out_base = static_cast<size_t>(slot) * static_cast<size_t>(kOutK);

        float reg_v[kWave][kMaxItems];
        int32_t reg_i[kWave][kMaxItems];

        for (int lane = 0; lane < kWave; ++lane) {
            for (int j = 0; j < kMaxItems; ++j) {
                if (j < n_items) {
                    const int idx = lane + j * kWave;
                    const float s = top_scores[in_base + static_cast<size_t>(idx)];
                    const int32_t id = top_ids[in_base + static_cast<size_t>(idx)];
                    const bool ok = detail::top16_is_valid(s, id);
                    reg_v[lane][j] = ok ? s : kNegInf;
                    reg_i[lane][j] = ok ? id : kInvalidId;
                } else {
                    reg_v[lane][j] = kNegInf;
                    reg_i[lane][j] = kInvalidId;
                }
            }
        }

        for (int k = 0; k < kOutK; ++k) {
            float bv[kWave];
            int32_t bi[kWave];

            for (int lane = 0; lane < kWave; ++lane) {
                float best_v = kNegInf;
                int32_t best_i = kInvalidId;
                for (int j = 0; j < kMaxItems; ++j) {
                    if (reg_i[lane][j] != kInvalidId &&
                        detail::top16_better(reg_v[lane][j], reg_i[lane][j], best_v, best_i)) {
                        best_v = reg_v[lane][j];
                        best_i = reg_i[lane][j];
                    }
                }
                bv[lane] = best_v;
                bi[lane] = best_i;
            }

            // Butterfly xor reduction matching w32_topk16_shfl_step.
            for (int offset = 16; offset >= 1; offset >>= 1) {
                float next_v[kWave];
                int32_t next_i[kWave];
                for (int lane = 0; lane < kWave; ++lane) {
                    const int peer = lane ^ offset;
                    if (detail::top16_better(bv[peer], bi[peer], bv[lane], bi[lane])) {
                        next_v[lane] = bv[peer];
                        next_i[lane] = bi[peer];
                    } else {
                        next_v[lane] = bv[lane];
                        next_i[lane] = bi[lane];
                    }
                }
                for (int lane = 0; lane < kWave; ++lane) {
                    bv[lane] = next_v[lane];
                    bi[lane] = next_i[lane];
                }
            }

            const float win_v = bv[0];
            const int32_t win_i = bi[0];
            out_val[out_base + static_cast<size_t>(k)] = win_v;
            out_tok[out_base + static_cast<size_t>(k)] = (win_i != kInvalidId) ? win_i : 0;

            if (win_i != kInvalidId) {
                for (int lane = 0; lane < kWave; ++lane) {
                    for (int j = 0; j < kMaxItems; ++j) {
                        if (reg_i[lane][j] == win_i) {
                            reg_i[lane][j] = kInvalidId;
                            reg_v[lane][j] = kNegInf;
                        }
                    }
                }
            }
        }
    }

    return true;
}

#if defined(__HIPCC__)
inline bool launch_wait_flag_backoff_w3(const uint32_t* flag,
                                        uint32_t value,
                                        void* stream,
                                        uint32_t max_sleep_units = WaitFlagBackoffPolicy::kMaxSleepUnits) {
    if (!flag || !stream) return false;
    auto cs = static_cast<hipStream_t>(stream);
    wait_flag_backoff_w3_kernel<<<1, 1, 0, cs>>>(flag, value, max_sleep_units);
    return hipGetLastError() == hipSuccess;
}

inline bool launch_df2_rescore_topk16_fused_w32(const float* top_scores,
                                                const int32_t* top_ids,
                                                float* out_val,
                                                int32_t* out_tok,
                                                int top_k,
                                                int m_slots,
                                                void* stream) {
    if (!top_scores || !top_ids || !out_val || !out_tok || !stream) return false;
    const auto plan = Df2ScreenTop16FusedPlan::make(top_k, m_slots, true);
    if (!plan.valid()) return false;
    auto cs = static_cast<hipStream_t>(stream);
    const unsigned gx = static_cast<unsigned>(plan.grid_x());
    const unsigned bx = static_cast<unsigned>(plan.block_x());
    if (plan.items_per_lane() == 2) {
        df2_rescore_topk16_fused_w32_kernel<2><<<gx, bx, 0, cs>>>(top_scores, top_ids, out_val, out_tok, plan.top_k);
    } else if (plan.items_per_lane() == 4) {
        df2_rescore_topk16_fused_w32_kernel<4><<<gx, bx, 0, cs>>>(top_scores, top_ids, out_val, out_tok, plan.top_k);
    } else {
        df2_rescore_topk16_fused_w32_kernel<8><<<gx, bx, 0, cs>>>(top_scores, top_ids, out_val, out_tok, plan.top_k);
    }
    return hipGetLastError() == hipSuccess;
}
#endif

}  // namespace strata::spec
