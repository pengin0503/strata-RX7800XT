// Copyright (c) 2026 Strata contributors
// SPDX-License-Identifier: MIT
//
// engine/src/kernels/hip/gfx1101_bucketed_wmma_prefill.cuh
//
// Track 3 port of upstream Niko1221/Strata 0.2.36:
//   - Commit 25e8ab62c12e20efdb6362ab5cb7b2ba54a91278:
//       Bucketed Wave32 WMMA prefill dispatcher (engine/src/nemochonk/ncx/ncx_expert_grouped_hip.inc)
//   - Commit ab713866af7a2bbdc56b9a0d013acdfd663c89a7:
//       Per-layer traffic-density expert slot weighting kLayerSlotWeights[28]
//       (engine/src/nemochonk/ncx/ncx_main.cu)
//
// Target: AMD Radeon RX 7800 XT (gfx1101, 16 GB VRAM, 60 CUs, Wave32, 16x16x16 WMMA).
// Invariants:
//   - LDS <= 32 KiB per workgroup across all prefill token buckets.
//   - SCR = 0 B (zero intermediate global VRAM scratch allocation).
//   - Exact slot conservation: sum(out_slots) == min(total_slots, num_layers * max_experts_per_layer).
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define STRATA_GFX1101_BKT_HD __host__ __device__ __forceinline__
#else
#define STRATA_GFX1101_BKT_HD inline
#endif

namespace strata::hip_gfx1101 {

// ============================================================================
// 1. gfx1101 (RX 7800 XT) Hardware Constants
// ============================================================================

#ifndef STRATA_HIP_GFX1101_KWAVESIZE_DEFINED
#define STRATA_HIP_GFX1101_KWAVESIZE_DEFINED
inline constexpr uint32_t kWaveSize = 32u;
#endif
inline constexpr uint32_t kWmmaM = 16u;
inline constexpr uint32_t kWmmaN = 16u;
inline constexpr uint32_t kWmmaK = 16u;
inline constexpr uint32_t kMaxLdsBytes = 32u * 1024u;  // 32 KiB ceiling (2 blocks/CU on 64 KiB LDS/CU)
inline constexpr uint32_t kScratchBytes = 0u;          // SCR = 0 B
inline constexpr uint32_t kNumPrefillBuckets = 5u;
inline constexpr uint32_t kMaxDensityLayers = 256u;

// ============================================================================
// 2. Bucketed Wave32 WMMA Prefill Dispatcher
// ============================================================================

/// RDNA3 Wave32 WMMA token-count buckets (all multiples of 16 for 16x16x16 WMMA).
/// Matches upstream bucketed dispatch extended to 5 tight buckets so padding waste
/// B - m is strictly < 32 tokens for every 1 <= m <= 128.
enum class PrefillTokenBucket : uint32_t {
    M_16  = 16u,
    M_32  = 32u,
    M_64  = 64u,
    M_96  = 96u,
    M_128 = 128u,
};

struct BucketTileSpec {
    PrefillTokenBucket bucket;
    uint32_t bucket_m;       ///< Padded M tile (multiple of 16)
    uint32_t wave_tiles_m;   ///< bucket_m / 16 WMMA tiles along M
    uint32_t tile_n;         ///< Output rows per block (N tile)
    uint32_t tile_k;         ///< Reduction depth per LDS stage (K tile)
    uint32_t lds_bytes;      ///< Static LDS footprint per block (<= 32 KiB)
    uint32_t scratch_bytes;  ///< Intermediate global VRAM scratch (0 B)
};

/// Selects the optimal RDNA3 Wave32 WMMA bucket for an expert token count `m`.
/// For `m == 0`, returns M_16 as the minimum valid WMMA tile.
/// For `m > 128`, returns M_128 (callers chunk into M_128 tiles and route the tail).
STRATA_GFX1101_BKT_HD constexpr PrefillTokenBucket select_prefill_token_bucket(uint32_t m) noexcept {
    if (m <= 16u) return PrefillTokenBucket::M_16;
    if (m <= 32u) return PrefillTokenBucket::M_32;
    if (m <= 64u) return PrefillTokenBucket::M_64;
    if (m <= 96u) return PrefillTokenBucket::M_96;
    return PrefillTokenBucket::M_128;
}

/// Converts a bucket enum to its integer token capacity (16, 32, 64, 96, or 128).
STRATA_GFX1101_BKT_HD constexpr uint32_t bucket_capacity(PrefillTokenBucket b) noexcept {
    return static_cast<uint32_t>(b);
}

/// Converts a bucket enum to its 0..4 index.
STRATA_GFX1101_BKT_HD constexpr uint32_t bucket_index(PrefillTokenBucket b) noexcept {
    switch (b) {
        case PrefillTokenBucket::M_16:  return 0u;
        case PrefillTokenBucket::M_32:  return 1u;
        case PrefillTokenBucket::M_64:  return 2u;
        case PrefillTokenBucket::M_96:  return 3u;
        case PrefillTokenBucket::M_128: return 4u;
    }
    return 4u;
}

/// Returns the static LDS footprint (in bytes) for a single-stage double-buffered
/// FP16/BF16 A[bucket_m, K] + B[N, K] WMMA tile, guaranteed <= 32 KiB.
///
/// Using tile_k = 32, tile_n = 128 (single-buffered A + B in 2 B elements):
///   LDS(A) = bucket_m * 32 * 2 B  (1 KiB .. 8 KiB)
///   LDS(B) = 128 * 32 * 2 B       (8 KiB)
///   Total double-buffered A/B = 2 * (bucket_m + 128) * 32 * 2 B <= 32 KiB!
///   At M_128: 2 * (128 + 128) * 32 * 2 = 32,768 B == 32 KiB exact.
STRATA_GFX1101_BKT_HD constexpr BucketTileSpec get_bucket_tile_spec(PrefillTokenBucket b) noexcept {
    const uint32_t bm = static_cast<uint32_t>(b);
    constexpr uint32_t kTileN = 128u;
    constexpr uint32_t kTileK = 32u;
    constexpr uint32_t kElemBytes = 2u;
    constexpr uint32_t kStages = 2u;
    const uint32_t lds = kStages * (bm + kTileN) * kTileK * kElemBytes;
    return BucketTileSpec{
        b,
        bm,
        bm / kWmmaM,
        kTileN,
        kTileK,
        lds,
        kScratchBytes,
    };
}

static_assert(get_bucket_tile_spec(PrefillTokenBucket::M_16).lds_bytes <= kMaxLdsBytes, "M_16 LDS > 32 KiB");
static_assert(get_bucket_tile_spec(PrefillTokenBucket::M_32).lds_bytes <= kMaxLdsBytes, "M_32 LDS > 32 KiB");
static_assert(get_bucket_tile_spec(PrefillTokenBucket::M_64).lds_bytes <= kMaxLdsBytes, "M_64 LDS > 32 KiB");
static_assert(get_bucket_tile_spec(PrefillTokenBucket::M_96).lds_bytes <= kMaxLdsBytes, "M_96 LDS > 32 KiB");
static_assert(get_bucket_tile_spec(PrefillTokenBucket::M_128).lds_bytes <= kMaxLdsBytes, "M_128 LDS > 32 KiB");
static_assert(get_bucket_tile_spec(PrefillTokenBucket::M_128).scratch_bytes == 0u, "SCR must be 0 B");

/// Decomposes an arbitrary expert token count `m` into full M_128 tiles plus one
/// tight tail bucket (for `rem = m % 128`, if `rem > 0`).
/// `out_counts` must point to an array of `kNumPrefillBuckets` (5) uint32_t elements.
STRATA_GFX1101_BKT_HD void decompose_expert_tokens_to_buckets(
    uint32_t m,
    uint32_t* out_counts) noexcept {
    if (out_counts == nullptr) return;
    for (uint32_t i = 0u; i < kNumPrefillBuckets; ++i) {
        out_counts[i] = 0u;
    }
    if (m == 0u) return;

    const uint32_t full_128 = m / 128u;
    const uint32_t rem = m % 128u;
    out_counts[bucket_index(PrefillTokenBucket::M_128)] = full_128;
    if (rem > 0u) {
        out_counts[bucket_index(select_prefill_token_bucket(rem))] += 1u;
    }
}

/// Computes padded token waste for a single expert with `m` tokens (`1 <= m <= 128`).
/// For `m > 128`, computes total waste across full M_128 tiles + tight tail bucket.
STRATA_GFX1101_BKT_HD constexpr uint32_t bucket_padding_waste(uint32_t m) noexcept {
    if (m == 0u) return 0u;
    const uint32_t rem = m % 128u;
    if (rem == 0u) return 0u;
    return bucket_capacity(select_prefill_token_bucket(rem)) - rem;
}

// ============================================================================
// 3. Strata 0.2.36 Traffic-Density Layer Slot Weighting & Seeding
// ============================================================================

/// Exact per-layer non-uniform slot priority weights ported from
/// Niko1221/Strata commit ab713866af7a2bbdc56b9a0d013acdfd663c89a7
/// (`engine/src/nemochonk/ncx/ncx_main.cu`).
/// Early MoE layers (0..5) receive 1.28x..1.40x priority during hot-pool seeding.
inline constexpr float kLayerSlotWeights[28] = {
    1.40f, 1.38f, 1.35f, 1.32f, 1.30f, 1.28f,
    1.15f, 1.12f, 1.10f, 1.08f, 1.05f, 1.03f,
    1.00f, 1.00f, 1.00f, 1.00f, 0.98f, 0.98f,
    0.96f, 0.96f, 0.94f, 0.94f, 0.92f, 0.92f,
    0.90f, 0.90f, 0.88f, 0.88f
};

/// Returns the Strata 0.2.36 priority weight for `moe_layer` (clamped at layer 27).
inline float layer_slot_weight(uint32_t moe_layer, bool enabled = true) noexcept {
    if (!enabled) return 1.0f;
    return kLayerSlotWeights[moe_layer < 28u ? moe_layer : 27u];
}

/// Allocates VRAM expert slots across `num_layers` proportionally to `layer_weights`
/// using iterative water-filling with largest-remainder (Hamilton) rounding.
///
/// Guarantees:
///   1. Per-layer cap clamping: `out_slots[i] <= max_experts_per_layer` for all `i`.
///   2. Exact sum conservation:
///        `sum(out_slots[0..num_layers-1]) == min(total_slots, num_layers * max_experts_per_layer)`.
///   3. Zero heap allocation for `num_layers <= kMaxDensityLayers` (256).
///
/// Returns the exact total number of slots assigned (equals target).
inline uint32_t allocate_layer_vram_slots_by_density(
    uint32_t total_slots,
    const float* layer_weights,
    uint32_t num_layers,
    uint32_t max_experts_per_layer,
    uint32_t* out_slots) noexcept {
    if (out_slots == nullptr || num_layers == 0u) return 0u;

    for (uint32_t i = 0u; i < num_layers; ++i) {
        out_slots[i] = 0u;
    }

    const uint64_t capacity64 = static_cast<uint64_t>(num_layers) *
                                static_cast<uint64_t>(max_experts_per_layer);
    const uint32_t target = (static_cast<uint64_t>(total_slots) < capacity64)
                                ? total_slots
                                : static_cast<uint32_t>(capacity64);
    if (target == 0u || max_experts_per_layer == 0u) return 0u;

    // Support up to kMaxDensityLayers stack-allocated without heap allocation.
    double eff_w[kMaxDensityLayers]{};
    double frac_rem[kMaxDensityLayers]{};
    bool capped[kMaxDensityLayers]{};

    if (num_layers > kMaxDensityLayers) {
        // Deterministic clamped fallback for unusually large layer counts.
        uint32_t rem = target;
        for (uint32_t i = 0u; i < num_layers && rem > 0u; ++i) {
            const uint32_t take = (rem < max_experts_per_layer) ? rem : max_experts_per_layer;
            out_slots[i] = take;
            rem -= take;
        }
        return target - rem;
    }

    // Sanitize input weights (non-finite or negative -> 0.0; all-zero or null -> uniform).
    double total_w = 0.0;
    for (uint32_t i = 0u; i < num_layers; ++i) {
        float raw = (layer_weights != nullptr) ? layer_weights[i] : 1.0f;
        const double w = (std::isfinite(raw) && raw > 0.0f) ? static_cast<double>(raw) : 0.0;
        eff_w[i] = w;
        total_w += w;
    }
    if (total_w <= 0.0) {
        for (uint32_t i = 0u; i < num_layers; ++i) {
            eff_w[i] = 1.0;
        }
    }

    uint32_t remaining = target;

    // Phase 1: Iterative water-filling.
    // Assign floor(remaining * w_i / active_w_sum) clamped to remaining room per layer.
    // Whenever at least one layer saturates its cap, lock it and redistribute excess.
    while (remaining > 0u) {
        double active_w = 0.0;
        uint32_t active_cnt = 0u;
        for (uint32_t i = 0u; i < num_layers; ++i) {
            if (!capped[i]) {
                active_w += eff_w[i];
                ++active_cnt;
            }
        }
        if (active_cnt == 0u) break;

        bool newly_capped = false;
        uint32_t allocated_this_round = 0u;
        uint32_t pending[kMaxDensityLayers]{};

        for (uint32_t i = 0u; i < num_layers; ++i) {
            if (capped[i]) continue;
            const double share = (active_w > 0.0)
                                     ? (static_cast<double>(remaining) * eff_w[i] / active_w)
                                     : (static_cast<double>(remaining) / static_cast<double>(active_cnt));
            const uint32_t room = max_experts_per_layer - out_slots[i];
            if (share >= static_cast<double>(room)) {
                pending[i] = room;
                frac_rem[i] = 0.0;
                newly_capped = true;
            } else {
                const uint32_t fl = static_cast<uint32_t>(std::floor(share));
                pending[i] = fl;
                frac_rem[i] = share - static_cast<double>(fl);
            }
            allocated_this_round += pending[i];
        }

        if (newly_capped) {
            for (uint32_t i = 0u; i < num_layers; ++i) {
                if (!capped[i] && pending[i] == (max_experts_per_layer - out_slots[i])) {
                    out_slots[i] += pending[i];
                    remaining -= pending[i];
                    capped[i] = true;
                }
            }
            continue;
        }

        for (uint32_t i = 0u; i < num_layers; ++i) {
            if (!capped[i]) {
                out_slots[i] += pending[i];
            }
        }
        remaining -= allocated_this_round;
        break;
    }

    // Phase 2: Largest-remainder (Hamilton) assignment for leftover fractional slots.
    while (remaining > 0u) {
        uint32_t best = num_layers;
        double best_rem = -1.0;
        double best_w = -1.0;
        for (uint32_t i = 0u; i < num_layers; ++i) {
            if (capped[i]) continue;
            if (out_slots[i] >= max_experts_per_layer) {
                capped[i] = true;
                continue;
            }
            const bool better =
                (best == num_layers) ||
                (frac_rem[i] > best_rem + 1e-12) ||
                (std::fabs(frac_rem[i] - best_rem) <= 1e-12 && eff_w[i] > best_w + 1e-12);
            if (better) {
                best = i;
                best_rem = frac_rem[i];
                best_w = eff_w[i];
            }
        }
        if (best == num_layers) break;
        out_slots[best] += 1u;
        frac_rem[best] = -1.0;
        if (out_slots[best] >= max_experts_per_layer) {
            capped[best] = true;
        }
        --remaining;
    }

    return target - remaining;
}

// ============================================================================
// 4. HIP Device Bucketed Work-Item Builder (Port of k_group_pairs_bucket_hip)
// ============================================================================

#if defined(__HIPCC__)

/// On-device work-item builder for 5-bucket Wave32 WMMA grouped prefill (<= 512 experts).
/// Routes each expert's token count into full M_128 chunks plus one tight tail bucket
/// from {M_16, M_32, M_64, M_96, M_128}. Zero host sync, zero global scratch beyond
/// caller-provided output arrays. Static LDS = 3 * 512 * 4 B = 6 KiB (<< 32 KiB).
static __global__ void __launch_bounds__(1024) k_group_pairs_bucket_gfx1101(
    const int* __restrict__ ids,
    const int* __restrict__ pl,
    int np,
    int* __restrict__ order,
    int* __restrict__ wl_e,
    int* __restrict__ wl_s,
    int* __restrict__ wl_c,
    int stride,
    int* __restrict__ ng5) {
    __shared__ __align__(16) int cnt[512];
    __shared__ __align__(16) int start[512];
    __shared__ __align__(16) int fill[512];
    const int tid = static_cast<int>(threadIdx.x);
    for (int e = tid; e < 512; e += static_cast<int>(blockDim.x)) {
        cnt[e] = 0;
        fill[e] = 0;
    }
    __syncthreads();
    for (int i = tid; i < np; i += static_cast<int>(blockDim.x)) {
        const int e = ids[pl ? pl[i] : i];
        if (e >= 0 && e < 512) {
            atomicAdd(&cnt[e], 1);
        }
    }
    __syncthreads();
    if (tid == 0) {
        int s = 0;
        int n[5] = {0, 0, 0, 0, 0};
        for (int e = 0; e < 512; ++e) {
            const int c = cnt[e];
            start[e] = s;
            int off = s;
            int rem = c;
            while (rem >= 128) {
                const int idx = 4 * stride + n[4]++;
                wl_e[idx] = e;
                wl_s[idx] = off;
                wl_c[idx] = 128;
                off += 128;
                rem -= 128;
            }
            if (rem > 0) {
                const uint32_t bi = bucket_index(select_prefill_token_bucket(static_cast<uint32_t>(rem)));
                const int idx = static_cast<int>(bi) * stride + n[bi]++;
                wl_e[idx] = e;
                wl_s[idx] = off;
                wl_c[idx] = rem;
            }
            s += c;
        }
        for (uint32_t b = 0u; b < kNumPrefillBuckets; ++b) {
            ng5[b] = n[b];
        }
    }
    __syncthreads();
    for (int i = tid; i < np; i += static_cast<int>(blockDim.x)) {
        const int p = pl ? pl[i] : i;
        const int e = ids[p];
        if (e >= 0 && e < 512) {
            order[start[e] + atomicAdd(&fill[e], 1)] = p;
        }
    }
}

#endif  // defined(__HIPCC__)

}  // namespace strata::hip_gfx1101
