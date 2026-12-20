// include/strata/core/device_hits_plan.hpp - partial-VRAM on-device hit planning and tail-skip weight renormalization.
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// In hybrid VRAM+RAM decode with --pcie-frac 0 (zero PCIe expert staging), every GPU-computed expert of a verify window
// comes from the on-device VRAM cache (`res_layer[e] >= 0`), while the CPU worker pool computes the missed experts
// (`res_layer[e] < 0`) into mapped `m_ymiss_`.  Building the VRAM hit plan on the device (`resident_hits_plan`, matching
// `expert_pool_dispatch_multi`'s exact layout when `fetches == 0`) eliminates the per-layer host-spin barriers on
// `m_flagA_` and `m_flagB_`, the mapped `m_plan_` copy, and the three empty PCIe staging kernel launches (`fetch_blobs`,
// `rebase_ptrs`, `grouped`), letting GPU VRAM hits overlap 100% with CPU RAM misses while keeping bitwise-identical
// expert assignments to `--pcie-frac 0`.
//
// Also provides the reference contract for `STRATA_ROUTE_TAIL_RENORM=1`, which renormalizes each token's remaining
// routing weights to preserve its router weight sum when `STRATA_ROUTE_TAIL_SKIP > 0` drops low-rank missed experts.
#pragma once

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace strata::core {

inline bool parse_nonzero_env_int(const char* env) {
    if (env == nullptr || *env == '\0') return false;
    char* end = nullptr;
    errno = 0;
    const long v = std::strtol(env, &end, 10);
    return errno == 0 && end != env && *end == '\0' && v != 0;
}

inline bool device_hits_env_on(const char* env) {
    return parse_nonzero_env_int(env);
}

inline bool route_tail_renorm_env_on(const char* env) {
    return parse_nonzero_env_int(env);
}

/// Host reference of `kernels::resident_hits_plan` (and `expert_pool_dispatch_multi` when `fetches == 0`):
/// groups distinct resident experts (`0 <= e < n_expert && res_layer[e] >= 0`) in first-occurrence routing order,
/// emits their ascending entry indices into `dst[0..hit_entries)` and token indices into `tok[0..hit_entries)`,
/// writes `counts = {hit_groups, hit_entries, 0}`, `start[hit_groups] = hit_entries`, and `start2[0] = hit_entries`.
inline void build_device_hits_plan(const int32_t* ids, int n_entries, int k, const int32_t* res_layer, int n_expert,
                                   uintptr_t cache_base, const unsigned long long* slot_off, long long blob,
                                   int32_t* plan, long long capx) {
    if (plan == nullptr || capx < 0 || n_entries < 0 || k <= 0 || n_expert < 0) return;
    if (n_entries > 0 && (ids == nullptr || res_layer == nullptr)) return;
    int32_t* counts = plan;
    int32_t* start = plan + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    int32_t* ptr_bytes = plan + ptr_off;
    int32_t* start2 = plan + ptr_off + 4 * capx;

    int groups = 0;
    int entries = 0;
    for (int i = 0; i < n_entries; ++i) {
        const int32_t e = ids[i];
        if (e < 0 || e >= n_expert) continue;
        const int32_t slot = res_layer[e];
        if (slot < 0) continue;
        bool seen = false;
        for (int j = 0; j < i; ++j) {
            if (ids[j] == e) {
                seen = true;
                break;
            }
        }
        if (seen) continue;
        if (groups >= capx) break;
        const unsigned long long offset = (slot_off != nullptr)
            ? slot_off[slot]
            : (blob >= 0 ? (unsigned long long) slot * (unsigned long long) blob : 0ull);
        const unsigned long long addr = (unsigned long long) cache_base + offset;
        std::memcpy(ptr_bytes + (long long) groups * 2, &addr, sizeof(addr));
        start[groups] = entries;
        for (int m = i; m < n_entries; ++m) {
            if (ids[m] == e) {
                if (entries >= capx) break;
                dst[entries] = m;
                tok[entries] = m / k;
                ++entries;
            }
        }
        ++groups;
    }
    start[groups] = entries;
    start2[0] = entries;
    counts[0] = groups;
    counts[1] = entries;
    counts[2] = 0;
}

/// Host reference of `kernels::route_tail_renorm`: for a window of `n_tok` rows (`k` routed experts per row), any
/// non-resident expert (`0 <= e < n_expert && res_layer[e] < 0`) that EVERY token in the window routes only at
/// rank `>= tail_rank` has its routing weight zeroed, and each token's remaining weights are rescaled so their sum
/// equals the token's original router weight sum.
inline void renormalize_tail_skipped_weights(const int32_t* ids, float* weights, const int32_t* res_layer,
                                             int n_tok, int k, int n_expert, int tail_rank) {
    if (tail_rank <= 0 || n_tok <= 0 || k <= 0 || !ids || !weights || !res_layer) return;
    const size_t n = static_cast<size_t>(n_tok) * static_cast<size_t>(k);
    auto is_skipped = [&](size_t idx) -> bool {
        const int32_t e = ids[idx];
        if (e < 0 || e >= n_expert || res_layer[e] >= 0) return false;
        int min_r = k;
        for (size_t j = 0; j < n; ++j) {
            if (ids[j] == e) min_r = std::min(min_r, static_cast<int>(j % static_cast<size_t>(k)));
        }
        return min_r >= tail_rank;
    };
    uint8_t stack_mask[32];
    std::vector<uint8_t> heap_mask;
    uint8_t* skipped_mask = stack_mask;
    if (k > 32) {
        heap_mask.resize(static_cast<size_t>(k), 0u);
        skipped_mask = heap_mask.data();
    }
    for (int t = 0; t < n_tok; ++t) {
        const size_t row = static_cast<size_t>(t) * static_cast<size_t>(k);
        double orig_sum = 0.0;
        double kept_sum = 0.0;
        bool any_skipped = false;
        for (int r = 0; r < k; ++r) {
            const float w = weights[row + static_cast<size_t>(r)];
            orig_sum += static_cast<double>(w);
            const bool sk = is_skipped(row + static_cast<size_t>(r));
            skipped_mask[r] = sk ? 1u : 0u;
            if (sk) {
                any_skipped = true;
            } else {
                kept_sum += static_cast<double>(w);
            }
        }
        if (!any_skipped) continue;
        const bool can_scale = std::isfinite(orig_sum) && std::isfinite(kept_sum) && kept_sum > 0.0;
        const double scale = can_scale ? (orig_sum / kept_sum) : 1.0;
        for (int r = 0; r < k; ++r) {
            const size_t idx = row + static_cast<size_t>(r);
            if (skipped_mask[r]) {
                weights[idx] = 0.0f;
            } else if (can_scale && std::isfinite(scale)) {
                weights[idx] = static_cast<float>(static_cast<double>(weights[idx]) * scale);
            }
        }
    }
}

}  // namespace strata::core
