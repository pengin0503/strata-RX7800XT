// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
#pragma once

#include <cstdint>

namespace strata::prefill {

struct W16CacheAddDecision {
    int64_t effective_reserve_bytes = 0;  // max(0, device reserve, W16-specific reserve)
    bool allow_add = false;               // true only when adding leaves strictly more than effective_reserve_bytes
};

/// X30 (upstream #10833): while STRATA_PF_W16_CACHE_MIB is active and a new FP16 weight copy would be added,
/// keep the larger of the target GPU's effective reserve and the W16-specific reserve.  When adding the copy
/// would leave the card at or below that floor, skip the addition and continue with the existing sliced
/// dequantization path.  Does not enable W16 itself or change any precision.
inline W16CacheAddDecision w16_cache_add_decision(bool cache_enabled, int64_t free_bytes,
                                                  int64_t weight_bytes, int64_t device_reserve_bytes,
                                                  int64_t w16_reserve_bytes) {
    const int64_t dev = device_reserve_bytes > 0 ? device_reserve_bytes : 0;
    const int64_t own = w16_reserve_bytes > 0 ? w16_reserve_bytes : 0;
    const int64_t floor = dev > own ? dev : own;
    W16CacheAddDecision out{floor, false};
    if (!cache_enabled || free_bytes <= 0 || weight_bytes <= 0) return out;
    if (free_bytes <= weight_bytes) return out;
    out.allow_add = (free_bytes - weight_bytes) > floor;
    return out;
}

} // namespace strata::prefill
