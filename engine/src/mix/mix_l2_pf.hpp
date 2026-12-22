#pragma once

// Wave 18 (Muse #12 L2_PF): Opt-in next-layer dense-weight L2 / Infinity Cache prefetch
// planner for strata-mix. Populates strata::kernels::L2PrefetchSet per layer up to a
// configurable MiB cap (STRATA_L2_PF_MIB, default 4 MiB/layer) so read-only prefetch
// warms the RX 7800 XT 64 MiB Infinity Cache without thrashing active working sets.

#include "strata/kernels/verify_kernels.hpp"
#include "strata/platform/host_helpers.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace strata {
namespace mix {

struct MixL2PfConfig {
    static constexpr uint64_t kMaxMallCapBytes = 52ull << 20;  // RX 7800 XT <= 52 MiB MALL invariant
    int mode = 0;          // STRATA_MIX_L2_PF: 0=OFF (default), 1=strided, 2=coalesced 128B
    uint64_t cap_bytes = 4ull << 20;  // STRATA_L2_PF_MIB (default 4 MiB/layer, clamped <= 52 MiB)

    static MixL2PfConfig from_env() {
        MixL2PfConfig c;
        // Wave s11p68: delegate to strata::platform::parse_env_int (eliminates unsafe atoi/atol).
        c.mode = strata::platform::parse_env_int("STRATA_MIX_L2_PF", 0);
        const int mib = strata::platform::parse_env_int("STRATA_L2_PF_MIB", 0);
        if (mib > 0) {
            const uint64_t clamped_mib = std::min<uint64_t>(static_cast<uint64_t>(mib), 52ull);
            c.cap_bytes = clamped_mib << 20;
        }
        return c;
    }

    bool enabled() const noexcept { return mode > 0; }
};

struct MixL2PfRange {
    const void* ptr = nullptr;
    uint64_t bytes = 0;
};

// Populate an L2PrefetchSet from an ordered list of dense weight ranges, respecting cap_bytes.
inline strata::kernels::L2PrefetchSet build_mix_l2_prefetch_set(
    const MixL2PfRange* ranges,
    int count,
    uint64_t cap_bytes) {
    strata::kernels::L2PrefetchSet out{};
    if (!ranges || count <= 0) return out;
    const uint64_t eff_cap = (cap_bytes > 0)
        ? std::min(cap_bytes, MixL2PfConfig::kMaxMallCapBytes)
        : MixL2PfConfig::kMaxMallCapBytes;
    uint64_t kept = 0;
    for (int i = 0; i < count; ++i) {
        if (!ranges[i].ptr || ranges[i].bytes < 16) continue;
        if (kept >= eff_cap) break;
        uint64_t b = ranges[i].bytes;
        if (b > eff_cap - kept) {
            b = eff_cap - kept;
        }
        if (b < 16) break;
        out.add(ranges[i].ptr, b);
        kept += b;
    }
    return out;
}

}  // namespace mix
}  // namespace strata
