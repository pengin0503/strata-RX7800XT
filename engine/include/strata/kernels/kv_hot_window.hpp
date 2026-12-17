// A soft residency preference, never a filter on QSA selection or a new KV representation.
#pragma once

#include <charconv>
#include <cstring>

namespace strata::kernels {

struct KvHotConfig {
    int recent = 0;
    int sink = 0;
    bool enabled() const { return recent > 0; }
};

// Parse once at map creation. An absent, invalid or zero recent window restores ordinary CLOCK.
// Explicit sink=0 allows recent-only experiments; "8192" without a sink reserves the first 16 cells.
inline KvHotConfig kv_hot_config(const char* recent, const char* sink) {
    auto parse = [](const char* s, int fallback) {
        if (!s) return fallback;
        const char* end = s + std::strlen(s);
        int value = 0;
        const auto result = std::from_chars(s, end, value);
        return result.ec == std::errc{} && result.ptr == end && s[0] != '-' ? value : -1;
    };
    const KvHotConfig cfg{parse(recent, 0), parse(sink, 16)};
    return cfg.enabled() && cfg.sink >= 0 ? cfg : KvHotConfig{};
}

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRATA_KV_HD __host__ __device__
#else
#define STRATA_KV_HD
#endif

// CLOCK lanes and the hand advance by at most one workgroup (1024).
// Caller proves 0 <= hand < slots, offset <= slots, slots <= INT32_MAX/2.
STRATA_KV_HD inline constexpr int kv_clock_advance(int hand, int offset, int slots) {
    const int next = hand + offset;
    return next < slots ? next : next - slots;
}

struct KvHotWindow {
    int sink_end = 0;
    int recent_begin = 0;
    int live_end = 0;

    // Two CLOCK passes suffice for every unselected cold slot (clear ref, then evict). Release
    // all protection for the third. Offset is per lane, not per CTA: n_slots needn't divide RT.
    STRATA_KV_HD bool protect(int block, int offset, int n_slots) const {
        return offset < 2 * n_slots && block >= 0 && block < live_end &&
               (block < sink_end || block >= recent_begin);
    }
};

STRATA_KV_HD inline KvHotWindow kv_hot_window(KvHotConfig cfg, int live, int page) {
    if (live <= 0 || cfg.recent <= 0 || page <= 0) return {};
    const int begin = live > cfg.recent ? live - cfg.recent : 0;
    // Round outwards: retain the entire page even if only one live cell belongs to a hot span.
    return {cfg.sink > 0 ? 1 + (cfg.sink - 1) / page : 0, begin / page, 1 + (live - 1) / page};
}

#undef STRATA_KV_HD
}  // namespace strata::kernels
