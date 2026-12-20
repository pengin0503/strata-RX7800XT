// include/strata/core/kv_host_dma.hpp - how the prompt path's K/V append reaches the host copy under KV streaming.
//
// With --kv-resident the authoritative K/V of a streamed QSA layer lives in pinned, device-mapped RAM; the prompt
// path's append also writes every new cell into the one-layer staging pool in VRAM. The new cells reach the host copy
// either (a) from the append kernel itself, one store per value over the link, or (b) by one DMA per array from the
// staging pool after the append (kv_unstage_to_host), on the same stream, so every later reader is ordered after it
// exactly as it was after the kernel. Same bytes for every cell a reader can see.
//
// (a) costs about 50 us per prompt token on an RTX 5090 (the stores run at about 0.24 GB/s, a fifth to a third of
// the prompt time at 8K-128K); (b) moves the same bytes at the link's DMA rate. CUDA takes (b) by default; HIP keeps
// (a) unless asked (it was added there as an opt-in for the gfx1201 prompt stalls). STRATA_KV_HOST_DMA=1 / 0 forces it
// on / off. (b) needs the staging pool, which every streamed layer of the prompt path has (one layer's whole context,
// allocated before any prompt is read): where there is no pool the append writes the host copy itself, as before.
#pragma once

namespace strata::core {

/// The switch: `env` is STRATA_KV_HOST_DMA (null when unset). "1..." on, "0..." off, anything else the backend's
/// default (`backend_default`: true for CUDA, false for HIP).
inline bool kv_host_dma_on(const char* env, bool backend_default) {
    if (env != nullptr && env[0] == '1') return true;
    if (env != nullptr && env[0] == '0') return false;
    return backend_default;
}

/// Whether one append of the prompt path goes by DMA: the switch, a streamed (staged) layer, and its staging pool.
inline bool kv_host_dma_use(bool on, bool staged, bool stage_present) { return on && staged && stage_present; }

}  // namespace strata::core

#include <cmath>
#include <cstdlib>
#include <cctype>
#include <cerrno>
#include <cstdlib>
#include <cstring>

namespace strata::core {

/// Dynamic runtime read of STRATA_KV_HOST_DMA (never static-const cached, never presence-only).
inline bool kv_host_dma_env_enabled(bool backend_default) noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return backend_default;
#else
    return kv_host_dma_on(std::getenv("STRATA_KV_HOST_DMA"), backend_default);
#endif
}

/// Dynamic runtime toggle for attention-score-driven KV hot/cold demotion via DMA.
/// Reads STRATA_KV_DYNAMIC_DEMOTION on every call (never static-const cached, fail-closed on FP8/HC_Q8).
inline bool kv_host_dma_dynamic_demotion_enabled() noexcept {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return false;
#else
    auto env_true = [](const char* name) noexcept -> bool {
        const char* raw = std::getenv(name);
        if (!raw) return false;
        while (*raw != '\0' && std::isspace(static_cast<unsigned char>(*raw))) ++raw;
        if (*raw == '\0') return false;
        const char* end_s = raw + std::strlen(raw);
        while (end_s > raw && std::isspace(static_cast<unsigned char>(end_s[-1]))) --end_s;
        const size_t len = static_cast<size_t>(end_s - raw);
        auto eq_ci = [&](const char* lit) noexcept -> bool {
            const size_t n = std::strlen(lit);
            if (len != n) return false;
            for (size_t i = 0; i < n; ++i) {
                if (std::tolower(static_cast<unsigned char>(raw[i])) != lit[i]) return false;
            }
            return true;
        };
        if (eq_ci("1") || eq_ci("true") || eq_ci("on") || eq_ci("yes")) return true;
        errno = 0;
        char* ep = nullptr;
        const long v = std::strtol(raw, &ep, 10);
        return errno == 0 && ep == end_s && v != 0;
    };
    if (env_true("STRATA_KV_FP8") || env_true("STRATA_HC_Q8") || env_true("STRATA_ALLOW_SSD_KV_SPILL")) {
        return false;
    }
    return env_true("STRATA_KV_DYNAMIC_DEMOTION");
#endif
}

/// Unified CUDA (sm_86) / HIP (gfx1101) gate deciding whether a KV page is eligible for
/// async DMA demotion to host RAM (0-SSD): never demotes pinned sink/needle/local-window pages.
inline bool kv_host_dma_should_demote_page(bool dynamic_demotion_on,
                                           bool is_pinned_sink_or_needle,
                                           float attn_score_ema,
                                           float demote_threshold,
                                           bool stage_present) noexcept {
    if (!dynamic_demotion_on || is_pinned_sink_or_needle || !stage_present) return false;
    if (!std::isfinite(attn_score_ema) || !std::isfinite(demote_threshold)) return false;
    return attn_score_ema < demote_threshold;
}

}  // namespace strata::core
