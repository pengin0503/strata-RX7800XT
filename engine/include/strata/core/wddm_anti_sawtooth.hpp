// include/strata/core/wddm_anti_sawtooth.hpp - Opt-in WDDM Anti-Sawtooth VRAM accounting
// (PolyStrata #518/#527/#528, STRATA_WDDM_ANTI_SAWTOOTH=1, default OFF, Delta-KLD=0).
//
// Pure header-only rules + thread-safe WddmDxgiReclaimTracker (no OS/GPU headers required).
#pragma once

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <mutex>

namespace strata::core {

/// Single-margin VRAM reserve (MiB) inside DXGI local.Budget when STRATA_WDDM_ANTI_SAWTOOTH=1.
/// Replaces the stacked 1280 MiB + 2560 MiB WDDM floors (recovering ~1.75 GiB on 16 GiB RX 7800 XT)
/// because DXGI local.Budget already excludes desktop and external-process VRAM.
inline constexpr int kWddmAntiSawtoothDefaultReserveMib = 768;
inline constexpr int kWddmAntiSawtoothMinReserveMib     = 256;
inline constexpr int kWddmAntiSawtoothMaxReserveMib     = 4096;

/// Strictly opt-in gate (default OFF). Pass an explicit env string in unit tests, or nullptr for process env.
inline bool wddm_anti_sawtooth_enabled(const char* env_override = nullptr) noexcept {
    if (env_override != nullptr) {
        return env_override[0] == '1' && env_override[1] == '\0';
    }
    const char* v = std::getenv("STRATA_WDDM_ANTI_SAWTOOTH");
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

/// Single-margin reserve (MiB) for `--expert-cache auto` under STRATA_WDDM_ANTI_SAWTOOTH=1.
/// Respects explicit `--vram-reserve-mib` (`reserve_given == true`) and never lowers a larger
/// pre-existing reserve (e.g., `--vision` 2100 MiB).
inline int wddm_anti_sawtooth_reserve_mib(bool reserve_given, int cur_reserve_mib,
                                          const char* reserve_env = nullptr) noexcept {
    if (reserve_given) return cur_reserve_mib;
    const char* raw = reserve_env != nullptr ? reserve_env : std::getenv("STRATA_WDDM_ANTI_SAWTOOTH_RESERVE_MIB");
    int target = kWddmAntiSawtoothDefaultReserveMib;
    if (raw != nullptr && raw[0] != '\0' && static_cast<unsigned char>(raw[0]) > 0x20u) {
        char* end = nullptr;
        errno = 0;
        const long v = std::strtol(raw, &end, 10);
        if (errno == 0 && end != raw && *end == '\0') {
            target = (int) (std::max<long>)(kWddmAntiSawtoothMinReserveMib,
                                            (std::min<long>)(kWddmAntiSawtoothMaxReserveMib, v));
        }
    }
    return cur_reserve_mib > target ? cur_reserve_mib : target;
}

/// Tracks freed-but-not-yet-reclaimed VRAM across `ExpertCache::close()` / `open()` retries on
/// Windows WDDM + ROCm (where ROCclr's allocator pool or WDDM lazy reclaim keeps DXGI
/// `CurrentUsage` elevated immediately after `hipFree`).
class WddmDxgiReclaimTracker {
public:
    static WddmDxgiReclaimTracker& instance() noexcept {
        static WddmDxgiReclaimTracker tracker;
        return tracker;
    }

    /// Record bytes released via `cudaFree`/`hipFree` that DXGI `CurrentUsage` may still report.
    void on_free(uint64_t freed_bytes) noexcept {
        if (freed_bytes == 0) return;
        std::lock_guard<std::mutex> lk(mu_);
        if (!has_last_usage_) return;
        const uint64_t max_u64 = ~uint64_t{0};
        pending_reclaim_bytes_ = (freed_bytes > max_u64 - pending_reclaim_bytes_)
                                     ? max_u64
                                     : (pending_reclaim_bytes_ + freed_bytes);
    }

    /// Record bytes newly allocated via `cudaMalloc`/`hipMalloc` (consumes pooled/un-reclaimed credit).
    void on_alloc(uint64_t alloc_bytes) noexcept {
        if (alloc_bytes == 0) return;
        std::lock_guard<std::mutex> lk(mu_);
        const uint64_t consumed = (std::min)(pending_reclaim_bytes_, alloc_bytes);
        pending_reclaim_bytes_ -= consumed;
    }

    /// Compute single-reading DXGI free VRAM from `(local.Budget, local.CurrentUsage)`, reconciling
    /// any observed WDDM reclaim drop against `pending_reclaim_bytes_`.
    uint64_t observe_dxgi_free(uint64_t budget_bytes, uint64_t current_usage_bytes,
                               uint64_t total_bytes) noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        if (has_last_usage_ && current_usage_bytes < last_usage_bytes_) {
            const uint64_t dropped = last_usage_bytes_ - current_usage_bytes;
            pending_reclaim_bytes_ -= (std::min)(pending_reclaim_bytes_, dropped);
        }
        last_usage_bytes_ = current_usage_bytes;
        has_last_usage_ = true;

        // Pending un-reclaimed credit cannot exceed what DXGI currently reports as resident.
        if (pending_reclaim_bytes_ > current_usage_bytes) {
            pending_reclaim_bytes_ = current_usage_bytes;
        }
        const uint64_t effective_usage = current_usage_bytes - pending_reclaim_bytes_;
        uint64_t free_b = (budget_bytes > effective_usage) ? (budget_bytes - effective_usage) : 0ULL;
        if (total_bytes > 0 && free_b > total_bytes) {
            free_b = total_bytes;
        }
        return free_b;
    }

    uint64_t pending_reclaim_bytes() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return pending_reclaim_bytes_;
    }

    void reset() noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        last_usage_bytes_ = 0;
        pending_reclaim_bytes_ = 0;
        has_last_usage_ = false;
    }

private:
    mutable std::mutex mu_;
    uint64_t last_usage_bytes_ = 0;
    uint64_t pending_reclaim_bytes_ = 0;
    bool has_last_usage_ = false;
};

}  // namespace strata::core
