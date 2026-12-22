#pragma once
// RX 7800 XT (gfx1101, Wave32, 60 CUs) Wave 4:
// Native Strata Swift 96K-1M Streamed Context SDMA Trim & Hot-Page Coalescer.
//
// Part A: Zero-stall kvg_trim + 2-slot pinned-host SDMA double-buffer ring
//         budgeter strictly enforcing Linux Display (15,360 MiB) / Headless
//         (15,872 MiB) VRAM ceilings with >= 1,536 MiB free headroom
//         (preventing TTM spill cliffs / SWAP=(0,0)) and deterministic
//         post-peak trim refill calculation.
// Part B: QSA hot-page index coalescer (coalesce_sdma_page_spans) that sorts,
//         deduplicates, and merges contiguous or stride-adjacent page IDs
//         (up to max_span_pages) into coalesced SDMA transfer descriptors,
//         cutting PCIe descriptor launch count while preserving exact page-set
//         coverage.
//
// Pure C++20 host/dispatch header: zero HIP/CUDA device intrinsics,
// zero raw v_dot4_i32_i8 inline ASM, zero static float* s_scratch,
// zero hipMalloc during HIP-Graph capture, SCR = 0 B, opt-in default = 0.
//
// Opt-in toggle: STRATA_SWIFT_LONGCTX_W4=0|1 (default 0 for safe A/B).

#include "../kernels/hip/rdna3_gfx1101_common.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace strata::prefill::swift_longctx_w4 {

// Linux RX 7800 XT (16 GiB VRAM) safe caps & TTM-spill guard constants.
inline constexpr int64_t kDisplaySafeCapMiB  = 15360;
inline constexpr int64_t kHeadlessSafeCapMiB = 15872;
inline constexpr int64_t kMinFreeHeadroomMiB = 1536;
inline constexpr size_t  kSdmaRingSlots      = 2;
inline constexpr uint32_t kDefaultMaxSpanPages = 64;

// Strict opt-in toggle parser: only exact "1" enables Wave 4.
constexpr bool parse_swift_longctx_w4_env(const char* v) noexcept {
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

inline bool swift_longctx_w4_env_enabled() noexcept {
    static std::atomic<int> cached{-1};
    int c = cached.load(std::memory_order_relaxed);
    if (c < 0) {
        c = strata::rdna3::env_enabled("STRATA_SWIFT_LONGCTX_W4", false) ? 1 : 0;
        cached.store(c, std::memory_order_relaxed);
    }
    return c != 0;
}

// ============================================================================
// Part A: Zero-stall kvg_trim + 2-slot pinned-host SDMA double-buffer ring
// ============================================================================
enum class VramProfile : uint8_t {
    Display  = 0,  // Linux Display session safe cap: 15,360 MiB
    Headless = 1,  // Linux Headless compute safe cap: 15,872 MiB
};

constexpr int64_t safe_cap_mib(VramProfile profile) noexcept {
    return profile == VramProfile::Headless ? kHeadlessSafeCapMiB : kDisplaySafeCapMiB;
}

struct TrimRingConfig {
    VramProfile profile               = VramProfile::Display;
    int64_t     min_free_headroom_mib = kMinFreeHeadroomMiB;
    int64_t     base_resident_mib     = 0;   // weights + fixed runtime buffers
    int64_t     active_kv_mib         = 0;   // currently resident KV cache
    int64_t     transient_peak_mib    = 0;   // peak prefill/decode workspace delta
    int64_t     kvg_page_bytes        = 0;   // optional KV page size in bytes (>0 computes page counts)
};

struct TrimRingDecision {
    int64_t cap_mib                = 0;
    int64_t enforced_headroom_mib  = kMinFreeHeadroomMiB;
    int64_t effective_budget_mib   = 0;
    int64_t projected_used_mib     = 0;
    int64_t free_after_peak_mib    = 0;
    bool    headroom_ok            = false;
    bool    trigger_trim           = false;
    int64_t trim_mib               = 0;
    int64_t trim_pages             = 0;
    int64_t post_peak_used_mib     = 0;
    int64_t post_peak_refill_mib   = 0;
    int64_t post_peak_refill_pages = 0;
    bool    budget_feasible        = false;
    bool    swap_zero_safe         = false;
};

constexpr int64_t mib_to_bytes(int64_t mib) noexcept {
    return mib <= 0 ? 0 : (mib * (1024LL * 1024LL));
}

constexpr int64_t ceil_div_i64(int64_t num, int64_t den) noexcept {
    return (num <= 0 || den <= 0) ? 0 : ((num + den - 1) / den);
}

constexpr int64_t floor_div_i64(int64_t num, int64_t den) noexcept {
    return (num <= 0 || den <= 0) ? 0 : (num / den);
}

constexpr TrimRingDecision evaluate_kvg_trim_budget(const TrimRingConfig& cfg) noexcept {
    TrimRingDecision d{};
    d.cap_mib = safe_cap_mib(cfg.profile);
    // Strictly enforce >= 1,536 MiB free headroom even if caller passes a lower value.
    d.enforced_headroom_mib =
        cfg.min_free_headroom_mib > kMinFreeHeadroomMiB
            ? cfg.min_free_headroom_mib
            : kMinFreeHeadroomMiB;
    d.effective_budget_mib = d.cap_mib - d.enforced_headroom_mib;

    const int64_t base = cfg.base_resident_mib > 0 ? cfg.base_resident_mib : 0;
    const int64_t kv   = cfg.active_kv_mib > 0 ? cfg.active_kv_mib : 0;
    const int64_t peak = cfg.transient_peak_mib > 0 ? cfg.transient_peak_mib : 0;

    d.projected_used_mib  = base + kv + peak;
    d.free_after_peak_mib = d.cap_mib - d.projected_used_mib;
    d.headroom_ok         = (d.free_after_peak_mib >= d.enforced_headroom_mib);
    d.trigger_trim        = !d.headroom_ok;
    d.budget_feasible     = (base + peak <= d.effective_budget_mib);

    if (d.trigger_trim) {
        const int64_t deficit = d.projected_used_mib - d.effective_budget_mib;
        d.trim_mib = deficit < kv ? deficit : kv;
        if (cfg.kvg_page_bytes > 0) {
            d.trim_pages = ceil_div_i64(mib_to_bytes(d.trim_mib), cfg.kvg_page_bytes);
        }
    }

    // Deterministic post-peak refill: after transient_peak_mib is released,
    // refill up to trim_mib while remaining strictly within effective_budget_mib.
    const int64_t kv_after_trim = kv - d.trim_mib;
    d.post_peak_used_mib        = base + kv_after_trim;
    const int64_t post_peak_headroom = d.effective_budget_mib - d.post_peak_used_mib;
    if (d.trim_mib > 0 && post_peak_headroom > 0) {
        d.post_peak_refill_mib = d.trim_mib < post_peak_headroom ? d.trim_mib : post_peak_headroom;
        if (cfg.kvg_page_bytes > 0) {
            d.post_peak_refill_pages =
                floor_div_i64(mib_to_bytes(d.post_peak_refill_mib), cfg.kvg_page_bytes);
        }
    }

    d.swap_zero_safe = d.headroom_ok || d.budget_feasible;
    return d;
}

struct SdmaDoubleBufferSlot {
    uint32_t slot_index       = 0;
    uint64_t generation       = 0;
    uint64_t bytes_queued     = 0;
    uint32_t descriptor_count = 0;
    bool     in_flight        = false;
};

struct SdmaDoubleBufferRing {
    std::array<SdmaDoubleBufferSlot, kSdmaRingSlots> slots{};
    uint32_t next_slot_index          = 0;
    uint32_t last_slot_index          = 1;
    uint64_t next_generation          = 1;
    uint64_t slot_capacity_bytes      = 0;
    uint64_t total_bytes_staged       = 0;
    uint64_t total_descriptors_staged = 0;
    uint64_t stall_wait_count         = 0;

    constexpr void reset(uint64_t capacity_bytes = 0) noexcept {
        slot_capacity_bytes      = capacity_bytes;
        next_slot_index          = 0;
        last_slot_index          = 1;
        next_generation          = 1;
        total_bytes_staged       = 0;
        total_descriptors_staged = 0;
        stall_wait_count         = 0;
        for (size_t i = 0; i < kSdmaRingSlots; ++i) {
            slots[i] = SdmaDoubleBufferSlot{};
            slots[i].slot_index = static_cast<uint32_t>(i);
        }
    }

    // Stages the next SDMA batch in strictly alternating slot order (0, 1, 0, 1...).
    // Returns false if bytes exceeds configured slot_capacity_bytes (> 0).
    // If the target slot is still marked in_flight, increments stall_wait_count
    // to model a synchronous wait before reusing the pinned buffer.
    constexpr bool stage_next(uint64_t bytes,
                              uint32_t descriptor_count,
                              uint32_t* out_slot_index = nullptr) noexcept {
        if (slot_capacity_bytes > 0 && bytes > slot_capacity_bytes) {
            return false;
        }
        const uint32_t idx = next_slot_index;
        auto& s            = slots[idx];
        if (s.in_flight) {
            ++stall_wait_count;
            s.in_flight = false;
        }
        s.slot_index       = idx;
        s.generation       = next_generation++;
        s.bytes_queued     = bytes;
        s.descriptor_count = descriptor_count;
        s.in_flight        = true;

        last_slot_index = idx;
        next_slot_index = (idx + 1u) % static_cast<uint32_t>(kSdmaRingSlots);
        total_bytes_staged += bytes;
        total_descriptors_staged += descriptor_count;

        if (out_slot_index != nullptr) {
            *out_slot_index = idx;
        }
        return true;
    }

    constexpr bool complete_slot(uint32_t slot_idx) noexcept {
        if (slot_idx >= kSdmaRingSlots) return false;
        slots[slot_idx].in_flight = false;
        return true;
    }

    constexpr uint32_t in_flight_count() const noexcept {
        uint32_t c = 0;
        for (const auto& s : slots) {
            if (s.in_flight) ++c;
        }
        return c;
    }
};

// ============================================================================
// Part B: QSA hot-page index coalescer (coalesce_sdma_page_spans)
// ============================================================================
struct SdmaPageSpan {
    uint32_t start_page   = 0;
    uint32_t page_count   = 0;
    uint32_t stride_pages = 1;  // 1 = contiguous, >1 = exact constant-stride run

    constexpr uint32_t last_page() const noexcept {
        return page_count == 0 ? start_page : start_page + (page_count - 1u) * stride_pages;
    }

    constexpr uint32_t end_page_exclusive() const noexcept {
        return page_count == 0 ? start_page : (last_page() + 1u);
    }

    constexpr uint64_t byte_offset(uint64_t page_bytes) const noexcept {
        return static_cast<uint64_t>(start_page) * page_bytes;
    }

    constexpr uint64_t contiguous_byte_length(uint64_t page_bytes) const noexcept {
        return static_cast<uint64_t>(page_count) * page_bytes;
    }
};

struct CoalesceResult {
    std::vector<SdmaPageSpan> spans;
    size_t input_count           = 0;
    size_t unique_page_count     = 0;
    size_t raw_descriptors       = 0;
    size_t coalesced_descriptors = 0;

    double descriptor_reduction_ratio() const noexcept {
        if (raw_descriptors == 0 || coalesced_descriptors >= raw_descriptors) return 0.0;
        return static_cast<double>(raw_descriptors - coalesced_descriptors) /
               static_cast<double>(raw_descriptors);
    }
};

// Sorts, deduplicates, and merges contiguous (stride=1) or stride-adjacent
// (1 <= stride <= max_stride_pages) page IDs into coalesced SDMA transfer
// descriptors, each capped at max_span_pages pages. Preserves exact page-set
// coverage with zero over-fetch.
inline CoalesceResult coalesce_sdma_page_spans(
    const std::vector<uint32_t>& page_ids,
    uint32_t max_span_pages   = kDefaultMaxSpanPages,
    uint32_t max_stride_pages = 1) {
    CoalesceResult res{};
    res.input_count = page_ids.size();
    if (page_ids.empty()) {
        return res;
    }

    const uint32_t cap    = max_span_pages == 0 ? 1u : max_span_pages;
    const uint32_t stride_cap = max_stride_pages == 0 ? 1u : max_stride_pages;

    std::vector<uint32_t> sorted = page_ids;
    std::sort(sorted.begin(), sorted.end());
    sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());

    res.unique_page_count = sorted.size();
    res.raw_descriptors   = sorted.size();

    size_t i = 0;
    while (i < sorted.size()) {
        const uint32_t start = sorted[i];
        uint32_t count       = 1u;
        uint32_t stride      = 1u;

        if (i + 1u < sorted.size() && cap > 1u) {
            const uint32_t diff = sorted[i + 1u] - start;
            if (diff == 1u || diff <= stride_cap) {
                stride = diff;
                uint64_t expected = static_cast<uint64_t>(start) + static_cast<uint64_t>(stride);
                size_t j = i + 1u;
                while (j < sorted.size() && count < cap && static_cast<uint64_t>(sorted[j]) == expected) {
                    ++count;
                    ++j;
                    if (j < sorted.size() && count < cap) {
                        expected += static_cast<uint64_t>(stride);
                    }
                }
                i = j;
            } else {
                ++i;
            }
        } else {
            ++i;
        }

        if (count == 1u) {
            stride = 1u;
        }
        res.spans.push_back(SdmaPageSpan{start, count, stride});
    }

    res.coalesced_descriptors = res.spans.size();
    return res;
}

}  // namespace strata::prefill::swift_longctx_w4
