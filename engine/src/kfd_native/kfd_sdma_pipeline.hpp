#pragma once

#include "sdma_v6_engine.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace strata::kfd {

// A REPACK16 tile covers 16 complete rows in both layouts. Never split
// a tile across copy-back commands or allocate a full vocabulary matrix.
inline constexpr uint64_t kRepackBytes = 128ull << 20;

constexpr uint32_t repack_batch_rows(uint64_t bytes, uint32_t rows) noexcept {
    if (!bytes || !rows || rows % 16 || bytes % rows) return 0;
    const uint64_t fit = kRepackBytes / (bytes / rows);
    return static_cast<uint32_t>(std::min<uint64_t>(fit, rows)) & ~15u;
}

struct SdmaTelemetrySnapshot {
    uint64_t bytes_copied{0};
    uint64_t copy_packets{0};
    uint64_t chunks_submitted{0};
    uint64_t ring_stalls{0};
    uint64_t peak_staging_bytes{0};
};

// Zero-copy atomic counters safe for concurrent reader/telemetry polling.
struct SdmaTelemetryCounters {
    std::atomic<uint64_t> bytes_copied{0};
    std::atomic<uint64_t> copy_packets{0};
    std::atomic<uint64_t> chunks_submitted{0};
    std::atomic<uint64_t> ring_stalls{0};
    std::atomic<uint64_t> peak_staging_bytes{0};

    void record_copy(uint64_t bytes, uint64_t staging_in_flight_bytes) noexcept {
        bytes_copied.fetch_add(bytes, std::memory_order_relaxed);
        copy_packets.fetch_add(1ull, std::memory_order_relaxed);
        chunks_submitted.fetch_add(1ull, std::memory_order_relaxed);

        uint64_t prev = peak_staging_bytes.load(std::memory_order_relaxed);
        while (staging_in_flight_bytes > prev &&
               !peak_staging_bytes.compare_exchange_weak(
                   prev, staging_in_flight_bytes, std::memory_order_relaxed,
                   std::memory_order_relaxed)) {
        }
    }

    void record_stall() noexcept {
        ring_stalls.fetch_add(1ull, std::memory_order_relaxed);
    }

    void reset() noexcept {
        bytes_copied.store(0ull, std::memory_order_relaxed);
        copy_packets.store(0ull, std::memory_order_relaxed);
        chunks_submitted.store(0ull, std::memory_order_relaxed);
        ring_stalls.store(0ull, std::memory_order_relaxed);
        peak_staging_bytes.store(0ull, std::memory_order_relaxed);
    }

    [[nodiscard]] SdmaTelemetrySnapshot snapshot() const noexcept {
        return SdmaTelemetrySnapshot{
            .bytes_copied       = bytes_copied.load(std::memory_order_relaxed),
            .copy_packets       = copy_packets.load(std::memory_order_relaxed),
            .chunks_submitted   = chunks_submitted.load(std::memory_order_relaxed),
            .ring_stalls        = ring_stalls.load(std::memory_order_relaxed),
            .peak_staging_bytes = peak_staging_bytes.load(std::memory_order_relaxed),
        };
    }
};

struct SdmaChunkDescriptor {
    uint32_t slot{0};
    uint64_t src_host_offset{0};
    uint64_t dst_va{0};
    uint32_t bytes{0};
    uint32_t fence_seq{0};
    bool     wraps_slot{false};
};

// Pure constexpr/ioctl-free double-buffered GTT staging planner.
// Default: 2 x 16 MiB = 32 MiB cap, bounded by SDMA v6 COPY_LINEAR 1 GiB HW max.
struct SdmaDoubleBufferPlan {
    static constexpr uint32_t kSlotCount     = 2u;
    static constexpr uint64_t kSlotBytes     = 16ull << 20; // 16 MiB
    static constexpr uint64_t kTotalCapBytes = kSlotBytes * kSlotCount; // 32 MiB
    static constexpr uint64_t kSdmaMaxCopy   = 1ull << 30;  // sdma6::CommandWriter limit

    uint64_t slot_bytes{kSlotBytes};
    uint32_t current_slot{0};
    uint32_t next_seq{0};
    std::array<uint32_t, kSlotCount> slot_fence{};
    std::array<uint64_t, kSlotCount> slot_live_bytes{};

    constexpr explicit SdmaDoubleBufferPlan(uint64_t per_slot_bytes = kSlotBytes) noexcept
        : slot_bytes(per_slot_bytes < kSdmaMaxCopy ? per_slot_bytes : kSdmaMaxCopy) {
        assert(slot_bytes > 0ull);
    }

    [[nodiscard]] constexpr uint64_t max_chunk_bytes() const noexcept {
        return slot_bytes < kSdmaMaxCopy ? slot_bytes : kSdmaMaxCopy;
    }

    [[nodiscard]] constexpr uint64_t in_flight_bytes(uint32_t completed_seq) const noexcept {
        uint64_t live = 0ull;
        for (uint32_t s = 0; s < kSlotCount; ++s) {
            if (slot_fence[s] != 0u && !seq_reached(completed_seq, slot_fence[s])) {
                live += slot_live_bytes[s];
            }
        }
        return live;
    }

    // Wrap-safe unsigned 32-bit sequence comparison.
    [[nodiscard]] static constexpr bool seq_reached(uint32_t observed, uint32_t target) noexcept {
        return static_cast<int32_t>(observed - target) >= 0;
    }

    [[nodiscard]] constexpr bool slot_needs_wait(uint32_t slot, uint32_t observed_seq) const noexcept {
        const uint32_t f = slot_fence[slot];
        return f != 0u && !seq_reached(observed_seq, f);
    }

    [[nodiscard]] constexpr uint32_t issue_fence() noexcept {
        if (++next_seq == 0) ++next_seq; // Zero denotes an idle slot.
        return next_seq;
    }

    [[nodiscard]] constexpr SdmaChunkDescriptor next_chunk(
        uint64_t src_host_offset, uint64_t dst_va, uint64_t remaining_bytes) noexcept {
        assert(remaining_bytes > 0ull);
        const uint64_t cap   = max_chunk_bytes();
        const uint32_t chunk = static_cast<uint32_t>(remaining_bytes < cap ? remaining_bytes : cap);
        const uint32_t slot  = current_slot;
        const uint32_t actual_seq = issue_fence();
        const bool wraps = (slot == kSlotCount - 1u);

        slot_fence[slot]      = actual_seq;
        slot_live_bytes[slot] = chunk;
        current_slot          = (slot + 1u) % kSlotCount;

        return SdmaChunkDescriptor{
            .slot            = slot,
            .src_host_offset = src_host_offset,
            .dst_va          = dst_va,
            .bytes           = chunk,
            .fence_seq       = actual_seq,
            .wraps_slot      = wraps,
        };
    }

    constexpr void mark_completed(uint32_t observed_seq) noexcept {
        for (uint32_t s = 0; s < kSlotCount; ++s) {
            if (slot_fence[s] != 0u && seq_reached(observed_seq, slot_fence[s])) {
                slot_fence[s]      = 0u;
                slot_live_bytes[s] = 0ull;
            }
        }
    }
};

struct SdmaStagingSlot {
    void*    host_ptr{nullptr};
    uint64_t gpu_va{0};
    uint64_t size_bytes{0};
};

// Ioctl-free double-buffered GTT -> VRAM staging executor.
template <typename SubmitFn, typename WaitFn>
class SdmaStagingRing {
public:
    static constexpr uint32_t kMaxPacketDwords = 16u; // 7 (COPY_LINEAR) + 4 (FENCE32) = 11 DW

    SdmaStagingRing(std::array<SdmaStagingSlot, SdmaDoubleBufferPlan::kSlotCount> slots,
                    volatile uint32_t* fence_ptr,
                    uint64_t fence_gpu_va,
                    SubmitFn submit_fn,
                    WaitFn wait_fn,
                    SdmaTelemetryCounters* telemetry = nullptr) noexcept
        : slots_(slots),
          fence_ptr_(fence_ptr),
          fence_gpu_va_(fence_gpu_va),
          submit_fn_(std::move(submit_fn)),
          wait_fn_(std::move(wait_fn)),
          telemetry_(telemetry),
          plan_(std::min(slots[0].size_bytes, slots[1].size_bytes)) {
        assert(fence_ptr_ != nullptr);
        assert((fence_gpu_va_ & 0x3ull) == 0ull);
        assert(slots_[0].host_ptr != nullptr && slots_[1].host_ptr != nullptr);
        plan_.next_seq = *fence_ptr_;
    }

    // Copy the source immediately. Adjacent layer weights can share the last
    // partial slot until a gap, repack or explicit flush ends the run.
    [[nodiscard]] bool upload_tensor(const void* src, uint64_t dst_vram_va, uint64_t bytes) {
        if (!bytes) return true;
        const auto cap = plan_.max_chunk_bytes();
        if (!src || !fence_ptr_ || !cap || bytes > UINT64_MAX - dst_vram_va) return false;
        if (pending_bytes_ && dst_vram_va != pending_dst_ + pending_bytes_) submit_pending();

        const auto* data = static_cast<const uint8_t*>(src);
        while (bytes) {
            const auto target = plan_.current_slot;
            if (!pending_bytes_) {
                const auto observed = *fence_ptr_;
                std::atomic_thread_fence(std::memory_order_acquire);
                plan_.mark_completed(observed);
                if (plan_.slot_needs_wait(target, observed)) {
                    if (telemetry_) telemetry_->record_stall();
                    if (!wait_fn_(plan_.slot_fence[target])) return false;
                    plan_.mark_completed(*fence_ptr_);
                }
                pending_dst_ = dst_vram_va;
            }

            const auto chunk = std::min(bytes, cap - pending_bytes_);
            auto* host = static_cast<uint8_t*>(slots_[target].host_ptr);
            std::memcpy(host + pending_bytes_, data, chunk);
            pending_bytes_ += chunk;
            if (pending_bytes_ == cap) submit_pending();
            data += chunk;
            dst_vram_va += chunk;
            bytes -= chunk;
        }
        return true;
    }

    // Repack copies run on the upload queue between target and draft uploads.
    // They consume sequence numbers but neither a staging slot nor host traffic.
    [[nodiscard]] bool copy_back(uint64_t src, uint64_t dst, uint64_t bytes) {
        if (!bytes || bytes > SdmaDoubleBufferPlan::kSdmaMaxCopy) return false;
        submit_pending();
        const auto seq = plan_.issue_fence();
        submit_copy(src, dst, static_cast<uint32_t>(bytes), seq);
        if (!wait_fn_(seq)) return false;
        plan_.mark_completed(seq);
        return true;
    }

    [[nodiscard]] bool flush_all() {
        submit_pending();
        uint32_t observed = *fence_ptr_;
        plan_.mark_completed(observed);
        uint32_t max_pending = 0u;
        bool has_pending = false;
        for (uint32_t s = 0; s < SdmaDoubleBufferPlan::kSlotCount; ++s) {
            const uint32_t f = plan_.slot_fence[s];
            if (f != 0u && !SdmaDoubleBufferPlan::seq_reached(observed, f)) {
                if (!has_pending || !SdmaDoubleBufferPlan::seq_reached(max_pending, f)) {
                    max_pending = f;
                    has_pending = true;
                }
            }
        }
        if (!has_pending) return true;
        if (!wait_fn_(max_pending)) return false;
        plan_.mark_completed(*fence_ptr_);
        return true;
    }

    [[nodiscard]] const SdmaDoubleBufferPlan& plan() const noexcept { return plan_; }
    [[nodiscard]] uint32_t last_submitted_seq() const noexcept { return plan_.next_seq; }

private:
    void submit_pending() {
        if (!pending_bytes_) return;
        const auto desc = plan_.next_chunk(0, pending_dst_, pending_bytes_);
        if (telemetry_) telemetry_->record_copy(desc.bytes, plan_.in_flight_bytes(*fence_ptr_));
        submit_copy(slots_[desc.slot].gpu_va, desc.dst_va, desc.bytes, desc.fence_seq);
        pending_bytes_ = 0;
    }

    void submit_copy(uint64_t src, uint64_t dst, uint32_t bytes, uint32_t seq) {
        uint32_t pkt[kMaxPacketDwords]{};
        sdma6::CommandWriter w{pkt, kMaxPacketDwords, 0u};
        w.copy_linear(src, dst, bytes);
        w.fence32(fence_gpu_va_, seq);
        submit_fn_(pkt, w.count_dw);
    }

    std::array<SdmaStagingSlot, SdmaDoubleBufferPlan::kSlotCount> slots_{};
    volatile uint32_t*     fence_ptr_{nullptr};
    uint64_t               fence_gpu_va_{0};
    SubmitFn               submit_fn_;
    WaitFn                 wait_fn_;
    SdmaTelemetryCounters* telemetry_{nullptr};
    SdmaDoubleBufferPlan   plan_;
    uint64_t               pending_dst_{0};
    uint64_t               pending_bytes_{0};
};

} // namespace strata::kfd
