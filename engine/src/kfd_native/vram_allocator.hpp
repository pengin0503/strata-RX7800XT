#pragma once

#include "../glimmer/hip/glimmer_suffix_frontier.hpp"
#include "kfd_error.hpp"
#include "kfd_ioctl_abi.hpp"

#include <algorithm>
#include <atomic>
#include <array>
#include <bit>
#include <charconv>
#include <cstdint>
#include <optional>
#include <string_view>
#include <sys/mman.h>
#include <vector>

namespace strata::kfd {

// Coherent host-visible GTT control slot (64B cacheline-aligned).
// Eliminates ALL per-token hipMemcpyAsync and hipStreamSynchronize in glimmer_e2e_runner.cpp:
// - Host writes token_id/pos/btoks before ringing a single 64-bit doorbell.
// - GPU writes argmax/draft_toks directly into GTT + emits RELEASE_MEM(seq_*_done).
// - Host spins/waits on seq_*_done with acquire semantics -> 0 D2H memcpy, 0 hipStreamSynchronize.
struct alignas(64) GttControlSlot {
    // Host -> GPU
    int32_t  token_id{0};
    int32_t  pos{0};
    uint32_t seq_in{0};
    uint32_t flags{0};       // bit0=capture_taps, bit1=logits_all, bit2=tree
    int32_t  btoks[16]{};    // replaces d_btoks_ & df2_.d_toks H2D
    // GPU -> Host
    int32_t  argmax[16]{};   // replaces d_argmax_id_ & d_bargmax_ D2H
    int32_t  draft_toks[16]{};
    uint32_t seq_tap_done{0};    // RELEASE_MEM after tap50 layer (replaces ev_tap_ready_)
    uint32_t seq_ctx_done{0};    // RELEASE_MEM from ACE queue (replaces ev_ctx_done_)
    uint32_t seq_draft_done{0};  // RELEASE_MEM after draft head (replaces ev_draft_retire_)
    uint32_t seq_verify_done{0}; // RELEASE_MEM after final argmax (L2-flushed)
    alignas(64) int32_t depth[16]{};
    uint16_t masks[16]{};
    int32_t accepted[16]{};
    int32_t accepted_len{0};
    alignas(64) int32_t top_ids[15][16]{};
    float top_scores[15][16]{};
    struct PromptState { int32_t token_id, pos; };
    static_assert(sizeof(PromptState) == 8);
    PromptState prompt_states[16]{};
    // PF64/PF128 batched prefill token & argmax slots (+1024 B, total stays <= 4096 B)
    int32_t pf64_btoks[128]{};
    int32_t pf64_argmax[128]{};
    // Shelf-ported GPU Adaptive Tree16 output (+192 B, total stays <= 4096 B)
    alignas(64) int32_t gpu_tree_tokens[16]{};
    int32_t  gpu_tree_depth[16]{};
    uint16_t gpu_tree_masks[16]{};
    uint8_t  gpu_tree_parent[16]{};
    uint32_t gpu_tree_meta[4]{}; // [num_nodes, primary_len, has_tree_mask, injected node mask]
    glimmer::df2_hip::SuffixProposal suffix{};
    uint32_t seq_park_done{0}; // SDMA only. ACE owns seq_ctx_done during generation.
    uint32_t seq_ckpt_done{0}; // SDMA only. #11615 SWA tail checkpoints.
};
static_assert(sizeof(GttControlSlot) <= 4096);
static_assert(alignof(GttControlSlot) == 64);
static_assert(sizeof(GttControlSlot) % 64 == 0);

enum class MemoryDomain : uint8_t {
    VramData = 0,       // Cached VRAM (MTYPE_CC/NC), NO_SUBSTITUTE (0-swap)
    GttCoherent = 1,    // Host-visible coherent uncached GTT (signals, rings, GttControlSlot)
    ExecutableHsaco = 2,// EXECUTABLE VRAM for ELF64 PT_LOAD + 384B s_code_end tail
    ScratchRing = 3,    // Lazy-allocated ONLY if max(private_segment_fixed_size) > 0
};

[[nodiscard]] inline std::optional<uint64_t> vram_cap_mib(const char* setting) noexcept {
    if (!setting) return abi::kVramCapHeadlessMiB;
    const std::string_view text(setting);
    uint64_t cap{};
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), cap);
    if (error != std::errc{} || end != text.data() + text.size() ||
        cap == 0 || cap > abi::kVramCapHeadlessMiB) return std::nullopt;
    return cap;
}

// Default-OFF opt-in for callers that fully overwrite CPU-mapped buffers
// immediately after allocation (upload staging, activation scratch, HSACO
// image already zeroed by load_hsaco_pt_load).
[[nodiscard]] inline bool skip_zero_alloc_enabled(const char* setting) noexcept {
    return setting != nullptr && std::string_view(setting) == "1";
}

// Default-OFF allocator experiment: reuse virtual address ranges released by
// free_buffer instead of only bumping past them. Keeps no extra reservation
// and drops releases when the small free-range table is full.
[[nodiscard]] inline bool va_reuse_enabled(const char* setting) noexcept {
    return setting != nullptr && std::string_view(setting) == "1";
}

// The M=1 residual replay self-check is the only path that reads the
// CPU-mapped activation buffer from the host. Without it the buffer is
// GPU-only, so STRATA_KFD_SKIP_ZERO_ALLOC=1 avoids mapping and clearing a
// 13 MiB ReBAR allocation at startup.
[[nodiscard]] constexpr bool activation_cpu_mapped(bool zero_init,
                                                   bool bench_residual_replay) noexcept {
    return zero_init || bench_residual_replay;
}

[[nodiscard]] constexpr uint64_t available_vram_budget(uint64_t cap, uint64_t resident) noexcept {
    return resident < cap ? cap - resident : 0;
}

[[nodiscard]] constexpr bool valid_memory_domain(MemoryDomain domain) noexcept {
    return domain==MemoryDomain::VramData||domain==MemoryDomain::GttCoherent||
        domain==MemoryDomain::ExecutableHsaco||domain==MemoryDomain::ScratchRing;
}

[[nodiscard]] constexpr bool uses_vram(MemoryDomain domain) noexcept {
    return domain != MemoryDomain::GttCoherent;
}

struct VaArenaPartition {
    uint64_t base_va{0};
    uint64_t size_bytes{0};
    uint64_t cursor{0};

    [[nodiscard]] Result<uint64_t> bump_alloc(uint64_t bytes, uint64_t align) noexcept {
        if (!bytes || !align || (align & (align - 1)) || cursor > size_bytes ||
            size_bytes > UINT64_MAX - base_va) {
            return make_error(KfdErrc::VaArenaExhausted, 0, "Invalid GPU VA partition or request");
        }
        const uint64_t aligned = abi::align_up(base_va + cursor, align);
        if (aligned < base_va + cursor || bytes > size_bytes || aligned - base_va > size_bytes - bytes) {
            return make_error(KfdErrc::VaArenaExhausted, 0, "GPU VA partition exhausted");
        }
        cursor = aligned - base_va + bytes;
        return aligned;
    }
};

// Small fixed-capacity coalescing free list for released GPU VA ranges.
// Allocation is first-fit with alignment; the caller guarantees ranges belong
// to one partition and never overlap a live allocation.
class VaFreeList {
public:
    static constexpr size_t kMaxRanges = 64u;
    struct Range {
        uint64_t base{0};
        uint64_t size{0};
    };

    void clear() noexcept { count_ = 0u; }
    [[nodiscard]] size_t size() const noexcept { return count_; }

    void add(uint64_t base, uint64_t bytes) noexcept {
        if (!base || !bytes) return;
        if (bytes > UINT64_MAX - base) bytes = UINT64_MAX - base;
        if (!bytes) return;
        uint64_t end = base + bytes;
        size_t i = 0;
        while (i < count_ && ranges_[i].base + ranges_[i].size < base) ++i;
        size_t j = i;
        while (j < count_ && ranges_[j].base <= end) {
            base = std::min(base, ranges_[j].base);
            end = std::max(end, ranges_[j].base + ranges_[j].size);
            ++j;
        }
        if (i == j) {
            if (count_ == kMaxRanges) return;  // non-adjacent range, no spare slot
            std::move_backward(ranges_.begin()+i, ranges_.begin()+count_, ranges_.begin()+count_+1);
            ++count_;
        } else if (j > i + 1) {
            std::move(ranges_.begin()+j, ranges_.begin()+count_, ranges_.begin()+i+1);
            count_ -= j-i-1;
        }
        ranges_[i] = {base, end-base};
    }

    [[nodiscard]] std::optional<uint64_t> allocate(uint64_t bytes,
                                                   uint64_t align) noexcept {
        if (!bytes || !align || (align & (align - 1ull)) != 0ull) return std::nullopt;
        for (size_t i = 0u; i < count_; ++i) {
            const Range r = ranges_[i];
            const uint64_t aligned = abi::align_up(r.base, align);
            if (aligned < r.base || aligned - r.base >= r.size) continue;
            const uint64_t head = aligned - r.base;
            if (r.size - head < bytes) continue;
            const uint64_t end = aligned + bytes;
            const uint64_t tail = r.base + r.size - end;
            const size_t pieces = (head ? 1u : 0u) + (tail ? 1u : 0u);
            if (pieces == 0u) {
                for (size_t j = i + 1u; j < count_; ++j) ranges_[j - 1u] = ranges_[j];
                count_ -= 1u;
                return aligned;
            }
            if (pieces == 2u && count_ >= kMaxRanges) continue;
            for (size_t j = count_; j > i + 1u; --j) {
                ranges_[j - 2u + pieces] = ranges_[j - 1u];
            }
            size_t w = i;
            if (head) ranges_[w++] = Range{r.base, head};
            if (tail) ranges_[w++] = Range{end, tail};
            count_ = count_ - 1u + pieces;
            (void)w;
            return aligned;
        }
        return std::nullopt;
    }

private:
    std::array<Range, kMaxRanges> ranges_{};
    size_t count_{0};
};

// 48-bit GPU VA reservation + hard 0-swap VRAM cap ledger (15360/15872 MiB).
class GpuVaArena {
public:
    static constexpr uint64_t kVramSlabBytes  = 16ull << 30;  // 16 GiB VA slice
    static constexpr uint64_t kGttSlabBytes   = 4ull << 30;   // 4 GiB VA slice
    static constexpr uint64_t kExecSlabBytes  = 512ull << 20; // 512 MiB VA slice
    static constexpr uint64_t kScratchBytes   = 512ull << 20; // 512 MiB VA slice (lazy)
    static constexpr uint64_t kTotalArenaSize =
        kVramSlabBytes + kGttSlabBytes + kExecSlabBytes + kScratchBytes;

    GpuVaArena() = default;
    ~GpuVaArena() { release(); }

    GpuVaArena(const GpuVaArena&) = delete;
    GpuVaArena& operator=(const GpuVaArena&) = delete;

    Result<void> reserve(uint64_t vram_cap_bytes = uint64_t{abi::kVramCapHeadlessMiB} << 20) {
        if(!vram_cap_bytes||vram_cap_bytes>kVramSlabBytes)
            return make_error(KfdErrc::VramCapExceeded,EINVAL,"Invalid VRAM arena cap");
        if (raw_mmap_ != nullptr && (gtt_live_ != 0 || vram_used_bytes_.load(std::memory_order_acquire) != 0u)) {
            return make_error(KfdErrc::ArenaBusy, EBUSY,
                              "Cannot re-reserve GPU VA arena while GPU allocations are live");
        }
        release();
        // Reserve 2 MiB-aligned 48-bit VA range via PROT_NONE MAP_NORESERVE
        void* raw = ::mmap(nullptr, kTotalArenaSize + abi::kHugePage2MiB, PROT_NONE,
                           MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (raw == MAP_FAILED) {
            return make_error(KfdErrc::MmapFailed, errno, "Failed to reserve GPU VA arena");
        }
        raw_mmap_ = raw;
        raw_size_ = kTotalArenaSize + abi::kHugePage2MiB;
        const uint64_t aligned_base =
            abi::align_up(reinterpret_cast<uint64_t>(raw), abi::kHugePage2MiB);

        vram_cap_bytes_ = vram_cap_bytes;
        vram_used_bytes_.store(0, std::memory_order_relaxed);
        free_vram_.clear();
        free_gtt_.clear();
        free_exec_.clear();
        free_scratch_.clear();

        uint64_t off = aligned_base;
        vram_    = {off, kVramSlabBytes, 0}; off += kVramSlabBytes;
        gtt_     = {off, kGttSlabBytes, 0};  off += kGttSlabBytes;
        exec_    = {off, kExecSlabBytes, 0}; off += kExecSlabBytes;
        scratch_ = {off, kScratchBytes, 0};
        return {};
    }

    Result<uint64_t> alloc_va(MemoryDomain domain, uint64_t bytes,
                              uint64_t align = abi::kGpuPageSize) noexcept {
        if (!valid_memory_domain(domain)||!bytes || bytes > kVramSlabBytes || !std::has_single_bit(align)) {
            return make_error(KfdErrc::VaArenaExhausted, EINVAL, "Invalid GPU allocation size or alignment");
        }
        const uint64_t sz = abi::align_up(bytes, abi::kGpuPageSize);
        if (!uses_vram(domain)) {
            if (reuse_va_) {
                if (auto reused = free_gtt_.allocate(sz, align)) { ++gtt_live_; return *reused; }
            }
            auto got = gtt_.bump_alloc(sz, align);
            if (got) ++gtt_live_;
            return got;
        }
        const uint64_t prev = vram_used_bytes_.fetch_add(sz, std::memory_order_acq_rel);
        if (prev + sz > vram_cap_bytes_) {
            vram_used_bytes_.fetch_sub(sz, std::memory_order_acq_rel);
            return make_error(KfdErrc::VramCapExceeded, 0,
                              "Allocation exceeds RX 7800 XT hard 0-swap VRAM cap");
        }
        if (reuse_va_) {
            if (auto reused = free_list_for(domain).allocate(sz, align)) return *reused;
        }
        auto& partition = domain == MemoryDomain::VramData ? vram_
                        : domain == MemoryDomain::ExecutableHsaco ? exec_ : scratch_;
        auto result = partition.bump_alloc(sz, align);
        if (!result) vram_used_bytes_.fetch_sub(sz, std::memory_order_acq_rel);
        return result;
    }

    bool release_vram_accounting(uint64_t bytes) noexcept {
        if(!bytes||bytes>kVramSlabBytes)return false;
        const uint64_t sz=abi::align_up(bytes,abi::kGpuPageSize);
        uint64_t cur=vram_used_bytes_.load(std::memory_order_acquire);
        while(cur>=sz) {
            if(vram_used_bytes_.compare_exchange_weak(cur,cur-sz,std::memory_order_acq_rel))
                return true;
        }
        // An oversized debit is a caller bug, not permission to erase the
        // charges belonging to other, still-live allocations.
        return false;
    }

    void set_va_reuse(bool enabled) noexcept { reuse_va_ = enabled; }
    [[nodiscard]] bool va_reuse() const noexcept { return reuse_va_; }

    void release_va(MemoryDomain domain, uint64_t va, uint64_t bytes) noexcept {
        if (!valid_memory_domain(domain)||!va || !bytes || (va & (abi::kGpuPageSize - 1ull)) != 0ull) return;
        const uint64_t sz = abi::align_up(bytes, abi::kGpuPageSize);
        if (sz < bytes) return;
        const VaArenaPartition& part = domain == MemoryDomain::GttCoherent ? gtt_
                                     : domain == MemoryDomain::VramData ? vram_
                                     : domain == MemoryDomain::ExecutableHsaco ? exec_ : scratch_;
        if (va < part.base_va || va - part.base_va > part.size_bytes ||
            sz > part.size_bytes - (va - part.base_va)) return;
        if (domain == MemoryDomain::GttCoherent && gtt_live_) --gtt_live_;
        if (reuse_va_) free_list_for(domain).add(va, sz);
    }

    [[nodiscard]] uint64_t vram_used_bytes() const noexcept {
        return vram_used_bytes_.load(std::memory_order_acquire);
    }
    [[nodiscard]] uint64_t vram_cap_bytes() const noexcept { return vram_cap_bytes_; }
    [[nodiscard]] uint64_t gtt_base() const noexcept { return gtt_.base_va; }
    [[nodiscard]] uint64_t gtt_size() const noexcept { return kGttSlabBytes; }

    void release() noexcept {
        if (raw_mmap_ != nullptr) {
            ::munmap(raw_mmap_, raw_size_);
            raw_mmap_ = nullptr;
            raw_size_ = 0;
        }
        vram_used_bytes_.store(0, std::memory_order_relaxed);
        vram_ = {};
        gtt_ = {};
        gtt_live_ = 0;
        exec_ = {};
        scratch_ = {};
        free_vram_.clear();
        free_gtt_.clear();
        free_exec_.clear();
        free_scratch_.clear();
    }

private:
    [[nodiscard]] VaFreeList& free_list_for(MemoryDomain domain) noexcept {
        switch (domain) {
            case MemoryDomain::VramData: return free_vram_;
            case MemoryDomain::GttCoherent: return free_gtt_;
            case MemoryDomain::ExecutableHsaco: return free_exec_;
            case MemoryDomain::ScratchRing: return free_scratch_;
        }
        return free_vram_;
    }

    void* raw_mmap_{nullptr};
    size_t raw_size_{0};
    uint64_t vram_cap_bytes_{uint64_t{abi::kVramCapHeadlessMiB} << 20};
    std::atomic<uint64_t> vram_used_bytes_{0};
    VaArenaPartition vram_{};
    VaArenaPartition gtt_{};
    VaArenaPartition exec_{};
    VaArenaPartition scratch_{};
    VaFreeList free_vram_{};
    VaFreeList free_gtt_{};
    VaFreeList free_exec_{};
    VaFreeList free_scratch_{};
    size_t gtt_live_{0};  // same serialized ownership as gtt_ and free_gtt_
    bool reuse_va_{false};
};

} // namespace strata::kfd
