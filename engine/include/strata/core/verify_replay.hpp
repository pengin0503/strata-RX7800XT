#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cerrno>
#include <cstdlib>
#include <memory>
#include <set>

#include "strata/kernels/verify_kernels.hpp"

namespace strata::core {

// QSA selects whole index blocks and at most one incomplete tail. When block and
// page are aligned, ceil(cap/page) + 1 bounds their page count, including a
// partially selected boundary block. Otherwise use one page per selected cell.
// resolve_body pins the entire union until the following attention call; resolve
// and consume each run before allowing the next one to evict it.
inline int verify_kv_rows(int requested, int mode, int64_t slots, int64_t cap,
                          int64_t page_size, int64_t idx_block) {
    if (mode != 1) return requested;
    if (slots < 1024 || cap <= 0 || page_size <= 0 || idx_block <= 0) return 0;
    const int64_t per_row = page_size == idx_block && page_size > 1
                                ? (cap - 1) / page_size + 2 : cap;
    return (int) std::min<int64_t>(requested, slots / per_row);
}

// The ordinary host-plan graph already consumes the layer-0 doorbell. E-6
// may skip all three plan/CPU waits on an all-hit group, but PLE is still host work.
inline bool verify_ple_wait_needed(bool resident, bool device_plan) {
    return resident || device_plan;
}

// Only defer Direct PLE when layer 0 can run before layer 1 consumes the
// mapped rows. Device-plan bypass is deliberately excluded. The caller
// collects after successful launch, before publishing the existing flag.
class VerifyDeferredPle {
public:
    VerifyDeferredPle(bool enabled, bool ready, bool direct, bool owns_layers, bool device_plan) noexcept
        : pending_(enabled && ready && direct && owns_layers && !device_plan) {}
    bool pending() const noexcept { return pending_; }
    template<class Gather, class Fence, class Abort>
    bool complete(Gather&& gather, Fence&& fence, Abort&& abort) {
        if (!pending_) return true;
        if (!gather()) { abort(); return false; }
        fence();
        pending_ = false;
        return true;
    }
private:
    bool pending_;
};

// Balance samples reserve two groups per physical layer. A recurrent
// window can execute more layer steps than there are stamped layers.
inline bool verify_balance_fits(int64_t layer_steps, std::size_t samples) {
    return layer_steps >= 0 && static_cast<uint64_t>(layer_steps) <= samples / 2;
}

// Split hand-off has two outcomes. A cancelled helper must never stage
// over a release flag and then submit a graph. Once armed, a failed parent
// instead releases the child's waits *before* joining the helper.
class VerifyPrelaunchGate {
public:
    bool arm() {
        Phase expected = staging;
        return phase_.compare_exchange_strong(expected, armed, std::memory_order_acq_rel);
    }
    bool cancel() { return phase_.exchange(cancelled, std::memory_order_acq_rel) == armed; }
private:
    enum Phase { staging, armed, cancelled };
    std::atomic<Phase> phase_{staging};
};

// A graph that writes picks directly leaves its logits lazy on *every* replay.
// Capture of another shape and eviction do not change the previous result.
template <typename Exec>
class VerifyReplayHeads {
public:
    void remember(Exec exec, bool bitplane) {
        if (bitplane) lazy_.insert(exec);
        else forget(exec);
    }
    void forget(Exec exec) { if (!lazy_.empty()) lazy_.erase(exec); }
    void begin(Exec exec) { pending_ = !lazy_.empty() && lazy_.count(exec) != 0; }
    bool pending() const { return pending_; }
    void materialized() const { pending_ = false; }
private:
    std::set<Exec> lazy_;
    mutable bool pending_ = false;
};

inline uint32_t verify_nonfinite_mask(const volatile uint32_t* flags, int rows, int blocks) {
    uint32_t mask = 0;
    for (int t = 0; t < rows && t < 32; ++t)
        for (int b = 0; b < blocks; ++b)
            if (flags[t * blocks + b] != 0) { mask |= 1u << t; break; }
    return mask;
}


// Priority A (gfx1101 GPU Execution Substrate Overhaul):
// Re-export the cache-line-aligned (64B) device-resident verify -> commit -> draft mailbox
// and provide lock-free env control + HIP Graph DAG lifecycle / buffer-aliasing tracking.
using strata::kernels::DeviceVerifyCommitMailbox;
using strata::kernels::VerifyCommitMailboxFlags;
using strata::kernels::kVerifyMailboxMaxTokens;

static_assert(alignof(DeviceVerifyCommitMailbox) == 64,
              "DeviceVerifyCommitMailbox must be 64-byte cache-line aligned");
static_assert(sizeof(DeviceVerifyCommitMailbox) == 128,
              "DeviceVerifyCommitMailbox must span two 64-byte cache lines");

// Parse a tri-state integer env var using std::strtol (never std::atoi or static const getenv).
// Returns -1 if unset/invalid, 0 if zero, 1 if non-zero.
inline int parse_env_tristate_strtol(const char* name) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return -1;
    char* end = nullptr;
    errno = 0;
    const long parsed = std::strtol(v, &end, 10);
    if (end == v || errno == ERANGE) return -1;
    return parsed != 0 ? 1 : 0;
}

// STRATA_GFX11_DEVICE_COMMIT_DAG: default ON on gfx1101, lock-free std::atomic + std::strtol.
inline bool gfx11_device_commit_dag_enabled(bool is_gfx1101) noexcept {
    static std::atomic<int> cached_override{-2};  // -2 uninitialized, -1 unset, 0 off, 1 on
    const int env = parse_env_tristate_strtol("STRATA_GFX11_DEVICE_COMMIT_DAG");
    if (env >= 0) {
        cached_override.store(env, std::memory_order_release);
        return env != 0;
    }
    if (cached_override.load(std::memory_order_acquire) == -2) {
        cached_override.store(-1, std::memory_order_release);
    }
    return is_gfx1101;
}

// Tracks unified Verify->Commit->Draft HIP Graph DAG lifecycle, buffer-lifetime aliasing
// generation, and monotonic commit epochs for DeviceVerifyCommitMailbox.
class VerifyCommitDagLifecycle {
public:
    void reset() noexcept {
        captured_epoch_.store(0, std::memory_order_release);
        committed_epoch_.store(0, std::memory_order_release);
        graph_captured_.store(false, std::memory_order_release);
        buffer_alias_gen_.fetch_add(1, std::memory_order_acq_rel);
    }
    void mark_captured(uint64_t alias_gen) noexcept {
        buffer_alias_gen_.store(alias_gen, std::memory_order_release);
        captured_epoch_.store(committed_epoch_.load(std::memory_order_acquire), std::memory_order_release);
        graph_captured_.store(true, std::memory_order_release);
    }
    uint64_t next_commit_epoch() noexcept {
        return committed_epoch_.fetch_add(1, std::memory_order_acq_rel) + 1ull;
    }
    uint64_t committed_epoch() const noexcept {
        return committed_epoch_.load(std::memory_order_acquire);
    }
    uint64_t captured_epoch() const noexcept {
        return captured_epoch_.load(std::memory_order_acquire);
    }
    uint64_t alias_generation() const noexcept {
        return buffer_alias_gen_.load(std::memory_order_acquire);
    }
    bool is_captured() const noexcept {
        return graph_captured_.load(std::memory_order_acquire);
    }
    bool validate_mailbox_epoch(const DeviceVerifyCommitMailbox& mb) const noexcept {
        return mb.epoch >= committed_epoch_.load(std::memory_order_acquire);
    }
private:
    std::atomic<uint64_t> captured_epoch_{0};
    std::atomic<uint64_t> committed_epoch_{0};
    std::atomic<uint64_t> buffer_alias_gen_{0};
    std::atomic<bool> graph_captured_{false};
};

} // namespace strata::core
