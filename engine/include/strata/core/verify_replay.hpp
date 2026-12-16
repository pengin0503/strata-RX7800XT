#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <map>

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
    // HC coverage belongs to this executable, not to the capture thread:
    // eager capture of a different QSA selector may never be replayed.
    void remember(Exec exec, bool bitplane, bool folded = false, uint8_t input = 0) {
        if (bitplane || folded) flags_[exec] = {bitplane, folded, folded ? input : uint8_t{0}};
        else forget(exec);
    }
    void forget(Exec exec) { if (!flags_.empty()) flags_.erase(exec); }
    void begin(Exec exec) {
        const auto it = flags_.find(exec);
        current_ = it == flags_.end() ? Flags{} : it->second;
    }
    bool pending() const { return current_.lazy; }
    bool folded() const { return current_.folded; }
    bool input_once() const { return current_.input & 1u; }
    uint8_t input_routes() const { return current_.input; }
    void materialized() const { current_.lazy = false; }
private:
    struct Flags { bool lazy = false, folded = false; uint8_t input = 0; };
    std::map<Exec, Flags> flags_;
    mutable Flags current_{};
};

inline uint32_t verify_nonfinite_mask(const volatile uint32_t* flags, int rows, int blocks) {
    uint32_t mask = 0;
    for (int t = 0; t < rows && t < 32; ++t)
        for (int b = 0; b < blocks; ++b)
            if (flags[t * blocks + b] != 0) { mask |= 1u << t; break; }
    return mask;
}

} // namespace strata::core
