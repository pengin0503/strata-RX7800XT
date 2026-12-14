#pragma once
// Bounded HIP GEMM scratch policy. The owner serializes use on one stream.
#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace strata::core {

enum class WorkspaceAllocation { Success, OutOfMemory, Error };

struct HipblasLtWorkspace {
    static constexpr size_t kCap = 128ull << 20;
    static constexpr size_t kStep = 4ull << 20;
    void* ptr = nullptr;
    size_t capacity = 0;
    bool reusable = true;

    HipblasLtWorkspace() = default;
    HipblasLtWorkspace(const HipblasLtWorkspace&) = delete;
    HipblasLtWorkspace& operator=(const HipblasLtWorkspace&) = delete;

    template<class Ops>
    bool release(Ops& ops) {
        if (!ptr) return true;
        // Do not reuse or replace a buffer after an unsuccessful fence/free.
        reusable = false;
        if (!ops.sync() || !ops.release(ptr)) return false;
        ptr = nullptr;
        capacity = 0;
        reusable = true;
        return true;
    }

    template<class Ops>
    bool select(size_t need, void* external, size_t external_bytes, bool grow,
                Ops& ops, void*& out, size_t& out_bytes) {
        out = nullptr;
        out_bytes = 0;
        if (!external) external_bytes = 0;
        if (need <= external_bytes) {
            out = external;
            out_bytes = external_bytes;
            return true;
        }
        if (ptr && reusable && need <= capacity) {
            out = ptr;
            out_bytes = capacity;
            return true;
        }
        if (need > kCap) return false;
        // Grow only after draining the stream, and never hold old and new
        // owned allocations at the same time (16 GiB gfx1101 headroom).
        size_t target = need;
        if (grow && reusable) target = std::max(need, capacity + capacity / 2);
        target = std::min(kCap, (target + kStep - 1) / kStep * kStep);
        if (!release(ops)) return false;
        void* fresh = nullptr;
        auto result = ops.allocate(fresh, target);
        if (result == WorkspaceAllocation::OutOfMemory && target != need) {
            target = need;
            fresh = nullptr;
            result = ops.allocate(fresh, target);
        }
        if (result != WorkspaceAllocation::Success || !fresh) return false;
        ptr = fresh;
        capacity = target;
        out = ptr;
        out_bytes = capacity;
        return true;
    }
};

} // namespace strata::core
