// Exercise the workspace policy against counted HIP-like operations, without a GPU.
#include "strata/core/hipblaslt_workspace.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstdint>
using namespace strata::core;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); std::abort(); } } while (0)
constexpr size_t MiB = size_t{1} << 20;
struct Ops {
    size_t live = 0, limit = 128 * MiB;
    int allocations = 0, syncs = 0, frees = 0;
    bool fail_sync = false, fail_free = false;
    bool sync() { ++syncs; return !fail_sync; }
    bool release(void* p) { ++frees; CHECK(p && live); if (fail_free) return false; live = 0; return true; }
    WorkspaceAllocation allocate(void*& p, size_t n) { ++allocations; CHECK(!live); if (n > limit) return WorkspaceAllocation::OutOfMemory; live = n; p = reinterpret_cast<void*>(uintptr_t(1)); return WorkspaceAllocation::Success; }
};
int main() {
    HipblasLtWorkspace own;
    Ops ops;
    void* p = nullptr;
    size_t bytes = 0;
    void* ext = reinterpret_cast<void*>(uintptr_t(2));
    auto select = [&](size_t need, bool grow = false) { return own.select(need, ext, 2 * MiB, grow, ops, p, bytes); };
    CHECK(select(2 * MiB) && p == ext && ops.allocations == 0);
    CHECK(select(3 * MiB) && bytes == 4 * MiB && ops.allocations == 1);
    CHECK(select(4 * MiB) && ops.syncs == 0);
    ops.fail_sync = true;
    CHECK(!select(5 * MiB) && ops.frees == 0 && own.capacity == 4 * MiB);
    ops.fail_sync = false; ops.fail_free = true;
    CHECK(!select(5 * MiB) && own.capacity == 4 * MiB && ops.live == 4 * MiB);
    ops.fail_free = false;
    ops.limit = 5 * MiB;
    CHECK(select(5 * MiB) && bytes == 5 * MiB && ops.live == 5 * MiB && ops.allocations == 3);
    CHECK(!select(129 * MiB) && ops.live == 5 * MiB);
    ops.limit = 128 * MiB;
    CHECK(select(6 * MiB, true) && bytes == 8 * MiB);
    CHECK(select(9 * MiB, true) && bytes == 12 * MiB);
    CHECK(select(13 * MiB, true) && bytes == 20 * MiB);
    CHECK(select(127 * MiB, true) && bytes == 128 * MiB);
    CHECK(own.release(ops) && !own.ptr && !own.capacity && !ops.live);
    CHECK(own.release(ops));
    // A null external pointer cannot satisfy a nonzero workspace request.
    CHECK(own.select(1, nullptr, 2 * MiB, false, ops, p, bytes) && p != nullptr && bytes == 4 * MiB);
    CHECK(own.release(ops));
    CHECK(own.select(0, nullptr, 2 * MiB, false, ops, p, bytes) && p == nullptr && bytes == 0);
    int exact = 0, geometric = 0;
    for (bool grow : {false, true}) {
        Ops work;
        HipblasLtWorkspace ws;
        for (size_t n = 4 * MiB; n <= 64 * MiB; n += 4 * MiB)
            CHECK(ws.select(n, nullptr, 0, grow, work, p, bytes) && bytes >= n && bytes <= 128 * MiB);
        (grow ? geometric : exact) = work.allocations;
        CHECK(ws.release(work));
    }
    CHECK(exact == 16 && geometric < exact);
    std::printf("hipBLASLt workspace: exact=%d geometric=%d allocations; failure and cap checks passed\n", exact, geometric);
}
