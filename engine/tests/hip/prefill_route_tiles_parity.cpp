// Directly exercise the production launch and routing layout, no model.
#include "strata/kernels/gfx_arch.hpp"
#include "strata/prefill/moe_fused.hpp"
#include "strata/prefill/h11p_pair_prefix.hpp"
#include "strata/core/geometry.hpp"
#include "strata/prefill/route_tiles.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <vector>

namespace {
void check(bool ok, const char* reason) {
    if (!ok) { std::fprintf(stderr, "prefill route parity: %s\n", reason); std::exit(1); }
}
void hip_ok(cudaError_t status) { check(status == cudaSuccess, cudaGetErrorString(status)); }
template<class T> struct Buffer {
    T* ptr = nullptr;
    explicit Buffer(size_t n) { hip_ok(cudaMalloc(reinterpret_cast<void**>(&ptr), n * sizeof(T))); }
    ~Buffer() { (void) cudaFree(ptr); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

void run(int n, int k, int experts, int pattern, bool local, bool compact = false) {
    using namespace strata::prefill;
    std::vector<int32_t> ids(n), cnt(experts), begin(experts + 1), slot(n), src(n), seen(n);
    uint32_t rng = 83;
    for (int i = 0; i < n; ++i) {
        rng = 1664525u * rng + 1013904223u;
        const int e = pattern == 0 ? i % k : pattern == 1 ? (i + 13 * (i / k)) : int(rng >> 12);
        ids[i] = e % experts;
        ++cnt[ids[i]];
    }
    std::partial_sum(cnt.begin(), cnt.end(), begin.begin() + 1);
    Buffer<int32_t> dids(n), dslot(n), dsrc(n);
    const size_t bytes = fused::group_bytes(n, experts);
    Buffer<uint8_t> scratch(bytes + 128);
    hip_ok(cudaMemcpy(dids.ptr, ids.data(), n * sizeof(int32_t), cudaMemcpyHostToDevice));
    hip_ok(cudaMemset(scratch.ptr, 0xa5, bytes + 128));
    bool used = false;
#if defined(__linux__)
    if (compact) {
        const std::vector<uint8_t> bytes(ids.begin(), ids.end());
        Buffer<uint8_t> db(n);
        hip_ok(cudaMemcpy(db.ptr, bytes.data(), n, cudaMemcpyHostToDevice));
        used = fused::group_swift_bytes(db.ptr, n, scratch.ptr, dslot.ptr, dsrc.ptr, nullptr);
    } else
#else
    (void) compact;
#endif
        used = fused::group(dids.ptr, n, k, experts, scratch.ptr, dslot.ptr, dsrc.ptr, nullptr);
    check(used == (local && route_tiles(n, experts).tiles > 0), "unexpected grouping route");
    hip_ok(cudaMemcpy(slot.data(), dslot.ptr, n * sizeof(int32_t), cudaMemcpyDeviceToHost));
    hip_ok(cudaMemcpy(src.data(), dsrc.ptr, n * sizeof(int32_t), cudaMemcpyDeviceToHost));
    for (int i = 0; i < n; ++i) {
        const int row = slot[i], e = ids[i];
        check(row >= begin[e] && row < begin[e + 1], "wrong expert row bound");
        check(src[row] == i / k && ++seen[row] == 1, "source mismatch or duplicate slot");
    }
    // Both routes must also write the tables the fused GEMMs consume,
    // including the offsets of empty experts and the terminal tile count.
    const size_t tile_at = ((size_t(4 * experts + 2) + 3) / 4) * 4;
    const int32_t ntiles = std::accumulate(cnt.begin(), cnt.end(), 0, [](int sum, int c) {
        return sum + (c + fused::kTileRows - 1) / fused::kTileRows;
    });
    std::vector<int32_t> group(tile_at + size_t(2) * ntiles);
    hip_ok(cudaMemcpy(group.data(), scratch.ptr, group.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    const auto *counts = group.data(), *off = counts + experts, *starts = counts + 3 * experts + 1;
    const auto *tiles = counts + tile_at;
    const auto& geom = strata::core::kCompiledGeometry;
    const bool pair = h11p_pair_table_mode(true, experts, int(geom.n_embd), int(geom.n_ff)) == 1;
    auto check_tables = [&] {
        int tile = 0, pairs = 0;
        for (int e = 0; e < experts; ++e) {
            pairs += (cnt[e] + 127) / 128;
            check(counts[e] == (pair ? pairs : cnt[e]) && off[e] == begin[e] && starts[e] == tile, "wrong expert tables");
            for (int row = begin[e]; row < begin[e + 1]; row += fused::kTileRows, ++tile)
                check(tiles[2 * tile] == e && tiles[2 * tile + 1] == row, "wrong GEMM tile");
        }
        check(tile == ntiles && off[experts] == n && starts[experts] == tile, "wrong expert table sentinel");
    };
    check_tables();
    if (pair) {
        Buffer<int32_t> dbegin(experts + 1);
        hip_ok(cudaMemset(scratch.ptr, 0xa5, bytes));
        hip_ok(cudaMemcpy(dbegin.ptr, begin.data(), begin.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        fused::group_bounds(dbegin.ptr, experts, scratch.ptr, nullptr);
        hip_ok(cudaMemcpy(group.data(), scratch.ptr, group.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        check_tables();
    }

    std::vector<uint8_t> guard(128);
    hip_ok(cudaMemcpy(guard.data(), scratch.ptr + bytes, guard.size(), cudaMemcpyDeviceToHost));
    check(std::all_of(guard.begin(), guard.end(), [](uint8_t v) { return v == 0xa5; }), "scratch buffer overflow");
}
}

int main() {
    int devices = 0;
    cudaDeviceProp props{};
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0 ||
        cudaGetDeviceProperties(&props, 0) != cudaSuccess ||
        !strata::kernels::gfx_arch_is(props.gcnArchName, "gfx1101") ||
        props.warpSize != 32 || !strata::prefill::fused::available()) return 77;
    const char* f = std::getenv("STRATA_PF_ROUTE_LOCAL");
    const bool local = f && f[0] == '1' && f[1] == '\0';
    for (int n : {257, 32767, 32768, 32769, 65536, 131073}) {
        for (int k : {8, 10})
            for (int expert : {121, 256, 512})
                for (int pattern = 0; pattern < 3; ++pattern) run(n, k, expert, pattern, local);
    }
#if defined(__linux__)
    for (int n : {8, 32760, 32768, 32776, 65536, 131080})
        for (int pattern = 0; pattern < 3; ++pattern) run(n, 8, 256, pattern, local, true);
#endif
    std::printf("gfx1101 route grouping (%s) passed\n", local ? "CTA-local" : "legacy");
}
