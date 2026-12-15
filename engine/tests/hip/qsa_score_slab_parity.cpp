// Actual FP32 score + top-k comparison across compact and capacity score pitches.
// Run on gfx1101 with no alternative STRATA_SELECT_* scorer.
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/prefill/qsa_score_slab.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace k = strata::kernels;
namespace p = strata::prefill;
namespace {
void ck(cudaError_t result) {
    if (result != cudaSuccess) {
        std::fprintf(stderr, "QSA test device operation: %s\n", cudaGetErrorString(result));
        std::exit(2);
    }
}
template<class T> struct Dev {
    T* data = nullptr;
    explicit Dev(size_t n) { ck(cudaMalloc(&data, n * sizeof(T))); }
    ~Dev() { (void) cudaFree(data); }
    void put(const std::vector<T>& v) { ck(cudaMemcpy(data, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); }
};
bool test(int64_t live, int64_t n, bool ties, const k::QsaShapes& s) {
    constexpr int64_t capacity = 1048576, cap_blocks = capacity / 4 + 2, guard = 32;
    const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s);
    const int64_t full_cells = cap_blocks * n, used_keys = live / s.idx_block + 1;
    const auto plan = p::qsa_score_slab(cap_blocks, 256, true);
    std::vector<int32_t> steps(size_t(n * k::kStepCount));
    for (int64_t i = 0; i < n; ++i) k::qsa_step_fill(steps.data() + i * k::kStepCount, live - n + i, s);
    const int64_t qw = s.idx_n_head * s.idx_dim;
    const auto data = [ties](size_t size, uint32_t seed) {
        std::mt19937 r(seed);
        std::vector<float> a(size);
        if (!ties) for (float& v : a) v = (float(int(r() % 1024) - 512)) / 277.f;
        return a;
    };
    Dev<float> idx(used_keys * s.idx_dim), tail(s.idx_dim), q(n * qw);
    idx.put(data(used_keys * s.idx_dim, 191));
    tail.put(data(s.idx_dim, 193));
    q.put(data(n * qw, 197));
    Dev<int32_t> st(steps.size()), ids1(n * cap), ids2(n * cap);
    st.put(steps);
    Dev<float> wide(full_cells);
    Dev<float> narrow(plan.cells + guard);
    ck(cudaMemset(narrow.data + plan.cells, 0xa6, guard * sizeof(float)));
    k::qsa_block_scores(idx.data, tail.data, q.data, st.data, n, cap_blocks, s, wide.data, nullptr, used_keys);
    k::qsa_block_topk(wide.data, st.data, n, cap_blocks, cap, s, ids1.data, nullptr, used_keys);
    int64_t tiles = 0;
    for (int64_t at = 0; at < n;) {
        const auto tile = p::qsa_score_batch(plan, steps.data(), n, at);
        if (!tile.rows) return false;
        const int64_t active = steps[(at + tile.rows - 1) * k::kStepCount + k::kStepNBid] + 1;
        const auto* sw = st.data + at * k::kStepCount;
        k::qsa_block_scores(idx.data, tail.data, q.data + at * qw, sw, tile.rows, tile.pitch, s, narrow.data, nullptr, active);
        k::qsa_block_topk(narrow.data, sw, tile.rows, tile.pitch, cap, s, ids2.data + at * cap, nullptr, active);
        ++tiles;
        at += tile.rows;
    }
    ck(cudaDeviceSynchronize());
    std::vector<int32_t> a(size_t(n * cap)), b(a.size());
    std::array<uint32_t, guard> edge{};
    ck(cudaMemcpy(a.data(), ids1.data, a.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    ck(cudaMemcpy(b.data(), ids2.data, b.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    ck(cudaMemcpy(edge.data(), narrow.data + plan.cells, sizeof(edge), cudaMemcpyDeviceToHost));
    for (int64_t i = 0; i < n; ++i) {
        const int32_t w = steps[i * k::kStepCount + k::kStepWidth];
        if (!std::equal(a.begin() + i * cap, a.begin() + i * cap + w, b.begin() + i * cap)) return false;
    }
    std::printf("ctx=%lld rows=%lld tied=%d score tiles=%lld IDs equal\n", (long long) live, (long long) n,
                int(ties), (long long) tiles);
    return std::all_of(edge.begin(), edge.end(), [](uint32_t x) { return x == 0xa6a6a6a6; });
}
}
int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, 0));
    if (!k::gfx_arch_is(prop.gcnArchName, "gfx1101")) return 77;
    const auto s = k::qsa_real_shapes();
    for (const auto ctx : {2057, 32771, 524301, 1048576})
        for (bool ties : {false, true})
            if (!test(ctx, 195, ties, s)) return 1;
    return 0;
}
