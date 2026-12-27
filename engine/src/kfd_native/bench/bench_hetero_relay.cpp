// CPU staging only. Ordinary warm RAM, no GTT, CUDA or PCIe transfers.
#include "cuda_ffn_relay.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <vector>

using namespace strata::kfd::cuda_ffn;

namespace {
// Original row-major -> block-major relay, including the M=1 fast path.
[[gnu::noinline]] void baseline(int8_t* dst, const int8_t* x, const float* sc, int m, int h) {
    const I8RelayChunk chunk{m, h};
    std::memcpy(dst, x, chunk.elements());
    float* out = chunk.scales(dst);
    const int blocks = h / 32;
    if (m == 1) {
        std::memcpy(out, sc, blocks * sizeof(float));
        return;
    }
    for (int r = 0; r < m; ++r)
        for (int b = 0; b < blocks; ++b) out[b * m + r] = sc[r * blocks + b];
}

[[gnu::noinline]] void current(int8_t* dst, const int8_t* x, const float* sc, int m, int h, uint32_t qt) {
    (void)I8RelayChunk{m, h}.stage(dst, x, sc, m, 0, true, qt, qt);
}
} // namespace

int main() {
    constexpr int h = 6656, blocks = h / 32;
    std::puts("CPU staging, warm RAM, median us per chunk (H=6656)");
    std::puts("  M    baseline     K-quant       IQ3");
    for (int m : {1, 16, 32, 64}) {
        const I8RelayChunk chunk{m, h};
        std::vector<int8_t> x(chunk.elements()), dst(chunk.bytes());
        std::vector<float> sc(m * blocks);
        for (size_t i = 0; i < x.size(); ++i) x[i] = static_cast<int8_t>(i);
        for (size_t i = 0; i < sc.size(); ++i) sc[i] = static_cast<float>(i + 1);
        std::array<std::array<double, 9>, 3> times{};
        const int reps = 30000 / m;
        for (int round = -3; round < 9; ++round) {
            for (int k = 0; k < 3; ++k) {
                const int path = (k + round + 3) % 3;
                const auto start = std::chrono::steady_clock::now();
                for (int it = 0; it < reps; ++it) {
                    if (path == 0) baseline(dst.data(), x.data(), sc.data(), m, h);
                    else current(dst.data(), x.data(), sc.data(), m, h, path == 1 ? kGgmlQ4K : kGgmlIq3S);
                    std::atomic_signal_fence(std::memory_order_seq_cst);
                }
                const auto dt = std::chrono::steady_clock::now() - start;
                if (round >= 0) times[path][round] = std::chrono::duration<double, std::micro>(dt).count() / reps;
                if (std::memcmp(dst.data(), x.data(), x.size()) != 0) return 1;
                const float* scales = chunk.scales(dst.data());
                for (int r = 0; r < m; ++r)
                    for (int b = 0; b < blocks; ++b)
                        if (scales[path == 1 ? r * blocks + b : b * m + r] != sc[r * blocks + b]) return 1;
            }
        }
        std::printf("%3d", m);
        for (auto& samples : times) {
            std::sort(samples.begin(), samples.end());
            std::printf(" %10.3f", samples[samples.size() / 2]);
        }
        std::puts("");
    }
}
