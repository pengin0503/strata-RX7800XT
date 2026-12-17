// Exercise the real worker pool with a routed synthetic RAM source.
#include "strata/kernels/cpu/pool.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <thread>
#include <vector>

namespace cpu = strata::kernels::cpu;

int main() {
    constexpr int H = 64, experts = 8, top = 4;
    cpu::NativeFmt fmt{};
    fmt.n_ff = H;
    fmt.n_embd = H;
    fmt.gu_row = fmt.d_row = 64;
    fmt.up_off = H * fmt.gu_row;
    fmt.down_off = 2 * fmt.up_off;
    std::vector<uint8_t> blob(fmt.down_off + H * fmt.d_row, 3);
    std::array<uint16_t, experts * H> router{};
    std::array<float, H> input{};
    std::array<int32_t, experts> residency;
    std::array<int, top> expected{}, selected{};
    std::atomic<int> seen{0};
    for (int e = 0; e < experts; ++e) router[e * H] = uint16_t(0x3f80 + e);
    input[0] = 1.0f;

    for (int workers : {2, 3, 5}) for (bool host : {false, true}) {
        cpu::ExpertPool pool(workers, false, host);
        pool.set_static_slices(true);
        if (!pool.static_slices()) return 1;

        cpu::ExpertPool::L3Prefetch q;
        q.router = router.data();
        q.n_embd = H;
        q.n_expert = experts;
        q.nt = 1;
        q.k = experts;
        q.top = top;
        q.fmt = fmt;
        q.blob = [&](int e) -> const uint8_t* {
            const int slot = seen.fetch_add(1, std::memory_order_relaxed);
            if (slot < top) selected[slot] = e;
            return e == 6 ? nullptr : blob.data();
        };

        for (int lap = 0; lap < 24; ++lap) {
            residency.fill(-1);
            std::fill_n(residency.end() - (lap % 4), lap % 4, 0);
            for (int j = 0; j < top; ++j) expected[j] = experts - 1 - lap % 4 - j;
            selected.fill(-1);
            seen.store(0, std::memory_order_relaxed);
            pool.prefetch_next(q, input.data(), residency.data());
            if ((lap & 1) != 0) {
                residency.fill(0);
                pool.prefetch_next(q, input.data(), residency.data());
                const int at_cancel = seen.load();
                for (int i = 0; i < 20; ++i) std::this_thread::yield();
                if (seen.load() != at_cancel) {
                    std::fprintf(stderr, "late lookup after cancelled prefetch\n");
                    return 1;
                }
                continue;
            }
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(4);
            while (seen.load(std::memory_order_relaxed) < top && std::chrono::steady_clock::now() < deadline)
                std::this_thread::yield();
            residency.fill(0);
            pool.prefetch_next(q, input.data(), residency.data());  // parks the previous batch, no new worker lookup
            if (seen.load() != top || selected != expected) {
                std::fprintf(stderr, "L3 picks or publication count mismatch: workers=%d host=%d round=%d count=%d\n",
                             workers, host, lap, seen.load());
                return 1;
            }
        }
    }
    std::puts("pool_l3_prefetch_test: 72 real worker selections and 72 immediate cancellations passed");
    return 0;
}
