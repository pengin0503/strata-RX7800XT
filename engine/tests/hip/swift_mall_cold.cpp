// Reuse one graph across actual hit-plan changes and consecutive doorbell epochs.
#include <hip/hip_runtime.h>
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/swift_mall_cold.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#define CHECK(expr) do { const auto rc = (expr); if (rc != hipSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #expr, hipGetErrorString(rc)); return 1; } } while (0)

int main() {
    namespace mall = strata::kernels::swift_mall;
    int devices = 0;
    const auto status = hipGetDeviceCount(&devices);
    if (status == hipErrorNoDevice || (status == hipSuccess && !devices)) return 77;
    CHECK(status);
    hipDeviceProp_t props{};
    CHECK(hipGetDeviceProperties(&props, 0));
    if (!strata::kernels::gfx_arch_is(props.gcnArchName, "gfx1101")) return 77;
#ifdef _WIN32
    return 77;
#else
    if (setenv("STRATA_L2_PF_BLOCKS", "8", 1)) return 1;
#endif
    constexpr int cap = strata::kernels::kVerifyMaxT * 8;
    constexpr int rows = 3 * 8;
    struct Data {
        int32_t ids[cap], res[256];
        alignas(8) int32_t plan[8 * cap + 16];
        uint8_t cache[256 * 16];
        alignas(128) uint8_t weights[16384 + 16];  // 129 lines: only CTAs 0 and 1 own work
        unsigned long long stats[mall::count];
    };
    Data* d = nullptr;
    CHECK(hipMalloc((void**) &d, sizeof(Data)));
    uint32_t *done = nullptr, *mapped = nullptr;
    CHECK(hipHostMalloc((void**) &done, 64, hipHostMallocMapped));
    CHECK(hipHostGetDevicePointer((void**) &mapped, done, 0));
    hipStream_t s, side;
    hipEvent_t fork, join;
    CHECK(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
    CHECK(hipStreamCreateWithFlags(&side, hipStreamNonBlocking));
    CHECK(hipEventCreateWithFlags(&fork, hipEventDisableTiming));
    CHECK(hipEventCreateWithFlags(&join, hipEventDisableTiming));
    strata::kernels::L2PrefetchSet ranges{};
    ranges.add(d->weights, sizeof(d->weights));
    hipGraph_t graph;
    hipGraphExec_t exec;
    CHECK(hipStreamBeginCapture(s, hipStreamCaptureModeThreadLocal));
    strata::kernels::resident_hits_plan(d->ids, rows, 8, d->res, 256, d->cache, nullptr, 16, d->plan, cap, s);
    CHECK(hipEventRecord(fork, s));
    CHECK(hipStreamWaitEvent(side, fork, 0));
    strata::kernels::swift_mall_prefetch(ranges, d->plan + 1, rows, mapped, 2, d->stats, side);
    CHECK(hipEventRecord(join, side));
    CHECK(hipStreamWaitEvent(s, join, 0));
    CHECK(hipStreamEndCapture(s, &graph));
    CHECK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    struct Replay { int misses; uint32_t flag; mall::Decision expect; };
    const Replay cases[] = {{0, 1, mall::resident}, {1, 2, mall::ready}, {1, 0, mall::touched},
                            {rows, 1, mall::touched}, {rows, 0xffffffffu, mall::ready}, {0, 0, mall::resident}};
    for (const auto& pass : cases) {
        Data in{}, out{};
        for (int i = 0; i < rows; ++i) in.ids[i] = i;
        for (int i = 0; i < 256; ++i) in.res[i] = i < pass.misses ? -1 : i;
        std::memset(in.weights, 0x57, sizeof(in.weights));
        CHECK(hipMemcpy(d, &in, sizeof(in), hipMemcpyHostToDevice));
        *static_cast<volatile uint32_t*>(done) = pass.flag;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        CHECK(hipGraphLaunch(exec, s));
        CHECK(hipStreamSynchronize(s));
        CHECK(hipMemcpy(&out, d, sizeof(out), hipMemcpyDeviceToHost));
        if (out.plan[1] != rows - pass.misses || std::memcmp(out.weights, in.weights, sizeof(in.weights))) return 2;
        for (unsigned i = 0; i < mall::count; ++i)
            if (out.stats[i] != (i == pass.expect ? 2u : 0u)) return 3;
    }
    CHECK(hipGraphExecDestroy(exec));
    CHECK(hipGraphDestroy(graph));
    CHECK(hipEventDestroy(join));
    CHECK(hipEventDestroy(fork));
    CHECK(hipStreamDestroy(side));
    CHECK(hipStreamDestroy(s));
    CHECK(hipHostFree(done));
    CHECK(hipFree(d));
    return 0;
}
