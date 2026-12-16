// One capture, changing host-resident sources and miss counts. No model needed.
#include <hip/hip_runtime.h>
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>

#define CHECK(expr) do { const auto rc = (expr); if (rc != hipSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #expr, hipGetErrorString(rc)); return 1; } } while (0)

int main() {
    using namespace strata::kernels;
    int count = 0;
    const auto status = hipGetDeviceCount(&count);
    if (status == hipErrorNoDevice || (status == hipSuccess && !count)) return 77;
    CHECK(status);
    hipDeviceProp_t props{};
    CHECK(hipGetDeviceProperties(&props, 0));
    if (!gfx_arch_is(props.gcnArchName, "gfx1101")) return 77;
    constexpr int cap = 16, bytes = 1204224;
    struct Plan {
        unsigned long long hits[cap], src[cap], alt[cap];
        int32_t n;
    };
    Plan* p = nullptr;
    uint8_t *input = nullptr, *alias = nullptr, *stage = nullptr;
    std::vector<uint8_t> expected(2 * cap * bytes + 32), output(expected.size());
    CHECK(hipMalloc((void**) &p, sizeof(Plan)));
    CHECK(hipMalloc((void**) &stage, expected.size()));
    CHECK(hipHostMalloc((void**) &input, cap * bytes, hipHostMallocMapped));
    CHECK(hipHostGetDevicePointer((void**) &alias, input, 0));
    hipStream_t s;
    CHECK(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
    hipGraph_t graph;
    hipGraphExec_t exec;
    if (fetch_blobs_rebased(p->src, &p->n, stage, bytes, p->alt, p->src, s) ||
        fetch_blobs_rebased(p->src, &p->n, stage, bytes + 16, p->alt, p->hits, s)) return 2;
    CHECK(hipStreamBeginCapture(s, hipStreamCaptureModeThreadLocal));
    if (!fetch_blobs_rebased(p->src, &p->n, stage + 16, bytes, p->alt, p->hits, s)) return 3;
    CHECK(hipStreamEndCapture(s, &graph));
    size_t nodes = 0;
    CHECK(hipGraphGetNodes(graph, nullptr, &nodes));
    if (nodes != 1) return 4;
    CHECK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    for (int n : {0, 1, 3, 16, 8, 0}) {
        Plan in{}, out{};
        in.n = n;
        std::fill(expected.begin(), expected.end(), 0xcd);
        for (int k = 0; k < cap; ++k) {
            in.hits[k] = 0xaaaaaaaa;
            if (k >= n) continue;
            const int row = n - 1 - k;
            const int dest = k % 3 == 1 ? 2 * cap - k - 1 : k;
            for (int i = 0; i < bytes; ++i) input[row * bytes + i] = (uint8_t) (row * 33 + n + i * 17 + i / 256);
            in.src[k] = (uintptr_t) (alias + row * bytes);
            if (dest != k) in.alt[k] = (uintptr_t) (stage + 16 + dest * bytes);
            std::memcpy(expected.data() + 16 + dest * bytes, input + row * bytes, bytes);
        }
        CHECK(hipMemcpyAsync(p, &in, sizeof(Plan), hipMemcpyHostToDevice, s));
        CHECK(hipMemsetAsync(stage, 0xcd, output.size(), s));
        CHECK(hipGraphLaunch(exec, s));
        CHECK(hipStreamSynchronize(s));
        CHECK(hipMemcpy(&out, p, sizeof(Plan), hipMemcpyDeviceToHost));
        CHECK(hipMemcpy(output.data(), stage, output.size(), hipMemcpyDeviceToHost));
        for (int k = 0; k < n; ++k)
            in.hits[k] = in.alt[k] ? in.alt[k] : (uintptr_t) (stage + 16 + k * bytes);
        if (in.n != out.n || std::memcmp(in.src, out.src, sizeof(in.src)) ||
            std::memcmp(in.alt, out.alt, sizeof(in.alt)) || std::memcmp(in.hits, out.hits, sizeof(in.hits)) ||
            output != expected) {
            std::fprintf(stderr, "fetch rebase mismatch n=%d\n", n);
            return 5;
        }
    }
    CHECK(hipGraphExecDestroy(exec));
    CHECK(hipGraphDestroy(graph));
    CHECK(hipStreamDestroy(s));
    CHECK(hipHostFree(input));
    CHECK(hipFree(stage));
    CHECK(hipFree(p));
    std::puts("fetch rebase: one node, six mapped host replays passed");
    return 0;
}
