// Model-free replay of the actual 256 x 8 HIP router followed by T1-5.
#include <hip/hip_runtime.h>
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/native_router.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>

#define CHECK(expr) do { const auto rc = (expr); if (rc != hipSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #expr, hipGetErrorString(rc)); return 1; } } while (0)

int main() {
    int count = 0;
    const auto status = hipGetDeviceCount(&count);
    if (status == hipErrorNoDevice || (status == hipSuccess && count == 0)) return 77;
    CHECK(status);
    hipDeviceProp_t props{};
    CHECK(hipGetDeviceProperties(&props, 0));
    if (!strata::kernels::gfx_arch_is(props.gcnArchName, "gfx1101")) return 77;

    struct Rows {
        float logits[2][256], weights[2][8];
        int32_t ids[2][8], res[256];
        unsigned long long stats[4];
    };
    Rows* d = nullptr;
    CHECK(hipMalloc((void**) &d, sizeof(Rows)));
    hipStream_t stream;
    hipGraph_t graph;
    hipGraphExec_t exec;
    CHECK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
    strata::kernels::native_router_topk(d->logits[0], d->ids[0], d->weights[0], 256, 8, 2, stream);
    strata::kernels::native_swift_route_resident(d->logits[0], d->ids[0], d->weights[0], d->res,
                                                 2, .125f, d->stats, stream);
    CHECK(hipStreamEndCapture(stream, &graph));
    CHECK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    for (int pass = 0; pass < 3; ++pass) {
        Rows h{};
        for (int i = 0; i < 256; ++i) {
            h.res[i] = pass == 0 || (pass == 1 && i != 0 && i != 6 && i != 7) ? i : -1;
            h.logits[0][i] = h.logits[1][i] = i < 8 ? 0.f : -3.f;
        }
        h.logits[0][8] = std::numeric_limits<float>::quiet_NaN();
        for (int i : {9, 32, 64}) h.logits[0][i] = -.125f; // tie across lanes
        h.logits[1][9] = -.25f; // below margin: leave all eight unchanged
        CHECK(hipMemcpy(d, &h, sizeof(h), hipMemcpyHostToDevice));
        CHECK(hipGraphLaunch(exec, stream));
        CHECK(hipStreamSynchronize(stream));
        CHECK(hipMemcpy(&h, d, sizeof(h), hipMemcpyDeviceToHost));
        const unsigned long long swaps = pass == 1 ? 2 : 0;
        const unsigned long long before = pass == 0 ? 0 : pass == 1 ? 6 : 16;
        if (h.stats[0] != (pass == 0 ? 0u : 4u) || h.stats[1] != swaps ||
            h.stats[2] != before || h.stats[3] != before - swaps) return 2;
        for (int t = 0; t < 2; ++t) {
            const bool changed = pass == 1 && t == 0;
            const float last = changed ? std::exp(-.125f) : 1.f;
            for (int r = 0; r < 8; ++r) {
                const int expected = changed && r >= 6 ? (r == 6 ? 9 : 32) : r;
                const float w = (r < 6 ? 1.f : last) / (6 + 2 * last);
                if (h.ids[t][r] != expected || !(std::abs(h.weights[t][r] - w) < 1e-6f)) return 3;
            }
        }
    }
    CHECK(hipGraphExecDestroy(exec));
    CHECK(hipGraphDestroy(graph));
    CHECK(hipStreamDestroy(stream));
    CHECK(hipFree(d));
    std::puts("Swift resident routing: 3 graph replays passed");
}
