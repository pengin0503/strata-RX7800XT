// Exercise the real gfx1101 graph on synthetic router outputs; no GGUF required.
#include <hip/hip_runtime.h>
#include "strata/core/device_hits_plan.hpp"
#include "strata/core/swift_mid_topk.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

#define CHECK(expr) do { const auto rc = (expr); if (rc != hipSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #expr, hipGetErrorString(rc)); return 1; } } while (0)

int main() {
    int count = 0;
    const auto status = hipGetDeviceCount(&count);
    if (status == hipErrorNoDevice || (status == hipSuccess && !count)) return 77;
    CHECK(status);
    hipDeviceProp_t props{};
    CHECK(hipGetDeviceProperties(&props, 0));
    if (!strata::kernels::gfx_arch_is(props.gcnArchName, "gfx1101")) return 77;
    constexpr int cap = strata::kernels::kVerifyMaxT * 8;
    struct Data {
        int32_t ids[cap], res[256];
        float w[cap];
        alignas(8) int32_t plan[8 * cap + 16];
        uint8_t cache[256 * 16];
    };
    Data *d = nullptr;
    CHECK(hipMalloc((void**) &d, sizeof(Data)));
    hipStream_t s;
    CHECK(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
    for (int n : {1, 4, strata::kernels::kVerifyMaxT}) {
        for (float mass : {0.f, .92f}) {
            hipGraph_t graph;
            hipGraphExec_t exec;
            CHECK(hipStreamBeginCapture(s, hipStreamCaptureModeThreadLocal));
            strata::kernels::swift_mid_hits_plan(d->ids, d->w, mass, n, d->res, d->cache, nullptr, 16, d->plan, cap, s);
            CHECK(hipStreamEndCapture(s, &graph));
            CHECK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            for (int pass = 0; pass < 3; ++pass) {
                Data in{}, out{};
                // All-hit, all-cold and mixed plans on the SAME captured graph.
                for (int e = 0; e < 256; ++e) in.res[e] = pass == 1 || (pass == 2 && e % 3 == 0) ? -1 : e;
                for (int t = 0; t < n; ++t)
                    for (int r = 0; r < 8; ++r) {
                        in.ids[8*t+r] = (t * 6 + r + pass) % 19;
                        in.w[8*t+r] = (t + pass) % 2 == 0 ? .125f : (r == 0 ? .93f : .01f);
                    }
                CHECK(hipMemcpy(d, &in, sizeof(in), hipMemcpyHostToDevice));
                CHECK(hipGraphLaunch(exec, s));
                CHECK(hipStreamSynchronize(s));
                CHECK(hipMemcpy(&out, d, sizeof(out), hipMemcpyDeviceToHost));
                if (std::memcmp(in.ids, out.ids, sizeof(in.ids))) return 2;
                for (int t = 0; t < n; ++t) strata::core::SwiftMidTopK{mass}.prune(in.w + t * 8);
                for (int i = 0; i < cap; ++i) {
                    if (!(std::abs(in.w[i] - out.w[i]) <= 1e-6f)) return 3;
                    if (strata::core::SwiftMidTopK::skip(in.w, i)) in.ids[i] = -1;
                }
                strata::core::build_device_hits_plan(in.ids, n * 8, 8, in.res, 256, (uintptr_t) d->cache, nullptr, 16, in.plan, cap);
                if (std::memcmp(in.plan, out.plan, sizeof(in.plan))) {
                    std::fprintf(stderr, "plan mismatch n=%d mass=%g pass=%d\n", n, (double) mass, pass);
                    return 4;
                }
            }
            CHECK(hipGraphExecDestroy(exec));
            CHECK(hipGraphDestroy(graph));
        }
    }
    CHECK(hipStreamDestroy(s));
    CHECK(hipFree(d));
    std::puts("Swift middle top-k: 18 graph replays passed");
    return 0;
}
