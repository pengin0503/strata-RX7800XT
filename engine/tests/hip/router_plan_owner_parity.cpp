// Verify actual fused router and resident-plan outputs with two overlapping
// graph streams whose plan addresses deliberately collided in the old hash.
#include <hip/hip_runtime.h>

#include "strata/kernels/router_top10.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#define HIP_CHECK(call) do {                                              \
    const hipError_t status = (call);                                      \
    if (status != hipSuccess) {                                            \
        std::fprintf(stderr, "%s: %s\n", #call, hipGetErrorString(status));  \
        return 2;                                                          \
    }                                                                      \
} while (false)

namespace k = strata::kernels;

int main() {
    constexpr int ne = 256, top = 8, cap = 8 * top;
    constexpr int plan_words = 1024, stride = 4096;  // old hash repeats each 16 KiB
    constexpr int width[2] = {3, 8};
    int devices = 0;
    const auto count = hipGetDeviceCount(&devices);
    if (count == hipErrorNoDevice || (count == hipSuccess && devices == 0)) return 77;
    HIP_CHECK(count);
    hipDeviceProp_t prop{};
    HIP_CHECK(hipGetDeviceProperties(&prop, 0));
    if (std::strncmp(prop.gcnArchName, "gfx1101", 7) != 0 || prop.warpSize != 32) return 77;
    for (const char* name : {"STRATA_HIP_ROUTER_OLD", "STRATA_HIP_ROUTER_LOGIT_FIRST", "STRATA_HIP_ROUTER_FAST_EXP",
                             "STRATA_MOE_DECOUPLED_K1", "STRATA_MOE_DECOUPLED_K2"})
        if (unsetenv(name) != 0) return 2;

    int32_t *plans = nullptr, *reference = nullptr, *res = nullptr, *ids[2]{}, *id_ref = nullptr;
    float *logits[2]{}, *weights[2]{}, *w_ref = nullptr;
    uint32_t *arrivals = nullptr, *err = nullptr;
    uint8_t* bank = nullptr;
    HIP_CHECK(hipMalloc(&plans, 2 * stride * sizeof(int32_t)));
    HIP_CHECK(hipMalloc(&reference, plan_words * sizeof(int32_t)));
    HIP_CHECK(hipMalloc(&arrivals, 2 * sizeof(uint32_t)));
    HIP_CHECK(hipMalloc(&err, 2 * sizeof(uint32_t)));
    HIP_CHECK(hipMalloc(&res, ne * sizeof(int32_t)));
    HIP_CHECK(hipMalloc(&bank, ne));
    HIP_CHECK(hipMalloc(&id_ref, cap * sizeof(int32_t)));
    HIP_CHECK(hipMalloc(&w_ref, cap * sizeof(float)));
    HIP_CHECK(hipMemset(arrivals, 0, 2 * sizeof(uint32_t)));
    HIP_CHECK(hipMemset(err, 0, 2 * sizeof(uint32_t)));
    std::array<int32_t, ne> resident{};
    for (int i = 0; i < ne; ++i) resident[i] = ne - i - 1;
    HIP_CHECK(hipMemcpy(res, resident.data(), sizeof(resident), hipMemcpyHostToDevice));
    std::array<std::array<int32_t, plan_words>, 2> expected{};
    std::array<std::array<int, cap>, 2> expected_ids{};
    std::array<std::array<float, cap>, 2> expected_weights{};
    hipStream_t streams[2]{};
    hipGraph_t graph[2]{};
    hipGraphExec_t exec[2]{};

    for (int i = 0; i < 2; ++i) {
        const int t = width[i], n = t * top;
        std::array<float, 8 * ne> input{};
        for (int r = 0; r < t; ++r)
            for (int e = 0; e < ne; ++e)
                input[r * ne + e] = r == 1 ? -INFINITY :
                    (r == 2 ? (e < 7 ? 1.f : (e == 7 ? 0.f : (e == 8 ? 1.e-8f : -5.f))) :
                     (float)((e * 13 + (r + i) * 19) % 111 - 32) * 0.125f);
        HIP_CHECK(hipMalloc(&logits[i], t * ne * sizeof(float)));
        HIP_CHECK(hipMalloc(&ids[i], n * sizeof(int)));
        HIP_CHECK(hipMalloc(&weights[i], n * sizeof(float)));
        HIP_CHECK(hipMemcpy(logits[i], input.data(), t * ne * sizeof(float), hipMemcpyHostToDevice));
        k::router_top10(logits[i], t, ne, top, id_ref, w_ref, nullptr);
        HIP_CHECK(hipMemset(reference, 0x5a, sizeof(expected[i])));
        k::resident_plan(id_ref, n, top, res, ne, bank, nullptr, 1, reference, cap, nullptr, 0, nullptr, err + i);
        HIP_CHECK(hipMemcpy(expected[i].data(), reference, sizeof(expected[i]), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(expected_ids[i].data(), id_ref, n * sizeof(int), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(expected_weights[i].data(), w_ref, n * sizeof(float), hipMemcpyDeviceToHost));
        if (k::router_top10_resident_plan(logits[i], t, ne, top, ids[i], weights[i], res, bank,
                                         nullptr, 1, plans + i * stride, cap, err + i, nullptr, nullptr))
            return 1;  // fail closed when the workspace is missing
        HIP_CHECK(hipStreamCreateWithFlags(&streams[i], hipStreamNonBlocking));
        HIP_CHECK(hipStreamBeginCapture(streams[i], hipStreamCaptureModeGlobal));
        HIP_CHECK(hipMemsetAsync(plans + i * stride, 0x5a, sizeof(expected[i]), streams[i]));
        if (!k::router_top10_resident_plan(logits[i], t, ne, top, ids[i], weights[i], res, bank,
                                          nullptr, 1, plans + i * stride, cap, err + i, arrivals + i, streams[i]))
            return 1;
        HIP_CHECK(hipStreamEndCapture(streams[i], &graph[i]));
        HIP_CHECK(hipGraphInstantiate(&exec[i], graph[i], nullptr, nullptr, 0));
    }
    for (unsigned rep = 0; rep < 128; ++rep) {
        HIP_CHECK(hipGraphLaunch(exec[rep & 1], streams[rep & 1]));
        HIP_CHECK(hipGraphLaunch(exec[1 - (rep & 1)], streams[1 - (rep & 1)]));
    }
    for (int i = 0; i < 2; ++i) {
        const int n = width[i] * top;
        HIP_CHECK(hipStreamSynchronize(streams[i]));
        std::array<int32_t, plan_words> got{};
        std::array<int, cap> got_ids{};
        std::array<float, cap> got_w{};
        uint32_t word = 1, error = 1;
        HIP_CHECK(hipMemcpy(got.data(), plans + i * stride, sizeof(got), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(got_ids.data(), ids[i], n * sizeof(int), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(got_w.data(), weights[i], n * sizeof(float), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(&word, arrivals + i, sizeof(word), hipMemcpyDeviceToHost));
        HIP_CHECK(hipMemcpy(&error, err + i, sizeof(error), hipMemcpyDeviceToHost));
        if (word != 0 || error != 0 || got != expected[i] ||
            std::memcmp(got_ids.data(), expected_ids[i].data(), n * sizeof(int)) != 0 ||
            std::memcmp(got_w.data(), expected_weights[i].data(), n * sizeof(float)) != 0) {
            std::fprintf(stderr, "router plan differs or did not reset (stream %d)\n", i);
            return 1;
        }
        HIP_CHECK(hipGraphExecDestroy(exec[i]));
        HIP_CHECK(hipGraphDestroy(graph[i]));
        HIP_CHECK(hipStreamDestroy(streams[i]));
        HIP_CHECK(hipFree(logits[i]));
        HIP_CHECK(hipFree(ids[i]));
        HIP_CHECK(hipFree(weights[i]));
    }
    HIP_CHECK(hipFree(w_ref)); HIP_CHECK(hipFree(id_ref)); HIP_CHECK(hipFree(bank));
    HIP_CHECK(hipFree(res)); HIP_CHECK(hipFree(err)); HIP_CHECK(hipFree(arrivals));
    HIP_CHECK(hipFree(reference)); HIP_CHECK(hipFree(plans));
    std::puts("router plan T=3 and T=8: two isolated graph streams, exact IDs, weights and resident plan");
}
