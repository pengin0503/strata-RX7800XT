// No model required. Compare every packed result with the ordinary single-column
// ggml Q4_0 MMVQ on exactly the same Q8_1 bytes, including batch/graph replay.
#include "strata/kernels/mtp_q4_packed.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace k = strata::kernels;
namespace p = k::mtp_q4_packed;
#define HIP_OK(call) do { const auto rc = (call); if (rc != hipSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #call, hipGetErrorString(rc)); std::exit(1); } } while (0)

static void run(int rows, int cols, hipStream_t s) {
    std::mt19937 rng(123);
    std::vector<uint8_t> w(size_t(rows) * p::row_bytes), packed(w.size());
    for (int r = 0; r < rows; ++r) {
        auto* row = w.data() + size_t(r) * p::row_bytes;
        for (int b = 0; b < p::blocks; ++b) {
            // Finite positive and negative non-power-of-two FP16 scales.
            const uint16_t d = uint16_t((0x1800 + rng() % 0x2000) | (rng() & 0x8000));
            std::memcpy(row + b * 18, &d, 2);
            for (int i = 2; i < 18; ++i) row[b * 18 + i] = uint8_t(rng());
        }
        p::pack_row(row, packed.data() + size_t(r) * p::row_bytes);
    }
    std::vector<float> x(size_t(cols) * p::width);
    for (auto& v : x) v = float(int(rng() % 8192) - 4096) / 1024;
    std::vector<float> expected(size_t(rows) * cols), actual(expected.size());
    const size_t bytes = expected.size() * sizeof(float), stride = k::native_q8_1_bytes(p::width, 1);
    uint8_t *orig, *pw, *xq;
    float *dx, *ref, *result;
    HIP_OK(hipMalloc((void**) &orig, w.size()));
    HIP_OK(hipMalloc((void**) &pw, packed.size()));
    HIP_OK(hipMalloc((void**) &xq, stride * cols));
    HIP_OK(hipMalloc((void**) &dx, x.size() * sizeof(float)));
    HIP_OK(hipMalloc((void**) &ref, bytes));
    HIP_OK(hipMalloc((void**) &result, bytes));
    HIP_OK(hipMemcpyAsync(orig, w.data(), w.size(), hipMemcpyHostToDevice, s));
    HIP_OK(hipMemcpyAsync(pw, packed.data(), packed.size(), hipMemcpyHostToDevice, s));
    HIP_OK(hipMemcpyAsync(dx, x.data(), x.size() * sizeof(float), hipMemcpyHostToDevice, s));
    k::native_quantize_q8_1(dx, xq, p::width, cols, s);
    for (int c = 0; c < cols; ++c)
        k::native_q4_0_mmvq(orig, xq + c * stride, ref + c * rows, p::width, rows, 1, s);
    HIP_OK(hipStreamSynchronize(s));
    hipGraph_t graph;
    hipGraphExec_t exec;
    HIP_OK(hipStreamBeginCapture(s, hipStreamCaptureModeGlobal));
    p::project(pw, xq, result, rows, cols, s);
    HIP_OK(hipStreamEndCapture(s, &graph));
    HIP_OK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    HIP_OK(hipGraphLaunch(exec, s));
    HIP_OK(hipMemcpyAsync(expected.data(), ref, bytes, hipMemcpyDeviceToHost, s));
    HIP_OK(hipMemcpyAsync(actual.data(), result, bytes, hipMemcpyDeviceToHost, s));
    HIP_OK(hipStreamSynchronize(s));
    for (size_t i = 0; i < actual.size(); ++i) {
        if (std::memcmp(&expected[i], &actual[i], sizeof(float)) != 0) {
            std::fprintf(stderr, "rows=%d cols=%d index=%zu ref=%a packed=%a\n", rows, cols, i, expected[i], actual[i]);
            std::exit(1);
        }
    }
    HIP_OK(hipGraphExecDestroy(exec));
    HIP_OK(hipGraphDestroy(graph));
    HIP_OK(hipFree(orig));
    HIP_OK(hipFree(pw));
    HIP_OK(hipFree(xq));
    HIP_OK(hipFree(dx));
    HIP_OK(hipFree(ref));
    HIP_OK(hipFree(result));
    std::printf("Q4_0 parity rows=%d cols=%d PASS\n", rows, cols);
}

int main() {
    int count = 0;
    const auto count_rc = hipGetDeviceCount(&count);
    if (count_rc == hipErrorNoDevice || (count_rc == hipSuccess && count == 0)) return 77;
    HIP_OK(count_rc);
    hipDeviceProp_t prop{};
    HIP_OK(hipGetDeviceProperties(&prop, 0));
    if (!p::eligible("1", prop.gcnArchName, prop.warpSize, p::width, 95324, 1680)) return 77;
    hipStream_t stream;
    HIP_OK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    run(1, 1, stream);
    run(35, 3, stream);
    run(95324, 1, stream);
    HIP_OK(hipStreamDestroy(stream));
    return 0;
}
