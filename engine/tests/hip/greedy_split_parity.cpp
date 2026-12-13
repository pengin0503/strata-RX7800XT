// Exercise the public sampler, including the opt-in gate and fallback paths.
// No model or default change. The dispatch count exists only in HeadChecks.
#include "../head_fixture.hpp"
#include "strata/kernels/greedy_split.hpp"
#include "strata/kernels/sampler.hpp"
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::kernels { unsigned greedy_split_launches(); }
namespace k = strata::kernels;

#define HIP_OK(call) do { const auto rc = (call); if (rc != hipSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #call, hipGetErrorString(rc)); std::exit(1); } } while (0)
#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "failed line %d: %s\n", __LINE__, #expr); std::exit(1); } } while (0)

namespace {
void run(int rows, int n, hipStream_t stream, bool enabled) {
    const auto bytes = size_t(rows) * n * sizeof(float);
    std::vector<float> input(size_t(rows) * n);
    std::vector<int> result(rows + 2);
    float* logits;
    int* ids;
    HIP_OK(hipMalloc((void**) &logits, bytes));
    HIP_OK(hipMalloc((void**) &ids, result.size() * sizeof(int)));

    const bool expect = enabled && rows <= 64 && n > 4096 && n <= 262144;
    for (int replay = 0; replay < 5; ++replay) {
        k::SamplerParams p;
        p.greedy = (replay % 2 == 0);
        if (!p.greedy) p.temperature = 0;
        for (int r = 0; r < rows; ++r) head_fixture::fill(input.data() + size_t(r) * n, n, replay, r);
        HIP_OK(hipMemcpy(logits, input.data(), bytes, hipMemcpyHostToDevice));
        HIP_OK(hipMemsetAsync(ids, 0x5a, result.size() * sizeof(int), stream));
        const unsigned before = k::greedy_split_launches();
        k::sample_tokens(logits, rows, n, nullptr, 0, p, ids + 1, stream);
        CHECK(k::greedy_split_launches() == before + unsigned(expect));
        HIP_OK(hipStreamSynchronize(stream));
        HIP_OK(hipMemcpy(result.data(), ids, result.size() * sizeof(int), hipMemcpyDeviceToHost));
        CHECK(result.front() == 0x5a5a5a5a && result.back() == 0x5a5a5a5a);
        for (int r = 0; r < rows; ++r)
            CHECK(result[r + 1] == head_fixture::reference(input.data() + size_t(r) * n, n).id);
    }
    HIP_OK(hipFree(ids));
    HIP_OK(hipFree(logits));
}

void fallbacks(hipStream_t stream) {
    constexpr int n = 8193;
    const unsigned before = k::greedy_split_launches();
    std::vector<float> input(n, 0.f);
    int winner = n - 1;
    input[winner] = 10;
    input[5] = 8;
    float* logits;
    int* ids;
    HIP_OK(hipMalloc((void**) &logits, 2 * n * sizeof(float)));
    HIP_OK(hipMalloc((void**) &ids, 2 * sizeof(int)));
    HIP_OK(hipMemcpy(logits, input.data(), n * sizeof(float), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(ids + 1, &winner, sizeof(int), hipMemcpyHostToDevice));
    std::fill(input.begin(), input.end(), 0.f);
    input[6] = 11;
    HIP_OK(hipMemcpy(logits + n, input.data(), n * sizeof(float), hipMemcpyHostToDevice));

    auto verify = [&](int expected) {
        int id = -1;
        HIP_OK(hipStreamSynchronize(stream));
        HIP_OK(hipMemcpy(&id, ids, sizeof(int), hipMemcpyDeviceToHost));
        CHECK(id == expected && k::greedy_split_launches() == before);
        HIP_OK(hipMemset(ids, 0xff, sizeof(int)));
    };
    k::SamplerParams p;
    p.greedy = true;
    k::sample_tokens(logits, 1, n, nullptr, 0, p, ids, nullptr);
    verify(winner);

    hipGraph_t graph;
    hipGraphExec_t exec;
    HIP_OK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    k::sample_tokens(logits, 1, n, nullptr, 0, p, ids, stream);
    HIP_OK(hipStreamEndCapture(stream, &graph));
    size_t nodes = 0;
    HIP_OK(hipGraphGetNodes(graph, nullptr, &nodes));
    CHECK(nodes == 1);
    HIP_OK(hipGraphInstantiateWithFlags(&exec, graph, 0));
    HIP_OK(hipGraphLaunch(exec, stream));
    verify(winner);
    HIP_OK(hipGraphExecDestroy(exec));
    HIP_OK(hipGraphDestroy(graph));

    p.logit_bias = logits + n;
    k::sample_tokens(logits, 1, n, nullptr, 0, p, ids, stream);
    verify(6);
    p.logit_bias = nullptr;
    p.penalty_last_n = 1;
    p.penalty_repeat = 2.f;
    k::sample_tokens(logits, 1, n, ids + 1, 1, p, ids, stream);
    verify(5);
    HIP_OK(hipFree(ids));
    HIP_OK(hipFree(logits));
}
} // namespace

int main(int argc, char** argv) {
    CHECK(argc == 2);
    const bool enabled = std::strcmp(argv[1], "1") == 0;
    int count = 0;
    const auto status = hipGetDeviceCount(&count);
    if (status == hipErrorNoDevice || (status == hipSuccess && !count)) {
        std::fprintf(stderr, "UNMEASURED: no HIP GPU\n");
        return 2;
    }
    HIP_OK(status);
    hipDeviceProp_t prop{};
    HIP_OK(hipGetDeviceProperties(&prop, 0));
    CHECK(k::greedy_split::device(prop.gcnArchName, prop.warpSize));
    hipStream_t stream;
    HIP_OK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    fallbacks(stream);
    for (int n : head_fixture::widths) {
        run(1, n, stream, enabled);
        run(4, n, stream, enabled);
    }
    run(16, 95324, stream, enabled);
    run(64, 262144, stream, enabled);
    run(65, 4097, stream, enabled);
    fallbacks(stream);
    HIP_OK(hipStreamDestroy(stream));
    std::printf("greedy split launches: %u\n", k::greedy_split_launches());
}
