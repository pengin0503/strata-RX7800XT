// Target-only test. No fallback kernel, fake device, or skipped activation.
#include "../head_fixture.hpp"
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::kernels {
void compare_split_parts(const float*, int, int, int, void*, void*, void*);
}
namespace k = strata::kernels;
#define HIP_OK(call) do { const auto rc = (call); if (rc != hipSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #call, hipGetErrorString(rc)); std::exit(1); } } while (0)
#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "failed line %d: %s\n", __LINE__, #expr); std::exit(1); } } while (0)

namespace {
struct Output {
    int32_t ids[16];
    uint32_t flags[16 * k::kNonfiniteBlocks];
};
struct Mapped {
    Output *cpu, *gpu;
    Mapped() {
        HIP_OK(hipHostMalloc((void**) &cpu, sizeof(Output), hipHostMallocMapped));
        HIP_OK(hipHostGetDevicePointer((void**) &gpu, cpu, 0));
    }
    ~Mapped() { HIP_OK(hipHostFree(cpu)); }
};

void check_parts(float* logits, int rows, int n, int top, hipStream_t stream) {
    const size_t words = size_t(rows) * ((n + 4095) / 4096) * top * 2;
    const size_t bytes = words * sizeof(int32_t);
    std::vector<int32_t> a(words), b(words);
    void *generic, *plain;
    HIP_OK(hipMalloc(&generic, bytes));
    HIP_OK(hipMalloc(&plain, bytes));
    HIP_OK(hipMemsetAsync(generic, 0xaa, bytes, stream));
    HIP_OK(hipMemsetAsync(plain, 0x55, bytes, stream));
    k::compare_split_parts(logits, rows, n, top, generic, plain, stream);
    HIP_OK(hipStreamSynchronize(stream));
    HIP_OK(hipMemcpy(a.data(), generic, bytes, hipMemcpyDeviceToHost));
    HIP_OK(hipMemcpy(b.data(), plain, bytes, hipMemcpyDeviceToHost));
    CHECK(a == b);
    HIP_OK(hipFree(generic));
    HIP_OK(hipFree(plain));
}

void run(int rows, int n, hipStream_t stream) {
    std::printf("rows=%d vocab=%d\n", rows, n);
    std::vector<float> input(size_t(rows) * n);
    const size_t bytes = input.size() * sizeof(float);
    float* logits;
    void* scratch;
    Mapped old, fused;
    HIP_OK(hipMalloc((void**) &logits, bytes));
    HIP_OK(hipMalloc(&scratch, k::argmax_rows_scratch_bytes(rows)));
    HIP_OK(hipMemsetAsync(scratch, 0, k::argmax_rows_scratch_bytes(rows), stream));
    HIP_OK(hipStreamSynchronize(stream));

    hipGraph_t graph;
    hipGraphExec_t exec;
    HIP_OK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
    CHECK(k::try_guarded_argmax_rows(logits, rows, n, scratch, fused.gpu->ids, fused.gpu->flags, stream));
    HIP_OK(hipStreamEndCapture(stream, &graph));
    size_t count = 0;
    HIP_OK(hipGraphGetNodes(graph, nullptr, &count));
    CHECK(count == 1);
    HIP_OK(hipGraphInstantiateWithFlags(&exec, graph, 0));

    for (int replay = 0; replay < 5; ++replay) {
        for (int r = 0; r < rows; ++r) head_fixture::fill(input.data() + size_t(r) * n, n, replay, r);
        HIP_OK(hipMemcpy(logits, input.data(), bytes, hipMemcpyHostToDevice));
        std::memset(old.cpu, 0xaa, sizeof(Output));
        std::memset(fused.cpu, 0x55, sizeof(Output));
        k::argmax_rows(logits, rows, n, scratch, old.gpu->ids, stream);
        k::logits_nonfinite_rows(logits, rows, n, old.gpu->flags, stream);
        HIP_OK(hipGraphLaunch(exec, stream));
        HIP_OK(hipStreamSynchronize(stream));
        for (int r = 0; r < rows; ++r) {
            const auto expected = head_fixture::reference(input.data() + size_t(r) * n, n);
            for (auto* got : {old.cpu, fused.cpu}) {
                CHECK(got->ids[r] == expected.id);
                for (int b = 0; b < k::kNonfiniteBlocks; ++b)
                    CHECK(got->flags[r * k::kNonfiniteBlocks + b] == expected.flags[b]);
            }
        }
        if (n <= 262144)
            for (int top : {1, 20, 64}) check_parts(logits, rows, n, top, stream);
    }
    HIP_OK(hipGraphExecDestroy(exec));
    HIP_OK(hipGraphDestroy(graph));
    HIP_OK(hipFree(scratch));
    HIP_OK(hipFree(logits));
}
}  // namespace

int main() {
    int count = 0;
    const auto status = hipGetDeviceCount(&count);
    if (status == hipErrorNoDevice || (status == hipSuccess && count == 0)) {
        std::fprintf(stderr, "UNMEASURED: no HIP GPU\n");
        return 2;
    }
    HIP_OK(status);
    hipDeviceProp_t props{};
    HIP_OK(hipGetDeviceProperties(&props, 0));
    CHECK(std::strncmp(props.gcnArchName, "gfx1101", 7) == 0 && props.warpSize == 32);
    hipStream_t stream;
    HIP_OK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    for (int n : head_fixture::widths) {
        run(1, n, stream);
        run(16, n, stream);
    }
    HIP_OK(hipStreamDestroy(stream));
    std::puts("guarded graph replay and raw split pairs OK");
}
