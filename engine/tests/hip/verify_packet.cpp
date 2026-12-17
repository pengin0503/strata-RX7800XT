// Physical gfx1101 captured-replay check for the compact verifier packet.
#include "strata/kernels/elementwise.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static void check(cudaError_t v, const char* what) {
    if (v != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(v));
        std::exit(1);
    }
}

int main() {
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess || prop.warpSize != 32 ||
        std::strncmp(prop.gcnArchName, "gfx1101", 7) != 0 ||
        (prop.gcnArchName[7] && prop.gcnArchName[7] != ':')) return 77;
    constexpr int pitch = 16, step_off = pitch, pos_off = 5 * pitch, count = 27 * pitch;
    int32_t *host = nullptr, *alias = nullptr, *out = nullptr;
    cudaStream_t stream = nullptr;
    check(cudaHostAlloc((void**) &host, pos_off * sizeof(*host), cudaHostAllocMapped), "mapped packet");
    check(cudaHostGetDevicePointer((void**) &alias, host, 0), "map packet");
    check(cudaMalloc((void**) &out, count * sizeof(*out)), "output");
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
    std::vector<int32_t> got(count), want(count);
    for (int n : {1, 3, 8, 16}) for (bool token : {false, true}) {
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "capture");
        strata::kernels::copy_swift_verify_packet(n, pitch, token ? out : nullptr, alias,
                                                  out + step_off, alias + step_off, out + pos_off, stream);
        check(cudaStreamEndCapture(stream, &graph), "end capture");
        check(cudaGraphInstantiate(&exec, graph, 0), "instantiate");
        for (int turn = 0; turn < 3; ++turn) {
            std::fill(want.begin(), want.end(), -1);
            for (int t = 0; t < n; ++t) {
                const int32_t cell = turn * 8192 + (t % 2 ? t * 11 : 777 - t);
                host[t] = 129 + t + turn * 55;
                if (token) want[t] = host[t];
                for (int j = 0; j < 4; ++j)
                    want[step_off + t * 4 + j] = host[step_off + t * 4 + j] = cell + j + (j ? turn * 43 : 0);
                std::fill_n(want.data() + pos_off + t * 16, 16, cell);
                std::fill_n(want.data() + pos_off + pitch * 16 + t * 2, 2, cell);
                std::fill_n(want.data() + pos_off + pitch * 18 + t * 4, 4, cell);
            }
            check(cudaMemsetAsync(out, 0xff, count * sizeof(*out), stream), "poison");
            check(cudaGraphLaunch(exec, stream), "launch");
            check(cudaMemcpyAsync(got.data(), out, count * sizeof(*out), cudaMemcpyDeviceToHost, stream), "copy out");
            check(cudaStreamSynchronize(stream), "sync");
            if (got != want) { std::fprintf(stderr, "compact verifier packet mismatch\n"); return 1; }
        }
        check(cudaGraphExecDestroy(exec), "destroy exec");
        check(cudaGraphDestroy(graph), "destroy graph");
    }
    check(cudaStreamDestroy(stream), "destroy stream");
    check(cudaFree(out), "free output");
    check(cudaFreeHost(host), "free packet");
    std::puts("Swift packet verified: 24 captured graph replays");
}
