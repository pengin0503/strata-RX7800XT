// Device-only parity. Capture both real dispatches, verify that the
// state kernel changed, then vary the kept prefix *without* recapturing.
#include "strata/kernels/verify_kernels.hpp"
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace k = strata::kernels;
#define HIP_OK(call) do { const auto rc = (call); if (rc != hipSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #call, hipGetErrorString(rc)); std::exit(1); } } while (0)
#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "failed line %d: %s\n", __LINE__, #expr); std::exit(1); } } while (0)

namespace {
struct Buffer {
    float* p;
    explicit Buffer(size_t count, unsigned seed) {
        std::vector<float> data(count);
        for (auto& v : data) {
            seed = 1664525u * seed + 1013904223u;
            v = float(int(seed >> 22) - 512) / 8192;
        }
        HIP_OK(hipMalloc((void**) &p, count * sizeof(float)));
        HIP_OK(hipMemcpy(p, data.data(), count * sizeof(float), hipMemcpyHostToDevice));
    }
    ~Buffer() { HIP_OK(hipFree(p)); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

struct Capture {
    hipGraph_t graph{};
    hipGraphExec_t exec{};
    void *step = nullptr, *conv = nullptr;
    void finish(hipStream_t stream, int layers, int hv) {
        HIP_OK(hipStreamEndCapture(stream, &graph));
        size_t count = 0;
        HIP_OK(hipGraphGetNodes(graph, nullptr, &count));
        CHECK(count == (layers > 1 ? 2u : 1u));
        hipGraphNode_t nodes[2];
        HIP_OK(hipGraphGetNodes(graph, nodes, &count));
        for (size_t i = 0; i < count; ++i) {
            hipKernelNodeParams p{};
            HIP_OK(hipGraphKernelNodeGetParams(nodes[i], &p));
            CHECK(p.func != nullptr);
            if (p.blockDim.x == 32 && p.blockDim.y == 4) {
                CHECK(p.gridDim.x == unsigned(hv) && p.gridDim.y == 4 && p.gridDim.z == unsigned(layers));
                step = p.func;
            } else {
                CHECK(layers > 1 && p.blockDim.x == 256);
                conv = p.func;
            }
        }
        CHECK(step && (layers == 1 || conv));
        HIP_OK(hipGraphInstantiateWithFlags(&exec, graph, 0));
    }
    ~Capture() {
        HIP_OK(hipGraphExecDestroy(exec));
        HIP_OK(hipGraphDestroy(graph));
    }
};

void run(int hk, int hv, int layers, int t, hipStream_t stream) {
    std::printf("hk=%d hv=%d layers=%d T=%d\n", hk, hv, layers, t);
    const int c = 128 * (2 * hk + hv);
    // Deliberately different padding between layers, including after conv.
    const int state = 128 * hv * 128, conv = state + 13, stride = conv + 3 * c + 29;
    const int hs = t * c + 31, qs = t * c + 53, gb = t * hv + 17;
    const int count = stride * layers;
    const size_t bytes = count * sizeof(float);
    Buffer h(hs * layers, 1), qkv(qs * layers, 11), gate(gb * layers, 12), beta(gb * layers, 3);
    Buffer initial(count, 19), a(count, 41), b(count, 57);
    Buffer z(128 * hv * t, 63), gamma(128, 67), y(128 * hv * t, 71);
    int32_t* keep;
    HIP_OK(hipMalloc((void**) &keep, sizeof(int32_t)));
    Capture legacy, rolling;
    for (bool enabled : {false, true}) {
        CHECK(setenv("STRATA_GDN_ROLLING_COMMIT", enabled ? "1" : "0", 1) == 0);
        float* out = enabled ? b.p : a.p;
        HIP_OK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
        if (layers > 1) {
            CHECK(k::gdn_commit_layers(out, stride, conv, qkv.p, qs, h.p, hs, gate.p, beta.p, gb,
                                       c, hk, hv, t, layers, keep, stream));
        } else {
            k::gdn_step_norm_multi(out, h.p, c, gate.p, beta.p, z.p, gamma.p, 1e-6f, y.p, hk, hv, t, keep, stream, t);
        }
        (enabled ? rolling : legacy).finish(stream, layers, hv);
    }
    CHECK(legacy.step != rolling.step && legacy.conv == rolling.conv);
    std::vector<float> orig(count), left(count), right(count);
    HIP_OK(hipMemcpy(orig.data(), initial.p, bytes, hipMemcpyDeviceToHost));
    // Replay with dirty counters from the previous length, including a
    // final zero-row no-op after a full window.
    for (int n = 0; n <= t + 1; ++n) {
        const int32_t take = n > t ? 0 : n;
        HIP_OK(hipMemcpy(keep, &take, sizeof(take), hipMemcpyHostToDevice));
        HIP_OK(hipMemcpyAsync(a.p, initial.p, bytes, hipMemcpyDeviceToDevice, stream));
        HIP_OK(hipMemcpyAsync(b.p, initial.p, bytes, hipMemcpyDeviceToDevice, stream));
        HIP_OK(hipGraphLaunch(legacy.exec, stream));
        HIP_OK(hipGraphLaunch(rolling.exec, stream));
        HIP_OK(hipStreamSynchronize(stream));
        HIP_OK(hipMemcpy(left.data(), a.p, bytes, hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(right.data(), b.p, bytes, hipMemcpyDeviceToHost));
        if (std::memcmp(left.data(), right.data(), bytes) != 0) {
            for (int i = 0; i < count; ++i) {
                if (std::memcmp(&left[i], &right[i], sizeof(float)) == 0) continue;
                std::fprintf(stderr, "keep=%d first mismatch word=%d legacy=%a rolling=%a\n", take, i, left[i], right[i]);
                std::exit(1);
            }
        }
        for (int layer = 0; layer < layers; ++layer) {
            const int base = layer * stride;
            CHECK((std::memcmp(&orig[base], &right[base], state * sizeof(float)) != 0) == (take > 0));
            for (int j = state; j < stride; ++j)
                if (!take || layers == 1 || j < conv || j >= conv + 3 * c)
                    CHECK(orig[base + j] == right[base + j]);
        }
    }
    HIP_OK(hipFree(keep));
}
}  // namespace

int main(int argc, char** argv) {
    CHECK(argc == 2);
    const bool layers = std::strcmp(argv[1], "layers") == 0;
    const bool split = std::strcmp(argv[1], "split") == 0;
    CHECK(layers || split || std::strcmp(argv[1], "step") == 0);
    CHECK(setenv("STRATA_GDN_SPLIT", split ? "1" : "0", 1) == 0);
    CHECK(setenv("STRATA_GDN_COMMIT_SPLIT", "1", 1) == 0);
    CHECK(setenv("STRATA_DBG_GDN", "0", 1) == 0);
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
    run(1, 1, layers ? 3 : 1, 1, stream);
    run(2, 6, layers ? 3 : 1, 8, stream);
    run(16, 32, layers ? 2 : 1, 9, stream);
    run(16, 48, layers ? 2 : 1, 16, stream);
    HIP_OK(hipStreamDestroy(stream));
    std::puts("rolling GDN commit: all kept prefixes bitwise equal");
}
