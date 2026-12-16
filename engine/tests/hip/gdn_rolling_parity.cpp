// Device-only parity. Capture both real dispatches, verify that the
// state kernel changed, then vary the kept prefix *without* recapturing.
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/gdn_commit_log.hpp"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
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
    void finish(hipStream_t stream, int layers, int hv, bool fused) {
        HIP_OK(hipStreamEndCapture(stream, &graph));
        size_t count = 0;
        HIP_OK(hipGraphGetNodes(graph, nullptr, &count));
        CHECK(count == (layers > 1 && !fused ? 2u : 1u));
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
        CHECK(step && ((conv != nullptr) == (layers > 1 && !fused)));
        HIP_OK(hipGraphInstantiateWithFlags(&exec, graph, 0));
    }
    ~Capture() {
        HIP_OK(hipGraphExecDestroy(exec));
        HIP_OK(hipGraphDestroy(graph));
    }
};

void run(int hk, int hv, int layers, int t, hipStream_t stream, bool fuse, bool oversized = false) {
    std::printf("hk=%d hv=%d layers=%d T=%d fuse=%d fallback=%d\n", hk, hv, layers, t, fuse, oversized);
    const int c = oversized ? 512 * hv + 1 : 128 * (2 * hk + hv);
    const bool fused = fuse && !oversized;
    // History fusion must be inert without rolling replay, even if requested.
    CHECK(setenv("STRATA_GDN_FUSE_HISTORY", fuse ? "1" : "0", 1) == 0);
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
        (enabled ? rolling : legacy).finish(stream, layers, hv, enabled && fused);
    }
    CHECK(legacy.step != rolling.step && (fused || legacy.conv == rolling.conv));
    std::vector<float> orig(count), left(count), right(count), source(qs * layers);
    HIP_OK(hipMemcpy(source.data(), qkv.p, source.size() * sizeof(float), hipMemcpyDeviceToHost));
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
            for (int j = state; j < stride; ++j) {
                float expected = orig[base + j];
                if (layers > 1 && j >= conv && j < conv + 3 * c) {
                    const int ch = (j - conv) / 3, src = take + (j - conv) % 3;
                    expected = src < 3 ? orig[base + conv + ch * 3 + src]
                                       : source[layer * qs + (src - 3) * c + ch];
                }
                CHECK(expected == right[base + j]);
            }
        }
    }
    HIP_OK(hipFree(keep));
}

// Optional synthetic all-layer graph latency. All three graphs use the
// same allocations and initial state. Time only the launch train, not the
// state reset, validation copies or the CPU prefix upload.
void benchmark(hipStream_t stream) {
    constexpr int hk = 16, hv = 48, layers = 16, t = 16;
    constexpr int c = 128 * (2 * hk + hv), conv = 128 * hv * 128, stride = conv + 3 * c;
    constexpr int hs = t * c, gb = t * hv;
    constexpr size_t words = stride * layers, bytes = words * sizeof(float);
    Buffer h(hs * layers, 1), qkv(hs * layers, 11), gate(gb * layers, 12), beta(gb * layers, 3);
    Buffer initial(words, 19), state(words, 41);
    int32_t* keep;
    HIP_OK(hipMalloc((void**) &keep, sizeof(int32_t)));
    Capture graphs[3];
    for (int mode = 0; mode < 3; ++mode) {
        CHECK(setenv("STRATA_GDN_ROLLING_COMMIT", mode == 0 ? "0" : "1", 1) == 0);
        CHECK(setenv("STRATA_GDN_FUSE_HISTORY", mode == 2 ? "1" : "0", 1) == 0);
        HIP_OK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
        CHECK(k::gdn_commit_layers(state.p, stride, conv, qkv.p, hs, h.p, hs, gate.p, beta.p, gb,
                                   c, hk, hv, t, layers, keep, stream));
        graphs[mode].finish(stream, layers, hv, mode == 2);
    }
    CHECK(graphs[0].conv == graphs[1].conv && graphs[0].step != graphs[1].step);
    CHECK(graphs[2].step != graphs[0].step && graphs[2].step != graphs[1].step);
    hipEvent_t start, stop;
    HIP_OK(hipEventCreate(&start));
    HIP_OK(hipEventCreate(&stop));
    constexpr int prefixes[] = {1, 2, 4, 8, 16};
    constexpr int trains = 9, launches = 16;
    float us[5][3][trains]{};
    std::vector<float> reference(words), result(words);
    for (int i = 0; i < 5; ++i) {
        HIP_OK(hipMemcpy(keep, &prefixes[i], sizeof(int32_t), hipMemcpyHostToDevice));
        // Warm up each graph once, then rotate ABC / BCA / CAB.
        for (int round = -1; round < trains; ++round) for (int slot = 0; slot < 3; ++slot) {
            const int mode = round < 0 ? slot : (round + slot) % 3;
            HIP_OK(hipMemcpyAsync(state.p, initial.p, bytes, hipMemcpyDeviceToDevice, stream));
            HIP_OK(hipEventRecord(start, stream));
            for (int j = 0; j < launches; ++j) HIP_OK(hipGraphLaunch(graphs[mode].exec, stream));
            HIP_OK(hipEventRecord(stop, stream));
            HIP_OK(hipEventSynchronize(stop));
            float elapsed = 0;
            HIP_OK(hipEventElapsedTime(&elapsed, start, stop));
            CHECK(std::isfinite(elapsed) && elapsed > 0);
            if (round >= 0) us[i][mode][round] = elapsed * 1000.f / launches;
            HIP_OK(hipMemcpy(result.data(), state.p, bytes, hipMemcpyDeviceToHost));
            if (round < 0 && mode == 0) {
                for (float x : result) CHECK(std::isfinite(x));
                reference = result;
            } else {
                CHECK(std::memcmp(result.data(), reference.data(), bytes) == 0);
            }
        }
    }
    HIP_OK(hipEventDestroy(start));
    HIP_OK(hipEventDestroy(stop));
    HIP_OK(hipFree(keep));
    // No partial result when any shape fails parity.
    std::puts("synthetic gfx1101 GDN graph us/replay, hk=16 hv=48 layers=16 T=16; 9 trains x 16 launches");
    const char* names[] = {"legacy", "rolling", "fused"};
    for (int i = 0; i < 5; ++i) for (int mode = 0; mode < 3; ++mode) {
        auto& samples = us[i][mode];
        std::printf("keep=%d mode=%s samples_us=", prefixes[i], names[mode]);
        for (int j = 0; j < trains; ++j) std::printf("%s%.3f", j ? "," : "", samples[j]);
        std::sort(samples, samples + trains);
        std::printf(" median_us=%.3f\n", samples[trains / 2]);
    }
}
// Two captured equal-state verifiers and two captured commits. Change
// n_keep after capture, advance across requests, and keep no row on
// selected windows. A missing recorded factor is poisoned, not zeroed.
void run_recorded(int t, bool split, hipStream_t stream, bool replay = false, bool pack = false) {
    constexpr int hk = 16, hv = 32, layers = 2, max_t = 16;
    constexpr int c = 128 * (2 * hk + hv), conv = 128 * hv * 128, stride = conv + 3 * c;
    constexpr int hs = max_t * c, gb = max_t * hv, y_words = max_t * hv * 128;
    constexpr size_t state_words = stride * layers, log_words = max_t * k::gdn_commit_log::stride(hv);
    const size_t bytes = state_words * sizeof(float);
    Buffer h(hs * layers, 1), qkv(hs * layers, 11), gate(gb * layers, 12), beta(gb * layers, 3);
    Buffer initial(state_words, 19), a(state_words, 41), b(state_words, 57);
    Buffer z(y_words, 67), gamma(128, 71), out_a(y_words * layers, 77), out_b(y_words * layers, 83);
    Buffer log(log_words * layers, 89), control_log(log_words * layers, 97);
    // Packed output is group-relative even though Y and the log are window-relative.
    constexpr size_t row_words = hv * 128 / 32 * 9; // 36 B per q8_1 block
    Buffer qa(row_words * max_t * layers, 39), qb(row_words * max_t * layers, 43);
    const int boundary = replay ? (t + 1) / 2 : (split && t > 2 ? t - 1 : 0);
    CHECK(setenv("STRATA_GDN_SPLIT", split ? "1" : "0", 1) == 0);
    CHECK(setenv("STRATA_GDN_ROLLING_COMMIT", "1", 1) == 0);
    CHECK(setenv("STRATA_GDN_FUSE_HISTORY", "1", 1) == 0);
    int32_t* keep;
    HIP_OK(hipMalloc((void**) &keep, sizeof(int32_t)));
    Capture commit[2];
    hipGraph_t verify[2] = {};
    hipGraphExec_t verify_exec[2] = {};
    for (int arm = 0; arm < 2; ++arm) {
        float* st = arm ? b.p : a.p;
        float* y = arm ? out_b.p : out_a.p;
        HIP_OK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
        for (int layer = 0; layer < layers; ++layer) {
            // Split window with a final group of one row: this takes the
            // generic producer even when the first group took split.
            const int start_second = boundary;
            const auto record = [&](int first, int end) {
                auto* factors = arm ? log.p : replay ? control_log.p : nullptr;
                if (factors) factors += layer * log_words;
                void* q = pack ? (arm ? qb.p : qa.p) + (layer * max_t + first) * row_words : nullptr;
                if (replay && arm && first) {
                    k::gdn_commit_log::step_tail(st + layer * stride, h.p + layer * hs, c, gate.p + layer * gb,
                                                 beta.p + layer * gb, z.p, gamma.p, 1e-6f, y + layer * y_words,
                                                 hk, hv, end, stream, first, q, factors);
                    return;
                }
                k::gdn_step_norm_multi(st + layer * stride, h.p + layer * hs, c, gate.p + layer * gb, beta.p + layer * gb,
                                       z.p, gamma.p, 1e-6f, y + layer * y_words, hk, hv, end, nullptr, stream, first,
                                       q, factors);
            };
            if (start_second > 0) record(0, start_second);
            record(start_second, t);
        }
        HIP_OK(hipStreamEndCapture(stream, &verify[arm]));
        HIP_OK(hipGraphInstantiateWithFlags(&verify_exec[arm], verify[arm], 0));
        bool selected = !arm;
        HIP_OK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
        CHECK(k::gdn_commit_layers(st, stride, conv, qkv.p, hs, h.p, hs, gate.p, beta.p, gb,
                                   c, hk, hv, max_t, layers, keep, stream, arm ? log.p : nullptr, &selected));
        CHECK(selected == (arm != 0));
        commit[arm].finish(stream, layers, hv, true);
    }
    CHECK(commit[0].step != commit[1].step);
    HIP_OK(hipMemcpyAsync(a.p, initial.p, bytes, hipMemcpyDeviceToDevice, stream));
    HIP_OK(hipMemcpyAsync(b.p, initial.p, bytes, hipMemcpyDeviceToDevice, stream));
    std::vector<float> ref(state_words), got(state_words), out_ref(y_words), out_got(y_words);
    for (int epoch = 0; epoch <= t + 4; ++epoch) {
        const int n = epoch <= t ? epoch : (epoch == t + 1 ? 0 : epoch == t + 2 ? -1 : epoch == t + 3 ? max_t + 1 : t);
        HIP_OK(hipMemsetAsync(log.p, 0xff, log_words * layers * sizeof(float), stream));
        if (replay) {
            HIP_OK(hipMemsetAsync(control_log.p, 0xfe, log_words * layers * sizeof(float), stream));
            HIP_OK(hipMemsetAsync(out_a.p, 0xfe, y_words * layers * sizeof(float), stream));
            HIP_OK(hipMemsetAsync(out_b.p, 0xff, y_words * layers * sizeof(float), stream));
            if (pack) {
                HIP_OK(hipMemsetAsync(qa.p, 0xca, row_words * max_t * layers * sizeof(float), stream));
                HIP_OK(hipMemsetAsync(qb.p, 0xcb, row_words * max_t * layers * sizeof(float), stream));
            }
        }
        HIP_OK(hipGraphLaunch(verify_exec[0], stream));
        HIP_OK(hipGraphLaunch(verify_exec[1], stream));
        HIP_OK(hipStreamSynchronize(stream));
        for (int layer = 0; layer < layers; ++layer) {
            const size_t y_bytes = size_t(t) * hv * 128 * sizeof(float);
            HIP_OK(hipMemcpy(out_ref.data(), out_a.p + layer * y_words, y_bytes, hipMemcpyDeviceToHost));
            HIP_OK(hipMemcpy(out_got.data(), out_b.p + layer * y_words, y_bytes, hipMemcpyDeviceToHost));
            CHECK(std::memcmp(out_ref.data(), out_got.data(), y_bytes) == 0);
            if (replay) {
                const auto same = [&](const float* left, const float* right, size_t nwords) {
                    std::vector<float> a_cpu(nwords), b_cpu(nwords);
                    HIP_OK(hipMemcpy(a_cpu.data(), left, nwords * 4, hipMemcpyDeviceToHost));
                    HIP_OK(hipMemcpy(b_cpu.data(), right, nwords * 4, hipMemcpyDeviceToHost));
                    CHECK(std::memcmp(a_cpu.data(), b_cpu.data(), nwords * 4) == 0);
                };
                same(control_log.p + layer * log_words, log.p + layer * log_words, t * k::gdn_commit_log::stride(hv));
                if (pack) same(qa.p + layer * max_t * row_words, qb.p + layer * max_t * row_words, t * row_words);
            }
        }
        HIP_OK(hipMemcpyAsync(keep, &n, sizeof(n), hipMemcpyHostToDevice, stream));
        HIP_OK(hipGraphLaunch(commit[0].exec, stream));
        HIP_OK(hipGraphLaunch(commit[1].exec, stream));
        HIP_OK(hipStreamSynchronize(stream));
        HIP_OK(hipMemcpy(ref.data(), a.p, bytes, hipMemcpyDeviceToHost));
        HIP_OK(hipMemcpy(got.data(), b.p, bytes, hipMemcpyDeviceToHost));
        for (float x : got) CHECK(std::isfinite(x));
        CHECK(std::memcmp(ref.data(), got.data(), bytes) == 0);
    }
    for (int arm = 0; arm < 2; ++arm) {
        HIP_OK(hipGraphExecDestroy(verify_exec[arm]));
        HIP_OK(hipGraphDestroy(verify[arm]));
    }
    HIP_OK(hipFree(keep));
}
}  // namespace

int main(int argc, char** argv) {
    CHECK(argc == 2 || argc == 3);
    const bool replay = std::strcmp(argv[1], "prefix") == 0;
    const bool recorded = std::strcmp(argv[1], "recorded") == 0;
    const bool fuse = std::strcmp(argv[1], "fused") == 0;
    const bool bench = argc == 3;
    CHECK(!bench || (fuse && std::strcmp(argv[2], "--bench") == 0));
    const bool layers = fuse || std::strcmp(argv[1], "layers") == 0;
    const bool split = std::strcmp(argv[1], "split") == 0;
    CHECK(replay || recorded || layers || split || std::strcmp(argv[1], "step") == 0);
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
    if (replay) {
        for (int t : {2, 3, 4, 5, 8, 9, 12, 15, 16})
            for (bool split_gdn : {false, true}) for (bool pack : {false, true})
                run_recorded(t, split_gdn, stream, true, pack);
        HIP_OK(hipStreamDestroy(stream));
        std::puts("GDN split-window factor replay: outputs, q8_1, log and commits bitwise equal");
        return 0;
    }
    if (recorded) {
        for (int t : {1, 3, 5, 8, 16})
            for (bool group_split : {false, true}) run_recorded(t, group_split, stream);
        HIP_OK(hipStreamDestroy(stream));
        std::puts("recorded GDN factors: outputs and all committed/rejected prefixes bitwise equal");
        return 0;
    }
    run(1, 1, layers ? 3 : 1, 1, stream, fuse);
    run(2, 6, layers ? 3 : 1, 8, stream, fuse);
    run(16, 32, layers ? 2 : 1, 9, stream, fuse);
    run(16, 48, layers ? 2 : 1, 16, stream, fuse);
    if (fuse) run(2, 6, 3, 8, stream, true, true);  // one channel beyond available threads
    if (bench) benchmark(stream);
    HIP_OK(hipStreamDestroy(stream));
    std::puts("rolling GDN commit: all kept prefixes bitwise equal");
}
