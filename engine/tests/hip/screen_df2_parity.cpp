// Standalone gfx1101 probe, no model required. Compares the corrected
// shortlist path against itself, NOT against a full-vocabulary argmax.
#include "strata/kernels/dflash2.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/head_screen_2bit.hpp"
#include "strata/kernels/head_screen_math.hpp"
#include <hip/hip_runtime.h>
#include <cstdio>
#include <limits>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = strata::kernels;
#define CHECK(e) do { if (!(e)) { std::fprintf(stderr, "FAIL at %d: %s\n", __LINE__, #e); std::exit(1); } } while (0)
#define HIP(e) CHECK((e) == hipSuccess)

template<class T> struct Buffer {
    T* ptr = nullptr;
    explicit Buffer(size_t n) { HIP(hipMalloc(reinterpret_cast<void**>(&ptr), n * sizeof(T))); }
    Buffer(const Buffer&) = delete;
    ~Buffer() { HIP(hipFree(ptr)); }
};

static void selector(hipStream_t s, std::mt19937& rng) {
    constexpr int width = 2048, rows = 8, count = width * rows;
    Buffer<float> x(count), dyn(rows * 512), base(2 * width), h(count), gamma(width), y(count);
    Buffer<uint8_t> q(count), q_ref(count);
    Buffer<float> d(count / 32), d_ref(count / 32);
    auto fill = [&](float* dest, int n, bool zero) {
        std::vector<float> v(n);
        for (auto& f : v) f = zero ? 0.f : float(int(rng() % 8193) - 4096) / 4096.f;
        HIP(hipMemcpy(dest, v.data(), n * sizeof(float), hipMemcpyHostToDevice));
    };
    fill(base.ptr, 2 * width, false);
    fill(gamma.ptr, width, false);
    fill(dyn.ptr, rows * 512, false);
    for (int trial = 0; trial < 16; ++trial) {
        fill(x.ptr, count, trial == 0);
        fill(h.ptr, count, trial == 0);
        k::df2_conv_rms_quant(x.ptr, dyn.ptr + 256, 512, base.ptr, h.ptr, gamma.ptr,
                              y.ptr, rows, width, 16, 1e-6f, q.ptr, d.ptr, s);
        for (int n = 1; n < rows; ++n) {
            k::df2_quant_rows(y.ptr + width, width, n, q_ref.ptr, d_ref.ptr, s);
            const int off = k::df2_selector_offset(true, true, width, width, n);
            auto equal = [&](const void* a, const void* b, size_t bytes) {
                std::vector<uint8_t> va(bytes), vb(bytes);
                HIP(hipMemcpyAsync(va.data(), a, bytes, hipMemcpyDeviceToHost, s));
                HIP(hipMemcpyAsync(vb.data(), b, bytes, hipMemcpyDeviceToHost, s));
                HIP(hipStreamSynchronize(s));
                CHECK(va == vb);
            };
            equal(q.ptr + off, q_ref.ptr, n * width);
            equal(d.ptr + off / 32, d_ref.ptr, n * width / 32 * sizeof(float));
        }
    }
}

static void screen(hipStream_t s, std::mt19937& rng, int top_k) {
    constexpr int rows = 32768, width = 2048, stripes = 16;
    std::vector<uint8_t> raw(rows * 8 * 210), q8(8 * 64 * 36);
    for (auto& v : raw) v = uint8_t(rng());
    for (size_t i = 208; i < raw.size(); i += 210) {
        raw[i] = uint8_t(rng());
        raw[i + 1] = 0x18; // positive finite FP16 scale
    }
    for (auto& v : q8) v = uint8_t(rng());
    for (size_t i = 0; i < q8.size(); i += 36) q8[i + 1] = 0x20;
    Buffer<uint8_t> weights(raw.size()), x(q8.size());
    Buffer<int32_t> ids(8);
    Buffer<uint32_t> flags(8 * stripes);
    HIP(hipMemcpy(weights.ptr, raw.data(), raw.size(), hipMemcpyHostToDevice));
    // Reference and both independent switches, then their composition.
    std::vector<int32_t> reference[8][2];
    for (int mode = 0; mode < 4; ++mode) {
        CHECK(!setenv("STRATA_HEAD_SCREEN_WAVE_RESCORE", mode & 2 ? "1" : "0", 1));
        CHECK(!setenv("STRATA_HEAD_SCREEN_WAVE_PICK", mode & 1 ? "1" : "0", 1));
        auto* screen = k::head_screen_2bit_create(raw.data(), weights.ptr, width, rows);
        CHECK(screen);
        for (int t = 1; t <= 8; ++t) {
            uint8_t route = 0;
            hipGraph_t graph;
            hipGraphExec_t exec;
            HIP(hipStreamBeginCapture(s, hipStreamCaptureModeGlobal));
            CHECK(k::head_screen_2bit_argmax(screen, nullptr, x.ptr, t, ids.ptr, s, flags.ptr, stripes, &route));
            HIP(hipStreamEndCapture(s, &graph));
            CHECK(route == k::head_screen::route(top_k, mode & 2, mode & 1));
            HIP(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            for (int trial = 0; trial < 2; ++trial) {
                if (trial) HIP(hipMemsetAsync(x.ptr, 0, q8.size(), s)); // all ties
                else HIP(hipMemcpyAsync(x.ptr, q8.data(), q8.size(), hipMemcpyHostToDevice, s));
                HIP(hipMemsetAsync(ids.ptr, 0xff, t * sizeof(int32_t), s));
                HIP(hipMemsetAsync(flags.ptr, 0xff, t * stripes * sizeof(uint32_t), s));
                HIP(hipGraphLaunch(exec, s));
                std::vector<int32_t> actual(t);
                std::vector<uint32_t> guards(t * stripes);
                HIP(hipMemcpyAsync(actual.data(), ids.ptr, t * sizeof(int32_t), hipMemcpyDeviceToHost, s));
                HIP(hipMemcpyAsync(guards.data(), flags.ptr, guards.size() * sizeof(uint32_t), hipMemcpyDeviceToHost, s));
                HIP(hipStreamSynchronize(s));
                for (auto v : guards) CHECK(v == 0);
                for (auto id : actual) CHECK(id >= 0 && id < rows && (!trial || id == 0));
                if (!mode) reference[t - 1][trial] = actual;
                else CHECK(reference[t - 1][trial] == actual);
            }
            HIP(hipGraphExecDestroy(exec));
            HIP(hipGraphDestroy(graph));
        }
        k::head_screen_2bit_destroy(screen);
    }
}

static void topk_lane_winners(hipStream_t s, std::mt19937& rng) {
    constexpr int max_cols = 248320, max_drafts = 7, top = k::kDf2TopK;
    constexpr size_t scratch_n = size_t(max_drafts) * k::kDf2TopBlocks * top * 2;
    Buffer<float> logits(size_t(max_cols) * max_drafts), val_ref(max_drafts * top), val_got(max_drafts * top);
    Buffer<int32_t> map(max_cols), id_ref(max_drafts * top), id_got(max_drafts * top);
    Buffer<uint32_t> scratch_ref(scratch_n), scratch_got(scratch_n);
    std::vector<int32_t> ids(max_cols);
    for (int i = 0; i < max_cols; ++i) ids[i] = max_cols - i - 1;
    HIP(hipMemcpy(map.ptr, ids.data(), ids.size() * sizeof(int32_t), hipMemcpyHostToDevice));
    for (int n : {31, 32768, 95324, max_cols}) for (int rows : {1, 3, 7}) {
        std::vector<float> x(size_t(n) * rows);
        hipGraph_t graph;
        hipGraphExec_t exec;
        HIP(hipStreamBeginCapture(s, hipStreamCaptureModeGlobal));
        k::df2_topk(logits.ptr, n, map.ptr, rows, scratch_ref.ptr, val_ref.ptr, id_ref.ptr, s, false);
        k::df2_topk(logits.ptr, n, map.ptr, rows, scratch_got.ptr, val_got.ptr, id_got.ptr, s, true);
        HIP(hipStreamEndCapture(s, &graph));
        HIP(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        for (int trial = 0; trial < 4; ++trial) {
            const float inf = std::numeric_limits<float>::infinity();
            const float nan = std::numeric_limits<float>::quiet_NaN();
            for (size_t i = 0; i < x.size(); ++i) {
                if (trial == 0) x[i] = float(int(rng() % 8193) - 4096) / 1024.f;
                else if (trial == 1) x[i] = (i & 1) ? -0.f : 0.f;
                else if (trial == 2) x[i] = i % 9 ? nan : -inf;
                else x[i] = i % 17 ? float(i % 51) : inf;
            }
            HIP(hipMemcpyAsync(logits.ptr, x.data(), x.size() * sizeof(float), hipMemcpyHostToDevice, s));
            HIP(hipGraphLaunch(exec, s));
            auto equal = [&](const void* a, const void* b, size_t bytes) {
                std::vector<uint8_t> va(bytes), vb(bytes);
                HIP(hipMemcpyAsync(va.data(), a, bytes, hipMemcpyDeviceToHost, s));
                HIP(hipMemcpyAsync(vb.data(), b, bytes, hipMemcpyDeviceToHost, s));
                HIP(hipStreamSynchronize(s));
                CHECK(va == vb);
            };
            equal(val_ref.ptr, val_got.ptr, rows * top * sizeof(float));
            equal(id_ref.ptr, id_got.ptr, rows * top * sizeof(int32_t));
            equal(scratch_ref.ptr, scratch_got.ptr, rows * k::kDf2TopBlocks * top * 2 * sizeof(uint32_t));
        }
        HIP(hipGraphExecDestroy(exec));
        HIP(hipGraphDestroy(graph));
    }
}

int main(int argc, char** argv) {
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || !count) return 77;
    hipDeviceProp_t prop{};
    HIP(hipGetDeviceProperties(&prop, 0));
    if (prop.warpSize != 32 || !k::gfx_arch_is(prop.gcnArchName, "gfx1101")) return 77;
    CHECK(argc == 2 && (!std::strcmp(argv[1], "256") || !std::strcmp(argv[1], "512")));
    CHECK(!setenv("STRATA_HEAD_SCREEN_TOPK", argv[1], 1));
    hipStream_t s;
    HIP(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
    std::mt19937 rng(7);
    selector(s, rng);
    topk_lane_winners(s, rng);
    screen(s, rng, std::atoi(argv[1]));
    HIP(hipStreamDestroy(s));
    std::puts("PASS: DFlash2 selector planes, screened pick IDs and flags, exact DFlash2 Top-16");
}
