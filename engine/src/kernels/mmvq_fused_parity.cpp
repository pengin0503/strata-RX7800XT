// Synthetic gfx1101 oracle. Compare separate native dispatch against *one* fused
// grid on the same Q8_1 bytes, including non-zero output offsets and odd tail rows.
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <hip/hip_runtime.h>

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace strata::kernels;

static void check(hipError_t e) {
    if (e != hipSuccess) {
        std::fprintf(stderr, "HIP: %s\n", hipGetErrorString(e));
        std::exit(1);
    }
}

struct Device {
    void* ptr = nullptr;
    void alloc(size_t bytes) { check(hipMalloc(&ptr, bytes)); }
    ~Device() { if (ptr) check(hipFree(ptr)); }
};

static void compare(hipStream_t s, int cols, std::array<int, 3> type, std::array<int, 3> rows, unsigned expected) {
    constexpr int n_in = 2048, guard = 17;
    const int count = rows[2] ? 3 : 2;
    std::mt19937 rng(1234 + type[0] + cols);
    std::vector<float> x(n_in * cols);
    for (auto& f : x) f = (int(rng() % 65536) - 32768) / 32768.f;
    Device dx, xq, w[3], actual[3], ref[3];
    dx.alloc(x.size() * sizeof(float));
    xq.alloc(native_q8_1_bytes(n_in, cols));
    check(hipMemcpy(dx.ptr, x.data(), x.size() * sizeof(float), hipMemcpyHostToDevice));
    native_quantize_q8_1(static_cast<float*>(dx.ptr), xq.ptr, n_in, cols, s);
    NativeMmvqProjection p[3]{};
    for (int i = 0; i < count; ++i) {
        const size_t bytes = native_mmvq_weight_bytes(type[i], n_in, rows[i]);
        const size_t block = native_mmvq_weight_bytes(type[i], type[i] <= 8 ? 32 : 256, 1);
        std::vector<unsigned char> data(bytes);
        for (auto& b : data) b = static_cast<unsigned char>(rng());
        // Finite FP16 d (also dmin in Q4_K and Q5_K), not random NaN/Inf patterns.
        for (size_t j = 0; j < bytes; j += block) {
            data[j + (type[i] == 14 ? block - 1 : 1)] = 0x20;
            if (type[i] == 12 || type[i] == 13) data[j + 3] = 0x1c;
        }
        w[i].alloc(bytes);
        check(hipMemcpy(w[i].ptr, data.data(), bytes, hipMemcpyHostToDevice));
        const size_t out = size_t(rows[i] * cols + 2 * guard) * sizeof(float);
        actual[i].alloc(out);
        ref[i].alloc(out);
        check(hipMemsetAsync(actual[i].ptr, 0xff, out, s));
        check(hipMemsetAsync(ref[i].ptr, 0xff, out, s));
        p[i] = {type[i], rows[i], w[i].ptr, static_cast<float*>(actual[i].ptr) + guard};
        native_mmvq(type[i], w[i].ptr, xq.ptr, static_cast<float*>(ref[i].ptr) + guard, n_in, rows[i], cols, s);
    }
    native_mmvq_set_multi_exact(false);
    if (native_mmvq_fused(p, count, xq.ptr, n_in, cols, s)) {
        std::fprintf(stderr, "inexact mode incorrectly fused\n");
        std::exit(1);
    }
    native_mmvq_set_multi_exact(true);
    const unsigned mask = native_mmvq_fused(p, count, xq.ptr, n_in, cols, s);
    if (mask != expected) {
        std::fprintf(stderr, "type=%d T=%d: dispatch mask %u, expected %u\n", type[0], cols, mask, expected);
        std::exit(1);
    }
    check(hipStreamSynchronize(s));
    for (int i = 0; i < count; ++i) {
        std::vector<float> got(rows[i] * cols + 2 * guard), want(got.size());
        check(hipMemcpy(got.data(), actual[i].ptr, got.size() * sizeof(float), hipMemcpyDeviceToHost));
        check(hipMemcpy(want.data(), ref[i].ptr, want.size() * sizeof(float), hipMemcpyDeviceToHost));
        for (size_t j = 0; j < got.size(); ++j) {
            const bool written = (mask & (1u << i)) && j >= guard && j < got.size() - guard;
            const unsigned sentinel = 0xffffffffu;
            const bool ok = written ? std::isfinite(want[j]) && !std::memcmp(&got[j], &want[j], sizeof(float))
                                    : !std::memcmp(&got[j], &sentinel, sizeof(float));
            if (!ok) {
                std::fprintf(stderr, "type=%d T=%d projection=%d offset=%zu mismatch (written=%d)\n",
                             type[i], cols, i, j, int(written));
                std::exit(1);
            }
        }
    }
}

int main(int argc, char** argv) {
    int n = 0;
    const auto e = hipGetDeviceCount(&n);
    if (e == hipErrorNoDevice || (e == hipSuccess && !n)) return 77;
    check(e);
    hipDeviceProp_t prop{};
    check(hipGetDeviceProperties(&prop, 0));
    if (!gfx_arch_is(prop.gcnArchName, "gfx1101")) return 77;
    hipStream_t s;
    check(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
    if (argc == 2 && !std::strcmp(argv[1], "--expect-fallback")) {
        compare(s, 3, {13,13,13}, {5,7,9}, 0);
        check(hipStreamDestroy(s));
        return 0;
    }
    for (int c = 2; c <= 8; ++c) {
        for (int t : {2,6,8,12,13,14}) {
            compare(s, c, {t,t,t}, {5,1,129}, 7);
            compare(s, c, {t,t,t}, {512,512,0}, 3);
        }
        if (c > 4) continue;
        for (int t : {8,12,13}) {
            compare(s, c, {t,t,t}, {8192,4096,0}, 3);
            compare(s, c, {t,t,t}, {512,512,8192}, 7);
        }
        compare(s, c, {13,8,13}, {5,7,9}, 5);
        compare(s, c, {13,8,8}, {5,7,9}, 6);
        compare(s, c, {13,8,12}, {5,7,9}, 0);
    }
    check(hipStreamDestroy(s));
    std::puts("MMVQ fused projection bitwise parity and output guards: PASS");
}
