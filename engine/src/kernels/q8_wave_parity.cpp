// src/kernels/q8_wave_parity.cpp - STRATA_Q8_WAVE's dense Q8_0 GEMV (native_q8_0_wave_mmvq: one wave32 per row)
// Explicitly disables Wave/Packed dispatch for the pre-Wave reference, even if the runtime default changes.
#include "strata/kernels/native_mmvq.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

// The explicit candidate launch is private to the kernel TU and this fixture. Avoid testing
// through a dispatch entry point that could silently fall back to the reference.
namespace strata::kernels {
bool native_q8_0_wave_mmvq(const void* weights, const void* x_q8_1, float* y,
                           int n_in, int n_out, int ncols, void* stream);
}
namespace k = strata::kernels;

namespace {

cudaStream_t g_stream = nullptr;

void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "GPU error in %s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}

float half_to_float(uint16_t h) {
    const uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023;
    float v;
    if (e == 0) v = std::ldexp(float(m), -24);
    else if (e == 31) v = m ? NAN : INFINITY;
    else v = std::ldexp(float(m | 1024), int(e) - 25);
    return s ? -v : v;
}
uint16_t float_to_half_rough(float f) {
    int e = 0;
    const float m = std::frexp(f, &e);
    const uint32_t mant = uint32_t(std::lround((m * 2.0f - 1.0f) * 1024.0f)) & 1023u;
    return uint16_t(((e - 1 + 15) << 10) | mant);
}

struct Shape { int n_in, n_out; };

double time_us(bool wave, const std::vector<void*>& ws, const void* xq, float* y, Shape s, int ncols) {
    cudaEvent_t a, b;
    ck(cudaEventCreate(&a), "create start event");
    ck(cudaEventCreate(&b), "create stop event");
    auto run = [&](int i) {
        const void* w = ws[i % ws.size()];
        if (wave) {
            if (!k::native_q8_0_wave_mmvq(w, xq, y, s.n_in, s.n_out, ncols, g_stream)) {
                std::fprintf(stderr, "q8_wave_parity: Wave candidate declined a timed launch\n");
                std::exit(2);
            }
        } else {
            k::native_q8_0_mmvq(w, xq, y, s.n_in, s.n_out, ncols, g_stream);
        }
    };
    for (int i = 0; i < 20; ++i) run(i);
    ck(cudaDeviceSynchronize(), "warm");
    const int iters = 500;
    ck(cudaEventRecord(a, g_stream), "record start event");
    for (int i = 0; i < iters; ++i) run(i);
    ck(cudaEventRecord(b, g_stream), "record stop event");
    ck(cudaEventSynchronize(b), "time");
    float ms = 0;
    ck(cudaEventElapsedTime(&ms, a, b), "elapsed time");
    ck(cudaEventDestroy(a), "destroy start event");
    ck(cudaEventDestroy(b), "destroy stop event");
    if (!(ms > 0) || !std::isfinite(ms)) {
        std::fprintf(stderr, "q8_wave_parity: invalid elapsed GPU time\n");
        std::exit(2);
    }
    return 1000.0 * ms / iters;
}

}  // namespace

int main(int argc, char** argv) {
    const bool bench = argc > 1 && std::string(argv[1]) == "--bench";
    int devices = 0;
    const auto device_status = cudaGetDeviceCount(&devices);
#if defined(__HIP_PLATFORM_AMD__)
    constexpr auto no_device = hipErrorNoDevice;
#else
    constexpr auto no_device = cudaErrorNoDevice;
#endif
    if (device_status == no_device || (device_status == cudaSuccess && devices == 0)) {
        std::puts("SKIP q8_wave_parity: no GPU available");
        return 77;
    }
    ck(device_status, "device count");
#if defined(_WIN32)
    const bool reference_env = _putenv_s("STRATA_Q8_WAVE", "0") == 0 && _putenv_s("STRATA_Q8_PACKED", "0") == 0;
#else
    const bool reference_env = setenv("STRATA_Q8_WAVE", "0", 1) == 0 && setenv("STRATA_Q8_PACKED", "0", 1) == 0;
#endif
    if (!reference_env) {
        std::fprintf(stderr, "q8_wave_parity: cannot isolate pre-Wave reference dispatch\n");
        return 2;
    }
    ck(cudaStreamCreate(&g_stream), "stream");
    const Shape shapes[] = {{512, 2048}, {2048, 512}, {2048, 4096}, {2048, 8192}, {4096, 2048}, {2560, 640}, {6144, 2560}};
    std::mt19937 rng(1234);
    int fail = 0;
    for (const Shape s : shapes) {
        const int prior_failures = fail;
        const int nb = s.n_in / 32;
        std::vector<uint8_t> hw(size_t(s.n_out) * nb * 34);
        for (size_t blk = 0; blk < size_t(s.n_out) * nb; ++blk) {
            const uint16_t d = float_to_half_rough(0.0005f + 0.002f * float(rng() % 1000) / 1000.0f);
            std::memcpy(&hw[blk * 34], &d, 2);
            for (int q = 0; q < 32; ++q) hw[blk * 34 + 2 + q] = uint8_t(int8_t(int(rng() % 255) - 127));
        }
        void* dw = nullptr;
        ck(cudaMalloc(&dw, hw.size()), "w");
        ck(cudaMemcpy(dw, hw.data(), hw.size(), cudaMemcpyHostToDevice), "w up");
        std::vector<float> hx(size_t(4) * s.n_in);
        for (auto& v : hx) v = float(int(rng() % 20001) - 10000) / 2500.0f;
        float* dx = nullptr;
        void* dq = nullptr;
        float *y0 = nullptr, *y1 = nullptr;
        ck(cudaMalloc(&dx, hx.size() * 4), "x");
        ck(cudaMalloc(&dq, size_t(4) * nb * 36), "xq");
        ck(cudaMalloc(&y0, size_t(4) * s.n_out * 4), "y0");
        ck(cudaMalloc(&y1, size_t(4) * s.n_out * 4), "y1");
        ck(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice), "x up");
        k::native_quantize_q8_1(dx, dq, s.n_in, 4, g_stream);
        std::vector<uint8_t> hq(size_t(4) * nb * 36);
        ck(cudaMemcpy(hq.data(), dq, hq.size(), cudaMemcpyDeviceToHost), "xq down");
        for (int ncols = 1; ncols <= 4; ++ncols) {
            ck(cudaMemset(y0, 0xff, size_t(4) * s.n_out * 4), "clr0");
            ck(cudaMemset(y1, 0xee, size_t(4) * s.n_out * 4), "clr1");
            k::native_q8_0_mmvq(dw, dq, y0, s.n_in, s.n_out, ncols, g_stream);
            if (!k::native_q8_0_wave_mmvq(dw, dq, y1, s.n_in, s.n_out, ncols, g_stream)) {
                std::printf("FAIL %d->%d ncols %d: the wave kernel declined the shape\n", s.n_in, s.n_out, ncols);
                ++fail;
                continue;
            }
            ck(cudaDeviceSynchronize(), "run");
            std::vector<float> a(size_t(ncols) * s.n_out), b(a.size());
            ck(cudaMemcpy(a.data(), y0, a.size() * 4, cudaMemcpyDeviceToHost), "y0 down");
            ck(cudaMemcpy(b.data(), y1, b.size() * 4, cudaMemcpyDeviceToHost), "y1 down");
            int diff = 0, bad = 0;
            double worst = 0;
            for (int j = 0; j < ncols; ++j)
                for (int r = 0; r < s.n_out; ++r) {
                    const size_t o = size_t(j) * s.n_out + r;
                    if (std::memcmp(&a[o], &b[o], 4) != 0) ++diff;
                    double ref = 0, mag = 0;
                    for (int kb = 0; kb < nb; ++kb) {
                        const uint8_t* wb = &hw[(size_t(r) * nb + kb) * 34];
                        const uint8_t* xb = &hq[(size_t(j) * nb + kb) * 36];
                        uint16_t dwh, dxh;
                        std::memcpy(&dwh, wb, 2);
                        std::memcpy(&dxh, xb, 2);
                        long long si = 0, sa = 0;
                        for (int q = 0; q < 32; ++q) {
                            si += (long long) int8_t(wb[2 + q]) * int8_t(xb[4 + q]);
                            sa += std::llabs((long long) int8_t(wb[2 + q]) * int8_t(xb[4 + q]));
                        }
                        const double sc = double(half_to_float(dwh)) * double(half_to_float(dxh));
                        ref += sc * double(si);
                        mag += std::fabs(sc) * double(sa);
                    }
                    const double err = std::fabs(double(b[o]) - ref) / (mag > 0 ? mag : 1.0);
                    if (!(err <= 1e-5)) ++bad;
                    if (err > worst) worst = err;
                }
            const bool ok = diff == 0 && bad == 0;
            if (!ok) ++fail;
            std::printf("%s %5d -> %5d  ncols %d: %d of %d outputs differ, %d off double ref (worst %.2e)\n",
                        ok ? "ok  " : "FAIL", s.n_in, s.n_out, ncols, diff, ncols * s.n_out, bad, worst);
        }
        if (bench && fail == prior_failures) {
            const size_t bytes = hw.size();
            std::vector<void*> ws{dw};
            for (size_t tot = bytes; tot < (size_t(256) << 20); tot += bytes) {
                void* c = nullptr;
                ck(cudaMalloc(&c, bytes), "copy");
                ck(cudaMemcpy(c, dw, bytes, cudaMemcpyDeviceToDevice), "copy");
                ws.push_back(c);
            }
            for (int ncols = 1; ncols <= 3; ++ncols) {
                const double t0 = time_us(false, ws, dq, y0, s, ncols), t1 = time_us(true, ws, dq, y1, s, ncols);
                std::printf("     %5d -> %5d  ncols %d: reference %7.2f us (%4.0f GB/s), wave %7.2f us (%4.0f GB/s)\n",
                            s.n_in, s.n_out, ncols, t0, bytes / t0 / 1e3, t1, bytes / t1 / 1e3);
            }
            for (size_t i = 1; i < ws.size(); ++i) ck(cudaFree(ws[i]), "free weight copy");
        }
        ck(cudaFree(dw), "free weights");
        ck(cudaFree(dx), "free activations");
        ck(cudaFree(dq), "free Q8_1 activations");
        ck(cudaFree(y0), "free reference");
        ck(cudaFree(y1), "free candidate");
    }
    ck(cudaStreamDestroy(g_stream), "destroy stream");
    std::printf(fail ? "q8_wave_parity: %d FAILURES\n" : "q8_wave_parity OK\n", fail);
    return fail ? 1 : 0;
}
