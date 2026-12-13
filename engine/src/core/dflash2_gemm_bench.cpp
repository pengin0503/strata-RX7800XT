// src/core/dflash2_gemm_bench.cpp - the drafter's Q8 GEMM (kernels/dflash2.hpp df2_gemm) on random planar weights: GB/s per shape and column count.
//
//     dflash2_gemm_bench [iters] [q4]      (q4: the Q4_0 pack's GEMM, kernels/cuda/dflash2.cu gemm4_*)
//
// Weight sets are cycled through 2 GiB of distinct matrices so the L2 cache cannot hold them (the drafter reads each matrix once per round).
#include "strata/kernels/dflash2.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {
bool ck(cudaError_t err, const char* what) {
    if (err == cudaSuccess) return true;
    std::fprintf(stderr, "CUDA error at %s: %s\n", what, cudaGetErrorString(err));
    return false;
}

struct EventGuard {
    cudaEvent_t ev = nullptr;
    ~EventGuard() { if (ev) (void) cudaEventDestroy(ev); }
};

struct DevMem {
    void* ptr = nullptr;
    ~DevMem() { if (ptr) (void) cudaFree(ptr); }
    template <typename T>
    T* as() const { return static_cast<T*>(ptr); }
};
}   // namespace

int main(int argc, char** argv) {
    const int iters = std::max(1, argc > 1 ? std::atoi(argv[1]) : 50);
    const bool q4 = argc > 2 && std::strcmp(argv[2], "q4") == 0;
    const int wnum = q4 ? 18 : 34;   // bytes of a 32-weight block: the Q8 pack's int8 + fp16 scale, the Q4_0 pack's nibbles + fp16 scale
    struct Shape { const char* name; int n_in, n_out; int mats; };
    const Shape shapes[] = {{"gate+up 2560->7680 x2", 2560, 7680, 2}, {"down 7680->2560", 7680, 2560, 1}, {"qkv 2560->(4096,1024,1024)", 2560, 4096, 3},
                            {"o 4096->2560", 4096, 2560, 1}, {"fc 12800->2560", 12800, 2560, 1}, {"kv 2560->1024 x2", 2560, 1024, 2},
                            {"akp 2560->640", 2560, 640, 1}, {"sel 2560->256", 2560, 256, 1}};
    EventGuard a, b;
    if (!ck(cudaEventCreate(&a.ev), "cudaEventCreate(a)") || !ck(cudaEventCreate(&b.ev), "cudaEventCreate(b)")) return 1;
    for (const Shape& sh : shapes) {
        const size_t wbytes = (size_t) sh.n_out * sh.n_in * wnum / 32;
        const size_t per_set = wbytes * sh.mats;
        const int sets = (int) std::max<size_t>(2, ((size_t) 1 << 30) / per_set);
        std::vector<DevMem> w((size_t) sets * sh.mats);
        for (auto& buf : w) {
            if (!ck(cudaMalloc(&buf.ptr, wbytes), "cudaMalloc(w)") || !ck(cudaMemset(buf.ptr, 0x11, wbytes), "cudaMemset(w)")) return 1;
        }
        DevMem xq_buf, xd_buf, y_buf;
        if (!ck(cudaMalloc(&xq_buf.ptr, (size_t) sh.n_in * 8), "cudaMalloc(xq)") ||
            !ck(cudaMalloc(&xd_buf.ptr, (size_t) sh.n_in / 32 * 8 * 4), "cudaMalloc(xd)") ||
            !ck(cudaMalloc(&y_buf.ptr, (size_t) 8 * sh.n_out * 3 * 4), "cudaMalloc(y)")) return 1;
        uint8_t* xq = xq_buf.as<uint8_t>();
        float* xd = xd_buf.as<float>();
        float* y = y_buf.as<float>();
        {
            std::vector<int8_t> hx((size_t) sh.n_in * 8);
            uint32_t rs = 777u;
            for (auto& v : hx) { rs = rs * 1664525u + 1013904223u; v = (int8_t) (rs >> 20); }
            if (!ck(cudaMemcpy(xq, hx.data(), hx.size(), cudaMemcpyHostToDevice), "cudaMemcpy(xq)")) return 1;
            std::vector<float> ones((size_t) sh.n_in / 32 * 8);
            for (auto& v : ones) { rs = rs * 1664525u + 1013904223u; v = 0.005f + 0.001f * (float) ((rs >> 20) % 16); }
            if (!ck(cudaMemcpy(xd, ones.data(), ones.size() * 4, cudaMemcpyHostToDevice), "cudaMemcpy(xd)")) return 1;
        }
        std::vector<float> yref;
        std::vector<int> vars = {1, 2, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23};
        if (q4) for (int v = 24; v <= 45; ++v) vars.push_back(v);
        for (int var : vars) {
            strata::kernels::df2_gemm_variant(var);
            const int ncols = 8;
            const size_t ny = (size_t) 8 * sh.n_out * (sh.mats == 3 ? 3 : sh.mats);
            {   // bitwise against variant 1
                strata::kernels::Df2Mat m[3];
                for (int i = 0; i < sh.mats; ++i) m[i] = {w[(size_t) i].as<uint8_t>(), y + (size_t) i * 8 * sh.n_out, sh.n_out, q4};
                if (sh.mats == 3) { m[1].n_out = 1024; m[2].n_out = 1024; }
                if (!ck(cudaMemset(y, 0, ny * 4), "cudaMemset(y)")) return 1;
                strata::kernels::df2_gemm(m, sh.mats, xq, xd, sh.n_in, ncols, nullptr);
                if (!ck(cudaDeviceSynchronize(), "cudaDeviceSynchronize(ref)")) return 1;
                std::vector<float> hy(ny);
                if (!ck(cudaMemcpy(hy.data(), y, ny * 4, cudaMemcpyDeviceToHost), "cudaMemcpy(hy)")) return 1;
                if (var == 1) yref = hy;
                std::printf("%s %-30s variant %2d: %s  ", q4 ? "q4" : "q8", sh.name, var, std::memcmp(hy.data(), yref.data(), ny * 4) == 0 ? "bitwise" : "DIFFERS");
            }
            if (!ck(cudaDeviceSynchronize(), "cudaDeviceSynchronize(pre)") || !ck(cudaEventRecord(a.ev), "cudaEventRecord(a)")) return 1;
            for (int it = 0; it < iters; ++it) {
                strata::kernels::Df2Mat m[3];
                for (int i = 0; i < sh.mats; ++i) m[i] = {w[(size_t) (it % sets) * sh.mats + i].as<uint8_t>(), y + (size_t) i * 8 * sh.n_out, sh.n_out, q4};
                if (sh.mats == 3) { m[1].n_out = 1024; m[2].n_out = 1024; }
                strata::kernels::df2_gemm(m, sh.mats, xq, xd, sh.n_in, ncols, nullptr);
            }
            float ms = 0.0f;
            if (!ck(cudaEventRecord(b.ev), "cudaEventRecord(b)") ||
                !ck(cudaEventSynchronize(b.ev), "cudaEventSynchronize(b)") ||
                !ck(cudaEventElapsedTime(&ms, a.ev, b.ev), "cudaEventElapsedTime")) return 1;
            const double bytes = sh.mats == 3 ? (double) (4096 + 1024 + 1024) * sh.n_in * wnum / 32 : (double) per_set;
            const double gbps = ms > 0.0f ? bytes * iters / (ms / 1000.0) / 1e9 : 0.0;
            std::printf("%7.1f us  %6.1f GB/s\n", 1000.0 * ms / iters, gbps);
        }
    }
    return 0;
}
