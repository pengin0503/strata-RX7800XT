// src/core/dflash2_small_bench.cpp - time of each of the drafter's small kernels, back to back (graph-free), on dummy data.
//
//     dflash2_small_bench [iters]
#include "strata/kernels/dflash2.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <vector>

using namespace strata::kernels;

namespace {
void ck(cudaError_t err, const char* what) {
    if (err == cudaSuccess) return;
    std::fprintf(stderr, "CUDA error at %s: %s\n", what, cudaGetErrorString(err));
    std::exit(1);
}

struct DevPool {
    std::vector<void*> ptrs;
    ~DevPool() {
        for (void* p : ptrs) {
            if (p) (void) cudaFree(p);
        }
    }
    template <typename T>
    T* alloc_bytes(size_t bytes, int init_byte = -1) {
        void* p = nullptr;
        ck(cudaMalloc(&p, bytes), "cudaMalloc");
        ptrs.push_back(p);
        if (init_byte >= 0) ck(cudaMemset(p, init_byte, bytes), "cudaMemset");
        return static_cast<T*>(p);
    }
    float* alloc_f32(size_t n, float v = 0.5f) {
        float* p = alloc_bytes<float>(n * sizeof(float));
        std::vector<float> h(n);
        for (size_t i = 0; i < n; ++i) h[i] = v * (float) ((i * 2654435761u >> 12) % 1000) / 1000.0f + 0.01f;
        ck(cudaMemcpy(p, h.data(), n * sizeof(float), cudaMemcpyHostToDevice), "cudaMemcpy(f32)");
        return p;
    }
};

struct EventGuard {
    cudaEvent_t ev = nullptr;
    ~EventGuard() { if (ev) (void) cudaEventDestroy(ev); }
};
}   // namespace

int main(int argc, char** argv) {
    const int iters = std::max(1, argc > 1 ? std::atoi(argv[1]) : 200);
    const int N = 2560, B = 8, I = 7680;
    DevPool pool;
    float *h = pool.alloc_f32(B * N), *xn = pool.alloc_f32(B * N), *o = pool.alloc_f32(B * N), *dyn = pool.alloc_f32(B * 640),
          *base = pool.alloc_f32(4 * N), *gamma = pool.alloc_f32(I), *gate = pool.alloc_f32(B * I), *up = pool.alloc_f32(B * I);
    float *q = pool.alloc_f32(B * 4096), *k = pool.alloc_f32(B * 1024), *qn = pool.alloc_f32(B * 4096), *kb = pool.alloc_f32(B * 1024),
          *tab = pool.alloc_f32(B * 128), *xd = pool.alloc_f32(5 * N / 32 * 8);
    float *kr = pool.alloc_f32((size_t) 2064 * 1024), *vr = pool.alloc_f32((size_t) 2064 * 1024), *lg = pool.alloc_f32((size_t) 7 * 106299),
          *tv = pool.alloc_f32(7 * 16), *scr = pool.alloc_f32(7 * 64 * 32), *hp = pool.alloc_f32(7 * 256);
    uint8_t* xq = pool.alloc_bytes<uint8_t>((size_t) 5 * N * 8 + 4096);
    ck(cudaMemset(xq, 1, (size_t) 5 * N * 8), "cudaMemset(xq)");
    int32_t* pos = pool.alloc_bytes<int32_t>(64);
    int32_t* tok = pool.alloc_bytes<int32_t>(7 * 16 * 4, 0);
    int32_t* outt = pool.alloc_bytes<int32_t>(64);
    float* outp = pool.alloc_bytes<float>(64);
    int32_t hpos[16] = {100, 101, 102, 103, 104, 105, 106, 107};
    ck(cudaMemcpy(pos, hpos, 64, cudaMemcpyHostToDevice), "cudaMemcpy(pos)");
    uint16_t* cb = pool.alloc_bytes<uint16_t>((size_t) 1000 * 256 * 2, 0);
    float* part = pool.alloc_bytes<float>((size_t) kDf2MaxChunks * 8 * 32 * 130 * 4, 0);
    uint8_t* w = pool.alloc_bytes<uint8_t>((size_t) 640 * N * 34 / 32, 1);
    float* y = pool.alloc_f32(8 * 640);
    EventGuard a, b;
    ck(cudaEventCreate(&a.ev), "cudaEventCreate(a)");
    ck(cudaEventCreate(&b.ev), "cudaEventCreate(b)");
    auto time = [&](const char* name, const std::function<void()>& f) {
        f();
        ck(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
        ck(cudaEventRecord(a.ev), "cudaEventRecord(a)");
        for (int i = 0; i < iters; ++i) f();
        ck(cudaEventRecord(b.ev), "cudaEventRecord(b)");
        ck(cudaEventSynchronize(b.ev), "cudaEventSynchronize(b)");
        float ms = 0.0f;
        ck(cudaEventElapsedTime(&ms, a.ev, b.ev), "cudaEventElapsedTime");
        std::printf("%-28s %7.2f us\n", name, 1000.0 * ms / iters);
    };
    time("rms_quant (8 x 2560)", [&] { df2_rms_quant(h, gamma, xn, B, N, 1e-6f, xq, xd, nullptr); });
    time("conv_quant", [&] { df2_conv_quant(xn, dyn, 640, base, B, N, 16, xq, xd, nullptr); });
    time("conv_rms_quant", [&] { df2_conv_rms_quant(o, dyn, 640, base, h, gamma, xn, B, N, 16, 1e-6f, xq, xd, nullptr); });
    time("swiglu_quant (8 x 7680)", [&] { df2_swiglu_quant(gate, up, B, I, xq, xd, nullptr); });
    time("quant_rows (8 x 4096)", [&] { df2_quant_rows(q, 4096, B, xq, xd, nullptr); });
    time("norm_rope_qk", [&] { df2_norm_rope_qk(q, k, gamma, gamma, tab, qn, kb, B, 32, 8, 1e-6f, nullptr); });
    time("kv_ring (3 rows)", [&] { df2_kv_ring(k, k, gamma, pos, tab, kr, vr, 2064, 3, 8, 1e-6f, nullptr); });
    time("rope_table (8)", [&] { df2_rope_table(pos, 8, 10000.0f, tab, nullptr); });
    time("topk (7 x 106299)", [&] { df2_topk(lg, 106299, nullptr, 7, reinterpret_cast<uint32_t*>(scr), tv, tok, nullptr); });
    time("select (7 rows)", [&] { df2_select(hp, tv, tok, cb, cb, 256, 7, tok, outt, outp, nullptr); });
    time("conv (resid)", [&] { df2_conv(o, dyn, 640, base, h, h, B, N, 16, nullptr); });
    time("attention merge+quant only", [&] { df2_attention(q, kr, vr, kr, vr, pos, 2064, 2048, part, xq, xd, nullptr); });
    Df2Mat m{w, y, 640};
    time("gemm 640 x 2560 (tiny)", [&] { df2_gemm(&m, 1, xq, xd, N, 8, nullptr); });
    return 0;
}
