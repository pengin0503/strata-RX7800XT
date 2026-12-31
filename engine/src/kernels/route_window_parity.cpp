// route_window_parity - the verify window's batched routing against the per-token calls, bit for bit.
//
// `moe_route_window` replaces n per-token (projection + top-k) pairs by one multi-column BF16 projection and one
// n-token top-k.  Speculative decoding is exact only if a token's route does not depend on how many tokens share
// its window, so both batched kernels must equal their one-token forms exactly - this checks that on random data
// shaped like the router (2560 -> 256, top-10) and like the shared-expert gate (2560 -> 1).
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/router_top10.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {
void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e)); std::exit(2); }
}
uint16_t bf16(float f) { uint32_t i; std::memcpy(&i, &f, 4); return (uint16_t) ((i + ((i >> 16) & 1u) + 0x7FFFu) >> 16); }
}  // namespace

int main() {
    struct RouterCase { int n; int e; int k; };
    const RouterCase cases[] = {
        {2560, 256, 10},   // GSQ-RCO Coder
        {2048, 256, 8},    // Qwen4-35B-A3B (q4_lite)
    };
    int bad = 0;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (const RouterCase& rc : cases) {
        const int N = rc.n, E = rc.e, K = rc.k;
    for (int n_out : {E, 1}) {
        for (int T : {1, 2, 3, 4, 5, 6}) {
            std::vector<uint16_t> w((size_t) n_out * N);
            std::vector<float> x((size_t) T * N);
            for (auto& v : w) v = bf16(nd(rng) * 0.05f);
            for (auto& v : x) v = nd(rng);
            uint16_t* dw; float *dx, *dy1, *dyn;
            ck(cudaMalloc(&dw, w.size() * 2), "w"); ck(cudaMalloc(&dx, x.size() * 4), "x");
            ck(cudaMalloc(&dy1, (size_t) T * n_out * 4), "y1"); ck(cudaMalloc(&dyn, (size_t) T * n_out * 4), "yn");
            ck(cudaMemcpy(dw, w.data(), w.size() * 2, cudaMemcpyHostToDevice), "up w");
            ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "up x");
            for (int t = 0; t < T; ++t)
                strata::kernels::bf16_gemv_fp32_mmvf(dx + (size_t) t * N, dw, dy1 + (size_t) t * n_out, N, n_out, nullptr);
            strata::kernels::bf16_gemv_fp32_mmvf_cols(dx, dw, dyn, N, n_out, T, nullptr);
            ck(cudaDeviceSynchronize(), "sync");
            std::vector<float> y1((size_t) T * n_out), yn((size_t) T * n_out);
            ck(cudaMemcpy(y1.data(), dy1, y1.size() * 4, cudaMemcpyDeviceToHost), "down 1");
            ck(cudaMemcpy(yn.data(), dyn, yn.size() * 4, cudaMemcpyDeviceToHost), "down n");
            const bool same = std::memcmp(y1.data(), yn.data(), y1.size() * 4) == 0;
            std::printf("  mmvf cols  N %4d  n_out %3d  T %d  %s\n", N, n_out, T, same ? "bit-identical" : "*** DIFFERS ***");
            if (!same) ++bad;
            if (n_out == E) {
                int *i1, *in_; float *w1, *wn;
                ck(cudaMalloc(&i1, (size_t) T * K * 4), "i1"); ck(cudaMalloc(&in_, (size_t) T * K * 4), "in");
                ck(cudaMalloc(&w1, (size_t) T * K * 4), "w1"); ck(cudaMalloc(&wn, (size_t) T * K * 4), "wn");
                for (int t = 0; t < T; ++t)
                    strata::kernels::router_top10(dy1 + (size_t) t * E, 1, E, K, i1 + t * K, w1 + t * K, nullptr);
                strata::kernels::router_top10(dy1, T, E, K, in_, wn, nullptr);
                ck(cudaDeviceSynchronize(), "sync top");
                std::vector<int> a((size_t) T * K), b((size_t) T * K);
                std::vector<float> fa((size_t) T * K), fb((size_t) T * K);
                ck(cudaMemcpy(a.data(), i1, a.size() * 4, cudaMemcpyDeviceToHost), "ids1");
                ck(cudaMemcpy(b.data(), in_, b.size() * 4, cudaMemcpyDeviceToHost), "idsn");
                ck(cudaMemcpy(fa.data(), w1, fa.size() * 4, cudaMemcpyDeviceToHost), "w1");
                ck(cudaMemcpy(fb.data(), wn, fb.size() * 4, cudaMemcpyDeviceToHost), "wn");
                const bool s2 = a == b && std::memcmp(fa.data(), fb.data(), fa.size() * 4) == 0;
                std::printf("  top%d n     N %4d  E %3d  T %d  %s\n", K, N, E, T, s2 ? "bit-identical" : "*** DIFFERS ***");
                if (!s2) ++bad;
                cudaFree(i1); cudaFree(in_); cudaFree(w1); cudaFree(wn);
            }
            cudaFree(dw); cudaFree(dx); cudaFree(dy1); cudaFree(dyn);
        }
    }
    }
    // Odd head width and deliberately scalar-aligned inputs must match
    // an even, zero-padded dot when the adaptive block choice is identical.
    {
        constexpr int N = 65, padded = 66, R = 3, T = 19;
        std::vector<uint16_t> w(R*N+1), wp(R*padded, 0);
        std::vector<float> x(T*N+1), xp(T*padded, 0.0f);
        for (int r=0; r<R; ++r) for (int i=0; i<N; ++i)
            wp[r*padded+i] = w[1+r*N+i] = bf16(float((r*3+i)%17 - 8)/17.0f);
        for (int t=0; t<T; ++t) for (int i=0; i<N; ++i)
            xp[t*padded+i] = x[1+t*N+i] = float((t+i)%13 - 6)/13.0f;
        uint16_t *dw,*dwp; float *dx,*dxp,*a,*b;
        ck(cudaMalloc(&dw,w.size()*2),"odd w"); ck(cudaMalloc(&dwp,wp.size()*2),"padded w");
        ck(cudaMalloc(&dx,x.size()*4),"odd x"); ck(cudaMalloc(&dxp,xp.size()*4),"padded x");
        ck(cudaMalloc(&a,T*R*4),"odd result"); ck(cudaMalloc(&b,T*R*4),"padded result");
        ck(cudaMemcpy(dw,w.data(),w.size()*2,cudaMemcpyHostToDevice),"odd upload");
        ck(cudaMemcpy(dwp,wp.data(),wp.size()*2,cudaMemcpyHostToDevice),"padded upload");
        ck(cudaMemcpy(dx,x.data(),x.size()*4,cudaMemcpyHostToDevice),"odd x upload");
        ck(cudaMemcpy(dxp,xp.data(),xp.size()*4,cudaMemcpyHostToDevice),"padded x upload");
        strata::kernels::bf16_gemv_fp32_mmvf_multi(dx+1,N,dw+1,a,R,N,R,T,nullptr);
        strata::kernels::bf16_gemv_fp32_mmvf_multi(dxp,padded,dwp,b,R,padded,R,T,nullptr);
        std::vector<float> ha(T*R),hb(T*R);
        ck(cudaMemcpy(ha.data(),a,ha.size()*4,cudaMemcpyDeviceToHost),"odd down");
        ck(cudaMemcpy(hb.data(),b,hb.size()*4,cudaMemcpyDeviceToHost),"padded down");
        if (std::memcmp(ha.data(),hb.data(),ha.size()*4)) ++bad;
        cudaFree(dw);cudaFree(dwp);cudaFree(dx);cudaFree(dxp);cudaFree(a);cudaFree(b);
    }
    std::printf(bad ? "route_window_parity: %d FAILURES\n" : "route_window_parity OK\n", bad);
    return bad ? 1 : 0;
}
