// Exact ties across and within lanes. Reuse tickets to exercise graph replay semantics.
#include "q4_router.hpp"
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>

static void check(hipError_t e) {
    if (e != hipSuccess) {
        std::fprintf(stderr, "%s\n", hipGetErrorString(e));
        std::exit(1);
    }
}

template<class T> static T* zeros(size_t n) {
    T* p = nullptr;
    check(hipMalloc(&p, n * sizeof(T)));
    check(hipMemset(p, 0, n * sizeof(T)));
    return p;
}

int main() {
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || !count) return 77;
    constexpr int D = 128, K = 8, N = 8;
    auto gate = zeros<float>(256 * D);
    auto x = zeros<float>(N * D);
    auto shared = zeros<float>(D);
    auto logits = zeros<float>(N * 256);
    auto sg = zeros<float>(N);
    auto idx = zeros<int>(N * K);
    auto weights = zeros<float>(N * K);
    auto ctr = zeros<unsigned>(N);
    float input[N * D] = {};
    for (int t = 0; t < N; ++t) input[t * D] = 1.0f;
    check(hipMemcpy(x, input, sizeof(input), hipMemcpyHostToDevice));
    for (int E : {24, 128, 256}) {
        // At E=128 the nine tied leaders straddle the lane 31/0 boundary.
        // All other probabilities underflow. E=24 also tests partial waves.
        float rows[256 * D] = {};
        const int start = E == 128 ? 30 : 0;
        const int tied = E == 128 ? 9 : E;
        for (int i = start; i < start + tied; ++i) rows[i * D] = 200.0f;
        check(hipMemcpy(gate, rows, sizeof(rows), hipMemcpyHostToDevice));
        // Match the router's FP32 softmax rounding and sequential renormalization.
        const float prob = 1.0f / tied;
        float sum = 0.0f;
        for (int rank = 0; rank < K; ++rank) sum += prob;
        const float expected = prob / sum;
        for (int n : {1, 2, 3, 4, 8}) {
            for (int rep = 0; rep < 2; ++rep) {
                check(hipMemset(idx, 0xff, N * K * sizeof(int)));
                check(hipMemset(weights, 0, N * K * sizeof(float)));
                strata::q4lite::gpu::router_fused(gate, x, shared, E, D, K, true, n,
                                                  logits, sg, idx, weights, ctr, nullptr);
                check(hipGetLastError());
                int ids[N * K];
                float w[N * K];
                check(hipMemcpy(ids, idx, sizeof(ids), hipMemcpyDeviceToHost));
                check(hipMemcpy(w, weights, sizeof(w), hipMemcpyDeviceToHost));
                for (int i = 0; i < n * K; ++i) {
                    if (ids[i] != start + i % K || w[i] != expected) {
                        std::fprintf(stderr, "E=%d n=%d i=%d id=%d weight=%.9g\n", E, n, i, ids[i], w[i]);
                        return 1;
                    }
                }
            }
        }
    }
    for (float* p : {gate, x, shared, logits, sg, weights}) check(hipFree(p));
    check(hipFree(idx));
    check(hipFree(ctr));
}
