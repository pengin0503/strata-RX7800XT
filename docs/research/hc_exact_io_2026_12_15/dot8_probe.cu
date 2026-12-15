// Compiler probe only. This is the BF16 dot8 body in the RDNA HC read
// (same FMA order), NOT the full normalization, split/fold or HC epilogue.
#include "codec.hpp"
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace {
using u32x4 = unsigned __attribute__((ext_vector_type(4)));
using u32x2 = unsigned __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float stock_bf16(u32x4 w, int j) {
    const unsigned bits = w[j >> 1];
    return __uint_as_float((j & 1) ? bits & 0xffff0000u : bits << 16);
}
__device__ __forceinline__ int get_code(u32x2 w, int j) {
    return int(int8_t(w[j >> 2] >> (8 * (j & 3))));
}
}

template<int Format, int Chunks, int T>
__global__ void __launch_bounds__(128, 4)
hc_exact_dot8_probe(const void* weight, const void* d, const float* x, float* y) {
    const int lane = threadIdx.x & 31;
    const size_t id = size_t(blockIdx.x) * 128 + threadIdx.x;
    const size_t wave = id / 32;
    const size_t block = wave * Chunks * 32;
    // Each lane owns one eight-value group per iteration, as in
    // rdna_gr_down's (lane + 32*q) * 8. Model 32 or 64 weights per lane.
    u32x4 raw[Chunks];
    hc_exact::Chunk f12[Chunks];
    u32x2 lattice[Chunks];
    unsigned org[Chunks];
    float dh[Chunks];
#pragma unroll
    for (int q = 0; q < Chunks; ++q) {
        const size_t i = block + 32 * q + lane;
        if constexpr (Format == 0 || Format == 3)
            raw[q] = __builtin_nontemporal_load(static_cast<const u32x4*>(weight) + i);
        if constexpr (Format == 1) {
            const auto* c = static_cast<const hc_exact::Chunk*>(weight) + i;
            f12[q].sm[0] = __builtin_nontemporal_load(c->sm);
            f12[q].sm[1] = __builtin_nontemporal_load(c->sm + 1);
            f12[q].exp = __builtin_nontemporal_load(&c->exp);
            org[q] = static_cast<const uint8_t*>(d)[i >> 2];
        }
        if constexpr (Format == 2) {
            lattice[q] = __builtin_nontemporal_load(static_cast<const u32x2*>(weight) + i);
            dh[q] = __half2float(static_cast<const half*>(d)[i >> 2]);
        }
    }
    float acc[T]{};
#pragma unroll
    for (int q = 0; q < Chunks; ++q) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float w;
            if constexpr (Format == 0) w = stock_bf16(raw[q], j);
            // Diagnostic control only: exact FP16 if validated offline for
            // every element (including signed zeros and FP16 subnormals).
            if constexpr (Format == 3) {
                const uint16_t h = uint16_t(raw[q][j >> 1] >> (16 * (j & 1)));
                w = __half2float(__ushort_as_half(h));
            }
            if constexpr (Format == 1) w = strata::kernels::f32_from_bf16(hc_exact::unpack8(f12[q], j, org[q]));
            if constexpr (Format == 2) w = strata::kernels::f32_from_bf16(hc_exact::lattice_finite_bf16(dh[q], get_code(lattice[q], j)));
#pragma unroll
            for (int t = 0; t < T; ++t)
                acc[t] = fmaf(w, x[(id * T + t) * (Chunks * 8) + 8 * q + j], acc[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) y[id * T + t] = acc[t];
}

#define PROBE(F,C,T) template __global__ void hc_exact_dot8_probe<F,C,T>(const void*,const void*,const float*,float*);
PROBE(0,4,1) PROBE(1,4,1) PROBE(2,4,1)
PROBE(0,8,1) PROBE(1,8,1) PROBE(2,8,1)
PROBE(0,4,3) PROBE(1,4,3) PROBE(2,4,3)
PROBE(0,8,3) PROBE(1,8,3) PROBE(2,8,3)
PROBE(3,4,1) PROBE(3,8,1) PROBE(3,4,3) PROBE(3,8,3)
#undef PROBE
