// src/q4lite/q4_gemv.hpp - see q4_gemv.cu
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace strata::q4lite::gpu {

// out[t * out_stride + r] = sum_k W[r][k] * x[t * K + k] for a packed S8_K matrix (q int8 [rows][K], ep fp32 [rows][K / 64]); N = 1..16 tokens (a token reads its own float row; the arithmetic per token is the same for every N), K % 256 == 0.
// Optional nt_hip_opt (-1 = read STRATA_Q4_GEMV_NT_HIP env on HIP, 0 = off, 1 = on) allows callers to hoist env lookups once per forward().
void gemv_s8_split(const int8_t* q, const float* ep, int rows, int K, const float* x, int N, float* out, int out_stride, cudaStream_t s, int nt_hip_opt = -1);

// the same over the file form of an S8_K matrix (262-byte superblocks), bit-identical to gemv_s8_split of the packed copy; N = 1..4, K % 256 == 0
void gemv_s8f(const uint8_t* W, int rows, int K, const float* x, int N, float* out, int out_stride, cudaStream_t s, int nt_hip_opt = -1);

// Fused gemv2_swiglu_s8 + fwht128 (default ON via STRATA_Q4_D_SH_FWHT, Delta-KLD=0): saves 40 launches/step.
void gemv2_swiglu_fwht128_s8(const uint8_t* Wg, const uint8_t* Wu, int rows, int K, const float* act, int N,
                             float* tmp, float* out, int out_stride, cudaStream_t s);

}  // namespace strata::q4lite::gpu
