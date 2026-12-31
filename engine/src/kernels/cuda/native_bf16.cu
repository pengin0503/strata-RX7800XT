#include "strata/kernels/bf16_gemv.hpp"
#include "strata/common/rdna3_wave32_primitives.hpp"
#include "strata/kernels/window_limits.hpp"
#include "s26_tsum.cuh"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/pdl.hpp"

#include <cuda_runtime.h>
#if defined(__linux__) && defined(STRATA_USE_HIP)
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/mmvf_tile2.hpp"
#endif

#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "native_bf16 requires Wave32 on RX 7800 XT (gfx1101)");
#endif

#include "strata/core/hip_wave32_primitives.cuh"
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>

namespace strata::kernels {
namespace {

// The FP32-activation MMVF implementation below is adapted from llama.cpp
// 3cf03257f219afbe7334045ff7c6a06ac68c627d, ggml/src/ggml-cuda/{mmvf.cu,common.cuh}.
// Scope: ordinary contiguous BF16 matrix, one FP32 activation vector, no fusion/ids/channels.
//
// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
constexpr unsigned long long kMmvfWarpMask = 0xffffffffull;
#else
constexpr unsigned int kMmvfWarpMask = 0xffffffffu;
#endif

// Dual-backend Wave32 butterfly reduction: RDNA3/4 DPP on HIP (gfx1101), __shfl_xor_sync on CUDA (sm_86+).
__device__ __forceinline__ float mmvf_warp_sum(float value) {
#if defined(__HIP_PLATFORM_AMD__) &&(defined(__gfx1101__) || (defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE == 32)))
    value += __int_as_float(__builtin_amdgcn_permlanex16(__float_as_int(value), __float_as_int(value), 0x76543210u, 0xfedcba98u, false, false));
    value += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(value), 0x168, 0xf, 0xf, true));
    value += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(value), 0x164, 0xf, 0xf, true));
    value += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(value), 0x162, 0xf, 0xf, true));
    value += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(value), 0x161, 0xf, 0xf, true));
    return value;
#else
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_xor_sync(kMmvfWarpMask, value, offset);
    }
    return value;
#endif
}

// STRATA_MMVF_CHECK=1 (diagnostic): the constant-trip fast path also runs the plain loop with volatile loads (so the loads happen again, later) and
// compares each thread's accumulator bit for bit: g_mmvf_chk[0] checks, [1] differing accumulators, [2..4] block / thread / n_in of the first one.
// A difference means the activations or weights changed between the early and the late loads (no arithmetic differs between the two loops).
__device__ unsigned long long g_mmvf_chk[8];
__device__ __forceinline__ void mmvf_chk_note(float a, float b, int blk, int t, int n_in) {
    atomicAdd(&g_mmvf_chk[0], 1ull);
    if (__float_as_uint(a) != __float_as_uint(b)) {
        if (atomicAdd(&g_mmvf_chk[1], 1ull) == 0ull) { g_mmvf_chk[2] = (unsigned long long) blk; g_mmvf_chk[3] = (unsigned long long) t; g_mmvf_chk[4] = (unsigned long long) n_in;
                                                       g_mmvf_chk[5] = __float_as_uint(a); g_mmvf_chk[6] = __float_as_uint(b); }
    }
}

template <int BLOCK_SIZE, bool SCALAR = false>
__global__ void __launch_bounds__(BLOCK_SIZE, (BLOCK_SIZE <= 128 ? 4 : 2)) bf16_f32_mmvf_kernel(const float* __restrict__ x, const uint16_t* __restrict__ w,
                                    float* __restrict__ y, int n_in, int fast) {
    constexpr int NW = BLOCK_SIZE > 32 ? BLOCK_SIZE / 32 : 1;
    const int t = threadIdx.x;
    const uint16_t* row = w + (size_t) blockIdx.x * n_in;
    const uint32_t* weights2 = reinterpret_cast<const uint32_t*>(row);
    const float2* inputs2 = reinterpret_cast<const float2*>(x);
    __shared__ alignas(16) float partials[NW];
    float acc = 0.0f;
    if constexpr (SCALAR) {
        // A row can be 2-byte aligned and activation 4-byte aligned. Keep
        // each lane's ordered pairs and handle the final odd value once.
        for (int pair = t; pair < n_in / 2; pair += BLOCK_SIZE) {
            const int i = pair * 2;
            acc = __fmaf_rn(f32_from_bf16(__ldg(row + i)), __ldg(x + i), acc);
            acc = __fmaf_rn(f32_from_bf16(__ldg(row + i + 1)), __ldg(x + i + 1), acc);
        }
        if ((n_in & 1) && t == (n_in / 2) % BLOCK_SIZE)
            acc = __fmaf_rn(f32_from_bf16(__ldg(row + n_in - 1)), __ldg(x + n_in - 1), acc);
    } else if (BLOCK_SIZE == 256 && fast != 0 && n_in == 2560) {
        // STRATA_SMALL_UNR bit 0: the router-shaped single-column read, five passes of one weight pair each (all in range), constant
        // trip count so the weight and activation loads of the five passes are in flight together.  The same FMAs in the same order.
        uint32_t wv[5];
        float2 xv[5];
#pragma unroll
        for (int qq = 0; qq < 5; ++qq) { wv[qq] = __ldg(weights2 + t + qq * BLOCK_SIZE); xv[qq] = __ldg(inputs2 + t + qq * BLOCK_SIZE); }
#pragma unroll
        for (int qq = 0; qq < 5; ++qq) {
            acc = __fmaf_rn(f32_from_bf16((uint16_t) wv[qq]), xv[qq].x, acc);
            acc = __fmaf_rn(f32_from_bf16((uint16_t) (wv[qq] >> 16)), xv[qq].y, acc);
        }
        if (fast == 2) {
            float acc2 = 0.0f;
            for (int pair = t; pair < n_in / 2; pair += BLOCK_SIZE) {
                const uint32_t weight = *(const volatile uint32_t*) (weights2 + pair);
                const volatile float* ip = reinterpret_cast<const volatile float*>(inputs2 + pair);
                const float2 input = make_float2(ip[0], ip[1]);
                acc2 = __fmaf_rn(f32_from_bf16((uint16_t) weight), input.x, acc2);
                acc2 = __fmaf_rn(f32_from_bf16((uint16_t) (weight >> 16)), input.y, acc2);
            }
            mmvf_chk_note(acc, acc2, (int) blockIdx.x, t, n_in);
        }
    } else if (BLOCK_SIZE == 256 && fast != 0 && n_in == 2048) {
        // q4_lite (n_in = 2048, 256 threads: 4 passes of one weight pair each, bitwise identical to the loop below)
        uint32_t wv[4];
        float2 xv[4];
#pragma unroll
        for (int qq = 0; qq < 4; ++qq) { wv[qq] = __ldg(weights2 + t + qq * BLOCK_SIZE); xv[qq] = __ldg(inputs2 + t + qq * BLOCK_SIZE); }
#pragma unroll
        for (int qq = 0; qq < 4; ++qq) {
            acc = __fmaf_rn(f32_from_bf16((uint16_t) wv[qq]), xv[qq].x, acc);
            acc = __fmaf_rn(f32_from_bf16((uint16_t) (wv[qq] >> 16)), xv[qq].y, acc);
        }
    } else
    for (int pair = t; pair < n_in / 2; pair += BLOCK_SIZE) {
        const uint32_t weight = __ldg(weights2 + pair);
        const float2 input = __ldg(inputs2 + pair);
        // Match the two ordered multiply-adds in ggml_cuda_mad, not a pair sum followed by one add.
        acc = __fmaf_rn(f32_from_bf16((uint16_t) weight), input.x, acc);
        acc = __fmaf_rn(f32_from_bf16((uint16_t) (weight >> 16)), input.y, acc);
    }
    acc = mmvf_warp_sum(acc);
    if constexpr (BLOCK_SIZE > 32) {
        // All lanes have the same reduced value; one store avoids a same-value shared-memory race.
        if ((t & 31) == 0) partials[t >> 5] = acc;
        STRATA_HIP_LDS_BARRIER();
        if (t < 32) acc = mmvf_warp_sum(t < NW ? partials[t] : 0.0f);
    }
    if (t == 0) y[blockIdx.x] = acc;
}

template <bool NT_LOAD>
__device__ __forceinline__ uint32_t bf16_ld_w32(const uint32_t* p) {
    // RDNA3 (gfx1101): preserve 64 MiB MALL residency via cached loads (avoid slc=1 regression).
    return __ldg(p);
}

// STRATA_MMVF_WAVE=1 (opt-in, default OFF): one Wave32 per row BF16 GEMV on RDNA3/4 gfx1101.
// Streams vw=0..7 one virtual warp at a time (wv[NIT] instead of wv[8][NIT], 8x lower VGPR pressure -> 4 blocks/CU)
// while keeping the exact same FMA and reduction order (bitwise identical to bf16_f32_mmvf_multi_kernel<256>).
template <int NIT, int NT, bool EXACT_T, bool NT_LOAD = false>
__global__ void __launch_bounds__(128, 4) bf16_mmvf_wave_kernel(const float* __restrict__ x, int64_t ldx, const uint16_t* __restrict__ w,
                                                            float* __restrict__ y, int64_t ldy, int n_in, int n_out, int n_tok) {
    constexpr int B = 256;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (row >= n_out) return;
    const uint32_t* w2 = reinterpret_cast<const uint32_t*>(w + (size_t) row * n_in);
    const float2* xk_base[NT];
    float v[NT];
#pragma unroll
    for (int k = 0; k < NT; ++k) {
        v[k] = 0.0f;
        xk_base[k] = (EXACT_T || k < n_tok) ? reinterpret_cast<const float2*>(x + (size_t) k * ldx) : nullptr;
    }
#pragma unroll
    for (int vw = 0; vw < 8; ++vw) {
        uint32_t wv[NIT];
#pragma unroll
        for (int q = 0; q < NIT; ++q) wv[q] = bf16_ld_w32<NT_LOAD>(w2 + 32 * vw + lane + q * B);
#pragma unroll
        for (int k = 0; k < NT; ++k) {
            if (!EXACT_T && k >= n_tok) continue;
            const float2* xk = xk_base[k];
            float a = 0.0f;
#pragma unroll
            for (int q = 0; q < NIT; ++q) {
                const float2 in = __ldg(xk + 32 * vw + lane + q * B);
                a = __fmaf_rn(f32_from_bf16((uint16_t) wv[q]), in.x, a);
                a = __fmaf_rn(f32_from_bf16((uint16_t) (wv[q] >> 16)), in.y, a);
            }
            a = mmvf_warp_sum(a);
            v[k] = (lane == vw) ? a : v[k];
        }
    }
#pragma unroll
    for (int k = 0; k < NT; ++k) {
        if (!EXACT_T && k >= n_tok) continue;
        const float res = mmvf_warp_sum(v[k]);
        if (lane == 0) y[(size_t) k * ldy + row] = res;
    }
}

// the same kernel for up to 8 activation rows - the weight row is read ONCE and every
// token keeps its own accumulator with exactly the single-row kernel's order (pairs, two ordered FMAs, the same warp
// and block reductions), so each output is bit-identical to a bf16_f32_mmvf_kernel launch of its own.
template <int BLOCK_SIZE, int NT, bool EXACT_T = true, bool AUX = false>
__global__ void __launch_bounds__(BLOCK_SIZE, (BLOCK_SIZE <= 128 ? 4 : 2)) bf16_f32_mmvf_multi_kernel(const float* x_, int64_t ldx, const uint16_t* __restrict__ w,
                                          float* y_, int64_t ldy, int n_in, int n_tok, int fast,
                                          const uint16_t* __restrict__ w_aux = nullptr, float* y_aux = nullptr, int64_t ldy_aux = 0) {
    constexpr int NW = BLOCK_SIZE > 32 ? BLOCK_SIZE / 32 : 1;
    int out_row = (int) blockIdx.x;
    if constexpr (AUX) {
        if (blockIdx.x == gridDim.x - 1) { w = w_aux; y_ = y_aux; ldy = ldy_aux; out_row = 0; }
    }
    const float* STRATA_PDL_RESTRICT x = x_;   // __restrict__ below sm_70 only (pdl.hpp, #1469)
    float* STRATA_PDL_RESTRICT y = y_;
    const int t = threadIdx.x;
    const uint16_t* row = w + (size_t) out_row * n_in;
    const uint32_t* weights2 = reinterpret_cast<const uint32_t*>(row);
    __shared__ alignas(16) float partials[NT][NW];
    float acc[NT];
#pragma unroll
    for (int k = 0; k < NT; ++k) acc[k] = 0.0f;
    // PDL (pdl.hpp): this thread's first PRE weight pairs are loaded before waiting for the activations
    constexpr int PRE = kPdlPrefetch ? 8 : 0;
    uint32_t wpre[PRE > 0 ? PRE : 1];
#pragma unroll
    for (int q = 0; q < PRE; ++q) {
        const int pair = t + q * BLOCK_SIZE;
        wpre[q] = pair < n_in / 2 ? __ldg(weights2 + pair) : 0u;
    }
    pdl_wait();
    if (BLOCK_SIZE == 256 && fast != 0 && n_in == 2560) {
        // BW-DENSE (STRATA_SMALL_UNR bit 0): the router-shaped read (2560 inputs, 256 threads: five passes of one weight pair each, all
        // in range) with constant trip counts, so the activation loads of every pass are in flight together instead of one memory
        // latency a pass.  The same FMAs in the same order (pass ascending, w0 then w1): bitwise the loop below.
        float2 xin[NT][5];
#pragma unroll
        for (int qq = 0; qq < 5; ++qq)
#pragma unroll
            for (int k = 0; k < NT; ++k)
                if (EXACT_T || k < n_tok) xin[k][qq] = __ldg(reinterpret_cast<const float2*>(x + (size_t) k * ldx) + (t + qq * BLOCK_SIZE));
#pragma unroll
        for (int qq = 0; qq < 5; ++qq) {
            uint32_t weight;
            if constexpr (PRE >= 5) weight = wpre[qq];
            else weight = __ldg(weights2 + t + qq * BLOCK_SIZE);
            const float w0 = f32_from_bf16((uint16_t) weight), w1 = f32_from_bf16((uint16_t) (weight >> 16));
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                if (EXACT_T || k < n_tok) {
                    acc[k] = __fmaf_rn(w0, xin[k][qq].x, acc[k]);
                    acc[k] = __fmaf_rn(w1, xin[k][qq].y, acc[k]);
                }
            }
        }
        if (fast == 2) {
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                if (EXACT_T || k < n_tok) {
                    float acc2 = 0.0f;
                    for (int pair = t; pair < n_in / 2; pair += BLOCK_SIZE) {
                        const uint32_t weight = *(const volatile uint32_t*) (weights2 + pair);
                        const volatile float* ip = reinterpret_cast<const volatile float*>(reinterpret_cast<const float2*>(x + (size_t) k * ldx) + pair);
                        const float2 input = make_float2(ip[0], ip[1]);
                        acc2 = __fmaf_rn(f32_from_bf16((uint16_t) weight), input.x, acc2);
                        acc2 = __fmaf_rn(f32_from_bf16((uint16_t) (weight >> 16)), input.y, acc2);
                    }
                    mmvf_chk_note(acc[k], acc2, (int) blockIdx.x, t, n_in);
                }
            }
        }
    } else if (BLOCK_SIZE == 256 && fast != 0 && n_in == 2048) {
        // q4_lite (n_in = 2048, 256 threads: 4 passes of one weight pair each, bitwise identical to the loop below)
        float2 xin[NT][4];
#pragma unroll
        for (int qq = 0; qq < 4; ++qq)
#pragma unroll
            for (int k = 0; k < NT; ++k)
                if (EXACT_T || k < n_tok) xin[k][qq] = __ldg(reinterpret_cast<const float2*>(x + (size_t) k * ldx) + (t + qq * BLOCK_SIZE));
#pragma unroll
        for (int qq = 0; qq < 4; ++qq) {
            uint32_t weight;
            if constexpr (PRE >= 4) weight = wpre[qq];
            else weight = __ldg(weights2 + t + qq * BLOCK_SIZE);
            const float w0 = f32_from_bf16((uint16_t) weight), w1 = f32_from_bf16((uint16_t) (weight >> 16));
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                if (EXACT_T || k < n_tok) {
                    acc[k] = __fmaf_rn(w0, xin[k][qq].x, acc[k]);
                    acc[k] = __fmaf_rn(w1, xin[k][qq].y, acc[k]);
                }
            }
        }
    } else {
        int q = 0;
        for (int pair = t; pair < n_in / 2; pair += BLOCK_SIZE, ++q) {
            const uint32_t weight = q < PRE ? wpre[q] : __ldg(weights2 + pair);
            const float w0 = f32_from_bf16((uint16_t) weight), w1 = f32_from_bf16((uint16_t) (weight >> 16));
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                if (EXACT_T || k < n_tok) {
                    const float2 input = __ldg(reinterpret_cast<const float2*>(x + (size_t) k * ldx) + pair);
                    acc[k] = __fmaf_rn(w0, input.x, acc[k]);
                    acc[k] = __fmaf_rn(w1, input.y, acc[k]);
                }
            }
        }
    }
#pragma unroll
    for (int k = 0; k < NT; ++k)
        if (EXACT_T || k < n_tok) acc[k] = mmvf_warp_sum(acc[k]);
    if constexpr (BLOCK_SIZE > 32) {
        if ((t & 31) == 0)
#pragma unroll
            for (int k = 0; k < NT; ++k)
                if (EXACT_T || k < n_tok) partials[k][t >> 5] = acc[k];
        STRATA_HIP_LDS_BARRIER();
        if (t < 32)
#pragma unroll
            for (int k = 0; k < NT; ++k)
                if (EXACT_T || k < n_tok) acc[k] = mmvf_warp_sum(t < NW ? partials[k][t] : 0.0f);
    }
    if (t == 0)
#pragma unroll
        for (int k = 0; k < NT; ++k)
            if (EXACT_T || k < n_tok) y[(size_t) k * ldy + out_row] = acc[k];
}

// S25 (STRATA_MMVF_ROWS=1): RPB output rows per block. Each block read its row's weights once but all T activation
// rows again (n_out blocks x T x n_in floats through L2 - the part that grew with T); here a block reads the
// activations once for RPB rows. Per output, thread t still walks pairs t, t + BLOCK_SIZE, ... with the same two
// ordered FMAs and the same warp and block reductions: bit-identical to bf16_f32_mmvf_multi_kernel.
// S26 STRATA_LFUSE=1 (AUX): one more block computes row 0 of w_aux into y_aux[k * ldy_aux] - the same per-output
// code, so each aux output is bitwise what its own bf16_f32_mmvf_multi_kernel launch gave (the shared expert's gate)
template <int BLOCK_SIZE, int NT, int RPB, bool TS = false, bool AUX = false>
__global__ void __launch_bounds__(BLOCK_SIZE, (BLOCK_SIZE <= 128 ? 2 : 1)) bf16_f32_mmvf_rows_kernel(const float* __restrict__ x, int64_t ldx, const uint16_t* __restrict__ w,
                                          float* __restrict__ y, int64_t ldy, int n_in, int n_out, int n_tok,
                                          const uint16_t* __restrict__ w_aux = nullptr, float* __restrict__ y_aux = nullptr,
                                          int64_t ldy_aux = 0) {
    constexpr int NW = BLOCK_SIZE > 32 ? BLOCK_SIZE / 32 : 1;
    const int t = threadIdx.x;
    int o0 = blockIdx.x * RPB;
    if constexpr (AUX) {
        if (blockIdx.x == gridDim.x - 1) { w = w_aux; y = y_aux; ldy = ldy_aux; n_out = 1; o0 = 0; }
    }
    __shared__ alignas(16) float partials[RPB][NT][NW];
    float acc[RPB][NT];
#pragma unroll
    for (int r = 0; r < RPB; ++r)
#pragma unroll
        for (int k = 0; k < NT; ++k) acc[r][k] = 0.0f;
    const float2* x_rows[NT];
#pragma unroll
    for (int k = 0; k < NT; ++k) x_rows[k] = (k < n_tok) ? reinterpret_cast<const float2*>(x + (size_t) k * ldx) : nullptr;
    const uint32_t* w_rows[RPB];
#pragma unroll
    for (int r = 0; r < RPB; ++r) w_rows[r] = (o0 + r < n_out) ? reinterpret_cast<const uint32_t*>(w + (size_t) (o0 + r) * n_in) : nullptr;
    for (int pair = t; pair < n_in / 2; pair += BLOCK_SIZE) {
        float2 in[NT];
#pragma unroll
        for (int k = 0; k < NT; ++k)
            if (k < n_tok) in[k] = __ldg(x_rows[k] + pair);
        uint32_t wv[RPB];
#pragma unroll
        for (int r = 0; r < RPB; ++r) {
            wv[r] = w_rows[r] ? __ldg(w_rows[r] + pair) : 0u;
        }
#pragma unroll
        for (int r = 0; r < RPB; ++r) {
            if (o0 + r >= n_out) break;
            const float w0 = f32_from_bf16((uint16_t) wv[r]), w1 = f32_from_bf16((uint16_t) (wv[r] >> 16));
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                if (k < n_tok) {
                    acc[r][k] = __fmaf_rn(w0, in[k].x, acc[r][k]);
                    acc[r][k] = __fmaf_rn(w1, in[k].y, acc[r][k]);
                }
            }
        }
    }
    if constexpr (TS) {   // S26 STRATA_TSUM=1: the RPB x NT warp sums (both stages) as transposed butterflies, bitwise the same
        constexpr int V = RPB * NT, P = s26ts::pow2_ceil(V);
        const int lane = t & 31, j = s26ts::tsum_token<P>(lane);
        const bool own = lane == s26ts::tsum_lane<P>(j) && j < V;
        float v[P];
#pragma unroll
        for (int q = 0; q < P; ++q) v[q] = q < V ? acc[q / NT][q % NT] : 0.0f;
        float sum = s26ts::tsum<P>(v, lane);
        if constexpr (BLOCK_SIZE > 32) {
            if (own) partials[j / NT][j % NT][t >> 5] = sum;
            STRATA_HIP_LDS_BARRIER();
            if (t >= 32) return;
#pragma unroll
            for (int q = 0; q < P; ++q) v[q] = (q < V && t < NW) ? partials[q / NT][q % NT][t] : 0.0f;
            sum = s26ts::tsum<P>(v, lane);
        }
        const int r = j / NT, k = j % NT;
        if (own && o0 + r < n_out && k < n_tok) y[(size_t) k * ldy + o0 + r] = sum;
        return;
    }
#pragma unroll
    for (int r = 0; r < RPB; ++r)
        if (o0 + r < n_out)
#pragma unroll
            for (int k = 0; k < NT; ++k)
                if (k < n_tok) acc[r][k] = mmvf_warp_sum(acc[r][k]);
    if constexpr (BLOCK_SIZE > 32) {
        if ((t & 31) == 0)
#pragma unroll
            for (int r = 0; r < RPB; ++r)
                if (o0 + r < n_out)
#pragma unroll
                    for (int k = 0; k < NT; ++k)
                        if (k < n_tok) partials[r][k][t >> 5] = acc[r][k];
        STRATA_HIP_LDS_BARRIER();
        if (t < 32)
#pragma unroll
            for (int r = 0; r < RPB; ++r)
                if (o0 + r < n_out)
#pragma unroll
                    for (int k = 0; k < NT; ++k)
                        if (k < n_tok) acc[r][k] = mmvf_warp_sum(t < NW ? partials[r][k][t] : 0.0f);
    }
    if (t == 0)
#pragma unroll
        for (int r = 0; r < RPB; ++r)
            if (o0 + r < n_out)
#pragma unroll
                for (int k = 0; k < NT; ++k)
                    if (k < n_tok) y[(size_t) k * ldy + o0 + r] = acc[r][k];
}

constexpr size_t kBf16NtLargeWeightBytes = 32ull << 20;

inline bool bf16_env_flag(const char* name, bool default_val = false) {
    const int state = strata::common::detail::env_flag_tristate(name);
    return state >= 0 ? (state == 1) : default_val;
}

inline bool bf16_nt_large_enabled(size_t weight_bytes) {
    const int state = strata::common::detail::env_flag_tristate("STRATA_MMVF_NT_LARGE");
    return state >= 0 ? (state == 1) : (weight_bytes >= kBf16NtLargeWeightBytes);
}

bool mmvf_tsum_on() { return bf16_env_flag("STRATA_TSUM", false); }
bool mmvf_rows_on() { return bf16_env_flag("STRATA_MMVF_ROWS", false); }

template <int B, int NT, bool TS, bool AUX>
void launch_rows_cfg(unsigned grid, const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy,
                     int n_in, int n_out, int n_tok, cudaStream_t st,
                     const uint16_t* w_aux, float* y_aux, int64_t ldy_aux) {
    bf16_f32_mmvf_rows_kernel<B, NT, 4, TS, AUX><<<grid, B, 0, st>>>(
        x, ldx, w, y, ldy, n_in, n_out, n_tok, w_aux, y_aux, ldy_aux);
}

template <int B>
void launch_rows(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy, int n_in, int n_out, int n_tok,
                 cudaStream_t st, const uint16_t* w_aux = nullptr, float* y_aux = nullptr, int64_t ldy_aux = 0) {
    if (n_in <= 0 || n_out <= 0 || n_tok <= 0) return;
    constexpr int RPB = 4;
    const unsigned nb = (unsigned) ((std::size_t(n_out) + RPB - 1) / RPB);
    const bool ts = mmvf_tsum_on();
    const bool aux = (w_aux != nullptr);
    const unsigned grid = aux ? (nb + 1u) : nb;
    if (aux) {
        if (ts) {
            if (n_tok <= 4) launch_rows_cfg<B, 4, true, true>(grid, x, ldx, w, y, ldy, n_in, n_out, n_tok, st, w_aux, y_aux, ldy_aux);
            else launch_rows_cfg<B, 8, true, true>(grid, x, ldx, w, y, ldy, n_in, n_out, n_tok, st, w_aux, y_aux, ldy_aux);
        } else {
            if (n_tok <= 4) launch_rows_cfg<B, 4, false, true>(grid, x, ldx, w, y, ldy, n_in, n_out, n_tok, st, w_aux, y_aux, ldy_aux);
            else launch_rows_cfg<B, 8, false, true>(grid, x, ldx, w, y, ldy, n_in, n_out, n_tok, st, w_aux, y_aux, ldy_aux);
        }
    } else if (ts) {
        if (n_tok <= 4) launch_rows_cfg<B, 4, true, false>(grid, x, ldx, w, y, ldy, n_in, n_out, n_tok, st, nullptr, nullptr, 0);
        else launch_rows_cfg<B, 8, true, false>(grid, x, ldx, w, y, ldy, n_in, n_out, n_tok, st, nullptr, nullptr, 0);
    } else {
        if (n_tok <= 4) launch_rows_cfg<B, 4, false, false>(grid, x, ldx, w, y, ldy, n_in, n_out, n_tok, st, nullptr, nullptr, 0);
        else launch_rows_cfg<B, 8, false, false>(grid, x, ldx, w, y, ldy, n_in, n_out, n_tok, st, nullptr, nullptr, 0);
    }
}

int mmvf_block_size(int64_t n_in) {
    int best = 32;
    int64_t best_iterations = (n_in + 63) / 64;
    for (int candidate = 64; candidate <= 256; candidate += 32) {
        const int64_t iterations = (n_in + 2 * candidate - 1) / (2 * candidate);
        if (iterations < best_iterations) {
            best_iterations = iterations;
            best = candidate;
        }
    }
    return best;
}

void dispatch_launch_rows(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy,
                          int n_in, int n_out, int n_tok, cudaStream_t st,
                          const uint16_t* w_aux = nullptr, float* y_aux = nullptr, int64_t ldy_aux = 0) {
    switch (mmvf_block_size(n_in)) {
        case 32: launch_rows<32>(x, ldx, w, y, ldy, n_in, n_out, n_tok, st, w_aux, y_aux, ldy_aux); break;
        case 64: launch_rows<64>(x, ldx, w, y, ldy, n_in, n_out, n_tok, st, w_aux, y_aux, ldy_aux); break;
        case 96: launch_rows<96>(x, ldx, w, y, ldy, n_in, n_out, n_tok, st, w_aux, y_aux, ldy_aux); break;
        case 128: launch_rows<128>(x, ldx, w, y, ldy, n_in, n_out, n_tok, st, w_aux, y_aux, ldy_aux); break;
        case 160: launch_rows<160>(x, ldx, w, y, ldy, n_in, n_out, n_tok, st, w_aux, y_aux, ldy_aux); break;
        case 192: launch_rows<192>(x, ldx, w, y, ldy, n_in, n_out, n_tok, st, w_aux, y_aux, ldy_aux); break;
        case 224: launch_rows<224>(x, ldx, w, y, ldy, n_in, n_out, n_tok, st, w_aux, y_aux, ldy_aux); break;
        default: launch_rows<256>(x, ldx, w, y, ldy, n_in, n_out, n_tok, st, w_aux, y_aux, ldy_aux); break;
    }
}

void mmvf_chk_report() {
    unsigned long long h[8] = {};
    if (cudaMemcpyFromSymbol(h, g_mmvf_chk, sizeof(h)) != cudaSuccess) return;
    std::fprintf(stderr, "strata mmvf check: %llu accumulators compared, %llu differ; first: block %llu thread %llu n_in %llu fast %08llx plain %08llx\n", h[0], h[1], h[2], h[3], h[4], h[5], h[6]);
}
// BW-DENSE STRATA_SMALL_UNR bit 0: see bf16_f32_mmvf_multi_kernel (bw_dense_defaults.hpp: on for a 12.0 card, else off; the variable wins)
inline int bf16_parse_env_int(const char* v, int default_val) {
    if (!v || v[0] == '\0') return default_val;
    char* end = nullptr;
    const long parsed = std::strtol(v, &end, 10);
    if (end == v) return default_val;
    return static_cast<int>(parsed);
}
int mmvf_fast_bit() {
    const char* e = std::getenv("STRATA_SMALL_UNR");
    if (!e || e[0] == '\0' || strata::common::detail::env_flag_tristate("STRATA_SMALL_UNR") == 0) return 0;
    return bf16_parse_env_int(e, 0) & 1;
}
// AMD-Q STRATA_MMVF_CHECK=1 (with the switch on): the kernel also computes the plain read and counts the accumulators that differ (2 = check mode)
int mmvf_fast() {
    const int b = mmvf_fast_bit();
    if (b == 0) return 0;
    const bool chk = bf16_env_flag("STRATA_MMVF_CHECK", false);
    if (chk) {
        static std::atomic<bool> registered{false};
        if (!registered.exchange(true, std::memory_order_relaxed)) std::atexit(mmvf_chk_report);
    }
    return chk ? 2 : b;
}

bool mmvf_wave_on() {
    const bool yes = bf16_env_flag("STRATA_MMVF_WAVE", false);
    if (yes) {
        static std::atomic<bool> logged{false};
        if (!logged.exchange(true, std::memory_order_relaxed))
            std::fprintf(stderr, "strata mmvf wave: BF16 GEMVs of 1024..4096 (512-step) inputs as one wave32 per row (STRATA_MMVF_WAVE=1, bitwise)\n");
    }
    return yes;
}
template <int NIT, bool NT_LOAD>
void wave_launch_nit_nt(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy, int n_in, int n_out, int n_tok, cudaStream_t st) {
    if (n_in <= 0 || n_out <= 0 || n_tok <= 0) return;
    const unsigned blocks = (unsigned) ((std::size_t(n_out) + 3) / 4);
    switch (n_tok) {
        case 1: bf16_mmvf_wave_kernel<NIT, 1, true, NT_LOAD><<<blocks, 128, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out, n_tok); break;
        case 2: bf16_mmvf_wave_kernel<NIT, 2, true, NT_LOAD><<<blocks, 128, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out, n_tok); break;
        case 3: bf16_mmvf_wave_kernel<NIT, 3, true, NT_LOAD><<<blocks, 128, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out, n_tok); break;
        case 4: bf16_mmvf_wave_kernel<NIT, 4, true, NT_LOAD><<<blocks, 128, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out, n_tok); break;
        default: bf16_mmvf_wave_kernel<NIT, 8, false, NT_LOAD><<<blocks, 128, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out, n_tok); break;
    }
}
template <int NIT>
void wave_launch_nit(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy, int n_in, int n_out, int n_tok, cudaStream_t st) {
    const bool use_nt = bf16_nt_large_enabled((size_t) n_out * (size_t) n_in * sizeof(uint16_t));
    if (use_nt) wave_launch_nit_nt<NIT, true>(x, ldx, w, y, ldy, n_in, n_out, n_tok, st);
    else wave_launch_nit_nt<NIT, false>(x, ldx, w, y, ldy, n_in, n_out, n_tok, st);
}

void check_mmvf_launch(const char* name) {
    const cudaError_t result = cudaGetLastError();
    if (result != cudaSuccess)
        throw std::runtime_error(std::string(name) + " launch: " + cudaGetErrorString(result));
}

}  // namespace

#if defined(__linux__) && defined(STRATA_USE_HIP)
namespace {

// Unlike MMVF_ROWS (4 rows, variable K/T and row tails), each CTA here
// owns exactly two complete rows. At 256 outputs that leaves 128 CTAs for
// 60 CUs. Both matrices use independent bases and output token strides.
template <int T, bool INDEX>
__global__ void __launch_bounds__(256, 2)
mmvf_tile2_kernel(const float2* __restrict__ x, const uint32_t* w, float* y,
                  const uint32_t* query_w, float* query_y) {
    const int t = threadIdx.x;
    const auto rows = mmvf_tile2::map(blockIdx.x, INDEX);
    const uint32_t* weights = (rows.query ? query_w : w) + rows.first * 1024;
    float* out = (rows.query ? query_y : y) + rows.first;
    float2 acc[T]{};
    // All four independent loads per row can be in flight together; every
    // lane consumes its four pairs in precisely the original order.
#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int p = mmvf_tile2::pair(t, pass);
        const uint32_t a = __ldg(weights + p), b = __ldg(weights + 1024 + p);
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const float2 v = __ldg(x + k * 1024 + p);
            acc[k].x = mmvf_tile2::dot(a, v.x, v.y, acc[k].x);
            acc[k].y = mmvf_tile2::dot(b, v.x, v.y, acc[k].y);
        }
    }
    __shared__ alignas(16) float2 partials[T][8];
#pragma unroll
    for (int k = 0; k < T; ++k) {
        const float a = mmvf_warp_sum(acc[k].x), b = mmvf_warp_sum(acc[k].y);
        if ((t & 31) == 0) partials[k][t >> 5] = make_float2(a, b);
    }
    STRATA_HIP_LDS_BARRIER();
    if (t < 32) {
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const float2 p = t < 8 ? partials[k][t] : make_float2(0.f, 0.f);
            const float a = mmvf_warp_sum(p.x), b = mmvf_warp_sum(p.y);
            if (t == 0) {
                out[k * rows.stride] = a;
                out[k * rows.stride + 1] = b;
            }
        }
    }
}

bool mmvf_tile2_device() {
    static thread_local int last = -1;
    static thread_local bool supported = false;
    int device = -1;
    if (cudaGetDevice(&device) != cudaSuccess || device < 0) return false;
    if (device != last) {
        cudaDeviceProp props{};
        if (cudaGetDeviceProperties(&props, device) != cudaSuccess) return false;
        supported = props.warpSize == 32 && gfx_arch_is(props.gcnArchName, "gfx1101");
        last = device;
    }
    return supported;
}

template <int T, bool INDEX>
void launch_tile2(const float* x, const uint16_t* w, float* y, const uint16_t* qw, float* qy, cudaStream_t stream) {
    mmvf_tile2_kernel<T, INDEX><<<INDEX ? 320 : 128, 256, 0, stream>>>(
        reinterpret_cast<const float2*>(x), reinterpret_cast<const uint32_t*>(w), y,
        reinterpret_cast<const uint32_t*>(qw), qy);
    check_mmvf_launch("bf16_gemv_fp32_mmvf_tile2");
    // One witness per actual capture/launch shape, not a count of graph replays.
    static const int logged = std::fprintf(stderr, INDEX ? "strata mmvf index KQ: 2048x(128+512) T=%d gfx1101\n"
                                                         : "strata mmvf tile2: 2048x256 T=%d gfx1101\n", T);
    (void) logged;
}

} // namespace

bool bf16_gemv_fp32_mmvf_tile2(const float* x, const uint16_t* w, float* y, const uint16_t* qw, float* qy,
                                int64_t n_in, int64_t rows, int64_t query_rows, int tokens, void* stream) {
    if (!mmvf_tile2::shape(n_in, rows, query_rows, tokens)) return false;
    const bool index = query_rows != 0;
    if (!bf16_env_flag(index ? "STRATA_MMVF_INDEX_KQ" : "STRATA_MMVF_TILE2") ||
        !x || !w || !y || (index && (!qw || !qy)) || (!index && (qw || qy)) ||
        (reinterpret_cast<uintptr_t>(x) & 7u) ||
        ((reinterpret_cast<uintptr_t>(w) | reinterpret_cast<uintptr_t>(y) |
          reinterpret_cast<uintptr_t>(qw) | reinterpret_cast<uintptr_t>(qy)) & 3u) ||
        mmvf_rows_on() || mmvf_wave_on() || bf16_env_flag("STRATA_MMVF_CHECK") || !mmvf_tile2_device())
        return false;
    const auto st = static_cast<cudaStream_t>(stream);
    if (index) {
        if (tokens == 1) launch_tile2<1, true>(x, w, y, qw, qy, st);
        else launch_tile2<3, true>(x, w, y, qw, qy, st);
    } else {
        if (tokens == 1) launch_tile2<1, false>(x, w, y, nullptr, nullptr, st);
        else launch_tile2<3, false>(x, w, y, nullptr, nullptr, st);
    }
    return true;
}
#endif

bool bf16_gemv_fp32_mmvf_wave(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy, int64_t n_in, int64_t n_out,
                              int n_tok, void* stream) {
    if (n_tok < 1 || n_tok > 8 || n_out <= 0 || n_out > std::numeric_limits<int>::max() || x == nullptr || w == nullptr ||
        y == nullptr || ldx < n_in || ldy < n_out || (ldx & 1) != 0 ||
        (reinterpret_cast<uintptr_t>(x) & 7u) != 0 || (reinterpret_cast<uintptr_t>(w) & 3u) != 0 ||
        (reinterpret_cast<uintptr_t>(y) & 3u) != 0 || mmvf_block_size(n_in) != 256)
        return false;
    const cudaStream_t st = (cudaStream_t) stream;
    switch (n_in) {
        case 1024: wave_launch_nit<2>(x, ldx, w, y, ldy, (int) n_in, (int) n_out, n_tok, st); break;
        case 1536: wave_launch_nit<3>(x, ldx, w, y, ldy, (int) n_in, (int) n_out, n_tok, st); break;
        case 2048: wave_launch_nit<4>(x, ldx, w, y, ldy, (int) n_in, (int) n_out, n_tok, st); break;
        case 2560: wave_launch_nit<5>(x, ldx, w, y, ldy, (int) n_in, (int) n_out, n_tok, st); break;
        case 3072: wave_launch_nit<6>(x, ldx, w, y, ldy, (int) n_in, (int) n_out, n_tok, st); break;
        case 3584: wave_launch_nit<7>(x, ldx, w, y, ldy, (int) n_in, (int) n_out, n_tok, st); break;
        case 4096: wave_launch_nit<8>(x, ldx, w, y, ldy, (int) n_in, (int) n_out, n_tok, st); break;
        default: return false;
    }
    check_mmvf_launch("bf16_gemv_fp32_mmvf_wave");
    return true;
}

bool bf16_gemv_fp32_mmvf_multi_aux(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy,
                                   int64_t n_in, int64_t n_out, int n_tok, const uint16_t* w_aux, float* y_aux,
                                   int64_t ldy_aux, void* stream) {
    // exactly the conditions under which both calls would take the rows / multi kernels at the same block size
    if (n_out < 64 || n_out >= std::numeric_limits<int>::max() || n_tok < 2 || n_tok > 8 ||
        n_in <= 0 || n_in > std::numeric_limits<int>::max() || (n_in & 1) != 0 ||
        ldx < n_in || ldy < n_out || ldy_aux < 1 || (ldx & 1) != 0 ||
        x == nullptr || w == nullptr || y == nullptr || w_aux == nullptr || y_aux == nullptr ||
        (reinterpret_cast<uintptr_t>(x) & 7u) != 0 || (reinterpret_cast<uintptr_t>(w) & 3u) != 0 ||
        (reinterpret_cast<uintptr_t>(y) & 3u) != 0 || (reinterpret_cast<uintptr_t>(w_aux) & 3u) != 0 ||
        (reinterpret_cast<uintptr_t>(y_aux) & 3u) != 0)
        return false;
    const cudaStream_t st = (cudaStream_t) stream;
    if (mmvf_rows_on()) {
        dispatch_launch_rows(x, ldx, w, y, ldy, (int) n_in, (int) n_out, n_tok, st, w_aux, y_aux, ldy_aux);
        check_mmvf_launch("bf16_gemv_fp32_mmvf_multi_aux");
        return true;
    }
    if (mmvf_wave_on()) return false;
    const unsigned grid = (unsigned) n_out + 1u;
    const int fast = mmvf_fast();
#define STRATA_MMVF_AUX_M(N) case N: \
    switch (n_tok) { \
        case 2: launch_pdl(bf16_f32_mmvf_multi_kernel<N, 2, true, true>, dim3(grid), dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, n_tok, fast, w_aux, y_aux, ldy_aux); break; \
        case 3: launch_pdl(bf16_f32_mmvf_multi_kernel<N, 3, true, true>, dim3(grid), dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, n_tok, fast, w_aux, y_aux, ldy_aux); break; \
        case 4: launch_pdl(bf16_f32_mmvf_multi_kernel<N, 4, true, true>, dim3(grid), dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, n_tok, fast, w_aux, y_aux, ldy_aux); break; \
        case 5: launch_pdl(bf16_f32_mmvf_multi_kernel<N, 5, true, true>, dim3(grid), dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, n_tok, fast, w_aux, y_aux, ldy_aux); break; \
        case 6: launch_pdl(bf16_f32_mmvf_multi_kernel<N, 6, true, true>, dim3(grid), dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, n_tok, fast, w_aux, y_aux, ldy_aux); break; \
        default: launch_pdl(bf16_f32_mmvf_multi_kernel<N, 8, false, true>, dim3(grid), dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, n_tok, fast, w_aux, y_aux, ldy_aux); break; \
    } break
    switch (mmvf_block_size(n_in)) {
        STRATA_MMVF_AUX_M(32); STRATA_MMVF_AUX_M(64); STRATA_MMVF_AUX_M(96); STRATA_MMVF_AUX_M(128);
        STRATA_MMVF_AUX_M(160); STRATA_MMVF_AUX_M(192); STRATA_MMVF_AUX_M(224); STRATA_MMVF_AUX_M(256);
    }
#undef STRATA_MMVF_AUX_M
    check_mmvf_launch("bf16_gemv_fp32_mmvf_multi_aux");
    return true;
}

void bf16_gemv_fp32_mmvf_multi(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy,
                               int64_t n_in, int64_t n_out, int n_tok, void* stream) {
    if (n_tok < 1 || n_in <= 0 || n_in > std::numeric_limits<int>::max() ||
        n_out <= 0 || n_out > std::numeric_limits<int>::max() || ldx < n_in || ldy < n_out ||
        x == nullptr || w == nullptr || y == nullptr ||
        (reinterpret_cast<uintptr_t>(x) & 3u) || (reinterpret_cast<uintptr_t>(w) & 1u) ||
        (reinterpret_cast<uintptr_t>(y) & 3u) ||
        uint64_t(n_tok) > SIZE_MAX / sizeof(float) / uint64_t(ldx) ||
        uint64_t(n_tok) > SIZE_MAX / sizeof(float) / uint64_t(ldy))
        throw std::invalid_argument("bf16_gemv_fp32_mmvf_multi: invalid dimensions, stride or pointer alignment");
    if (n_tok == 1) { bf16_gemv_fp32_mmvf(x, w, y, n_in, n_out, stream); return; }
    const bool pair_aligned = (n_in & 1) == 0 && (ldx & 1) == 0 &&
        (reinterpret_cast<uintptr_t>(x) & 7u) == 0 && (reinterpret_cast<uintptr_t>(w) & 3u) == 0;
    if (!pair_aligned) {
        for (int i = 0; i < n_tok; ++i)
            bf16_gemv_fp32_mmvf(x + size_t(i) * ldx, w, y + size_t(i) * ldy, n_in, n_out, stream);
        return;
    }
    if (n_tok > kWindowMaxT) {
        for (int i = 0; i < n_tok;) {
            const int chunk = n_tok - i < kWindowMaxT ? n_tok - i : kWindowMaxT;
            bf16_gemv_fp32_mmvf_multi(x + size_t(i) * ldx, ldx, w, y + size_t(i) * ldy,
                                     ldy, n_in, n_out, chunk, stream);
            i += chunk;
        }
        return;
    }
    if (mmvf_wave_on() && bf16_gemv_fp32_mmvf_wave(x, ldx, w, y, ldy, n_in, n_out, n_tok, stream)) return;
    const cudaStream_t st = (cudaStream_t) stream;
#if defined(__linux__) && defined(STRATA_USE_HIP)
    if (n_out == 256 && n_tok == 3 && ldx == n_in && ldy == n_out &&
        bf16_gemv_fp32_mmvf_tile2(x, w, y, nullptr, nullptr, n_in, n_out, 0, n_tok, stream)) return;
#endif
    if (mmvf_rows_on() && n_out >= 64 && n_tok <= 8) {   // (the opt-in rows kernels hold 8 columns: a wider window takes the switch below)
        dispatch_launch_rows(x, ldx, w, y, ldy, (int) n_in, (int) n_out, n_tok, st);
        check_mmvf_launch("bf16_gemv_fp32_mmvf_multi");
        return;
    }
    // 9..16 rows (wide builds only): one exact instantiation per row count, each row's dot independent of the others.  7 and 8
    // rows stay with the default case below, the instantiation they always had.
#if STRATA_VERIFY_MAX_T > 8
#define STRATA_MMVF_W(N, T) case T: launch_pdl(bf16_f32_mmvf_multi_kernel<N, T, true, false>, dim3((unsigned) n_out), dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, n_tok, mmvf_fast(), (const uint16_t*) nullptr, (float*) nullptr, (int64_t) 0); break;
#if STRATA_VERIFY_MAX_T > 12
#define STRATA_MMVF_W13(N) STRATA_MMVF_W(N, 13) STRATA_MMVF_W(N, 14) STRATA_MMVF_W(N, 15) STRATA_MMVF_W(N, 16)
#else
#define STRATA_MMVF_W13(N)
#endif
#define STRATA_MMVF_WIDE(N) \
        STRATA_MMVF_W(N, 9) STRATA_MMVF_W(N, 10) STRATA_MMVF_W(N, 11) STRATA_MMVF_W(N, 12) \
        STRATA_MMVF_W13(N)
#else
#define STRATA_MMVF_WIDE(N)
#endif
#define STRATA_MMVF_M(N) case N: \
    switch (n_tok) { \
        STRATA_MMVF_WIDE(N) \
        case 2: launch_pdl(bf16_f32_mmvf_multi_kernel<N, 2, true, false>, dim3((unsigned) n_out), dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, n_tok, mmvf_fast(), (const uint16_t*) nullptr, (float*) nullptr, (int64_t) 0); break; \
        case 3: launch_pdl(bf16_f32_mmvf_multi_kernel<N, 3, true, false>, dim3((unsigned) n_out), dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, n_tok, mmvf_fast(), (const uint16_t*) nullptr, (float*) nullptr, (int64_t) 0); break; \
        case 4: launch_pdl(bf16_f32_mmvf_multi_kernel<N, 4, true, false>, dim3((unsigned) n_out), dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, n_tok, mmvf_fast(), (const uint16_t*) nullptr, (float*) nullptr, (int64_t) 0); break; \
        case 5: launch_pdl(bf16_f32_mmvf_multi_kernel<N, 5, true, false>, dim3((unsigned) n_out), dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, n_tok, mmvf_fast(), (const uint16_t*) nullptr, (float*) nullptr, (int64_t) 0); break; \
        case 6: launch_pdl(bf16_f32_mmvf_multi_kernel<N, 6, true, false>, dim3((unsigned) n_out), dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, n_tok, mmvf_fast(), (const uint16_t*) nullptr, (float*) nullptr, (int64_t) 0); break; \
        default: launch_pdl(bf16_f32_mmvf_multi_kernel<N, 8, false, false>, dim3((unsigned) n_out), dim3(N), 0, st, x, ldx, w, y, ldy, (int) n_in, n_tok, mmvf_fast(), (const uint16_t*) nullptr, (float*) nullptr, (int64_t) 0); break; \
    } break
    switch (mmvf_block_size(n_in)) {
        STRATA_MMVF_M(32); STRATA_MMVF_M(64); STRATA_MMVF_M(96); STRATA_MMVF_M(128);
        STRATA_MMVF_M(160); STRATA_MMVF_M(192); STRATA_MMVF_M(224); STRATA_MMVF_M(256);
    }
#undef STRATA_MMVF_M
#undef STRATA_MMVF_WIDE
#ifdef STRATA_MMVF_W
#undef STRATA_MMVF_W
#endif
#ifdef STRATA_MMVF_W13
#undef STRATA_MMVF_W13
#endif
    check_mmvf_launch("bf16_gemv_fp32_mmvf_multi");
}

void bf16_gemv_fp32_mmvf(const float* x, const uint16_t* w, float* y,
                         int64_t n_in, int64_t n_out, void* stream) {
    if (n_in <= 0 || n_in > std::numeric_limits<int>::max() ||
        n_out <= 0 || n_out > std::numeric_limits<int>::max())
        throw std::invalid_argument("bf16_gemv_fp32_mmvf: require positive n_in and n_out <= INT_MAX");
    if (x == nullptr || w == nullptr || y == nullptr ||
        (reinterpret_cast<uintptr_t>(x) & 3u) || (reinterpret_cast<uintptr_t>(w) & 1u) ||
        (reinterpret_cast<uintptr_t>(y) & 3u))
        throw std::invalid_argument("bf16_gemv_fp32_mmvf: null or misaligned pointer");
    if ((n_in & 1) || (reinterpret_cast<uintptr_t>(x) & 7u) || (reinterpret_cast<uintptr_t>(w) & 3u)) {
#define STRATA_MMVF_SCALAR(N) case N: \
        bf16_f32_mmvf_kernel<N, true><<<(unsigned) n_out, N, 0, (cudaStream_t) stream>>>(x, w, y, (int) n_in, 0); break
        switch (mmvf_block_size(n_in)) {
            STRATA_MMVF_SCALAR(32); STRATA_MMVF_SCALAR(64); STRATA_MMVF_SCALAR(96); STRATA_MMVF_SCALAR(128);
            STRATA_MMVF_SCALAR(160); STRATA_MMVF_SCALAR(192); STRATA_MMVF_SCALAR(224); STRATA_MMVF_SCALAR(256);
        }
#undef STRATA_MMVF_SCALAR
        check_mmvf_launch("bf16_gemv_fp32_mmvf_scalar");
        return;
    }
    if (mmvf_wave_on() && bf16_gemv_fp32_mmvf_wave(x, n_in, w, y, n_out, n_in, n_out, 1, stream)) return;   // STRATA_MMVF_WAVE=1
    const cudaStream_t st = (cudaStream_t) stream;
#if defined(__linux__) && defined(STRATA_USE_HIP)
    if (n_out == 256 && bf16_gemv_fp32_mmvf_tile2(x, w, y, nullptr, nullptr, n_in, n_out, 0, 1, stream)) return;
#endif
#define STRATA_MMVF_CASE(N) case N: \
    bf16_f32_mmvf_kernel<N><<<(unsigned) n_out, N, 0, st>>>(x, w, y, (int) n_in, mmvf_fast()); break
    switch (mmvf_block_size(n_in)) {
        STRATA_MMVF_CASE(32);
        STRATA_MMVF_CASE(64);
        STRATA_MMVF_CASE(96);
        STRATA_MMVF_CASE(128);
        STRATA_MMVF_CASE(160);
        STRATA_MMVF_CASE(192);
        STRATA_MMVF_CASE(224);
        STRATA_MMVF_CASE(256);
    }
#undef STRATA_MMVF_CASE
    check_mmvf_launch("bf16_gemv_fp32_mmvf");
}

void bf16_gemv_fp32_mmvf_cols(const float* x, const uint16_t* w, float* y, int64_t n_in, int64_t n_out, int ncols,
                              void* stream) {
    if (ncols <= 0 || n_in <= 0 || n_out <= 0) return;
    // Wider compiled windows avoid rereading router weights for each group of 8.
    // Existing opt-in wave/rows diagnostics retain their established dispatch.
    const int group = kWindowMaxT > 8 && bf16_env_flag("STRATA_MMVF_COLS_WIDE") &&
                      !mmvf_rows_on() && !mmvf_wave_on() && !bf16_env_flag("STRATA_MMVF_CHECK")
                    ? kWindowMaxT : kVerifyNarrowT;
    for (int c0 = 0; c0 < ncols;) {
        const int nc = ncols - c0 < group ? ncols - c0 : group;
        if (nc == 1) bf16_gemv_fp32_mmvf(x + (size_t) c0 * n_in, w, y + (size_t) c0 * n_out, n_in, n_out, stream);
        else bf16_gemv_fp32_mmvf_multi(x + (size_t) c0 * n_in, n_in, w, y + (size_t) c0 * n_out, n_out, n_in, n_out, nc,
                                       stream);
        c0 += nc;
    }
}

}  // namespace strata::kernels
