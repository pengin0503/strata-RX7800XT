// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND Apache-2.0
//
// engine/src/kernels/hip/gfx1101_fused_gr_wmma.cuh
// Ported from MistVVK/XeStrata (xe0.2.23-4, src/kernels/xe/fused_gr.cpp & amd_wmma.hpp)
// commits ff88251989d974216198c542f75bed25625184b0, 1a88c1d28626a9be295722022324004a764b1735.
//
// Target: AMD Radeon RX 7800 XT (gfx1101, RDNA3, Wave32, 60 CUs, 64 KiB LDS/WG, ROCm 10.2).
// Locked constraints:
//   - ZERO edits to engine/include/strata/
//   - ZERO modifications to CUDA/sm_86 code
//   - ZERO raw v_dot4_i32_i8 asm
//   - ZERO static float* s_scratch
//   - ZERO hipMalloc during HIP-Graph capture (SCR = 0 B)
//
// CRITICAL gfx1101 (RDNA3) WMMA layout vs gfx1200 (RDNA4):
//   - Builtins: __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32 / _f16_w32 (NO _gfx12 suffix).
//   - Fragment width: KN = 16 elements/lane (32 B = 8 VGPRs; lanes 16..31 replicate lanes 0..15).
//   - Accumulator C/D row mapping: row_of(hi, e) = 2 * e + hi (even/odd interleaved; NOT 8 * hi + e).
#pragma once

#if defined(__HIP_PLATFORM_AMD__)

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace strata::kernels::hip::wmma_gr {

static constexpr int HC = 4;

// RDNA3 Wave32 16x16x16 WMMA vector types (KN = 16).
using fv8_t      = float   __attribute__((ext_vector_type(8)));
using bf16x16_t  = short   __attribute__((ext_vector_type(16)));
using f16x16_t   = _Float16 __attribute__((ext_vector_type(16)));
using half8_s16  = short   __attribute__((ext_vector_type(8)));

__device__ __forceinline__ int wmma_lane16(int lane) { return lane & 15; }
__device__ __forceinline__ int wmma_half(int lane)   { return lane >> 4; }
__device__ __forceinline__ int wmma_d_row(int hi, int e) { return 2 * e + hi; }

__device__ __forceinline__ fv8_t wmma_fill(float x) {
    return fv8_t{x, x, x, x, x, x, x, x};
}

__device__ __forceinline__ fv8_t wmma_bf16_f32(bf16x16_t a, bf16x16_t b, fv8_t c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
}

__device__ __forceinline__ fv8_t wmma_f16_f32(f16x16_t a, f16x16_t b, fv8_t c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}

// Bank-conflict-free XOR swizzle for 16 B (8 x 16-bit) chunks per row (no padding):
//   - KC == 32 (4 x 16 B chunks/row): chunk ^ ((row >> 1) & 3)
//   - KC == 64 (8 x 16 B chunks/row): chunk ^ (row & 7)
template <int KC>
__device__ __forceinline__ int swiz_chunk(int row, int chunk) {
    static_assert(KC == 32 || KC == 64, "swiz_chunk supports KC=32 or KC=64");
    if constexpr (KC == 32) return chunk ^ ((row >> 1) & 3);
    else return chunk ^ (row & 7);
}

// gfx1101 KN=16 BF16 fragment load from XOR-swizzled LDS: two 16 B ds_load_b128 loads.
// Lanes 16..31 replicate lanes 0..15 automatically via lane & 15.
template <int KC>
__device__ __forceinline__ bf16x16_t load_swiz_bf16(const uint16_t* base, int row0, int kk, int lane) {
    const int row = row0 + wmma_lane16(lane);
    const uint16_t* rptr = base + static_cast<size_t>(row) * KC;
    const int c0 = kk >> 3;
    const uint4 v0 = *reinterpret_cast<const uint4*>(rptr + static_cast<size_t>(swiz_chunk<KC>(row, c0)) * 8u);
    const uint4 v1 = *reinterpret_cast<const uint4*>(rptr + static_cast<size_t>(swiz_chunk<KC>(row, c0 + 1)) * 8u);
    const uint32_t w[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
    return __builtin_bit_cast(bf16x16_t, w);
}

// Portable round-to-nearest-even FP32 -> BF16 conversion (zero PTX asm).
__device__ __forceinline__ uint16_t bf16_from_f32(float x) {
    uint32_t u = __float_as_uint(x);
    if ((u & 0x7F800000u) == 0x7F800000u) {
        if ((u & 0x007FFFFFu) != 0u) return static_cast<uint16_t>((u >> 16) | 0x0040u); // quiet NaN
        return static_cast<uint16_t>(u >> 16);
    }
    const uint32_t round_bias = 0x00007FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + round_bias) >> 16);
}

__device__ __forceinline__ uint32_t pack_bf16x2(float f0, float f1) {
    return static_cast<uint32_t>(bf16_from_f32(f0)) |
           (static_cast<uint32_t>(bf16_from_f32(f1)) << 16);
}

__device__ __forceinline__ void unpack_bf16x8(const uint4& u, float4& lo, float4& hi) {
    lo = make_float4(__uint_as_float(u.x << 16), __uint_as_float(u.x & 0xFFFF0000u),
                     __uint_as_float(u.y << 16), __uint_as_float(u.y & 0xFFFF0000u));
    hi = make_float4(__uint_as_float(u.z << 16), __uint_as_float(u.z & 0xFFFF0000u),
                     __uint_as_float(u.w << 16), __uint_as_float(u.w & 0xFFFF0000u));
}

__device__ __forceinline__ uint16_t f16_from_f32_sat(float x) {
    return __builtin_bit_cast(uint16_t, __float2half_rn(x));
}

__device__ __forceinline__ float f32_from_f16_bits(uint16_t h) {
    return __half2float(__builtin_bit_cast(__half, h));
}

__device__ __forceinline__ float warp_sum_w32(float v) {
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x168, 0xF, 0xF, true));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x164, 0xF, 0xF, true));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x162, 0xF, 0xF, true));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x161, 0xF, 0xF, true));
    v += __int_as_float(__builtin_amdgcn_permlanex16(__float_as_int(v), __float_as_int(v), 0x76543210u, 0xFEDCBA98u, false, false));
    return v;
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

// ============================================================================
// 1. FusedGrUpMixWmKernel (BM=64, BN=32, BK=32, 4 waves = 128 thr, 24 KiB LDS)
// ============================================================================
// 24 KiB double-buffered LDS <= 32 KiB -> 2 WGs/CU on gfx1101 (60 CUs).
// Computes:
//   g[t, c, d] = xn[t, c, d] * sigmoid(sum_k lo16[t, k] * w_up[c*N + d, k])
//   mixed[t, d] = (1/HC) * sum_c g[t, c, d]
// Caller owns all device buffers (SCR = 0 B, zero static scratch).
template <int N, int LR>
__global__ __launch_bounds__(128, 2)
void FusedGrUpMixWmKernel(
    const uint16_t* __restrict__ lo16,   // [T, LR] BF16
    const uint16_t* __restrict__ w_up,   // [HC * N, LR] BF16
    const uint16_t* __restrict__ xn16,   // [T, HC * N] BF16
    float* __restrict__ mixed,           // [T, N] FP32 (nullable)
    uint16_t* __restrict__ mixed16,      // [T, N] BF16 (nullable)
    uint16_t* __restrict__ mixed_h,      // [T, N] FP16 (nullable)
    uint16_t* __restrict__ mixed16_lo,   // [T, N] BF16 low copy (nullable)
    int64_t T) {
    static constexpr int D = N * HC;
    static constexpr int BM = 64;
    static constexpr int BN = 32;
    static constexpr int BK = 32;
    static constexpr int SGM = 2;
    static constexpr int WGN = 2;
    static constexpr size_t kSaHalves = static_cast<size_t>(BM) * BK;         // 2048 halves (4 KiB)
    static constexpr size_t kSbHalves = static_cast<size_t>(HC) * BN * BK;    // 4096 halves (8 KiB)
    static constexpr size_t kStageHalves = kSaHalves + kSbHalves;             // 6144 halves (12 KiB)
    static constexpr size_t kSmemBytes = 2u * kStageHalves * sizeof(uint16_t);// 24 KiB (2 WGs/CU)
    static_assert(LR % BK == 0 && N % BN == 0, "FusedGrUpMixWmKernel requires LR % 32 == 0 and N % 32 == 0");
    static_assert(kSmemBytes == 24576u, "Expected 24 KiB LDS");

    __shared__ __align__(16) uint16_t sm_base[2u * kStageHalves];

    const int64_t t0 = static_cast<int64_t>(blockIdx.y) * BM;
    const int d0 = static_cast<int>(blockIdx.x) * BN;
    const int tid = static_cast<int>(threadIdx.x);
    const int sg_id = tid >> 5;   // 0..3
    const int lane = tid & 31;    // 0..31
    const int sg_m = sg_id / WGN; // 0..1 (32 tokens)
    const int sg_n = sg_id % WGN; // 0..1 (16 cols)
    const int lo = wmma_lane16(lane);
    const int hi = wmma_half(lane);

    fv8_t acc[HC][SGM];
#pragma unroll
    for (int c = 0; c < HC; ++c) {
#pragma unroll
        for (int mt = 0; mt < SGM; ++mt) acc[c][mt] = wmma_fill(0.0f);
    }

    // 128 threads load 64x32 s_a (2 uint4/thr) and 4x32x32 s_b (4 uint4/thr) with clamped unconditional loads.
    const int a_r0 = tid >> 2;  // 0..31
    const int a_r1 = a_r0 + 32;
    const int a_c8 = tid & 3;   // 0..3
    const int a_sc0 = swiz_chunk<BK>(a_r0, a_c8);
    const int a_sc1 = swiz_chunk<BK>(a_r1, a_c8);
    const int b_r0 = tid >> 2;  // 0..31
    const int b_c8 = tid & 3;   // 0..3
    const int64_t t_last = (T > 0) ? (T - 1) : 0;

    auto load_regs = [&](int k0, uint4 (&av)[2], uint4 (&bv)[HC]) {
        const int64_t tr0 = (t0 + a_r0 <= t_last) ? (t0 + a_r0) : t_last;
        const int64_t tr1 = (t0 + a_r1 <= t_last) ? (t0 + a_r1) : t_last;
        const int64_t ak = static_cast<int64_t>(k0 + a_c8 * 8);
        av[0] = *reinterpret_cast<const uint4*>(lo16 + tr0 * LR + ak);
        av[1] = *reinterpret_cast<const uint4*>(lo16 + tr1 * LR + ak);
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            bv[c] = *reinterpret_cast<const uint4*>(
                w_up + (static_cast<int64_t>(c) * N + d0 + b_r0) * LR + static_cast<int64_t>(k0 + b_c8 * 8));
        }
    };

    auto store_lds = [&](int stage, const uint4 (&av)[2], const uint4 (&bv)[HC]) {
        uint16_t* s_a = sm_base + static_cast<size_t>(stage) * kStageHalves;
        uint16_t* s_b = s_a + kSaHalves;
        *reinterpret_cast<uint4*>(s_a + static_cast<size_t>(a_r0) * BK + static_cast<size_t>(a_sc0) * 8u) = av[0];
        *reinterpret_cast<uint4*>(s_a + static_cast<size_t>(a_r1) * BK + static_cast<size_t>(a_sc1) * 8u) = av[1];
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            const int row = c * BN + b_r0;
            *reinterpret_cast<uint4*>(s_b + static_cast<size_t>(row) * BK +
                                      static_cast<size_t>(swiz_chunk<BK>(row, b_c8)) * 8u) = bv[c];
        }
    };

    constexpr int kSteps = LR / BK;
    uint4 av[2];
    uint4 bv[HC];
    load_regs(0, av, bv);
    store_lds(0, av, bv);
    __syncthreads();

    for (int step = 0; step < kSteps; ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        const bool has_next = (step + 1 < kSteps);
        if (has_next) load_regs((step + 1) * BK, av, bv);

        const uint16_t* s_a = sm_base + static_cast<size_t>(cur) * kStageHalves;
        const uint16_t* s_b = s_a + kSaHalves;
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            bf16x16_t af[SGM];
#pragma unroll
            for (int mt = 0; mt < SGM; ++mt) {
                af[mt] = load_swiz_bf16<BK>(s_a, sg_m * 32 + mt * 16, kk, lane);
            }
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                const bf16x16_t bf = load_swiz_bf16<BK>(s_b, c * BN + sg_n * 16, kk, lane);
#pragma unroll
                for (int mt = 0; mt < SGM; ++mt) {
                    acc[c][mt] = wmma_bf16_f32(af[mt], bf, acc[c][mt]);
                }
            }
        }
        if (has_next) {
            store_lds(nxt, av, bv);
            __syncthreads();
        }
    }

    constexpr float kInvHc = 1.0f / static_cast<float>(HC);
    const int d_col = d0 + sg_n * 16 + lo;
#pragma unroll
    for (int mt = 0; mt < SGM; ++mt) {
        const int m_base = sg_m * 32 + mt * 16;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int64_t tok = t0 + m_base + wmma_d_row(hi, e);
            if (tok < T) {
                float sum = 0.0f;
#pragma unroll
                for (int c = 0; c < HC; ++c) {
                    const uint16_t x_bits = xn16[tok * D + static_cast<int64_t>(c) * N + d_col];
                    const float x_val = __uint_as_float(static_cast<uint32_t>(x_bits) << 16);
                    sum = fmaf(x_val, sigmoid_f32(acc[c][mt][e]), sum);
                }
                const float mv = sum * kInvHc;
                const size_t out_idx = static_cast<size_t>(tok) * N + d_col;
                if (mixed != nullptr)      mixed[out_idx] = mv;
                if (mixed16 != nullptr)    mixed16[out_idx] = bf16_from_f32(mv);
                if (mixed_h != nullptr)    mixed_h[out_idx] = f16_from_f32_sat(mv);
                if (mixed16_lo != nullptr) mixed16_lo[out_idx] = bf16_from_f32(mv);
            }
        }
    }
}

// ============================================================================
// 2. HcWriteWmKernel (BM=2, uint4 16 B aligned, single byte SLM slab)
// ============================================================================
// MODE: 0=norm+inj, 1=write(f32)+norm+inj, 2=moe_combine(f32/f32)+write+norm+inj,
//       3=moe_combine(bf16/f32)+write+norm+inj, 4=moe_combine(bf16/bf16)+write+norm+inj,
//       5=write(bf16)+norm+inj.
template <int Nt, int MODE, bool R_F16 = false>
__global__ __launch_bounds__(Nt / 8, 3)
void HcWriteWmKernel(
    const void* __restrict__ Dm,
    const int32_t* __restrict__ slot,
    const float* __restrict__ w_exp,
    const void* __restrict__ shared,
    const float* __restrict__ sg_ptr,
    int k,
    void* __restrict__ R,
    const void* __restrict__ bo,
    const float* __restrict__ inj_prev,
    int64_t inj_ld,
    const float* __restrict__ w_norm_next,
    const uint16_t* __restrict__ w_inj_next,
    float eps,
    float* __restrict__ rs_out,
    uint16_t* __restrict__ xn16,
    float* __restrict__ inj_next,
    int64_t T) {
    static constexpr int BM = 2;
    static constexpr int kWg = Nt / 8;       // 256 (Nt=2048) or 320 (Nt=2560)
    static constexpr int kWarps = kWg / 32;  // 8 or 10
    static constexpr int kN4 = Nt / 4;
    static constexpr int kN8 = Nt / 8;
    static constexpr int Dt = Nt * HC;
    static constexpr int kMaxK = 16;
    static constexpr bool BF16_DM = (MODE == 3 || MODE == 4);
    static constexpr bool BF16_SH = (MODE == 4);

    static constexpr size_t kSlmRowOff = 0u;
    static constexpr size_t kSlmRedOff = kSlmRowOff + sizeof(int64_t) * BM * kMaxK;
    static constexpr size_t kSlmInjOff = kSlmRedOff + sizeof(float) * HC * BM * kWarps;
    static constexpr size_t kSlmWOff   = kSlmInjOff + sizeof(float) * BM * HC * kWarps;
    static constexpr size_t kSlmSgOff  = kSlmWOff   + sizeof(float) * BM * kMaxK;
    static constexpr size_t kSlmScOff  = kSlmSgOff  + sizeof(float) * BM;
    static constexpr size_t kSlmBytes  = (kSlmScOff + sizeof(float) * BM * HC + 63u) & ~size_t{63u};
    static_assert(Nt % 256 == 0, "HcWriteWmKernel requires Nt % 256 == 0");

    __shared__ __align__(64) uint8_t sm_slab[kSlmBytes];
    auto* sh_row = reinterpret_cast<int64_t*>(sm_slab + kSlmRowOff);
    auto* sh_red = reinterpret_cast<float*>(sm_slab + kSlmRedOff);
    auto* sh_inj = reinterpret_cast<float*>(sm_slab + kSlmInjOff);
    auto* sh_w   = reinterpret_cast<float*>(sm_slab + kSlmWOff);
    auto* sh_sg  = reinterpret_cast<float*>(sm_slab + kSlmSgOff);
    auto* sh_sc  = reinterpret_cast<float*>(sm_slab + kSlmScOff);

    const int64_t t0 = static_cast<int64_t>(blockIdx.x) * BM;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int d = tid * 8;
    const int live = (T - t0 < BM) ? static_cast<int>(T - t0) : BM;
    if (live <= 0) return;
    const bool do_inj = (w_inj_next != nullptr && inj_next != nullptr);

    // Stage inj_prev before inj_next may be overwritten (supports inj_prev == inj_next aliasing).
    if constexpr (MODE != 0) {
        if (tid < BM * HC) {
            const int m = tid / HC;
            const int c = tid - m * HC;
            const float ip = (m < live) ? inj_prev[static_cast<int64_t>(t0 + m) * inj_ld + c] : 0.0f;
            sh_sc[tid] = 2.0f * sigmoid_f32(ip / static_cast<float>(HC));
        }
        if constexpr (MODE == 1 || MODE == 5) __syncthreads();
    }

    float4 bo_lo[BM], bo_hi[BM];
    if constexpr (MODE == 1) {
        const auto* bp = reinterpret_cast<const float*>(bo);
#pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < live) {
                const float* p = bp + static_cast<size_t>(t0 + m) * Nt + d;
                bo_lo[m] = *reinterpret_cast<const float4*>(p);
                bo_hi[m] = *reinterpret_cast<const float4*>(p + 4);
            } else {
                bo_lo[m] = make_float4(0.f, 0.f, 0.f, 0.f);
                bo_hi[m] = make_float4(0.f, 0.f, 0.f, 0.f);
            }
        }
    } else if constexpr (MODE == 5) {
        const auto* bp16 = reinterpret_cast<const uint16_t*>(bo);
#pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < live) {
                const uint4 u = *reinterpret_cast<const uint4*>(bp16 + static_cast<size_t>(t0 + m) * Nt + d);
                unpack_bf16x8(u, bo_lo[m], bo_hi[m]);
            } else {
                bo_lo[m] = make_float4(0.f, 0.f, 0.f, 0.f);
                bo_hi[m] = make_float4(0.f, 0.f, 0.f, 0.f);
            }
        }
    } else if constexpr (MODE >= 2 && MODE <= 4) {
        if (tid < BM * kMaxK) {
            const int m = tid / kMaxK;
            const int e = tid - m * kMaxK;
            if (m < live && e < k) {
                const int64_t idx = static_cast<int64_t>(t0 + m) * k + e;
                sh_row[tid] = static_cast<int64_t>(slot[idx]);
                sh_w[tid]   = w_exp[idx];
            } else {
                sh_row[tid] = -1;
                sh_w[tid]   = 0.0f;
            }
        }
        if (sg_ptr != nullptr && tid < BM) {
            sh_sg[tid] = (tid < live) ? sg_ptr[t0 + tid] : 0.0f;
        }
        __syncthreads();

        auto load_dm8 = [&](int64_t row, float4& lo, float4& hi) {
            if constexpr (BF16_DM) {
                const uint4 u = *(reinterpret_cast<const uint4*>(Dm) + static_cast<size_t>(row) * kN8 + tid);
                unpack_bf16x8(u, lo, hi);
            } else {
                const float4* p = reinterpret_cast<const float4*>(Dm) +
                                  static_cast<size_t>(row) * kN4 + static_cast<size_t>(tid) * 2u;
                lo = p[0];
                hi = p[1];
            }
        };
        auto load_sh8 = [&](int64_t row, float4& lo, float4& hi) {
            if constexpr (BF16_SH) {
                const uint4 u = *(reinterpret_cast<const uint4*>(shared) + static_cast<size_t>(row) * kN8 + tid);
                unpack_bf16x8(u, lo, hi);
            } else {
                const float4* p = reinterpret_cast<const float4*>(shared) +
                                  static_cast<size_t>(row) * kN4 + static_cast<size_t>(tid) * 2u;
                lo = p[0];
                hi = p[1];
            }
        };

#pragma unroll
        for (int m = 0; m < BM; ++m) {
            bo_lo[m] = make_float4(0.f, 0.f, 0.f, 0.f);
            bo_hi[m] = make_float4(0.f, 0.f, 0.f, 0.f);
        }
        for (int e = 0; e < k; ++e) {
#pragma unroll
            for (int m = 0; m < BM; ++m) {
                const float we = sh_w[m * kMaxK + e];
                const int64_t re = sh_row[m * kMaxK + e];
                if (we != 0.0f && re >= 0) {
                    float4 vlo, vhi;
                    load_dm8(re, vlo, vhi);
                    bo_lo[m].x += vlo.x * we; bo_lo[m].y += vlo.y * we;
                    bo_lo[m].z += vlo.z * we; bo_lo[m].w += vlo.w * we;
                    bo_hi[m].x += vhi.x * we; bo_hi[m].y += vhi.y * we;
                    bo_hi[m].z += vhi.z * we; bo_hi[m].w += vhi.w * we;
                }
            }
        }
        if (shared != nullptr) {
#pragma unroll
            for (int m = 0; m < BM; ++m) {
                if (m < live) {
                    float4 slo, shi;
                    load_sh8(t0 + m, slo, shi);
                    if (sg_ptr != nullptr) {
                        const float sg_s = sh_sg[m];
                        slo.x *= sg_s; slo.y *= sg_s; slo.z *= sg_s; slo.w *= sg_s;
                        shi.x *= sg_s; shi.y *= sg_s; shi.z *= sg_s; shi.w *= sg_s;
                    }
                    bo_lo[m].x += slo.x; bo_lo[m].y += slo.y; bo_lo[m].z += slo.z; bo_lo[m].w += slo.w;
                    bo_hi[m].x += shi.x; bo_hi[m].y += shi.y; bo_hi[m].z += shi.z; bo_hi[m].w += shi.w;
                }
            }
        }
    }

    float inj_acc[BM][HC];
#pragma unroll
    for (int m = 0; m < BM; ++m) {
#pragma unroll
        for (int co = 0; co < HC; ++co) inj_acc[m][co] = 0.0f;
    }

    for (int c = 0; c < HC; ++c) {
        const float* wn_p = w_norm_next + static_cast<size_t>(c) * Nt + d;
        const float4 w_lo = *reinterpret_cast<const float4*>(wn_p);
        const float4 w_hi = *reinterpret_cast<const float4*>(wn_p + 4);
        float4 vx_lo[BM], vx_hi[BM];
        float ss[BM];

#pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < live) {
                const int64_t row = (t0 + m) * HC + c;
                float4 r_lo, r_hi;
                if constexpr (R_F16) {
                    const uint4 ru = *reinterpret_cast<const uint4*>(
                        reinterpret_cast<const uint16_t*>(R) + static_cast<size_t>(row) * Nt + d);
                    r_lo = make_float4(f32_from_f16_bits(static_cast<uint16_t>(ru.x)),
                                       f32_from_f16_bits(static_cast<uint16_t>(ru.x >> 16)),
                                       f32_from_f16_bits(static_cast<uint16_t>(ru.y)),
                                       f32_from_f16_bits(static_cast<uint16_t>(ru.y >> 16)));
                    r_hi = make_float4(f32_from_f16_bits(static_cast<uint16_t>(ru.z)),
                                       f32_from_f16_bits(static_cast<uint16_t>(ru.z >> 16)),
                                       f32_from_f16_bits(static_cast<uint16_t>(ru.w)),
                                       f32_from_f16_bits(static_cast<uint16_t>(ru.w >> 16)));
                } else {
                    const float* rp = reinterpret_cast<const float*>(R) + static_cast<size_t>(row) * Nt + d;
                    r_lo = *reinterpret_cast<const float4*>(rp);
                    r_hi = *reinterpret_cast<const float4*>(rp + 4);
                }
                float4 x_lo, x_hi;
                if constexpr (MODE == 0) {
                    x_lo = r_lo;
                    x_hi = r_hi;
                } else {
                    const float scc = sh_sc[m * HC + c];
                    x_lo = make_float4(fmaf(bo_lo[m].x, scc, r_lo.x), fmaf(bo_lo[m].y, scc, r_lo.y),
                                       fmaf(bo_lo[m].z, scc, r_lo.z), fmaf(bo_lo[m].w, scc, r_lo.w));
                    x_hi = make_float4(fmaf(bo_hi[m].x, scc, r_hi.x), fmaf(bo_hi[m].y, scc, r_hi.y),
                                       fmaf(bo_hi[m].z, scc, r_hi.z), fmaf(bo_hi[m].w, scc, r_hi.w));
                    if constexpr (R_F16) {
                        uint4 out_r;
                        out_r.x = static_cast<uint32_t>(f16_from_f32_sat(x_lo.x)) |
                                  (static_cast<uint32_t>(f16_from_f32_sat(x_lo.y)) << 16);
                        out_r.y = static_cast<uint32_t>(f16_from_f32_sat(x_lo.z)) |
                                  (static_cast<uint32_t>(f16_from_f32_sat(x_lo.w)) << 16);
                        out_r.z = static_cast<uint32_t>(f16_from_f32_sat(x_hi.x)) |
                                  (static_cast<uint32_t>(f16_from_f32_sat(x_hi.y)) << 16);
                        out_r.w = static_cast<uint32_t>(f16_from_f32_sat(x_hi.z)) |
                                  (static_cast<uint32_t>(f16_from_f32_sat(x_hi.w)) << 16);
                        *reinterpret_cast<uint4*>(reinterpret_cast<uint16_t*>(R) +
                                                  static_cast<size_t>(row) * Nt + d) = out_r;
                    } else {
                        float* rp = reinterpret_cast<float*>(R) + static_cast<size_t>(row) * Nt + d;
                        *reinterpret_cast<float4*>(rp) = x_lo;
                        *reinterpret_cast<float4*>(rp + 4) = x_hi;
                    }
                }
                vx_lo[m] = x_lo;
                vx_hi[m] = x_hi;
                float s = fmaf(x_lo.x, x_lo.x, 0.0f);
                s = fmaf(x_lo.y, x_lo.y, s);
                s = fmaf(x_lo.z, x_lo.z, s);
                s = fmaf(x_lo.w, x_lo.w, s);
                s = fmaf(x_hi.x, x_hi.x, s);
                s = fmaf(x_hi.y, x_hi.y, s);
                s = fmaf(x_hi.z, x_hi.z, s);
                ss[m] = fmaf(x_hi.w, x_hi.w, s);
            } else {
                vx_lo[m] = make_float4(0.f, 0.f, 0.f, 0.f);
                vx_hi[m] = make_float4(0.f, 0.f, 0.f, 0.f);
                ss[m] = 0.0f;
            }
        }

        float* sh_c = sh_red + static_cast<ptrdiff_t>(c) * BM * kWarps;
#pragma unroll
        for (int m = 0; m < BM; ++m) {
            const float ws = warp_sum_w32(ss[m]);
            if (lane == 0) sh_c[m * kWarps + warp] = ws;
        }
        __syncthreads();

        float rs[BM];
#pragma unroll
        for (int m = 0; m < BM; ++m) {
            float tot = 0.0f;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) tot += sh_c[m * kWarps + w];
            rs[m] = rsqrtf(tot / static_cast<float>(Nt) + eps);
        }
        if (tid == 0 && rs_out != nullptr) {
#pragma unroll
            for (int m = 0; m < BM; ++m) {
                if (m < live) rs_out[static_cast<size_t>(t0 + m) * HC + c] = rs[m];
            }
        }

        uint4 xh_u[BM];
#pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < live) {
                const int64_t row = (t0 + m) * HC + c;
                const float4 vlo = make_float4(vx_lo[m].x * rs[m] * w_lo.x, vx_lo[m].y * rs[m] * w_lo.y,
                                               vx_lo[m].z * rs[m] * w_lo.z, vx_lo[m].w * rs[m] * w_lo.w);
                const float4 vhi = make_float4(vx_hi[m].x * rs[m] * w_hi.x, vx_hi[m].y * rs[m] * w_hi.y,
                                               vx_hi[m].z * rs[m] * w_hi.z, vx_hi[m].w * rs[m] * w_hi.w);
                const uint4 pu = make_uint4(pack_bf16x2(vlo.x, vlo.y), pack_bf16x2(vlo.z, vlo.w),
                                            pack_bf16x2(vhi.x, vhi.y), pack_bf16x2(vhi.z, vhi.w));
                *reinterpret_cast<uint4*>(xn16 + static_cast<size_t>(row) * Nt + d) = pu;
                xh_u[m] = pu;
            } else {
                xh_u[m] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (do_inj) {
            float4 xrf_lo[BM], xrf_hi[BM];
#pragma unroll
            for (int m = 0; m < BM; ++m) unpack_bf16x8(xh_u[m], xrf_lo[m], xrf_hi[m]);
#pragma unroll
            for (int co = 0; co < HC; ++co) {
                const uint4 wiu = *reinterpret_cast<const uint4*>(
                    w_inj_next + static_cast<size_t>(co) * Dt + static_cast<size_t>(c) * Nt + d);
                float4 wi_lo, wi_hi;
                unpack_bf16x8(wiu, wi_lo, wi_hi);
#pragma unroll
                for (int m = 0; m < BM; ++m) {
                    if (m < live) {
                        float acc = inj_acc[m][co];
                        acc = fmaf(xrf_lo[m].x, wi_lo.x, acc);
                        acc = fmaf(xrf_lo[m].y, wi_lo.y, acc);
                        acc = fmaf(xrf_lo[m].z, wi_lo.z, acc);
                        acc = fmaf(xrf_lo[m].w, wi_lo.w, acc);
                        acc = fmaf(xrf_hi[m].x, wi_hi.x, acc);
                        acc = fmaf(xrf_hi[m].y, wi_hi.y, acc);
                        acc = fmaf(xrf_hi[m].z, wi_hi.z, acc);
                        acc = fmaf(xrf_hi[m].w, wi_hi.w, acc);
                        inj_acc[m][co] = acc;
                    }
                }
            }
        }
    }

    if (do_inj) {
#pragma unroll
        for (int m = 0; m < BM; ++m) {
#pragma unroll
            for (int co = 0; co < HC; ++co) {
                const float wv = warp_sum_w32(inj_acc[m][co]);
                if (lane == 0) sh_inj[(m * HC + co) * kWarps + warp] = wv;
            }
        }
        __syncthreads();
        if (tid < BM * HC) {
            const int m = tid / HC;
            const int co = tid - m * HC;
            if (m < live) {
                float tot = 0.0f;
#pragma unroll
                for (int w = 0; w < kWarps; ++w) tot += sh_inj[tid * kWarps + w];
                inj_next[static_cast<size_t>(t0 + m) * HC + co] = tot;
            }
        }
    }
}

// ============================================================================
// 3. FusedGrDownSiluWmKernel (BM=64, BN=64, BK=32 split prefetch, 16 KiB LDS)
// ============================================================================
// 2-stage XOR-swizzled RDNA3 WMMA BF16 fused HC down + SiLU kernel:
//   lo16[t, n] = bf16(silu((sum_d xn16[t, d] * w_down[n, d]) * pre_scale))
// Split prefetch keeps only activation tile av[2] live across WMMA, loading
// cache-resident weight tile bv[2] afterwards to stay spill-free on gfx1101 (KN=16).
__global__ __launch_bounds__(128, 2)
void FusedGrDownSiluWmKernel(
    const uint16_t* __restrict__ xn16,    // [T, D] BF16
    const uint16_t* __restrict__ w_down,  // [LR, D] BF16
    uint16_t* __restrict__ lo16,          // [T, LR] BF16
    int64_t T, int64_t D, int64_t LR, float pre_scale) {
    static constexpr int BM = 64;
    static constexpr int BN = 64;
    static constexpr int BK = 32;
    static constexpr int WGN = 2;
    static constexpr int SGM = 2;
    static constexpr int SGN = 2;
    static constexpr size_t kSaHalves = static_cast<size_t>(BM) * BK;          // 2048 halves (4 KiB)
    static constexpr size_t kSbHalves = static_cast<size_t>(BN) * BK;          // 2048 halves (4 KiB)
    static constexpr size_t kStageHalves = kSaHalves + kSbHalves;              // 4096 halves (8 KiB)
    static constexpr size_t kSmemBytes = 2u * kStageHalves * sizeof(uint16_t); // 16 KiB (<= 32 KiB)
    static_assert(kSmemBytes == 16384u, "Expected 16 KiB LDS");

    __shared__ __align__(16) uint16_t sm_base[2u * kStageHalves];

    const int64_t t0 = static_cast<int64_t>(blockIdx.y) * BM;
    const int64_t n0 = static_cast<int64_t>(blockIdx.x) * BN;
    const int tid = static_cast<int>(threadIdx.x);
    const int sg_id = tid >> 5;
    const int lane = tid & 31;
    const int sg_m = sg_id / WGN; // 0..1
    const int sg_n = sg_id % WGN; // 0..1
    const int lo = wmma_lane16(lane);
    const int hi = wmma_half(lane);

    fv8_t acc[SGM][SGN];
#pragma unroll
    for (int mt = 0; mt < SGM; ++mt) {
#pragma unroll
        for (int nt = 0; nt < SGN; ++nt) acc[mt][nt] = wmma_fill(0.0f);
    }

    // 128 threads load 64x32 s_a (2 uint4/thr) and 64x32 s_b (2 uint4/thr) with clamped unconditional loads.
    const int r0 = tid >> 2;  // 0..31
    const int c8 = tid & 3;   // 0..3
    const int sc0 = swiz_chunk<BK>(r0, c8);
    const int sc1 = swiz_chunk<BK>(r0 + 32, c8);
    const int64_t t_last = (T > 0) ? (T - 1) : 0;
    const int64_t n_last = (LR > 0) ? (LR - 1) : 0;

    auto load_a = [&](int64_t k0, uint4 (&av)[2]) {
        const int64_t ko = k0 + static_cast<int64_t>(c8 * 8);
        const int64_t tr0 = (t0 + r0 <= t_last) ? (t0 + r0) : t_last;
        const int64_t tr1 = (t0 + r0 + 32 <= t_last) ? (t0 + r0 + 32) : t_last;
        av[0] = *reinterpret_cast<const uint4*>(xn16 + tr0 * D + ko);
        av[1] = *reinterpret_cast<const uint4*>(xn16 + tr1 * D + ko);
    };
    auto load_b = [&](int64_t k0, uint4 (&bv)[2]) {
        const int64_t ko = k0 + static_cast<int64_t>(c8 * 8);
        const int64_t nr0 = (n0 + r0 <= n_last) ? (n0 + r0) : n_last;
        const int64_t nr1 = (n0 + r0 + 32 <= n_last) ? (n0 + r0 + 32) : n_last;
        bv[0] = *reinterpret_cast<const uint4*>(w_down + nr0 * D + ko);
        bv[1] = *reinterpret_cast<const uint4*>(w_down + nr1 * D + ko);
    };
    auto store_lds = [&](int stage, const uint4 (&av)[2], const uint4 (&bv)[2]) {
        uint16_t* s_a = sm_base + static_cast<size_t>(stage) * kStageHalves;
        uint16_t* s_b = s_a + kSaHalves;
        *reinterpret_cast<uint4*>(s_a + static_cast<size_t>(r0) * BK + static_cast<size_t>(sc0) * 8u) = av[0];
        *reinterpret_cast<uint4*>(s_a + static_cast<size_t>(r0 + 32) * BK + static_cast<size_t>(sc1) * 8u) = av[1];
        *reinterpret_cast<uint4*>(s_b + static_cast<size_t>(r0) * BK + static_cast<size_t>(sc0) * 8u) = bv[0];
        *reinterpret_cast<uint4*>(s_b + static_cast<size_t>(r0 + 32) * BK + static_cast<size_t>(sc1) * 8u) = bv[1];
    };

    const int64_t n_steps = D / BK;
    uint4 av[2], bv[2];
    load_a(0, av);
    load_b(0, bv);
    store_lds(0, av, bv);
    __syncthreads();

    for (int64_t step = 0; step < n_steps; ++step) {
        const int cur = static_cast<int>(step & 1);
        const int nxt = cur ^ 1;
        const bool has_next = (step + 1 < n_steps);
        // Split prefetch: prefetch activation tile across WMMA; load cache-resident weight tile after.
        if (has_next) load_a((step + 1) * BK, av);

        const uint16_t* s_a = sm_base + static_cast<size_t>(cur) * kStageHalves;
        const uint16_t* s_b = s_a + kSaHalves;
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            bf16x16_t af[SGM], bf[SGN];
#pragma unroll
            for (int mt = 0; mt < SGM; ++mt) af[mt] = load_swiz_bf16<BK>(s_a, sg_m * 32 + mt * 16, kk, lane);
#pragma unroll
            for (int nt = 0; nt < SGN; ++nt) bf[nt] = load_swiz_bf16<BK>(s_b, sg_n * 32 + nt * 16, kk, lane);
#pragma unroll
            for (int mt = 0; mt < SGM; ++mt) {
#pragma unroll
                for (int nt = 0; nt < SGN; ++nt) {
                    acc[mt][nt] = wmma_bf16_f32(af[mt], bf[nt], acc[mt][nt]);
                }
            }
        }
        if (has_next) {
            load_b((step + 1) * BK, bv);
            store_lds(nxt, av, bv);
            __syncthreads();
        }
    }

    // Zero-LDS / zero-barrier register epilogue: SiLU(acc * pre_scale) -> BF16.
#pragma unroll
    for (int mt = 0; mt < SGM; ++mt) {
        const int m_base = sg_m * 32 + mt * 16;
#pragma unroll
        for (int nt = 0; nt < SGN; ++nt) {
            const int64_t col = n0 + sg_n * 32 + nt * 16 + lo;
            if (col < LR) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int64_t tok = t0 + m_base + wmma_d_row(hi, e);
                    if (tok < T) {
                        const float x = acc[mt][nt][e] * pre_scale;
                        const float y = x * sigmoid_f32(x);
                        lo16[tok * LR + col] = bf16_from_f32(y);
                    }
                }
            }
        }
    }
}

// ============================================================================
// Graph-Safe Launchers (ZERO hipMalloc, SCR = 0 B)
// ============================================================================
template <int N, int LR>
inline bool launch_fused_gr_up_mix_wm(
    const uint16_t* lo16, const uint16_t* w_up, const uint16_t* xn16,
    float* mixed, uint16_t* mixed16, uint16_t* mixed_h, uint16_t* mixed16_lo,
    int64_t T, hipStream_t stream) {
    if (T <= 0) return true;
    if (!lo16 || !w_up || !xn16) return false;
    if (((reinterpret_cast<uintptr_t>(lo16) | reinterpret_cast<uintptr_t>(w_up) |
          reinterpret_cast<uintptr_t>(xn16)) & 15u) != 0u) return false;
    const dim3 grid(static_cast<unsigned>(N / 32), static_cast<unsigned>((T + 63) / 64));
    FusedGrUpMixWmKernel<N, LR><<<grid, 128, 0, stream>>>(
        lo16, w_up, xn16, mixed, mixed16, mixed_h, mixed16_lo, T);
    return true;
}

template <int Nt, int MODE, bool R_F16 = false>
inline bool launch_hc_write_wm(
    const void* Dm, const int32_t* slot, const float* w_exp, const void* shared,
    const float* sg_ptr, int k, void* R, const void* bo, const float* inj_prev, int64_t inj_ld,
    const float* w_norm_next, const uint16_t* w_inj_next, float eps,
    float* rs_out, uint16_t* xn16, float* inj_next, int64_t T, hipStream_t stream) {
    if (T <= 0) return true;
    if ((reinterpret_cast<uintptr_t>(R) & 15u) != 0u) return false;
    if ((reinterpret_cast<uintptr_t>(w_norm_next) & 15u) != 0u) return false;
    if ((reinterpret_cast<uintptr_t>(xn16) & 15u) != 0u) return false;
    if (w_inj_next != nullptr && (reinterpret_cast<uintptr_t>(w_inj_next) & 15u) != 0u) return false;
    if constexpr (MODE == 1 || MODE == 5) {
        if ((reinterpret_cast<uintptr_t>(bo) & 15u) != 0u) return false;
    } else if constexpr (MODE >= 2 && MODE <= 4) {
        if (k <= 0 || k > 16) return false;
        if ((reinterpret_cast<uintptr_t>(Dm) & 15u) != 0u) return false;
        if (shared != nullptr && (reinterpret_cast<uintptr_t>(shared) & 15u) != 0u) return false;
    }
    const unsigned groups = static_cast<unsigned>((T + 1) / 2);
    HcWriteWmKernel<Nt, MODE, R_F16><<<groups, Nt / 8, 0, stream>>>(
        Dm, slot, w_exp, shared, sg_ptr, k, R, bo, inj_prev, inj_ld,
        w_norm_next, w_inj_next, eps, rs_out, xn16, inj_next, T);
    return true;
}

inline bool launch_fused_gr_down_silu_wm(
    const uint16_t* xn16, const uint16_t* w_down, uint16_t* lo16,
    int64_t T, int64_t D, int64_t LR, float pre_scale, hipStream_t stream) {
    if (T <= 0) return true;
    if (!xn16 || !w_down || !lo16 || (D % 32) != 0 || (LR % 64) != 0) return false;
    if (((reinterpret_cast<uintptr_t>(xn16) | reinterpret_cast<uintptr_t>(w_down) |
          reinterpret_cast<uintptr_t>(lo16)) & 15u) != 0u) return false;
    const dim3 grid(static_cast<unsigned>((LR + 63) / 64), static_cast<unsigned>((T + 63) / 64));
    FusedGrDownSiluWmKernel<<<grid, 128, 0, stream>>>(xn16, w_down, lo16, T, D, LR, pre_scale);
    return true;
}

// ============================================================================
// Caller-Owned / Pre-Allocated Workspace (ZERO hipMalloc, ZERO static scratch)
// ============================================================================
// All buffers are allocated by the caller outside HIP-Graph capture (SCR = 0 B).
// Required sub-buffers:
//   - xn16    : [T_cap, HC * N] BF16  (written by HcWriteWm, read by DownSiluWm & UpMixWm)
//   - lo16    : [T_cap, LR] BF16      (written by DownSiluWm, read by UpMixWm)
// Optional sub-buffers:
//   - rs      : [T_cap, HC] FP32      (fallback output for HcWriteWm RMS scales)
//   - inj_next: [T_cap, HC] FP32      (fallback output for HcWriteWm injection logits)
//   - R_batch : [T_cap, HC * N] FP32  (optional contiguous residual staging slab)
static constexpr size_t kWmmaAlign = 256u;

inline constexpr size_t wmma_align_up(size_t n, size_t a = kWmmaAlign) {
    return (n + (a - 1u)) & ~(a - 1u);
}

inline bool wmma_aligned_16(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

inline bool wmma_ranges_disjoint(const void* a, size_t a_bytes, const void* b, size_t b_bytes) {
    if (a == nullptr || b == nullptr || a_bytes == 0u || b_bytes == 0u) return true;
    const uintptr_t pa = reinterpret_cast<uintptr_t>(a);
    const uintptr_t pb = reinterpret_cast<uintptr_t>(b);
    if (pa > UINTPTR_MAX - a_bytes || pb > UINTPTR_MAX - b_bytes) return false;
    return (pa + a_bytes <= pb) || (pb + b_bytes <= pa);
}

struct FusedGrWmmaLayout {
    size_t xn16_off = 0u;
    size_t xn16_bytes = 0u;
    size_t lo16_off = 0u;
    size_t lo16_bytes = 0u;
    size_t rs_off = 0u;
    size_t rs_bytes = 0u;
    size_t inj_next_off = 0u;
    size_t inj_next_bytes = 0u;
    size_t r_batch_off = 0u;
    size_t r_batch_bytes = 0u;
    size_t total_bytes = 0u;
    bool valid = false;
};

inline FusedGrWmmaLayout compute_workspace_layout(
    int64_t cap_tokens, int64_t n_embd, int64_t lr, bool include_r_batch = false) {
    FusedGrWmmaLayout l{};
    if (cap_tokens <= 0 || n_embd <= 0 || lr <= 0) return l;
    if ((n_embd % 256) != 0 || (lr % 64) != 0) return l;
    const size_t t = static_cast<size_t>(cap_tokens);
    const size_t n = static_cast<size_t>(n_embd);
    const size_t d = n * static_cast<size_t>(HC);
    const size_t k_lr = static_cast<size_t>(lr);
    if (t > SIZE_MAX / (d * sizeof(float))) return l;

    size_t off = 0u;
    l.xn16_off = off;
    l.xn16_bytes = t * d * sizeof(uint16_t);
    off += wmma_align_up(l.xn16_bytes);

    l.lo16_off = off;
    l.lo16_bytes = t * k_lr * sizeof(uint16_t);
    off += wmma_align_up(l.lo16_bytes);

    l.rs_off = off;
    l.rs_bytes = t * static_cast<size_t>(HC) * sizeof(float);
    off += wmma_align_up(l.rs_bytes);

    l.inj_next_off = off;
    l.inj_next_bytes = t * static_cast<size_t>(HC) * sizeof(float);
    off += wmma_align_up(l.inj_next_bytes);

    if (include_r_batch) {
        l.r_batch_off = off;
        l.r_batch_bytes = t * d * sizeof(float);
        off += wmma_align_up(l.r_batch_bytes);
    }

    l.total_bytes = off;
    l.valid = true;
    return l;
}

struct FusedGrWmmaWorkspace {
    uint16_t* xn16 = nullptr;       // [cap_tokens, HC * N] BF16 (16 B aligned)
    uint16_t* lo16 = nullptr;       // [cap_tokens, LR] BF16     (16 B aligned)
    float*    rs = nullptr;         // [cap_tokens, HC] FP32     (optional, 16 B aligned)
    float*    inj_next = nullptr;   // [cap_tokens, HC] FP32     (optional, 16 B aligned)
    float*    R_batch = nullptr;    // [cap_tokens, HC * N] FP32 (optional, 16 B aligned)
    int64_t   cap_tokens = 0;
    size_t    total_bytes = 0u;
    void*     slab_base = nullptr;

    // Validates alignment, capacity, geometry preconditions, and pairwise buffer disjointness.
    inline bool is_valid(int64_t T, int64_t n_embd, int64_t lr) const {
        if (T <= 0 || T > cap_tokens) return false;
        if (n_embd <= 0 || lr <= 0 || (n_embd % 256) != 0 || (lr % 64) != 0) return false;
        if (xn16 == nullptr || lo16 == nullptr) return false;
        if (!wmma_aligned_16(xn16) || !wmma_aligned_16(lo16)) return false;
        if (rs != nullptr && !wmma_aligned_16(rs)) return false;
        if (inj_next != nullptr && !wmma_aligned_16(inj_next)) return false;
        if (R_batch != nullptr && !wmma_aligned_16(R_batch)) return false;

        const size_t t = static_cast<size_t>(cap_tokens);
        const size_t d = static_cast<size_t>(n_embd) * static_cast<size_t>(HC);
        const size_t k_lr = static_cast<size_t>(lr);
        if (t > SIZE_MAX / (d * sizeof(float))) return false;

        const void* ptrs[5] = {xn16, lo16, rs, inj_next, R_batch};
        const size_t sz[5] = {
            t * d * sizeof(uint16_t),
            t * k_lr * sizeof(uint16_t),
            rs ? t * static_cast<size_t>(HC) * sizeof(float) : 0u,
            inj_next ? t * static_cast<size_t>(HC) * sizeof(float) : 0u,
            R_batch ? t * d * sizeof(float) : 0u,
        };
        for (int i = 0; i < 5; ++i) {
            if (ptrs[i] == nullptr) continue;
            for (int j = i + 1; j < 5; ++j) {
                if (ptrs[j] == nullptr) continue;
                if (!wmma_ranges_disjoint(ptrs[i], sz[i], ptrs[j], sz[j])) return false;
            }
        }
        return true;
    }
};

// Pure pointer slicing over a caller-owned pre-allocated slab (zero allocations).
inline FusedGrWmmaWorkspace bind_workspace_slab(
    void* slab, size_t slab_bytes, int64_t cap_tokens, int64_t n_embd, int64_t lr,
    bool include_r_batch = false) {
    FusedGrWmmaWorkspace ws{};
    if (slab == nullptr || !wmma_aligned_16(slab)) return ws;
    const FusedGrWmmaLayout l = compute_workspace_layout(cap_tokens, n_embd, lr, include_r_batch);
    if (!l.valid || slab_bytes < l.total_bytes) return ws;

    auto* base = static_cast<uint8_t*>(slab);
    ws.xn16 = reinterpret_cast<uint16_t*>(base + l.xn16_off);
    ws.lo16 = reinterpret_cast<uint16_t*>(base + l.lo16_off);
    ws.rs = reinterpret_cast<float*>(base + l.rs_off);
    ws.inj_next = reinterpret_cast<float*>(base + l.inj_next_off);
    ws.R_batch = include_r_batch ? reinterpret_cast<float*>(base + l.r_batch_off) : nullptr;
    ws.cap_tokens = cap_tokens;
    ws.total_bytes = l.total_bytes;
    ws.slab_base = slab;
    return ws;
}

// Dispatches the full 3-stage RDNA3 Wave32 WMMA HC/GR pipeline in stream order:
//   1. HcWriteWmKernel        (MODE 0 = norm+inj, MODE 1 = write(f32)+norm+inj) -> ws.xn16, rs_out, inj_next
//   2. FusedGrDownSiluWmKernel (pre_scale = 1/HC)                              -> ws.lo16
//   3. FusedGrUpMixWmKernel                                                    -> mixed / mixed16 / mixed_h / mixed16_lo
// Zero hipMalloc, zero static scratch (SCR = 0 B). Returns false on any failed precondition.
template <int N, int LR>
inline bool launch_fused_gr_wmma_pipeline(
    const FusedGrWmmaWorkspace& ws,
    float* R,
    const float* bo_prev,
    const float* inj_prev,
    int64_t inj_ld,
    const float* w_norm,
    const uint16_t* w_inject,
    const uint16_t* w_down,
    const uint16_t* w_up,
    float* rs_out,
    float* inj_next,
    float* mixed,
    uint16_t* mixed16,
    uint16_t* mixed_h,
    uint16_t* mixed16_lo,
    float eps,
    int64_t T,
    int mode,
    hipStream_t stream) {
    if (T <= 0) return true;
    if (!ws.is_valid(T, N, LR)) return false;
    if (R == nullptr || w_norm == nullptr || w_down == nullptr || w_up == nullptr) return false;
    if (mixed == nullptr && mixed16 == nullptr && mixed_h == nullptr && mixed16_lo == nullptr) return false;
    if (mode != 0 && mode != 1) return false;
    if (mode == 1 && (bo_prev == nullptr || inj_prev == nullptr || inj_ld < HC)) return false;
    if (w_inject != nullptr && inj_next == nullptr && ws.inj_next == nullptr) return false;

    float* rs_dst = (rs_out != nullptr) ? rs_out : ws.rs;
    float* inj_dst = (w_inject != nullptr) ? ((inj_next != nullptr) ? inj_next : ws.inj_next) : nullptr;
    const bool do_inj = (w_inject != nullptr && inj_dst != nullptr);

    // Ensure caller outputs do not alias workspace intermediates read by stages 2/3.
    const size_t t_sz = static_cast<size_t>(T);
    const size_t d_sz = static_cast<size_t>(N) * static_cast<size_t>(HC);
    if (!wmma_ranges_disjoint(ws.xn16, t_sz * d_sz * sizeof(uint16_t), R, t_sz * d_sz * sizeof(float))) return false;
    if (!wmma_ranges_disjoint(ws.lo16, t_sz * static_cast<size_t>(LR) * sizeof(uint16_t), R, t_sz * d_sz * sizeof(float))) return false;
    if (mixed != nullptr &&
        !wmma_ranges_disjoint(ws.xn16, t_sz * d_sz * sizeof(uint16_t), mixed, t_sz * static_cast<size_t>(N) * sizeof(float))) return false;

    bool ok = false;
    if (mode == 1) {
        ok = launch_hc_write_wm<N, 1, false>(
            /*Dm=*/nullptr, /*slot=*/nullptr, /*w_exp=*/nullptr, /*shared=*/nullptr,
            /*sg_ptr=*/nullptr, /*k=*/0, R, bo_prev, inj_prev, inj_ld,
            w_norm, do_inj ? w_inject : nullptr, eps, rs_dst, ws.xn16, inj_dst, T, stream);
    } else {
        ok = launch_hc_write_wm<N, 0, false>(
            /*Dm=*/nullptr, /*slot=*/nullptr, /*w_exp=*/nullptr, /*shared=*/nullptr,
            /*sg_ptr=*/nullptr, /*k=*/0, R, /*bo=*/nullptr, /*inj_prev=*/nullptr, /*inj_ld=*/0,
            w_norm, do_inj ? w_inject : nullptr, eps, rs_dst, ws.xn16, inj_dst, T, stream);
    }
    if (!ok) return false;

    constexpr int64_t D = static_cast<int64_t>(N) * static_cast<int64_t>(HC);
    constexpr float kPreScale = 1.0f / static_cast<float>(HC);
    if (!launch_fused_gr_down_silu_wm(ws.xn16, w_down, ws.lo16, T, D, LR, kPreScale, stream)) return false;

    return launch_fused_gr_up_mix_wm<N, LR>(
        ws.lo16, w_up, ws.xn16, mixed, mixed16, mixed_h, mixed16_lo, T, stream);
}

}  // namespace strata::kernels::hip::wmma_gr

#endif  // defined(__HIP_PLATFORM_AMD__) && defined(__gfx1101__)
