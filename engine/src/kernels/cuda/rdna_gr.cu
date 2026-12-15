// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// src/kernels/cuda/rdna_gr.cu - RX 7800 XT (gfx1101, 60 CUs, Wave32) DPP hyper-connection read:
// split-K down + partial-folding up (opt-in via STRATA_GR_RDNA=1 or STRATA_HIP_FAST_DEC=1).
// Operates directly on FusedGrArgs (BF16 and s_down/s_up per-32 FP32-scale int8) with WDDM-safe
// wall_clock64() spin guards (rdna3_wddm_guard.hpp) and fused single-pass R/norm staging.
#include "strata/common/rdna3_wave32_primitives.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/q8_1_finite.hpp"
#include "strata/kernels/rdna3_wddm_guard.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "strata/kernels/dp4a.hpp"
#include "strata/core/hip_wave32_primitives.cuh"
#include <atomic>
#include <cstdint>
#include <cstdlib>

namespace strata::kernels {

bool rdna_gr_enabled();
void rdna_gr_read_multi(const FusedGrArgs* a, int n_tok, float* scratch, void* stream,
                        unsigned long long* sb = nullptr, int si = 0);
void rdna_gr_init();

#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906)
namespace {

constexpr int N = (int) strata::core::kCompiledGeometry.n_embd;
constexpr int HC = (int) strata::core::kCompiledGeometry.hc;
constexpr int D = N * HC;
constexpr int LR = (int) strata::core::kCompiledGeometry.hc_lr;
constexpr int PR = LR + HC;
constexpr int UP_K = LR / 32;
static_assert(N % 512 == 0 && LR % 32 == 0 && HC == 4, "rdna_gr: unsupported compiled geometry");
constexpr int H = N / 2;
static_assert(H % 128 == 0, "rdna_gr: H must be a multiple of 128 for wave-uniform float4 quant4");
constexpr int TH = 256, WV = TH / 32;
constexpr int HQ = H / 8 / 32;
constexpr int UC = 16;
constexpr int UB = N / UC;
constexpr int UC_FINE = 8;
constexpr int TH_FINE = 128;
constexpr int UB_FINE = N / UC_FINE;
constexpr int UB_Q32 = N / 32;
constexpr int kMixed32Stride = 48;  // 32 + 16 pad: zero LDS bank conflicts on 16-col writes & 32-lane reads
constexpr std::size_t kGfx1101MaxLdsBytes = 65536u;
static_assert(2 * HC * PR + 4 * HC + LR <= HC * N,
              "rdna_gr: scratch layout (part + ss + coeff) exceeds HC * N floats per token");
constexpr float kGrSubnormalFloor = 1.17549435e-38f;  // FLT_MIN

#if defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "rdna_gr requires Wave32 on gfx1101");
#endif

#define STRATA_GR_LAUNCH_BOUNDS(MAX_T, MIN_B) __launch_bounds__((MAX_T), (MIN_B))

std::atomic<unsigned*> g_gr_bar[64] = {};
std::atomic<int8_t> g_gr_can_fuse[64] = {};   // 0 unknown, 1 no, 2 yes

struct RdnaGr {
    FusedGrArgs a[kFusedGrMaxT];
    float* part = nullptr;
    float* ss = nullptr;
    float* coeff_rs = nullptr;
    float* coeff_gw = nullptr;
    float* coeff_lo = nullptr;
    unsigned* bar = nullptr;
};

typedef unsigned int u32x4 __attribute__((ext_vector_type(4)));
typedef unsigned int u32x2 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ uint4 ntload(const uint4* p) {
    const u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(p));
    return make_uint4(v.x, v.y, v.z, v.w);
}
__device__ __forceinline__ uint2 ntload2(const uint2* p) {
    const u32x2 v = __builtin_nontemporal_load(reinterpret_cast<const u32x2*>(p));
    return make_uint2(v.x, v.y);
}
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }

#define STRATA_GR_DPP(v, ctrl) __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), ctrl, 0xf, 0xf, false))
#define STRATA_GR_DPP_MAX(v, ctrl) __int_as_float(__builtin_amdgcn_update_dpp(__float_as_int(v), __float_as_int(v), ctrl, 0xf, 0xf, false))

__device__ __forceinline__ float wsum(float v) {
    v += STRATA_GR_DPP(v, 0xB1);
    v += STRATA_GR_DPP(v, 0x4E);
    v += STRATA_GR_DPP(v, 0x141);
    v += STRATA_GR_DPP(v, 0x140);
    v += __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(v), 0x76543210, 0xfedcba98, false, false));
    return v;
}

__device__ __forceinline__ float max8(float v) {
    v = fmaxf(v, STRATA_GR_DPP_MAX(v, 0x161));
    v = fmaxf(v, STRATA_GR_DPP_MAX(v, 0x162));
    v = fmaxf(v, STRATA_GR_DPP_MAX(v, 0x164));
    return v;
}

__device__ __forceinline__ float wmax32(float v) {
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_permlanex16(__float_as_int(v), __float_as_int(v), 0x76543210u, 0xfedcba98u, false, false)));
    v = fmaxf(v, STRATA_GR_DPP_MAX(v, 0x168));
    v = fmaxf(v, STRATA_GR_DPP_MAX(v, 0x164));
    v = fmaxf(v, STRATA_GR_DPP_MAX(v, 0x162));
    v = fmaxf(v, STRATA_GR_DPP_MAX(v, 0x161));
    return v;
}

__device__ __forceinline__ float wsum32_xor(float v) {
    v += __int_as_float(__builtin_amdgcn_permlanex16(__float_as_int(v), __float_as_int(v), 0x76543210u, 0xfedcba98u, false, false));
    v += STRATA_GR_DPP(v, 0x168);
    v += STRATA_GR_DPP(v, 0x164);
    v += STRATA_GR_DPP(v, 0x162);
    v += STRATA_GR_DPP(v, 0x161);
    return v;
}

__device__ __forceinline__ float wsum4_xor(float v) {
    v += STRATA_GR_DPP(v, 0x161);
    v += STRATA_GR_DPP(v, 0x162);
    return v;
}

__device__ __forceinline__ void quant4(float4 x, uint32_t* q, float* d, bool first) {
    const float amax = max8(fmaxf(fmaxf(fabsf(x.x), fabsf(x.y)), fmaxf(fabsf(x.z), fabsf(x.w))));
    const float amax_safe = (isfinite(amax) && amax >= kGrSubnormalFloor) ? amax : 0.0f;
    const float dd = amax_safe / 127.0f;
    const float id = amax_safe > 0.0f ? 127.0f / amax_safe : 0.0f;
    const int a = __float2int_rn(x.x * id), b = __float2int_rn(x.y * id);
    const int c = __float2int_rn(x.z * id), e = __float2int_rn(x.w * id);
    *q = (uint32_t) (a & 0xff) | ((uint32_t) (b & 0xff) << 8) | ((uint32_t) (c & 0xff) << 16) | ((uint32_t) (e & 0xff) << 24);
    if (first) *d = dd;
}

__device__ __forceinline__ int dot8i(uint2 w, uint2 a) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__) || \
    defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx1250__)
    return __builtin_amdgcn_sudot4(true, (int) w.y, true, (int) a.y,
                                   __builtin_amdgcn_sudot4(true, (int) w.x, true, (int) a.x, 0, false), false);
#else
    return STRATA_DP4A((int) w.y, (int) a.y, STRATA_DP4A((int) w.x, (int) a.x, 0));
#endif
}

__device__ __forceinline__ float dot8(const uint4 w, const float4 x0, const float4 x1, float acc) {
    acc = fmaf(__uint_as_float(w.x << 16), x0.x, acc); acc = fmaf(__uint_as_float(w.x & 0xffff0000u), x0.y, acc);
    acc = fmaf(__uint_as_float(w.y << 16), x0.z, acc); acc = fmaf(__uint_as_float(w.y & 0xffff0000u), x0.w, acc);
    acc = fmaf(__uint_as_float(w.z << 16), x1.x, acc); acc = fmaf(__uint_as_float(w.z & 0xffff0000u), x1.y, acc);
    acc = fmaf(__uint_as_float(w.w << 16), x1.z, acc); acc = fmaf(__uint_as_float(w.w & 0xffff0000u), x1.w, acc);
    return acc;
}

// Single fused pass over R, bo_prev, w_norm: stages xs[k] and accumulates sum-of-squares for rg == 0.
template <int T>
__device__ __forceinline__ void stage_down_xs(const RdnaGr& m, float (&xs)[T][H], float (&sq)[WV][T], int rg, int slice) {
    const int t = threadIdx.x, lane = t & 31, wv = t >> 5;
    const int c = slice >> 1, h = slice & 1, e0 = c * N + h * H;
#pragma unroll 1
    for (int k = 0; k < T; ++k) {
        const FusedGrArgs& a = m.a[k];
        const float gw = a.apply ? 2.0f * sigm(a.inj_prev[c] / (float) HC) : 0.0f;
        float s = 0.0f;
        for (int i = t * 4; i < H; i += TH * 4) {
            float4 r = __ldg(reinterpret_cast<const float4*>(a.R + e0 + i));
            if (a.apply) {
                const float4 b = __ldg(reinterpret_cast<const float4*>(a.bo_prev + h * H + i));
                r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y); r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
            }
            if (rg == 0) s = fmaf(r.w, r.w, fmaf(r.z, r.z, fmaf(r.y, r.y, fmaf(r.x, r.x, s))));
            const float4 g = __ldg(reinterpret_cast<const float4*>(a.w_norm + e0 + i));
            *reinterpret_cast<float4*>(&xs[k][i]) = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
        }
        if (rg == 0) {
            const float v = wsum(s);
            if (lane == 0) sq[wv][k] = v;
        }
    }
    STRATA_HIP_LDS_BARRIER();
    if (rg == 0 && t < T) {
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < WV; ++w) s += sq[w][t];
        m.ss[t * 2 * HC + slice] = s;
    }
}

template <int T, int RW>
__global__ void STRATA_GR_LAUNCH_BOUNDS(TH, (T <= 4 ? 2 : 1)) rdna_gr_down(RdnaGr m) {
    __shared__ __align__(16) float xs[T][H];
    __shared__ __align__(16) float sq[WV][T];
    static_assert(sizeof(xs) + sizeof(sq) <= kGfx1101MaxLdsBytes,
                  "rdna_gr_down LDS exceeds gfx1101 64 KB/CU");
    const int t = threadIdx.x, lane = t & 31, wv = t >> 5;
    const int rg = blockIdx.x, slice = blockIdx.y, c = slice >> 1, h = slice & 1;
    uint4 wv4[RW][HQ];
    bool act[RW];
#pragma unroll
    for (int r = 0; r < RW; ++r) {
        const int row = (rg * WV + wv) * RW + r;
        act[r] = row < LR || (row < PR && m.a[0].w_inject != nullptr);
        if (act[r]) {
            const uint16_t* wbase = row < LR ? m.a[0].w_down + (size_t) row * D : m.a[0].w_inject + (size_t) (row - LR) * D;
            const uint4* w4 = reinterpret_cast<const uint4*>(wbase + c * N + h * H);
#pragma unroll
            for (int q = 0; q < HQ; ++q) wv4[r][q] = ntload(w4 + lane + 32 * q);
        }
    }
    stage_down_xs<T>(m, xs, sq, rg, slice);
#pragma unroll 1
    for (int k0 = 0; k0 < T; k0 += 2) {
        const bool two = k0 + 1 < T;
        float acc0[RW], acc1[RW];
#pragma unroll
        for (int r = 0; r < RW; ++r) { acc0[r] = 0.0f; acc1[r] = 0.0f; }
#pragma unroll
        for (int q = 0; q < HQ; ++q) {
            const int j = (lane + 32 * q) * 8;
            const float4 a0 = *reinterpret_cast<const float4*>(&xs[k0][j]);
            const float4 a1 = *reinterpret_cast<const float4*>(&xs[k0][j + 4]);
            float4 b0 = make_float4(0.f, 0.f, 0.f, 0.f), b1 = b0;
            if (two) {
                b0 = *reinterpret_cast<const float4*>(&xs[k0 + 1][j]);
                b1 = *reinterpret_cast<const float4*>(&xs[k0 + 1][j + 4]);
            }
#pragma unroll
            for (int r = 0; r < RW; ++r) {
                acc0[r] = dot8(wv4[r][q], a0, a1, acc0[r]);
                if (two) acc1[r] = dot8(wv4[r][q], b0, b1, acc1[r]);
            }
        }
#pragma unroll
        for (int r = 0; r < RW; ++r) {
            const int row = (rg * WV + wv) * RW + r;
            const float v0 = wsum(acc0[r]);
            if (act[r] && lane == 0) m.part[((size_t) k0 * 2 * HC + slice) * PR + row] = v0;
            if (two) {
                const float v1 = wsum(acc1[r]);
                if (act[r] && lane == 1) m.part[((size_t) (k0 + 1) * 2 * HC + slice) * PR + row] = v1;
            }
        }
    }
}

template <int T>
__device__ __forceinline__ void inject_slice(const RdnaGr& m, int slice) {
    const int t = threadIdx.x, lane = t & 31, wv = t >> 5, c = slice >> 1, h = slice & 1, e0 = c * N + h * H;
    for (int it = wv; it < (PR - LR) * T; it += WV) {
        const int row = it / T, k = it - row * T;
        const FusedGrArgs& a = m.a[k];
        const uint4* w4 = reinterpret_cast<const uint4*>(a.w_inject + (size_t) row * D + e0);
        const float gw = a.apply ? 2.0f * sigm(a.inj_prev[c] / (float) HC) : 0.0f;
        uint4 wb[HQ];
#pragma unroll
        for (int q = 0; q < HQ; ++q) wb[q] = ntload(w4 + lane + 32 * q);
        float acc = 0.0f;
#pragma unroll
        for (int q = 0; q < HQ; ++q) {
            const int i = (lane + 32 * q) * 8;
            float4 v[2];
#pragma unroll
            for (int u = 0; u < 2; ++u) {
                float4 r = __ldg(reinterpret_cast<const float4*>(a.R + e0 + i + 4 * u));
                if (a.apply) {
                    const float4 b = __ldg(reinterpret_cast<const float4*>(a.bo_prev + h * H + i + 4 * u));
                    r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y); r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
                }
                const float4 g = __ldg(reinterpret_cast<const float4*>(a.w_norm + e0 + i + 4 * u));
                v[u] = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
            }
            acc = dot8(wb[q], v[0], v[1], acc);
        }
        const float s = wsum(acc);
        if (lane == 0) m.part[((size_t) k * 2 * HC + slice) * PR + LR + row] = s;
    }
}

// Per-32 FP32-scale int8 weights (FusedGrArgs: w_down holds int8 codes, s_down holds float scales).
template <int T, int RW>
__device__ __forceinline__ void down_a8_body(const RdnaGr& m, const int bx, const int by) {
    __shared__ __align__(16) uint32_t xq[T][H / 4];
    __shared__ __align__(16) float xd[T][H / 32];
    __shared__ __align__(16) float sq[WV][T];
    static_assert(sizeof(xq) + sizeof(xd) + sizeof(sq) <= kGfx1101MaxLdsBytes,
                  "rdna_gr_down_a8 LDS exceeds gfx1101 64 KB/CU");
    const int t = threadIdx.x, lane = t & 31, wv = t >> 5;
    const int rg = bx, slice = by, c = slice >> 1, h = slice & 1;
    if (rg == LR / (RW * WV)) {
        if (m.a[0].w_inject != nullptr) inject_slice<T>(m, slice);
        return;
    }
    const int8_t* qd = reinterpret_cast<const int8_t*>(m.a[0].w_down);
    const float* sd = m.a[0].s_down;
    uint2 wq[RW][HQ];
    float wd[RW][HQ];
    bool act[RW];
#pragma unroll
    for (int r = 0; r < RW; ++r) {
        const int row = (rg * WV + wv) * RW + r;
        act[r] = row < LR;
        if (!act[r]) continue;
        const uint2* w2 = reinterpret_cast<const uint2*>(qd + (size_t) row * D + c * N + h * H);
        const float* s2 = sd + (size_t) row * (D / 32) + (c * N + h * H) / 32;
#pragma unroll
        for (int q = 0; q < HQ; ++q) {
            wq[r][q] = ntload2(w2 + lane + 32 * q);
            wd[r][q] = __ldg(s2 + ((lane + 32 * q) >> 2));
        }
    }
    // Single fused pass over R, bo_prev, w_norm: quantizes xq/xd and accumulates sum-of-squares for rg == 0.
    const int e0 = c * N + h * H;
#pragma unroll 1
    for (int k = 0; k < T; ++k) {
        const FusedGrArgs& a = m.a[k];
        const float gw = a.apply ? 2.0f * sigm(a.inj_prev[c] / (float) HC) : 0.0f;
        float s = 0.0f;
        for (int i = t * 4; i < H; i += TH * 4) {
            float4 r = __ldg(reinterpret_cast<const float4*>(a.R + e0 + i));
            if (a.apply) {
                const float4 b = __ldg(reinterpret_cast<const float4*>(a.bo_prev + h * H + i));
                r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y); r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
            }
            if (rg == 0) s = fmaf(r.w, r.w, fmaf(r.z, r.z, fmaf(r.y, r.y, fmaf(r.x, r.x, s))));
            const float4 g = __ldg(reinterpret_cast<const float4*>(a.w_norm + e0 + i));
            const float4 v = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
            quant4(v, &xq[k][i >> 2], &xd[k][i >> 5], (i & 31) == 0);
        }
        if (rg == 0) {
            const float v = wsum(s);
            if (lane == 0) sq[wv][k] = v;
        }
    }
    STRATA_HIP_LDS_BARRIER();
    if (rg == 0 && t < T) {
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < WV; ++w) s += sq[w][t];
        m.ss[t * 2 * HC + slice] = s;
    }
#pragma unroll 1
    for (int k = 0; k < T; ++k) {
        float acc[RW];
#pragma unroll
        for (int r = 0; r < RW; ++r) acc[r] = 0.0f;
#pragma unroll
        for (int q = 0; q < HQ; ++q) {
            const int ch = lane + 32 * q;
            const uint2 av = *reinterpret_cast<const uint2*>(&xq[k][ch * 2]);
            const float ad = xd[k][ch >> 2];
#pragma unroll
            for (int r = 0; r < RW; ++r) {
                acc[r] = fmaf(wd[r][q] * ad, (float) dot8i(wq[r][q], av), acc[r]);
            }
        }
#pragma unroll
        for (int r = 0; r < RW; ++r) {
            const int row = (rg * WV + wv) * RW + r;
            const float v = wsum(acc[r]);
            if (act[r] && lane == 0) m.part[((size_t) k * 2 * HC + slice) * PR + row] = v;
        }
    }
}

template <int T, int RW>
__global__ void STRATA_GR_LAUNCH_BOUNDS(TH, 2) rdna_gr_down_a8(RdnaGr m) {
    down_a8_body<T, RW>(m, blockIdx.x, blockIdx.y);
}

struct RdnaQ81 {
    half2 ds;
    int8_t qs[32];
};

template <int T, int UC_CUR = UC, int TH_CUR = TH>
__device__ __forceinline__ void q8_tail(const RdnaGr& m, int d0) {
    __shared__ int last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned* c = m.a[0].q8_cnt + d0 / 32;
        last = atomicAdd(c, 1u) == ((32u / (unsigned) UC_CUR) - 1u);
        if (last) atomicExch(c, 0u);
    }
    STRATA_HIP_LDS_BARRIER();
    if (!last) return;
    __threadfence();
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int c0 = (d0 / 32) * 32;
    for (int k = wave; k < T; k += (TH_CUR >> 5)) {
        const float xi = *reinterpret_cast<const volatile float*>(m.a[k].mixed + c0 + lane);
        const float amax = wmax32(fabsf(xi));
        const float sum = wsum32_xor(xi);
        const float d = q8_1_finite(amax / 127.0f);
        const int8_t q = q8_1_quant(xi, d, amax);
        RdnaQ81* y = reinterpret_cast<RdnaQ81*>(m.a[k].q8_mixed) + c0 / 32;
        y->qs[lane] = q;
        if (lane == 0) y->ds = q8_1_ds(d, sum);
    }
}

// H01 (STRATA_RDNA_GR_PREP=1): compute rs, gw, folded SiLU lo, and inject_out once in 1 CTA
// between down and up, avoiding 128x redundant partial reads, rsqrtf, and expf across up CTAs.
// Bit-exact with inline folding (identical FP32 FMA/div/exp order; R/R_out untouched).
template <int T>
__global__ void STRATA_GR_LAUNCH_BOUNDS(TH, 1) rdna_gr_prep(RdnaGr m) {
    __shared__ __align__(16) float rs[T][HC];
    const int t = threadIdx.x;
    if (t < T * HC) {
        const int k = t / HC, cs = t - k * HC;
        const float s = m.ss[k * 2 * HC + 2 * cs] + m.ss[k * 2 * HC + 2 * cs + 1];
        const float denom = fmaxf(s / (float) N + m.a[k].eps, kGrSubnormalFloor);
        const float rsv = isfinite(denom) ? rsqrtf(denom) : 0.0f;
        rs[k][cs] = rsv;
        m.a[k].rs[cs] = rsv;
        m.coeff_rs[k * HC + cs] = rsv;
        m.coeff_gw[k * HC + cs] = m.a[k].apply ? 2.0f * sigm(m.a[k].inj_prev[cs] / (float) HC) : 0.0f;
    }
    STRATA_HIP_LDS_BARRIER();
    for (int idx = t; idx < T * PR; idx += TH) {
        const int k = idx / PR, j = idx - k * PR;
        const float* p = m.part + (size_t) k * 2 * HC * PR + j;
        float s = 0.0f;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) s = fmaf(rs[k][cc], p[(2 * cc) * PR] + p[(2 * cc + 1) * PR], s);
        if (j < LR) {
            const float x = s / (float) HC;
            const float lv = x / (1.0f + __expf(-x));
            m.coeff_lo[k * LR + j] = lv;
            m.a[k].lo[j] = lv;
        } else if (m.a[0].w_inject != nullptr) {
            m.a[k].inject_out[j - LR] = s;
        }
    }
}

template <int T, int TH_CUR, bool PRECOMPUTED>
__device__ __forceinline__ void stage_up_coeffs(const RdnaGr& m, int bx,
                                                float (&lo)[T][LR], float (&rs)[T][HC], float (&gw)[T][HC]) {
    const int t = threadIdx.x;
    if constexpr (PRECOMPUTED) {
        if (t < T * HC) {
            const int k = t / HC, cs = t - k * HC;
            rs[k][cs] = __ldg(m.coeff_rs + k * HC + cs);
            gw[k][cs] = __ldg(m.coeff_gw + k * HC + cs);
        }
        const float4* lo_src = reinterpret_cast<const float4*>(m.coeff_lo);
        for (int idx = t; idx < T * (LR / 4); idx += TH_CUR) {
            const int k = idx / (LR / 4), f = idx - k * (LR / 4);
            *reinterpret_cast<float4*>(&lo[k][4 * f]) = __ldg(lo_src + idx);
        }
        STRATA_HIP_LDS_BARRIER();
    } else {
        if (t < T * HC) {
            const int k = t / HC, cs = t - k * HC;
            const float s = m.ss[k * 2 * HC + 2 * cs] + m.ss[k * 2 * HC + 2 * cs + 1];
            const float denom = fmaxf(s / (float) N + m.a[k].eps, kGrSubnormalFloor);
            rs[k][cs] = isfinite(denom) ? rsqrtf(denom) : 0.0f;
            if (bx == 0) m.a[k].rs[cs] = rs[k][cs];
            gw[k][cs] = m.a[k].apply ? 2.0f * sigm(m.a[k].inj_prev[cs] / (float) HC) : 0.0f;
        }
        STRATA_HIP_LDS_BARRIER();
        for (int idx = t; idx < T * PR; idx += TH_CUR) {
            const int k = idx / PR, j = idx - k * PR;
            const float* p = m.part + (size_t) k * 2 * HC * PR + j;
            float s = 0.0f;
#pragma unroll
            for (int cc = 0; cc < HC; ++cc) s = fmaf(rs[k][cc], p[(2 * cc) * PR] + p[(2 * cc + 1) * PR], s);
            if (j < LR) {
                const float x = s / (float) HC;
                lo[k][j] = x / (1.0f + __expf(-x));
                if (bx == 0) m.a[k].lo[j] = lo[k][j];
            } else if (bx == 0 && m.a[0].w_inject != nullptr) {
                m.a[k].inject_out[j - LR] = s;
            }
        }
        STRATA_HIP_LDS_BARRIER();
    }
}

template <int T, bool A8 = false, bool PRECOMPUTED = false>
__device__ __forceinline__ void up_body(const RdnaGr& m, const int bx) {
    __shared__ __align__(16) uint32_t loq[A8 ? T : 1][LR / 4];
    __shared__ __align__(16) float lod[A8 ? T : 1][LR / 32];
    __shared__ __align__(16) float lo[T][LR];
    __shared__ __align__(16) float rs[T][HC];
    __shared__ __align__(16) float gw[T][HC];
    // +1 float stride padding (17 dwords, gcd(17, 32) == 1) prevents LDS bank conflicts in HC reduction.
    constexpr int kUcStride = UC + 1;
    __shared__ __align__(16) float g[T][HC][kUcStride];
    static_assert(sizeof(loq) + sizeof(lod) + sizeof(lo) + sizeof(rs) + sizeof(gw) + sizeof(g) <= kGfx1101MaxLdsBytes,
                  "rdna_gr_up LDS exceeds gfx1101 64 KB/CU");
    const int t = threadIdx.x;
    const int rr = t >> 2, q = t & 3;
    const int c = rr / UC, dd = rr - c * UC, d = bx * UC + dd, i = c * N + d;
    uint4 w[UP_K];
    uint2 w8[UP_K];
    float d8[UP_K];
    if constexpr (A8) {
        const int8_t* qu = reinterpret_cast<const int8_t*>(m.a[0].w_up);
        const float* su = m.a[0].s_up;
        const uint2* w2 = reinterpret_cast<const uint2*>(qu + (size_t) i * LR);
#pragma unroll
        for (int u = 0; u < UP_K; ++u) {
            w8[u] = ntload2(w2 + q + 4 * u);
            d8[u] = __ldg(su + (size_t) i * (LR / 32) + ((q + 4 * u) >> 2));
        }
    } else {
        const uint4* w4 = reinterpret_cast<const uint4*>(m.a[0].w_up + (size_t) i * LR);
#pragma unroll
        for (int u = 0; u < UP_K; ++u) w[u] = ntload(w4 + q + 4 * u);
    }
    stage_up_coeffs<T, TH, PRECOMPUTED>(m, bx, lo, rs, gw);
    if constexpr (A8) {
        for (int idx = t; idx < T * (LR / 4); idx += TH) {
            const int k = idx / (LR / 4), f = idx - k * (LR / 4);
            const float4 v = *reinterpret_cast<const float4*>(&lo[k][4 * f]);
            quant4(v, &loq[k][f], &lod[k][f >> 3], (f & 7) == 0);
        }
        STRATA_HIP_LDS_BARRIER();
    }
    float acc[T];
#pragma unroll
    for (int k = 0; k < T; ++k) {
        float a = 0.0f;
#pragma unroll
        for (int u = 0; u < UP_K; ++u) {
            const int j = (q + 4 * u) * 8;
            if constexpr (A8) a = fmaf(d8[u] * lod[k][j >> 5], (float) dot8i(w8[u], *reinterpret_cast<const uint2*>(&loq[k][j >> 2])), a);
            else a = dot8(w[u], *reinterpret_cast<const float4*>(&lo[k][j]), *reinterpret_cast<const float4*>(&lo[k][j + 4]), a);
        }
        acc[k] = wsum4_xor(a);
    }
    if (q == 0) {
        const float wn = __ldg(m.a[0].w_norm + i);
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const FusedGrArgs& a = m.a[k];
            float r = __ldg(a.R + i);
            if (a.apply) {
                r = fmaf(a.bo_prev[d], gw[k][c], r);
                a.R_out[i] = r;
            }
            g[k][c][dd] = r * wn * rs[k][c] * sigm(acc[k]);
        }
    }
    STRATA_HIP_LDS_BARRIER();
    if (t < T * UC) {
        const int k = t / UC, col = t - k * UC;
        float s = 0.0f;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) s += g[k][cc][col];
        m.a[k].mixed[bx * UC + col] = s / (float) HC;
    }
    if (m.a[0].q8_mixed != nullptr) q8_tail<T, UC, TH>(m, bx * UC);
}

template <int T, bool A8 = false, bool PRECOMPUTED = false>
__global__ void STRATA_GR_LAUNCH_BOUNDS(TH, 2) rdna_gr_up(RdnaGr m) {
    up_body<T, A8, PRECOMPUTED>(m, blockIdx.x);
}

__device__ __forceinline__ bool grid_barrier_bounded(unsigned* bar, unsigned nblocks, uint64_t t0) {
    __shared__ int ok;
    __syncthreads();
    if (threadIdx.x == 0) {
        volatile unsigned* gen = bar + 1;
        const unsigned g = *gen;
        __threadfence();
        int done = 1;
        if (atomicAdd(bar, 1u) == nblocks - 1) {
            atomicExch(bar, 0u);
            __threadfence();
            atomicAdd(bar + 1, 1u);
        } else {
            uint32_t iter = 0;
            while (*gen == g) {
                __builtin_amdgcn_s_sleep(1);
                if (rdna3_spin_expired(t0, iter, nullptr, 1u)) {
                    done = 0;
                    break;
                }
            }
        }
        ok = done;
    }
    __syncthreads();
    __threadfence();
    return ok != 0;
}

template <int T>
__global__ void STRATA_GR_LAUNCH_BOUNDS(TH, 1) rdna_gr_fused(RdnaGr m) {
    constexpr int NBX = LR / (2 * WV) + 1;
    const uint64_t t0 = (uint64_t) wall_clock64();
    const int b = (int) blockIdx.x;
    down_a8_body<T, 2>(m, b % NBX, b / NBX);
    if (!grid_barrier_bounded(m.bar, gridDim.x, t0)) return;
    if (b < UB) up_body<T, true>(m, b);
}

// Streaming double-buffered BF16 down projection: holds only 2xRW uint4 weight registers (vs RW*HQ)
// so gfx1101 achieves up to 4 blocks/CU (240 blocks concurrent -> eliminates the 120+16 tail wave on 60 CUs).
// Bit-exact with rdna_gr_down (identical dot8 + wsum order).
template <int T>
constexpr int kDownStreamMinBlocks =
    ((size_t) T * H * sizeof(float) + (size_t) WV * T * sizeof(float)) * 4u <= kGfx1101MaxLdsBytes
        ? 4
        : (((size_t) T * H * sizeof(float) + (size_t) WV * T * sizeof(float)) * 2u <= kGfx1101MaxLdsBytes ? 2 : 1);

template <int T, int RW>
__global__ void STRATA_GR_LAUNCH_BOUNDS(TH, kDownStreamMinBlocks<T>) rdna_gr_down_stream(RdnaGr m) {
    __shared__ __align__(16) float xs[T][H];
    __shared__ __align__(16) float sq[WV][T];
    static_assert(sizeof(xs) + sizeof(sq) <= kGfx1101MaxLdsBytes,
                  "rdna_gr_down_stream LDS exceeds gfx1101 64 KB/CU");
    const int t = threadIdx.x, lane = t & 31, wv = t >> 5;
    const int rg = blockIdx.x, slice = blockIdx.y, c = slice >> 1, h = slice & 1;
    const uint4* w4_ptr[RW];
    uint4 wcur[RW];
    bool act[RW];
#pragma unroll
    for (int r = 0; r < RW; ++r) {
        const int row = (rg * WV + wv) * RW + r;
        act[r] = row < LR || (row < PR && m.a[0].w_inject != nullptr);
        w4_ptr[r] = nullptr;
        if (act[r]) {
            const uint16_t* wbase = row < LR ? m.a[0].w_down + (size_t) row * D : m.a[0].w_inject + (size_t) (row - LR) * D;
            w4_ptr[r] = reinterpret_cast<const uint4*>(wbase + c * N + h * H) + lane;
            wcur[r] = ntload(w4_ptr[r]);
        }
    }
    stage_down_xs<T>(m, xs, sq, rg, slice);
    float acc[T][RW];
#pragma unroll
    for (int k = 0; k < T; ++k) {
#pragma unroll
        for (int r = 0; r < RW; ++r) acc[k][r] = 0.0f;
    }
#pragma unroll
    for (int q = 0; q < HQ; ++q) {
        uint4 wnxt[RW];
        if (q + 1 < HQ) {
#pragma unroll
            for (int r = 0; r < RW; ++r) {
                if (act[r]) wnxt[r] = ntload(w4_ptr[r] + 32 * (q + 1));
            }
        }
        const int j = (lane + 32 * q) * 8;
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const float4 a0 = *reinterpret_cast<const float4*>(&xs[k][j]);
            const float4 a1 = *reinterpret_cast<const float4*>(&xs[k][j + 4]);
#pragma unroll
            for (int r = 0; r < RW; ++r) {
                if (act[r]) acc[k][r] = dot8(wcur[r], a0, a1, acc[k][r]);
            }
        }
        if (q + 1 < HQ) {
#pragma unroll
            for (int r = 0; r < RW; ++r) wcur[r] = wnxt[r];
        }
    }
#pragma unroll
    for (int k = 0; k < T; ++k) {
#pragma unroll
        for (int r = 0; r < RW; ++r) {
            const int row = (rg * WV + wv) * RW + r;
            const float v = wsum(acc[k][r]);
            if (act[r] && lane == 0) m.part[((size_t) k * 2 * HC + slice) * PR + row] = v;
        }
    }
}

// Streaming double-buffered BF16 up projection: drops live weight VGPRs from 4*UP_K (32-40) to 8,
// allowing up to 4-6 blocks/CU (bounded by 64 KiB/CU LDS). Loads w_norm and R only on q==0 (4x fewer loads, T+1 fewer live VGPRs). Bit-exact.
template <int T, int UC_CUR, int TH_CUR, bool PRECOMPUTED = false>
__device__ __forceinline__ void up_stream_body(const RdnaGr& m) {
    __shared__ __align__(16) float lo[T][LR];
    __shared__ __align__(16) float rs[T][HC];
    __shared__ __align__(16) float gw[T][HC];
    constexpr int kUcCurStride = UC_CUR + 1;
    __shared__ __align__(16) float g[T][HC][kUcCurStride];
    static_assert(sizeof(lo) + sizeof(rs) + sizeof(gw) + sizeof(g) <= kGfx1101MaxLdsBytes,
                  "rdna_gr_up_stream LDS exceeds gfx1101 64 KB/CU");
    const int bx = blockIdx.x;
    const int t = threadIdx.x;
    const int rr = t >> 2, q = t & 3;
    const int c = rr / UC_CUR, dd = rr - c * UC_CUR, d = bx * UC_CUR + dd, i = c * N + d;
    const uint4* w4 = reinterpret_cast<const uint4*>(m.a[0].w_up + (size_t) i * LR) + q;
    uint4 wcur = ntload(w4);
    stage_up_coeffs<T, TH_CUR, PRECOMPUTED>(m, bx, lo, rs, gw);
    float acc[T];
#pragma unroll
    for (int k = 0; k < T; ++k) acc[k] = 0.0f;
#pragma unroll
    for (int u = 0; u < UP_K; ++u) {
        uint4 wnxt;
        if (u + 1 < UP_K) wnxt = ntload(w4 + 4 * (u + 1));
        const int j = (q + 4 * u) * 8;
#pragma unroll
        for (int k = 0; k < T; ++k) {
            acc[k] = dot8(wcur, *reinterpret_cast<const float4*>(&lo[k][j]),
                          *reinterpret_cast<const float4*>(&lo[k][j + 4]), acc[k]);
        }
        if (u + 1 < UP_K) wcur = wnxt;
    }
#pragma unroll
    for (int k = 0; k < T; ++k) acc[k] = wsum4_xor(acc[k]);
    if (q == 0) {
        const float wn = __ldg(m.a[0].w_norm + i);
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const FusedGrArgs& a = m.a[k];
            float r = __ldg(a.R + i);
            if (a.apply) {
                r = fmaf(a.bo_prev[d], gw[k][c], r);
                a.R_out[i] = r;
            }
            g[k][c][dd] = r * wn * rs[k][c] * sigm(acc[k]);
        }
    }
    STRATA_HIP_LDS_BARRIER();
    if (t < T * UC_CUR) {
        const int k = t / UC_CUR, col = t - k * UC_CUR;
        float s = 0.0f;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) s += g[k][cc][col];
        m.a[k].mixed[bx * UC_CUR + col] = s / (float) HC;
    }
    if (m.a[0].q8_mixed != nullptr) q8_tail<T, UC_CUR, TH_CUR>(m, bx * UC_CUR);
}

template <int T>
constexpr int kUpStreamMinBlocks =
    ((size_t) T * (LR + HC + HC * (UC + 1)) * sizeof(float)) * 4u <= kGfx1101MaxLdsBytes ? 4
    : (((size_t) T * (LR + HC + HC * (UC + 1)) * sizeof(float)) * 2u <= kGfx1101MaxLdsBytes ? 2 : 1);

template <int T, bool PRECOMPUTED = false>
__global__ void STRATA_GR_LAUNCH_BOUNDS(TH, kUpStreamMinBlocks<T>) rdna_gr_up_stream(RdnaGr m) {
    up_stream_body<T, UC, TH, PRECOMPUTED>(m);
}

// Fine-grained UC=8, TH=128 (4 waves/block) streaming BF16 up projection:
// UB_FINE = N / 8 (256 blocks on q4_lite, 320 on flash_next) improves 60-CU load balance (1.25x vs 1.5x).
template <int T>
constexpr int kUpFineMinBlocks =
    ((size_t) T * (LR + HC + HC * (UC_FINE + 1)) * sizeof(float)) * 6u <= kGfx1101MaxLdsBytes ? 6
    : (((size_t) T * (LR + HC + HC * (UC_FINE + 1)) * sizeof(float)) * 5u <= kGfx1101MaxLdsBytes ? 5
    : (((size_t) T * (LR + HC + HC * (UC_FINE + 1)) * sizeof(float)) * 4u <= kGfx1101MaxLdsBytes ? 4
    : (((size_t) T * (LR + HC + HC * (UC_FINE + 1)) * sizeof(float)) * 2u <= kGfx1101MaxLdsBytes ? 2 : 1)));

template <int T, bool PRECOMPUTED = false>
__global__ void STRATA_GR_LAUNCH_BOUNDS(TH_FINE, kUpFineMinBlocks<T>) rdna_gr_up_fine(RdnaGr m) {
    up_stream_body<T, UC_FINE, TH_FINE, PRECOMPUTED>(m);
}

// H02 (STRATA_RDNA_GR_Q32=1, or automatically when q8_mixed != nullptr && q8_cnt == nullptr):
// 1 CTA owns a full 32-column Q8_1 block (2 sequential 16-column passes with streaming weights),
// staging mixed32 in LDS and quantizing directly to q8_mixed with zero __threadfence, zero atomicAdd,
// zero q8_cnt traffic, and zero volatile global re-read. Bit-exact with q8_tail / native_quantize_q8_1.
template <int T, bool A8 = false, bool PRECOMPUTED = false>
__device__ __forceinline__ void up_q32_body(const RdnaGr& m) {
    __shared__ __align__(16) uint32_t loq[A8 ? T : 1][LR / 4];
    __shared__ __align__(16) float lod[A8 ? T : 1][LR / 32];
    __shared__ __align__(16) float lo[T][LR];
    __shared__ __align__(16) float rs[T][HC];
    __shared__ __align__(16) float gw[T][HC];
    constexpr int kUcStride = UC + 1;
    __shared__ __align__(16) float g[T][HC][kUcStride];
    __shared__ __align__(16) float mixed32[T][kMixed32Stride];
    static_assert(sizeof(loq) + sizeof(lod) + sizeof(lo) + sizeof(rs) + sizeof(gw) + sizeof(g) + sizeof(mixed32) <=
                      kGfx1101MaxLdsBytes,
                  "rdna_gr_up_q32 LDS exceeds gfx1101 64 KB/CU");
    const int bx = blockIdx.x;
    const int t = threadIdx.x;
    const int rr = t >> 2, q = t & 3;
    const int c = rr / UC, dd = rr - c * UC;
    stage_up_coeffs<T, TH, PRECOMPUTED>(m, bx, lo, rs, gw);
    if constexpr (A8) {
        for (int idx = t; idx < T * (LR / 4); idx += TH) {
            const int k = idx / (LR / 4), f = idx - k * (LR / 4);
            const float4 v = *reinterpret_cast<const float4*>(&lo[k][4 * f]);
            quant4(v, &loq[k][f], &lod[k][f >> 3], (f & 7) == 0);
        }
        STRATA_HIP_LDS_BARRIER();
    }
#pragma unroll 1
    for (int half = 0; half < 2; ++half) {
        const int d = bx * 32 + half * UC + dd;
        const int i = c * N + d;
        float acc[T];
        if constexpr (A8) {
            const int8_t* qu = reinterpret_cast<const int8_t*>(m.a[0].w_up);
            const float* su = m.a[0].s_up;
            const uint2* w2 = reinterpret_cast<const uint2*>(qu + (size_t) i * LR);
            uint2 w8[UP_K];
            float d8[UP_K];
#pragma unroll
            for (int u = 0; u < UP_K; ++u) {
                w8[u] = ntload2(w2 + q + 4 * u);
                d8[u] = __ldg(su + (size_t) i * (LR / 32) + ((q + 4 * u) >> 2));
            }
#pragma unroll
            for (int k = 0; k < T; ++k) {
                float a = 0.0f;
#pragma unroll
                for (int u = 0; u < UP_K; ++u) {
                    const int j = (q + 4 * u) * 8;
                    a = fmaf(d8[u] * lod[k][j >> 5],
                             (float) dot8i(w8[u], *reinterpret_cast<const uint2*>(&loq[k][j >> 2])), a);
                }
                acc[k] = wsum4_xor(a);
            }
        } else {
            const uint4* w4 = reinterpret_cast<const uint4*>(m.a[0].w_up + (size_t) i * LR) + q;
            uint4 wcur = ntload(w4);
#pragma unroll
            for (int k = 0; k < T; ++k) acc[k] = 0.0f;
#pragma unroll
            for (int u = 0; u < UP_K; ++u) {
                uint4 wnxt;
                if (u + 1 < UP_K) wnxt = ntload(w4 + 4 * (u + 1));
                const int j = (q + 4 * u) * 8;
#pragma unroll
                for (int k = 0; k < T; ++k) {
                    acc[k] = dot8(wcur, *reinterpret_cast<const float4*>(&lo[k][j]),
                                  *reinterpret_cast<const float4*>(&lo[k][j + 4]), acc[k]);
                }
                if (u + 1 < UP_K) wcur = wnxt;
            }
#pragma unroll
            for (int k = 0; k < T; ++k) acc[k] = wsum4_xor(acc[k]);
        }
        if (q == 0) {
            const float wn = __ldg(m.a[0].w_norm + i);
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const FusedGrArgs& a = m.a[k];
                float r = __ldg(a.R + i);
                if (a.apply) {
                    r = fmaf(a.bo_prev[d], gw[k][c], r);
                    a.R_out[i] = r;
                }
                g[k][c][dd] = r * wn * rs[k][c] * sigm(acc[k]);
            }
        }
        STRATA_HIP_LDS_BARRIER();
        if (t < T * UC) {
            const int k = t / UC, col = t - k * UC;
            float s = 0.0f;
#pragma unroll
            for (int cc = 0; cc < HC; ++cc) s += g[k][cc][col];
            const float mv = s / (float) HC;
            m.a[k].mixed[bx * 32 + half * UC + col] = mv;
            mixed32[k][half * UC + col] = mv;
        }
        STRATA_HIP_LDS_BARRIER();
    }
    const int wave = t >> 5, lane = t & 31;
    for (int k = wave; k < T; k += (TH >> 5)) {
        const float xi = mixed32[k][lane];
        const float amax = wmax32(fabsf(xi));
        const float sum = wsum32_xor(xi);
        const float d = q8_1_finite(amax / 127.0f);
        const int8_t qv = q8_1_quant(xi, d, amax);
        RdnaQ81* y = reinterpret_cast<RdnaQ81*>(m.a[k].q8_mixed) + bx;
        y->qs[lane] = qv;
        if (lane == 0) y->ds = q8_1_ds(d, sum);
    }
}

template <int T, bool A8>
constexpr size_t kUpQ32LdsBytes =
    ((size_t) (A8 ? T : 1) * (LR / 4) * sizeof(uint32_t)) +
    ((size_t) (A8 ? T : 1) * (LR / 32) * sizeof(float)) +
    ((size_t) T * (LR + 2 * HC + HC * (UC + 1) + kMixed32Stride) * sizeof(float));

template <int T, bool A8>
constexpr int kUpQ32MinBlocks =
    A8 ? 2
       : (kUpQ32LdsBytes<T, false> * 4u <= kGfx1101MaxLdsBytes
              ? 4
              : (kUpQ32LdsBytes<T, false> * 2u <= kGfx1101MaxLdsBytes ? 2 : 1));

template <int T, bool A8 = false, bool PRECOMPUTED = false>
__global__ void STRATA_GR_LAUNCH_BOUNDS(TH, kUpQ32MinBlocks<T, A8>) rdna_gr_up_q32(RdnaGr m) {
    up_q32_body<T, A8, PRECOMPUTED>(m);
}

inline bool rdna_gr_env_bool(const char* name, bool default_val) {
    const int tri = strata::common::detail::env_flag_tristate(name);
    if (tri >= 0) return tri != 0;
    const char* v = std::getenv(name);
    return (v != nullptr && v[0] != '\0') ? (std::atoi(v) != 0) : default_val;
}

inline int gr_down_rw_requested() {
    const char* v = std::getenv("STRATA_RDNA_GR_DOWN_RW");
    if (v == nullptr || v[0] == '\0') return 2;
    const int rw = std::atoi(v);
    return (rw == 1 || rw == 2) ? rw : 2;
}

template <int T>
void launch_gr(const RdnaGr& m, cudaStream_t st, unsigned long long* sb, int si, int dev) {
    const bool use_q32 = (m.a[0].q8_mixed != nullptr) &&
                         (m.a[0].q8_cnt == nullptr || rdna_gr_env_bool("STRATA_RDNA_GR_Q32", false));
    if (sb) gpu_stamp(sb, si, st);
    if (m.a[0].s_down != nullptr && m.a[0].s_up != nullptr) {
        constexpr int kFusedBlocks = (LR / (2 * WV) + 1) * 2 * HC;  // 168 blocks
        if (!use_q32 && rdna_gr_env_bool("STRATA_GR_FUSED", false) && m.bar != nullptr && sb == nullptr &&
            dev >= 0 && dev < 64) {
            int8_t can_fuse = g_gr_can_fuse[dev].load(std::memory_order_relaxed);
            if (can_fuse == 0) {
                int cus = 0, per = 0;
                cudaDeviceGetAttribute(&cus, cudaDevAttrMultiProcessorCount, dev);
                (void) hipOccupancyMaxActiveBlocksPerMultiprocessor(&per, rdna_gr_fused<8>, TH, 0);
#if defined(_WIN32)
                constexpr bool kWin = true;
#else
                constexpr bool kWin = false;
#endif
                const PersistentGridPlan plan = compute_safe_persistent_grid(cus > 0 ? cus : 60, per > 0 ? per : 1, kFusedBlocks, kWin);
                can_fuse = plan.can_fuse_fixed ? 2 : 1;
                g_gr_can_fuse[dev].store(can_fuse, std::memory_order_relaxed);
            }
            if (can_fuse == 2) {
                rdna_gr_fused<T><<<kFusedBlocks, TH, 0, st>>>(m);
                return;
            }
        }
        rdna_gr_down_a8<T, 2><<<dim3(LR / (2 * WV) + 1, 2 * HC), TH, 0, st>>>(m);
        if (sb) gpu_stamp(sb, si + 1, st);
        if (use_q32) {
            rdna_gr_up_q32<T, true, false><<<UB_Q32, TH, 0, st>>>(m);
        } else {
            rdna_gr_up<T, true, false><<<UB, TH, 0, st>>>(m);
        }
        return;
    }
    const bool stream_opt = rdna_gr_env_bool("STRATA_RDNA_GR_STREAM", false);
    const bool fine_up = rdna_gr_env_bool("STRATA_RDNA_GR_FINE_UP", false);
    const bool prep_opt = rdna_gr_env_bool("STRATA_RDNA_GR_PREP", false);
    const int rw = gr_down_rw_requested();
    if (stream_opt) {
        if (rw == 1) {
            rdna_gr_down_stream<T, 1><<<dim3((PR + WV - 1) / WV, 2 * HC), TH, 0, st>>>(m);
        } else {
            rdna_gr_down_stream<T, 2><<<dim3((PR + 2 * WV - 1) / (2 * WV), 2 * HC), TH, 0, st>>>(m);
        }
    } else if (rw == 1) {
        rdna_gr_down<T, 1><<<dim3((PR + WV - 1) / WV, 2 * HC), TH, 0, st>>>(m);
    } else {
        rdna_gr_down<T, 2><<<dim3((PR + 2 * WV - 1) / (2 * WV), 2 * HC), TH, 0, st>>>(m);
    }
    if (sb) gpu_stamp(sb, si + 1, st);
    if (prep_opt) {
        rdna_gr_prep<T><<<1, TH, 0, st>>>(m);
        if (use_q32) {
            rdna_gr_up_q32<T, false, true><<<UB_Q32, TH, 0, st>>>(m);
        } else if (fine_up) {
            rdna_gr_up_fine<T, true><<<UB_FINE, TH_FINE, 0, st>>>(m);
        } else if (stream_opt) {
            rdna_gr_up_stream<T, true><<<UB, TH, 0, st>>>(m);
        } else {
            rdna_gr_up<T, false, true><<<UB, TH, 0, st>>>(m);
        }
    } else if (use_q32) {
        rdna_gr_up_q32<T, false, false><<<UB_Q32, TH, 0, st>>>(m);
    } else if (fine_up) {
        rdna_gr_up_fine<T, false><<<UB_FINE, TH_FINE, 0, st>>>(m);
    } else if (stream_opt) {
        rdna_gr_up_stream<T, false><<<UB, TH, 0, st>>>(m);
    } else {
        rdna_gr_up<T, false, false><<<UB, TH, 0, st>>>(m);
    }
}

}  // namespace

bool rdna_gr_enabled() {
    if (const char* v = std::getenv("STRATA_GR_RDNA"); v != nullptr && v[0] != '\0') {
        return rdna_gr_env_bool("STRATA_GR_RDNA", false);
    }
    return rdna_gr_env_bool("STRATA_HIP_FAST_DEC", false);
}

void rdna_gr_init() {
    if (!rdna_gr_env_bool("STRATA_GR_FUSED", false)) return;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64 ||
        g_gr_bar[dev].load(std::memory_order_acquire) != nullptr) return;
    unsigned* bar = nullptr;
    if (cudaMalloc((void**) &bar, 64) == cudaSuccess) {
        if (cudaMemset(bar, 0, 64) == cudaSuccess) {
            unsigned* expected = nullptr;
            if (!g_gr_bar[dev].compare_exchange_strong(expected, bar, std::memory_order_release, std::memory_order_relaxed)) {
                cudaFree(bar);
            }
        } else {
            cudaFree(bar);
        }
    }
}

void rdna_gr_read_multi(const FusedGrArgs* a, int n_tok, float* scratch, void* stream,
                        unsigned long long* sb, int si) {
    RdnaGr m;
    for (int t = 0; t < n_tok; ++t) m.a[t] = a[t];
    m.part = scratch;
    m.ss = scratch + (size_t) n_tok * 2 * HC * PR;
    m.coeff_rs = m.ss + (size_t) n_tok * 2 * HC;
    m.coeff_gw = m.coeff_rs + (size_t) n_tok * HC;
    m.coeff_lo = m.coeff_gw + (size_t) n_tok * HC;
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64) {
        m.bar = g_gr_bar[dev].load(std::memory_order_acquire);
    }
    cudaStream_t st = (cudaStream_t) stream;
    switch (n_tok) {
        case 1: launch_gr<1>(m, st, sb, si, dev); break;
        case 2: launch_gr<2>(m, st, sb, si, dev); break;
        case 3: launch_gr<3>(m, st, sb, si, dev); break;
        case 4: launch_gr<4>(m, st, sb, si, dev); break;
        case 5: launch_gr<5>(m, st, sb, si, dev); break;
        case 6: launch_gr<6>(m, st, sb, si, dev); break;
        case 7: launch_gr<7>(m, st, sb, si, dev); break;
        default: launch_gr<8>(m, st, sb, si, dev); break;
    }
}

#else

bool rdna_gr_enabled() { return false; }
void rdna_gr_read_multi(const FusedGrArgs*, int, float*, void*, unsigned long long*, int) {}
void rdna_gr_init() {}

#endif

}  // namespace strata::kernels
