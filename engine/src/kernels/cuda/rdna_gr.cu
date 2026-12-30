// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// src/kernels/cuda/rdna_gr.cu - RX 7800 XT (gfx1101, 60 CUs, Wave32) DPP hyper-connection read:
// split-K down + partial-folding up (opt-in via STRATA_GR_RDNA=1 or STRATA_HIP_FAST_DEC=1).
// Operates directly on FusedGrArgs (BF16 and s_down/s_up per-32 FP32-scale int8) with WDDM-safe
// wall_clock64() spin guards (rdna3_wddm_guard.hpp) and fused single-pass R/norm staging.
#include "strata/common/rdna3_wave32_primitives.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/dispatch_stats.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/hc_down_pair.hpp"
#include "strata/kernels/hc_fold_once.hpp"
#include "strata/kernels/hc_exact_q8.hpp"
#include "strata/kernels/hc_up_pair.hpp"
#include "strata/kernels/hc_up_exact_q8.hpp"
#include "strata/gfx1101/rdna3_external_wave5_adapt.hpp"
#include "strata/kernels/q8_1_finite.hpp"
#include "strata/kernels/rdna3_wddm_guard.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_fp16.h>
#include <type_traits>
#include <cuda_runtime.h>
#include "strata/kernels/dp4a.hpp"
#include "strata/core/hip_wave32_primitives.cuh"
#include <atomic>
#include <cerrno>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include "mmvq_env.hpp"

#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906)
#include "../hip/rdna_gr_t26_lowvgpr_gfx1101.hpp"
#if defined(__gfx1101__)
#include "../hip/swift_w7_kq_gr_callsite_bridge_gfx1101.hpp"
#include "../hip/swift_w8_to_w11_unified_bridge_gfx1101.hpp"
#endif
#endif

namespace strata::kernels {

bool rdna_gr_enabled();
void rdna_gr_read_multi(const FusedGrArgs* a, int n_tok, float* scratch, void* stream,
                        unsigned long long* sb, int si, const uint8_t* exact_up, bool* fold_once, HcInputStage* input,
                        const uint8_t* exact_down = nullptr);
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
constexpr int TH = hc_down_pair::kBaseThreads, WV = hc_down_pair::wave_count(false);
constexpr int HQ = H / 8 / 32;
constexpr int UC = 16;
constexpr int UB = N / UC;
constexpr int UC_FINE = 8;
constexpr int TH_FINE = 128;
constexpr int UB_FINE = N / UC_FINE;
constexpr std::size_t kGfx1101MaxLdsBytes = 65536u;
constexpr float kGrSubnormalFloor = 1.17549435e-38f;  // FLT_MIN

#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "rdna_gr requires Wave32 on gfx1101");
#endif

#define STRATA_GR_LAUNCH_BOUNDS(MAX_T, MIN_B) __launch_bounds__((MAX_T), (MIN_B))

std::atomic<unsigned*> g_gr_bar[64] = {};
std::atomic<int8_t> g_gr_can_fuse[64] = {};   // 0 unknown, 1 no, 2 yes
std::atomic<int> g_gr_bf16_fuse_blocks[64] = {};  // 0 unknown, -1 no, >0 safe gridDim.x (multiple of 8)
std::atomic<int> g_gr_eq8_fuse_blocks[64] = {};   // 0 unknown, -1 no, >0 safe gridDim.x for Exact-Q8 fused Down+Up

struct RdnaGr {
    FusedGrArgs a[kFusedGrMaxT];
    float* part = nullptr;
    float* ss = nullptr;
    unsigned* bar = nullptr;
    bool vec4_sum = false;
};

typedef unsigned int gr_u32x4 __attribute__((ext_vector_type(4)));
typedef unsigned int gr_u32x2 __attribute__((ext_vector_type(2)));

// RDNA 3 (gfx1101 / 64 MiB MALL): HC weights (~170-320 MiB across 40 layers) exceed MALL capacity;
// nontemporal streaming loads prevent evicting hot KV cache / GDN state / activations from MALL
// (verified on RX 7800 XT rocprofv3: cached __ldg regressed rdna_gr_bf16_fused by +174 us/r).
__device__ __forceinline__ uint4 ntload(const uint4* p) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1200__) || defined(__gfx1201__))
    const gr_u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const gr_u32x4*>(p));
    return make_uint4(v[0], v[1], v[2], v[3]);
#else
    return __ldg(p);
#endif
}
__device__ __forceinline__ uint2 ntload2(const uint2* p) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1200__) || defined(__gfx1201__))
    const gr_u32x2 v = __builtin_nontemporal_load(reinterpret_cast<const gr_u32x2*>(p));
    return make_uint2(v[0], v[1]);
#else
    return __ldg(p);
#endif
}
__device__ __forceinline__ float sigm(float x) {
    return 1.0f / (1.0f + exp2f((-x) * strata::gfx1101::ext_wave5::kRcpLn2));
}

#define STRATA_GR_DPP(v, ctrl) __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), ctrl, 0xf, 0xf, true))
#define STRATA_GR_DPP_MAX(v, ctrl) __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), ctrl, 0xf, 0xf, true))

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

template<bool Vec4, int Step = 0>
__device__ __forceinline__ float q8_sum(float x) {
    if constexpr (Step == 5) return x;
    else {
        constexpr int mask = hc_up_pair::sum_offset<Vec4>(Step);
        // This TU is Wave32-only. ROCm 10.2 can omit the wave-size
        // predefine, making the generic shuffle use ds_bpermute.
        float other;
        if constexpr (mask == 16)
            other = __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(x),
                                  0x76543210u, 0xfedcba98u, false, false));
        else
            other = STRATA_GR_DPP(x, 0x160 | mask);
        return q8_sum<Vec4, Step + 1>(x + other);
    }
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

template<bool F16>
__device__ __forceinline__ float dot8_view(const uint4 w, const float4 x0, const float4 x1, float a) {
    if constexpr (!F16) return dot8(w, x0, x1, a);
    const auto fp = [](uint32_t u) { return __half2float(__ushort_as_half(uint16_t(u))); };
    a = fmaf(fp(w.x), x0.x, a); a = fmaf(fp(w.x >> 16), x0.y, a);
    a = fmaf(fp(w.y), x0.z, a); a = fmaf(fp(w.y >> 16), x0.w, a);
    a = fmaf(fp(w.z), x1.x, a); a = fmaf(fp(w.z >> 16), x1.y, a);
    a = fmaf(fp(w.w), x1.z, a); a = fmaf(fp(w.w >> 16), x1.w, a);
    return a;
}

// Single fused pass over R, bo_prev, w_norm: stages xs[k] and accumulates sum-of-squares for rg == 0.
template <int T, bool Pair = false>
__device__ __forceinline__ void stage_down_xs(const RdnaGr& m, float (&xs)[T][H], float (&sq)[WV][T], int rg, int slice) {
    const int t = threadIdx.x, lane = t & 31, wv = t >> 5;
    const int c = slice >> 1, h = slice & 1, e0 = c * N + h * H;
    // The partner waves must wait at the same barrier but must not
    // reload xs or write outside the original 8-wave sum-of-squares tree.
    if (!Pair || hc_down_pair::stage_lane(true, t)) {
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
    }
    STRATA_HIP_LDS_BARRIER();
    if (rg == 0 && t < T) {
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < WV; ++w) s += sq[w][t];
        m.ss[t * 2 * HC + slice] = s;
    }
}

// The RW2 Down grid previously reconstructed R' * w_norm in each
// of 17 row groups. Up then reconstructed it again to write R'. Preserve
// Down's rg==0 lane/tree for the sum of squares, and publish both values
// once. A whole half is dead before QSA uses this plane on the same stream.
template<int Half>
__global__ void STRATA_GR_LAUNCH_BOUNDS(TH, 2) rdna_gr_input_once(RdnaGr m, float* input) {
    static_assert(Half == H && Half == TH * 4);
    __shared__ alignas(16) float sq[WV];
    const int slice = blockIdx.x, k = blockIdx.y, t = threadIdx.x;
    const int c = slice >> 1, h = slice & 1;
    const auto& a = m.a[k];
    const float gate = a.apply ? 2.0f * sigm(a.inj_prev[c] / (float) HC) : 0.0f;
    const int i = slice * H + t * 4;
    float4 r = __ldg(reinterpret_cast<const float4*>(a.R + i));
    const float4 b = a.apply ? __ldg(reinterpret_cast<const float4*>(a.bo_prev + h * H + t * 4))
                             : make_float4(0.f, 0.f, 0.f, 0.f);
    const float4 w = __ldg(reinterpret_cast<const float4*>(a.w_norm + i));
    const float4 x = make_float4(hc_fold_once::input_word(r.x, w.x, a.apply, b.x, gate),
                                 hc_fold_once::input_word(r.y, w.y, a.apply, b.y, gate),
                                 hc_fold_once::input_word(r.z, w.z, a.apply, b.z, gate),
                                 hc_fold_once::input_word(r.w, w.w, a.apply, b.w, gate));
    if (a.apply) *reinterpret_cast<float4*>(a.R_out + i) = r;
    *reinterpret_cast<float4*>(input + (size_t) k * D + i) = x;
    const float v = wsum(fmaf(r.w, r.w, fmaf(r.z, r.z, fmaf(r.y, r.y, fmaf(r.x, r.x, 0.0f)))));
    if (!(t & 31)) sq[t >> 5] = v;
    STRATA_HIP_LDS_BARRIER();
    if (t == 0) {
        float sum = 0.f;
#pragma unroll
        for (int wv = 0; wv < WV; ++wv) sum += sq[wv];
        m.ss[k * 2 * HC + slice] = sum;
    }
}

// Each quad shares one FP16 scale per 32 consecutive signed codes. Keep
// the original eight sequential FP32 FMAs and reduce the same lane tree.
__device__ __forceinline__ float dot8_exact_q8(uint2 w, float scale, float4 x0, float4 x1, float a) {
    const auto bf = [=](uint32_t word, int j) {
        return __uint_as_float(hc_up_exact_q8::operand_bits(scale, word, j));
    };
    a = fmaf(bf(w.x, 0), x0.x, a); a = fmaf(bf(w.x, 1), x0.y, a);
    a = fmaf(bf(w.x, 2), x0.z, a); a = fmaf(bf(w.x, 3), x0.w, a);
    a = fmaf(bf(w.y, 0), x1.x, a); a = fmaf(bf(w.y, 1), x1.y, a);
    a = fmaf(bf(w.y, 2), x1.z, a); a = fmaf(bf(w.y, 3), x1.w, a);
    return a;
}

// Pre-decode exact BF16 operands once and apply to two tokens (bit-identical to two dot8_exact_q8 calls).
__device__ __forceinline__ void dot8_exact_q8_pair(uint2 w, float scale,
                                                   float4 a0, float4 a1, float4 b0, float4 b1,
                                                   float& acc0, float& acc1, bool two) {
    const auto bf = [=](uint32_t word, int j) {
        return __uint_as_float(hc_up_exact_q8::operand_bits(scale, word, j));
    };
    const float w0 = bf(w.x, 0), w1 = bf(w.x, 1), w2 = bf(w.x, 2), w3 = bf(w.x, 3);
    const float w4 = bf(w.y, 0), w5 = bf(w.y, 1), w6 = bf(w.y, 2), w7 = bf(w.y, 3);
    acc0 = fmaf(w0, a0.x, acc0); acc0 = fmaf(w1, a0.y, acc0);
    acc0 = fmaf(w2, a0.z, acc0); acc0 = fmaf(w3, a0.w, acc0);
    acc0 = fmaf(w4, a1.x, acc0); acc0 = fmaf(w5, a1.y, acc0);
    acc0 = fmaf(w6, a1.z, acc0); acc0 = fmaf(w7, a1.w, acc0);
    if (two) {
        acc1 = fmaf(w0, b0.x, acc1); acc1 = fmaf(w1, b0.y, acc1);
        acc1 = fmaf(w2, b0.z, acc1); acc1 = fmaf(w3, b0.w, acc1);
        acc1 = fmaf(w4, b1.x, acc1); acc1 = fmaf(w5, b1.y, acc1);
        acc1 = fmaf(w6, b1.z, acc1); acc1 = fmaf(w7, b1.w, acc1);
    }
}

template <int T, int RW, bool Pair = false>
__global__ void STRATA_GR_LAUNCH_BOUNDS((Pair ? hc_down_pair::kPairThreads : TH), (T <= 4 ? 2 : 1)) rdna_gr_down(RdnaGr m) {
    constexpr bool Staged = false, Q8Down = false;
    constexpr const uint8_t* exact_down = nullptr;
#include "rdna_gr_down_body.inl"
}

template<int T>
__global__ void STRATA_GR_LAUNCH_BOUNDS(TH, 2) rdna_gr_down_staged(RdnaGr m) {
    constexpr int RW = 2;
    constexpr bool Pair = false, Staged = true, Q8Down = false;
    constexpr const uint8_t* exact_down = nullptr;
#include "rdna_gr_down_body.inl"
}

template<int T>
__global__ void STRATA_GR_LAUNCH_BOUNDS(hc_down_pair::kPairThreads, 2) rdna_gr_down_staged_pair(RdnaGr m) {
    constexpr int RW = 2;
    constexpr bool Pair = true, Staged = true, Q8Down = false;
    constexpr const uint8_t* exact_down = nullptr;
#include "rdna_gr_down_body.inl"
}

template<int T>
__global__ void STRATA_GR_LAUNCH_BOUNDS(TH, 2) rdna_gr_down_staged_exact(RdnaGr m, const uint8_t* exact_down) {
    constexpr int RW = 2;
    constexpr bool Pair = false, Staged = true, Q8Down = true;
#include "rdna_gr_down_body.inl"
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
    __shared__ alignas(16) uint32_t xq[T][H / 4];
    __shared__ alignas(16) float xd[T][H / 32];
    __shared__ alignas(16) float sq[WV][T];
    static_assert(sizeof(xq) + sizeof(xd) + sizeof(sq) <= kGfx1101MaxLdsBytes,
                  "rdna_gr_down_a8 LDS exceeds gfx1101 64 KB/CU");
    const int t = threadIdx.x, lane = t & 31, wv = t >> 5;
    const int rg = bx, slice = by, c = slice >> 1, h = slice & 1;
    if (rg == LR / (RW * WV)) {
        if (m.a[0].w_inject != nullptr) inject_slice<T>(m, slice);
        return;
    }
    const int e0 = c * N + h * H;
    const int e0_s = e0 >> 5;
    const int8_t* qd = reinterpret_cast<const int8_t*>(m.a[0].w_down) + e0;
    const float* sd = m.a[0].s_down + e0_s;
    uint2 wq[RW][HQ];
    float wd[RW][HQ];
    bool act[RW];
#pragma unroll
    for (int r = 0; r < RW; ++r) {
        const int row = (rg * WV + wv) * RW + r;
        act[r] = row < LR;
        if (!act[r]) continue;
        const uint2* w2 = reinterpret_cast<const uint2*>(qd + (size_t) row * D);
        const float* s2 = sd + (size_t) row * (D / 32);
#pragma unroll
        for (int q = 0; q < HQ; ++q) {
            wq[r][q] = ntload2(w2 + lane + 32 * q);
            wd[r][q] = __ldg(s2 + ((lane + 32 * q) >> 2));
        }
    }
    // Single fused pass over R, bo_prev, w_norm: quantizes xq/xd and accumulates sum-of-squares for rg == 0.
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
__global__ void STRATA_GR_LAUNCH_BOUNDS(TH, (T <= 4 ? 4 : 2)) rdna_gr_down_a8(RdnaGr m) {
    const uint32_t lin = blockIdx.y * gridDim.x + blockIdx.x;
    const uint32_t wgm = strata::gfx1101::ext_wave5::select_wgm_navi32(gridDim.x, gridDim.y, 1u);
    const auto tile = strata::gfx1101::ext_wave5::map_block_to_tile_grouped(lin, gridDim.x, gridDim.y, 1u, 1u, wgm);
    down_a8_body<T, RW>(m, (int) tile.row, (int) tile.col);
}

struct RdnaQ81 {
    half2 ds;
    int8_t qs[32];
};

// The scalar quantizer and store_q81_vec4 have different FP32 reduction
// orders. Derive the same choice per row, including an unaligned mixed view.
__device__ __forceinline__ void pack_mixed(const RdnaGr& m, int k, int block, int lane, float xi) {
    const bool vec4 = m.vec4_sum && (reinterpret_cast<uintptr_t>(m.a[k].mixed) & 15u) == 0;
    const float amax = wmax32(fabsf(xi));
    const float sum = vec4 ? q8_sum<true>(xi) : q8_sum<false>(xi);
    const float d = q8_1_finite(amax / 127.0f);
    RdnaQ81* y = reinterpret_cast<RdnaQ81*>(m.a[k].q8_mixed) + block;
    y->qs[lane] = q8_1_quant(xi, d, amax);
    if (lane == 0) y->ds = q8_1_ds(d, sum);
}

// Counter-free callers (MTP) may supply noncontiguous destinations. When
// UC16/8 cannot finish a full block locally, stream ordering replaces the
// absent completion counters. One launch for all tokens, not one per row.
__global__ void rdna_gr_pack_rows(RdnaGr m) {
    const int k = blockIdx.y, i = blockIdx.x * TH + threadIdx.x;
    static_assert(N % TH == 0);
    pack_mixed(m, k, i / 32, i & 31, m.a[k].mixed[i]);
}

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
        pack_mixed(m, k, c0 / 32, lane, xi);
    }
}

// Match the stock UC16 reduction tree, once per row in a single launch.
// The existing T*D scratch holds all rows' partials, then all rows' sums
// of squares, then the disjoint gate plane. lo and rs are public outputs.
template<int T>
__global__ void STRATA_GR_LAUNCH_BOUNDS(TH, 2) rdna_gr_fold_once(RdnaGr m) {
    static_assert(T >= 1 && T <= 3 && TH == LR && 2 * HC * PR + 3 * HC <= D);
    __shared__ alignas(16) float rs[HC];
    const int t = threadIdx.x;
    const int k = T == 1 ? 0 : int(blockIdx.x);
    const FusedGrArgs& a = m.a[k];
    if (t < HC) {
        const float s = m.ss[k * 2 * HC + 2 * t] + m.ss[k * 2 * HC + 2 * t + 1];
        const float denom = fmaxf(s / (float) N + a.eps, kGrSubnormalFloor);
        rs[t] = isfinite(denom) ? rsqrtf(denom) : 0.0f;
        a.rs[t] = rs[t];
        m.ss[hc_fold_once::gate_index(T, k, t)] = a.apply ? 2.0f * sigm(a.inj_prev[t] / (float) HC) : 0.0f;
    }
    STRATA_HIP_LDS_BARRIER();
    const float* p = m.part + (size_t) k * 2 * HC * PR;
    const float x = hc_fold_once::reduce<PR>(p + t, rs) / (float) HC;
    a.lo[t] = x / (1.0f + __expf(-x));
    if (t < HC && a.w_inject)
        a.inject_out[t] = hc_fold_once::reduce<PR>(p + LR + t, rs);
}

template <int T, bool A8 = false, bool F16 = false, int Cols = UC, bool Exact = false, bool Folded = false, bool Staged = false>
__device__ __forceinline__ void up_body(const RdnaGr& m, const int bx, const uint8_t* exact_up = nullptr) {
    constexpr int Threads = Cols * HC * 4;
    static_assert(Cols == UC || (Cols == 32 && !A8 && T <= 3));
    __shared__ alignas(16) uint32_t loq[A8 ? T : 1][LR / 4];
    __shared__ alignas(16) float lod[A8 ? T : 1][LR / 32];
    __shared__ alignas(16) float lo[T][LR];
    __shared__ alignas(16) float rs[T][HC];
    __shared__ alignas(16) float gw[T][HC];
    // +1 float stride padding (odd stride, gcd(stride, 32) == 1) prevents LDS bank conflicts in HC reduction.
    constexpr int kUcStride = Cols + 1;
    __shared__ alignas(16) float g[T][HC][kUcStride];
    static_assert(sizeof(loq) + sizeof(lod) + sizeof(lo) + sizeof(rs) + sizeof(gw) + sizeof(g) <= kGfx1101MaxLdsBytes,
                  "rdna_gr_up LDS exceeds gfx1101 64 KB/CU");
    const int t = threadIdx.x;
    const int rr = t >> 2, q = t & 3;
    const int c = rr / Cols, dd = rr - c * Cols, d = bx * Cols + dd;
    const int i = hc_up_pair::row(t, bx, Cols, N);
    uint4 w[UP_K];
    uint2 w8[UP_K];
    float d8[UP_K];
    uint32_t pairs[4];
    if constexpr (Exact) {
        static_assert(!F16 && !A8 && T <= kFusedGrMaxT && Cols == UC && UP_K == 8, "Swift exact Up layout");
        // 256 one-byte codes/row, then eight FP16 scales per row after
        // the code plane. Each lane reads exactly one pair of scales.
        const auto* codes = reinterpret_cast<const uint2*>(exact_up + size_t(i) * LR);
        const auto* scales = reinterpret_cast<const uint32_t*>(exact_up + (size_t) D * LR);
        const uint32_t lane = __ldg(scales + (size_t) i * 4 + q);
#pragma unroll
        for (int u = 0; u < UP_K; ++u) w8[u] = ntload2(codes + q + 4 * u);
        pairs[0] = __builtin_amdgcn_update_dpp(0, int(lane), 0x00, 0xf, 0xf, true);
        pairs[1] = __builtin_amdgcn_update_dpp(0, int(lane), 0x55, 0xf, 0xf, true);
        pairs[2] = __builtin_amdgcn_update_dpp(0, int(lane), 0xaa, 0xf, 0xf, true);
        pairs[3] = __builtin_amdgcn_update_dpp(0, int(lane), 0xff, 0xf, 0xf, true);
    } else if constexpr (A8) {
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
    if constexpr (Folded) {
        static_assert(T <= 3 && !A8 && !F16 && (Threads == LR || (Staged && Cols == 32)));
        // The preceding dispatch on this stream is the publication
        // boundary. No grid spin, counters or cross-stream scratch.
        if (t < T * HC) {
            const int k = t / HC, cs = t - k * HC;
            rs[k][cs] = m.a[k].rs[cs];
            if constexpr (!Staged) gw[k][cs] = m.ss[hc_fold_once::gate_index(T, k, cs)];
        }
        if (Threads == LR || t < LR) {
#pragma unroll
            for (int k = 0; k < T; ++k)
                lo[k][t] = m.a[k].lo[t];
        }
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
        for (int idx = t; idx < T * PR; idx += Threads) {
            const int k = idx / PR, j = idx - k * PR;
            // Only CTA zero publishes injection; the final mixer has no such
            // partials at all. Do not load an unwritten scratch tail.
            if (j >= LR && (bx != 0 || !m.a[0].w_inject)) continue;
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
    }
    STRATA_HIP_LDS_BARRIER();
    if constexpr (A8) {
        for (int idx = t; idx < T * (LR / 4); idx += Threads) {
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
            else if constexpr (Exact) {
                const uint16_t h = uint16_t(pairs[u >> 1] >> ((u & 1) * 16));
                a = dot8_exact_q8(w8[u], __half2float(__ushort_as_half(h)), *reinterpret_cast<const float4*>(&lo[k][j]),
                                  *reinterpret_cast<const float4*>(&lo[k][j + 4]), a);
            } else a = dot8_view<F16>(w[u], *reinterpret_cast<const float4*>(&lo[k][j]), *reinterpret_cast<const float4*>(&lo[k][j + 4]), a);
        }
        acc[k] = wsum4_xor(a);
    }
    if (q == 0) {
        const float wn = Staged ? 1.0f : __ldg(m.a[0].w_norm + i);
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const FusedGrArgs& a = m.a[k];
            float r = __ldg(a.R + i);
            if constexpr (Staged) {
                static_assert(Folded && !Exact);
                g[k][c][dd] = r * rs[k][c] * sigm(acc[k]);
            } else {
                if (a.apply) {
                    r = fmaf(a.bo_prev[d], gw[k][c], r);
                    a.R_out[i] = r;
                }
                g[k][c][dd] = r * wn * rs[k][c] * sigm(acc[k]);
            }
        }
    }
    STRATA_HIP_LDS_BARRIER();
    if (t < T * Cols) {
        const int k = t / Cols, col = t - k * Cols;
        float s = 0.0f;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) s += g[k][cc][col];
        const float mixed = s / (float) HC;
        m.a[k].mixed[bx * Cols + col] = mixed;
        // One full wave per token owns all 32 elements. No inter-CTA
        // counter, device fence, or global mixed reload on this path.
        if constexpr (Cols == 32) {
            if (m.a[0].q8_mixed) pack_mixed(m, k, bx, col, mixed);
        }
    }
    if constexpr (Cols != 32) {
        if (m.a[0].q8_mixed && m.a[0].q8_cnt) q8_tail<T, UC, TH>(m, bx * UC);
    }
}

template <int T, bool A8 = false, bool F16 = false>
__global__ void STRATA_GR_LAUNCH_BOUNDS(TH, 2) rdna_gr_up(RdnaGr m) {
    up_body<T, A8, F16>(m, blockIdx.x);
}

template <int T>
__global__ void STRATA_GR_LAUNCH_BOUNDS(TH, 2) rdna_gr_up_exact_q8(RdnaGr m, const uint8_t* exact_up) {
    up_body<T, false, false, UC, true>(m, blockIdx.x, exact_up);
}

template<int T, bool Exact>
__global__ void STRATA_GR_LAUNCH_BOUNDS(TH, 2) rdna_gr_up_folded(RdnaGr m, const uint8_t* exact_up) {
    up_body<T, false, false, UC, Exact, true>(m, blockIdx.x, exact_up);
}

template<int T>
__global__ void STRATA_GR_LAUNCH_BOUNDS(TH, 2) rdna_gr_up_staged(RdnaGr m) {
    up_body<T, false, false, UC, false, true, true>(m, blockIdx.x);
}

template<int T>
__global__ void STRATA_GR_LAUNCH_BOUNDS(hc_up_pair::kThreads, 2) rdna_gr_up_staged_q8(RdnaGr m) {
    up_body<T, false, false, hc_up_pair::kColumns, false, true, true>(m, blockIdx.x);
}

template <int T, bool F16>
__global__ void STRATA_GR_LAUNCH_BOUNDS(hc_up_pair::kThreads, 2) rdna_gr_up_pair(RdnaGr m) {
    up_body<T, false, F16, hc_up_pair::kColumns>(m, blockIdx.x);
}

__device__ __forceinline__ bool grid_barrier_bounded(unsigned* bar, unsigned nblocks, uint64_t t0) {
    __shared__ int ok;
    __syncthreads();
    if (threadIdx.x == 0) {
        int done = 1;
        if (__hip_atomic_load(bar + 2, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) != 0u) {
            done = 0;
        } else {
            const unsigned g = __hip_atomic_load(bar + 1, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
            __threadfence();
            if (atomicAdd(bar, 1u) == nblocks - 1) {
                atomicExch(bar, 0u);
                __threadfence();
                __hip_atomic_fetch_add(bar + 1, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            } else {
                uint32_t iter = 0;
                while (__hip_atomic_load(bar + 1, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) == g) {
                    __builtin_amdgcn_s_sleep(1);
                    if (rdna3_spin_expired(t0, iter, nullptr, 1u) ||
                        __hip_atomic_load(bar + 2, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) != 0u) {
                        __hip_atomic_store(bar + 2, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                        done = 0;
                        break;
                    }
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

// Persistent co-resident BF16 / Exact-Q8 HC fused Down + Up kernel (STRATA_GR_BF16_FUSED=1).
// Eliminates 81.6 inter-kernel barriers/rnd and keeps m.part / m.ss hot in L2/MALL.
// When ExactDown=true, ExactUp=true (STRATA_HC_EXACT_Q8_FUSED=1), reads native GGUF Q8_0 slabs
// (-46.875% GDDR6 bytes = -305 MiB/round) while reconstructing exact BF16 operands (Delta-KLD = 0).
template <int T, bool F16 = false, bool ExactDown = false, bool ExactUp = false, bool UpPrefetch = false>
__global__ void STRATA_GR_LAUNCH_BOUNDS(TH, (T == 1 ? 4 : (T <= 4 ? 2 : 1)))
rdna_gr_bf16_fused(RdnaGr m, const uint8_t* exact_down = nullptr, const uint8_t* exact_up = nullptr) {
    constexpr int kUcStride = UC + 1;
    union SharedUnion {
        struct {
            float xs[T][H];
            float sq[WV][T];
        } down;
        struct {
            float lo[T][LR];
            float rs[T][HC];
            float gw[T][HC];
            float g[T][HC][kUcStride];
        } up;
    };
    __shared__ alignas(16) SharedUnion smem;
    static_assert(sizeof(SharedUnion) <= kGfx1101MaxLdsBytes, "rdna_gr_bf16_fused LDS exceeds 64 KB/CU");

    const uint64_t t0 = (uint64_t) wall_clock64();
    const int t = (int)threadIdx.x;
    const int lane = t & 31;
    const int wv = t >> 5;
    const int n_blocks = (int)gridDim.x;

    // Phase 1: Down (gridDim.x is a multiple of 8 = 2*HC; slice is constant per block so stage_down_xs runs ONCE)
    {
        const int rpb = n_blocks >> 3;
        const int slice = (int)blockIdx.x & 7;
        const int rg0 = (int)blockIdx.x >> 3;
        const int c = slice >> 1;
        const int h = slice & 1;
        const int e0 = c * N + h * H;
        const int active_rows = m.a[0].w_inject ? PR : LR;
        const int n_rg = (active_rows + 2 * WV - 1) / (2 * WV);

        stage_down_xs<T, false>(m, smem.down.xs, smem.down.sq, rg0, slice);

        for (int rg = rg0; rg < n_rg; rg += rpb) {
            const int first_row = (rg * WV + wv) * 2;
            if (first_row >= active_rows) continue;
            const bool compressed = ExactDown && (first_row < LR);
            if constexpr (ExactDown) {
                if (compressed) {
                    const auto* sc = reinterpret_cast<const uint16_t*>(exact_down + (size_t) LR * D);
                    uint2 code[2][HQ];
                    float scale[2][HQ];
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        const int row = first_row + r;
#pragma unroll
                        for (int q = 0; q < HQ; ++q) {
                            const size_t off = hc_exact_q8::down_offset(row, slice, q, lane);
                            code[r][q] = ntload2(reinterpret_cast<const uint2*>(exact_down + off));
                            const uint32_t own = (lane & 3) == 0 ? __ldg(sc + off / 32) : 0u;
                            const uint16_t bits = uint16_t(__builtin_amdgcn_update_dpp(0, own, 0x00, 0xf, 0xf, true));
                            scale[r][q] = __half2float(__ushort_as_half(bits));
                        }
                    }
#pragma unroll 1
                    for (int k0 = 0; k0 < T; k0 += 2) {
                        const bool two = k0 + 1 < T;
                        float acc0[2] = {0.f, 0.f}, acc1[2] = {0.f, 0.f};
#pragma unroll
                        for (int q = 0; q < HQ; ++q) {
                            const int j = (lane + 32 * q) * 8;
                            const float4 a0 = *reinterpret_cast<const float4*>(&smem.down.xs[k0][j]);
                            const float4 a1 = *reinterpret_cast<const float4*>(&smem.down.xs[k0][j + 4]);
                            float4 b0 = make_float4(0.f, 0.f, 0.f, 0.f), b1 = b0;
                            if (two) {
                                b0 = *reinterpret_cast<const float4*>(&smem.down.xs[k0 + 1][j]);
                                b1 = *reinterpret_cast<const float4*>(&smem.down.xs[k0 + 1][j + 4]);
                            }
#pragma unroll
                            for (int r = 0; r < 2; ++r) {
                                dot8_exact_q8_pair(code[r][q], scale[r][q], a0, a1, b0, b1, acc0[r], acc1[r], two);
                            }
                        }
#pragma unroll
                        for (int r = 0; r < 2; ++r) {
                            const int row = first_row + r;
                            const float v0 = wsum(acc0[r]);
                            if (lane == 0) m.part[((size_t) k0 * 2 * HC + slice) * PR + row] = v0;
                            if (two) {
                                const float v1 = wsum(acc1[r]);
                                if (lane == 1) m.part[((size_t) (k0 + 1) * 2 * HC + slice) * PR + row] = v1;
                            }
                        }
                    }
                    continue;
                }
            }
            uint4 wv4[2][HQ];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int row = first_row + r;
                const uint16_t* wbase = row < LR ? m.a[0].w_down + (size_t) row * D
                                                  : m.a[0].w_inject + (size_t) (row - LR) * D;
                const uint4* w4 = reinterpret_cast<const uint4*>(wbase + e0);
#pragma unroll
                for (int q = 0; q < HQ; ++q) wv4[r][q] = ntload(w4 + lane + 32 * q);
            }
#pragma unroll 1
            for (int k0 = 0; k0 < T; k0 += 2) {
                const bool two = k0 + 1 < T;
                float acc0[2] = {0.f, 0.f}, acc1[2] = {0.f, 0.f};
#pragma unroll
                for (int q = 0; q < HQ; ++q) {
                    const int j = (lane + 32 * q) * 8;
                    const float4 a0 = *reinterpret_cast<const float4*>(&smem.down.xs[k0][j]);
                    const float4 a1 = *reinterpret_cast<const float4*>(&smem.down.xs[k0][j + 4]);
                    float4 b0 = make_float4(0.f, 0.f, 0.f, 0.f), b1 = b0;
                    if (two) {
                        b0 = *reinterpret_cast<const float4*>(&smem.down.xs[k0 + 1][j]);
                        b1 = *reinterpret_cast<const float4*>(&smem.down.xs[k0 + 1][j + 4]);
                    }
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        acc0[r] = dot8(wv4[r][q], a0, a1, acc0[r]);
                        if (two) acc1[r] = dot8(wv4[r][q], b0, b1, acc1[r]);
                    }
                }
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const int row = first_row + r;
                    const float v0 = wsum(acc0[r]);
                    if (lane == 0) m.part[((size_t) k0 * 2 * HC + slice) * PR + row] = v0;
                    if (two) {
                        const float v1 = wsum(acc1[r]);
                        if (lane == 1) m.part[((size_t) (k0 + 1) * 2 * HC + slice) * PR + row] = v1;
                    }
                }
            }
        }
    }

    if (!grid_barrier_bounded(m.bar, (unsigned)n_blocks, t0)) {
        // After Phase 1 has committed, a timeout cannot be retried as a
        // normal fallback. Do not let a partial compact replay look valid.
        if constexpr (ExactUp && !ExactDown) __builtin_trap();
        return;
    }

    // Phase 2: Up (load rs/gw/lo ONCE per block, then sweep ub = blockIdx.x, blockIdx.x + n_blocks, ...)
    {
        if (t < T * HC) {
            const int k = t / HC, cs = t - k * HC;
            const float s = m.ss[k * 2 * HC + 2 * cs] + m.ss[k * 2 * HC + 2 * cs + 1];
            const float denom = fmaxf(s / (float) N + m.a[k].eps, kGrSubnormalFloor);
            smem.up.rs[k][cs] = isfinite(denom) ? rsqrtf(denom) : 0.0f;
            if (blockIdx.x == 0) m.a[k].rs[cs] = smem.up.rs[k][cs];
            smem.up.gw[k][cs] = m.a[k].apply ? 2.0f * sigm(m.a[k].inj_prev[cs] / (float) HC) : 0.0f;
        }
        STRATA_HIP_LDS_BARRIER();
        for (int idx = t; idx < T * PR; idx += TH) {
            const int k = idx / PR, j = idx - k * PR;
            if (j >= LR && (blockIdx.x != 0 || !m.a[0].w_inject)) continue;
            const float* p = m.part + (size_t) k * 2 * HC * PR + j;
            float s = 0.0f;
#pragma unroll
            for (int cc = 0; cc < HC; ++cc) s = fmaf(smem.up.rs[k][cc], p[(2 * cc) * PR] + p[(2 * cc + 1) * PR], s);
            if (j < LR) {
                const float x = s / (float) HC;
                smem.up.lo[k][j] = x / (1.0f + __expf(-x));
                if (blockIdx.x == 0) m.a[k].lo[j] = smem.up.lo[k][j];
            } else if (blockIdx.x == 0 && m.a[0].w_inject != nullptr) {
                m.a[k].inject_out[j - LR] = s;
            }
        }
        STRATA_HIP_LDS_BARRIER();

        const int rr = t >> 2, q = t & 3;
        const int c = rr / UC, dd = rr - c * UC;

        for (int ub = (int)blockIdx.x; ub < UB; ub += n_blocks) {
            const int d = ub * UC + dd;
            const int i = hc_up_pair::row(t, ub, UC, N);
            float acc[T];
            if constexpr (ExactUp) {
                const auto* codes = reinterpret_cast<const uint2*>(exact_up + (size_t) i * LR);
                const auto* scales = reinterpret_cast<const uint32_t*>(exact_up + (size_t) D * LR);
                const uint32_t slane = __ldg(scales + (size_t) i * 4 + q);
                uint32_t pairs[4];
                pairs[0] = __builtin_amdgcn_update_dpp(0, int(slane), 0x00, 0xf, 0xf, true);
                pairs[1] = __builtin_amdgcn_update_dpp(0, int(slane), 0x55, 0xf, 0xf, true);
                pairs[2] = __builtin_amdgcn_update_dpp(0, int(slane), 0xaa, 0xf, 0xf, true);
                pairs[3] = __builtin_amdgcn_update_dpp(0, int(slane), 0xff, 0xf, 0xf, true);
#pragma unroll
                for (int k = 0; k < T; ++k) acc[k] = 0.0f;
                // Stream 1 uint2 (8 int8 weights) per u step: keeps live weight VGPRs low
                // and decodes each 8-weight Q8_0 block ONCE across all T tokens (Delta-KLD = 0).
                // When UpPrefetch=true (STRATA_GR_EXACT_UP_PREFETCH=1, Lean 4 Theorem 49), double-buffer
                // wu_cur/wu_nxt to hide GDDR6 ntload2 latency (+2 VGPR, 0 spills, Delta-KLD = 0).
                uint2 wu_cur{};
                if constexpr (UpPrefetch) wu_cur = ntload2(codes + q);
#pragma unroll 1
                for (int u = 0; u < UP_K; ++u) {
                    uint2 wu, wu_nxt{};
                    if constexpr (UpPrefetch) {
                        wu = wu_cur;
                        if (u + 1 < UP_K) wu_nxt = ntload2(codes + q + 4 * (u + 1));
                    } else {
                        wu = ntload2(codes + q + 4 * u);
                    }
                    const uint16_t h16 = uint16_t(pairs[u >> 1] >> ((u & 1) * 16));
                    const float sc = __half2float(__ushort_as_half(h16));
                    const int j = (q + 4 * u) * 8;
                    if constexpr (T == 1) {
                        const float4 x0 = *reinterpret_cast<const float4*>(&smem.up.lo[0][j]);
                        const float4 x1 = *reinterpret_cast<const float4*>(&smem.up.lo[0][j + 4]);
                        acc[0] = dot8_exact_q8(wu, sc, x0, x1, acc[0]);
                    } else {
                        const auto bf = [=](uint32_t word, int b) {
                            return __uint_as_float(hc_up_exact_q8::operand_bits(sc, word, b));
                        };
                        const float f0 = bf(wu.x, 0), f1 = bf(wu.x, 1), f2 = bf(wu.x, 2), f3 = bf(wu.x, 3);
                        const float f4 = bf(wu.y, 0), f5 = bf(wu.y, 1), f6 = bf(wu.y, 2), f7 = bf(wu.y, 3);
#pragma unroll
                        for (int k = 0; k < T; ++k) {
                            const float4 x0 = *reinterpret_cast<const float4*>(&smem.up.lo[k][j]);
                            const float4 x1 = *reinterpret_cast<const float4*>(&smem.up.lo[k][j + 4]);
                            float a = acc[k];
                            a = fmaf(f0, x0.x, a); a = fmaf(f1, x0.y, a);
                            a = fmaf(f2, x0.z, a); a = fmaf(f3, x0.w, a);
                            a = fmaf(f4, x1.x, a); a = fmaf(f5, x1.y, a);
                            a = fmaf(f6, x1.z, a); a = fmaf(f7, x1.w, a);
                            acc[k] = a;
                        }
                    }
                    if constexpr (UpPrefetch) {
                        if (u + 1 < UP_K) wu_cur = wu_nxt;
                    }
                }
#pragma unroll
                for (int k = 0; k < T; ++k) acc[k] = wsum4_xor(acc[k]);
            } else {
                uint4 w[UP_K];
                const uint4* w4 = reinterpret_cast<const uint4*>(m.a[0].w_up + (size_t) i * LR);
#pragma unroll
                for (int u = 0; u < UP_K; ++u) w[u] = ntload(w4 + q + 4 * u);
#pragma unroll
                for (int k = 0; k < T; ++k) {
                    float a = 0.0f;
#pragma unroll
                    for (int u = 0; u < UP_K; ++u) {
                        const int j = (q + 4 * u) * 8;
                        a = dot8_view<F16>(w[u], *reinterpret_cast<const float4*>(&smem.up.lo[k][j]),
                                           *reinterpret_cast<const float4*>(&smem.up.lo[k][j + 4]), a);
                    }
                    acc[k] = wsum4_xor(a);
                }
            }
            if (q == 0) {
                const float wn = __ldg(m.a[0].w_norm + i);
#pragma unroll
                for (int k = 0; k < T; ++k) {
                    const FusedGrArgs& a = m.a[k];
                    float r = __ldg(a.R + i);
                    if (a.apply) {
                        r = fmaf(a.bo_prev[d], smem.up.gw[k][c], r);
                        a.R_out[i] = r;
                    }
                    smem.up.g[k][c][dd] = r * wn * smem.up.rs[k][c] * sigm(acc[k]);
                }
            }
            STRATA_HIP_LDS_BARRIER();
            if (t < T * UC) {
                const int k = t / UC, col = t - k * UC;
                float s = 0.0f;
#pragma unroll
                for (int cc = 0; cc < HC; ++cc) s += smem.up.g[k][cc][col];
                m.a[k].mixed[ub * UC + col] = s / (float) HC;
            }
            if (m.a[0].q8_mixed && m.a[0].q8_cnt) q8_tail<T, UC, TH>(m, ub * UC);
            if (ub + n_blocks < UB) STRATA_HIP_LDS_BARRIER();
        }
    }
}

// Streaming double-buffered BF16 down projection: holds only 2xRW uint4 weight registers (vs RW*HQ)
// so gfx1101 achieves up to 4 blocks/CU (240 blocks concurrent -> eliminates the 120+16 tail wave on 60 CUs).
// Bit-exact with rdna_gr_down (identical dot8 + wsum order).
template <int T>
constexpr int kDownStreamMinBlocks =
    ((size_t) T * H * sizeof(float) + (size_t) WV * T * sizeof(float)) * 4u <= kGfx1101MaxLdsBytes
        ? 4
        : (((size_t) T * H * sizeof(float) + (size_t) WV * T * sizeof(float)) * 2u <= kGfx1101MaxLdsBytes ? 2 : 1);

template <int T, int RW, bool Pair = false>
__global__ void STRATA_GR_LAUNCH_BOUNDS((Pair ? hc_down_pair::kPairThreads : TH), (Pair ? 2 : kDownStreamMinBlocks<T>)) rdna_gr_down_stream(RdnaGr m) {
    __shared__ alignas(16) float xs[T][H];
    __shared__ alignas(16) float sq[WV][T];
    static_assert(sizeof(xs) + sizeof(sq) <= kGfx1101MaxLdsBytes,
                  "rdna_gr_down_stream LDS exceeds gfx1101 64 KB/CU");
    const int t = threadIdx.x, lane = t & 31, wv = t >> 5;
    const int rg = blockIdx.x, slice = blockIdx.y, c = slice >> 1, h = slice & 1;
    const uint4* w4_ptr[RW];
    uint4 wcur[RW];
    bool act[RW];
#pragma unroll
    for (int r = 0; r < RW; ++r) {
        const int row = (Pair ? hc_down_pair::first_row(rg, wv, RW, hc_down_pair::wave_count(true))
                                   : (rg * WV + wv) * RW) + r;
        act[r] = row < LR || (row < PR && m.a[0].w_inject != nullptr);
        w4_ptr[r] = nullptr;
        if (act[r]) {
            const uint16_t* wbase = row < LR ? m.a[0].w_down + (size_t) row * D : m.a[0].w_inject + (size_t) (row - LR) * D;
            w4_ptr[r] = reinterpret_cast<const uint4*>(wbase + c * N + h * H) + lane;
            wcur[r] = ntload(w4_ptr[r]);
        }
    }
    stage_down_xs<T, Pair>(m, xs, sq, rg, slice);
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
            for (int r = 0; r < RW; ++r) {
                if (act[r]) wcur[r] = wnxt[r];  // inactive injection rows did not load wnxt
            }
        }
    }
#pragma unroll
    for (int k = 0; k < T; ++k) {
#pragma unroll
        for (int r = 0; r < RW; ++r) {
            const int row = (Pair ? hc_down_pair::first_row(rg, wv, RW, hc_down_pair::wave_count(true))
                                   : (rg * WV + wv) * RW) + r;
            const float v = wsum(acc[k][r]);
            if (act[r] && lane == 0) m.part[((size_t) k * 2 * HC + slice) * PR + row] = v;
        }
    }
}

// Streaming double-buffered BF16 up projection: drops live weight VGPRs from 4*UP_K (32-40) to 8,
// allowing up to 4-6 blocks/CU (bounded by 64 KiB/CU LDS). Loads w_norm and R only on q==0 (4x fewer loads, T+1 fewer live VGPRs). Bit-exact.
template <int T, int UC_CUR, int TH_CUR, bool F16 = false>
__device__ __forceinline__ void up_stream_body(const RdnaGr& m) {
    __shared__ alignas(16) float lo[T][LR];
    __shared__ alignas(16) float rs[T][HC];
    __shared__ alignas(16) float gw[T][HC];
    constexpr int kUcCurStride = UC_CUR + 1;
    __shared__ alignas(16) float g[T][HC][kUcCurStride];
    static_assert(sizeof(lo) + sizeof(rs) + sizeof(gw) + sizeof(g) <= kGfx1101MaxLdsBytes,
                  "rdna_gr_up_stream LDS exceeds gfx1101 64 KB/CU");
    const int bx = blockIdx.x;
    const int t = threadIdx.x;
    const int rr = t >> 2, q = t & 3;
    const int c = rr / UC_CUR, dd = rr - c * UC_CUR, d = bx * UC_CUR + dd, i = c * N + d;
    const uint4* w4 = reinterpret_cast<const uint4*>(m.a[0].w_up + (size_t) i * LR) + q;
    uint4 wcur = ntload(w4);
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
        // Only CTA zero publishes injection; the final mixer has no such
        // partials at all. Do not load an unwritten scratch tail.
        if (j >= LR && (bx != 0 || !m.a[0].w_inject)) continue;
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
            acc[k] = dot8_view<F16>(wcur, *reinterpret_cast<const float4*>(&lo[k][j]),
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
    if (m.a[0].q8_mixed && m.a[0].q8_cnt) q8_tail<T, UC_CUR, TH_CUR>(m, bx * UC_CUR);
}

template <int T>
constexpr int kUpStreamMinBlocks =
    ((size_t) T * (LR + HC + HC * (UC + 1)) * sizeof(float)) * 4u <= kGfx1101MaxLdsBytes ? 4
    : (((size_t) T * (LR + HC + HC * (UC + 1)) * sizeof(float)) * 2u <= kGfx1101MaxLdsBytes ? 2 : 1);

template <int T, bool F16 = false>
__global__ void STRATA_GR_LAUNCH_BOUNDS(TH, kUpStreamMinBlocks<T>) rdna_gr_up_stream(RdnaGr m) {
    up_stream_body<T, UC, TH, F16>(m);
}

// Fine-grained UC=8, TH=128 (4 waves/block) streaming BF16 up projection:
// UB_FINE = N / 8 (256 blocks on q4_lite, 320 on flash_next) improves 60-CU load balance (1.25x vs 1.5x).
template <int T>
constexpr int kUpFineMinBlocks =
    ((size_t) T * (LR + HC + HC * (UC_FINE + 1)) * sizeof(float)) * 6u <= kGfx1101MaxLdsBytes ? 6
    : (((size_t) T * (LR + HC + HC * (UC_FINE + 1)) * sizeof(float)) * 5u <= kGfx1101MaxLdsBytes ? 5
    : (((size_t) T * (LR + HC + HC * (UC_FINE + 1)) * sizeof(float)) * 4u <= kGfx1101MaxLdsBytes ? 4
    : (((size_t) T * (LR + HC + HC * (UC_FINE + 1)) * sizeof(float)) * 2u <= kGfx1101MaxLdsBytes ? 2 : 1)));

template <int T, bool F16 = false>
__global__ void STRATA_GR_LAUNCH_BOUNDS(TH_FINE, kUpFineMinBlocks<T>) rdna_gr_up_fine(RdnaGr m) {
    up_stream_body<T, UC_FINE, TH_FINE, F16>(m);
}

inline int rdna_gr_parse_int(const char* v, int fallback) {
    if (v == nullptr || v[0] == '\0') return fallback;
    errno = 0;
    char* end = nullptr;
    const long parsed = std::strtol(v, &end, 10);
    if (end == v || *end != '\0' || errno == ERANGE || parsed < INT_MIN || parsed > INT_MAX) {
        return fallback;
    }
    return static_cast<int>(parsed);
}

inline bool rdna_gr_parse_bool(const char* v, bool default_val) {
    if (v == nullptr || v[0] == '\0') return default_val;
    auto eq_ci = [](const char* a, const char* b) {
        while (*a != '\0' && *b != '\0') {
            char ca = *a++;
            char cb = *b++;
            if (ca >= 'A' && ca <= 'Z') ca = static_cast<char>(ca - 'A' + 'a');
            if (ca != cb) return false;
        }
        return *a == '\0' && *b == '\0';
    };
    if (eq_ci(v, "0") || eq_ci(v, "false") || eq_ci(v, "off") || eq_ci(v, "no")) return false;
    if (eq_ci(v, "1") || eq_ci(v, "true") || eq_ci(v, "on") || eq_ci(v, "yes")) return true;
    return rdna_gr_parse_int(v, default_val ? 1 : 0) != 0;
}

inline bool rdna_gr_env_bool(const char* name, bool default_val) {
    if (name == nullptr) return default_val;
    return rdna_gr_parse_bool(std::getenv(name), default_val);
}

inline int gr_down_rw_requested() {
    const int rw = []() {
        const int v = rdna_gr_parse_int(std::getenv("STRATA_RDNA_GR_DOWN_RW"), 2);
        return (v == 1 || v == 2) ? v : 2;
    }();
    return rw;
}

bool rdna_gr_is_gfx1101(int dev) {
    if (dev < 0 || dev >= 64) return false;
    static std::atomic<uint8_t> support[64]{};
    uint8_t result = support[dev].load(std::memory_order_relaxed);
    if (!result) {
        cudaDeviceProp p{};
        if (cudaGetDeviceProperties(&p, dev) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        result = gfx_arch_is(p.gcnArchName, "gfx1101") && p.warpSize == 32 ? 2 : 1;
        support[dev].store(result, std::memory_order_relaxed);
    }
    return result == 2;
}

// Sample the same flags for admission and dispatch. In particular never
// re-select an alternate Up after launching Down without a canonical view.
template <int T>
hc_up_exact_q8::Reader gr_reader() {
    constexpr bool swift = N == 2048 && HC == 4 && LR == 256;
    static const bool s_stream = rdna_gr_env_bool("STRATA_RDNA_GR_STREAM", false);
    static const bool s_fine_up = rdna_gr_env_bool("STRATA_RDNA_GR_FINE_UP", false);
    static const bool s_up_pair = rdna_gr_env_bool("STRATA_RDNA_GR_UP_PAIR", false);
    static const bool s_down_pair = rdna_gr_env_bool("STRATA_RDNA_GR_DOWN_PAIR", false);
    return {s_stream, s_fine_up, swift && T <= 3 && s_up_pair, swift && T == 1 && s_down_pair};
}

// Separate cache: the canonical and dual-mirror kernels have different
// register footprints. Resource-query failure is a split exact read, never
// permission to use a guessed grid or a null canonical matrix.
template <int T, bool F16 = false, bool ExactDown = false, bool ExactUp = false, bool UpPrefetch = false>
int fused_gr_safe_blocks(int dev) {
    if (dev < 0 || dev >= 64) return -1;
    static std::atomic<int> cached[64]{};
    int blocks = cached[dev].load(std::memory_order_relaxed);
    if (blocks) return blocks;
#if defined(_WIN32)
    cached[dev].store(-1, std::memory_order_relaxed);
    return -1;
#else
    int units = 0, active = 0;
    hipFuncAttributes attr{};
    const auto kernel = rdna_gr_bf16_fused<T, F16, ExactDown, ExactUp, UpPrefetch>;
    if (cudaDeviceGetAttribute(&units, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
        hipOccupancyMaxActiveBlocksPerMultiprocessor(&active, kernel, TH, 0) == hipSuccess &&
        hipFuncGetAttributes(&attr, reinterpret_cast<const void*>(kernel)) == hipSuccess) {
        if (rdna_gr_is_gfx1101(dev) && rdna_gr_env_bool("STRATA_GR_128_BLOCKS", true) &&
            units > 6 && active >= 2 && attr.localSizeBytes == 0 && attr.sharedSizeBytes > 0 && attr.sharedSizeBytes <= 65536) {
            // gfx1101 (30 WGPs = 60 CUs, 64 KiB LDS/CU = 128 KiB LDS/WGP): reserve 6 WGPs (24 active WGPs)
            // for concurrent side-stream kernels. 72 = 9*8 blocks is the exact 2-wave sweet spot for both
            // Phase 1 (n_rg=17 -> 9+8) and Phase 2 (UB=128 -> 72+56) with minimal stage_down_xs overhead.
            const int cus_per_unit = (units <= 30) ? 2 : 1;
            const int by_lds = cus_per_unit * int(65536 / ((attr.sharedSizeBytes + 511u) & ~size_t(511)));
            const int cap = (std::min(30, units) - 6) * std::min(active, by_lds);
            blocks = std::min(72, cap) / 8 * 8;
        } else {
            blocks = hc_up_exact_q8::compact_blocks(units, active, attr.sharedSizeBytes);
        }
        if (blocks > 0) {
            if (const char* ov = std::getenv("STRATA_GR_FUSED_BLOCKS"); ov != nullptr && ov[0] != '\0') {
                const int v = (rdna_gr_parse_int(ov, 0) / 8) * 8;
                if (v >= 8 && v <= blocks) blocks = v;
            }
            if constexpr (ExactDown && ExactUp) {
                std::fprintf(stderr, "strata rdna_gr_exact_q8_fused<T=%d>: enabled (%d co-resident blocks, regs=%d lds=%zu)\n",
                             T, blocks, attr.numRegs, attr.sharedSizeBytes);
            } else if constexpr (ExactUp) {
                std::fprintf(stderr, "strata rdna_gr_compact_q8_fused<T=%d,pf=%d>: enabled (%d co-resident blocks, active=%d regs=%d lds=%zu)\n",
                             T, int(UpPrefetch), blocks, active, attr.numRegs, attr.sharedSizeBytes);
            } else if constexpr (!ExactDown && !ExactUp) {
                std::fprintf(stderr, "strata rdna_gr_bf16_fused<T=%d>: enabled (%d co-resident blocks, active=%d regs=%d lds=%zu local=%zu)\n",
                             T, blocks, active, attr.numRegs, attr.sharedSizeBytes, attr.localSizeBytes);
            }
        }
    } else {
        (void) hipGetLastError();
    }
    if (blocks <= 0) blocks = -1;
    cached[dev].store(blocks, std::memory_order_relaxed);
    return blocks;
#endif
}

template <int T, bool UpPrefetch = false>
int compact_gr_blocks(int dev) {
    return fused_gr_safe_blocks<T, false, false, true, UpPrefetch>(dev);
}

template <int T>
void launch_gr(const RdnaGr& m, cudaStream_t st, unsigned long long* sb, int si, int dev,
               const uint8_t* exact_up = nullptr, bool* fold_once = nullptr, HcInputStage* input = nullptr,
               const uint8_t* exact_down = nullptr) {
    const bool scaled = m.a[0].s_down != nullptr && m.a[0].s_up != nullptr;
    const bool is_gfx1101 = rdna_gr_is_gfx1101(dev);
    const auto reader = scaled ? hc_up_exact_q8::Reader{} : gr_reader<T>();
    const bool compact = !m.a[0].w_up;
    const bool use_exact = (T == 1 || compact) && exact_up && !scaled &&
        reader.accepts(is_gfx1101, N, HC, LR, compact);
    if (compact && !use_exact) {
        std::fprintf(stderr, "rdna_gr: compact HC Up has no fallback for this reader\n");
        std::exit(1);
    }
    if (sb) gpu_stamp(sb, si, st);
    if (scaled) {
        constexpr int kFusedBlocks = (LR / (2 * WV) + 1) * 2 * HC;  // 168 blocks
        if (m.bar != nullptr && sb == nullptr && dev >= 0 && dev < 64 && rdna_gr_env_bool("STRATA_GR_FUSED", false)) {
            int8_t can_fuse = g_gr_can_fuse[dev].load(std::memory_order_relaxed);
            if (can_fuse == 0) {
                int cus = 0, per = 0;
                if (cudaDeviceGetAttribute(&cus, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
                    hipOccupancyMaxActiveBlocksPerMultiprocessor(&per, rdna_gr_fused<8>, TH, 0) != hipSuccess) {
                    (void) hipGetLastError();
                }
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
        rdna_gr_up<T, true><<<UB, TH, 0, st>>>(m);
        return;
    }
    const bool stream_opt = reader.stream;
    const bool fine_up = reader.fine;
    const int rw = gr_down_rw_requested();
    const int rows = m.a[0].w_inject ? PR : LR;
#if defined(__HIP_PLATFORM_AMD__) && defined(__gfx1101__)
    const bool w7_gr_hc_ok = is_gfx1101 &&
        strata::kernels::swift_w7_kq_gr_bridge::w7_gr_hc_bridge_eligible(N, HC, LR, T);
    const uint32_t w8_11_mask = strata::swift_bridge::w8_to_w11_active_mask();
    const bool w11_deferred_hc =
        (w8_11_mask & (1u << strata::swift_bridge::kW11DeferredMoeHcQsa)) != 0u;
    (void) w7_gr_hc_ok;
    (void) w11_deferred_hc;
#endif
    if constexpr (T <= 6 && N == 2048 && LR == 256 && HC == 4) {
        if (m.bar != nullptr && sb == nullptr && dev >= 0 && dev < 64 && rw == 2) {
            const bool bf16_fused_env = rdna_gr_env_bool("STRATA_GR_BF16_FUSED", is_gfx1101);
            if constexpr (T >= 1) {
                if (bf16_fused_env && compact && use_exact && !exact_down && !fold_once) {
                    const bool up_pf = rdna_gr_env_bool("STRATA_GR_EXACT_UP_PREFETCH", is_gfx1101);
                    auto launch_compact = [&]<bool PF>() -> bool {
                        const int nb = compact_gr_blocks<T, PF>(dev);
                        if (nb <= 0) return false;
                        rdna_gr_bf16_fused<T, false, false, true, PF><<<unsigned(nb), TH, 0, st>>>(m, nullptr, exact_up);
                        if (m.a[0].q8_mixed && !m.a[0].q8_cnt)
                            rdna_gr_pack_rows<<<dim3(N / TH, T), TH, 0, st>>>(m);
                        strata::dispatch::kernel(strata::dispatch::kHc, 54, 1, LR, D, T);
                        static std::atomic_flag noted = ATOMIC_FLAG_INIT;
                        if (!noted.test_and_set(std::memory_order_relaxed))
                            std::fprintf(stderr, "strata HC MTP compact Q8: recorded fused T=%d blocks=%d (pf=%d)\n", T, nb, int(PF));
                        return true;
                    };
                    if (up_pf ? launch_compact.template operator()<true>() : launch_compact.template operator()<false>())
                        return;
                }
            }
            const bool use_eq8_fused = bf16_fused_env && exact_down != nullptr && exact_up != nullptr &&
                                       !m.a[0].up_fp16 && rdna_gr_env_bool("STRATA_HC_EXACT_Q8_FUSED", false);
            if (bf16_fused_env && (!use_exact || use_eq8_fused) && !stream_opt && !fine_up && !(input && fold_once)) {
            if (use_eq8_fused) {
                const int nb = fused_gr_safe_blocks<T, false, true, true>(dev);
                if (nb > 0) {
                    rdna_gr_bf16_fused<T, false, true, true><<<(unsigned)nb, TH, 0, st>>>(m, exact_down, exact_up);
                    if (m.a[0].q8_mixed != nullptr && m.a[0].q8_cnt == nullptr)
                        rdna_gr_pack_rows<<<dim3(N / TH, T), TH, 0, st>>>(m);
                    return;
                }
            }
            if (!use_exact && !compact) {
                const int nb = m.a[0].up_fp16 ? fused_gr_safe_blocks<T, true, false, false>(dev)
                                              : fused_gr_safe_blocks<T, false, false, false>(dev);
                if (nb > 0) {
                    if (m.a[0].up_fp16) rdna_gr_bf16_fused<T, true><<<(unsigned)nb, TH, 0, st>>>(m);
                    else rdna_gr_bf16_fused<T, false><<<(unsigned)nb, TH, 0, st>>>(m);
                    if (m.a[0].q8_mixed != nullptr && m.a[0].q8_cnt == nullptr)
                        rdna_gr_pack_rows<<<dim3(N / TH, T), TH, 0, st>>>(m);
                    return;
                }
            }
            }
        }
    }
    if constexpr (T <= 3 && N == 2048 && LR == 256 && HC == 4) {
        if (input && fold_once && !use_exact &&
            hc_fold_once::permitted(reader, is_gfx1101, m.a[0].up_fp16, scaled, N, HC, LR) &&
            hc_fold_once::input_valid(*input, T, rw, m.a, m.part)) {
            // Check every producer before enqueuing a consumer. The caller
            // checks the error slot, so do not clear it or retry after R'.
            rdna_gr_input_once<H><<<dim3(2 * HC, T), TH, 0, st>>>(m, input->data);
            if (hipPeekAtLastError() != hipSuccess) return;
            // Only this local launch packet changes. Down and Up now see
            // R' * w_norm; do not evaluate the injection gate a second time.
            auto prepared = m;
            for (int k = 0; k < T; ++k) {
                prepared.a[k].R = input->data + (size_t) k * D;
                prepared.a[k].apply = false;
            }
            bool down_pair = false;
            if constexpr (T == 1) {
                if (input->requested & HcInputStage::kDownPair) {
                    const dim3 grid(hc_down_pair::group_count(PR, 2, hc_down_pair::wave_count(true)), 2 * HC);
                    rdna_gr_down_staged_pair<T><<<grid, hc_down_pair::kPairThreads, 0, st>>>(prepared);
                    down_pair = true;
                }
            }
            bool used_exact_down = false;
            if constexpr (T == 1) {
                // The paired contrast uses its independent canonical reader.
                if (!down_pair && input->exact_down && !(reinterpret_cast<uintptr_t>(input->exact_down) & 15u)) {
                    rdna_gr_down_staged_exact<T><<<dim3((PR + 2 * WV - 1) / (2 * WV), 2 * HC), TH, 0, st>>>(
                        prepared, input->exact_down);
                    used_exact_down = true;
                }
            }
            if (!down_pair && !used_exact_down)
                rdna_gr_down_staged<T><<<dim3((PR + 2 * WV - 1) / (2 * WV), 2 * HC), TH, 0, st>>>(prepared);
            if (hipPeekAtLastError() != hipSuccess) return;
            if (sb) gpu_stamp(sb, si + 1, st);
            rdna_gr_fold_once<T><<<T, TH, 0, st>>>(prepared);
            if (hipPeekAtLastError() != hipSuccess) return;
            const bool local_q8 = (input->requested & HcInputStage::kLocalQ8) && m.a[0].q8_mixed;
            if (local_q8)
                rdna_gr_up_staged_q8<T><<<N / hc_up_pair::kColumns, hc_up_pair::kThreads, 0, st>>>(prepared);
            else
                rdna_gr_up_staged<T><<<UB, TH, 0, st>>>(prepared);
            if (hipPeekAtLastError() != hipSuccess) return;
            if (hc_up_pair::separate_pack(m.a[0].q8_mixed != nullptr, m.a[0].q8_cnt != nullptr, local_q8)) {
                rdna_gr_pack_rows<<<dim3(N / TH, T), TH, 0, st>>>(m);
                if (hipPeekAtLastError() != hipSuccess) return;
            }
            *fold_once = input->issued = true;
            if (down_pair) {
                input->applied |= HcInputStage::kDownPair;
                strata::dispatch::kernel(strata::dispatch::kHc, 51, 1, D, LR, T);
            }
            if (used_exact_down) {
                input->applied |= HcInputStage::kExactDown;
                strata::dispatch::kernel(strata::dispatch::kHc, 53, 1, D, LR, T);
            }
            if (local_q8) {
                input->applied |= HcInputStage::kLocalQ8;
                strata::dispatch::kernel(strata::dispatch::kHc, 52, 1, LR, D, T);
            }
            strata::dispatch::kernel(strata::dispatch::kHc, 49, 1, LR, D, T);
            strata::dispatch::kernel(strata::dispatch::kHc, 50, 1, D, LR, T);
            return;
        }
    }
    bool paired = false;
    if constexpr (T == 1 && N == 2048 && LR == 256 && HC == 4) {
        const bool requested = reader.down_pair;
        if (hc_down_pair::can_pair(requested, requested && is_gfx1101, T, N, HC, LR, rw)) {
            const auto grid = dim3(hc_down_pair::group_count(rows, 2, hc_down_pair::wave_count(true)), 2 * HC);
            if (stream_opt)
                rdna_gr_down_stream<T, 2, true><<<grid, hc_down_pair::kPairThreads, 0, st>>>(m);
            else
                rdna_gr_down<T, 2, true><<<grid, hc_down_pair::kPairThreads, 0, st>>>(m);
            strata::dispatch::kernel(strata::dispatch::kHc, 44, 1, D, LR, T);
            paired = true;
        }
    }
    if (!paired) {
        const auto down_grid = dim3((rows + rw * WV - 1) / (rw * WV), 2 * HC);
        if (stream_opt) {
            if (rw == 1) {
                rdna_gr_down_stream<T, 1><<<down_grid, TH, 0, st>>>(m);
            } else {
                rdna_gr_down_stream<T, 2><<<down_grid, TH, 0, st>>>(m);
            }
        } else if (rw == 1) {
            rdna_gr_down<T, 1><<<down_grid, TH, 0, st>>>(m);
        } else {
            rdna_gr_down<T, 2><<<down_grid, TH, 0, st>>>(m);
        }
    }
    if (sb) gpu_stamp(sb, si + 1, st);
    bool folded = false;
    if constexpr (T <= 3 && N == 2048 && LR == 256 && HC == 4) {
        if (fold_once && hc_fold_once::permitted(reader, is_gfx1101, m.a[0].up_fp16,
                                                m.a[0].s_down || m.a[0].s_up, N, HC, LR)) {
            // Preserve a failed enqueue for the caller's check_fgr_launch;
            // a later successful dispatch must not hide the failed producer.
            if (hipPeekAtLastError() != hipSuccess) return;
            rdna_gr_fold_once<T><<<T, TH, 0, st>>>(m);
            if (hipPeekAtLastError() != hipSuccess) return;
            if (use_exact) rdna_gr_up_folded<T, true><<<UB, TH, 0, st>>>(m, exact_up);
            if (!use_exact) rdna_gr_up_folded<T, false><<<UB, TH, 0, st>>>(m, nullptr);
            if (hipPeekAtLastError() != hipSuccess) return;
            folded = true;
            *fold_once = true;
            strata::dispatch::kernel(strata::dispatch::kHc, 49, 1, LR, D, T);
        }
    }
    bool paired_up = false;
    if constexpr (T <= 3 && N == 2048 && LR == 256 && HC == 4) {
        const bool requested = reader.up_pair;
        paired_up = hc_up_pair::eligible(requested, requested && is_gfx1101, T, N, HC, LR, stream_opt, fine_up);
    }
    const auto up = [&](auto fmt) {
        constexpr bool F16 = decltype(fmt)::value;
        if constexpr (T <= 3 && N == 2048 && LR == 256 && HC == 4) {
            if (paired_up) {
                rdna_gr_up_pair<T, F16><<<N / hc_up_pair::kColumns, hc_up_pair::kThreads, 0, st>>>(m);
                strata::dispatch::kernel(strata::dispatch::kHc, 45, 1, LR, D, T);
                static std::atomic_flag noted = ATOMIC_FLAG_INIT;
                if (!noted.test_and_set(std::memory_order_relaxed))
                    std::fprintf(stderr, "strata HC Up pair: gfx1101 2048x256 UC32 T=%d\n", T);
                return;
            }
        }
        if (fine_up) {
            rdna_gr_up_fine<T, F16><<<UB_FINE, TH_FINE, 0, st>>>(m);
        } else if (stream_opt) {
            rdna_gr_up_stream<T, F16><<<UB, TH, 0, st>>>(m);
        } else {
            rdna_gr_up<T, false, F16><<<UB, TH, 0, st>>>(m);
        }
    };
    if constexpr (N == 2048 && LR == 256 && HC == 4) {
        if (use_exact) {
            if (!folded) rdna_gr_up_exact_q8<T><<<UB, TH, 0, st>>>(m, exact_up);
            strata::dispatch::kernel(strata::dispatch::kHc, 46, 1, LR, D, T);
            static std::atomic_flag noted = ATOMIC_FLAG_INIT;
            if (!noted.test_and_set(std::memory_order_relaxed))
                std::fprintf(stderr, "strata HC Up exact Q8: gfx1101 2048x256 T=%d\n", T);
        }
    }
    if (!use_exact && !folded) {
        if (m.a[0].up_fp16) up(std::true_type{});
        else up(std::false_type{});
    }
    if (hc_up_pair::separate_pack(m.a[0].q8_mixed != nullptr, m.a[0].q8_cnt != nullptr, paired_up))
        rdna_gr_pack_rows<<<dim3(N / TH, T), TH, 0, st>>>(m);
}

}  // namespace

bool rdna_gr_enabled() {
    const bool enabled = []() {
        if (const char* v = std::getenv("STRATA_GR_RDNA"); v != nullptr && v[0] != '\0') {
            return rdna_gr_parse_bool(v, false);
        }
        return rdna_gr_env_bool("STRATA_HIP_FAST_DEC", false);
    }();
    return enabled;
}

bool rdna_gr_up_fp16_supported() {
    if (!rdna_gr_enabled()) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    return rdna_gr_is_gfx1101(dev);
}

bool rdna_gr_up_exact_q8_supported(bool compact) {
    return gr_reader<1>().accepts(rdna_gr_up_fp16_supported(), N, HC, LR, compact);
}

void rdna_gr_init() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return;
    }
    const bool is_gfx1101 = rdna_gr_is_gfx1101(dev);
    if (!rdna_gr_env_bool("STRATA_GR_FUSED", false) && !rdna_gr_env_bool("STRATA_GR_BF16_FUSED", is_gfx1101)) return;
    if (g_gr_bar[dev].load(std::memory_order_acquire) != nullptr) return;
    unsigned* bar = nullptr;
    if (cudaMalloc((void**) &bar, 64) == cudaSuccess) {
        if (cudaMemset(bar, 0, 64) == cudaSuccess && cudaStreamSynchronize(nullptr) == cudaSuccess) {
            unsigned* expected = nullptr;
            if (!g_gr_bar[dev].compare_exchange_strong(expected, bar, std::memory_order_release, std::memory_order_relaxed)) {
                cudaFree(bar);
            }
        } else {
            (void) cudaGetLastError();
            cudaFree(bar);
        }
    } else {
        (void) cudaGetLastError();
    }
}

void rdna_gr_read_multi(const FusedGrArgs* a, int n_tok, float* scratch, void* stream,
                        unsigned long long* sb, int si, const uint8_t* exact_up, bool* fold_once, HcInputStage* input,
                        const uint8_t* exact_down) {
    if (a == nullptr || scratch == nullptr || n_tok <= 0 || n_tok > kFusedGrMaxT) return;
    RdnaGr m;
    for (int t = 0; t < n_tok; ++t) m.a[t] = a[t];
    m.part = scratch;
    m.ss = scratch + (size_t) n_tok * 2 * HC * PR;
    if (a[0].up_fp16)
        strata::dispatch::kernel(strata::dispatch::kHc, 42, 1, LR, D, n_tok);
    int dev = -1;
    int current_dev = -1;
    if (cudaGetDevice(&current_dev) == cudaSuccess && current_dev >= 0 && current_dev < 64) {
        dev = current_dev;
        m.bar = g_gr_bar[dev].load(std::memory_order_acquire);
    } else {
        (void) cudaGetLastError();
    }
    m.vec4_sum = a[0].q8_mixed && rdna_gr_is_gfx1101(dev) && mmvq_env_flag("STRATA_Q81_VEC4", true);
    cudaStream_t st = (cudaStream_t) stream;
    switch (n_tok) {
        case 1: launch_gr<1>(m, st, sb, si, dev, exact_up, fold_once, input, exact_down); break;
        case 2: launch_gr<2>(m, st, sb, si, dev, exact_up, fold_once, input, exact_down); break;
        case 3: launch_gr<3>(m, st, sb, si, dev, exact_up, fold_once, input, exact_down); break;
        case 4: launch_gr<4>(m, st, sb, si, dev, exact_up, nullptr, nullptr, exact_down); break;
        case 5: launch_gr<5>(m, st, sb, si, dev, exact_up, nullptr, nullptr, exact_down); break;
        case 6: launch_gr<6>(m, st, sb, si, dev, exact_up, nullptr, nullptr, exact_down); break;
        case 7: launch_gr<7>(m, st, sb, si, dev, exact_up); break;
        default: launch_gr<8>(m, st, sb, si, dev, exact_up); break;
    }
}

#else

bool rdna_gr_enabled() { return false; }
bool rdna_gr_up_fp16_supported() { return false; }
bool rdna_gr_up_exact_q8_supported(bool) { return false; }
void rdna_gr_read_multi(const FusedGrArgs*, int, float*, void*, unsigned long long*, int, const uint8_t*, bool*, HcInputStage*, const uint8_t*) {}
void rdna_gr_init() {}

#endif

}  // namespace strata::kernels
