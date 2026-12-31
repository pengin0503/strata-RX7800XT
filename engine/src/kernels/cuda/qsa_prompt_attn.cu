// src/kernels/cuda/qsa_prompt_attn.cu - see include/strata/kernels/qsa_prompt_attn.hpp.
#include "strata/core/emulate.hpp"
#include "strata/core/sm120_series.hpp"
#include "strata/core/defaults_026.hpp"
#include "strata/core/sm75_series.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/gfx12_platform_defaults.hpp"
#include "strata/core/hip_wave32_primitives.cuh"
#include <cstdlib>
#include <cstring>
#include "strata/kernels/qsa_prompt_attn.hpp"
#include "strata/kernels/qsa_page_candidates.hpp"
#include "strata/kernels/rdna3_bf16_wmma_fa.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/gfx1101/rdna3_external_kernels_adapt.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/octave_kv_gfx1101.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <limits>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <type_traits>
#include <vector>

namespace strata::kernels {
namespace {

constexpr int HD = 256;           // head_dim
constexpr int G = strata::core::kCompiledGeometry.n_head / strata::core::kCompiledGeometry.n_head_kv;   // query heads per KV head (12 for Flash-Next); the tiles pad the rows to 16, so G <= 16
static_assert(G >= 1 && G <= 16, "qsa_prompt_attn: query heads per KV head must be 1..16 (one M16 tile)");
static_assert(HD == strata::core::kCompiledGeometry.head_dim && G == strata::core::kCompiledGeometry.n_head / strata::core::kCompiledGeometry.n_head_kv, "qsa_prompt_attn is compiled for core/geometry.hpp");
#ifndef D1_CH
#define D1_CH 32
#endif
constexpr int CH = D1_CH;         // cells per chunk
constexpr int THREADS = 128;      // 4 warps: scores by cell (8 each), p.v by dimension (64 each = one int8 scale group)
constexpr int QS = HD + 8;        // q row stride in halves (bank-conflict-free fragment loads)

// The MMA below needs sm_75 or newer (Turing runs it as two k=8 steps); cp.async needs sm_80. Builds for pre-sm_75
// cards compile the MMA to a trap; qsa_prompt_attn_batch refuses such a device at run time, so the old kernel runs
// there.  Turing compiles cp_async16 to a trap as well and takes the v1 kernel instead of launch_i8.
#if defined(__HIPCC__)          // AMD: no mma.sync / cp.async; the host keeps the old kernel (below)
#define STRATA_PA_SM80 0
#elif !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
#define STRATA_PA_SM80 1
#else
#define STRATA_PA_SM80 0
#endif

#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && \
    (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__))
#define STRATA_QSA_PA_DPP_W32 1
#else
#define STRATA_QSA_PA_DPP_W32 0
#endif

#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906) && defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "qsa_prompt_attn RDNA3 path requires Wave32");
#endif

template <int O>
__device__ __forceinline__ float qsa_pa_shfl_xor(float v) {
    return strata::core::wave32_shfl_xor_f32<O>(v);
}

__device__ __forceinline__ float qsa_pa_warp_max_desc(float v) {
    return strata::core::wave32_reduce_max_f32(v);
}

__device__ __forceinline__ float qsa_pa_sub8_max_asc(float v) {
    v = fmaxf(v, qsa_pa_shfl_xor<1>(v));
    v = fmaxf(v, qsa_pa_shfl_xor<2>(v));
    v = fmaxf(v, qsa_pa_shfl_xor<4>(v));
    return v;
}

__device__ __forceinline__ float qsa_pa_sub8_sum_asc(float v) {
    v += qsa_pa_shfl_xor<1>(v);
    v += qsa_pa_shfl_xor<2>(v);
    v += qsa_pa_shfl_xor<4>(v);
    return v;
}

__device__ __forceinline__ float qsa_pa_sub4_max_asc(float v) {
    v = fmaxf(v, qsa_pa_shfl_xor<1>(v));
    v = fmaxf(v, qsa_pa_shfl_xor<2>(v));
    return v;
}

// m16n8k16 with f16 inputs needs sm_80.  Turing (sm_75) has m16n8k8 with the SAME A/B/C register mapping, so the
// k=16 step is two k=8 steps on the fragments as they are already laid out: a[0]/a[1] are rows gid/gid+8 at k columns
// 2*tig..2*tig+1 (b[0]'s k rows), a[2]/a[3] the same rows at k columns 2*tig+8..2*tig+9 (b[1]'s k rows).  The
// products then add into the same FP32 C registers in the order hi-part-0, hi-part-1, which is the order the k16
// instruction accumulates in as well - but the sum now rounds twice, so the two paths do not agree bit for bit.
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, const uint32_t* b) {
#if !STRATA_PA_SM80 && (defined(__HIPCC__) || !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 750)
    __trap();   // AMD and pre-Turing builds: no mma.sync (the host keeps the old kernel there)
#elif !STRATA_PA_SM80
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(b[0]));
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[2]), "r"(a[3]), "r"(b[1]));
#else
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
}

// Two int8 codes (low byte first) as an exact half2: 1024 + (c + 128) built in the mantissa, minus 1152.
__device__ __forceinline__ uint32_t i8x2_to_h2(uint32_t x) {
    uint32_t y = ((x & 0xffu) | ((x & 0xff00u) << 8)) ^ 0x00800080u;
    y |= 0x64006400u;
    __half2 h = *reinterpret_cast<__half2*>(&y);
    h = __hsub2(h, __halves2half2(__float2half(1152.f), __float2half(1152.f)));
    return *reinterpret_cast<uint32_t*>(&h);
}

__device__ __forceinline__ uint32_t pack_h2(float lo_k, float hi_k) {   // element k in the low half
    __half2 h = __floats2half2_rn(lo_k, hi_k);
    return *reinterpret_cast<uint32_t*>(&h);
}

// KV_MODE 1: int8 codes + fp16 scale per 64 values. KV_MODE 0: fp16 values (scales 1).
// KV_MODE 3 (hybrid K8V4): K as mode 1, V as mode 0 - the row's q4_0 blocks are dequantized to fp16 at
// gather, so everything downstream of the load is the mode-0 V path; the caller un-rotates the output.
// KV_MODE 4 (Q4_0 K and V, `--kv q4_0`): mode 1 with a scale per 32 values - each q4_0 block's codes enter as exact
// int8 (code - 8) and its fp16 scale is applied in FP32, as mode 1's are; the caller rotates q and un-rotates the
// output (kv_q4.hpp).
template <int KV_MODE, bool PF = false>
struct alignas(16) Smem {
    using KElem = typename std::conditional<KV_MODE == 0, __half, int8_t>::type;
    using VElem = typename std::conditional<KV_MODE == 1 || KV_MODE == 4, int8_t, __half>::type;
    static constexpr int KROW = KV_MODE == 0 ? HD + 8 : HD + 16;   // elements; 16-byte aligned rows, banks spread
    static constexpr int VROW = (KV_MODE == 1 || KV_MODE == 4) ? HD + 16 : HD + 8;
    static constexpr int NG = KV_MODE == 4 ? HD / QK4_0 : 4;      // scale groups per row (q4_0: 8 of 32, else 4 of 64)
    __half qh[16][QS];
    __half ql[16][QS];
    // int8 K/V (mode 1): K is read only by the scores and V only by p.v, so they share one buffer - V is stored over K
    // after the scores (prompt_attn_kernel).  37.9 -> 29.2 KB: two blocks fit an SM's 64 KB on Turing instead of one.
    struct Rows { KElem k[CH][KROW]; VElem v[CH][VROW]; };
    struct SharedRows { union { KElem k[CH][KROW]; VElem v[CH][VROW]; }; };
    typename std::conditional<KV_MODE == 1 && PF, SharedRows, Rows>::type kv;
    float ks[CH][NG];
    float vs[CH][NG];
    float s[16][CH + 1];
    float qmax[THREADS / 32];
    float alpha[16];
    float lsum[16];
    float mrow[16];
    long long row[CH];
};

template <int KV_MODE, bool PF = false>
__global__ void __launch_bounds__(THREADS, 2) prompt_attn_kernel(const float* __restrict__ q, QsaAttnPools p,
                                                              const int32_t* __restrict__ ids,
                                                              const int32_t* __restrict__ steps, int n_kv_heads,
                                                              int page_size, float scale_log2, float* __restrict__ attn,
                                                              int cap) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    Smem<KV_MODE, PF>& S = *reinterpret_cast<Smem<KV_MODE, PF>*>(smem_raw);
    const int qi = blockIdx.x, kvh = blockIdx.y;
    const int n_head = n_kv_heads * G;
    q += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    attn += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    ids += (size_t) qi * cap;
    const int n = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;

    // q: 12 heads + 4 zero rows, scaled by a power of two that puts its largest value near 2^14 (exact, and the
    // lo halves stay out of FP16's subnormal range), then split into hi + lo halves
    float qm = 0.0f;
    for (int i = t; i < G * HD; i += THREADS) qm = fmaxf(qm, fabsf(q[i]));
    qm = qsa_pa_warp_max_desc(qm);
    if (lane == 0) S.qmax[warp] = qm;
    STRATA_HIP_LDS_BARRIER();
    qm = fmaxf(fmaxf(S.qmax[0], S.qmax[1]), fmaxf(S.qmax[2], S.qmax[3]));
    int qe = 0;
    if (qm > 0.0f) frexpf(qm, &qe);                 // qm < 2^qe
    const float qup = ldexpf(1.0f, 14 - qe), qdown = ldexpf(scale_log2, qe - 14);
    for (int i = t; i < 16 * HD; i += THREADS) {
        const int h = i / HD, d = i % HD;
        const float x = h < G ? q[(size_t) h * HD + d] * qup : 0.0f;
        const __half hi = __float2half_rn(x);
        S.qh[h][d] = hi;
        S.ql[h][d] = __float2half_rn(x - __half2float(hi));
    }
    if (t < 16) { S.mrow[t] = -INFINITY; S.lsum[t] = 0.0f; }

    float acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;

    // int8 K/V: the next chunk's rows are loaded into registers while this chunk computes (Turing has no cp.async, and
    // at 1 block per SM the gather's latency was the kernel's largest stall), then stored to shared memory exactly as
    // the gather below stores them: the same bytes in the same places, the same arithmetic after.
    constexpr bool PREFETCH = KV_MODE == 1 && PF;
    constexpr int KP = HD / 16;                               // 16-byte pieces per int8 row
    constexpr int PPT = PREFETCH ? CH * KP / THREADS : 1;     // pieces per thread
    static_assert(!PREFETCH || (CH * KP) % THREADS == 0 && CH * 4 == THREADS, "prefetch layout");
    const bool ps_pow2 = (page_size > 0) && ((page_size & (page_size - 1)) == 0);
    const int ps_shift = ps_pow2 ? (__ffs(page_size) - 1) : 0;
    const int ps_mask = page_size - 1;
    const int pf_c = t >> 2, pf_g = t & 3;
    const uint16_t* const pf_k_scale_base = (PREFETCH && p.k_scale != nullptr) ? (p.k_scale + pf_g) : nullptr;
    const uint16_t* const pf_v_scale_base = (PREFETCH && p.v_scale != nullptr) ? (p.v_scale + pf_g) : nullptr;
    uint4 pk[PPT], pv[PPT];
    float pa = 0.0f, pb = 0.0f;
    auto row_of = [&](int c0, int c) -> long long {          // as S.row below; -1 past the chunk's cells
        if (c >= min(CH, n - c0)) return -1;
        const int cell = __ldg(ids + c0 + c);
        if (cell < 0) return -1;
        const int blk = ps_pow2 ? (cell >> ps_shift) : (cell / page_size);
        const int off = ps_pow2 ? (cell & ps_mask)   : (cell % page_size);
        const long long page = (long long) __ldg(p.page_table + blk);
        return page >= 0 ? (page * n_kv_heads + kvh) * page_size + off : -1;
    };
    auto fetch = [&](int c0) {
        if constexpr (PREFETCH) {
#pragma unroll
            for (int j = 0; j < PPT; ++j) {
                const int i = t + j * THREADS, c = i / KP, pc = i % KP;
                const long long r = row_of(c0, c);
                pk[j] = r >= 0 ? __ldg(reinterpret_cast<const uint4*>(p.k_q + r * HD) + pc) : make_uint4(0, 0, 0, 0);
                pv[j] = r >= 0 ? __ldg(reinterpret_cast<const uint4*>(p.v_q + r * HD) + pc) : make_uint4(0, 0, 0, 0);
            }
            const long long r = row_of(c0, pf_c);
            pa = r >= 0 ? __half2float(__ushort_as_half(__ldg(pf_k_scale_base + r * (HD / KV_Q8_GROUP)))) : 0.0f;
            pb = r >= 0 ? __half2float(__ushort_as_half(__ldg(pf_v_scale_base + r * (HD / KV_Q8_GROUP)))) : 0.0f;
        }
    };
    if constexpr (PREFETCH) fetch(0);

    for (int c0 = 0; c0 < n; c0 += CH) {
        const int nh = min(CH, n - c0);
        if constexpr (PREFETCH) {
            STRATA_HIP_LDS_BARRIER();   // the previous chunk's p.v is done with k, v, s
#pragma unroll
            for (int j = 0; j < PPT; ++j) {
                const int i = t + j * THREADS, c = i / KP, pc = i % KP;
                *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(&S.kv.k[c][0]) + pc * 16) = pk[j];
            }
            S.ks[pf_c][pf_g] = pa;
            S.vs[pf_c][pf_g] = pb;
            STRATA_HIP_LDS_BARRIER();
        } else {
        if (t < CH) {
            long long r = -1;
            if (t < nh) {
                const int cell = __ldg(ids + c0 + t);
                if (cell >= 0) {
                    const int blk = ps_pow2 ? (cell >> ps_shift) : (cell / page_size);
                    const int off = ps_pow2 ? (cell & ps_mask)   : (cell % page_size);
                    const long long page = (long long) __ldg(p.page_table + blk);
                    if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + off;
                }
            }
            S.row[t] = r;
        }
        STRATA_HIP_LDS_BARRIER();   // rows ready; the previous chunk's p.v is done with k, v, s
        // gather the chunk's K and V rows (16-byte pieces; K8V4's V as q4_0 blocks dequantized to fp16)
        // and their scales
        if constexpr (KV_MODE == 4) {
            // q4_0 K and V: one (K or V, cell, block) per item - the block's 16 code bytes (2-byte aligned: eight
            // 16-bit loads) become 32 exact int8 codes (element j in the low nibble of byte j, j + 16 in the high
            // one), its fp16 scale goes to ks/vs
            constexpr int BLKS = HD / QK4_0;
            constexpr int BYTES = BLKS * (int) sizeof(block_q4_0);
            for (int i = t; i < 2 * CH * BLKS; i += THREADS) {
                const int kv = i / (CH * BLKS), rem = i % (CH * BLKS), c = rem / BLKS, b = rem % BLKS;
                const long long r = S.row[c];
                uint4 lo = make_uint4(0, 0, 0, 0), hi = make_uint4(0, 0, 0, 0);
                float d = 0.0f;
                if (r >= 0) {
                    const block_q4_0* blk = reinterpret_cast<const block_q4_0*>((kv == 0 ? p.k_q4 : p.v_q4) + r * BYTES) + b;
                    d = __half2float(__ushort_as_half(__ldg(&blk->d)));
                    const uint16_t* q16 = reinterpret_cast<const uint16_t*>(blk->qs);
                    uint32_t w[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        w[j] = (uint32_t) __ldg(q16 + 2 * j) | ((uint32_t) __ldg(q16 + 2 * j + 1) << 16);
                    // per byte: the low nibble minus 8 is element j, the high one minus 8 element j + 16
                    lo = make_uint4(__vsub4(w[0] & 0x0F0F0F0Fu, 0x08080808u), __vsub4(w[1] & 0x0F0F0F0Fu, 0x08080808u),
                                    __vsub4(w[2] & 0x0F0F0F0Fu, 0x08080808u), __vsub4(w[3] & 0x0F0F0F0Fu, 0x08080808u));
                    hi = make_uint4(__vsub4((w[0] >> 4) & 0x0F0F0F0Fu, 0x08080808u),
                                    __vsub4((w[1] >> 4) & 0x0F0F0F0Fu, 0x08080808u),
                                    __vsub4((w[2] >> 4) & 0x0F0F0F0Fu, 0x08080808u),
                                    __vsub4((w[3] >> 4) & 0x0F0F0F0Fu, 0x08080808u));
                }
                int8_t* dst = kv == 0 ? &S.kv.k[c][b * QK4_0] : &S.kv.v[c][b * QK4_0];
                reinterpret_cast<uint4*>(dst)[0] = lo;
                reinterpret_cast<uint4*>(dst)[1] = hi;
                (kv == 0 ? S.ks : S.vs)[c][b] = d;
            }
        } else {
            constexpr int KPIECES = HD * (int) sizeof(typename Smem<KV_MODE>::KElem) / 16;   // per K row
            for (int i = t; i < CH * KPIECES; i += THREADS) {
                const int c = i / KPIECES, pc = i % KPIECES;
                const long long r = S.row[c];
                uint4 kx = make_uint4(0, 0, 0, 0);
                if (r >= 0) {
                    if constexpr (KV_MODE == 0)
                        kx = __ldg(reinterpret_cast<const uint4*>(p.k_pool + r * HD) + pc);
                    else   // modes 1 and 3: the K side is INT8
                        kx = __ldg(reinterpret_cast<const uint4*>(p.k_q + r * HD) + pc);
                }
                *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(&S.kv.k[c][0]) + pc * 16) = kx;
            }
            if constexpr (KV_MODE == 3) {   // V: dequantize the row's q4_0 blocks straight into the fp16 V row
                constexpr int BLKS = HD / QK4_0;
                constexpr int BYTES = BLKS * (int) sizeof(block_q4_0);
                for (int i = t; i < CH * BLKS; i += THREADS) {
                    const int c = i / BLKS, b = i % BLKS;
                    const long long r = S.row[c];
#pragma unroll
                    for (int j = 0; j < QK4_0; ++j) S.kv.v[c][b * QK4_0 + j] = __half(0);
                    if (r >= 0) {
                        const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(p.v_q4 + r * BYTES) + b;
                        const float d = __half2float(__ushort_as_half(blk->d));
#pragma unroll
                        for (int j = 0; j < QK4_0 / 2; ++j) {
                            S.kv.v[c][b * QK4_0 + j] = __float2half_rn((float) ((int)(blk->qs[j] & 0x0F) - 8) * d);
                            S.kv.v[c][b * QK4_0 + j + QK4_0 / 2] =
                                __float2half_rn((float) ((int)(blk->qs[j] >> 4) - 8) * d);
                        }
                    }
                }
            } else {
                constexpr int VPIECES = HD * (int) sizeof(typename Smem<KV_MODE>::VElem) / 16;   // per V row
                for (int i = t; i < CH * VPIECES; i += THREADS) {
                    const int c = i / VPIECES, pc = i % VPIECES;
                    const long long r = S.row[c];
                    uint4 vx = make_uint4(0, 0, 0, 0);
                    if (r >= 0) {
                        if constexpr (KV_MODE == 1)
                            vx = __ldg(reinterpret_cast<const uint4*>(p.v_q + r * HD) + pc);
                        else
                            vx = __ldg(reinterpret_cast<const uint4*>(p.v_pool + r * HD) + pc);
                    }
                    *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(&S.kv.v[c][0]) + pc * 16) = vx;
                }
            }
            for (int i = t; i < CH * 4; i += THREADS) {
                const int c = i / 4, g = i % 4;
                const long long r = S.row[c];
                float a = 0.0f, b = 0.0f;
                if (r >= 0) {
                    if constexpr (KV_MODE == 1) {
                        a = __half2float(__ushort_as_half(__ldg(p.k_scale + r * (HD / KV_Q8_GROUP) + g)));
                        b = __half2float(__ushort_as_half(__ldg(p.v_scale + r * (HD / KV_Q8_GROUP) + g)));
                    } else if constexpr (KV_MODE == 3) {   // K as int8, V dequantized to fp16 (scale 1)
                        a = __half2float(__ushort_as_half(__ldg(p.k_scale + r * (HD / KV_Q8_GROUP) + g)));
                        b = 1.0f;
                    } else {
                        a = b = 1.0f;
                    }
                }
                S.ks[c][g] = a;
                S.vs[c][g] = b;
            }
        }
        STRATA_HIP_LDS_BARRIER();
        }
        // scores: warp w takes cells 8w..8w+7 (one n-tile) over all 256 dims, per scale group (64 dims; q4_0's 32)
        constexpr int NG = Smem<KV_MODE>::NG, KPG = HD / 16 / NG;   // groups per row, 16-dim MMA steps per group
#pragma unroll
        for (int nt = 0; nt < CH / 32; ++nt) {
            const int cb = (warp + 4 * nt) * 8;
            float sc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int g = 0; g < NG; ++g) {
                float tg[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int kk = 0; kk < KPG; ++kk) {
                    const int k0 = (g * KPG + kk) * 16;
                    uint32_t ah[4], al[4], b[2];
                    ah[0] = *reinterpret_cast<const uint32_t*>(&S.qh[gid][k0 + 2 * tig]);
                    ah[1] = *reinterpret_cast<const uint32_t*>(&S.qh[gid + 8][k0 + 2 * tig]);
                    ah[2] = *reinterpret_cast<const uint32_t*>(&S.qh[gid][k0 + 2 * tig + 8]);
                    ah[3] = *reinterpret_cast<const uint32_t*>(&S.qh[gid + 8][k0 + 2 * tig + 8]);
                    al[0] = *reinterpret_cast<const uint32_t*>(&S.ql[gid][k0 + 2 * tig]);
                    al[1] = *reinterpret_cast<const uint32_t*>(&S.ql[gid + 8][k0 + 2 * tig]);
                    al[2] = *reinterpret_cast<const uint32_t*>(&S.ql[gid][k0 + 2 * tig + 8]);
                    al[3] = *reinterpret_cast<const uint32_t*>(&S.ql[gid + 8][k0 + 2 * tig + 8]);
                    if constexpr (KV_MODE != 0) {   // modes 1 and 3: the K side is INT8 codes
                        b[0] = i8x2_to_h2(*reinterpret_cast<const uint16_t*>(&S.kv.k[cb + gid][k0 + 2 * tig]));
                        b[1] = i8x2_to_h2(*reinterpret_cast<const uint16_t*>(&S.kv.k[cb + gid][k0 + 2 * tig + 8]));
                    } else {
                        b[0] = *reinterpret_cast<const uint32_t*>(&S.kv.k[cb + gid][k0 + 2 * tig]);
                        b[1] = *reinterpret_cast<const uint32_t*>(&S.kv.k[cb + gid][k0 + 2 * tig + 8]);
                    }
                    mma16816(tg, ah, b);
#ifndef D1_NO_QLO
                    mma16816(tg, al, b);
#endif
                }
                const float s0 = S.ks[cb + 2 * tig][g], s1 = S.ks[cb + 2 * tig + 1][g];
                sc[0] = fmaf(tg[0], s0, sc[0]);
                sc[1] = fmaf(tg[1], s1, sc[1]);
                sc[2] = fmaf(tg[2], s0, sc[2]);
                sc[3] = fmaf(tg[3], s1, sc[3]);
            }
            const int c = cb + 2 * tig;
            S.s[gid][c] = c < nh ? sc[0] * qdown : -INFINITY;
            S.s[gid][c + 1] = c + 1 < nh ? sc[1] * qdown : -INFINITY;
            S.s[gid + 8][c] = c < nh ? sc[2] * qdown : -INFINITY;
            S.s[gid + 8][c + 1] = c + 1 < nh ? sc[3] * qdown : -INFINITY;
        }
        STRATA_HIP_LDS_BARRIER();
        if constexpr (PREFETCH) {   // the scores are done with K: V goes over it (read after the softmax's barrier)
#pragma unroll
            for (int j = 0; j < PPT; ++j) {
                const int i = t + j * THREADS, c = i / KP, pc = i % KP;
                *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(&S.kv.v[c][0]) + pc * 16) = pv[j];
            }
            if (c0 + CH < n) fetch(c0 + CH);   // the next chunk's rows, in flight while this one finishes
        }
        // online softmax: row t/8, 4 cells per thread, 8 threads per row (lanes 8r..8r+7 of a warp)
        {
            constexpr int PER = CH / 8;
            const int r = t >> 3, sub = t & 7;
            float x[PER], mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < PER; ++j) { x[j] = S.s[r][sub * PER + j]; mx = fmaxf(mx, x[j]); }
            mx = qsa_pa_sub8_max_asc(mx);
            const float m_old = S.mrow[r];
            const float m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < PER; ++j) {
                const float de = x[j] - m_new; const float e = (isfinite(x[j]) && isfinite(m_new) && de >= -126.0f) ? exp2f(fminf(de, 0.0f)) : 0.0f;
                S.s[r][sub * PER + j] = e;
                sum += e;
            }
            sum = qsa_pa_sub8_sum_asc(sum);
#if !defined(__HIPCC__)
            __syncwarp();
#endif
            if (sub == 0) {
                const float da = m_old - m_new; const float a = (isfinite(m_old) && isfinite(m_new) && da >= -126.0f) ? exp2f(fminf(da, 0.0f)) : 0.0f;
                S.alpha[r] = a;
                S.lsum[r] = fmaf(S.lsum[r], a, sum);
                S.mrow[r] = m_new;
            }
        }
        STRATA_HIP_LDS_BARRIER();
        // p.v: warp w owns dims [64w, 64w+64), which is int8 scale group w (q4_0: groups 2w and 2w+1, four n-tiles
        // each). A group's scale is folded into p relative to the chunk's largest magnitude (q4_0's scales are signed:
        // ggml's d = max / -8), times 2^14 (|p'| <= 2^14: inside FP16's range, its lo half out of the subnormals); the
        // chunk's sum is then added to the running one in FP32 with the factor taken back out
        {
            constexpr int GPW = NG / 4, JPG = 8 / GPW;   // scale groups per warp, n-tiles per group
            float vdown_g[GPW];
            float tmp[8][4];
#pragma unroll
            for (int j = 0; j < 8; ++j) tmp[j][0] = tmp[j][1] = tmp[j][2] = tmp[j][3] = 0.0f;
#pragma unroll
            for (int gi = 0; gi < GPW; ++gi) {
            const int vg = warp * GPW + gi;
            float vmax = 0.0f;
#pragma unroll
            for (int c = lane; c < CH; c += 32) vmax = fmaxf(vmax, fabsf(S.vs[c][vg]));
            vmax = qsa_pa_warp_max_desc(vmax);
            const bool v_ok = isfinite(vmax) && vmax > 0.0f;
            const float vup = v_ok ? (16384.0f / vmax) : 0.0f;
            vdown_g[gi] = v_ok ? (vmax * (1.0f / 16384.0f)) : 0.0f;
#pragma unroll
            for (int ks = 0; ks < CH / 16; ++ks) {
                const int cA = ks * 16 + 2 * tig, cB = cA + 8;
                const float w0 = S.vs[cA][vg] * vup, w1 = S.vs[cA + 1][vg] * vup, w2 = S.vs[cB][vg] * vup,
                            w3 = S.vs[cB + 1][vg] * vup;
                const float p00 = S.s[gid][cA] * w0, p01 = S.s[gid][cA + 1] * w1;
                const float p10 = S.s[gid + 8][cA] * w0, p11 = S.s[gid + 8][cA + 1] * w1;
                const float p02 = S.s[gid][cB] * w2, p03 = S.s[gid][cB + 1] * w3;
                const float p12 = S.s[gid + 8][cB] * w2, p13 = S.s[gid + 8][cB + 1] * w3;
                uint32_t ah[4], al[4];
                ah[0] = pack_h2(p00, p01);
                ah[1] = pack_h2(p10, p11);
                ah[2] = pack_h2(p02, p03);
                ah[3] = pack_h2(p12, p13);
                {
                    const __half2* h = reinterpret_cast<const __half2*>(ah);
                    float2 f;
                    f = __half22float2(h[0]); al[0] = pack_h2(p00 - f.x, p01 - f.y);
                    f = __half22float2(h[1]); al[1] = pack_h2(p10 - f.x, p11 - f.y);
                    f = __half22float2(h[2]); al[2] = pack_h2(p02 - f.x, p03 - f.y);
                    f = __half22float2(h[3]); al[3] = pack_h2(p12 - f.x, p13 - f.y);
                }
#pragma unroll
                for (int jj = 0; jj < JPG; ++jj) {
                    const int j = gi * JPG + jj;
                    const int d = warp * 64 + j * 8 + gid;
                    uint32_t b[2];
                    if constexpr (KV_MODE == 1 || KV_MODE == 4) {
                        const uint32_t x0 = (uint8_t) S.kv.v[cA][d] | ((uint32_t) (uint8_t) S.kv.v[cA + 1][d] << 8);
                        const uint32_t x1 = (uint8_t) S.kv.v[cB][d] | ((uint32_t) (uint8_t) S.kv.v[cB + 1][d] << 8);
                        b[0] = i8x2_to_h2(x0);
                        b[1] = i8x2_to_h2(x1);
                    } else {
                        const __half2 h0 = __halves2half2(S.kv.v[cA][d], S.kv.v[cA + 1][d]);
                        const __half2 h1 = __halves2half2(S.kv.v[cB][d], S.kv.v[cB + 1][d]);
                        b[0] = *reinterpret_cast<const uint32_t*>(&h0);
                        b[1] = *reinterpret_cast<const uint32_t*>(&h1);
                    }
                    mma16816(tmp[j], ah, b);
#ifndef D1_NO_PLO
                    mma16816(tmp[j], al, b);
#endif
                }
            }
            }
            const float a0 = S.alpha[gid], a1 = S.alpha[gid + 8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float vdown = vdown_g[j / JPG];
                acc[j][0] = fmaf(acc[j][0], a0, tmp[j][0] * vdown);
                acc[j][1] = fmaf(acc[j][1], a0, tmp[j][1] * vdown);
                acc[j][2] = fmaf(acc[j][2], a1, tmp[j][2] * vdown);
                acc[j][3] = fmaf(acc[j][3], a1, tmp[j][3] * vdown);
            }
        }
    }
    STRATA_HIP_LDS_BARRIER();
    const float l0 = S.lsum[gid], l1 = S.lsum[gid + 8];
    const float i0 = (l0 > 0.0f && isfinite(l0)) ? (1.0f / l0) : 0.0f;
    const float i1 = (l1 > 0.0f && isfinite(l1)) ? (1.0f / l1) : 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int d = warp * 64 + j * 8 + 2 * tig;
        *reinterpret_cast<float2*>(attn + (size_t) gid * HD + d) = make_float2(acc[j][0] * i0, acc[j][1] * i0);
        if (gid + 8 < G)
            *reinterpret_cast<float2*>(attn + (size_t) (gid + 8) * HD + d) = make_float2(acc[j][2] * i1, acc[j][3] * i1);
    }
}

}  // namespace

#include "qsa_prompt_attn_i8.cuh"
#include "qsa_prompt_attn_imma_v70.cuh"
#include "qsa_prompt_attn_wmma.cuh"

namespace {
std::atomic<int> g_pa_imma{-1};   // STRATA_PROMPT_ATTN_IMMA: -1 not read yet; qsa_prompt_attn_set_imma (tests) overrides it
#if !defined(__HIPCC__)
bool pa_q4_off_env() {
    static std::atomic<int> cached{-1};
    int v = cached.load(std::memory_order_acquire);
    if (v < 0) {
        const char* e = std::getenv("STRATA_PROMPT_ATTN_Q4");
        v = (e != nullptr && e[0] == '0') ? 1 : 0;
        cached.store(v, std::memory_order_release);
    }
    return v != 0;
}
bool pa_q4_tc_env() {
    static std::atomic<int> cached{-1};
    int v = cached.load(std::memory_order_acquire);
    if (v < 0) {
        const char* e = std::getenv("STRATA_PROMPT_ATTN_Q4_TC");
        v = (e != nullptr && e[0] == '1') ? 1 : 0;
        cached.store(v, std::memory_order_release);
    }
    return v != 0;
}
bool pa_v1_env() {
    static std::atomic<int> cached{-1};
    int v = cached.load(std::memory_order_acquire);
    if (v < 0) {
        v = std::getenv("STRATA_PROMPT_ATTN_V1") != nullptr ? 1 : 0;
        cached.store(v, std::memory_order_release);
    }
    return v != 0;
}
bool pa_v2t_env() {
    static std::atomic<int> cached{-1};
    int v = cached.load(std::memory_order_acquire);
    if (v < 0) {
        const char* e = std::getenv("STRATA_PA_V2T");
        v = (e != nullptr && e[0] == '1') ? 1 : 0;
        cached.store(v, std::memory_order_release);
    }
    return v != 0;
}
int pa_v1_prefetch_env() {
    static std::atomic<int> cached{-2};
    int v = cached.load(std::memory_order_acquire);
    if (v == -2) {
        const char* e = std::getenv("STRATA_PA_V1_PREFETCH");
        if (e != nullptr && e[0] != '\0') {
            char* end = nullptr;
            const long parsed = std::strtol(e, &end, 10);
            v = (end != e && parsed != 0) ? 1 : 0;
        } else {
            v = -1;
        }
        cached.store(v, std::memory_order_release);
    }
    return v;
}
#endif
}  // namespace

// STRATA_QSA_SPLIT_ATTN=1 (the idea of fork Eddoursul fd23d91): the decode attention through the
// prompt path's int8 tensor-core kernel with each query's cells split among up to 20 blocks (one wave), merged with the
// log-sum-exp rescale.  int8 KV on sm_80+ only (false otherwise: the caller keeps qsa_decode_attn_batch).  The
// partials live in the decode scratch (n_q x splits x n_head x (HD + 2) floats, within qsa_decode_attn_scratch_floats).
bool qsa_decode_attn_split(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* scratch, uint64_t scratch_floats, float* attn, int64_t n_q,
                           void* stream) {
#if defined(__HIPCC__)
    (void) q; (void) pools; (void) ids; (void) steps; (void) cap; (void) s;
    (void) scratch; (void) scratch_floats; (void) attn; (void) n_q; (void) stream;
    return false;
#else
    if (n_q <= 0) return true;
    if (!q || !attn || !scratch || s.head_dim != HD || s.n_head_kv <= 0 || s.page_size <= 0 || s.n_head_kv > 65535 || s.n_head > 65535 ||
        s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !ids || !steps || !pools.page_table ||
        pools.k_q == nullptr || pools.v_q == nullptr || pools.k_scale == nullptr || pools.v_scale == nullptr ||
        pools.k_q4 != nullptr || pools.v_q4 != nullptr)
        return false;
    static std::atomic<int> cc[64] = {}, sms[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    int dev_cc = cc[dev].load(std::memory_order_acquire);
    if (dev_cc == 0) {
        int major = 0, minor = 0, sm_count = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
            major <= 0 || sm_count <= 0) {
            (void) cudaGetLastError();
            return false;
        }
        sms[dev].store(sm_count, std::memory_order_relaxed);
        dev_cc = 10 * major + minor;
        cc[dev].store(dev_cc, std::memory_order_release);
    }
    if (dev_cc < 80) return false;
    static std::atomic<uint8_t> attr[64] = {};
    const int bytes = (int) sizeof(Smem2);
    if (!attr[dev].load(std::memory_order_acquire)) {
        if (cudaFuncSetAttribute(decode_attn_i8_split_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        attr[dev].store(1, std::memory_order_release);
    }
    // splits: up to 20, about two blocks per SM in one wave, never more than the capacity's chunks (the scratch)
    const int64_t chunks_cap = (cap + CH2 - 1) / CH2;
#if defined(__gfx1101__) || defined(STRATA_QSA_GFX1101_SPLIT_HEURISTIC)
    int64_t nsp = static_cast<int64_t>(strata::gfx1101::ext_kernels::fa3_num_splits_gfx1101(
        static_cast<uint32_t>(n_q * s.n_head_kv),
        static_cast<uint32_t>(std::max<int64_t>(1, chunks_cap)), 20u));
    nsp = std::max<int64_t>(1, std::min<int64_t>({nsp, 20, chunks_cap}));
#else
    int64_t nsp = (2 * (int64_t) sms[dev].load(std::memory_order_relaxed) + n_q * s.n_head_kv - 1) / (n_q * s.n_head_kv);
    nsp = std::max<int64_t>(1, std::min<int64_t>({nsp, 20, chunks_cap}));
#endif
    const uint64_t per_split = (uint64_t) s.n_head * (uint64_t) (HD + 2);
    if ((uint64_t) n_q > scratch_floats / per_split || (uint64_t) nsp > scratch_floats / ((uint64_t) n_q * per_split)) return false;   // the caller's scratch
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    cudaStream_t st = (cudaStream_t) stream;
    decode_attn_i8_split_kernel<<<dim3((unsigned) n_q, (unsigned) s.n_head_kv, (unsigned) nsp), THREADS, bytes, st>>>(
        q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale_log2, scratch, (int) cap);
    decode_attn_merge_kernel<<<dim3((unsigned) n_q, (unsigned) s.n_head), HD, 0, st>>>(scratch, (int) s.n_head, (int) nsp, attn);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_split: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
#endif
}
void qsa_prompt_attn_set_imma(int on) { g_pa_imma.store(on < 0 ? -1 : (on ? 1 : 0), std::memory_order_release); }
namespace {
#if defined(__HIPCC__)
inline bool qsa_prompt_attn_matrix_cores_requested_dev(int dev) {
    const int mode = hip_wmma_mode_env(), arch = hip_wmma_arch(dev);
    return mode != 0 && arch != 3 && !g_wmma_failed.load(std::memory_order_acquire) &&
           (mode >= 1 || rdna3_bf16_fa_on() || (arch == 1 && qsa_prefill_fuse_gfx11_on()));
}
#endif
}  // namespace

bool qsa_prompt_attn_matrix_cores_requested() {
#if defined(__HIPCC__)
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) { (void) hipGetLastError(); return false; }
    return qsa_prompt_attn_matrix_cores_requested_dev(dev);
#else
    return false;
#endif
}

bool qsa_prompt_attn_matrix_cores_gfx12() {
    return false;
}

bool qsa_hip_wmma_active() { return qsa_prompt_attn_matrix_cores_requested(); }

template <bool PAGE_WAVE, bool STAGE_ROWS = false>
static bool qsa_prompt_attn_map_trial(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                                    int64_t cap, const QsaShapes& s, float* attn, int64_t rows, int64_t pos0,
                                    QsaIdentityPages proof, void* stream, int mode,
                                    const float* qf, uint16_t* o16, int64_t ld16, int64_t policy_rows = 0, bool* used_fast = nullptr) {
#if defined(__HIPCC__) && defined(__linux__) && !defined(STRATA_HIP_GFX906)
    const int64_t logical_rows = (PAGE_WAVE || STAGE_ROWS) && policy_rows > 0 ? policy_rows : rows;
    if (G != 8 || rows <= 0 || rows > 65535 || logical_rows < 256 || logical_rows < rows ||
        logical_rows > 65535 || cap != 2051 || mode < 0 || mode > (STAGE_ROWS ? 2 : 1) || pos0 < 0 ||
        pos0 > INT64_MAX - rows || !pools.page_table || s.page_size != 4 || s.n_head_kv != 2 ||
        ((STAGE_ROWS || PAGE_WAVE) && pa_stat_env()) ||
        (PAGE_WAVE && (s.idx_block != 4 || s.idx_top_k != 2048)) ||
        (!STAGE_ROWS && !PAGE_WAVE && !proof.covers(pools.page_table, s.page_size, s.n_head_kv, pos0, pos0 + rows)) ||
        s.head_dim != HD || s.n_head != 16 || !q || !ids || !steps || !pools.k_q || !pools.v_q ||
        !pools.k_scale || !pools.v_scale || pools.k_q4 || pools.v_q4 ||
        (qf ? (!o16 || ld16 < s.n_head * HD || attn) : (!attn || o16)) ||
        (!STAGE_ROWS && pa_fast_env()) || rdna3_bf16_fa_on() || pa_trim_env() < 1 || !pa_rpf_env() ||
        !hip_wmma_usable(logical_rows, cap)) return false;
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 64) { (void) hipGetLastError(); return false; }
    static std::atomic<int> arch_ok[64]{};
    int arch = arch_ok[dev].load(std::memory_order_relaxed);
    if (!arch) {
        hipDeviceProp_t p{};
        if (hipGetDeviceProperties(&p, dev) != hipSuccess) { (void) hipGetLastError(); return false; }
        arch = p.warpSize == 32 && gfx_arch_is(p.gcnArchName, "gfx1101") ? 1 : -1;
        arch_ok[dev].store(arch, std::memory_order_relaxed);
    }
    if (arch != 1) return false;
#if defined(STRATA_KV_FP8) && STRATA_KV_FP8
    if (pools.fp8) return false;
#endif
    auto st = static_cast<cudaStream_t>(stream);
    if constexpr (STAGE_ROWS) {
        if (used_fast) *used_fast = pa_fast_env() && logical_rows >= pa_switch_min_t_env();
    }
    if (mode == 0) return launch_wmma(q, pools, ids, steps, cap, s, attn, rows, st, qf, o16, ld16, logical_rows);
    const float scale = 1.4426950408889634f / sqrtf((float) HD);
    const dim3 grid(unsigned(rows), 2);
    if constexpr (STAGE_ROWS) {
        const bool fast = pa_fast_env() && logical_rows >= pa_switch_min_t_env();
        auto launch = [&]<bool SPLIT, bool GATE>() {
            if (mode == 2) pa_launch_staged_rows<SPLIT, GATE, true>(grid, st, q, pools, ids, steps, scale, attn, int(cap), qf, o16, ld16);
            else pa_launch_staged_rows<SPLIT, GATE, false>(grid, st, q, pools, ids, steps, scale, attn, int(cap), qf, o16, ld16);
        };
        if (qf) {
            if (fast) launch.template operator()<false, true>();
            else launch.template operator()<true, true>();
        } else {
            if (fast) launch.template operator()<false, false>();
            else launch.template operator()<true, false>();
        }
    } else if (qf)
        pa_launch_exact_map<true, PAGE_WAVE>(grid, st, q, pools, ids, steps, scale, nullptr, int(cap), qf, o16, ld16, int(proof.pages));
    else
        pa_launch_exact_map<false, PAGE_WAVE>(grid, st, q, pools, ids, steps, scale, attn, int(cap), nullptr, nullptr, 0, int(proof.pages));
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa prompt map trial: %s; using ordinary attention\n", cudaGetErrorString(e));
        return false;
    }
    return true;
#else
    (void) used_fast;
    (void) q; (void) pools; (void) ids; (void) steps; (void) cap; (void) s; (void) attn; (void) rows;
    (void) pos0; (void) proof; (void) stream; (void) mode; (void) qf; (void) o16; (void) ld16; (void) policy_rows;
    return false;
#endif
}

bool qsa_prompt_attn_identity_stage(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                                    int64_t cap, const QsaShapes& s, float* attn, int64_t rows, int64_t pos0,
                                    QsaIdentityPages proof, void* stream, int mode,
                                    const float* qf, uint16_t* o16, int64_t ld16) {
    return qsa_prompt_attn_map_trial<false>(q, pools, ids, steps, cap, s, attn, rows, pos0, proof, stream, mode, qf, o16, ld16);
}

bool qsa_prompt_attn_page_wave(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                               int64_t cap, const QsaShapes& s, float* attn, int64_t rows, void* stream, int mode,
                               const float* qf, uint16_t* o16, int64_t ld16, int64_t policy_rows) {
    return qsa_prompt_attn_map_trial<true>(q, pools, ids, steps, cap, s, attn, rows, 0, {}, stream, mode, qf, o16, ld16, policy_rows);
}

bool qsa_prompt_attn_staged_rows(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                                 int64_t cap, const QsaShapes& s, float* attn, int64_t rows, void* stream, int mode,
                                 const float* qf, uint16_t* o16, int64_t ld16, int64_t policy_rows, bool* used_fast) {
    return qsa_prompt_attn_map_trial<false, true>(q, pools, ids, steps, cap, s, attn, rows, 0, {}, stream, mode,
                                                  qf, o16, ld16, policy_rows, used_fast);
}

bool qsa_prompt_attn_batch_gated(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                                 int64_t cap, const QsaShapes& s, const float* qf, uint16_t* o16, int64_t ld16, int64_t n_q,
                                 void* stream, int64_t policy_rows) {
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    if (n_q <= 0 || q == nullptr || qf == nullptr || o16 == nullptr || ld16 < s.n_head * HD) return false;
    if (s.head_dim == HD && s.n_head_kv > 0 && s.page_size > 0 &&
        s.n_head == (int64_t) G * s.n_head_kv && cap > 0 && ids && steps && pools.page_table &&
        hip_wmma_usable(policy_rows > 0 ? policy_rows : n_q, cap)) {
        if (pools.k_q != nullptr && pools.v_q != nullptr && pools.k_scale != nullptr && pools.v_scale != nullptr &&
            pools.k_q4 == nullptr && pools.v_q4 == nullptr)
            return launch_wmma(q, pools, ids, steps, cap, s, nullptr, n_q, (cudaStream_t) stream, qf, o16, ld16, policy_rows);
        const char* q4_off = std::getenv("STRATA_PROMPT_ATTN_Q4");
        if (!(q4_off != nullptr && q4_off[0] == '0')) {
            if (pools.k_q4 != nullptr && pools.v_q4 != nullptr)
                return launch_wmma_q4(2, q, pools, ids, steps, cap, s, nullptr, n_q, (cudaStream_t) stream, qf, o16, ld16, policy_rows);
            if (pools.k_q != nullptr && pools.k_scale != nullptr && pools.v_q4 != nullptr) {
                const char* tq4_e = std::getenv("STRATA_KV_V_TQ4");
                const bool tq4 = tq4_e != nullptr && (tq4_e[0] == '1' || tq4_e[0] == 't' || tq4_e[0] == 'T');
                return launch_wmma_q4(tq4 ? 4 : 3, q, pools, ids, steps, cap, s, nullptr, n_q, (cudaStream_t) stream, qf, o16, ld16, policy_rows);
            }
        }
    }
#else
    (void) q; (void) pools; (void) ids; (void) steps; (void) cap; (void) s; (void) qf; (void) o16; (void) ld16; (void) n_q; (void) stream; (void) policy_rows;
#endif
    return false;
}

bool qsa_prompt_attn_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* attn, int64_t n_q, void* stream, [[maybe_unused]] int64_t policy_rows) {
    if (n_q <= 0) return true;
    if (!q || !attn) return false;
#if defined(STRATA_HIP_GFX906)
    return false;   // gfx906: the tensor-core and WMMA kernels are not for it; the FP32 kernel runs
#elif defined(__HIPCC__)
    // Direct HIP RDNA3/4 WMMA fast path: skip CUDA compute-capability attribute queries completely.
    if (s.head_dim == HD && s.n_head_kv > 0 && s.page_size > 0 &&
        s.n_head == (int64_t) G * s.n_head_kv && cap > 0 && ids && steps && pools.page_table &&
        hip_wmma_usable(policy_rows > 0 ? policy_rows : n_q, cap)) {
        if (pools.k_q != nullptr && pools.v_q != nullptr && pools.k_scale != nullptr && pools.v_scale != nullptr &&
            pools.k_q4 == nullptr && pools.v_q4 == nullptr)
            return launch_wmma(q, pools, ids, steps, cap, s, attn, n_q, (cudaStream_t) stream, nullptr, nullptr, 0, policy_rows);
        const char* q4_off = std::getenv("STRATA_PROMPT_ATTN_Q4");
        if (!(q4_off != nullptr && q4_off[0] == '0')) {
            if (pools.k_q4 != nullptr && pools.v_q4 != nullptr)
                return launch_wmma_q4(2, q, pools, ids, steps, cap, s, attn, n_q, (cudaStream_t) stream, nullptr, nullptr, 0, policy_rows);
            if (pools.k_q != nullptr && pools.k_scale != nullptr && pools.v_q4 != nullptr) {
                const char* tq4_e = std::getenv("STRATA_KV_V_TQ4");
                const bool tq4 = tq4_e != nullptr && (tq4_e[0] == '1' || tq4_e[0] == 't' || tq4_e[0] == 'T');
                return launch_wmma_q4(tq4 ? 4 : 3, q, pools, ids, steps, cap, s, attn, n_q, (cudaStream_t) stream, nullptr, nullptr, 0, policy_rows);
            }
        }
    }
    return false;
#else
    bool volta = false, turing = false, t75 = false;   // per call, from the CURRENT device (a layer split can mix Turing with newer cards)
    {   // sm_75 or newer: the MMA above compiles for both.  sm_80+ runs the cp.async kernel (launch_i8); Turing has
        // no cp.async, so it runs the v1 kernel (launch<1>, same accuracy, another summation order).  An older card
        // keeps the old kernel.
        // #371: the compute capability with its minor - sm_70 (V100) has no m16n8k8 (the kernels trap below sm_75)
        static std::atomic<int> cc[64] = {};
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
        int dev_cc = cc[dev].load(std::memory_order_acquire);
        if (dev_cc == 0) {
            int major = 0, minor = 0;
            if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
                cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
                cudaGetLastError();
                return false;
            }
            // STRATA_QSA_WARP=1|attn (an A/B arm): the pre-sm_80 kernels on any card that has the Turing MMA (sm_75
            // and newer), as RTX 20 runs them.  A card below sm_75 has no m16n8k8: its builds hold a __trap() in those
            // kernels, so forcing them there killed the engine ("prefill copy_i32: unspecified launch failure" on a
            // Tesla P100); such a card ignores the switch and keeps the kernel it runs without it.
            const char* w = std::getenv("STRATA_QSA_WARP");
            const int real_cc = strata::cc_of(major, minor);
            dev_cc = w && (!std::strcmp(w, "1") || !std::strcmp(w, "attn")) && real_cc >= 75 ? 75 : real_cc;
            cc[dev].store(dev_cc, std::memory_order_release);
        }
        if (dev_cc < 70) return false;
#if defined(STRATA_EXPERIMENTAL_SM60)
        volta = dev_cc < 75;      // sm_70: the m8n8k4 kernel (STRATA_PA_VOLTA); STRATA_QSA_WARP=1 still forces the old one
#else
        volta = false;            // CUDA 13 builds without STRATA_EXPERIMENTAL_SM60 keep Tensor Core prompt attention
#endif
        turing = dev_cc < 80;
        t75 = dev_cc == 75;       // a Turing card, or one run as such (STRATA_EMULATE_CC=75, STRATA_QSA_WARP=1)
    }
    if (s.head_dim != HD || s.n_head_kv <= 0 || s.page_size <= 0 || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !ids || !steps || !pools.page_table)
        return false;
    cudaStream_t st = (cudaStream_t) stream;
    if (pools.k_q4 != nullptr) {   // Q4_0 K and V (--kv q4_0): mode 4.  STRATA_PROMPT_ATTN_Q4=0: the old kernel (A/B)
        const bool q4_off = pa_q4_off_env();
        // Turing runs mode 4 as pairs of m16n8k8 MMAs (another summation order than the FP32 kernel it replaces): manual
        // opt-in STRATA_PROMPT_ATTN_Q4_TC=1 (#1581, c3c: qsa_prompt_attn_parity at 4096/512 and 1500/512 on an RTX 2080 Super).
        if (q4_off || volta || (turing && !pa_q4_tc_env()) || pools.v_q4 == nullptr) return false;
        return launch<4>(q, pools, ids, steps, cap, s, attn, n_q, st);
    }
    if (pools.k_q != nullptr && pools.v_q4 != nullptr) {   // hybrid K8V4: int8 K + dequantized-q4 V
        if (!pools.k_scale) return false;
        if (volta) return launch70<3>(q, pools, ids, steps, cap, s, attn, n_q, st);
        return launch<3>(q, pools, ids, steps, cap, s, attn, n_q, st);
    }
    if (pools.k_q != nullptr) {
        if (!pools.v_q || !pools.k_scale || !pools.v_scale) return false;
        // STRATA_PROMPT_ATTN_V1=1 (debug): the first version, same accuracy, another summation order - the control
        // for how far the model amplifies an FP32-level change.  Turing always takes it: v2's cp.async does not
        // exist before sm_80.
        if (volta) return launch70<1>(q, pools, ids, steps, cap, s, attn, n_q, st);
        const bool v1 = pa_v1_env();
        // Turing: v2 with register staging instead of cp.async, opt-in (STRATA_PA_V2T=1) until measured
        if (v1 || (turing && !pa_v2t_env())) {
            // #1821 (xrip): v1 with the next chunk's rows prefetched in registers and K/V sharing one buffer (two blocks an
            // SM), the same bits.  STRATA_PA_V1_PREFETCH=0 / 1 forces it off / on; unset: a Turing card with
            // STRATA_SM75_PERF=1.
            const int pf_env = pa_v1_prefetch_env();
            if (pf_env == 1 || (pf_env < 0 && t75 && strata::sm75_series())) return launch<1, true>(q, pools, ids, steps, cap, s, attn, n_q, st);
            return launch<1>(q, pools, ids, steps, cap, s, attn, n_q, st);
        }
        // STRATA_PROMPT_ATTN_IMMA (sm_80+): both products on INT8 tensor cores (prompt_attn_i8v3_kernel).  ON by default since 0.2.7 on every
        // card that has them (Ampere and newer, CUDA builds; not Turing, Volta or Pascal, which have no int8 m16n8k32 MMA this kernel needs):
        // +1.6% / +1.8% prompt at 8K / 16K on the RTX PRO 5000 (sm_120) and +1.1% / +1.3% at 8K / 16K on 2x RTX A4000 (sm_86), decode unchanged,
        // 5 pairs each; another summation order (~1e-7), so a near-tie can flip a prompt's first token.  Sm_80, 8.9, 9.0 and the datacentre
        // Blackwells run the same kernel unmeasured.  STRATA_PROMPT_ATTN_IMMA=0 is the off switch (the v2 i8 kernel of 0.2.6), =1 as the default.
        int imma = g_pa_imma.load(std::memory_order_acquire);
        if (imma < 0) {
            const char* v = std::getenv("STRATA_PROMPT_ATTN_IMMA");
            imma = v == nullptr ? 2 : (v[0] == '1' ? 1 : 0);   // 2: the default (on where the kernel can run)
            g_pa_imma.store(imma, std::memory_order_release);
        }
        if (!turing && (imma == 1 || (imma == 2 && strata::prompt_attn_imma_default(false, 80, strata::qwen_defaults_026())))) return launch_i8v3(q, pools, ids, steps, cap, s, attn, n_q, st);
        return launch_i8(q, pools, ids, steps, cap, s, attn, n_q, st);
    }
    if (!pools.k_pool || !pools.v_pool) return false;
    if (volta) return launch70<0>(q, pools, ids, steps, cap, s, attn, n_q, st);
    return launch<0>(q, pools, ids, steps, cap, s, attn, n_q, st);
#endif
}

}  // namespace strata::kernels
