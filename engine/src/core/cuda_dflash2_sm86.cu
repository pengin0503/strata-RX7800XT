// Copyright (c) 2026 pengin0503 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// Heterogeneous RTX 3060 (sm_86) Resident DFlash2 Drafter Engine.
//
// Compiles cleanly with nvcc -arch=sm_86 into libstrata_cuda_dflash2_sm86.so
// alongside engine/src/kernels/cuda/dflash2.cu. Loaded via dlopen() from the
// HIP strata binary so rx7800xt reclaims ~700-1,000 MiB VRAM (enabling 100%
// 10,240/10,240 all-resident zero-doorbell graphs) while RTX 3060 runs DFlash2
// inside its reserved 2 GiB VRAM headroom with CUDA Graphs + dual-stream fork
// + Tensor Core attention + coalesced sm_86 Q6_K draft LM-head.

#include "strata/core/cuda_dflash2_sm86.h"
#include "strata/core/cuda_dflash2_packet.hpp"
#include "strata/kernels/df2_block_arena.hpp"
#include "strata/kernels/df2_graph_slots.hpp"
#include "strata/kernels/df2_mask_prefix.hpp"
#include "strata/core/df2_lossless_taps.hpp"
#include "strata/core/cuda_dflash2_index.hpp"
#include "strata/kernels/dflash2.hpp"
#include "strata/kernels/df2_sm86_live_work.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

constexpr int kRows = strata::kernels::kDf2Rows;   // 8
constexpr int kDrafts = kRows - 1;                 // 7
constexpr int kRing = strata::core::kDf2CudaRingSlots;

constexpr int kCtxBatchRows = 64;

inline void set_err(char* buf, size_t cap, const std::string& msg) {
    if (!buf || cap == 0) return;
    std::snprintf(buf, cap, "%s", msg.c_str());
}

inline bool fread_full(void* dst, size_t bytes, std::FILE* f) {
    if (bytes == 0) return true;
    return std::fread(dst, 1, bytes, f) == bytes;
}

struct Q81Block {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81Block) == 36, "Q81Block must be 36 bytes");

struct Q6KBlock {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    half d;
};
static_assert(sizeof(Q6KBlock) == 210, "Q6KBlock must be 210 bytes");

// ---- Tiny sm_86 helper kernels (0 B stack spills) ----

// Populate h[0] = anchor_emb[0..N-1] and h[1..7] = mask_emb[0..N-1]
template<bool FirstTwoOnly = false>
__global__ void df2_cuda_fill_embed_kernel(
    const float* __restrict__ anchor_emb,
    const float* __restrict__ mask_emb,
    float* __restrict__ h_out,
    int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int vec_n = N >> 2;
    if (idx >= vec_n) return;
    const float4 a = reinterpret_cast<const float4*>(anchor_emb)[idx];
    const float4 m = reinterpret_cast<const float4*>(mask_emb)[idx];
    float4* dst = reinterpret_cast<float4*>(h_out);
    dst[idx] = a;
#pragma unroll
    for (int r = 1; r < (FirstTwoOnly ? 2 : kRows); ++r) {
        dst[r * vec_n + idx] = m;
    }
}

// First-layer two-tap convolution has three distinct pre-RoPE rows. Copy
// opaque float4 values (including signed zero) before head normalization
// uses each absolute position. The post-attention half of dyn remains live.
__global__ void df2_expand_mask_prefix(float* q,float* k,float* v,float* dyn,
                                       int nq,int nk,int nd){
    constexpr int first=strata::kernels::Df2MaskPrefix::unique;
    const int r=first+int(blockIdx.y);
    int off=int(blockIdx.x)*int(blockDim.x)+int(threadIdx.x);
    float* dst;int stride;
    if(off<nq){dst=q;stride=nq;}
    else if((off-=nq)<nk){dst=k;stride=nk;}
    else if((off-=nk)<nk){dst=v;stride=nk;}
    else if((off-=nk)<nd/2){dst=dyn;stride=nd;off+=nd/2;}
    else return;
    auto* vec=reinterpret_cast<float4*>(dst);
    vec[size_t(r)*stride+off]=vec[size_t(first-1)*stride+off];
}

// Mode 0 retains GGML Q8_1. Internal candidates leave the dead high
// halfword zero (mode 2), or use its bits for a lossless quantized-code
// sum for HS2 (mode 1). Never expose internal blocks as GGML Q8_1.
template<int SumMode=0>
__global__ void df2_cuda_quant_q8_1_kernel(
    const float* __restrict__ x,
    Q81Block* __restrict__ out,
    int N,
    int rows) {
    const int blk = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int nb_row = N >> 5;
    const int total_blks = rows * nb_row;
    if (blk >= total_blks) return;
    const int lane = threadIdx.x & 31;
    const float v = x[(size_t)blk * 32 + lane];
    float amax = fabsf(v);
    float sum = v;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        if constexpr (SumMode==0) sum += __shfl_xor_sync(0xffffffffu, sum, off);
    }
    const float d = amax / 127.0f;
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * inv_d);
    q = max(-127, min(127, q));
    out[blk].qs[lane] = static_cast<int8_t>(q);
    int code_sum=q;
    if constexpr (SumMode==1) {
#pragma unroll
        for (int off=16;off;off>>=1) code_sum+=__shfl_xor_sync(0xffffffffu,code_sum,off);
    }
    if (lane==0) {
        const half hi=SumMode==0?__float2half(sum):__short_as_half(short(SumMode==1?code_sum:0));
        out[blk].ds=__halves2half2(__float2half(d),hi);
    }
}

// Unpack raw GGUF Q6_K blocks into 256-byte-aligned planar arrays (ql, qh, sc, d)
__global__ void df2_cuda_pack_q6k_kernel(
    const Q6KBlock* __restrict__ src,
    int* __restrict__ dst_ql,
    int* __restrict__ dst_qh,
    int8_t* __restrict__ dst_sc,
    half* __restrict__ dst_d,
    size_t total_blocks) {
    const size_t b = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= total_blocks) return;
    const uint8_t* p = reinterpret_cast<const uint8_t*>(src + b);
    // Copy ql (128 B = 32 int), qh (64 B = 16 int), sc (16 int8), d (2 B)
    // Note: Q6KBlock is 210 B (2-byte aligned, not 4-byte aligned for odd b),
    // so read via uint16_t pairs to avoid misaligned 32-bit loads.
    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(p);
    uint16_t* ql16 = reinterpret_cast<uint16_t*>(dst_ql + b * 32);
#pragma unroll
    for (int i = 0; i < 64; ++i) ql16[i] = p16[i];
    uint16_t* qh16 = reinterpret_cast<uint16_t*>(dst_qh + b * 16);
#pragma unroll
    for (int i = 0; i < 32; ++i) qh16[i] = p16[64 + i];
    uint16_t* sc16 = reinterpret_cast<uint16_t*>(dst_sc + b * 16);
#pragma unroll
    for (int i = 0; i < 8; ++i) sc16[i] = p16[96 + i];
    dst_d[b] = src[b].d;
}

// High-bandwidth sm_86 Q6_K x Q8_1 multi-column draft LM-head kernel.
// 8 warps/CTA x 2 rows/warp = 16 output rows/CTA; stages NCOLS x (N/32) Q8_1
// activations into bank-conflict-free planar SMEM (s_q[NCOLS][64][8] + s_d[NCOLS][64])
// once per CTA (~14 KiB for NCOLS=7) and reuses every loaded activation across 2 rows
// with interleaved weight prefetches to saturate RTX 3060's 360 GB/s DRAM bus.
// Exact __dp4a + __vsub4 arithmetic matching native_q6_k_packed_kernel.
template<int NCOLS>
__global__ void __launch_bounds__(256, 4) df2_cuda_q6k_head_sm86_kernel(
    const int* __restrict__ ql,
    const int* __restrict__ qh,
    const int8_t* __restrict__ sc,
    const half* __restrict__ dpl,
    const Q81Block* __restrict__ x,
    float* __restrict__ y,
    int n_in,
    int n_out) {
    constexpr int kWarps = 8;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = (blockIdx.x * kWarps + warp) * 2;
    const int row1 = row0 + 1;

    const int x_stride = n_in >> 5;  // 64 for N=2048
    extern __shared__ __align__(16) uint32_t s_raw[];
    int* s_q = reinterpret_cast<int*>(s_raw);                         // [NCOLS * x_stride * 8]
    float* s_d = reinterpret_cast<float*>(s_q + NCOLS * x_stride * 8); // [NCOLS * x_stride]

    // Cooperative coalesced unpack of Q81Block -> planar int[8] + pre-decoded float scale
    const int total_blks = NCOLS * x_stride;
    for (int idx = tid; idx < total_blks * 8; idx += 256) {
        const int b = idx >> 3;
        const int w = idx & 7;
        s_q[idx] = reinterpret_cast<const int*>(x[b].qs)[w];
    }
    for (int b = tid; b < total_blks; b += 256) {
        s_d[b] = __low2float(x[b].ds);
    }
    __syncthreads();

    if (row0 >= n_out) return;
    const bool has_r1 = (row1 < n_out);

    const int nb = n_in >> 8;  // 8 for N=2048
    const int iqs = lane;
    const int bq8_offset = 4 * (iqs >> 4) + ((iqs & 15) >> 3);
    const int scale_offset = 8 * (iqs >> 4) + ((iqs & 15) >> 2);
    const int vh_shift = 2 * ((iqs & 15) >> 3);
    const int qh_word = 8 * (iqs >> 4) + (iqs & 7);
    const int qs_word = iqs & 7;

    const size_t base0 = (size_t)row0 * (size_t)nb;
    const size_t base1 = has_r1 ? ((size_t)row1 * (size_t)nb) : base0;
    const int* r0_ql = ql + base0 * 32 + iqs;
    const int* r0_qh = qh + base0 * 16 + qh_word;
    const int8_t* r0_sc = sc + base0 * 16 + scale_offset;
    const half* r0_d = dpl + base0;

    const int* r1_ql = ql + base1 * 32 + iqs;
    const int* r1_qh = qh + base1 * 16 + qh_word;
    const int8_t* r1_sc = sc + base1 * 16 + scale_offset;
    const half* r1_d = dpl + base1;

    float acc0[NCOLS];
    float acc1[NCOLS];
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) { acc0[j] = 0.0f; acc1[j] = 0.0f; }

#pragma unroll 2
    for (int kbx = 0; kbx < nb; ++kbx) {
        const size_t off32 = (size_t)kbx * 32;
        const size_t off16 = (size_t)kbx * 16;
        // Issue both rows' DRAM loads together to double MLP
        const int vl0 = __ldg(r0_ql + off32);
        const int vh0 = __ldg(r0_qh + off16) >> vh_shift;
        const int vl1 = __ldg(r1_ql + off32);
        const int vh1 = __ldg(r1_qh + off16) >> vh_shift;

        const float d0 = __half2float(__ldg(r0_d + kbx));
        const float d1 = __half2float(__ldg(r1_d + kbx));
        const int sc0_0 = (int)__ldg(r0_sc + off16);
        const int sc0_1 = (int)__ldg(r0_sc + off16 + 4);
        const int sc1_0 = (int)__ldg(r1_sc + off16);
        const int sc1_1 = (int)__ldg(r1_sc + off16 + 4);

        const int vi0_0 = (int)__vsub4((unsigned)((vl0 & 0x0f0f0f0f) | ((vh0 << 4) & 0x30303030)), 0x20202020u);
        const int vi0_1 = (int)__vsub4((unsigned)(((vl0 >> 4) & 0x0f0f0f0f) | (vh0 & 0x30303030)), 0x20202020u);
        const int vi1_0 = (int)__vsub4((unsigned)((vl1 & 0x0f0f0f0f) | ((vh1 << 4) & 0x30303030)), 0x20202020u);
        const int vi1_1 = (int)__vsub4((unsigned)(((vl1 >> 4) & 0x0f0f0f0f) | (vh1 & 0x30303030)), 0x20202020u);

        const int b0 = kbx * 8 + bq8_offset;
        const int b1 = b0 + 2;
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            const int jb0 = j * x_stride + b0;
            const int jb1 = j * x_stride + b1;
            const int u0 = s_q[jb0 * 8 + qs_word];
            const int u1 = s_q[jb1 * 8 + qs_word];
            const float d80 = s_d[jb0];
            const float d81 = s_d[jb1];
            acc0[j] += d0 * (d80 * (float)(__dp4a(vi0_0, u0, 0) * sc0_0) +
                             d81 * (float)(__dp4a(vi0_1, u1, 0) * sc0_1));
            acc1[j] += d1 * (d80 * (float)(__dp4a(vi1_0, u0, 0) * sc1_0) +
                             d81 * (float)(__dp4a(vi1_1, u1, 0) * sc1_1));
        }
    }

#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
        float v0 = acc0[j];
        float v1 = acc1[j];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v0 += __shfl_xor_sync(0xffffffffu, v0, off);
            v1 += __shfl_xor_sync(0xffffffffu, v1, off);
        }
        if (lane == 0) {
            y[(size_t)j * (size_t)n_out + row0] = v0;
            if (has_r1) y[(size_t)j * (size_t)n_out + row1] = v1;
        }
    }
}

// ---- Zero-LUT 2-Bit Screened Draft Head + Planar Q6_K Top-256 Rescore -> Top-16 (sm_86, 0 B spills) ----
constexpr int kHs2Group = 64;
constexpr int kHs2RowsPerWarp = 32;
constexpr int kHs2Warps = 8;
constexpr int kHs2RowsPerBlock = kHs2Warps * kHs2RowsPerWarp;  // 256 rows/CTA
constexpr int kHs2CandsPerBlock = 4;                           // Top-4 per CTA
constexpr int kHs2Buckets = 256;
constexpr float kHs2LmTh = 0.9957f;

inline bool hs2_env_enabled() {
    const char* e = std::getenv("STRATA_DF2_HEAD_SCREEN_2BIT");
    if (e == nullptr || e[0] == '\0') return true;
    return (e[0] == '1' || e[0] == '2') && e[1] == '\0';
}

__device__ __forceinline__ uint4 hs2_ld_cs_u4(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

__device__ __forceinline__ uint16_t hs2_ld_cs_u16(const uint16_t* p) {
    uint16_t v;
    asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ float hs2_warp_sum32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ void hs2_insert4(float s[4], int32_t id[4], float ns, int32_t nid) {
    if (ns <= s[3]) return;
    if (ns > s[0]) {
        s[3] = s[2]; id[3] = id[2];
        s[2] = s[1]; id[2] = id[1];
        s[1] = s[0]; id[1] = id[0];
        s[0] = ns;   id[0] = nid;
    } else if (ns > s[1]) {
        s[3] = s[2]; id[3] = id[2];
        s[2] = s[1]; id[2] = id[1];
        s[1] = ns;   id[1] = nid;
    } else if (ns > s[2]) {
        s[3] = s[2]; id[3] = id[2];
        s[2] = ns;   id[2] = nid;
    } else {
        s[3] = ns;   id[3] = nid;
    }
}

template<int NCOLS,bool CodeSum=false>
__global__ void __launch_bounds__(256, (NCOLS <= 3 ? 4 : 2))
df2_cuda_hs2_p1_sm86_kernel(
    const uint4* __restrict__ codes,
    const uint16_t* __restrict__ scales_u16,
    const Q81Block* __restrict__ x_q8_1,
    float* __restrict__ cand_scores,
    int32_t* __restrict__ cand_ids,
    int n_out,
    int n_blocks_p1) {
    __shared__ __align__(16) int4 s_xqs4[NCOLS][4][32];
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // Cooperative coalesced load of Q8_1 activations -> transposed conflict-free 128-bit SMEM (LDS.128).
#pragma unroll
    for (int t = 0; t < NCOLS; ++t) {
        const Q81Block* xt = x_q8_1 + (size_t)t * 64u;
        if (tid < 128) {
            const int ln = tid >> 2;
            const int q4 = tid & 3;
            const int blk = ln * 2 + (q4 >> 1);
            const int w0 = (q4 & 1) * 4;
            const int* qs = reinterpret_cast<const int*>(xt[blk].qs) + w0;
            s_xqs4[t][q4][ln] = make_int4(__ldg(qs + 0), __ldg(qs + 1), __ldg(qs + 2), __ldg(qs + 3));
        }
    }
    __syncthreads();

    float d0_2[NCOLS];
    float d1_2[NCOLS];
    float bias[NCOLS];
    float best1_s[NCOLS];
    int32_t best1_i[NCOLS];
    float best2_s[NCOLS];
    int32_t best2_i[NCOLS];
    const int blk0 = lane * 2;
#pragma unroll
    for (int t = 0; t < NCOLS; ++t) {
        const Q81Block* xt0 = x_q8_1 + (size_t)t * 64u + blk0;
        const Q81Block* xt1 = xt0 + 1;
        int sx0=0,sx1=0;
        if constexpr (CodeSum) {
            sx0=__half_as_short(__high2half(__ldg(&xt0->ds)));
            sx1=__half_as_short(__high2half(__ldg(&xt1->ds)));
        } else {
            const int4 v0 = s_xqs4[t][0][lane];
            const int4 v1 = s_xqs4[t][1][lane];
            const int4 v2 = s_xqs4[t][2][lane];
            const int4 v3 = s_xqs4[t][3][lane];
            sx0 = __dp4a(0x01010101, v0.x, sx0);
            sx0 = __dp4a(0x01010101, v0.y, sx0);
            sx0 = __dp4a(0x01010101, v0.z, sx0);
            sx0 = __dp4a(0x01010101, v0.w, sx0);
            sx0 = __dp4a(0x01010101, v1.x, sx0);
            sx0 = __dp4a(0x01010101, v1.y, sx0);
            sx0 = __dp4a(0x01010101, v1.z, sx0);
            sx0 = __dp4a(0x01010101, v1.w, sx0);
            sx1 = __dp4a(0x01010101, v2.x, sx1);
            sx1 = __dp4a(0x01010101, v2.y, sx1);
            sx1 = __dp4a(0x01010101, v2.z, sx1);
            sx1 = __dp4a(0x01010101, v2.w, sx1);
            sx1 = __dp4a(0x01010101, v3.x, sx1);
            sx1 = __dp4a(0x01010101, v3.y, sx1);
            sx1 = __dp4a(0x01010101, v3.z, sx1);
            sx1 = __dp4a(0x01010101, v3.w, sx1);
        }
        const float d0 = __low2float(__ldg(&xt0->ds));
        const float d1 = __low2float(__ldg(&xt1->ds));
        d0_2[t] = 2.0f * d0;
        d1_2[t] = 2.0f * d1;
        bias[t] = -3.0f * fmaf((float)sx0, d0, (float)sx1 * d1);
        best1_s[t] = -1e30f; best1_i[t] = -1;
        best2_s[t] = -1e30f; best2_i[t] = -1;
    }

    const int row0 = (int)blockIdx.x * kHs2RowsPerBlock + warp * kHs2RowsPerWarp;
    const int r_end = (row0 < n_out) ? min(kHs2RowsPerWarp, n_out - row0) : 0;
    // Software-pipeline global 2-bit code + scale fetches 1 row ahead to hide GDDR6 latency.
    // Never return before the CTA-wide __syncthreads() reduction below (tail CTA has empty warps).
    if (r_end > 0) {
        size_t idx_cur = (size_t)row0 * 32u + (size_t)lane;
        uint4 c_cur = hs2_ld_cs_u4(codes + idx_cur);
        uint16_t sc_u16_cur = hs2_ld_cs_u16(scales_u16 + idx_cur);
        for (int r = 0; r < r_end; ++r) {
            const int row = row0 + r;
            const uint4 c = c_cur;
            const float sc = __half2float(__ushort_as_half(sc_u16_cur));
            if (r + 1 < r_end) {
                const size_t idx_next = (size_t)(row + 1) * 32u + (size_t)lane;
                c_cur = hs2_ld_cs_u4(codes + idx_next);
                sc_u16_cur = hs2_ld_cs_u16(scales_u16 + idx_next);
            }

            int dot0[NCOLS];
            {
                const int q0 = (int)( c.x        & 0x03030303u);
                const int q1 = (int)((c.x >> 2)  & 0x03030303u);
                const int q2 = (int)((c.x >> 4)  & 0x03030303u);
                const int q3 = (int)((c.x >> 6)  & 0x03030303u);
                const int q4 = (int)( c.y        & 0x03030303u);
                const int q5 = (int)((c.y >> 2)  & 0x03030303u);
                const int q6 = (int)((c.y >> 4)  & 0x03030303u);
                const int q7 = (int)((c.y >> 6)  & 0x03030303u);
#pragma unroll
                for (int t = 0; t < NCOLS; ++t) {
                    const int4 x0 = s_xqs4[t][0][lane];
                    const int4 x1 = s_xqs4[t][1][lane];
                    int d = 0;
                    d = __dp4a(q0, x0.x, d);
                    d = __dp4a(q1, x0.y, d);
                    d = __dp4a(q2, x0.z, d);
                    d = __dp4a(q3, x0.w, d);
                    d = __dp4a(q4, x1.x, d);
                    d = __dp4a(q5, x1.y, d);
                    d = __dp4a(q6, x1.z, d);
                    d = __dp4a(q7, x1.w, d);
                    dot0[t] = d;
                }
            }
            {
                const int q0 = (int)( c.z        & 0x03030303u);
                const int q1 = (int)((c.z >> 2)  & 0x03030303u);
                const int q2 = (int)((c.z >> 4)  & 0x03030303u);
                const int q3 = (int)((c.z >> 6)  & 0x03030303u);
                const int q4 = (int)( c.w        & 0x03030303u);
                const int q5 = (int)((c.w >> 2)  & 0x03030303u);
                const int q6 = (int)((c.w >> 4)  & 0x03030303u);
                const int q7 = (int)((c.w >> 6)  & 0x03030303u);
#pragma unroll
                for (int t = 0; t < NCOLS; ++t) {
                    const int4 x2 = s_xqs4[t][2][lane];
                    const int4 x3 = s_xqs4[t][3][lane];
                    int dot1 = 0;
                    dot1 = __dp4a(q0, x2.x, dot1);
                    dot1 = __dp4a(q1, x2.y, dot1);
                    dot1 = __dp4a(q2, x2.z, dot1);
                    dot1 = __dp4a(q3, x2.w, dot1);
                    dot1 = __dp4a(q4, x3.x, dot1);
                    dot1 = __dp4a(q5, x3.y, dot1);
                    dot1 = __dp4a(q6, x3.z, dot1);
                    dot1 = __dp4a(q7, x3.w, dot1);
                    const float gsum = sc * fmaf((float)dot0[t], d0_2[t], fmaf((float)dot1, d1_2[t], bias[t]));
                    const float s = hs2_warp_sum32(gsum);
                    if (lane == 0) {
                        if (s > best1_s[t]) {
                            best2_s[t] = best1_s[t]; best2_i[t] = best1_i[t];
                            best1_s[t] = s;          best1_i[t] = row;
                        } else if (s > best2_s[t]) {
                            best2_s[t] = s;          best2_i[t] = row;
                        }
                    }
                }
            }
        }
    }

    __shared__ __align__(16) float s_b1_s[NCOLS][kHs2Warps];
    __shared__ __align__(16) int32_t s_b1_i[NCOLS][kHs2Warps];
    __shared__ __align__(16) float s_b2_s[NCOLS][kHs2Warps];
    __shared__ __align__(16) int32_t s_b2_i[NCOLS][kHs2Warps];
    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < NCOLS; ++t) {
            s_b1_s[t][warp] = best1_s[t]; s_b1_i[t][warp] = best1_i[t];
            s_b2_s[t][warp] = best2_s[t]; s_b2_i[t][warp] = best2_i[t];
        }
    }
    __syncthreads();

    if (tid < NCOLS) {
        const int t = tid;
        float top_s[kHs2CandsPerBlock] = {-1e30f, -1e30f, -1e30f, -1e30f};
        int32_t top_i[kHs2CandsPerBlock] = {-1, -1, -1, -1};
        for (int w = 0; w < kHs2Warps; ++w) {
            hs2_insert4(top_s, top_i, s_b1_s[t][w], s_b1_i[t][w]);
            hs2_insert4(top_s, top_i, s_b2_s[t][w], s_b2_i[t][w]);
        }
        const size_t n_cand = (size_t)n_blocks_p1 * (size_t)kHs2CandsPerBlock;
        const size_t out_off = (size_t)t * n_cand + (size_t)blockIdx.x * (size_t)kHs2CandsPerBlock;
#pragma unroll
        for (int c = 0; c < kHs2CandsPerBlock; ++c) {
            cand_scores[out_off + c] = top_s[c];
            cand_ids[out_off + c] = top_i[c];
        }
    }
}

template<int Cols>
void hs2_p1_launch(bool code_sums,int blocks,cudaStream_t stream,const uint4* codes,
                   const uint16_t* scales,const Q81Block* xq,float* scores,int32_t* ids,int rows) {
    if(code_sums) df2_cuda_hs2_p1_sm86_kernel<Cols,true><<<blocks,256,0,stream>>>(codes,scales,xq,scores,ids,rows,blocks);
    else df2_cuda_hs2_p1_sm86_kernel<Cols,false><<<blocks,256,0,stream>>>(codes,scales,xq,scores,ids,rows,blocks);
}

__global__ void __launch_bounds__(256, 4)
df2_cuda_hs2_bucket256_sm86_kernel(
    const float* __restrict__ cand_scores,
    const int32_t* __restrict__ cand_ids,
    int32_t* __restrict__ top_local_ids,
    int n_cand) {
    const int t = (int)blockIdx.x;
    const int b = (int)threadIdx.x;
    const float* cs = cand_scores + (size_t)t * (size_t)n_cand;
    const int32_t* ci = cand_ids + (size_t)t * (size_t)n_cand;
    float best_s = -1e30f;
    int32_t best_id = -1;
    for (int i = b; i < n_cand; i += kHs2Buckets) {
        const float s = cs[i];
        const int32_t id = ci[i];
        if (id >= 0 && s > best_s) {
            best_s = s;
            best_id = id;
        }
    }
    top_local_ids[(size_t)t * kHs2Buckets + b] = best_id;
}

__global__ void __launch_bounds__(32, 16)
df2_cuda_hs2_rescore_q6k_sm86_kernel(
    const int* __restrict__ ql,
    const int* __restrict__ qh,
    const int8_t* __restrict__ sc,
    const half* __restrict__ dpl,
    const Q81Block* __restrict__ x,
    const int32_t* __restrict__ top_local_ids,
    float* __restrict__ top_scores,
    int n_in) {
    const int cand = (int)blockIdx.x;
    const int t = (int)blockIdx.y;
    const int lane = (int)threadIdx.x;
    const int row = top_local_ids[(size_t)t * kHs2Buckets + cand];
    if (row < 0) {
        if (lane == 0) top_scores[(size_t)t * kHs2Buckets + cand] = -INFINITY;
        return;
    }
    const int nb = n_in >> 8;
    const int x_stride = n_in >> 5;
    const int bq8_offset = 4 * (lane >> 4) + ((lane & 15) >> 3);
    const int scale_offset = 8 * (lane >> 4) + ((lane & 15) >> 2);
    const int vh_shift = 2 * ((lane & 15) >> 3);
    const int qh_word = 8 * (lane >> 4) + (lane & 7);
    const int qs_word = lane & 7;

    const size_t base = (size_t)row * (size_t)nb;
    const int* r_ql = ql + base * 32 + lane;
    const int* r_qh = qh + base * 16 + qh_word;
    const int8_t* r_sc = sc + base * 16 + scale_offset;
    const half* r_d = dpl + base;
    const Q81Block* xt = x + (size_t)t * (size_t)x_stride;

    float acc = 0.0f;
#pragma unroll 2
    for (int kbx = 0; kbx < nb; ++kbx) {
        const size_t off32 = (size_t)kbx * 32;
        const size_t off16 = (size_t)kbx * 16;
        const int vl = __ldg(r_ql + off32);
        const int vh = __ldg(r_qh + off16) >> vh_shift;
        const float d = __half2float(__ldg(r_d + kbx));
        const int sc0 = (int)__ldg(r_sc + off16);
        const int sc1 = (int)__ldg(r_sc + off16 + 4);
        const int vi0 = (int)__vsub4((unsigned)((vl & 0x0f0f0f0f) | ((vh << 4) & 0x30303030)), 0x20202020u);
        const int vi1 = (int)__vsub4((unsigned)(((vl >> 4) & 0x0f0f0f0f) | (vh & 0x30303030)), 0x20202020u);
        const int b0 = kbx * 8 + bq8_offset;
        const int b1 = b0 + 2;
        const int u0 = reinterpret_cast<const int*>(xt[b0].qs)[qs_word];
        const int u1 = reinterpret_cast<const int*>(xt[b1].qs)[qs_word];
        const float d80 = __low2float(xt[b0].ds);
        const float d81 = __low2float(xt[b1].ds);
        acc += d * (d80 * (float)(__dp4a(vi0, u0, 0) * sc0) +
                    d81 * (float)(__dp4a(vi1, u1, 0) * sc1));
    }
    const float v = hs2_warp_sum32(acc);
    if (lane == 0) top_scores[(size_t)t * kHs2Buckets + cand] = v;
}

__device__ __forceinline__ void hs2_topk_step(float& bv, int32_t& bi, int32_t& bp, int off) {
    const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
    const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
    const int32_t op = __shfl_xor_sync(0xffffffffu, bp, off);
    if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
        bp = op;
    }
}

__global__ void __launch_bounds__(256, 2)
df2_cuda_hs2_topk16_sm86_kernel(
    const float* __restrict__ top_scores,
    const int32_t* __restrict__ top_local_ids,
    const int32_t* __restrict__ vocab_map,
    float* __restrict__ out_val,
    int32_t* __restrict__ out_tok) {
    constexpr int kOutK = 16;
    __shared__ __align__(16) float sv[256];
    __shared__ __align__(16) int32_t si[256];
    __shared__ __align__(16) float wv[8];
    __shared__ __align__(16) int32_t wi[8];
    __shared__ __align__(16) int32_t wp[8];
    __shared__ int32_t picked_id;

    const int t = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const float s = top_scores[(size_t)t * kHs2Buckets + tid];
    const int32_t local_row = top_local_ids[(size_t)t * kHs2Buckets + tid];
    const int32_t tok = (local_row >= 0) ? (vocab_map ? vocab_map[local_row] : local_row) : -1;
    const bool ok = (tok >= 0) && !isnan(s) && !isinf(s);
    sv[tid] = ok ? s : -INFINITY;
    si[tid] = ok ? tok : -1;
    __syncthreads();

    for (int k = 0; k < kOutK; ++k) {
        const int32_t cur_id = si[tid];
        float bv = (cur_id >= 0) ? sv[tid] : -INFINITY;
        int32_t bi = (cur_id >= 0) ? cur_id : 0x7fffffff;
        int32_t bp = (cur_id >= 0) ? tid : -1;
        hs2_topk_step(bv, bi, bp, 16);
        hs2_topk_step(bv, bi, bp, 8);
        hs2_topk_step(bv, bi, bp, 4);
        hs2_topk_step(bv, bi, bp, 2);
        hs2_topk_step(bv, bi, bp, 1);
        if (lane == 0) {
            wv[warp] = bv;
            wi[warp] = bi;
            wp[warp] = bp;
        }
        __syncthreads();
        if (tid < 32) {
            float v = (tid < 8) ? wv[tid] : -INFINITY;
            int32_t ix = (tid < 8) ? wi[tid] : 0x7fffffff;
            int32_t p = (tid < 8) ? wp[tid] : -1;
            hs2_topk_step(v, ix, p, 4);
            hs2_topk_step(v, ix, p, 2);
            hs2_topk_step(v, ix, p, 1);
            if (tid == 0) {
                out_val[(size_t)t * kOutK + k] = v;
                out_tok[(size_t)t * kOutK + k] = (p >= 0) ? ix : 0;
                picked_id = (p >= 0) ? ix : -1;
                if (p >= 0) si[p] = -1;
            }
        }
        __syncthreads();
        const int32_t pid = picked_id;
        if (pid >= 0 && si[tid] == pid) si[tid] = -1;
        __syncthreads();
    }
}

inline void build_hs2_weights_from_q6k_host(
    const Q6KBlock* raw_blks,
    int n_in,
    int n_out,
    std::vector<uint4>& out_codes,
    std::vector<uint16_t>& out_scales) {
    if(!raw_blks || n_in!=2048 || n_out<=0)
        throw std::invalid_argument("cuda_df2: invalid HS2 host row geometry");
    const int n_groups = n_in / kHs2Group;  // 32 for N=2048
    const int nb_row = n_in / 256;          // 8 for N=2048
    const size_t total = (size_t)n_out * (size_t)n_groups;
    out_codes.resize(total);
    out_scales.resize(total);

    const unsigned n_threads = std::min(unsigned(n_out),std::max(1u,std::min(16u,std::thread::hardware_concurrency())));
    std::vector<std::thread> pool;
    pool.reserve(n_threads);
    // If a later pthread creation fails, already launched workers must
    // join before vectors/raw input unwind; std::thread destruction otherwise
    // terminates the process on a joinable thread.
    struct JoinPool {
        std::vector<std::thread>& threads;
        ~JoinPool(){for(auto& t:threads)if(t.joinable())t.join();}
    } join_pool{pool};
    for (unsigned ti = 0; ti < n_threads; ++ti) {
        pool.emplace_back([&, ti]() {
            const int r0 = (int)((int64_t)n_out * ti / n_threads);
            const int r1 = (int)((int64_t)n_out * (ti + 1) / n_threads);
            float wbuf[2048];
            for (int r = r0; r < r1; ++r) {
                const Q6KBlock* rb = raw_blks + (size_t)r * (size_t)nb_row;
                for (int b = 0; b < nb_row; ++b) {
                    const Q6KBlock& blk = rb[b];
                    const float d = __half2float(blk.d);
                    float* dst = wbuf + b * 256;
                    for (int half_i = 0; half_i < 2; ++half_i) {
                        const uint8_t* ql = blk.ql + half_i * 64;
                        const uint8_t* qh = blk.qh + half_i * 32;
                        const int8_t* sc = blk.scales + half_i * 8;
                        float* yd = dst + half_i * 128;
                        for (int l = 0; l < 32; ++l) {
                            const int is = l / 16;
                            const int q1 = (int)((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                            const int q2 = (int)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                            const int q3 = (int)((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                            const int q4 = (int)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                            yd[l + 0]  = d * (float)sc[is + 0] * (float)q1;
                            yd[l + 32] = d * (float)sc[is + 2] * (float)q2;
                            yd[l + 64] = d * (float)sc[is + 4] * (float)q3;
                            yd[l + 96] = d * (float)sc[is + 6] * (float)q4;
                        }
                    }
                }
                for (int g = 0; g < n_groups; ++g) {
                    const float* wg = wbuf + g * kHs2Group;
                    float ss = 0.0f;
                    for (int i = 0; i < kHs2Group; ++i) ss += wg[i] * wg[i];
                    const float sigma = std::sqrt(ss * (1.0f / (float)kHs2Group));
                    const size_t gidx = (size_t)r * (size_t)n_groups + (size_t)g;
                    const half hsig = __float2half(sigma);
                    uint16_t hbits = 0;
                    std::memcpy(&hbits, &hsig, sizeof(hbits));
                    out_scales[gidx] = hbits;
                    uint32_t words[4] = {0, 0, 0, 0};
                    if (sigma > 0.0f) {
                        const float inv = 1.0f / sigma;
                        for (int w = 0; w < 4; ++w) {
                            uint32_t packed = 0;
                            const float* base = wg + w * 16;
                            for (int k = 0; k < 4; ++k) {
                                for (int b = 0; b < 4; ++b) {
                                    const float v = base[k * 4 + b] * inv;
                                    const uint32_t q = (v < -kHs2LmTh) ? 0u : (v < 0.0f) ? 1u : (v < kHs2LmTh) ? 2u : 3u;
                                    packed |= (q << (b * 8 + k * 2));
                                }
                            }
                            words[w] = packed;
                        }
                    }
                    out_codes[gidx] = make_uint4(words[0], words[1], words[2], words[3]);
                }
            }
        });
    }
    for (auto& th : pool) th.join();
}

// Fallback Q8_0 multi-column draft head kernel (for Q8_0 head models)
template<int NCOLS>
__global__ void __launch_bounds__(256, 4) df2_cuda_q80_head_sm86_kernel(
    const uint8_t* __restrict__ raw_w,
    const Q81Block* __restrict__ x,
    float* __restrict__ y,
    int n_in,
    int n_out) {
    constexpr int kWarps = 8;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * kWarps + warp;
    const int nb = n_in >> 5;
    extern __shared__ __align__(16) uint32_t s_raw[];
    Q81Block* s_x = reinterpret_cast<Q81Block*>(s_raw);
    const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x);
    const int total_u32 = NCOLS * nb * 9;
    for (int i = tid; i < total_u32; i += 256) s_raw[i] = x_u32[i];
    __syncthreads();
    if (row >= n_out) return;

    const uint8_t* row_ptr = raw_w + (size_t)row * (size_t)nb * 34;
    float acc[NCOLS];
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) acc[j] = 0.0f;

    for (int b = lane >> 3; b < nb; b += 4) {
        const uint8_t* blk = row_ptr + (size_t)b * 34;
        uint16_t d16;
        std::memcpy(&d16, blk, 2);
        const float dw = __half2float(__ushort_as_half(d16));
        const int sub = lane & 7;
        int w4;
        std::memcpy(&w4, blk + 2 + sub * 4, 4);
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            const Q81Block& xb = s_x[j * nb + b];
            const int x4 = reinterpret_cast<const int*>(xb.qs)[sub];
            acc[j] += dw * __low2float(xb.ds) * (float)__dp4a(w4, x4, 0);
        }
    }
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
        float v = acc[j];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        if (lane == 0) y[(size_t)j * (size_t)n_out + row] = v;
    }
}

// Fallback BF16 multi-column draft head kernel
template<int NCOLS>
__global__ void __launch_bounds__(256, 4) df2_cuda_bf16_head_sm86_kernel(
    const __nv_bfloat16* __restrict__ w,
    const float* __restrict__ fn,
    float* __restrict__ y,
    int n_in,
    int n_out) {
    constexpr int kWarps = 8;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * kWarps + warp;
    if (row >= n_out) return;
    const __nv_bfloat16* wr = w + (size_t)row * (size_t)n_in;
    float acc[NCOLS];
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) acc[j] = 0.0f;
    for (int k = lane; k < n_in; k += 32) {
        const float wv = __bfloat162float(wr[k]);
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) acc[j] += wv * fn[(size_t)j * (size_t)n_in + k];
    }
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
        float v = acc[j];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        if (lane == 0) y[(size_t)j * (size_t)n_out + row] = v;
    }
}

using TensorMeta = strata::core::Df2CudaTensorMeta;

struct MatDesc {
    const void* ptr = nullptr;
    int rows = 0;
    int cols = 0;
    bool q4 = false;
};

struct LayerPtrs {
    cudaEvent_t ctx_ready{};
    float *kring{}, *vring{};
    uint16_t *kring16{}, *vring16{};
    MatDesc q_proj, k_proj, v_proj, o_proj;
    MatDesc gate_proj, up_proj, down_proj;
    MatDesc akp, mkp;
    const float* input_ln = nullptr;
    const float* post_ln = nullptr;
    const float* q_norm = nullptr;
    const float* k_norm = nullptr;
    const float* base_a = nullptr;
    const float* base_m = nullptr;
};

struct CudaDf2Engine {
    std::mutex mu;
    int device_id = 0;
    std::string device_name;

    // Pack geometry
    int N = 0, L = 0, NH = 0, NKV = 0, HD = 0, I = 0;
    int window = 2048, group = 16, rank = 256, mask_token = 0;
    int64_t vocab = 0;
    float theta = 1e7f, eps = 1e-6f;
    std::vector<int32_t> taps;
    std::string pack_tap, pack_source;
    bool is_q4 = false;
    bool pred_q4 = false, succ_q4 = false;
    bool enable_fork = true;
    bool enable_causal = false;
    int ndraft = 5;
    int32_t epoch = 1;
    bool bound = false;
    bool launched = false;
    // Any failed submitted operation may have changed only part of the ring
    // or left pinned buffers in use. A new engine is required after that.
    bool faulted = false;

    std::vector<TensorMeta> tensors;
    std::unordered_map<std::string_view,size_t> tensor_index;
    uint8_t* blob = nullptr;
    uint64_t vram_bytes = 0;
    uint64_t head_vram_bytes = 0;
    bool bounded_head_stage = false;

    // Resolved pointers inside blob
    MatDesc fc, sel_hidden_proj;
    const float* hidden_norm = nullptr;
    const float* final_norm = nullptr;
    const uint16_t* sel_pred_cb = nullptr;
    const uint16_t* sel_succ_cb = nullptr;
    std::vector<LayerPtrs> layers;

    // Streams & events
    cudaStream_t cs = nullptr;
    cudaStream_t cs2 = nullptr;
    cudaStream_t ctx_copy = nullptr;
    cudaEvent_t ctx_copy_done[2]{};
    cudaEvent_t ctx_consumed[2]{};
    cudaEvent_t ev_fork = nullptr;
    cudaEvent_t ev_join = nullptr;
    cudaEvent_t ev_hs[2] = {};

    // Owning bases for optional exact coalesced DMA.
    strata::core::Df2RelayPacket relay_layout{};
    uint8_t* d_relay_in = nullptr;
    uint8_t* h_relay_in = nullptr;
    uint8_t* d_relay_out = nullptr;
    uint8_t* h_relay_out = nullptr;
    bool packed_relay = false;
    bool topk_sorted_merge = false;
    bool topk_lane_winners = false;
    bool reuse_masks = false, reuse_selector = false, terminal_prefix = false, skip_rope_gap = false;
    bool context_pipe = false;
    bool exact_bf16_taps=false;
    uint64_t exact_bf16_tiles=0, scanned_tap_tiles=0, context_h2d_bytes=0;
    bool skip_empty_attn = false, general_tc_attn = false, bf16_ring = false;
    bool live_work = false, compact_workspace = false;
    bool epoch_uploaded = false;


    // Device workspaces
    int32_t* d_meta = nullptr;
    float* d_taps = nullptr;          // [kRows][n_taps * N]
    float* d_anchor_emb = nullptr;    // [N]
    float* d_mask_emb = nullptr;      // [N]
    Q81Block* xq = nullptr;           // [kDrafts][N/32]
    uint8_t* xqp = nullptr;           // [5 * N * 8 + 4096]
    float* xdp = nullptr;
    uint8_t* xqc = nullptr;
    float* xdc = nullptr;
    double* rope_inv = nullptr;       // [64]
    float* rt_ctx = nullptr;          // [2 * kRows * 128]
    float* rt_blk = nullptr;          // rt_ctx + kRows * 128
    float* fcy = nullptr;
    float* kc = nullptr;
    float* vc = nullptr;
    float* block_owner = nullptr;
    bool block_arena=false,mask_prefix=false;
    float* h = nullptr;
    float* xn = nullptr;
    float* dyn = nullptr;
    float* q = nullptr;
    float* qn = nullptr;
    float* k = nullptr;
    float* v = nullptr;
    float* kblk = nullptr;
    float* o = nullptr;
    float* gate = nullptr;
    float* up = nullptr;
    float* mlp = nullptr;
    float* part = nullptr;
    float* fn = nullptr;
    float* topval = nullptr;
    int32_t* toptok = nullptr;
    float* hsel = nullptr;
    uint32_t* topscratch = nullptr;
    int32_t* d_out_tok = nullptr;     // [16]
    float* d_out_prob = nullptr;      // [16]
    int64_t* tag = nullptr;

    // Batched context buffers (kCtxBatchRows = 64)
    float* d_ctx_taps[2] = {nullptr, nullptr};
    float* h_ctx_taps_pin[2] = {nullptr, nullptr};
    uint8_t* d_ctx_xqc = nullptr;
    float* d_ctx_xdc = nullptr;
    float* d_ctx_fcy = nullptr;
    float* d_ctx_kc = nullptr;
    float* d_ctx_vc = nullptr;
    int32_t* d_ctx_pos = nullptr;
    float* d_ctx_rt = nullptr;

    // Draft head on RTX 3060
    int32_t head_type = -1;
    int64_t n_dvocab = 0;
    void* head_raw_or_packed = nullptr;
    const int* head_q6_ql = nullptr;
    const int* head_q6_qh = nullptr;
    const int8_t* head_q6_sc = nullptr;
    const half* head_q6_d = nullptr;
    int32_t* d_vocab = nullptr;
    float* logits = nullptr;

    // Optional zero-LUT 2-bit screened draft head + Q6_K Top-256 rescore (STRATA_DF2_HEAD_SCREEN_2BIT=1|2)
    bool use_hs2 = false;
    int hs2_blocks_p1 = 0;
    uint4* d_hs2_codes = nullptr;
    uint16_t* d_hs2_scales = nullptr;
    float* d_hs2_cand_scores = nullptr;
    int32_t* d_hs2_cand_ids = nullptr;
    int32_t* d_hs2_top_ids = nullptr;
    float* d_hs2_top_scores = nullptr;

    // Strictly cudaHostAlloc pinned staging (ZERO cudaHostRegisterMapped!)
    int32_t* h_meta_pin = nullptr;    // [32]
    float* h_taps_pin = nullptr;      // [kRows * max_taps * N]
    float* h_emb_pin = nullptr;       // [N]
    int32_t* h_out_tok_pin = nullptr; // [16]
    float* h_out_prob_pin = nullptr;  // [16]

    // Pre-captured CUDA Graphs for n_new = 1..kRows
    cudaGraphExec_t exec[kRows + 1] = {};
    strata::kernels::Df2GraphSlots graph_slots{};
    bool demand_graph=false;
    uint64_t captures=0;
    int pending_new=0;
    StrataDf2CudaExecution last{};

    // Telemetry
    uint64_t draft_calls = 0;
    uint64_t ctx_calls = 0;
    uint64_t ctx_rows = 0;
    double draft_total_ms = 0.0;
    double ctx_total_ms = 0.0;
    std::chrono::steady_clock::time_point launch_t0{};

    const TensorMeta* find_tensor(const std::string& name) const {
        auto it=tensor_index.find(name);
        return it==tensor_index.end()?nullptr:&tensors[it->second];
    }

    MatDesc resolve_mat(const std::string& name, bool& ok, std::string& err) const {
        const TensorMeta* t = find_tensor(name);
        if (!t) { ok = false; err = "cuda_df2: missing tensor " + name; return {}; }
        return MatDesc{blob + t->off, (int)t->rows, (int)t->cols, t->is_q4()};
    }

    const float* resolve_f32(const std::string& name, bool& ok, std::string& err) const {
        const TensorMeta* t = find_tensor(name);
        if (!t) { ok = false; err = "cuda_df2: missing f32 tensor " + name; return nullptr; }
        return reinterpret_cast<const float*>(blob + t->off);
    }

    void destroy_graphs() {
        graph_slots={};
        for (int i = 0; i <= kRows; ++i) {
            if (exec[i]) {
                (void)cudaGraphExecDestroy(exec[i]);
                exec[i] = nullptr;
            }
        }
    }

    template<class Mark>
    bool launch_draft_head_and_topk(cudaStream_t s,Mark& mark) const {
        if (use_hs2) {
            const int n_cand = hs2_blocks_p1 * kHs2CandsPerBlock;
            switch (ndraft) {
                case 1: hs2_p1_launch<1>(live_work,hs2_blocks_p1,s,d_hs2_codes,d_hs2_scales,xq,d_hs2_cand_scores,d_hs2_cand_ids,(int)n_dvocab); break;
                case 2: hs2_p1_launch<2>(live_work,hs2_blocks_p1,s,d_hs2_codes,d_hs2_scales,xq,d_hs2_cand_scores,d_hs2_cand_ids,(int)n_dvocab); break;
                case 3: hs2_p1_launch<3>(live_work,hs2_blocks_p1,s,d_hs2_codes,d_hs2_scales,xq,d_hs2_cand_scores,d_hs2_cand_ids,(int)n_dvocab); break;
                case 4: hs2_p1_launch<4>(live_work,hs2_blocks_p1,s,d_hs2_codes,d_hs2_scales,xq,d_hs2_cand_scores,d_hs2_cand_ids,(int)n_dvocab); break;
                case 5: hs2_p1_launch<5>(live_work,hs2_blocks_p1,s,d_hs2_codes,d_hs2_scales,xq,d_hs2_cand_scores,d_hs2_cand_ids,(int)n_dvocab); break;
                case 6: hs2_p1_launch<6>(live_work,hs2_blocks_p1,s,d_hs2_codes,d_hs2_scales,xq,d_hs2_cand_scores,d_hs2_cand_ids,(int)n_dvocab); break;
                default: hs2_p1_launch<7>(live_work,hs2_blocks_p1,s,d_hs2_codes,d_hs2_scales,xq,d_hs2_cand_scores,d_hs2_cand_ids,(int)n_dvocab); break;
            }
            df2_cuda_hs2_bucket256_sm86_kernel<<<ndraft, 256, 0, s>>>(d_hs2_cand_scores, d_hs2_cand_ids, d_hs2_top_ids, n_cand);
            df2_cuda_hs2_rescore_q6k_sm86_kernel<<<dim3(kHs2Buckets, (unsigned)ndraft), 32, 0, s>>>(
                head_q6_ql, head_q6_qh, head_q6_sc, head_q6_d, xq, d_hs2_top_ids, d_hs2_top_scores, N);
            df2_cuda_hs2_topk16_sm86_kernel<<<ndraft, 256, 0, s>>>(d_hs2_top_scores, d_hs2_top_ids, d_vocab, topval, toptok);
            return mark(5) && mark(6);
        }
        launch_draft_head(s);
        if(!mark(5))return false;
        strata::kernels::df2_topk_sm86(logits, (int)n_dvocab, d_vocab, ndraft, topscratch, topval, toptok, s, topk_lane_winners, topk_sorted_merge,live_work);
        return mark(6);
    }

    void launch_draft_head(cudaStream_t s) const {
        if (head_type == 14) {
            const int blocks = (int)((n_dvocab + 15) / 16);
            const size_t sh = (size_t)ndraft * (size_t)(N >> 5) * sizeof(Q81Block);
            switch (ndraft) {
                case 1: df2_cuda_q6k_head_sm86_kernel<1><<<blocks, 256, sh, s>>>(head_q6_ql, head_q6_qh, head_q6_sc, head_q6_d, xq, logits, N, (int)n_dvocab); break;
                case 2: df2_cuda_q6k_head_sm86_kernel<2><<<blocks, 256, sh, s>>>(head_q6_ql, head_q6_qh, head_q6_sc, head_q6_d, xq, logits, N, (int)n_dvocab); break;
                case 3: df2_cuda_q6k_head_sm86_kernel<3><<<blocks, 256, sh, s>>>(head_q6_ql, head_q6_qh, head_q6_sc, head_q6_d, xq, logits, N, (int)n_dvocab); break;
                case 4: df2_cuda_q6k_head_sm86_kernel<4><<<blocks, 256, sh, s>>>(head_q6_ql, head_q6_qh, head_q6_sc, head_q6_d, xq, logits, N, (int)n_dvocab); break;
                case 5: df2_cuda_q6k_head_sm86_kernel<5><<<blocks, 256, sh, s>>>(head_q6_ql, head_q6_qh, head_q6_sc, head_q6_d, xq, logits, N, (int)n_dvocab); break;
                case 6: df2_cuda_q6k_head_sm86_kernel<6><<<blocks, 256, sh, s>>>(head_q6_ql, head_q6_qh, head_q6_sc, head_q6_d, xq, logits, N, (int)n_dvocab); break;
                default: df2_cuda_q6k_head_sm86_kernel<7><<<blocks, 256, sh, s>>>(head_q6_ql, head_q6_qh, head_q6_sc, head_q6_d, xq, logits, N, (int)n_dvocab); break;
            }
        } else if (head_type == 8) {
            const int blocks = (int)((n_dvocab + 7) / 8);
            const size_t sh = (size_t)ndraft * (size_t)(N >> 5) * sizeof(Q81Block);
            const uint8_t* w = reinterpret_cast<const uint8_t*>(head_raw_or_packed);
            switch (ndraft) {
                case 1: df2_cuda_q80_head_sm86_kernel<1><<<blocks, 256, sh, s>>>(w, xq, logits, N, (int)n_dvocab); break;
                case 2: df2_cuda_q80_head_sm86_kernel<2><<<blocks, 256, sh, s>>>(w, xq, logits, N, (int)n_dvocab); break;
                case 3: df2_cuda_q80_head_sm86_kernel<3><<<blocks, 256, sh, s>>>(w, xq, logits, N, (int)n_dvocab); break;
                case 4: df2_cuda_q80_head_sm86_kernel<4><<<blocks, 256, sh, s>>>(w, xq, logits, N, (int)n_dvocab); break;
                case 5: df2_cuda_q80_head_sm86_kernel<5><<<blocks, 256, sh, s>>>(w, xq, logits, N, (int)n_dvocab); break;
                case 6: df2_cuda_q80_head_sm86_kernel<6><<<blocks, 256, sh, s>>>(w, xq, logits, N, (int)n_dvocab); break;
                default: df2_cuda_q80_head_sm86_kernel<7><<<blocks, 256, sh, s>>>(w, xq, logits, N, (int)n_dvocab); break;
            }
        } else {
            const int blocks = (int)((n_dvocab + 7) / 8);
            const __nv_bfloat16* w = reinterpret_cast<const __nv_bfloat16*>(head_raw_or_packed);
            switch (ndraft) {
                case 1: df2_cuda_bf16_head_sm86_kernel<1><<<blocks, 256, 0, s>>>(w, fn + N, logits, N, (int)n_dvocab); break;
                case 2: df2_cuda_bf16_head_sm86_kernel<2><<<blocks, 256, 0, s>>>(w, fn + N, logits, N, (int)n_dvocab); break;
                case 3: df2_cuda_bf16_head_sm86_kernel<3><<<blocks, 256, 0, s>>>(w, fn + N, logits, N, (int)n_dvocab); break;
                case 4: df2_cuda_bf16_head_sm86_kernel<4><<<blocks, 256, 0, s>>>(w, fn + N, logits, N, (int)n_dvocab); break;
                case 5: df2_cuda_bf16_head_sm86_kernel<5><<<blocks, 256, 0, s>>>(w, fn + N, logits, N, (int)n_dvocab); break;
                case 6: df2_cuda_bf16_head_sm86_kernel<6><<<blocks, 256, 0, s>>>(w, fn + N, logits, N, (int)n_dvocab); break;
                default: df2_cuda_bf16_head_sm86_kernel<7><<<blocks, 256, 0, s>>>(w, fn + N, logits, N, (int)n_dvocab); break;
            }
        }
    }

    static void gemm1(const MatDesc& m, float* y, int ncols, cudaStream_t s, const uint8_t* xq_p, const float* xd_p) {
        strata::kernels::Df2Mat dm{m.ptr, y, m.rows, m.q4};
        strata::kernels::df2_gemm(&dm, 1, xq_p, xd_p, m.cols, ncols, s);
    }
    static void gemm2(const MatDesc& a, const MatDesc& b, float* ya, float* yb, int ncols, cudaStream_t s, const uint8_t* xq_p, const float* xd_p) {
        strata::kernels::Df2Mat dm[2] = {{a.ptr, ya, a.rows, a.q4}, {b.ptr, yb, b.rows, b.q4}};
        strata::kernels::df2_dispatch_wire_groups(dm,2,[&](const auto* group,int count) {
            strata::kernels::df2_gemm(group,count,xq_p,xd_p,a.cols,ncols,s);
        });
    }
    static void gemm3(const MatDesc& a, const MatDesc& b, const MatDesc& c, float* ya, float* yb, float* yc, int ncols, cudaStream_t s, const uint8_t* xq_p, const float* xd_p) {
        strata::kernels::Df2Mat dm[3] = {{a.ptr, ya, a.rows, a.q4}, {b.ptr, yb, b.rows, b.q4}, {c.ptr, yc, c.rows, c.q4}};
        strata::kernels::df2_dispatch_wire_groups(dm,3,[&](const auto* group,int count) {
            strata::kernels::df2_gemm(group,count,xq_p,xd_p,a.cols,ncols,s);
        });
    }

    void stage_positions(int64_t pos,int rows,int anchor) {
        for(int i=0;i<kRows;++i){
            h_meta_pin[i]=int32_t(pos+std::min(i,rows-1));
            h_meta_pin[kRows+i]=int32_t(pos+rows+i);
        }
        h_meta_pin[16]=anchor; h_meta_pin[17]=int32_t(pos+rows); h_meta_pin[18]=epoch;
    }
    void stage_features(const float* new_taps,int rows,const float* anchor) {
        std::memcpy(h_taps_pin,new_taps,size_t(rows)*taps.size()*N*sizeof(float));
        std::memcpy(h_emb_pin,anchor,size_t(N)*sizeof(float));
    }
    bool copy_draft_inputs(int n_new) const {
        if (packed_relay) {
            const size_t bytes = relay_layout.live_bytes(n_new);
            return bytes && cudaMemcpyAsync(d_relay_in, h_relay_in, bytes,
                cudaMemcpyHostToDevice, cs) == cudaSuccess;
        }
        return cudaMemcpyAsync(d_meta, h_meta_pin, 32*sizeof(int32_t), cudaMemcpyHostToDevice, cs) == cudaSuccess &&
               cudaMemcpyAsync(d_taps, h_taps_pin, (size_t)n_new*taps.size()*N*sizeof(float), cudaMemcpyHostToDevice, cs) == cudaSuccess &&
               cudaMemcpyAsync(d_anchor_emb, h_emb_pin, (size_t)N*sizeof(float), cudaMemcpyHostToDevice, cs) == cudaSuccess;
    }
    bool copy_draft_outputs() const {
        const size_t live=live_work ? size_t(ndraft) : size_t(kDrafts);
        if (packed_relay)
            return cudaMemcpyAsync(h_relay_out, d_relay_out, kDrafts*sizeof(int32_t)+live*sizeof(float),
                cudaMemcpyDeviceToHost, cs) == cudaSuccess;
        return cudaMemcpyAsync(h_out_tok_pin, d_out_tok, live*sizeof(int32_t), cudaMemcpyDeviceToHost, cs) == cudaSuccess &&
               cudaMemcpyAsync(h_out_prob_pin, d_out_prob, live*sizeof(float), cudaMemcpyDeviceToHost, cs) == cudaSuccess;
    }

    strata::kernels::Df2Sm86WorkPlan work_plan() const {
        return strata::kernels::Df2Sm86WorkPlan::make(N,sel_hidden_proj.cols,ndraft,enable_causal,
                                                     reuse_masks,reuse_selector,terminal_prefix);
    }
    void draft_rope(int n_new) {
        if (skip_rope_gap && n_new<kRows)
            strata::kernels::df2_rope_table_inv_sm86_live(d_meta,n_new,rope_inv,rt_ctx,cs);
        else
            strata::kernels::df2_rope_table_inv(d_meta,16,rope_inv,rt_ctx,cs);
    }
    void write_kv(int layer,const float* k_in,const float* v_in,const int32_t* pos,
                  const float* rope,int rows,cudaStream_t stream,int64_t* tag_out) {
        const auto* norm=layers[layer].k_norm;
        if (bf16_ring)
            strata::kernels::df2_kv_ring_sm86_bf16(k_in,v_in,norm,pos,rope,layers[layer].kring16,layers[layer].vring16,kRing,rows,NKV,eps,stream,tag_out,d_meta+18);
        else
            strata::kernels::df2_kv_ring(k_in,v_in,norm,pos,rope,layers[layer].kring,layers[layer].vring,kRing,rows,NKV,eps,stream,tag_out,d_meta+18);
    }
    bool block_forward(bool use_fork,std::string& err) {
        using namespace strata::kernels;
        // 4. Block forward pass (B = 8 rows: anchor + 7 masks)
        const auto p = work_plan();
        const int vec_n = N >> 2;
        if (p.mask_reuse) {
            df2_cuda_fill_embed_kernel<true><<<(vec_n + 255) / 256, 256, 0, cs>>>(d_anchor_emb,d_mask_emb,h,N);
            df2_mask_rms_quant_sm86(h,layers[0].input_ln,xn,N,eps,xqp,xdp,cs);
        } else {
            df2_cuda_fill_embed_kernel<false><<<(vec_n + 255) / 256, 256, 0, cs>>>(d_anchor_emb,d_mask_emb,h,N);
            df2_rms_quant(h,layers[0].input_ln,xn,kRows,N,eps,xqp,xdp,cs);
        }
        const int dyn_cols = 4 * (N / group);
        const int dyn_half = dyn_cols / 2;
        for (int l = 0; l < L; ++l) {
            const auto& lp = layers[l];
            const bool front=mask_prefix && l==0;
            const int unique=front?Df2MaskPrefix::unique:kRows;
            gemm1(lp.akp, dyn, unique, cs, xqp, xdp);
            df2_conv_quant(xn, dyn, dyn_cols, lp.base_a, unique, N, group, xqp, xdp, cs);
            gemm3(lp.q_proj, lp.k_proj, lp.v_proj, q, k, v, unique, cs, xqp, xdp);
            if(front){
                const int nq=lp.q_proj.rows/4,nk=lp.k_proj.rows/4,nd=dyn_cols/4;
                const unsigned gx=unsigned((nq+2*nk+nd/2+127)/128);
                df2_expand_mask_prefix<<<dim3(gx,kRows-Df2MaskPrefix::unique),128,0,cs>>>(q,k,v,dyn,nq,nk,nd);
            }
            df2_norm_rope_qk(q, k, lp.q_norm, lp.k_norm, rt_blk, qn, kblk, kRows, NH, NKV, eps, cs);
            if (use_fork) {
                if (cudaStreamWaitEvent(cs, layers[l].ctx_ready, 0) != cudaSuccess) {
                    err = "cuda_df2: wait ctx layer event failed";
                    return false;
                }
            }
            const bool last = l+1==L;
            const int live = last ? p.terminal_live : kRows;
            // Keep every Q/K/V. Only the
            // terminal layer has no consumer of discarded query outputs.
            if (bf16_ring)
                df2_attention_sm86_bf16(qn,layers[l].kring16,layers[l].vring16,kblk,v,d_meta+17,kRing,window,part,xqp,xdp,cs,
                          tag,d_meta+18,NH,NKV,enable_causal,live,skip_empty_attn,general_tc_attn,compact_workspace);
            else
                df2_attention_sm86(qn, layers[l].kring, layers[l].vring, kblk, v, d_meta + 17, kRing, window, part, xqp, xdp, cs,
                              tag, d_meta + 18, NH, NKV, enable_causal, live, skip_empty_attn, general_tc_attn, compact_workspace);
            const int project_rows=live_work && last?ndraft+1:kRows;
            gemm1(lp.o_proj, o, project_rows, cs, xqp, xdp);
            df2_conv_rms_quant(o, dyn + dyn_half, dyn_cols, lp.base_a + 2 * N, h, lp.post_ln, xn, live_work && last?project_rows:live, N, group, eps, xqp, xdp, cs);
            gemm1(lp.mkp, dyn, project_rows, cs, xqp, xdp);
            df2_conv_quant(xn, dyn, dyn_cols, lp.base_m, live_work && last?project_rows:live, N, group, xqp, xdp, cs);
            gemm2(lp.gate_proj, lp.up_proj, gate, up, project_rows, cs, xqp, xdp);
            df2_swiglu_quant(gate, up, live_work && last?project_rows:live, I, xqp, xdp, cs);
            gemm1(lp.down_proj, mlp, project_rows, cs, xqp, xdp);
            const float* next_gamma = last ? final_norm : layers[l + 1].input_ln;
            if(last && live_work) {
                // No layer reads terminal h and there is no anchor output.
                // The selector either reads the produced planar rows or
                // explicitly requantizes fn using its existing route.
                df2_final_rms_sm86(mlp,dyn+dyn_half,dyn_cols,lp.base_m+2*N,h,next_gamma,fn,
                                   ndraft,N,group,eps,p.selector_offset?xqp:nullptr,p.selector_offset?xdp:nullptr,cs);
            } else df2_conv_rms_quant(mlp, dyn + dyn_half, dyn_cols, lp.base_m + 2 * N, h, next_gamma,
                               last ? fn : xn, last ? p.terminal_rows : kRows, N, group, eps, xqp, xdp, cs,
                               last ? p.terminal_begin : 0);
        }

        if (cudaGetLastError()!=cudaSuccess) {
            err = "cuda_df2: block forward kernel launch failed";
            return false;
        }
        return true;
    }
    int prepare_draft_head_inputs() {
        const int total_q8_blks=ndraft*(N>>5);
        if (!live_work)
            df2_cuda_quant_q8_1_kernel<0><<<(total_q8_blks+7)/8,256,0,cs>>>(fn+N,xq,N,ndraft);
        else if(use_hs2)
            df2_cuda_quant_q8_1_kernel<1><<<(total_q8_blks+7)/8,256,0,cs>>>(fn+N,xq,N,ndraft);
        else if(head_type!=30)
            df2_cuda_quant_q8_1_kernel<2><<<(total_q8_blks+7)/8,256,0,cs>>>(fn+N,xq,N,ndraft);
        const int offset=work_plan().selector_offset;
        if (!offset) strata::kernels::df2_quant_rows(fn+N,N,ndraft,xqp,xdp,cs);
        return offset;
    }

    // Measurement marks are no-ops at capture, real serial CUDA events
    // in the stage profiler. Keep operation selection and wire bytes shared.
    template<class Mark>
    bool record_draft_pipeline(int n_new, bool use_fork, std::string& err,Mark mark) {
        using namespace strata::kernels;
        const size_t tap_n = taps.size() * (size_t)N;

        // 1. DMA metadata + taps + anchor embedding into device memory
        if (!mark(0) || !copy_draft_inputs(n_new) || !mark(1)) {
            err = "cuda_df2: H2D staging DMA failed";
            return false;
        }

        // 2. Compute RoPE tables for both context rows [0..7] and block rows [8..15]
        draft_rope(n_new);

        // 3. Optional dual-stream fork: context KV build runs on cs2 in parallel with block front on cs
        if (use_fork) {
            if (cudaEventRecord(ev_fork, cs) != cudaSuccess ||
                cudaStreamWaitEvent(cs2, ev_fork, 0) != cudaSuccess) {
                err = "cuda_df2: fork event failed";
                return false;
            }
        }

        cudaStream_t s_ctx = use_fork ? cs2 : cs;
        df2_quant_rows(d_taps, (int)tap_n, n_new, xqc, xdc, s_ctx);
        gemm1(fc, fcy, n_new, s_ctx, xqc, xdc);
        df2_rms_quant(fcy, hidden_norm, nullptr, n_new, N, eps, xqc, xdc, s_ctx);
        for (int l = 0; l < L; ++l) {
            const auto& lp = layers[l];
            gemm2(lp.k_proj, lp.v_proj, kc, vc, n_new, s_ctx, xqc, xdc);
            const bool first_tag = (l == 0) || (!use_fork && !live_work);
            write_kv(l,kc,vc,d_meta,rt_ctx,n_new,s_ctx,first_tag?tag:nullptr);
            if (cudaGetLastError()!=cudaSuccess) {
                err = "cuda_df2: context KV kernel launch failed";
                return false;
            }
            if (use_fork) {
                if (cudaEventRecord(layers[l].ctx_ready, s_ctx) != cudaSuccess) {
                    err = "cuda_df2: ctx layer event failed";
                    return false;
                }
            }
        }
        if (use_fork && !live_work && cudaEventRecord(ev_join, cs2) != cudaSuccess) {
            err = "cuda_df2: join event failed";
            return false;
        }

        if (!mark(2) || !block_forward(use_fork,err) || !mark(3)) return false;

        // 5. Quantize draft rows 1..ndraft for head + selector
        const int selector_offset=prepare_draft_head_inputs();
        if(!mark(4))return false;
        const auto* sel_q=xqp+selector_offset;
        const auto* sel_d=xdp+selector_offset/32;

        // Run selector projection on cs2 in parallel with 95K draft LM-head + topk on cs
        if (use_fork) {
            if (cudaEventRecord(ev_hs[0], cs)!=cudaSuccess ||
                cudaStreamWaitEvent(cs2, ev_hs[0], 0)!=cudaSuccess) {
                err = "cuda_df2: selector fork event failed";
                return false;
            }
            gemm1(sel_hidden_proj,hsel,ndraft,cs2,sel_q,sel_d);
            if (cudaGetLastError()!=cudaSuccess ||
                cudaEventRecord(ev_hs[1], cs2)!=cudaSuccess) {
                err = "cuda_df2: selector kernel/event failed";
                return false;
            }
        }

        if(!launch_draft_head_and_topk(cs,mark))return false;

        if (use_fork) {
            if (cudaStreamWaitEvent(cs, ev_hs[1], 0)!=cudaSuccess) {
                err = "cuda_df2: selector join event failed";
                return false;
            }
        } else {
            gemm1(sel_hidden_proj,hsel,ndraft,cs,sel_q,sel_d);
        }

        df2_select_sm86(hsel, topval, toptok, sel_pred_cb, sel_succ_cb, rank, ndraft,
                   d_meta + 16, d_out_tok, d_out_prob, cs, pred_q4, succ_q4);

        if (cudaGetLastError()!=cudaSuccess ||
            (use_fork && !live_work && cudaStreamWaitEvent(cs, ev_join, 0)!=cudaSuccess)) {
            err = "cuda_df2: final kernels or stream join failed";
            return false;
        }

        // 6. D2H small outputs (ndraft ints + ndraft floats)
        if (!mark(7) || !copy_draft_outputs() || !mark(8)) {
            err = "cuda_df2: D2H output DMA failed";
            return false;
        }
        return true;
    }

    bool capture_one(int n_new,std::string& err) {
        const bool use_fork=enable_fork && cs2;
        if(exec[n_new]){(void)cudaGraphExecDestroy(exec[n_new]);exec[n_new]=nullptr;}
        if (cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
            err = "cuda_df2: cudaStreamBeginCapture failed";
            destroy_graphs();
            return false;
        }
        bool rec_ok = false;
        try {
            rec_ok = record_draft_pipeline(n_new,use_fork,err,[](int){return true;});
        } catch (const std::exception& e) {
            err = e.what();
        } catch (...) {
            err = "cuda_df2: exception during graph capture";
        }
        cudaGraph_t g = nullptr;
        const cudaError_t ce = cudaStreamEndCapture(cs, &g);
        if (!rec_ok || ce != cudaSuccess || !g) {
            if (g) (void)cudaGraphDestroy(g);
            if (rec_ok) err = std::string("cuda_df2: cudaStreamEndCapture failed: ") + cudaGetErrorString(ce);
            destroy_graphs();
            return false;
        }
        const cudaError_t ie = cudaGraphInstantiate(&exec[n_new], g, nullptr, nullptr, 0);
        (void)cudaGraphDestroy(g);
        if (ie != cudaSuccess) {
            err = std::string("cuda_df2: cudaGraphInstantiate failed: ") + cudaGetErrorString(ie);
            destroy_graphs();
            return false;
        }
        const cudaError_t ue = cudaGraphUpload(exec[n_new], cs);
        if (ue != cudaSuccess) {
            err = std::string("cuda_df2: cudaGraphUpload failed: ") + cudaGetErrorString(ue);
            destroy_graphs();
            return false;
        }
        graph_slots.publish(n_new,ndraft);
        ++captures;
        return true;
    }

    bool capture_graphs(std::string& err) {
        if(demand_graph)return true; // launch captures on demand before staging inputs
        destroy_graphs();
        stage_positions(0,kRows,0);
        for(int n=1;n<=kRows;++n)if(!capture_one(n,err))return false;
        if (cudaStreamSynchronize(cs) != cudaSuccess) {
            err = "cuda_df2: post-capture sync failed";
            destroy_graphs();
            return false;
        }
        return true;
    }
};

template<typename T>
bool dev_alloc(T** ptr, size_t count, uint64_t& vram_bytes) {
    *ptr = nullptr;
    if (count == 0) return true;
    if (count>SIZE_MAX/sizeof(T)) return false;
    const size_t bytes = count * sizeof(T);
    if (bytes>UINT64_MAX-vram_bytes) return false;
    if (cudaMalloc((void**)ptr, bytes) != cudaSuccess) {
        (void)cudaGetLastError();
        *ptr = nullptr;
        return false;
    }
    vram_bytes += bytes;
    return true;
}

template<typename T>
void dev_free(T*& ptr) {
    if (ptr) {
        (void)cudaFree(ptr);
        ptr = nullptr;
    }
}

template<typename T>
void host_free(T*& ptr) {
    if (ptr) {
        (void)cudaFreeHost(ptr);
        ptr = nullptr;
    }
}

void cleanup_engine(CudaDf2Engine* eng) {
    if (!eng) return;
    if(cudaSetDevice(eng->device_id)!=cudaSuccess) {eng->faulted=true;return;}
    bool safe=true;
    for(auto stream : {eng->cs,eng->cs2,eng->ctx_copy})
        if(stream&&cudaStreamSynchronize(stream)!=cudaSuccess)safe=false;
    if(!safe) {
        eng->faulted=true;
        std::fprintf(stderr,"CUDA DFlash2: unable to fence outstanding DMA; resources retained\n");
        return;
    }
    if(eng->ctx_calls)
        std::fprintf(stderr,"[CUDA DF2 TRANSFER] exact_bf16_tiles=%llu scanned_tiles=%llu context_H2D_bytes=%llu\n",
            static_cast<unsigned long long>(eng->exact_bf16_tiles),
            static_cast<unsigned long long>(eng->scanned_tap_tiles),
            static_cast<unsigned long long>(eng->context_h2d_bytes));
    eng->destroy_graphs();

    if (eng->compact_workspace) {
        // Non-owning views. The canonical owners are freed below, also if
        // an allocation failed before views were published.
        eng->xqc=nullptr; eng->xdc=nullptr; eng->rt_ctx=nullptr;
        eng->fcy=nullptr; eng->kc=nullptr; eng->vc=nullptr;
        eng->mlp=nullptr; eng->fn=nullptr;
    }
    dev_free(eng->blob);
    if (eng->packed_relay) dev_free(eng->d_relay_in);
    else {
        dev_free(eng->d_meta);
        dev_free(eng->d_taps);
        dev_free(eng->d_anchor_emb);
    }
    dev_free(eng->d_mask_emb);
    dev_free(eng->xq);
    dev_free(eng->xqp);
    dev_free(eng->xdp);
    dev_free(eng->xqc);
    dev_free(eng->xdc);
    dev_free(eng->rope_inv);
    dev_free(eng->rt_ctx);
    dev_free(eng->fcy);
    dev_free(eng->kc);
    dev_free(eng->vc);
    if (eng->block_arena) {
        eng->q=eng->qn=eng->k=eng->v=eng->kblk=eng->o=eng->gate=eng->up=eng->mlp=nullptr;
        dev_free(eng->block_owner);
    }
    dev_free(eng->h);
    dev_free(eng->xn);
    dev_free(eng->dyn);
    dev_free(eng->q);
    dev_free(eng->qn);
    dev_free(eng->k);
    dev_free(eng->v);
    dev_free(eng->kblk);
    dev_free(eng->o);
    dev_free(eng->gate);
    dev_free(eng->up);
    dev_free(eng->mlp);
    dev_free(eng->part);
    dev_free(eng->fn);
    dev_free(eng->topval);
    dev_free(eng->toptok);
    dev_free(eng->hsel);
    dev_free(eng->topscratch);
    if (eng->packed_relay) dev_free(eng->d_relay_out);
    else { dev_free(eng->d_out_tok); dev_free(eng->d_out_prob); }
    dev_free(eng->tag);
    for (size_t l=0;l<eng->layers.size();++l) {
        dev_free(eng->layers[l].kring);
        dev_free(eng->layers[l].vring);
        dev_free(eng->layers[l].kring16);
        dev_free(eng->layers[l].vring16);
    }
    for (int b = 0; b < 2; ++b) {
        dev_free(eng->d_ctx_taps[b]);
        host_free(eng->h_ctx_taps_pin[b]);
    }
    dev_free(eng->d_ctx_xqc);
    dev_free(eng->d_ctx_xdc);
    dev_free(eng->d_ctx_fcy);
    dev_free(eng->d_ctx_kc);
    dev_free(eng->d_ctx_vc);
    dev_free(eng->d_ctx_pos);
    dev_free(eng->d_ctx_rt);

    dev_free(eng->head_raw_or_packed);
    dev_free(eng->d_vocab);
    dev_free(eng->logits);
    dev_free(eng->d_hs2_codes);
    dev_free(eng->d_hs2_scales);
    dev_free(eng->d_hs2_cand_scores);
    dev_free(eng->d_hs2_cand_ids);
    dev_free(eng->d_hs2_top_ids);
    dev_free(eng->d_hs2_top_scores);

    if (eng->packed_relay) {
        host_free(eng->h_relay_in);
        host_free(eng->h_relay_out);
    } else {
        host_free(eng->h_meta_pin);
        host_free(eng->h_taps_pin);
        host_free(eng->h_emb_pin);
        host_free(eng->h_out_tok_pin);
        host_free(eng->h_out_prob_pin);
    }

    if (eng->ev_fork) (void)cudaEventDestroy(eng->ev_fork);
    if (eng->ev_join) (void)cudaEventDestroy(eng->ev_join);
    for (size_t l=0;l<eng->layers.size();++l) {
        if (eng->layers[l].ctx_ready) (void)cudaEventDestroy(eng->layers[l].ctx_ready);
    }
    for (int i = 0; i < 2; ++i) {
        if (eng->ev_hs[i]) (void)cudaEventDestroy(eng->ev_hs[i]);
    }
    if (eng->cs) (void)cudaStreamDestroy(eng->cs);
    if (eng->cs2) (void)cudaStreamDestroy(eng->cs2);
    for (int s=0;s<2;++s) {
        if (eng->ctx_copy_done[s]) (void)cudaEventDestroy(eng->ctx_copy_done[s]);
        if (eng->ctx_consumed[s]) (void)cudaEventDestroy(eng->ctx_consumed[s]);
    }
    if (eng->ctx_copy) (void)cudaStreamDestroy(eng->ctx_copy);
    delete eng;
}

}  // namespace

extern "C" {

static void* df2_cuda_open_impl(
    const StrataDf2CudaConfig* cfg,
    StrataDf2CudaInfo* out_info,
    char* err_buf,
    size_t err_cap) {
    if (!cfg || !cfg->df2p_path || !cfg->df2p_path[0]) {
        set_err(err_buf, err_cap, "cuda_df2: invalid config / empty df2p_path");
        return nullptr;
    }

    int dev_cnt = 0;
    if (cudaGetDeviceCount(&dev_cnt) != cudaSuccess || dev_cnt <= 0) {
        set_err(err_buf, err_cap, "cuda_df2: no CUDA devices available");
        return nullptr;
    }
    if(!strata::core::df2_cuda_device_ordinal_admitted(cfg->device_id,dev_cnt)) {
        set_err(err_buf,err_cap,"cuda_df2: requested CUDA device ordinal unavailable");
        return nullptr;
    }
    const int dev_id=cfg->device_id;
    if (cudaSetDevice(dev_id) != cudaSuccess) {
        set_err(err_buf, err_cap, "cuda_df2: cudaSetDevice failed");
        return nullptr;
    }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev_id) != cudaSuccess) {
        set_err(err_buf, err_cap, "cuda_df2: cudaGetDeviceProperties failed");
        return nullptr;
    }

    std::FILE* f = std::fopen(cfg->df2p_path, "rb");
    if (!f) {
        set_err(err_buf, err_cap, std::string("cuda_df2: cannot open ") + cfg->df2p_path);
        return nullptr;
    }
    struct FileCloser { std::FILE* f; ~FileCloser() { if (f) std::fclose(f); } } closer{f};

    uint32_t hdr[3] = {};
    if (!fread_full(hdr, sizeof(hdr), f) || std::memcmp(hdr, "DF2P", 4) != 0 || hdr[1] != 1) {
        set_err(err_buf, err_cap, "cuda_df2: not a DF2P v1 pack");
        return nullptr;
    }
    if (hdr[2] == 0 || hdr[2] > (64u << 20)) {
        set_err(err_buf, err_cap, "cuda_df2: invalid DF2P index size");
        return nullptr;
    }
    const uint64_t data_off=12ULL+uint64_t(hdr[2]);
    if(fseeko(f,0,SEEK_END)!=0) {
        set_err(err_buf,err_cap,"cuda_df2: failed determining pack size");
        return nullptr;
    }
    const auto file_end=ftello(f);
    if(file_end<0 || uint64_t(file_end)<data_off || fseeko(f,12,SEEK_SET)!=0) {
        set_err(err_buf,err_cap,"cuda_df2: truncated DF2P index");
        return nullptr;
    }
    std::string index(hdr[2], ' ');
    if (!fread_full(index.data(), hdr[2], f)) {
        set_err(err_buf, err_cap, "cuda_df2: truncated DF2P index");
        return nullptr;
    }

    strata::core::Df2CudaPackIndex metadata;
    std::string parse_error;
    if(!strata::core::parse_df2_cuda_pack_index(index,metadata,parse_error)) {
        set_err(err_buf,err_cap,parse_error);
        return nullptr;
    }
    // Reject impossible payload before allocating engine/workspaces. Drop
    // the possibly large text index now; tensor metadata owns its own names.
    if(metadata.total_blob>uint64_t(file_end)-data_off) {
        set_err(err_buf,err_cap,"cuda_df2: tensor extent exceeds pack file");
        return nullptr;
    }
    std::string{}.swap(index);
    // Every early return and C++ exception destroys partial CUDA ownership
    // exactly once. The public C ABI never propagates an allocation exception.
    std::unique_ptr<CudaDf2Engine,decltype(&cleanup_engine)> owner(new CudaDf2Engine(),cleanup_engine);
    auto* eng=owner.get();
    eng->device_id = dev_id;
    eng->device_name = prop.name;
    const bool is_sm86 = (prop.major == 8 && prop.minor == 6);
    const auto on = [](const char* name) {
        const char* e = std::getenv(name);
        return e && std::strcmp(e, "1") == 0;
    };
    // Wave 4F-D (universal RTX 3060 sm_86 asset): promote verified sm_86 DFlash2 optimizations to default-ON
    // (cut n_new=6 draft 1.844 -> 1.608 ms/r [-12.8%] & context -34%, explicit =0 overrides).
    const auto on_sm86 = [is_sm86](const char* name) {
        const char* e = std::getenv(name);
        if (e && e[0] != '\0') return std::strcmp(e, "1") == 0;
        return is_sm86;
    };
    const char* attn_tc_env = std::getenv("STRATA_DF2_ATTN_TC");
    const bool attn_tc_on = !(attn_tc_env && attn_tc_env[0] == '0');
    eng->topk_sorted_merge = on_sm86("STRATA_CUDA_SM86_DF2_SORTED_MERGE");
    eng->topk_lane_winners = on_sm86("STRATA_CUDA_SM86_DF2_LANE_WINNERS");
    eng->reuse_masks = on_sm86("STRATA_CUDA_SM86_DF2_MASK_REUSE");
    eng->reuse_selector = on_sm86("STRATA_CUDA_SM86_DF2_SELECTOR_REUSE");
    eng->terminal_prefix = on_sm86("STRATA_CUDA_SM86_DF2_TERMINAL_PREFIX");
    eng->skip_rope_gap = on_sm86("STRATA_CUDA_SM86_DF2_LIVE_ROPE");
    eng->live_work=is_sm86 && on("STRATA_CUDA_SM86_DF2_LIVE_WORK");
    eng->demand_graph=is_sm86 && on("STRATA_CUDA_SM86_DF2_DEMAND_GRAPH");
    eng->mask_prefix=is_sm86 && on("STRATA_CUDA_SM86_DF2_MASK_PREFIX");
    eng->block_arena=is_sm86 && on("STRATA_CUDA_SM86_DF2_BLOCK_ARENA");
    eng->compact_workspace=is_sm86 && on("STRATA_CUDA_SM86_DF2_COMPACT_WS");
    eng->context_pipe = on_sm86("STRATA_CUDA_SM86_DF2_CONTEXT_PIPE");
    eng->exact_bf16_taps=on_sm86("STRATA_CUDA_SM86_DF2_EXACT_BF16_TAPS");
    eng->skip_empty_attn = is_sm86 && on_sm86("STRATA_CUDA_SM86_DF2_SKIP_EMPTY_ATTN");
    eng->general_tc_attn = is_sm86 && on_sm86("STRATA_CUDA_SM86_DF2_GENERAL_TC_ATTN");
    eng->bf16_ring = is_sm86 && attn_tc_on && on_sm86("STRATA_CUDA_SM86_DF2_BF16_RING");
    eng->bounded_head_stage = is_sm86 && on("STRATA_CUDA_SM86_DF2_HEAD_STAGE");
    eng->ndraft = std::max(1, std::min(kDrafts, cfg->max_drafts > 0 ? cfg->max_drafts : 5));
    eng->enable_fork = (cfg->enable_fork != 0);
    eng->enable_causal = (cfg->enable_causal != 0);

    const uint64_t total_blob=metadata.total_blob;
    eng->N=metadata.N; eng->L=metadata.L; eng->NH=metadata.NH; eng->NKV=metadata.NKV;
    eng->HD=metadata.HD; eng->I=metadata.I; eng->window=metadata.window; eng->group=metadata.group;
    eng->rank=metadata.rank; eng->mask_token=metadata.mask_token; eng->vocab=metadata.vocab;
    eng->theta=metadata.theta; eng->eps=metadata.eps;
    eng->taps=std::move(metadata.taps); eng->pack_tap=std::move(metadata.tap);
    eng->pack_source=std::move(metadata.source); eng->tensors=std::move(metadata.tensors);

    // Address ordering makes the common contiguous disk region sequential.
    // Index borrows names and is destroyed before the backing strings.
    if(eng->compact_workspace)
        std::sort(eng->tensors.begin(),eng->tensors.end(),[](const auto& a,const auto& b){return a.off<b.off;});
    eng->tensor_index.reserve(eng->tensors.size());
    for(size_t i=0;i<eng->tensors.size();++i) eng->tensor_index.emplace(eng->tensors[i].name,i);
    enum TensorUse : uint8_t {Unused, Raw, Tiled};
    std::vector<uint8_t> used(eng->tensors.size(),Unused);
    auto mark=[&](const TensorMeta* t,TensorUse kind=Raw){if(t)used[size_t(t-eng->tensors.data())]=kind;};
    const auto geom=strata::core::Df2CudaPackGeometry::make(
        eng->N,eng->NH,eng->NKV,eng->HD,eng->I,eng->group,eng->taps.size(),eng->window,eng->vocab,eng->live_work);
    if (eng->tensors.empty() || !geom.valid() || eng->rank!=256 ||
        eng->L<=0 ||
        !std::isfinite(eng->theta) || eng->theta<=0 || !std::isfinite(eng->eps) || eng->eps<=0 ||
        !strata::core::df2_cuda_anchor_valid(eng->mask_token,eng->vocab)) {
        set_err(err_buf, err_cap, "cuda_df2: unsupported DF2P geometry");
        return nullptr;
    }

    // Validate logical tensor contracts before allocating/uploading weights.
    // Tiled GEMM fuses segments sharing one input width and wire type; neither
    // tensor names nor total file extent alone establish safe kernel geometry.
    std::string tensor_error;
    auto matrix=[&](const std::string& name,int rows,int cols) {
        const TensorMeta* t=eng->find_tensor(name);
        mark(t,Tiled);
        if (!t || !strata::core::df2_cuda_pack_matrix(t->dtype,t->rows,t->cols,t->bytes,rows,cols)) {
            tensor_error="cuda_df2: invalid matrix contract "+name;
            return false;
        }
        return true;
    };
    auto f32=[&](const std::string& name,uint64_t count) {
        const TensorMeta* t=eng->find_tensor(name);
        mark(t);
        if (!t || !strata::core::df2_cuda_pack_f32(t->dtype,t->rows,t->cols,t->bytes,count)) {
            tensor_error="cuda_df2: invalid F32 contract "+name;
            return false;
        }
        return true;
    };
    bool contracts=matrix("fc.weight",eng->N,geom.tap_width) &&
        f32("hidden_norm.weight",eng->N) && f32("norm.weight",eng->N) &&
        matrix("candidate_selector.hidden_projection.weight",eng->rank,eng->N);
    const auto* pred=eng->find_tensor("candidate_selector.predecessor_codebook");
    const auto* succ=eng->find_tensor("candidate_selector.successor_codebook");
    mark(pred); mark(succ);
    if (contracts && (!pred || !succ || (!eng->live_work && pred->dtype!=succ->dtype) ||
        !strata::core::df2_cuda_codebook(pred->dtype,pred->rows,pred->cols,pred->bytes,eng->vocab) ||
        !strata::core::df2_cuda_codebook(succ->dtype,succ->rows,succ->cols,succ->bytes,eng->vocab))) {
        contracts=false;
        tensor_error="cuda_df2: incompatible selector codebook contract";
    }
    for (int l=0;l<eng->L && contracts;++l) {
        const std::string p="layers."+std::to_string(l)+".";
        const std::string q=p+"self_attn.q_proj.weight", k=p+"self_attn.k_proj.weight",
                          v=p+"self_attn.v_proj.weight", g=p+"mlp.gate_proj.weight", u=p+"mlp.up_proj.weight";
        contracts=matrix(q,geom.q_width,eng->N) && matrix(k,geom.kv_width,eng->N) &&
            matrix(v,geom.kv_width,eng->N) &&
            matrix(p+"self_attn.o_proj.weight",eng->N,geom.q_width) &&
            matrix(g,eng->I,eng->N) && matrix(u,eng->I,eng->N) &&
            matrix(p+"mlp.down_proj.weight",eng->N,eng->I) &&
            matrix(p+"attention_conv.kernel_projection.weight",geom.dyn_width,eng->N) &&
            matrix(p+"mlp_conv.kernel_projection.weight",geom.dyn_width,eng->N) &&
            f32(p+"input_layernorm.weight",eng->N) && f32(p+"post_attention_layernorm.weight",eng->N) &&
            f32(p+"self_attn.q_norm.weight",eng->HD) && f32(p+"self_attn.k_norm.weight",eng->HD) &&
            f32(p+"attention_conv.base_kernel",uint64_t(4)*eng->N) &&
            f32(p+"mlp_conv.base_kernel",uint64_t(4)*eng->N);
    }
    if (!contracts) {
        set_err(err_buf,err_cap,tensor_error);
        return nullptr;
    }

    // Grow only after validating every per-layer physical tensor.
    eng->layers.resize(size_t(eng->L));

    if (eng->bf16_ring) {
        const char* tc_env=std::getenv("STRATA_DF2_ATTN_TC");
        if (!strata::kernels::df2_bf16_ring_admitted(prop.major,prop.minor,eng->NH,eng->NKV,
                                                      eng->general_tc_attn,!(tc_env && tc_env[0]=='0'))) {
            // A BF16-only fast path is not a model admission gate. Fall
            // back before any ring allocation, never reinterpret packed K/V.
            eng->bf16_ring=false;
        }
    }

    if (cudaStreamCreateWithFlags(&eng->cs, cudaStreamNonBlocking) != cudaSuccess ||
        ((eng->enable_fork || !eng->live_work) &&
         (cudaStreamCreateWithFlags(&eng->cs2, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&eng->ev_fork, cudaEventDisableTiming) != cudaSuccess ||
        (!eng->live_work && cudaEventCreateWithFlags(&eng->ev_join, cudaEventDisableTiming) != cudaSuccess) ||
        cudaEventCreateWithFlags(&eng->ev_hs[0], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&eng->ev_hs[1], cudaEventDisableTiming) != cudaSuccess))) {
        set_err(err_buf, err_cap, "cuda_df2: stream/event creation failed");
        return nullptr;
    }
    for (int l = 0; l < eng->L; ++l) {
        if ((eng->enable_fork || !eng->live_work) && cudaEventCreateWithFlags(&eng->layers[l].ctx_ready, cudaEventDisableTiming) != cudaSuccess) {
            set_err(err_buf, err_cap, "cuda_df2: ctx event creation failed");
            return nullptr;
        }
    }

    if (eng->context_pipe) {
        bool ok=cudaStreamCreateWithFlags(&eng->ctx_copy,cudaStreamNonBlocking)==cudaSuccess;
        for (int s=0;s<2 && ok;++s) {
            ok=cudaEventCreateWithFlags(&eng->ctx_copy_done[s],cudaEventDisableTiming)==cudaSuccess &&
               cudaEventCreateWithFlags(&eng->ctx_consumed[s],cudaEventDisableTiming)==cudaSuccess;
        }
        if (!ok) {
            set_err(err_buf,err_cap,"cuda_df2: context DMA pipeline creation failed");
            return nullptr;
        }
    }

    // The checked parser already validated duplicate names, alignment and
    // sorted extents against one another. Reuse that result for staging sizes.
    const bool bounded_pack_stage=prop.major==8 && prop.minor==6 && on("STRATA_CUDA_SM86_DF2_PACK_STAGE");
    // Only GEMM consumers require a planar Tile8 transform. Codebooks and
    // opaque unused extensions retain their physical bytes regardless of name.
    const auto is_tiled=[&](const TensorMeta& t){return used[size_t(&t-eng->tensors.data())]==Tiled;};
    const auto active=[&](const TensorMeta& t){return !eng->compact_workspace || used[size_t(&t-eng->tensors.data())];};
    uint64_t resident=eng->compact_workspace?0:total_blob;
    uint64_t max_tbytes=0,max_tiled=0,min_tile_group=0;
    std::vector<uint64_t> offsets(eng->tensors.size());
    for(const auto& t:eng->tensors) if(active(t)) {
        auto& off=offsets[size_t(&t-eng->tensors.data())];
        off=t.off;
        if(eng->compact_workspace) {
            // All consumers use <=16-byte vector loads; keep each base 32B aligned.
            if(resident>SIZE_MAX-31 || (off=(resident+31)&~uint64_t(31))>SIZE_MAX-t.bytes) {
                set_err(err_buf,err_cap,"cuda_df2: resident pack extent overflow"); return nullptr;
            }
            resident=off+t.bytes;
        }
        max_tbytes=std::max(max_tbytes,t.bytes);
        if(is_tiled(t)){
            max_tiled=std::max(max_tiled,t.bytes);
            min_tile_group=std::max(min_tile_group,(t.bytes/uint64_t(t.rows))*8);
        }
    }
    // A tuning budget cannot invalidate a physical group: fit at least
    // one independently repackable Tile8 before taking bounded chunks.
    const size_t cap=std::max<uint64_t>(4u<<20,min_tile_group);
    const size_t stage_bytes=bounded_pack_stage?std::min<uint64_t>(max_tbytes,cap):max_tbytes;
    const size_t device_bytes=bounded_pack_stage?std::min<uint64_t>(max_tiled,cap):max_tiled;
    for(const auto& t:eng->tensors) if(active(t) && is_tiled(t) &&
        !strata::kernels::Df2PackTilePlan::make(t.rows,t.cols,t.bytes,t.dtype=="q4_0",device_bytes).chunk_rows) {
        set_err(err_buf,err_cap,"cuda_df2: invalid tiled shape or staging cap for "+t.name);
        return nullptr;
    }

    // Upload pack weights and tile Q8_0 / Q4_0 on RTX 3060. Raw tensors
    // never need device staging. Release both temporary buffers before
    // allocating the inference workspace or the head.
    if (!dev_alloc(&eng->blob, (size_t)resident, eng->vram_bytes)) {
        set_err(err_buf,err_cap,"cuda_df2: OOM allocating weight blob on RTX 3060");
        return nullptr;
    }
    try {
        std::vector<uint8_t> stage(stage_bytes);
        uint8_t* tmp_dev=nullptr;
        if(device_bytes && cudaMalloc((void**)&tmp_dev,device_bytes)!=cudaSuccess) {
            set_err(err_buf,err_cap,"cuda_df2: OOM allocating upload scratch on RTX 3060");
            return nullptr;
        }
        struct TmpGuard {uint8_t* p; cudaStream_t cs; ~TmpGuard(){(void)cudaStreamSynchronize(cs);if(p)(void)cudaFree(p);}} tmp_guard{tmp_dev,eng->cs};
        uint64_t next_file_off=UINT64_MAX;
        for (auto& t : eng->tensors) if(active(t)) {
            const uint64_t dst_off=offsets[size_t(&t-eng->tensors.data())];
            if (next_file_off!=t.off && fseeko(f,(off_t)(data_off+t.off),SEEK_SET)!=0)
                throw std::runtime_error("cuda_df2: failed seeking tensor "+t.name);
            if(is_tiled(t)) {
                const bool q4=t.dtype=="q4_0";
                const auto plan=strata::kernels::Df2PackTilePlan::make(t.rows,t.cols,t.bytes,q4,device_bytes);
                const size_t elems=size_t(t.rows)*size_t(t.cols),scale_base=elems/(q4?2:1);
                for(int64_t first=0;first<t.rows;first+=plan.chunk_rows) {
                    const int64_t rows=std::min<int64_t>(plan.chunk_rows,t.rows-first);
                    const size_t bytes=size_t(rows)*plan.row_bytes;
                    if(!fread_full(stage.data(),bytes,f) ||
                       cudaMemcpyAsync(tmp_dev,stage.data(),bytes,cudaMemcpyHostToDevice,eng->cs)!=cudaSuccess)
                        throw std::runtime_error("cuda_df2: failed reading/uploading tiled tensor "+t.name);
                    auto* qs=eng->blob+dst_off+plan.quant_offset(first);
                    auto* ds=eng->blob+dst_off+scale_base+plan.scale_offset(first);
                    const int64_t count=rows*t.cols/32;
                    if(q4) strata::kernels::df2_q4_tile(tmp_dev,qs,ds,plan.cols,count,eng->cs);
                    else strata::kernels::df2_q8_tile(tmp_dev,qs,ds,plan.cols,count,eng->cs);
                    if(cudaGetLastError()!=cudaSuccess || cudaStreamSynchronize(eng->cs)!=cudaSuccess)
                        throw std::runtime_error("cuda_df2: tiling launch/fence failed for "+t.name);
                }
                if(q4) eng->is_q4=true;
            } else {
                for(uint64_t first=0;first<t.bytes;) {
                    const size_t bytes=std::min<uint64_t>(stage_bytes,t.bytes-first);
                    if(!fread_full(stage.data(),bytes,f) ||
                       cudaMemcpyAsync(eng->blob+dst_off+first,stage.data(),bytes,cudaMemcpyHostToDevice,eng->cs)!=cudaSuccess ||
                       cudaStreamSynchronize(eng->cs)!=cudaSuccess)
                        throw std::runtime_error("cuda_df2: direct upload failed for "+t.name);
                    first+=bytes;
                }
            }
            next_file_off=t.off+t.bytes;
            t.off=dst_off;
        }
    } catch(const std::exception& e) {
        set_err(err_buf,err_cap,e.what()); return nullptr;
    }

    // Resolve all weight pointers
    bool ok_res = true;
    std::string rerr;
    eng->fc = eng->resolve_mat("fc.weight", ok_res, rerr);
    eng->hidden_norm = eng->resolve_f32("hidden_norm.weight", ok_res, rerr);
    eng->final_norm = eng->resolve_f32("norm.weight", ok_res, rerr);
    eng->sel_hidden_proj = eng->resolve_mat("candidate_selector.hidden_projection.weight", ok_res, rerr);
    const TensorMeta* pred_t = eng->find_tensor("candidate_selector.predecessor_codebook");
    const TensorMeta* succ_t = eng->find_tensor("candidate_selector.successor_codebook");
    if (!pred_t || !succ_t) {
        ok_res = false; rerr = "cuda_df2: missing selector codebooks";
    } else {
        eng->sel_pred_cb = reinterpret_cast<const uint16_t*>(eng->blob + pred_t->off);
        eng->sel_succ_cb = reinterpret_cast<const uint16_t*>(eng->blob + succ_t->off);
        eng->pred_q4 = (pred_t->dtype == "q4_0");
        eng->succ_q4 = (succ_t->dtype == "q4_0");
    }
    for (int l = 0; l < eng->L && ok_res; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        auto& lp = eng->layers[l];
        lp.q_proj = eng->resolve_mat(p + "self_attn.q_proj.weight", ok_res, rerr);
        lp.k_proj = eng->resolve_mat(p + "self_attn.k_proj.weight", ok_res, rerr);
        lp.v_proj = eng->resolve_mat(p + "self_attn.v_proj.weight", ok_res, rerr);
        lp.o_proj = eng->resolve_mat(p + "self_attn.o_proj.weight", ok_res, rerr);
        lp.gate_proj = eng->resolve_mat(p + "mlp.gate_proj.weight", ok_res, rerr);
        lp.up_proj = eng->resolve_mat(p + "mlp.up_proj.weight", ok_res, rerr);
        lp.down_proj = eng->resolve_mat(p + "mlp.down_proj.weight", ok_res, rerr);
        lp.akp = eng->resolve_mat(p + "attention_conv.kernel_projection.weight", ok_res, rerr);
        lp.mkp = eng->resolve_mat(p + "mlp_conv.kernel_projection.weight", ok_res, rerr);
        lp.input_ln = eng->resolve_f32(p + "input_layernorm.weight", ok_res, rerr);
        lp.post_ln = eng->resolve_f32(p + "post_attention_layernorm.weight", ok_res, rerr);
        lp.q_norm = eng->resolve_f32(p + "self_attn.q_norm.weight", ok_res, rerr);
        lp.k_norm = eng->resolve_f32(p + "self_attn.k_norm.weight", ok_res, rerr);
        lp.base_a = eng->resolve_f32(p + "attention_conv.base_kernel", ok_res, rerr);
        lp.base_m = eng->resolve_f32(p + "mlp_conv.base_kernel", ok_res, rerr);
    }
    if (!ok_res) {
        set_err(err_buf, err_cap, rerr);
        return nullptr;
    }

    // Runtime kernels use resolved device pointers exclusively.
    decltype(eng->tensor_index){}.swap(eng->tensor_index);
    decltype(eng->tensors){}.swap(eng->tensors);
    // Allocate device workspaces & KV ring
    const size_t N = (size_t)eng->N;
    const size_t tap_n = eng->taps.size() * N;
    const size_t xp_bytes = size_t(geom.block_quant_width)*kRows + 4096;
    const size_t xd_elems = size_t(geom.block_quant_width/32)*kRows + 64;
    const size_t xc_bytes = size_t(geom.context_quant_width)*kRows + 4096;
    const size_t xc_scales = size_t(geom.context_quant_width/32)*kRows + 64;

    const char* packet_flag = std::getenv("STRATA_CUDA_SM86_DF2_PACKET");
    eng->packed_relay = (packet_flag && packet_flag[0] != '\0') ? (std::strcmp(packet_flag, "1") == 0) : is_sm86;
    bool relay_device_ok = false;
    if (eng->packed_relay) {
        eng->relay_layout = strata::core::Df2RelayPacket::compute(N, eng->taps.size(), kRows);
        relay_device_ok = eng->relay_layout.capacity &&
            dev_alloc(&eng->d_relay_in, eng->relay_layout.capacity, eng->vram_bytes) &&
            dev_alloc(&eng->d_relay_out, kDrafts*(sizeof(int32_t)+sizeof(float)), eng->vram_bytes);
        if (relay_device_ok) {
            eng->d_meta = reinterpret_cast<int32_t*>(eng->d_relay_in);
            eng->d_anchor_emb = reinterpret_cast<float*>(eng->d_relay_in + eng->relay_layout.anchor_offset);
            eng->d_taps = reinterpret_cast<float*>(eng->d_relay_in + eng->relay_layout.taps_offset);
            eng->d_out_tok = reinterpret_cast<int32_t*>(eng->d_relay_out);
            eng->d_out_prob = reinterpret_cast<float*>(eng->d_relay_out + kDrafts*sizeof(int32_t));
        }
    } else {
        relay_device_ok =
            dev_alloc(&eng->d_meta, 32, eng->vram_bytes) &&
            dev_alloc(&eng->d_taps, (size_t)kRows * tap_n, eng->vram_bytes) &&
            dev_alloc(&eng->d_anchor_emb, N, eng->vram_bytes) &&
            dev_alloc(&eng->d_out_tok, 16, eng->vram_bytes) &&
            dev_alloc(&eng->d_out_prob, 16, eng->vram_bytes);
    }
    using Arena=strata::kernels::Df2BlockArena;
    const auto arena=Arena::make(kRows,N,geom.q_width,geom.kv_width,eng->I);
    bool ok_alloc = relay_device_ok &&
        (!eng->block_arena || (arena.total && dev_alloc(&eng->block_owner,arena.total,eng->vram_bytes))) &&
        dev_alloc(&eng->d_mask_emb, N, eng->vram_bytes) &&
        dev_alloc(&eng->xq, (size_t)kDrafts * (N / 32) + 64, eng->vram_bytes) &&
        dev_alloc(&eng->xqp, xp_bytes, eng->vram_bytes) &&
        dev_alloc(&eng->xdp, xd_elems, eng->vram_bytes) &&
        (eng->compact_workspace || dev_alloc(&eng->xqc, xc_bytes, eng->vram_bytes)) &&
        (eng->compact_workspace || dev_alloc(&eng->xdc, xc_scales, eng->vram_bytes)) &&
        dev_alloc(&eng->rope_inv, 64, eng->vram_bytes) &&
        (eng->compact_workspace || dev_alloc(&eng->rt_ctx, (size_t)2 * kRows * 128, eng->vram_bytes)) &&
        (eng->compact_workspace || dev_alloc(&eng->fcy, (size_t)kRows * N, eng->vram_bytes)) &&
        (eng->compact_workspace || dev_alloc(&eng->kc, (size_t)kRows * (size_t)eng->NKV * (size_t)eng->HD, eng->vram_bytes)) &&
        (eng->compact_workspace || dev_alloc(&eng->vc, (size_t)kRows * (size_t)eng->NKV * (size_t)eng->HD, eng->vram_bytes)) &&
        dev_alloc(&eng->h, (size_t)kRows * N, eng->vram_bytes) &&
        dev_alloc(&eng->xn, (size_t)kRows * N, eng->vram_bytes) &&
        dev_alloc(&eng->dyn, size_t(kRows)*geom.dyn_width, eng->vram_bytes) &&
        (eng->block_arena || dev_alloc(&eng->q, (size_t)kRows * (size_t)eng->NH * (size_t)eng->HD, eng->vram_bytes)) &&
        (eng->block_arena || dev_alloc(&eng->qn, (size_t)kRows * (size_t)eng->NH * (size_t)eng->HD, eng->vram_bytes)) &&
        (eng->block_arena || dev_alloc(&eng->k, (size_t)kRows * (size_t)eng->NKV * (size_t)eng->HD, eng->vram_bytes)) &&
        (eng->block_arena || dev_alloc(&eng->v, (size_t)kRows * (size_t)eng->NKV * (size_t)eng->HD, eng->vram_bytes)) &&
        (eng->block_arena || dev_alloc(&eng->kblk, (size_t)kRows * (size_t)eng->NKV * (size_t)eng->HD, eng->vram_bytes)) &&
        (eng->block_arena || dev_alloc(&eng->o, (size_t)kRows * N, eng->vram_bytes)) &&
        (eng->block_arena || dev_alloc(&eng->gate, (size_t)kRows * (size_t)eng->I, eng->vram_bytes)) &&
        (eng->block_arena || dev_alloc(&eng->up, (size_t)kRows * (size_t)eng->I, eng->vram_bytes)) &&
        (eng->compact_workspace || eng->block_arena || dev_alloc(&eng->mlp, (size_t)kRows * N, eng->vram_bytes)) &&
        dev_alloc(&eng->part, strata::kernels::df2_part_elems(eng->NH,eng->window,eng->skip_empty_attn,eng->compact_workspace), eng->vram_bytes) &&
        (eng->compact_workspace || dev_alloc(&eng->fn, (size_t)kRows * N, eng->vram_bytes)) &&
        dev_alloc(&eng->topval, (size_t)kDrafts * 16, eng->vram_bytes) &&
        dev_alloc(&eng->toptok, (size_t)kDrafts * 16, eng->vram_bytes) &&
        dev_alloc(&eng->hsel, (size_t)kDrafts * (size_t)eng->rank, eng->vram_bytes) &&
        dev_alloc(&eng->tag, (size_t)kRing, eng->vram_bytes);

    for (int l = 0; l < eng->L && ok_alloc; ++l) {
        const size_t ring_elems=(size_t)kRing*eng->NKV*eng->HD;
        if (eng->bf16_ring)
            ok_alloc=dev_alloc(&eng->layers[l].kring16,ring_elems,eng->vram_bytes) && dev_alloc(&eng->layers[l].vring16,ring_elems,eng->vram_bytes);
        else
            ok_alloc=dev_alloc(&eng->layers[l].kring,ring_elems,eng->vram_bytes) && dev_alloc(&eng->layers[l].vring,ring_elems,eng->vram_bytes);
    }

    // Batched prefill context workspaces (64 rows, double-buffered H2D)
    const size_t ctx_tap_elems = (size_t)kCtxBatchRows * tap_n;
    ok_alloc = ok_alloc &&
        dev_alloc(&eng->d_ctx_taps[0], ctx_tap_elems, eng->vram_bytes) &&
        (!eng->context_pipe || dev_alloc(&eng->d_ctx_taps[1], ctx_tap_elems, eng->vram_bytes)) &&
        dev_alloc(&eng->d_ctx_xqc, (size_t)kCtxBatchRows * tap_n + 4096, eng->vram_bytes) &&
        dev_alloc(&eng->d_ctx_xdc, (size_t)kCtxBatchRows * (tap_n / 32) + 64, eng->vram_bytes) &&
        dev_alloc(&eng->d_ctx_fcy, (size_t)kCtxBatchRows * N, eng->vram_bytes) &&
        dev_alloc(&eng->d_ctx_kc, (size_t)kCtxBatchRows * (size_t)eng->NKV * (size_t)eng->HD, eng->vram_bytes) &&
        dev_alloc(&eng->d_ctx_vc, (size_t)kCtxBatchRows * (size_t)eng->NKV * (size_t)eng->HD, eng->vram_bytes) &&
        dev_alloc(&eng->d_ctx_pos, (size_t)kCtxBatchRows, eng->vram_bytes) &&
        dev_alloc(&eng->d_ctx_rt, (size_t)kCtxBatchRows * 128, eng->vram_bytes);

    // Strictly cudaHostAlloc pinned staging (ZERO cudaHostRegisterMapped!)
    bool relay_host_ok = false;
    if (eng->packed_relay) {
        relay_host_ok = ok_alloc &&
            cudaHostAlloc((void**)&eng->h_relay_in, eng->relay_layout.capacity, cudaHostAllocDefault) == cudaSuccess &&
            cudaHostAlloc((void**)&eng->h_relay_out, kDrafts*(sizeof(int32_t)+sizeof(float)), cudaHostAllocDefault) == cudaSuccess;
        if (relay_host_ok) {
            std::memset(eng->h_relay_in, 0, eng->relay_layout.capacity);
            eng->h_meta_pin = reinterpret_cast<int32_t*>(eng->h_relay_in);
            eng->h_emb_pin = reinterpret_cast<float*>(eng->h_relay_in + eng->relay_layout.anchor_offset);
            eng->h_taps_pin = reinterpret_cast<float*>(eng->h_relay_in + eng->relay_layout.taps_offset);
            eng->h_out_tok_pin = reinterpret_cast<int32_t*>(eng->h_relay_out);
            eng->h_out_prob_pin = reinterpret_cast<float*>(eng->h_relay_out + kDrafts*sizeof(int32_t));
        }
    } else {
        relay_host_ok = cudaHostAlloc((void**)&eng->h_meta_pin, 32 * sizeof(int32_t), cudaHostAllocDefault) == cudaSuccess &&
            cudaHostAlloc((void**)&eng->h_taps_pin, (size_t)kRows * tap_n * sizeof(float), cudaHostAllocDefault) == cudaSuccess &&
            cudaHostAlloc((void**)&eng->h_emb_pin, N * sizeof(float), cudaHostAllocDefault) == cudaSuccess &&
            cudaHostAlloc((void**)&eng->h_out_tok_pin, 16 * sizeof(int32_t), cudaHostAllocDefault) == cudaSuccess &&
            cudaHostAlloc((void**)&eng->h_out_prob_pin, 16 * sizeof(float), cudaHostAllocDefault) == cudaSuccess;
    }
    const bool ok_pin = relay_host_ok &&
        cudaHostAlloc((void**)&eng->h_ctx_taps_pin[0], ctx_tap_elems * sizeof(float), cudaHostAllocDefault) == cudaSuccess &&
        (!eng->context_pipe || cudaHostAlloc((void**)&eng->h_ctx_taps_pin[1], ctx_tap_elems * sizeof(float), cudaHostAllocDefault)==cudaSuccess);

    if (!ok_alloc || !ok_pin) {
        set_err(err_buf, err_cap, "cuda_df2: OOM allocating workspace/pinned buffers on RTX 3060");
        return nullptr;
    }

    if (eng->compact_workspace) {
        // The draft API refuses concurrent context calls/launches and
        // finish synchronizes cs (including its fork). Every borrowed
        // context buffer holds 64 rows vs <=8 draft rows (16 for RoPE).
        eng->xqc=eng->d_ctx_xqc; eng->xdc=eng->d_ctx_xdc;
        eng->fcy=eng->d_ctx_fcy; eng->kc=eng->d_ctx_kc; eng->vc=eng->d_ctx_vc;
        eng->rt_ctx=eng->d_ctx_rt;
        // Same cs only: o is consumed before down_proj writes mlp;
        // last MLP consumes xn before final norm writes fn.
        eng->mlp=eng->o; eng->fn=eng->xn;
    }
    if(eng->block_arena){
        const auto ptr=[&](Arena::Slot k){return eng->block_owner+arena.views[k].offset;};
        eng->q=ptr(Arena::Q); eng->k=ptr(Arena::K); eng->v=ptr(Arena::V);
        eng->qn=ptr(Arena::QN); eng->kblk=ptr(Arena::KBLK); eng->o=ptr(Arena::O);
        eng->gate=ptr(Arena::GATE); eng->up=ptr(Arena::UP); eng->mlp=ptr(Arena::MLP);
    }
    // Split relay DMA includes reserved metadata padding on the legacy path.
    if(!eng->packed_relay)std::fill_n(eng->h_meta_pin,32,0);
    eng->rt_blk = eng->rt_ctx + kRows * 128;
    if (cudaMemsetAsync(eng->rt_ctx,0,size_t(2)*kRows*128*sizeof(float),eng->cs)!=cudaSuccess ||
        cudaMemsetAsync(eng->tag,0xff,size_t(kRing)*sizeof(int64_t),eng->cs)!=cudaSuccess ||
        cudaMemsetAsync(eng->xqp,0,xp_bytes,eng->cs)!=cudaSuccess ||
        cudaMemsetAsync(eng->xdp,0,xd_elems*sizeof(float),eng->cs)!=cudaSuccess ||
        cudaMemsetAsync(eng->xqc,0,xc_bytes,eng->cs)!=cudaSuccess ||
        cudaMemsetAsync(eng->xdc,0,xc_scales*sizeof(float),eng->cs)!=cudaSuccess) {
        set_err(err_buf,err_cap,"cuda_df2: workspace initialization failed");
        return nullptr;
    }
    const size_t ring_bytes=strata::kernels::df2_ring_plane_bytes(kRing,eng->NKV,eng->HD,eng->bf16_ring);
    for (int l = 0; l < eng->L; ++l) {
        void* kp=eng->bf16_ring?static_cast<void*>(eng->layers[l].kring16):eng->layers[l].kring;
        void* vp=eng->bf16_ring?static_cast<void*>(eng->layers[l].vring16):eng->layers[l].vring;
        if (cudaMemsetAsync(kp,0,ring_bytes,eng->cs)!=cudaSuccess || cudaMemsetAsync(vp,0,ring_bytes,eng->cs)!=cudaSuccess) {
            set_err(err_buf,err_cap,"cuda_df2: ring initialization failed");
            return nullptr;
        }
    }
    strata::kernels::df2_rope_inv(eng->theta, eng->rope_inv, eng->cs);
    if (cudaGetLastError()!=cudaSuccess || cudaStreamSynchronize(eng->cs)!=cudaSuccess) {
        set_err(err_buf, err_cap, "cuda_df2: init kernel/fence failed");
        return nullptr;
    }

    if (out_info) {
        std::memset(out_info, 0, sizeof(*out_info));
        out_info->N = eng->N;
        out_info->L = eng->L;
        out_info->NH = eng->NH;
        out_info->NKV = eng->NKV;
        out_info->HD = eng->HD;
        out_info->I = eng->I;
        out_info->window = eng->window;
        out_info->group = eng->group;
        out_info->rank = eng->rank;
        out_info->mask_token = eng->mask_token;
        out_info->vocab = eng->vocab;
        out_info->theta = eng->theta;
        out_info->eps = eng->eps;
        out_info->n_taps = (int32_t)eng->taps.size();
        for (size_t i = 0; i < eng->taps.size() && i < 16; ++i) out_info->taps[i] = eng->taps[i];
        out_info->is_q4 = eng->is_q4 ? 1 : 0;
        out_info->pred_q4 = eng->pred_q4 ? 1 : 0;
        out_info->vram_bytes = eng->vram_bytes;
        std::snprintf(out_info->pack_tap, sizeof(out_info->pack_tap), "%s", eng->pack_tap.c_str());
        std::snprintf(out_info->pack_source, sizeof(out_info->pack_source), "%s", eng->pack_source.c_str());
        std::snprintf(out_info->device_name, sizeof(out_info->device_name), "%s", eng->device_name.c_str());
    }
    return static_cast<void*>(owner.release());
}

void* strata_df2_cuda_open(
    const StrataDf2CudaConfig* cfg, StrataDf2CudaInfo* out_info,
    char* err_buf, size_t err_cap) {
    if(out_info)std::memset(out_info,0,sizeof(*out_info));
    try {
        return df2_cuda_open_impl(cfg,out_info,err_buf,err_cap);
    } catch(const std::exception& e) {
        if(err_buf&&err_cap)std::snprintf(err_buf,err_cap,"cuda_df2: open exception: %s",e.what());
    } catch(...) {
        if(err_buf&&err_cap)std::snprintf(err_buf,err_cap,"cuda_df2: open exception");
    }
    return nullptr;
}

static int df2_cuda_bind_head_impl(
    void* handle,
    int32_t head_type,
    const void* host_head_weights,
    int64_t n_dvocab,
    int64_t row_bytes,
    const int32_t* vocab_ids,
    const float* mask_emb_f32,
    uint64_t* out_vram_bytes,
    char* err_buf,
    size_t err_cap) {
    if (!handle || !host_head_weights || !mask_emb_f32 || n_dvocab <= 0 || row_bytes <= 0) {
        set_err(err_buf, err_cap, "cuda_df2: invalid bind_head arguments");
        return 0;
    }
    if (head_type != 14 && head_type != 8 && head_type != 30) {
        set_err(err_buf, err_cap, "cuda_df2: unsupported draft head type " + std::to_string(head_type));
        return 0;
    }
    auto* eng = static_cast<CudaDf2Engine*>(handle);
    std::lock_guard<std::mutex> lk(eng->mu);
    if (eng->faulted || eng->launched) {
        set_err(err_buf,err_cap,"cuda_df2: cannot rebind faulted engine or while draft launch is pending");
        return 0;
    }
    const size_t expected_row=strata::kernels::df2_head_wire_row_bytes(static_cast<uint32_t>(head_type),eng->N);
    const bool screened=head_type==14 && eng->N==2048 && hs2_env_enabled();
    const auto work=strata::core::Df2CudaHeadWorkspace::make(n_dvocab,screened,eng->bounded_head_stage);
    if (!work.valid() || !expected_row || uint64_t(row_bytes)!=expected_row || n_dvocab>std::numeric_limits<int>::max() ||
        uint64_t(n_dvocab)>std::numeric_limits<size_t>::max()/expected_row ||
        (!eng->live_work && !screened && n_dvocab>strata::kernels::kDf2TopBlocks*strata::kernels::kDf2TopBlockSpan)) {
        set_err(err_buf,err_cap,"cuda_df2: draft head wire or top-k extent mismatch");
        return 0;
    }
    const auto mapping=strata::kernels::df2_vocab_map(n_dvocab,eng->vocab,vocab_ids);
    if (mapping==strata::kernels::Df2VocabMap::invalid) {
        set_err(err_buf,err_cap,"cuda_df2: selector vocabulary or mapped draft token ID mismatch");
        return 0;
    }
    if (eng->head_vram_bytes>eng->vram_bytes) {
        set_err(err_buf,err_cap,"cuda_df2: invalid prior head accounting");
        return 0;
    }
    if (cudaSetDevice(eng->device_id)!=cudaSuccess || (eng->cs && cudaStreamSynchronize(eng->cs)!=cudaSuccess)) {
        eng->bound=false;
        eng->faulted=true;
        set_err(err_buf,err_cap,"cuda_df2: device/fence failed before head bind");
        return 0;
    }
    eng->bound=false;
    eng->last={};
    eng->destroy_graphs();
    dev_free(eng->head_raw_or_packed);
    dev_free(eng->d_vocab);
    dev_free(eng->logits);
    dev_free(eng->topscratch);
    dev_free(eng->d_hs2_codes);
    dev_free(eng->d_hs2_scales);
    dev_free(eng->d_hs2_cand_scores);
    dev_free(eng->d_hs2_cand_ids);
    dev_free(eng->d_hs2_top_ids);
    dev_free(eng->d_hs2_top_scores);
    eng->use_hs2 = false;
    eng->hs2_blocks_p1 = 0;
    eng->head_q6_ql = nullptr;
    eng->head_q6_qh = nullptr;
    eng->head_q6_sc = nullptr;
    eng->head_q6_d = nullptr;
    // Already validated while the previous head still existed.
    (void)strata::kernels::df2_head_uncharge(eng->vram_bytes,eng->head_vram_bytes);
    // Every allocation, including a partially failed bind, is owned by eng
    // and charged once. A subsequent bind frees it before charging again.
    struct HeadAccounting {
        CudaDf2Engine* eng;
        uint64_t base;
        ~HeadAccounting(){eng->head_vram_bytes=eng->vram_bytes-base;}
    } accounting{eng,eng->vram_bytes};
    // Fence even on an early return after the caller-owned host buffers
    // have been queued. No pending copy may survive a failed bind.
    struct BindFence {
        CudaDf2Engine* eng;
        bool done=false;
        ~BindFence(){if(!done && cudaStreamSynchronize(eng->cs)!=cudaSuccess) eng->faulted=true;}
    } fence{eng};

    eng->head_type = head_type;
    eng->n_dvocab = n_dvocab;

    // Upload mask_token FP32 embedding once
    if (cudaMemcpyAsync(eng->d_mask_emb,mask_emb_f32,(size_t)eng->N*sizeof(float),cudaMemcpyHostToDevice,eng->cs) != cudaSuccess) {
        set_err(err_buf, err_cap, "cuda_df2: failed uploading mask_emb");
        return 0;
    }

    // Upload vocab mapping if pruned
    if (vocab_ids && (!eng->live_work || mapping!=strata::kernels::Df2VocabMap::identity)) {
        if (!dev_alloc(&eng->d_vocab, (size_t)n_dvocab, eng->vram_bytes) ||
            cudaMemcpyAsync(eng->d_vocab,vocab_ids,(size_t)n_dvocab*sizeof(int32_t),cudaMemcpyHostToDevice,eng->cs) != cudaSuccess) {
            set_err(err_buf, err_cap, "cuda_df2: failed uploading draft vocab ids");
            return 0;
        }
    }

    // Screened HS2 performs only sparse candidate rescore, never reads
    // the full logits or unscreened TopK partials. Charge those only when live.
    if (!dev_alloc(&eng->logits,work.logits_elems,eng->vram_bytes) ||
        !dev_alloc(&eng->topscratch,work.topk_words,eng->vram_bytes)) {
        set_err(err_buf, err_cap, "cuda_df2: OOM allocating draft logits/top-k scratch");
        return 0;
    }

    const size_t raw_bytes = (size_t)n_dvocab * (size_t)row_bytes;
    if (head_type == 14) {
        // Pack Q6_K on RTX 3060 into 256-byte-aligned planar arrays for 320+ GB/s coalesced access
        const size_t nb = (size_t)(eng->N / 256) * (size_t)n_dvocab;
        if (raw_bytes != nb * sizeof(Q6KBlock)) {
            set_err(err_buf, err_cap, "cuda_df2: Q6_K head byte size mismatch");
            return 0;
        }
        const size_t o_qh = (nb * 128 + 255) & ~size_t(255);
        const size_t o_sc = (o_qh + nb * 64 + 255) & ~size_t(255);
        const size_t o_d = (o_sc + nb * 16 + 255) & ~size_t(255);
        const size_t packed_total = o_d + nb * 2;

        const size_t stage_blocks=strata::kernels::df2_q6_head_stage_blocks(nb,eng->bounded_head_stage);
        uint8_t* raw_dev = nullptr;
        if (cudaMalloc((void**)&raw_dev, stage_blocks*sizeof(Q6KBlock)) != cudaSuccess) {
            set_err(err_buf, err_cap, "cuda_df2: OOM staging raw Q6_K draft head");
            return 0;
        }
        struct RawFree {
            uint8_t* p;
            ~RawFree(){if(p)(void)cudaFree(p);}
            bool release(){if(!p)return true;const auto e=cudaFree(p);if(e==cudaSuccess)p=nullptr;return e==cudaSuccess;}
        } rf{raw_dev};
        uint8_t* packed_dev = nullptr;
        if (!dev_alloc(&packed_dev, packed_total, eng->vram_bytes)) {
            set_err(err_buf, err_cap, "cuda_df2: OOM allocating packed Q6_K draft head");
            return 0;
        }
        eng->head_raw_or_packed = packed_dev;
        eng->head_q6_ql = reinterpret_cast<const int*>(packed_dev);
        eng->head_q6_qh = reinterpret_cast<const int*>(packed_dev + o_qh);
        eng->head_q6_sc = reinterpret_cast<const int8_t*>(packed_dev + o_sc);
        eng->head_q6_d = reinterpret_cast<const half*>(packed_dev + o_d);

        const auto* source=static_cast<const uint8_t*>(host_head_weights);
        // Each block owns independent destination spans. Keep the H2D and
        // repack on the same stream, then fence before reusing raw staging.
        for (size_t first=0;first<nb;first+=stage_blocks) {
            const size_t live=std::min(stage_blocks,nb-first);
            if(cudaMemcpyAsync(raw_dev,source+first*sizeof(Q6KBlock),live*sizeof(Q6KBlock),
                               cudaMemcpyHostToDevice,eng->cs)!=cudaSuccess) {
                set_err(err_buf,err_cap,"cuda_df2: H2D copy failed for Q6_K draft head");
                return 0;
            }
            const unsigned grid=static_cast<unsigned>((live+255)/256);
            df2_cuda_pack_q6k_kernel<<<grid,256,0,eng->cs>>>(
                reinterpret_cast<const Q6KBlock*>(raw_dev),
                reinterpret_cast<int*>(packed_dev)+first*32,
                reinterpret_cast<int*>(packed_dev+o_qh)+first*16,
                reinterpret_cast<int8_t*>(packed_dev+o_sc)+first*16,
                reinterpret_cast<half*>(packed_dev+o_d)+first,live);
            if(cudaGetLastError()!=cudaSuccess || cudaStreamSynchronize(eng->cs)!=cudaSuccess) {
                set_err(err_buf,err_cap,"cuda_df2: pack_q6k kernel failed");
                return 0;
            }
        }
        // The raw temporary is dead, including when screening is enabled.
        // Release before allocating HS2 planes rather than retaining it to scope exit.
        if(!rf.release()) {
            set_err(err_buf,err_cap,"cuda_df2: failed releasing Q6_K staging");
            return 0;
        }
        if (screened) {
            const int n_blocks_p1 = (int)((n_dvocab + kHs2RowsPerBlock - 1) / kHs2RowsPerBlock);
            const size_t n_cand = (size_t)n_blocks_p1 * (size_t)kHs2CandsPerBlock;
            if (!dev_alloc(&eng->d_hs2_codes, work.screen_elems, eng->vram_bytes) ||
                !dev_alloc(&eng->d_hs2_scales, work.screen_elems, eng->vram_bytes) ||
                !dev_alloc(&eng->d_hs2_cand_scores, (size_t)kDrafts * n_cand, eng->vram_bytes) ||
                !dev_alloc(&eng->d_hs2_cand_ids, (size_t)kDrafts * n_cand, eng->vram_bytes) ||
                !dev_alloc(&eng->d_hs2_top_ids, (size_t)kDrafts * kHs2Buckets, eng->vram_bytes) ||
                !dev_alloc(&eng->d_hs2_top_scores, (size_t)kDrafts * kHs2Buckets, eng->vram_bytes)) {
                set_err(err_buf,err_cap,"cuda_df2: OOM allocating screened draft head");
                return 0;
            }
            std::vector<uint4> h_codes;
            std::vector<uint16_t> h_scales;
            const auto* raw=static_cast<const Q6KBlock*>(host_head_weights);
            const size_t raw_row_blocks=size_t(eng->N)/256;
            for(size_t first=0;first<work.vocab;) {
                const auto stage=work.stage(first);
                build_hs2_weights_from_q6k_host(raw+first*raw_row_blocks,eng->N,int(stage.rows),h_codes,h_scales);
                if(h_codes.size()!=stage.elements||h_scales.size()!=stage.elements||
                   cudaMemcpyAsync(eng->d_hs2_codes+stage.element_offset,h_codes.data(),
                                   stage.elements*sizeof(uint4),cudaMemcpyHostToDevice,eng->cs)!=cudaSuccess ||
                   cudaMemcpyAsync(eng->d_hs2_scales+stage.element_offset,h_scales.data(),
                                   stage.elements*sizeof(uint16_t),cudaMemcpyHostToDevice,eng->cs)!=cudaSuccess ||
                   cudaStreamSynchronize(eng->cs)!=cudaSuccess) {
                    // Drain before local staging destruction; a failed drain
                    // quarantines the engine instead of reusing uncertain state.
                    if(cudaStreamSynchronize(eng->cs)!=cudaSuccess)eng->faulted=true;
                    set_err(err_buf,err_cap,"cuda_df2: failed uploading screened draft head");
                    return 0;
                }
                first+=stage.rows;
            }
            eng->hs2_blocks_p1 = n_blocks_p1;
            eng->use_hs2 = true;
            const double hs2_mib = double(work.screen_elems*(sizeof(uint4)+sizeof(uint16_t)))/1048576.0;
            std::fprintf(stderr, "strata dflash2 cuda: 2-bit screened draft head enabled (%lld x %d, +%.1f MiB NV VRAM, K=256 planar Q6_K rescore -> top-16)\n",
                         (long long)n_dvocab, eng->N, hs2_mib);
        }
    } else {
        uint8_t* w_dev = nullptr;
        if (!dev_alloc(&w_dev,raw_bytes,eng->vram_bytes)) {
            set_err(err_buf,err_cap,"cuda_df2: OOM allocating draft head");
            return 0;
        }
        eng->head_raw_or_packed=w_dev;
        if (cudaMemcpyAsync(w_dev,host_head_weights,raw_bytes,cudaMemcpyHostToDevice,eng->cs)!=cudaSuccess) {
            set_err(err_buf, err_cap, "cuda_df2: H2D copy failed for draft head");
            return 0;
        }
    }

    if(cudaStreamSynchronize(eng->cs)!=cudaSuccess) {
        eng->faulted=true;
        set_err(err_buf,err_cap,"cuda_df2: head upload fence failed");
        return 0;
    }
    fence.done=true;
    std::string cerr;
    if (!eng->capture_graphs(cerr)) {
        eng->faulted=true;
        set_err(err_buf, err_cap, cerr);
        return 0;
    }
    eng->bound = true;
    if (out_vram_bytes) *out_vram_bytes = eng->vram_bytes;
    return 1;
}


int strata_df2_cuda_bind_head(
    void* handle, int32_t head_type,const void* host_head_weights,int64_t n_dvocab,
    int64_t row_bytes,const int32_t* vocab_ids,const float* mask_emb_f32,
    uint64_t* out_vram_bytes,char* err_buf,size_t err_cap) {
    if(out_vram_bytes)*out_vram_bytes=0;
    try {
        return df2_cuda_bind_head_impl(handle,head_type,host_head_weights,n_dvocab,row_bytes,
                                      vocab_ids,mask_emb_f32,out_vram_bytes,err_buf,err_cap);
    } catch(const std::exception& e) {
        if(err_buf&&err_cap)std::snprintf(err_buf,err_cap,"cuda_df2: bind exception: %s",e.what());
    } catch(...) {
        if(err_buf&&err_cap)std::snprintf(err_buf,err_cap,"cuda_df2: bind exception");
    }
    return 0;
}

int strata_df2_cuda_set_max_drafts(
    void* handle,
    int32_t max_drafts,
    char* err_buf,
    size_t err_cap) {
    if (!handle) return 0;
    auto* eng = static_cast<CudaDf2Engine*>(handle);
    std::lock_guard<std::mutex> lk(eng->mu);
    if (eng->faulted || eng->launched) {
        set_err(err_buf,err_cap,"cuda_df2: cannot recapture faulted engine or while draft launch is pending");
        return 0;
    }
    const int want = std::max(1, std::min(kDrafts, max_drafts));
    if (want == eng->ndraft) return 1;
    eng->ndraft = want;
    if (!eng->bound) return 1;
    if (cudaSetDevice(eng->device_id)!=cudaSuccess) {
        eng->faulted=true;
        eng->bound=false;
        set_err(err_buf,err_cap,"cuda_df2: recapture set device failed");
        return 0;
    }
    std::string cerr;
    if (!eng->capture_graphs(cerr)) {
        eng->faulted=true;
        eng->bound=false;
        set_err(err_buf, err_cap, cerr);
        return 0;
    }
    return 1;
}

int strata_df2_cuda_context(
    void* handle,
    const float* taps_host,
    int64_t n_rows,
    int64_t pos0,
    char* err_buf,
    size_t err_cap) {
    if (n_rows == 0) return 1;
    if (!handle || !taps_host || n_rows < 0 || pos0 < 0) {
        set_err(err_buf, err_cap, "cuda_df2: invalid context arguments");
        return 0;
    }
    auto* eng = static_cast<CudaDf2Engine*>(handle);
    std::lock_guard<std::mutex> lk(eng->mu);
    if (eng->faulted || eng->launched) {
        set_err(err_buf,err_cap,"cuda_df2: context on faulted engine or while draft launch is pending");
        return 0;
    }
    if (cudaSetDevice(eng->device_id)!=cudaSuccess) {
        set_err(err_buf,err_cap,"cuda_df2: context set device failed");
        return 0;
    }

    const size_t tap_n = eng->taps.size() * (size_t)eng->N;
    if (!tap_n || pos0 > INT32_MAX || n_rows > INT32_MAX-pos0 ||
        static_cast<uint64_t>(n_rows)>SIZE_MAX/sizeof(float)/tap_n) {
        set_err(err_buf,err_cap,"cuda_df2: context position or tap span overflow");
        return 0;
    }
    const auto t0 = std::chrono::steady_clock::now();
    // Upload only the original 2048 committed-window rows. Additional ring
    // slots are rollback slack, not retained deferred taps on the caller.
    int64_t skip = 0;
    if (n_rows > strata::core::kDf2CudaWindowRows) {
        skip = n_rows - strata::core::kDf2CudaWindowRows;
        pos0 += skip;
        n_rows = strata::core::kDf2CudaWindowRows;
    }
    const float* base_taps = taps_host + (size_t)skip * tap_n;

    // Publish epoch in d_meta[18] for df2_kv_ring
    eng->h_meta_pin[18] = eng->epoch;
    const bool publish_epoch=!eng->live_work || !eng->epoch_uploaded;
    if (publish_epoch && cudaMemcpyAsync(eng->d_meta + 18, eng->h_meta_pin + 18, sizeof(int32_t), cudaMemcpyHostToDevice, eng->cs) != cudaSuccess) {
        eng->faulted=true;
        set_err(err_buf, err_cap, "cuda_df2: context epoch DMA failed");
        return 0;
    }

    const bool pipe=eng->context_pipe && n_rows>kCtxBatchRows;
    uint64_t packed_tiles=0,tile_count=0,wire_bytes=publish_epoch?sizeof(int32_t):0;
    auto fail_context=[&](const char* what) {
        // Partial ring writes cannot be rolled back. Quarantine all later
        // launches even if draining the in-flight DMA itself succeeds.
        eng->faulted=true;
        (void)cudaStreamSynchronize(eng->cs);
        if (pipe) (void)cudaStreamSynchronize(eng->ctx_copy);
        set_err(err_buf,err_cap,what);
        return 0;
    };
    try {
        for (int64_t r0=0;r0<n_rows;r0+=kCtxBatchRows) {
            const strata::kernels::Df2ContextSlot step(static_cast<int>(r0/kCtxBatchRows));
            const int slot=pipe?step.slot:0;
            const int m=(int)std::min<int64_t>(kCtxBatchRows,n_rows-r0);
            const size_t bytes=(size_t)m*tap_n*sizeof(float);
            if (pipe) {
                if (step.reused) {
                    // Host slot can be refilled after its DMA completed. Device
                    // slot is independently fenced by its last quantizer read.
                    if (cudaEventSynchronize(eng->ctx_copy_done[slot])!=cudaSuccess ||
                        cudaStreamWaitEvent(eng->ctx_copy,eng->ctx_consumed[slot],0)!=cudaSuccess)
                        return fail_context("cuda_df2: context slot reuse failed");
                }
            } else if (r0>0 && cudaStreamSynchronize(eng->cs)!=cudaSuccess) {
                return fail_context("cuda_df2: context tile sync failed");
            }
            const auto* src=base_taps+(size_t)r0*tap_n;
            bool packed=eng->exact_bf16_taps&&strata::core::df2_pack_exact_bf16_taps(
                src,bytes/sizeof(float),eng->h_ctx_taps_pin[slot]);
            if(!packed)std::memcpy(eng->h_ctx_taps_pin[slot],src,bytes);
            const size_t wire=packed?bytes/2:bytes;
            ++tile_count;if(packed)++packed_tiles;wire_bytes+=wire;
            const auto transfer_stream=pipe?eng->ctx_copy:eng->cs;
            if (cudaMemcpyAsync(eng->d_ctx_taps[slot],eng->h_ctx_taps_pin[slot],wire,
                                cudaMemcpyHostToDevice,transfer_stream)!=cudaSuccess)
                return fail_context("cuda_df2: context H2D DMA failed");
            if (pipe && (cudaEventRecord(eng->ctx_copy_done[slot],eng->ctx_copy)!=cudaSuccess ||
                cudaStreamWaitEvent(eng->cs,eng->ctx_copy_done[slot],0)!=cudaSuccess))
                return fail_context("cuda_df2: context DMA publication failed");
            if(eng->live_work) strata::kernels::df2_iota_rope_sm86(eng->d_ctx_pos,int32_t(pos0+r0),m,eng->rope_inv,eng->d_ctx_rt,eng->cs);
            else {
                strata::kernels::df2_iota_pos(eng->d_ctx_pos,int32_t(pos0+r0),m,eng->cs);
                strata::kernels::df2_rope_table_inv(eng->d_ctx_pos,m,eng->rope_inv,eng->d_ctx_rt,eng->cs);
            }
            if(packed) strata::kernels::df2_quant_rows_bf16_bits(
                reinterpret_cast<const uint16_t*>(eng->d_ctx_taps[slot]),(int)tap_n,m,eng->d_ctx_xqc,eng->d_ctx_xdc,eng->cs);
            else strata::kernels::df2_quant_rows(eng->d_ctx_taps[slot], (int)tap_n, m, eng->d_ctx_xqc, eng->d_ctx_xdc, eng->cs);
            if (cudaGetLastError()!=cudaSuccess)
                return fail_context("cuda_df2: context input kernel launch failed");
            if (pipe && cudaEventRecord(eng->ctx_consumed[slot],eng->cs)!=cudaSuccess)
                return fail_context("cuda_df2: context slot consume event failed");
            CudaDf2Engine::gemm1(eng->fc, eng->d_ctx_fcy, m, eng->cs, eng->d_ctx_xqc, eng->d_ctx_xdc);
            strata::kernels::df2_rms_quant(eng->d_ctx_fcy, eng->hidden_norm, nullptr, m, eng->N, eng->eps,
                                           eng->d_ctx_xqc, eng->d_ctx_xdc, eng->cs);
            for (int l = 0; l < eng->L; ++l) {
                const auto& lp = eng->layers[l];
                CudaDf2Engine::gemm2(lp.k_proj, lp.v_proj, eng->d_ctx_kc, eng->d_ctx_vc, m, eng->cs,
                                     eng->d_ctx_xqc, eng->d_ctx_xdc);
                eng->write_kv(l,eng->d_ctx_kc,eng->d_ctx_vc,eng->d_ctx_pos,eng->d_ctx_rt,m,eng->cs,l==0?eng->tag:nullptr);
            }
            if (cudaGetLastError()!=cudaSuccess)
                return fail_context("cuda_df2: context KV kernel launch failed");
        }
    } catch (const std::exception& e) {
        return fail_context(e.what());
    } catch (...) {
        return fail_context("cuda_df2: context kernel exception");
    }
    if (cudaStreamSynchronize(eng->cs)!=cudaSuccess)
        return fail_context("cuda_df2: context final sync failed");

    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    eng->epoch_uploaded=true;  // only after the final compute fence
    eng->exact_bf16_tiles+=packed_tiles;
    if(eng->exact_bf16_taps)eng->scanned_tap_tiles+=tile_count;
    eng->context_h2d_bytes+=wire_bytes;
    eng->ctx_calls += 1;
    eng->ctx_rows += (uint64_t)n_rows;
    eng->ctx_total_ms += ms;
    return 1;
}

int strata_df2_cuda_draft_launch(
    void* handle,
    const float* taps_host,
    int32_t n_new,
    int64_t pos0,
    int32_t anchor,
    const float* anchor_emb_f32,
    char* err_buf,
    size_t err_cap) {
    if (!handle || !taps_host || !anchor_emb_f32 ||
        !strata::core::df2_cuda_draft_span_valid(pos0,n_new,1)) {
        set_err(err_buf, err_cap, "cuda_df2: invalid draft_launch arguments");
        return 0;
    }
    auto* eng = static_cast<CudaDf2Engine*>(handle);
    std::lock_guard<std::mutex> lk(eng->mu);
    if (eng->faulted || !eng->bound ||
        !strata::core::df2_cuda_anchor_valid(anchor,eng->vocab)) {
        set_err(err_buf, err_cap, "cuda_df2: faulted, not bound, graph missing or invalid anchor");
        return 0;
    }
    if (eng->launched) {
        set_err(err_buf, err_cap, "cuda_df2: draft_launch while prior launch pending");
        return 0;
    }
    if (cudaSetDevice(eng->device_id)!=cudaSuccess) {
        set_err(err_buf,err_cap,"cuda_df2: draft_launch set device failed");
        return 0;
    }
    eng->launch_t0 = std::chrono::steady_clock::now();

    if(!eng->graph_slots.ready(n_new,eng->ndraft)||!eng->exec[n_new]){
        // The previous launch was collected. Only this slot can be retired;
        // unchanged input/width pairs still point to the current binding.
        try{
            std::string capture_err;
            eng->stage_positions(pos0,n_new,anchor);
            if(!eng->demand_graph || !eng->capture_one(n_new,capture_err)){
                eng->faulted=true;set_err(err_buf,err_cap,capture_err.empty()?"cuda_df2: missing draft graph":capture_err);
                return 0;
            }
        }catch(...){
            eng->faulted=true;set_err(err_buf,err_cap,"cuda_df2: draft graph capture exception");return 0;
        }
    }
    eng->stage_positions(pos0,n_new,anchor);
    eng->stage_features(taps_host,n_new,anchor_emb_f32);

    const cudaError_t ge = cudaGraphLaunch(eng->exec[n_new], eng->cs);
    if (ge != cudaSuccess) {
        eng->faulted=true;
        (void)cudaStreamSynchronize(eng->cs);
        set_err(err_buf, err_cap, std::string("cuda_df2: cudaGraphLaunch failed: ") + cudaGetErrorString(ge));
        return 0;
    }
    eng->pending_new=n_new;
    eng->launched = true;
    return 1;
}

int strata_df2_cuda_draft_finish(
    void* handle,
    int32_t* out_drafts,
    float* out_probs,
    char* err_buf,
    size_t err_cap) {
    if (!handle || !out_drafts) {
        set_err(err_buf, err_cap, "cuda_df2: invalid draft_finish arguments");
        return 0;
    }
    auto* eng = static_cast<CudaDf2Engine*>(handle);
    std::lock_guard<std::mutex> lk(eng->mu);
    if (eng->faulted || !eng->launched) {
        set_err(err_buf, err_cap, "cuda_df2: draft_finish on faulted engine or without draft_launch");
        return 0;
    }
    eng->launched = false;
    if (cudaSetDevice(eng->device_id)!=cudaSuccess) {
        eng->faulted=true;
        set_err(err_buf,err_cap,"cuda_df2: draft_finish set device failed");
        return 0;
    }
    const cudaError_t se = cudaStreamSynchronize(eng->cs);
    if (se != cudaSuccess) {
        eng->faulted=true;
        set_err(err_buf, err_cap, std::string("cuda_df2: draft sync failed: ") + cudaGetErrorString(se));
        return 0;
    }
    for (int i = 0; i < kDrafts; ++i) {
        const bool made = (i < eng->ndraft);
        out_drafts[i] = made ? eng->h_out_tok_pin[i] : 0;
        if (out_probs) out_probs[i] = made ? eng->h_out_prob_pin[i] : 0.0f;
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - eng->launch_t0).count();
    eng->draft_calls += 1;
    const size_t nr=size_t(eng->pending_new),live=eng->live_work?size_t(eng->ndraft):size_t(kDrafts);
    const size_t h2d=eng->packed_relay?eng->relay_layout.live_bytes(nr):
        32*sizeof(int32_t)+(1+nr*eng->taps.size())*size_t(eng->N)*sizeof(float);
    const size_t d2h=(eng->packed_relay?kDrafts:live)*sizeof(int32_t)+live*sizeof(float);
    eng->last={eng->draft_calls,eng->captures,h2d,d2h,eng->device_id,eng->pending_new,eng->ndraft,
               eng->L,eng->head_type,int(eng->use_hs2),int(eng->bf16_ring),int(eng->enable_fork && eng->cs2),
               int(eng->block_arena),int(eng->demand_graph),int(eng->mask_prefix)};

    eng->draft_total_ms += ms;
    return 1;
}

int strata_df2_cuda_invalidate_ring(
    void* handle,
    char* err_buf,
    size_t err_cap) {
    if (!handle) return 0;
    auto* eng = static_cast<CudaDf2Engine*>(handle);
    std::lock_guard<std::mutex> lk(eng->mu);
    if (eng->faulted || cudaSetDevice(eng->device_id)!=cudaSuccess ||
        (eng->cs && cudaStreamSynchronize(eng->cs)!=cudaSuccess)) {
        eng->faulted=true;
        set_err(err_buf,err_cap,"cuda_df2: ring invalidation device/fence failed");
        return 0;
    }
    // Reset discards a completed-but-uncollected result from the old epoch.
    eng->launched=false;
    eng->epoch_uploaded=false;
    eng->last={};
    eng->epoch=strata::core::df2_cuda_epoch_next(eng->epoch);
    if (eng->epoch == 1) {
        if (cudaMemsetAsync(eng->tag, 0xff, (size_t)kRing * sizeof(int64_t), eng->cs) != cudaSuccess ||
            cudaStreamSynchronize(eng->cs) != cudaSuccess) {
            eng->faulted=true;
            set_err(err_buf, err_cap, "cuda_df2: ring tag reset failed");
            return 0;
        }
    }
    return 1;
}

int strata_df2_cuda_get_execution(void* handle,StrataDf2CudaExecution* out) {
    if(!out)return 0;
    *out={};
    if(!handle)return 0;
    auto* eng=static_cast<CudaDf2Engine*>(handle);
    std::lock_guard<std::mutex> lk(eng->mu);
    if(eng->faulted||eng->launched||!eng->bound||!eng->last.serial)return 0;
    *out=eng->last;return 1;
}

int strata_df2_cuda_get_stats(
    void* handle,
    StrataDf2CudaStats* out_stats) {
    if (!handle || !out_stats) return 0;
    auto* eng = static_cast<CudaDf2Engine*>(handle);
    std::lock_guard<std::mutex> lk(eng->mu);
    std::memset(out_stats, 0, sizeof(*out_stats));
    out_stats->vram_bytes = eng->vram_bytes;
    out_stats->draft_calls = eng->draft_calls;
    out_stats->ctx_calls = eng->ctx_calls;
    out_stats->ctx_rows = eng->ctx_rows;
    out_stats->draft_total_ms = eng->draft_total_ms;
    out_stats->ctx_total_ms = eng->ctx_total_ms;
    std::snprintf(out_stats->device_name, sizeof(out_stats->device_name), "%s", eng->device_name.c_str());
    return 1;
}

int strata_df2_cuda_selftest_q6k_head(
    int32_t device_id,
    char* err_buf,
    size_t err_cap) {
    if (cudaSetDevice(device_id) != cudaSuccess) {
        set_err(err_buf, err_cap, "selftest: cudaSetDevice failed");
        return 0;
    }
    constexpr int N = 2048;
    const char* live_env=std::getenv("STRATA_CUDA_SM86_DF2_LIVE_WORK");
    const bool test_live=live_env && std::strcmp(live_env,"1")==0;
    constexpr int M_ROWS = 1116;  // 4*256 + 92: exercises partial tail CTA parity
    constexpr int NB = N / 256;
    const size_t total_blks = (size_t)M_ROWS * NB;

    // Deterministic synthetic Q6_K weights
    std::vector<Q6KBlock> h_w(total_blks);
    uint32_t rng = 0x12345678u;
    auto next_u32 = [&]() { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; };
    for (size_t b = 0; b < total_blks; ++b) {
        for (int i = 0; i < 128; ++i) h_w[b].ql[i] = (uint8_t)(next_u32() & 0xff);
        for (int i = 0; i < 64; ++i) h_w[b].qh[i] = (uint8_t)(next_u32() & 0xff);
        for (int i = 0; i < 16; ++i) h_w[b].scales[i] = (int8_t)((int)(next_u32() % 63) - 31);
        const float dv = ((int)(next_u32() % 200) - 100) * 0.001f;
        h_w[b].d = __float2half(dv);
    }

    // Synthetic FP32 activations [7][N]
    std::vector<float> h_fn((size_t)kDrafts * N);
    for (size_t i = 0; i < h_fn.size(); ++i) {
        h_fn[i] = ((int)(next_u32() % 2001) - 1000) * 0.002f;
    }

    // Upload raw Q6_K and pack on GPU
    Q6KBlock* d_raw = nullptr;
    uint8_t* d_packed = nullptr;
    float* d_fn = nullptr;
    Q81Block* d_xq = nullptr;
    float* d_y = nullptr;
    const size_t o_qh = (total_blks * 128 + 255) & ~size_t(255);
    const size_t o_sc = (o_qh + total_blks * 64 + 255) & ~size_t(255);
    const size_t o_d = (o_sc + total_blks * 16 + 255) & ~size_t(255);
    const size_t packed_total = o_d + total_blks * 2;

    cudaMalloc(&d_raw, total_blks * sizeof(Q6KBlock));
    cudaMalloc(&d_packed, packed_total);
    cudaMalloc(&d_fn, h_fn.size() * sizeof(float));
    cudaMalloc(&d_xq, (size_t)kDrafts * (N / 32) * sizeof(Q81Block));
    cudaMalloc(&d_y, (size_t)kDrafts * M_ROWS * sizeof(float));

    cudaMemcpy(d_raw, h_w.data(), total_blks * sizeof(Q6KBlock), cudaMemcpyHostToDevice);
    cudaMemcpy(d_fn, h_fn.data(), h_fn.size() * sizeof(float), cudaMemcpyHostToDevice);

    df2_cuda_pack_q6k_kernel<<<(unsigned)((total_blks + 255) / 256), 256>>>(
        d_raw,
        reinterpret_cast<int*>(d_packed),
        reinterpret_cast<int*>(d_packed + o_qh),
        reinterpret_cast<int8_t*>(d_packed + o_sc),
        reinterpret_cast<half*>(d_packed + o_d),
        total_blks);
    if(test_live) df2_cuda_quant_q8_1_kernel<1><<<(kDrafts * (N / 32) + 7) / 8, 256>>>(d_fn, d_xq, N, kDrafts);
    else df2_cuda_quant_q8_1_kernel<0><<<(kDrafts * (N / 32) + 7) / 8, 256>>>(d_fn, d_xq, N, kDrafts);
    cudaDeviceSynchronize();

    std::vector<Q81Block> h_xq((size_t)kDrafts * (N / 32));
    cudaMemcpy(h_xq.data(), d_xq, h_xq.size() * sizeof(Q81Block), cudaMemcpyDeviceToHost);

    // CPU exact Q6_K x Q8_1 reference
    std::vector<float> ref((size_t)kDrafts * M_ROWS, 0.0f);
    for (int j = 0; j < kDrafts; ++j) {
        const Q81Block* xrow = h_xq.data() + (size_t)j * (N / 32);
        for (int row = 0; row < M_ROWS; ++row) {
            double acc = 0.0;
            for (int kb = 0; kb < NB; ++kb) {
                const Q6KBlock& blk = h_w[(size_t)row * NB + kb];
                const float d = __half2float(blk.d);
                for (int half_i = 0; half_i < 2; ++half_i) {
                    const uint8_t* ql = blk.ql + half_i * 64;
                    const uint8_t* qh = blk.qh + half_i * 32;
                    const int8_t* sc = blk.scales + half_i * 8;
                    for (int l = 0; l < 32; ++l) {
                        const int is = l / 16;
                        const int q1 = (int)((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                        const int q2 = (int)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                        const int q3 = (int)((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                        const int q4 = (int)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                        const int base = kb * 8 + half_i * 4;
                        acc += (double)d * (double)sc[is + 0] * (double)__low2float(xrow[base + 0].ds) * (double)(q1 * xrow[base + 0].qs[l]);
                        acc += (double)d * (double)sc[is + 2] * (double)__low2float(xrow[base + 1].ds) * (double)(q2 * xrow[base + 1].qs[l]);
                        acc += (double)d * (double)sc[is + 4] * (double)__low2float(xrow[base + 2].ds) * (double)(q3 * xrow[base + 2].qs[l]);
                        acc += (double)d * (double)sc[is + 6] * (double)__low2float(xrow[base + 3].ds) * (double)(q4 * xrow[base + 3].qs[l]);
                    }
                }
            }
            ref[(size_t)j * M_ROWS + row] = (float)acc;
        }
    }

    // Verify all NCOLS = 1..7 (check both absolute and relative FP32 error vs FP64 ref)
    double max_diff = 0.0;
    double max_rel = 0.0;
    for (int nc = 1; nc <= kDrafts; ++nc) {
        const size_t sh = (size_t)nc * (N / 32) * sizeof(Q81Block);
        const int blocks = (M_ROWS + 15) / 16;
        const int* p_ql = reinterpret_cast<const int*>(d_packed);
        const int* p_qh = reinterpret_cast<const int*>(d_packed + o_qh);
        const int8_t* p_sc = reinterpret_cast<const int8_t*>(d_packed + o_sc);
        const half* p_d = reinterpret_cast<const half*>(d_packed + o_d);
        switch (nc) {
            case 1: df2_cuda_q6k_head_sm86_kernel<1><<<blocks, 256, sh>>>(p_ql, p_qh, p_sc, p_d, d_xq, d_y, N, M_ROWS); break;
            case 2: df2_cuda_q6k_head_sm86_kernel<2><<<blocks, 256, sh>>>(p_ql, p_qh, p_sc, p_d, d_xq, d_y, N, M_ROWS); break;
            case 3: df2_cuda_q6k_head_sm86_kernel<3><<<blocks, 256, sh>>>(p_ql, p_qh, p_sc, p_d, d_xq, d_y, N, M_ROWS); break;
            case 4: df2_cuda_q6k_head_sm86_kernel<4><<<blocks, 256, sh>>>(p_ql, p_qh, p_sc, p_d, d_xq, d_y, N, M_ROWS); break;
            case 5: df2_cuda_q6k_head_sm86_kernel<5><<<blocks, 256, sh>>>(p_ql, p_qh, p_sc, p_d, d_xq, d_y, N, M_ROWS); break;
            case 6: df2_cuda_q6k_head_sm86_kernel<6><<<blocks, 256, sh>>>(p_ql, p_qh, p_sc, p_d, d_xq, d_y, N, M_ROWS); break;
            default: df2_cuda_q6k_head_sm86_kernel<7><<<blocks, 256, sh>>>(p_ql, p_qh, p_sc, p_d, d_xq, d_y, N, M_ROWS); break;
        }
        cudaDeviceSynchronize();
        std::vector<float> got((size_t)nc * M_ROWS);
        cudaMemcpy(got.data(), d_y, got.size() * sizeof(float), cudaMemcpyDeviceToHost);
        for (size_t i = 0; i < got.size(); ++i) {
            const double diff = std::fabs((double)got[i] - (double)ref[i]);
            max_diff = std::max(max_diff, diff);
            max_rel = std::max(max_rel, diff / std::max(1.0, std::fabs((double)ref[i])));
        }
    }

    // Also verify 2-bit screen + planar Q6_K Top-256 rescore -> Top-16 on the same weights
    {
        std::vector<uint4> h_codes;
        std::vector<uint16_t> h_scales;
        build_hs2_weights_from_q6k_host(h_w.data(), N, M_ROWS, h_codes, h_scales);
        const int n_blocks_p1 = (M_ROWS + kHs2RowsPerBlock - 1) / kHs2RowsPerBlock;
        const size_t n_cand = (size_t)n_blocks_p1 * (size_t)kHs2CandsPerBlock;
        uint4* d_codes = nullptr;
        uint16_t* d_scales = nullptr;
        float* d_cs = nullptr;
        int32_t* d_ci = nullptr;
        int32_t* d_ti = nullptr;
        float* d_ts = nullptr;
        float* d_tv = nullptr;
        int32_t* d_tt = nullptr;
        cudaMalloc((void**)&d_codes, h_codes.size() * sizeof(uint4));
        cudaMalloc((void**)&d_scales, h_scales.size() * sizeof(uint16_t));
        cudaMalloc((void**)&d_cs, (size_t)kDrafts * n_cand * sizeof(float));
        cudaMalloc((void**)&d_ci, (size_t)kDrafts * n_cand * sizeof(int32_t));
        cudaMalloc((void**)&d_ti, (size_t)kDrafts * kHs2Buckets * sizeof(int32_t));
        cudaMalloc((void**)&d_ts, (size_t)kDrafts * kHs2Buckets * sizeof(float));
        cudaMalloc((void**)&d_tv, (size_t)kDrafts * 16 * sizeof(float));
        cudaMalloc((void**)&d_tt, (size_t)kDrafts * 16 * sizeof(int32_t));
        cudaMemcpy(d_codes, h_codes.data(), h_codes.size() * sizeof(uint4), cudaMemcpyHostToDevice);
        cudaMemcpy(d_scales, h_scales.data(), h_scales.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);

        const int* p_ql = reinterpret_cast<const int*>(d_packed);
        const int* p_qh = reinterpret_cast<const int*>(d_packed + o_qh);
        const int8_t* p_sc = reinterpret_cast<const int8_t*>(d_packed + o_sc);
        const half* p_d = reinterpret_cast<const half*>(d_packed + o_d);

        double hs2_max_diff = 0.0;
        for (int nc = 1; nc <= kDrafts; ++nc) {
            switch (nc) {
                case 1: hs2_p1_launch<1>(test_live,n_blocks_p1,nullptr,d_codes,d_scales,d_xq,d_cs,d_ci,M_ROWS); break;
                case 2: hs2_p1_launch<2>(test_live,n_blocks_p1,nullptr,d_codes,d_scales,d_xq,d_cs,d_ci,M_ROWS); break;
                case 3: hs2_p1_launch<3>(test_live,n_blocks_p1,nullptr,d_codes,d_scales,d_xq,d_cs,d_ci,M_ROWS); break;
                case 4: hs2_p1_launch<4>(test_live,n_blocks_p1,nullptr,d_codes,d_scales,d_xq,d_cs,d_ci,M_ROWS); break;
                case 5: hs2_p1_launch<5>(test_live,n_blocks_p1,nullptr,d_codes,d_scales,d_xq,d_cs,d_ci,M_ROWS); break;
                case 6: hs2_p1_launch<6>(test_live,n_blocks_p1,nullptr,d_codes,d_scales,d_xq,d_cs,d_ci,M_ROWS); break;
                default: hs2_p1_launch<7>(test_live,n_blocks_p1,nullptr,d_codes,d_scales,d_xq,d_cs,d_ci,M_ROWS); break;
            }
            df2_cuda_hs2_bucket256_sm86_kernel<<<nc, 256>>>(d_cs, d_ci, d_ti, (int)n_cand);
            df2_cuda_hs2_rescore_q6k_sm86_kernel<<<dim3(kHs2Buckets, (unsigned)nc), 32>>>(p_ql, p_qh, p_sc, p_d, d_xq, d_ti, d_ts, N);
            df2_cuda_hs2_topk16_sm86_kernel<<<nc, 256>>>(d_ts, d_ti, nullptr, d_tv, d_tt);
            cudaDeviceSynchronize();
            std::vector<float> got_v((size_t)nc * 16);
            std::vector<int32_t> got_i((size_t)nc * 16);
            cudaMemcpy(got_v.data(), d_tv, got_v.size() * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(got_i.data(), d_tt, got_i.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
            for (int t = 0; t < nc; ++t) {
                for (int k = 0; k < 16; ++k) {
                    const int row = got_i[(size_t)t * 16 + k];
                    if (row < 0 || row >= M_ROWS) { hs2_max_diff = 1e9; break; }
                    if (k > 0 && got_v[(size_t)t * 16 + k] > got_v[(size_t)t * 16 + k - 1] + 1e-6f) { hs2_max_diff = 1e9; break; }
                    const double diff = std::fabs((double)got_v[(size_t)t * 16 + k] - (double)ref[(size_t)t * M_ROWS + row]);
                    hs2_max_diff = std::max(hs2_max_diff, diff);
                }
            }
        }
        cudaFree(d_codes); cudaFree(d_scales); cudaFree(d_cs); cudaFree(d_ci);
        cudaFree(d_ti); cudaFree(d_ts); cudaFree(d_tv); cudaFree(d_tt);
        if (hs2_max_diff > 1e-3) {
            cudaFree(d_raw); cudaFree(d_packed); cudaFree(d_fn); cudaFree(d_xq); cudaFree(d_y);
            set_err(err_buf, err_cap, "selftest HS2 rescore/top16 mismatch: max_diff=" + std::to_string(hs2_max_diff));
            return 0;
        }
    }

    cudaFree(d_raw);
    cudaFree(d_packed);
    cudaFree(d_fn);
    cudaFree(d_xq);
    cudaFree(d_y);

    if (max_diff > 1e-3 || max_rel > 5e-4) {
        set_err(err_buf, err_cap, "selftest Q6_K head mismatch: max_diff=" + std::to_string(max_diff) + " max_rel=" + std::to_string(max_rel));
        return 0;
    }
    return 1;
}

int strata_df2_cuda_profile_breakdown(
    void* handle,
    const float* taps_host,
    int32_t n_new,
    int64_t pos0,
    int32_t anchor,
    const float* anchor_emb_f32,
    int32_t iters) {
    if (!handle || !taps_host || !anchor_emb_f32 ||
        !strata::core::df2_cuda_draft_span_valid(pos0,n_new,iters)) return 0;
    auto* eng = static_cast<CudaDf2Engine*>(handle);
    std::lock_guard<std::mutex> lk(eng->mu);
    if (eng->faulted || eng->launched || !eng->bound ||
        !strata::core::df2_cuda_anchor_valid(anchor,eng->vocab) ||
        cudaSetDevice(eng->device_id)!=cudaSuccess) return 0;
    struct Events {
        cudaEvent_t ev[9]{};
        ~Events(){for(auto e:ev) if(e) (void)cudaEventDestroy(e);}
    } events;
    auto& ev=events.ev;
    for (auto& e:ev) if(cudaEventCreate(&e)!=cudaSuccess) return 0;
    auto fail_profile=[&]() {
        eng->faulted=true;
        (void)cudaStreamSynchronize(eng->cs);
        return 0;
    };
    auto record=[&](int i) {
        return cudaGetLastError()==cudaSuccess && cudaEventRecord(ev[i],eng->cs)==cudaSuccess;
    };
    double acc[8] = {};
    try {
    eng->stage_features(taps_host,n_new,anchor_emb_f32);
    for (int it = 0; it < iters; ++it) {
        const int64_t p0 = pos0 + int64_t(it)*n_new;
        eng->stage_positions(p0,n_new,anchor);

        std::string err;
        if(!eng->record_draft_pipeline(n_new,false,err,record))return fail_profile();
        if (cudaStreamSynchronize(eng->cs)!=cudaSuccess) return fail_profile();

        for (int i = 0; i < 8; ++i) {
            float dt = 0.0f;
            if (cudaEventElapsedTime(&dt, ev[i], ev[i+1])!=cudaSuccess ||
                !std::isfinite(dt) || dt<0.0f) return fail_profile();
            acc[i] += dt;
        }
    }
    } catch (...) {
        return fail_profile();
    }
    const double inv = 1.0 / (double)iters;
    double tot = 0.0;
    for (int i = 0; i < 8; ++i) tot += acc[i] * inv;
    std::printf("BREAKDOWN (n_new=%d, ndraft=%d, %d iters, total=%.3f ms): H2D=%.3f ctx=%.3f blk5L=%.3f quant=%.3f head=%.3f topk=%.3f sel=%.3f D2H=%.3f\n",
                n_new, eng->ndraft, iters, tot,
                acc[0]*inv, acc[1]*inv, acc[2]*inv, acc[3]*inv, acc[4]*inv, acc[5]*inv, acc[6]*inv, acc[7]*inv);
    return 1;
}

void strata_df2_cuda_close(void* handle) {
    if (!handle) return;
    cleanup_engine(static_cast<CudaDf2Engine*>(handle));
}

}  // extern "C"
