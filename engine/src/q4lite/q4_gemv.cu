// src/q4lite/q4_gemv.cu - GEMV over the packed S8_K matrices (Ling's repack_s8 layout: int8 codes [rows][K], fp32 group scales eff [rows][K / 64]) for 1..4 tokens.
//
// Ling's gemv_s8p1 gives one warp a whole row and unrolls the superblock loop by 2, so a 2 MB hyper-connection matrix (256 rows x 8192) runs as 64 blocks whose
// warps each walk 32 superblocks with two loads in flight: 12 us instead of the 3 us its bytes need.  Here WPR warps share a row (split along the superblocks,
// partial sums combined in a fixed order through shared memory) and the loop is unrolled far enough to keep all loads of a warp in flight; NT tokens share the weight
// reads (speculative verify windows).  The result differs from gemv_s8p1 only by the float summation order (rounding level, deterministic).
#include "q4_gemv.hpp"
#include "ling32_dev.cuh"
#include "q4_env.hpp"
#include "strata/core/hip_wave32_primitives.cuh"

#include <cuda_fp16.h>

#include <cstdint>

namespace strata::q4lite::gpu {

namespace {

// 128-bit cache-global / non-temporal load + streaming weight loads on AMD HIP (bit-exact; keeps activations hot in L0/L1/MALL).
__device__ __forceinline__ float4 q4_ldcg4(const float* p) {
#if defined(__HIP_PLATFORM_AMD__)
    using f32x4 = float __attribute__((ext_vector_type(4)));
    const f32x4 v = __builtin_nontemporal_load(reinterpret_cast<const f32x4*>(p));
    return make_float4(v[0], v[1], v[2], v[3]);
#else
    return __ldcg(reinterpret_cast<const float4*>(p));
#endif
}

__device__ __forceinline__ uint32_t q4_ld_nt_u32(const uint32_t* p) {
#if defined(__HIP_PLATFORM_AMD__)
    return __builtin_nontemporal_load(p);
#else
    return *p;
#endif
}

__device__ __forceinline__ uint2 q4_ld_nt_u2(const uint2* p) {
#if defined(__HIP_PLATFORM_AMD__)
    using u32x2 = uint32_t __attribute__((ext_vector_type(2)));
    const u32x2 v = __builtin_nontemporal_load(reinterpret_cast<const u32x2*>(p));
    return make_uint2(v[0], v[1]);
#else
    return *p;
#endif
}

__device__ __forceinline__ int q4_w32_bcast0_i32(int v) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __shfl(v, 0, 32);
#else
    return __shfl_sync(0xFFFFFFFFu, v, 0);
#endif
}

__device__ __forceinline__ float q4_w32_sum_dpp(float v) {
    return strata::core::wave32_reduce_sum_f32(v);
}

__device__ __forceinline__ void load_s8f_lane(const uint8_t* sbp, int g, int idx0, float& eff, uint2& w) {
    const float Dh = __half2float(__ushort_as_half(*reinterpret_cast<const unsigned short*>(sbp)));
    eff = Dh * (static_cast<float>(sbp[2 + g]) / 255.0f);
    const uintptr_t a = reinterpret_cast<uintptr_t>(sbp + 6 + idx0);
    const uint32_t* wp = reinterpret_cast<const uint32_t*>(a & ~static_cast<uintptr_t>(3));
    if (a & 2) {
        const uint32_t w0 = q4_ld_nt_u32(wp + 0), w1 = q4_ld_nt_u32(wp + 1), w2 = q4_ld_nt_u32(wp + 2);
        w.x = __funnelshift_r(w0, w1, 16);
        w.y = __funnelshift_r(w1, w2, 16);
    } else {
        w.x = q4_ld_nt_u32(wp + 0);
        w.y = q4_ld_nt_u32(wp + 1);
    }
}

__device__ __forceinline__ float dot8_s8(uint2 w, const float4& xa, const float4& xb) {
    const uint32_t ww[2] = {w.x, w.y};
    const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
    float s = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j)
        s += static_cast<float>(static_cast<int8_t>((ww[j >> 2] >> (8 * (j & 3))) & 0xFFu)) * xs[j];
    return s;
}

// Unified split-K GEMV for NT <= 4 tokens over packed (FILE=false) or file-form 262-byte superblock (FILE=true) S8_K matrices.
template <int WPR, int UNR, int NT, bool FILE>
__global__ void __launch_bounds__(128, NT <= 4 ? 4 : 2) k_s8_split(const void* __restrict__ qv, const float* __restrict__ ep, int rows, int K, const float* __restrict__ x, float* __restrict__ out, int out_stride) {
    constexpr int RPB = 4 / WPR;                       // rows per block (4 warps per block)
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row_in_block = warp / WPR, part = warp & (WPR - 1);
    const int row = blockIdx.x * RPB + row_in_block;
    const int nsb = K >> 8;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    if (row < rows) {
        const int g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
        const int8_t* qr = FILE ? nullptr : (static_cast<const int8_t*>(qv) + static_cast<size_t>(row) * K);
        const float* er = FILE ? nullptr : (ep + static_cast<size_t>(row) * (K >> 6));
        const uint8_t* wr = FILE ? (static_cast<const uint8_t*>(qv) + static_cast<size_t>(row) * nsb * 262) : nullptr;
#pragma unroll UNR
        for (int sb = part; sb < nsb; sb += WPR) {
            float eff;
            uint2 w;
            if constexpr (FILE) {
                load_s8f_lane(wr + static_cast<size_t>(sb) * 262, g, idx0, eff, w);
            } else {
                eff = er[sb * 4 + g];
                w = q4_ld_nt_u2(reinterpret_cast<const uint2*>(qr + sb * 256 + idx0));
            }
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float4* xp = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * K + sb * 256 + idx0);
                acc[t] += eff * dot8_s8(w, xp[0], xp[1]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = q4_w32_sum_dpp(acc[t]);
    if constexpr (WPR == 1) {
        if (lane == 0 && row < rows) {
#pragma unroll
            for (int t = 0; t < NT; ++t) out[static_cast<size_t>(t) * out_stride + row] = acc[t];
        }
    } else {
        __shared__ __align__(16) float part_sum[4][NT];
#pragma unroll
        for (int t = 0; t < NT; ++t)
            if (lane == 0) part_sum[warp][t] = acc[t];
        STRATA_HIP_LDS_BARRIER();
        if (lane == 0 && part == 0 && row < rows) {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                float r = part_sum[warp][t];
#pragma unroll
                for (int p = 1; p < WPR; ++p) r += part_sum[warp + p][t];   // fixed order
                out[static_cast<size_t>(t) * out_stride + row] = r;
            }
        }
    }
}

// Wide windows (NT = 5..16 tokens, or opt-in HIP NT=2..4): RB rows per warp share every activation load (one float4 pair per token and superblock for RB rows instead of one per row).
template <int WPR, int NT, int RB, bool FILE>
__global__ void __launch_bounds__(128, (RB * NT <= 8) ? 4 : 2) k_s8_nt(const void* __restrict__ qv, const float* __restrict__ ep, int rows, int K, const float* __restrict__ x, float* __restrict__ out, int out_stride) {
    constexpr int RPB = 4 / WPR;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row_in_block = warp / WPR, part = warp & (WPR - 1);
    const int row0 = (blockIdx.x * RPB + row_in_block) * RB;
    const int nsb = K >> 8;
    const int g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
    float acc[RB][NT];
#pragma unroll
    for (int r = 0; r < RB; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[r][t] = 0.0f;
    if (row0 < rows) {
#pragma unroll 2
        for (int sb = part; sb < nsb; sb += WPR) {
            uint2 w[RB];
            float eff[RB];
#pragma unroll
            for (int r = 0; r < RB; ++r) {
                const int rr = min(row0 + r, rows - 1);
                if constexpr (FILE) {
                    load_s8f_lane(static_cast<const uint8_t*>(qv) + (static_cast<size_t>(rr) * nsb + sb) * 262, g, idx0, eff[r], w[r]);
                } else {
                    eff[r] = ep[static_cast<size_t>(rr) * (K >> 6) + sb * 4 + g];
                    w[r] = q4_ld_nt_u2(reinterpret_cast<const uint2*>(static_cast<const int8_t*>(qv) + static_cast<size_t>(rr) * K + sb * 256 + idx0));
                }
            }
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float4* xp = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * K + sb * 256 + idx0);
                const float4 xa = xp[0], xb = xp[1];
#pragma unroll
                for (int r = 0; r < RB; ++r) acc[r][t] += eff[r] * dot8_s8(w[r], xa, xb);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < RB; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[r][t] = q4_w32_sum_dpp(acc[r][t]);
    if constexpr (WPR == 1) {
        if (lane == 0) {
#pragma unroll
            for (int r = 0; r < RB; ++r)
                if (row0 + r < rows)
#pragma unroll
                    for (int t = 0; t < NT; ++t) out[static_cast<size_t>(t) * out_stride + row0 + r] = acc[r][t];
        }
    } else {
        __shared__ __align__(16) float part_sum[4][RB][NT];
#pragma unroll
        for (int r = 0; r < RB; ++r)
#pragma unroll
            for (int t = 0; t < NT; ++t)
                if (lane == 0) part_sum[warp][r][t] = acc[r][t];
        STRATA_HIP_LDS_BARRIER();
        if (lane == 0 && part == 0 && row0 < rows) {
#pragma unroll
            for (int r = 0; r < RB; ++r)
                if (row0 + r < rows)
#pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        float v = part_sum[warp][r][t];
#pragma unroll
                        for (int p = 1; p < WPR; ++p) v += part_sum[warp + p][r][t];   // fixed order
                        out[static_cast<size_t>(t) * out_stride + row0 + r] = v;
                    }
        }
    }
}

template <bool FILE, int NT>
void launch_s8(const void* qv, const float* ep, int rows, int K, const float* x, float* out, int out_stride, bool nt_hip, cudaStream_t s) {
    (void) nt_hip;
    const int nsb = K >> 8;
    constexpr int kRB = NT >= 9 ? 4 : 2;
    if constexpr (NT > 4) {
        if (nsb >= 16) k_s8_nt<4, NT, kRB, FILE><<<(rows + kRB - 1) / kRB, 128, 0, s>>>(qv, ep, rows, K, x, out, out_stride);
        else if (nsb >= 4) k_s8_nt<2, NT, kRB, FILE><<<(rows + 2 * kRB - 1) / (2 * kRB), 128, 0, s>>>(qv, ep, rows, K, x, out, out_stride);
        else k_s8_nt<1, NT, kRB, FILE><<<(rows + 4 * kRB - 1) / (4 * kRB), 128, 0, s>>>(qv, ep, rows, K, x, out, out_stride);
        return;
    } else {
#if defined(STRATA_USE_HIP)
        if constexpr (NT >= 2) {
            if (nt_hip) {
                if (nsb >= 16 && rows >= 1024) {
                    k_s8_nt<4, NT, 2, FILE><<<(rows + 1) / 2, 128, 0, s>>>(qv, ep, rows, K, x, out, out_stride);
                    return;
                }
                if (rows >= 4096 && nsb >= 4 && nsb < 16) {
                    k_s8_nt<2, NT, 2, FILE><<<(rows + 3) / 4, 128, 0, s>>>(qv, ep, rows, K, x, out, out_stride);
                    return;
                }
            }
        }
#endif
        if (nsb >= 16) k_s8_split<4, 8, NT, FILE><<<rows, 128, 0, s>>>(qv, ep, rows, K, x, out, out_stride);
        else if (nsb >= 4) k_s8_split<2, 8, NT, FILE><<<(rows + 1) / 2, 128, 0, s>>>(qv, ep, rows, K, x, out, out_stride);
        else k_s8_split<1, 4, NT, FILE><<<(rows + 3) / 4, 128, 0, s>>>(qv, ep, rows, K, x, out, out_stride);
    }
}

template <bool FILE>
void dispatch_s8(const void* qv, const float* ep, int rows, int K, const float* x, int N, float* out, int out_stride, cudaStream_t s, int nt_hip_opt) {
#if defined(STRATA_USE_HIP)
    const bool nt_hip = (nt_hip_opt >= 0) ? (nt_hip_opt != 0) : env_is_one("STRATA_Q4_GEMV_NT_HIP");
#else
    (void) nt_hip_opt;
    const bool nt_hip = false;
#endif
    for (int off = 0; off < N; off += 16) {
        const int cur = (N - off < 16) ? (N - off) : 16;
        const float* x_cur = x + static_cast<size_t>(off) * K;
        float* out_cur = out + static_cast<size_t>(off) * out_stride;
        switch (cur) {
            case 1: launch_s8<FILE, 1>(qv, ep, rows, K, x_cur, out_cur, out_stride, nt_hip, s); break;
            case 2: launch_s8<FILE, 2>(qv, ep, rows, K, x_cur, out_cur, out_stride, nt_hip, s); break;
            case 3: launch_s8<FILE, 3>(qv, ep, rows, K, x_cur, out_cur, out_stride, nt_hip, s); break;
            case 4: launch_s8<FILE, 4>(qv, ep, rows, K, x_cur, out_cur, out_stride, nt_hip, s); break;
            case 5: launch_s8<FILE, 5>(qv, ep, rows, K, x_cur, out_cur, out_stride, nt_hip, s); break;
            case 6: launch_s8<FILE, 6>(qv, ep, rows, K, x_cur, out_cur, out_stride, nt_hip, s); break;
            case 7: launch_s8<FILE, 7>(qv, ep, rows, K, x_cur, out_cur, out_stride, nt_hip, s); break;
            case 8: launch_s8<FILE, 8>(qv, ep, rows, K, x_cur, out_cur, out_stride, nt_hip, s); break;
            case 9: launch_s8<FILE, 9>(qv, ep, rows, K, x_cur, out_cur, out_stride, nt_hip, s); break;
            case 10: launch_s8<FILE, 10>(qv, ep, rows, K, x_cur, out_cur, out_stride, nt_hip, s); break;
            case 11: launch_s8<FILE, 11>(qv, ep, rows, K, x_cur, out_cur, out_stride, nt_hip, s); break;
            case 12: launch_s8<FILE, 12>(qv, ep, rows, K, x_cur, out_cur, out_stride, nt_hip, s); break;
            case 13: launch_s8<FILE, 13>(qv, ep, rows, K, x_cur, out_cur, out_stride, nt_hip, s); break;
            case 14: launch_s8<FILE, 14>(qv, ep, rows, K, x_cur, out_cur, out_stride, nt_hip, s); break;
            case 15: launch_s8<FILE, 15>(qv, ep, rows, K, x_cur, out_cur, out_stride, nt_hip, s); break;
            default: launch_s8<FILE, 16>(qv, ep, rows, K, x_cur, out_cur, out_stride, nt_hip, s); break;
        }
    }
}

constexpr int kSwFwhtBpt = 8;
constexpr int kSwFwhtMaxSlots = 512;
__device__ unsigned g_sw_fwht_ctr[kSwFwhtMaxSlots];

__device__ __forceinline__ float siluf_sw(float x) { return x / (1.0f + expf(-x)); }

// Paired gate+up dot over file-form S8_K rows: shares activation float4 loads across Wg and Wu with bit-identical accumulation order.
template <int NT, int UNR = (NT <= 4 ? 2 : 1)>
__device__ __forceinline__ void row_dot_s8f_pair(const uint8_t* __restrict__ wg_row, const uint8_t* __restrict__ wu_row,
                                                 int nsb, const float* __restrict__ act, int K, int N, int t0,
                                                 int lane, float ag[NT], float au[NT]) {
    const int g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
#pragma unroll UNR
    for (int sb = 0; sb < nsb; ++sb) {
        float eff_g, eff_u;
        uint2 wg, wu;
        load_s8f_lane(wg_row + static_cast<size_t>(sb) * 262, g, idx0, eff_g, wg);
        load_s8f_lane(wu_row + static_cast<size_t>(sb) * 262, g, idx0, eff_u, wu);
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t0 + t >= N) break;
            const float4* xp = reinterpret_cast<const float4*>(act + static_cast<size_t>(t0 + t) * K + sb * 256 + idx0);
            const float4 xa = xp[0], xb = xp[1];
            ag[t] += eff_g * dot8_s8(wg, xa, xb);
            au[t] += eff_u * dot8_s8(wu, xa, xb);
        }
    }
}

template <int NT, bool FUSED = true>
__global__ void __launch_bounds__(128, NT <= 4 ? 4 : 2) k_gemv2_swiglu_fwht128_s8(
    const uint8_t* __restrict__ Wg, const uint8_t* __restrict__ Wu,
    int rows, int K, const float* __restrict__ act, int N,
    float* __restrict__ tmp, float* __restrict__ out, int out_stride) {
    const int tile = blockIdx.x >> 3;
    const int sub  = blockIdx.x & 7;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int t0   = blockIdx.y * NT;
    const int nsb  = K >> 8;
    const int r_base = tile * 128 + sub * 16 + warp * 4;
    if constexpr (NT == 1) {
        float vals[4];
        for (int ri = 0; ri < 4; ++ri) {
            const int row = r_base + ri;
            float ag[1] = {0.0f}, au[1] = {0.0f};
            const size_t roff = static_cast<size_t>(row) * nsb * 262;
            row_dot_s8f_pair<1>(Wg + roff, Wu + roff, nsb, act, K, N, t0, lane, ag, au);
            const float vg = q4_w32_sum_dpp(ag[0]);
            const float vu = q4_w32_sum_dpp(au[0]);
            if (lane == 0) vals[ri] = siluf_sw(vg) * vu;
        }
        if (lane == 0 && t0 < N) {
            *reinterpret_cast<float4*>(tmp + static_cast<size_t>(t0) * rows + r_base) =
                make_float4(vals[0], vals[1], vals[2], vals[3]);
        }
    } else {
        for (int ri = 0; ri < 4; ++ri) {
            const int row = r_base + ri;
            float ag[NT], au[NT];
#pragma unroll
            for (int t = 0; t < NT; ++t) ag[t] = au[t] = 0.0f;
            const size_t roff = static_cast<size_t>(row) * nsb * 262;
            row_dot_s8f_pair<NT>(Wg + roff, Wu + roff, nsb, act, K, N, t0, lane, ag, au);
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                ag[t] = q4_w32_sum_dpp(ag[t]);
                au[t] = q4_w32_sum_dpp(au[t]);
            }
            if (lane == 0) {
#pragma unroll
                for (int t = 0; t < NT; ++t)
                    if (t0 + t < N)
                        tmp[static_cast<size_t>(t0 + t) * rows + row] = siluf_sw(ag[t]) * au[t];
            }
        }
    }
    if constexpr (!FUSED) return;
    const int slot = blockIdx.y * (rows >> 7) + tile;
    if (slot < 0 || slot >= kSwFwhtMaxSlots) return;
    __syncthreads();
    if constexpr (NT == 1) {
        // Zero LDS, zero 2nd/3rd barriers: only warp 0 participates in FWHT-128 for NT=1.
        if (warp != 0) return;
        int last = 0;
        if (lane == 0) {
            __threadfence();
            last = (atomicAdd(&g_sw_fwht_ctr[slot], 1u) == static_cast<unsigned>(kSwFwhtBpt - 1)) ? 1 : 0;
            if (last) g_sw_fwht_ctr[slot] = 0u;
        }
        last = q4_w32_bcast0_i32(last);
        if (!last) return;
        __threadfence();
        if (t0 < N) {
            const float* src = tmp + static_cast<size_t>(t0) * rows + tile * 128 + lane * 4;
            const float4 v4 = q4_ldcg4(src);
            float v[4] = { v4.x, v4.y, v4.z, v4.w };
            strata::ling32::gpu::dev::fwht128_warp(v, lane);
            *reinterpret_cast<float4*>(out + static_cast<size_t>(t0) * out_stride + tile * 128 + lane * 4) =
                make_float4(v[0], v[1], v[2], v[3]);
        }
    } else {
        __shared__ int is_last;
        if (threadIdx.x == 0) {
            __threadfence();
            const int last = (atomicAdd(&g_sw_fwht_ctr[slot], 1u) == static_cast<unsigned>(kSwFwhtBpt - 1)) ? 1 : 0;
            if (last) g_sw_fwht_ctr[slot] = 0u;
            is_last = last;
        }
        STRATA_HIP_LDS_BARRIER();
        if (!is_last) return;
        __threadfence();
        for (int t = warp; t < NT; t += 4) {
            if (t0 + t >= N) continue;
            const float* src = tmp + static_cast<size_t>(t0 + t) * rows + tile * 128 + lane * 4;
            const float4 v4 = q4_ldcg4(src);
            float v[4] = { v4.x, v4.y, v4.z, v4.w };
            strata::ling32::gpu::dev::fwht128_warp(v, lane);
            *reinterpret_cast<float4*>(out + static_cast<size_t>(t0 + t) * out_stride + tile * 128 + lane * 4) =
                make_float4(v[0], v[1], v[2], v[3]);
        }
    }
}

__global__ void __launch_bounds__(128, 4) k_fwht128_tile(
    const float* __restrict__ tmp, int rows, int N,
    float* __restrict__ out, int out_stride) {
    const int warp  = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int tile  = blockIdx.x * 4 + warp;
    const int tiles = rows >> 7;
    const int t     = blockIdx.y;
    if (tile >= tiles || t >= N) return;
    const float* src = tmp + static_cast<size_t>(t) * rows + tile * 128 + lane * 4;
    const float4 v4 = q4_ldcg4(src);
    float v[4] = { v4.x, v4.y, v4.z, v4.w };
    strata::ling32::gpu::dev::fwht128_warp(v, lane);
    *reinterpret_cast<float4*>(out + static_cast<size_t>(t) * out_stride + tile * 128 + lane * 4) =
        make_float4(v[0], v[1], v[2], v[3]);
}

}  // namespace

void gemv2_swiglu_fwht128_s8(const uint8_t* Wg, const uint8_t* Wu, int rows, int K, const float* act, int N,
                             float* tmp, float* out, int out_stride, cudaStream_t s) {
    if (N <= 0 || rows <= 0) return;
    const int tiles = rows >> 7;
    if (tiles <= 0) return;
    const int grid_y = (N <= 1) ? N : ((N <= 4) ? (N + 3) / 4 : (N + 7) / 8);
    const bool can_fuse = static_cast<int64_t>(tiles) * grid_y <= kSwFwhtMaxSlots;
    const dim3 grid(tiles * kSwFwhtBpt, grid_y);
    if (can_fuse) {
        if (N <= 1) k_gemv2_swiglu_fwht128_s8<1, true><<<grid, 128, 0, s>>>(Wg, Wu, rows, K, act, N, tmp, out, out_stride);
        else if (N <= 4) k_gemv2_swiglu_fwht128_s8<4, true><<<grid, 128, 0, s>>>(Wg, Wu, rows, K, act, N, tmp, out, out_stride);
        else k_gemv2_swiglu_fwht128_s8<8, true><<<grid, 128, 0, s>>>(Wg, Wu, rows, K, act, N, tmp, out, out_stride);
    } else {
        if (N <= 1) k_gemv2_swiglu_fwht128_s8<1, false><<<grid, 128, 0, s>>>(Wg, Wu, rows, K, act, N, tmp, out, out_stride);
        else if (N <= 4) k_gemv2_swiglu_fwht128_s8<4, false><<<grid, 128, 0, s>>>(Wg, Wu, rows, K, act, N, tmp, out, out_stride);
        else k_gemv2_swiglu_fwht128_s8<8, false><<<grid, 128, 0, s>>>(Wg, Wu, rows, K, act, N, tmp, out, out_stride);
        k_fwht128_tile<<<dim3((tiles + 3) / 4, N), 128, 0, s>>>(tmp, rows, N, out, out_stride);
    }
}

void gemv_s8f(const uint8_t* W, int rows, int K, const float* x, int N, float* out, int out_stride, cudaStream_t s, int nt_hip_opt) {
    if (N <= 0 || rows <= 0 || K <= 0 || !W || !x || !out) return;
    dispatch_s8<true>(W, nullptr, rows, K, x, N, out, out_stride, s, nt_hip_opt);
}

void gemv_s8_split(const int8_t* q, const float* ep, int rows, int K, const float* x, int N, float* out, int out_stride, cudaStream_t s, int nt_hip_opt) {
    if (N <= 0 || rows <= 0 || K <= 0 || !q || !ep || !x || !out) return;
    dispatch_s8<false>(q, ep, rows, K, x, N, out, out_stride, s, nt_hip_opt);
}

}  // namespace strata::q4lite::gpu
