// src/kernels/cuda/dflash2.cu - the small kernels of the DFlash2 drafter. See include/strata/kernels/dflash2.hpp.
#include "strata/kernels/dflash2.hpp"
#include "strata/kernels/df2_topk_lane.hpp"
#include "strata/kernels/df2_topk_sorted_runs.hpp"
#include "strata/kernels/df2_sm86_live_work.hpp"
#include "strata/kernels/dflash2_mask.hpp"

#include "strata/kernels/dp4a.hpp"
#include "strata/core/hip_wave32_primitives.cuh"
#include "strata/kernels/gfx_arch.hpp"
#include "s26_tsum.cuh"
#if defined(__HIP_PLATFORM_AMD__) && defined(__gfx1101__)
#include "../hip/swift_rdna3_asm_df2_head_q6k_w7_gfx1101.hpp"
#endif

#if !defined(__HIPCC__)
#include <cuda_bf16.h>
#endif
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <type_traits>

#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "dflash2.cu requires Wave32 (gfx1101)");
#endif

namespace strata::kernels {
namespace {
#include "dflash2_kernels.cuh"

__device__ __forceinline__ void df2_lds_barrier() {
    STRATA_HIP_LDS_BARRIER();
}

inline int df2_parse_env_int(const char* name, int def) noexcept {
    const char* e = std::getenv(name);
    if (e == nullptr || e[0] == '\0') return def;
    errno = 0;
    char* end = nullptr;
    const long parsed = std::strtol(e, &end, 10);
    if (end == e) return def;
    if (errno == ERANGE || parsed > INT_MAX) return INT_MAX;
    if (parsed < INT_MIN) return INT_MIN;
    return static_cast<int>(parsed);
}

inline int df2_env_gemm4() noexcept {
    static const int v = df2_parse_env_int("STRATA_DF2_GEMM4", 0);
    return v;
}

inline int df2_env_gemm() noexcept {
    static const int v = df2_parse_env_int("STRATA_DF2_GEMM", 1);
    return v;
}

#if !defined(__HIPCC__)
inline bool df2_env_attn_tc_ok() noexcept {
    const bool v = []() {
        const char* e = std::getenv("STRATA_DF2_ATTN_TC");
        return !(e && e[0] == '0');
    }();
    return v;
}

inline bool df2_env_gemm_tc_ok() noexcept {
    const bool v = []() {
        const char* e = std::getenv("STRATA_DF2_GEMM_TC");
        return !(e && e[0] == '0');
    }();
    return v;
}
#endif

#if STRATA_DF2_TC_SM80
__device__ __forceinline__ void df2_mma_s8_m16n8k32(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Exact bit-parallel conversion of four 4-bit unsigned nibbles q in [0..15] to signed int8 (q - 8).
__device__ __forceinline__ uint32_t df2_u4x4_to_s8x4(uint32_t q) {
    return (q & 0x07070707u) | ((~q & 0x08080808u) * 0x1Fu);
}

template <bool Q4>
__device__ __forceinline__ void df2_tc_load_a(const uint8_t* base_q0, const uint8_t* base_q1,
                                              int st, int g, int bi, int tig,
                                              uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
    if constexpr (Q4) {
        const uint4 r0 = __ldg(reinterpret_cast<const uint4*>(base_q0 + (size_t) st * 2048 + g * 256 + bi * 16));
        const uint4 r1 = __ldg(reinterpret_cast<const uint4*>(base_q1 + (size_t) st * 2048 + g * 256 + bi * 16));
        const uint32_t w0_lo = (tig < 2) ? r0.x : r0.y, w0_hi = (tig < 2) ? r0.z : r0.w;
        const uint32_t w1_lo = (tig < 2) ? r1.x : r1.y, w1_hi = (tig < 2) ? r1.z : r1.w;
        const int sh = (tig & 1) ? 4 : 0;
        a0 = df2_u4x4_to_s8x4((w0_lo >> sh) & 0x0F0F0F0Fu);
        a2 = df2_u4x4_to_s8x4((w0_hi >> sh) & 0x0F0F0F0Fu);
        a1 = df2_u4x4_to_s8x4((w1_lo >> sh) & 0x0F0F0F0Fu);
        a3 = df2_u4x4_to_s8x4((w1_hi >> sh) & 0x0F0F0F0Fu);
    } else {
        const uint8_t* p0 = base_q0 + (size_t) st * 4096 + g * 512 + bi * 32;
        const uint8_t* p1 = base_q1 + (size_t) st * 4096 + g * 512 + bi * 32;
        a0 = __ldg(reinterpret_cast<const uint32_t*>(p0 + tig * 4));
        a2 = __ldg(reinterpret_cast<const uint32_t*>(p0 + 16 + tig * 4));
        a1 = __ldg(reinterpret_cast<const uint32_t*>(p1 + tig * 4));
        a3 = __ldg(reinterpret_cast<const uint32_t*>(p1 + 16 + tig * 4));
    }
}
#endif

template <bool Q4>
__global__ void __launch_bounds__(128) gemm_tc_kernel(Df2Segs segs, const int8_t* __restrict__ xq,
                                                      const float* __restrict__ xd, int n_in, int ncols) {
#if STRATA_DF2_TC_SM80
    __shared__ alignas(16) int8_t s_xq[8][512];   // 4,096 B
    __shared__ __align__(16) float s_xd[8][16];                 //   512 B
    __shared__ __align__(16) float s_out[4][16][8];             // 2,048 B

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, tig = lane & 3, t0 = 2 * tig, t1 = t0 + 1;
    const int row_g = blockIdx.x * 16;
    const Df2Seg sg = df2_pick(segs, row_g);
    const int row0 = row_g - sg.row0, nb = n_in >> 5, steps = nb >> 4;
    const size_t row_bytes = (size_t) (Q4 ? (n_in >> 1) : n_in);

    const uint8_t* base_q0 = reinterpret_cast<const uint8_t*>(sg.q) + (size_t) row0 * row_bytes;
    const uint8_t* base_q1 = base_q0 + (size_t) 8 * row_bytes;
    const __half* base_d0 = sg.d + (size_t) row0 * nb;
    const __half* base_d1 = base_d0 + (size_t) 8 * nb;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int n_in_i4 = n_in >> 4;
    const int4* xq4 = reinterpret_cast<const int4*>(xq);
    const int tot_i4 = ncols * 32;

    for (int st = 0; st < steps; ++st) {
        for (int i = tid; i < tot_i4; i += 128) {
            const int c = i >> 5, k4 = i & 31;
            *reinterpret_cast<int4*>(&s_xq[c][k4 * 16]) = __ldg(xq4 + (size_t) c * n_in_i4 + st * 32 + k4);
        }
        if (tid < ncols * 16) {
            const int c = tid >> 4, bi = tid & 15;
            s_xd[c][bi] = __ldg(xd + (size_t) c * nb + st * 16 + bi);
        }
        __syncthreads();

#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int bi = warp + s * 4;
            uint32_t a0, a1, a2, a3;
            df2_tc_load_a<Q4>(base_q0, base_q1, st, g, bi, tig, a0, a1, a2, a3);
            const float dw0 = __half2float(__ldg(base_d0 + (size_t) st * 128 + g * 16 + bi));
            const float dw1 = __half2float(__ldg(base_d1 + (size_t) st * 128 + g * 16 + bi));
            const uint32_t b0 = (g < ncols) ? *reinterpret_cast<const uint32_t*>(&s_xq[g][bi * 32 + tig * 4]) : 0u;
            const uint32_t b1 = (g < ncols) ? *reinterpret_cast<const uint32_t*>(&s_xq[g][bi * 32 + 16 + tig * 4]) : 0u;
            int32_t d[4] = {0, 0, 0, 0};
            df2_mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
            if (t0 < ncols) {
                const float dx0 = s_xd[t0][bi];
                acc[0] = fmaf(dw0 * dx0, (float) d[0], acc[0]);
                acc[2] = fmaf(dw1 * dx0, (float) d[2], acc[2]);
            }
            if (t1 < ncols) {
                const float dx1 = s_xd[t1][bi];
                acc[1] = fmaf(dw0 * dx1, (float) d[1], acc[1]);
                acc[3] = fmaf(dw1 * dx1, (float) d[3], acc[3]);
            }
        }
        __syncthreads();
    }

    s_out[warp][g][t0] = acc[0];
    s_out[warp][g][t1] = acc[1];
    s_out[warp][8 + g][t0] = acc[2];
    s_out[warp][8 + g][t1] = acc[3];
    __syncthreads();

    const int r = tid >> 3, c = tid & 7;
    if (c < ncols) {
        sg.y[(size_t) c * sg.n_out + row0 + r] =
            (s_out[0][r][c] + s_out[1][r][c]) + (s_out[2][r][c] + s_out[3][r][c]);
    }
#else
    (void) segs; (void) xq; (void) xd; (void) n_in; (void) ncols;
#endif
}

template <bool Q4>
__global__ void __launch_bounds__(128) gemm_batch_tc_kernel(Df2Segs segs, const int8_t* __restrict__ xq,
                                                            const float* __restrict__ xd, int n_in, int ncols) {
#if STRATA_DF2_TC_SM80
    __shared__ alignas(16) int8_t s_xq[64][128];  // 8,192 B
    __shared__ __align__(16) float s_xd[64][4];                 // 1,024 B
    __shared__ __align__(16) float s_out[4][16][8];             // 2,048 B

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, tig = lane & 3, t0 = 2 * tig, t1 = t0 + 1;
    const int row_g = blockIdx.x * 16, c_base = blockIdx.y * 64;
    const int nc = min(64, ncols - c_base);
    if (nc <= 0) return;

    const Df2Seg sg = df2_pick(segs, row_g);
    const int row0 = row_g - sg.row0, nb = n_in >> 5, steps = nb >> 4, n_in_i4 = n_in >> 4;
    const int4* xq4 = reinterpret_cast<const int4*>(xq);
    const size_t row_bytes = (size_t) (Q4 ? (n_in >> 1) : n_in);

    const uint8_t* base_q0 = reinterpret_cast<const uint8_t*>(sg.q) + (size_t) row0 * row_bytes;
    const uint8_t* base_q1 = base_q0 + (size_t) 8 * row_bytes;
    const __half* base_d0 = sg.d + (size_t) row0 * nb;
    const __half* base_d1 = base_d0 + (size_t) 8 * nb;

    float acc[8][4];
#pragma unroll
    for (int ct = 0; ct < 8; ++ct) acc[ct][0] = acc[ct][1] = acc[ct][2] = acc[ct][3] = 0.0f;

    const int tot_i4 = nc * 8, tot_d = nc * 4;
    for (int st = 0; st < steps; ++st) {
        for (int s = 0; s < 4; ++s) {
            for (int i = tid; i < tot_i4; i += 128) {
                const int c = i >> 3, k4 = i & 7;
                *reinterpret_cast<int4*>(&s_xq[c][k4 * 16]) =
                    __ldg(xq4 + (size_t) (c_base + c) * n_in_i4 + st * 32 + s * 8 + k4);
            }
            for (int i = tid; i < tot_d; i += 128) {
                const int c = i >> 2, bi4 = i & 3;
                s_xd[c][bi4] = __ldg(xd + (size_t) (c_base + c) * nb + st * 16 + s * 4 + bi4);
            }
            __syncthreads();

            const int bi = s * 4 + warp;
            uint32_t a0, a1, a2, a3;
            df2_tc_load_a<Q4>(base_q0, base_q1, st, g, bi, tig, a0, a1, a2, a3);
            const float dw0 = __half2float(__ldg(base_d0 + (size_t) st * 128 + g * 16 + bi));
            const float dw1 = __half2float(__ldg(base_d1 + (size_t) st * 128 + g * 16 + bi));

#pragma unroll
            for (int ct = 0; ct < 8; ++ct) {
                const int c0 = ct * 8;
                if (c0 >= nc) break;
                const int cg = c0 + g;
                const uint32_t b0 = (cg < nc) ? *reinterpret_cast<const uint32_t*>(&s_xq[cg][warp * 32 + tig * 4]) : 0u;
                const uint32_t b1 = (cg < nc) ? *reinterpret_cast<const uint32_t*>(&s_xq[cg][warp * 32 + 16 + tig * 4]) : 0u;
                int32_t d[4] = {0, 0, 0, 0};
                df2_mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
                if (c0 + t0 < nc) {
                    const float dx0 = s_xd[c0 + t0][warp];
                    acc[ct][0] = fmaf(dw0 * dx0, (float) d[0], acc[ct][0]);
                    acc[ct][2] = fmaf(dw1 * dx0, (float) d[2], acc[ct][2]);
                }
                if (c0 + t1 < nc) {
                    const float dx1 = s_xd[c0 + t1][warp];
                    acc[ct][1] = fmaf(dw0 * dx1, (float) d[1], acc[ct][1]);
                    acc[ct][3] = fmaf(dw1 * dx1, (float) d[3], acc[ct][3]);
                }
            }
            __syncthreads();
        }
    }

    const int r = tid >> 3, c = tid & 7;
    for (int ct = 0; ct < 8; ++ct) {
        const int c0 = ct * 8;
        if (c0 >= nc) break;
        s_out[warp][g][t0] = acc[ct][0];
        s_out[warp][g][t1] = acc[ct][1];
        s_out[warp][8 + g][t0] = acc[ct][2];
        s_out[warp][8 + g][t1] = acc[ct][3];
        __syncthreads();
        if (c0 + c < nc) {
            sg.y[(size_t) (c_base + c0 + c) * sg.n_out + row0 + r] =
                (s_out[0][r][c] + s_out[1][r][c]) + (s_out[2][r][c] + s_out[3][r][c]);
        }
        __syncthreads();
    }
#else
    (void) segs; (void) xq; (void) xd; (void) n_in; (void) ncols;
#endif
}

__device__ __forceinline__ void quant_block(float v, int blk, int col, int K, int8_t* __restrict__ xq, float* __restrict__ xd) {
    const int lane = threadIdx.x & 31;
    const float amax = df2_wave_max(fabsf(v));
    const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
    xq[(size_t) col * (size_t) K + (size_t) blk * 32 + (size_t) lane] = (int8_t) __float2int_rn(v * inv);
    if (lane == 0) xd[(size_t) col * (size_t) (K / 32) + (size_t) blk] = amax / 127.0f;
}

__global__ void __launch_bounds__(256) quant_rows_kernel(const float* __restrict__ x, int K, int8_t* __restrict__ xq, float* __restrict__ xd) {
    const int blk = blockIdx.x * 8 + (threadIdx.x >> 5), col = blockIdx.y, lane = threadIdx.x & 31;
    if (blk * 32 >= K) return;
    quant_block(x[(size_t) col * K + blk * 32 + lane], blk, col, K, xq, xd);
}

// Exact wire-unpack candidate: binary16-high bits were admitted on host only
// if the original FP32 low 16 bits were zero. Same quant_block, same F32 bits.
#if !defined(__HIPCC__)
__global__ void __launch_bounds__(256) quant_rows_bf16_bits_kernel(
    const uint16_t* __restrict__ x,int K,int8_t* __restrict__ xq,float* __restrict__ xd) {
    const int blk=blockIdx.x*8+(threadIdx.x>>5),col=blockIdx.y,lane=threadIdx.x&31;
    if(blk*32>=K)return;
    const uint32_t bits=uint32_t(x[(size_t)col*K+blk*32+lane])<<16;
    quant_block(__uint_as_float(bits),blk,col,K,xq,xd);
}
#endif

__global__ void __launch_bounds__(256) rms_quant_kernel(const float* __restrict__ h, const float* __restrict__ gamma, float* __restrict__ xn, int N, float eps,
                                 int8_t* __restrict__ xq, float* __restrict__ xd) {
    const int col = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ __align__(16) float red[8];
    float ss = 0.0f;
    for (int i = tid; i < N; i += 256) { const float v = h[(size_t) col * N + i]; ss += v * v; }
    ss = df2_wave_sum(ss);
    if (lane == 0) red[warp] = ss;
    df2_lds_barrier();
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += red[w];
    const float scale = rsqrtf(tot / (float) N + eps);
    for (int blk = warp; blk * 32 < N; blk += 8) {
        const int i = blk * 32 + lane;
        const float v = h[(size_t) col * N + i] * scale * gamma[i];
        if (xn) xn[(size_t) col * N + i] = v;
        quant_block(v, blk, col, N, xq, xd);
    }
}

#if (defined(__HIP_PLATFORM_AMD__) && defined(__linux__)) || !defined(__HIPCC__)
// Match rms_quant_kernel's lane order and runtime division, then retain
// quant_block's values in registers instead of reading back the first mask.
// Only the second group fans out; the anchor never touches any mask row.
__global__ void __launch_bounds__(256) mask_rms_quant_kernel(float* __restrict__ h, const float* __restrict__ gamma,
                                                            float* __restrict__ xn, int N, float eps, int8_t* __restrict__ xq, float* __restrict__ xd) {
    const int col = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ __align__(16) float red[8];
    float ss = 0.0f;
    for (int i = tid; i < N; i += 256) { const float v = h[(size_t) col * N + i]; ss += v * v; }
    ss = df2_wave_sum(ss);
    if (lane == 0) red[warp] = ss;
    df2_lds_barrier();
    float tot = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += red[w];
    const float scale = rsqrtf(tot / (float) N + eps);
    for (int blk = warp; blk * 32 < N; blk += 8) {
        const int i = blk * 32 + lane;
        const float raw = h[(size_t) col * N + i];
        const float v = raw * scale * gamma[i];
        const float amax = df2_wave_max(fabsf(v));
        const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
        const int8_t code = (int8_t) __float2int_rn(v * inv);
        const float d = amax / 127.0f;
        const size_t col_off = (size_t) col * (size_t) N + (size_t) i;
        const size_t n_blks = (size_t) (N / 32);
        xn[col_off] = v;
        xq[col_off] = code;
        if (lane == 0) xd[(size_t) col * n_blks + (size_t) blk] = d;
        if (col == 1) {
#pragma unroll
            for (int r = 2; r < kDf2Rows; ++r) {
                const size_t r_off = (size_t) r * (size_t) N + (size_t) i;
                h[r_off] = raw;
                xn[r_off] = v;
                xq[r_off] = code;
                if (lane == 0) xd[(size_t) r * n_blks + (size_t) blk] = d;
            }
        }
    }
}
#endif

__global__ void __launch_bounds__(256) conv_quant_kernel(const float* __restrict__ x, const float* __restrict__ dyn, int dyn_stride, const float* __restrict__ base, int H, int group,
                                  int8_t* __restrict__ xq, float* __restrict__ xd) {
    const int blk = blockIdx.x * 8 + (threadIdx.x >> 5), b = blockIdx.y, lane = threadIdx.x & 31;
    if (blk * 32 >= H) return;
    const int c = blk * 32 + lane, groups = H / group;
    float acc = 0.0f;
#pragma unroll
    for (int o = 0; o < 2; ++o) {
        if (b - o < 0) continue;
        const float k = base[o * H + c] + dyn[(size_t) b * dyn_stride + o * groups + c / group];
        acc = fmaf(k, x[(size_t) (b - o) * H + c], acc);
    }
    quant_block(acc, blk, b, H, xq, xd);
}

template<int Begin>
__global__ void __launch_bounds__(1024) conv_rms_quant_kernel(const float* __restrict__ x, const float* __restrict__ dyn,
                                                              int dyn_stride, const float* __restrict__ base, float* __restrict__ h,
                                                              const float* __restrict__ gamma, float* __restrict__ xn, int H, int group,
                                                              float eps, int8_t* __restrict__ xq, float* __restrict__ xd) {
#include "dflash2_conv_rms_body.inl"
}

#if !defined(__HIPCC__)
template<bool Planar>
__global__ void __launch_bounds__(1024) final_rms_sm86_kernel(
        const float* __restrict__ x, const float* __restrict__ dyn, int dyn_stride,
        const float* __restrict__ base, float* __restrict__ h,const float* __restrict__ gamma,
        float* __restrict__ xn,int H,int group,float eps,int8_t* __restrict__ xq,float* __restrict__ xd) {
    constexpr int Begin=1;
#define STRATA_DF2_TERMINAL_RMS 1
#include "dflash2_conv_rms_body.inl"
#undef STRATA_DF2_TERMINAL_RMS
}
#endif

#if defined(__HIP_PLATFORM_AMD__) && defined(__linux__)
template<int Begin, bool Planar>
__global__ void __launch_bounds__(1024) swift_final_rms_kernel(const float* __restrict__ x, const float* __restrict__ dyn,
                                                              int dyn_stride, const float* __restrict__ base, float* __restrict__ h,
                                                              const float* __restrict__ gamma, float* __restrict__ xn,
                                                              float eps, int8_t* __restrict__ xq, float* __restrict__ xd) {
    constexpr int H = 2048, group = 16;
#define STRATA_DF2_TERMINAL_RMS 1
#include "dflash2_conv_rms_body.inl"
#undef STRATA_DF2_TERMINAL_RMS
}
#endif

__device__ __forceinline__ float df2_norm_rope_elem(float x, float gamma_d, const float* __restrict__ table,
                                                    int r, int d, float eps, float* red, float* y) {
    const float ss = df2_wave_sum(x * x);
    if ((d & 31) == 0) red[d >> 5] = ss;
    df2_lds_barrier();
    const float v = x * rsqrtf((red[0] + red[1] + red[2] + red[3]) / (float) HD + eps) * gamma_d;
    y[d] = v;
    df2_lds_barrier();
    const int i = d & 63;
    const float c = table[((size_t) r * 2 + 0) * 64 + i], sn = table[((size_t) r * 2 + 1) * 64 + i];
    return d < 64 ? v * c - y[d + 64] * sn : v * c + y[d - 64] * sn;
}

__global__ void __launch_bounds__(HD) norm_rope_qk_kernel(const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ gq, const float* __restrict__ gk,
                                    const float* __restrict__ table, float* __restrict__ qo, float* __restrict__ ko, int q_heads, int k_heads, float eps) {
    const int r = blockIdx.x, hh = blockIdx.y, d = threadIdx.x;
    const bool isq = hh < q_heads;
    const int h = isq ? hh : hh - q_heads, heads = isq ? q_heads : k_heads;
    const float* in = isq ? q : k;
    const float* gamma = isq ? gq : gk;
    float* out = isq ? qo : ko;
    __shared__ __align__(16) float red[4];
    __shared__ __align__(16) float y[HD];
    const size_t idx = ((size_t) r * heads + h) * HD + d;
    out[idx] = df2_norm_rope_elem(in[idx], gamma[d], table, r, d, eps, red, y);
}

template<bool PackedRing = false>
__global__ void __launch_bounds__(HD) kv_ring_kernel(const float* __restrict__ kin, const float* __restrict__ vin, const float* __restrict__ gk, const int32_t* __restrict__ pos,
                               const float* __restrict__ table, void* __restrict__ kring, void* __restrict__ vring, int slots, int heads, float eps,
                               int64_t* __restrict__ tag, const int32_t* __restrict__ epoch_ptr) {
    const int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    __shared__ __align__(16) float red[4];
    __shared__ __align__(16) float y[HD];
    const size_t in_idx = ((size_t) r * heads + h) * HD + d;
    const float rot = df2_norm_rope_elem(kin[in_idx], gk[d], table, r, d, eps, red, y);
    int slot = (int) (pos[r] % slots);
    if (slot < 0) slot += slots;
    const size_t at = df2_ring_element(h,slot,slots,HD,d);
#if !defined(__HIPCC__)
    if constexpr (PackedRing) {
        // K used cvt.bf16x2, V used scalar cvt.bf16 in the old TC reader.
        const auto k_pair=__floats2bfloat162_rn(rot,rot);
        static_cast<uint16_t*>(kring)[at]=__bfloat16_as_ushort(__low2bfloat16(k_pair));
        static_cast<uint16_t*>(vring)[at]=__bfloat16_as_ushort(__float2bfloat16_rn(vin[in_idx]));
    } else
#endif
    {
        static_cast<float*>(kring)[at] = rot;
        static_cast<float*>(vring)[at] = vin[in_idx];
    }
    if (tag != nullptr && epoch_ptr != nullptr && h == 0 && d == 0) {
        tag[slot] = ((int64_t) *epoch_ptr << 32) | (int64_t) (uint32_t) pos[r];
    }
}

__global__ void __launch_bounds__(256) swiglu_quant_kernel(const float* __restrict__ gate, const float* __restrict__ up, int I, int8_t* __restrict__ xq, float* __restrict__ xd) {
    const int blk = blockIdx.x * 8 + (threadIdx.x >> 5), b = blockIdx.y, lane = threadIdx.x & 31;
    if (blk * 32 >= I) return;
    const size_t i = (size_t) b * I + blk * 32 + lane;
    const float g = gate[i];
    quant_block(g / (1.0f + __expf(-g)) * up[i], blk, b, I, xq, xd);
}

__global__ void __launch_bounds__(256) q8_tile_kernel(const uint8_t* __restrict__ blocks, int8_t* __restrict__ qs, __half* __restrict__ dpl, int n_in, int64_t count) {
    const int64_t b = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= count) return;
    const int nb = n_in >> 5;
    const int64_t row = b / nb;
    const int blk = (int) (b - row * nb);
    const int64_t g = row >> 3;
    const int r = (int) (row & 7), st = blk >> 4, bi = blk & 15;
    const uint8_t* src = blocks + b * 34;
    const uint16_t dh = (uint16_t) src[0] | ((uint16_t) src[1] << 8);
    dpl[(g * 8 * nb) + (int64_t) st * 128 + r * 16 + bi] = __ushort_as_half(dh);
    int8_t* o = qs + g * 8 * n_in + (int64_t) st * 4096 + r * 512 + bi * 32;
#pragma unroll
    for (int i = 0; i < 32; ++i) o[i] = (int8_t) src[2 + i];
}

__global__ void __launch_bounds__(256) q4_tile_kernel(const uint8_t* __restrict__ blocks, uint8_t* __restrict__ qs, __half* __restrict__ dpl, int n_in, int64_t count) {
    const int64_t b = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= count) return;
    const int nb = n_in >> 5;
    const int64_t row = b / nb;
    const int blk = (int) (b - row * nb);
    const int64_t g = row >> 3;
    const int r = (int) (row & 7), st = blk >> 4, bi = blk & 15;
    const uint8_t* src = blocks + b * 18;
    const uint16_t dh = (uint16_t) src[0] | ((uint16_t) src[1] << 8);
    dpl[(g * 8 * nb) + (int64_t) st * 128 + r * 16 + bi] = __ushort_as_half(dh);
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        uint32_t wd[2];
#pragma unroll
        for (int w = 0; w < 2; ++w) {
            uint32_t v = 0;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const uint8_t b_lo = src[2 + w * 8 + p], b_hi = src[2 + w * 8 + 4 + p];
                const uint32_t q_lo = half == 0 ? (b_lo & 15u) : (b_lo >> 4), q_hi = half == 0 ? (b_hi & 15u) : (b_hi >> 4);
                v |= (q_lo | (q_hi << 4)) << (p * 8);
            }
            wd[w] = v;
        }
        uint8_t* o = qs + g * 8 * (n_in >> 1) + (int64_t) st * 2048 + r * 256 + (bi * 2 + half) * 8;
        *reinterpret_cast<uint2*>(o) = make_uint2(wd[0], wd[1]);
    }
}

// ---- top-16
constexpr int TK_CHUNK_MAX = kDf2TopBlockSpan;
__device__ __forceinline__ bool better(float va, int ia, float vb, int ib) { return va > vb || (va == vb && ia < ib); }

template<bool LaneWinners>
__global__ void __launch_bounds__(256) topk_part_kernel(const float* __restrict__ logits, int n, float* __restrict__ cval, int32_t* __restrict__ cidx) {
    __shared__ __align__(16) float stock_vals[LaneWinners ? 1 : TK_CHUNK_MAX];
    extern __shared__ __align__(16) float lane_vals[];
    float* const vals = LaneWinners ? lane_vals : stock_vals;
    __shared__ int taken;
    __shared__ __align__(16) float wv[8];
    __shared__ __align__(16) int wi[8];
    const int row = blockIdx.x, blk = blockIdx.y, tid = threadIdx.x;
    const int cs = (n + kDf2TopBlocks - 1) / kDf2TopBlocks;
    const int c0 = blk * cs, c1 = min(c0 + cs, n);
    Df2LaneWinner local{};
    for (int i = tid; i < cs; i += 256) {
        const float v = (c0 + i < c1) ? logits[(size_t) row * n + c0 + i] : -INFINITY;
        vals[i] = v;
        if constexpr (LaneWinners) local.offer(v, i);
    }
    // The candidate never reads or mutates another lane's source stripe.
    // Its first cross-lane exchange is wv/wi below, not the source array.
    if constexpr (!LaneWinners) df2_lds_barrier();
    for (int k = 0; k < kDf2TopK; ++k) {
        float bv = local.score;
        int bi = local.index;
        if constexpr (!LaneWinners) {
            for (int i = tid; i < cs; i += 256)
                if (better(vals[i], i, bv, bi)) { bv = vals[i]; bi = i; }
        }
        df2_topk_step<16>(bv, bi);
        df2_topk_step<8>(bv, bi);
        df2_topk_step<4>(bv, bi);
        df2_topk_step<2>(bv, bi);
        df2_topk_step<1>(bv, bi);
        if ((tid & 31) == 0) { wv[tid >> 5] = bv; wi[tid >> 5] = bi; }
        df2_lds_barrier();
        if (tid < 32) {
            float v = tid < 8 ? wv[tid] : -INFINITY;
            int ix = tid < 8 ? wi[tid] : 0x7fffffff;
            df2_topk_step<4>(v, ix);
            df2_topk_step<2>(v, ix);
            df2_topk_step<1>(v, ix);
            if (tid == 0) {
                const size_t o = ((size_t) row * kDf2TopBlocks + blk) * kDf2TopK + k;
                cval[o] = v;
                cidx[o] = v == -INFINITY ? -1 : c0 + ix;
                if constexpr (LaneWinners) taken = v == -INFINITY ? -1 : ix;
                else if (v != -INFINITY) vals[ix] = -INFINITY;
            }
        }
        df2_lds_barrier();
        if constexpr (LaneWinners) {
            const int winner = taken;
            if (k + 1 < kDf2TopK && winner >= 0 && (winner & 255) == tid) {
                vals[winner] = -INFINITY;
                local = df2_scan_lane(vals, cs, tid);
            }
            // Do not overwrite taken while another wave is still reading
            // it. The next iteration's first barrier precedes the write.
        }
    }
}

#if !defined(__HIPCC__)
__global__ void __launch_bounds__(256) topk_wide_part_sm86_kernel(const float* logits,int n,float* cv,int32_t* ci) {
    const int row=blockIdx.x,blk=blockIdx.y,tid=threadIdx.x;
    const int64_t start=int64_t(n)*blk/kDf2TopBlocks,end=int64_t(n)*(blk+1)/kDf2TopBlocks;
    Df2WideStripe stripe;
    for(int64_t i=start+tid;i<end;i+=256)stripe.offer(logits[size_t(row)*n+i],int(i));
    int cursor=0;
    __shared__ float ws[8];
    __shared__ int wi[8],winner;
    for(int k=0;k<kDf2TopK;++k) {
        float v=cursor<stripe.size?stripe.score[cursor]:-INFINITY;
        int id=cursor<stripe.size?stripe.id[cursor]:INT_MAX;
        df2_topk_step<16>(v,id);df2_topk_step<8>(v,id);df2_topk_step<4>(v,id);df2_topk_step<2>(v,id);df2_topk_step<1>(v,id);
        if(!(tid&31)){ws[tid/32]=v;wi[tid/32]=id;}
        __syncthreads();
        if(tid<32){
            v=tid<8?ws[tid]:-INFINITY;id=tid<8?wi[tid]:INT_MAX;
            df2_topk_step<4>(v,id);df2_topk_step<2>(v,id);df2_topk_step<1>(v,id);
            if(!tid){
                const size_t o=(size_t(row)*kDf2TopBlocks+blk)*kDf2TopK+k;
                cv[o]=v;ci[o]=id!=INT_MAX?id:-1;winner=id;
            }
        }
        __syncthreads();
        if(cursor<stripe.size && stripe.id[cursor]==winner)++cursor;
    }
}
#endif
__global__ void __launch_bounds__(256) topk_merge_kernel(const float* __restrict__ cval, const int32_t* __restrict__ cidx, const int32_t* __restrict__ idx_map,
                                  float* __restrict__ val, int32_t* __restrict__ tok) {
    constexpr int NC = kDf2TopBlocks * kDf2TopK;
    __shared__ __align__(16) float sv[NC];
    __shared__ __align__(16) int si[NC];
    __shared__ __align__(16) float wv[8];
    __shared__ __align__(16) int wi[8], wp[8];
    const int row = blockIdx.x, tid = threadIdx.x;
    for (int i = tid; i < NC; i += 256) { sv[i] = cval[(size_t) row * NC + i]; si[i] = cidx[(size_t) row * NC + i]; }
    df2_lds_barrier();
    for (int k = 0; k < kDf2TopK; ++k) {
        float bv = -INFINITY;
        int bi = 0x7fffffff, bp = -1;
        for (int i = tid; i < NC; i += 256)
            if (si[i] >= 0 && better(sv[i], si[i], bv, bi)) { bv = sv[i]; bi = si[i]; bp = i; }
        df2_topk_step3<16>(bv, bi, bp);
        df2_topk_step3<8>(bv, bi, bp);
        df2_topk_step3<4>(bv, bi, bp);
        df2_topk_step3<2>(bv, bi, bp);
        df2_topk_step3<1>(bv, bi, bp);
        if ((tid & 31) == 0) { wv[tid >> 5] = bv; wi[tid >> 5] = bi; wp[tid >> 5] = bp; }
        df2_lds_barrier();
        if (tid < 32) {
            float v = tid < 8 ? wv[tid] : -INFINITY;
            int ix = tid < 8 ? wi[tid] : 0x7fffffff;
            int p = tid < 8 ? wp[tid] : -1;
            df2_topk_step3<4>(v, ix, p);
            df2_topk_step3<2>(v, ix, p);
            df2_topk_step3<1>(v, ix, p);
            if (tid == 0) {
                if (p >= 0) si[p] = -1;
                val[(size_t) row * kDf2TopK + k] = v;
                tok[(size_t) row * kDf2TopK + k] = p >= 0 ? (idx_map ? idx_map[ix] : ix) : 0;
            }
        }
        df2_lds_barrier();
    }
}

#if !defined(__HIP_PLATFORM_AMD__)
// Existing part kernel emits 64 sorted top-16 runs. Keep one live head per
// run rather than repeatedly scanning all 1024 entries in shared memory.
// Same total ordering (logit, original column index), map only after merge.
__global__ void __launch_bounds__(64) topk_merge_sorted_sm86_kernel(
    const float* __restrict__ cval, const int32_t* __restrict__ cidx,
    const int32_t* __restrict__ idx_map, float* __restrict__ val, int32_t* __restrict__ tok) {
    static_assert(kDf2TopBlocks == 64);
    const int run = threadIdx.x, row = blockIdx.x;
    const size_t base = ((size_t)row*kDf2TopBlocks + run)*kDf2TopK;
    const float* scores = cval + base;
    const int32_t* ids = cidx + base;
    Df2RunHead head{};
    head.load(scores, ids, kDf2TopK);
    __shared__ __align__(16) float warp_v[2];
    __shared__ __align__(16) int warp_i[2];
    __shared__ __align__(16) int warp_run[2];
    __shared__ int winner;
    for (int k=0; k<kDf2TopK; ++k) {
        float v = head.value.score;
        int ix = head.value.index;
        int src = head.valid() ? run : -1;
        df2_topk_step3<16>(v,ix,src);
        df2_topk_step3<8>(v,ix,src);
        df2_topk_step3<4>(v,ix,src);
        df2_topk_step3<2>(v,ix,src);
        df2_topk_step3<1>(v,ix,src);
        if ((run&31)==0) { warp_v[run/32]=v; warp_i[run/32]=ix; warp_run[run/32]=src; }
        __syncthreads();
        if (run==0) {
            const int w=better(warp_v[1],warp_i[1],warp_v[0],warp_i[0]) ? 1 : 0;
            winner=warp_run[w];
            const size_t out=(size_t)row*kDf2TopK+k;
            val[out]=warp_v[w];
            tok[out]=winner>=0 ? (idx_map ? idx_map[warp_i[w]] : warp_i[w]) : 0;
        }
        __syncthreads();
        if (run==winner && k+1<kDf2TopK) head.advance(scores,ids,kDf2TopK);
        // All lanes consume winner before the next iteration's publication.
        // The first CTA barrier of that iteration precedes its next write.
    }
}
#endif

__device__ __forceinline__ float q4row_at(const uint8_t* row, int i) {
    const uint8_t* blk = row + (size_t) (i >> 5) * 18;
    const float d = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(blk)));
    const int j = i & 31, byte = blk[2 + (j & 15)];
    return (float) ((j < 16 ? (byte & 15) : (byte >> 4)) - 8) * d;
}

template <bool Q4,bool SuccQ4=Q4>
__global__ void __launch_bounds__(256) select_kernel(const float* __restrict__ hp, const float* __restrict__ unary, const int32_t* __restrict__ tok,
                              const uint16_t* __restrict__ pred_cb, const uint16_t* __restrict__ succ_cb, int rank, int rows,
                              const int32_t* __restrict__ anchor_tok, int32_t* __restrict__ out_tok, float* __restrict__ out_prob) {
    __shared__ __align__(16) float vp[256];
    __shared__ __align__(16) float sc[kDf2TopK];
    __shared__ int prev;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    if (tid == 0) prev = *anchor_tok;
    df2_lds_barrier();
    for (int i = 0; i < rows; ++i) {
        if constexpr (Q4) vp[tid] = q4row_at(reinterpret_cast<const uint8_t*>(pred_cb) + (size_t) prev * (rank / 32 * 18), tid) * hp[(size_t) i * rank + tid];
        else vp[tid] = bf16f(pred_cb[(size_t) prev * rank + tid]) * hp[(size_t) i * rank + tid];
        df2_lds_barrier();
        for (int j = w * 2; j < w * 2 + 2; ++j) {
            const int t = tok[(size_t) i * kDf2TopK + j];
            float acc = 0.0f;
            if constexpr (SuccQ4) {
                const uint8_t* row = reinterpret_cast<const uint8_t*>(succ_cb) + (size_t) t * (rank / 32 * 18);
#pragma unroll
                for (int e = 0; e < 8; ++e) acc = fmaf(q4row_at(row, lane * 8 + e), vp[lane * 8 + e], acc);
            } else {
                const uint4 raw = *reinterpret_cast<const uint4*>(succ_cb + (size_t) t * rank + lane * 8);
                const uint32_t u[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    acc = fmaf(__uint_as_float(u[e] << 16), vp[lane * 8 + e * 2], acc);
                    acc = fmaf(__uint_as_float(u[e] & 0xffff0000u), vp[lane * 8 + e * 2 + 1], acc);
                }
            }
            acc = df2_wave_sum(acc);
            if (lane == 0) sc[j] = unary[(size_t) i * kDf2TopK + j] + acc;
        }
        df2_lds_barrier();
        if (tid < 32) {
            const float sj = tid < kDf2TopK ? sc[tid] : -INFINITY;
            float bv = sj;
            int bj = tid < kDf2TopK ? tid : 0x7fffffff;
            df2_topk_step<8>(bv, bj);
            df2_topk_step<4>(bv, bj);
            df2_topk_step<2>(bv, bj);
            df2_topk_step<1>(bv, bj);
            float z = (tid < kDf2TopK && isfinite(sj) && isfinite(bv)) ? __expf(sj - bv) : 0.0f;
            z += df2_xmov_f32<8>(z);
            z += df2_xmov_f32<4>(z);
            z += df2_xmov_f32<2>(z);
            z += df2_xmov_f32<1>(z);
            if (tid == 0) {
                const int safe_bj = (bj >= 0 && bj < kDf2TopK) ? bj : 0;
                out_tok[i] = tok[(size_t) i * kDf2TopK + safe_bj];
                out_prob[i] = (z > 0.0f && isfinite(z)) ? (1.0f / z) : 0.0f;
                prev = out_tok[i];
            }
        }
        df2_lds_barrier();
    }
}

__global__ void __launch_bounds__(256) tap_rows_kernel(const float* __restrict__ R, float* __restrict__ out, int64_t out_stride, int64_t n, int hc) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (i >= n) return;
    float s = 0.0f;
    for (int c = 0; c < hc; ++c) s += R[((size_t) r * hc + c) * n + i];
    out[(size_t) r * out_stride + i] = s / (float) hc;
}

__global__ void __launch_bounds__(256) tap_gr_kernel(const float* __restrict__ R, int64_t R_stride, const float* __restrict__ bo, int64_t bo_stride,
                              const float* __restrict__ inject, int64_t inj_stride, float* __restrict__ out, int64_t out_stride, int64_t n, int hc) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (i >= n) return;
    const float inv_hc = 1.0f / (float) hc;
    float wsum = 0.0f, rs = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const float x = inject[(size_t) r * inj_stride + c] * inv_hc;
        wsum += 2.0f / (1.0f + __expf(-x));
        rs += R[(size_t) r * R_stride + (size_t) c * n + i];
    }
    out[(size_t) r * out_stride + i] = (rs + bo[(size_t) r * bo_stride + i] * wsum) * inv_hc;
}

}  // namespace

void df2_tap_gr(const float* R, int64_t R_stride, const float* bo, int64_t bo_stride, const float* inject, int64_t inj_stride, float* out, int64_t out_stride,
                int rows, int64_t n_embd, int hc, void* stream) {
    if (rows <= 0 || n_embd <= 0 || hc <= 0 || !R || !bo || !inject || !out) return;
    tap_gr_kernel<<<dim3((unsigned) ((n_embd + 255) / 256), (unsigned) rows), 256, 0, (cudaStream_t) stream>>>(R, R_stride, bo, bo_stride, inject, inj_stride, out,
                                                                                                  out_stride, n_embd, hc);
    check("tap_gr");
}

void df2_conv(const float* x, const float* dyn, int dyn_stride, const float* base, const float* resid, float* out, int rows, int H, int group,
              void* stream) {
    if (rows <= 0 || H <= 0 || group <= 0 || !x || !dyn || !base || !out) return;
    const int64_t n = (int64_t) rows * (int64_t) H;
    conv_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(x, dyn, dyn_stride, base, resid, out, rows, H, group);
    check("conv");
}

void df2_rope_table(const int32_t* pos, int rows, float theta, float* table, void* stream) {
    if (rows <= 0 || !pos || !table) return;
    rope_table_kernel<<<(unsigned) rows, 64, 0, (cudaStream_t) stream>>>(pos, rows, theta, table);
    check("rope_table");
}

static void df2_attention_impl(const float* q, const void* kring, const void* vring, const float* kblk, const float* vblk, const int32_t* anchor_pos,
                   int ring_slots, int window, float* part, void* xq, float* xd, void* stream, const int64_t* tag, const int32_t* epoch,
                   int nh, int nkv, bool causal, int live_queries, bool skip_empty, bool general_tc, bool packed_ring,bool tight=false) {
    // This controls only queries and merge output. Keep all key tiles,
    // including masked V lanes; zero*Inf must not change to zero*zero.
    const bool prefix = causal && live_queries > 0 && live_queries < kDf2Rows;
    const int n_qgrp = nh >> 2;
    if (!df2_tc_group_geometry(nh,nkv) ||
        ring_slots <= 0 || window <= 0 || (tag != nullptr && epoch == nullptr) ||
        !q || !kring || !vring || !kblk || !vblk || !anchor_pos || !part || !xq || !xd) {
        if (packed_ring) throw std::invalid_argument("df2_attention_sm86_bf16: invalid ring geometry");
        return;
    }
    const auto* krf=static_cast<const float*>(kring);
    const auto* vrf=static_cast<const float*>(vring);
    const int attn_variant = g_attn_variant.load(std::memory_order_relaxed);
#if defined(__HIP_PLATFORM_AMD__)
    if (attn_variant == 0 && df2_attn_wmma_enabled()) {
        const dim3 grid(n_qgrp, kDf2MaxChunks);
        if (prefix && live_queries <= 4)
            attn_part_wmma_gfx11_kernel<true><<<grid, 128, 0, (cudaStream_t) stream>>>(q, krf, vrf, kblk, vblk, anchor_pos, ring_slots, window, part, tag, epoch, nh, nkv, causal);
        else
            attn_part_wmma_gfx11_kernel<false><<<grid, 128, 0, (cudaStream_t) stream>>>(q, krf, vrf, kblk, vblk, anchor_pos, ring_slots, window, part, tag, epoch, nh, nkv, causal);
        check("attn_part_wmma_gfx11");
    } else
#elif !defined(__HIPCC__)
    const bool tc_env_ok = df2_env_attn_tc_ok();
    const Df2DevicePropsEntry* props = tc_env_ok ? df2_current_device_props() : nullptr;
    if (props != nullptr && props->cc_major >= 8 && ((nh == 32 && nkv == 8) || general_tc)) {
        const dim3 grid(n_qgrp,df2_part_chunks(window,skip_empty,tight));
        const bool generic = nh!=32 || nkv!=8;
#define DF2_TC_LAUNCH(G,E,P) attn_part_tc_kernel<G,E,P><<<grid,128,0,(cudaStream_t)stream>>>(q, kring, vring, kblk, vblk, anchor_pos, ring_slots, window, part, attn_variant, tag, epoch, causal, nh, nkv)
#define DF2_TC_SELECT(P) do { \
        if (generic) { \
            if (skip_empty) DF2_TC_LAUNCH(true,true,P); \
            else DF2_TC_LAUNCH(true,false,P); \
        } else { \
            if (skip_empty) DF2_TC_LAUNCH(false,true,P); \
            else DF2_TC_LAUNCH(false,false,P); \
        } \
    } while(false)
        if (packed_ring) DF2_TC_SELECT(true);
        else DF2_TC_SELECT(false);
#undef DF2_TC_SELECT
#undef DF2_TC_LAUNCH
        check("attn_part_tc");
    } else
#endif
    {
        if (packed_ring) throw std::runtime_error("df2_attention_sm86_bf16: required Tensor Core route unavailable");
#if !defined(__HIPCC__)
        if (skip_empty)
            attn_part_kernel<true><<<dim3(n_qgrp,df2_part_chunks(window,true,tight)),128,0,(cudaStream_t)stream>>>(q,krf,vrf,kblk,vblk,anchor_pos,ring_slots,window,part,attn_variant,tag,epoch,nh,nkv,causal);
        else
#endif
            attn_part_kernel<false><<<dim3(n_qgrp, kDf2MaxChunks), 128, 0, (cudaStream_t) stream>>>(q, krf, vrf, kblk, vblk, anchor_pos, ring_slots, window, part, attn_variant, tag, epoch, nh, nkv, causal);
        check("attn_part");
    }
#if !defined(__HIPCC__)
    if (skip_empty) {
        if (prefix)
            attn_merge_kernel<true,true><<<dim3(live_queries*kDf2Gqa,n_qgrp),HD,0,(cudaStream_t)stream>>>(part,static_cast<int8_t*>(xq),xd,nh,anchor_pos,window);
        else
            attn_merge_kernel<false,true><<<n_qgrp*32,HD,0,(cudaStream_t)stream>>>(part,static_cast<int8_t*>(xq),xd,nh,anchor_pos,window);
    } else
#endif
    if (prefix)
        attn_merge_kernel<true,false><<<dim3(live_queries * kDf2Gqa, n_qgrp), HD, 0, (cudaStream_t) stream>>>(part, static_cast<int8_t*>(xq), xd, nh,anchor_pos,window);
    else
        attn_merge_kernel<false,false><<<n_qgrp * 32, HD, 0, (cudaStream_t) stream>>>(part, static_cast<int8_t*>(xq), xd, nh,anchor_pos,window);
    check("attn_merge");
}

void df2_attention(const float* q,const float* kring,const float* vring,const float* kblk,const float* vblk,const int32_t* anchor_pos,
                   int ring_slots,int window,float* part,void* xq,float* xd,void* stream,const int64_t* tag,const int32_t* epoch,
                   int nh,int nkv,bool causal,int live_queries) {
    df2_attention_impl(q,kring,vring,kblk,vblk,anchor_pos,ring_slots,window,part,xq,xd,stream,tag,epoch,nh,nkv,causal,live_queries,false,false,false);
}
#if !defined(__HIPCC__)
void df2_final_rms_sm86(const float* x,const float* dyn,int dyn_stride,const float* base,float* h,
        const float* gamma,float* fn,int rows,int H,int group,float eps,void* xq,float* xd,void* stream) {
    if(rows<=0 || rows>=kDf2Rows || H<=0 || H>3072 || H%32 || group<=0 || H%group ||
       !x || !dyn || !base || !h || !gamma || !fn || ((xq==nullptr)!=(xd==nullptr)))
        throw std::invalid_argument("df2_final_rms_sm86: invalid rows/geometry or output");
    auto cs=static_cast<cudaStream_t>(stream);
    if(xq)final_rms_sm86_kernel<true><<<rows,1024,0,cs>>>(x,dyn,dyn_stride,base,h,gamma,fn,H,group,eps,static_cast<int8_t*>(xq),xd);
    else final_rms_sm86_kernel<false><<<rows,1024,0,cs>>>(x,dyn,dyn_stride,base,h,gamma,fn,H,group,eps,nullptr,nullptr);
    check("final_rms_sm86");
}
void df2_attention_sm86(const float* q,const float* kring,const float* vring,const float* kblk,const float* vblk,const int32_t* anchor_pos,
                   int ring_slots,int window,float* part,void* xq,float* xd,void* stream,const int64_t* tag,const int32_t* epoch,
                   int nh,int nkv,bool causal,int live_queries,bool skip_empty,bool general_tc,bool tight) {
    df2_attention_impl(q,kring,vring,kblk,vblk,anchor_pos,ring_slots,window,part,xq,xd,stream,tag,epoch,nh,nkv,causal,live_queries,skip_empty,general_tc,false,tight);
 }
void df2_attention_sm86_bf16(const float* q,const uint16_t* kring,const uint16_t* vring,const float* kblk,const float* vblk,const int32_t* anchor_pos,
                   int ring_slots,int window,float* part,void* xq,float* xd,void* stream,const int64_t* tag,const int32_t* epoch,
                   int nh,int nkv,bool causal,int live_queries,bool skip_empty,bool general_tc,bool tight) {
    df2_attention_impl(q,kring,vring,kblk,vblk,anchor_pos,ring_slots,window,part,xq,xd,stream,tag,epoch,nh,nkv,causal,live_queries,skip_empty,general_tc,true,tight);
}
#endif

void df2_conv_rms_quant(const float* x, const float* dyn, int dyn_stride, const float* base, float* h, const float* gamma, float* xn, int rows, int H, int group,
                        float eps, void* xq, float* xd, void* stream, int begin_row) {
    if (rows <= 0 || rows > kDf2Rows || H <= 0 || (H & 31) != 0 || group <= 0 || (H % group) != 0 || !x || !dyn || !base || !h || !gamma || !xq || !xd) return;
    if (H > 3 * 1024) throw std::invalid_argument("df2_conv_rms_quant: H too large");
    if (begin_row != 0 && (begin_row != 1 || rows >= kDf2Rows))
        throw std::invalid_argument("df2_conv_rms_quant: invalid absolute row span");
    if (begin_row)
        conv_rms_quant_kernel<1><<<(unsigned) rows, 1024, 0, (cudaStream_t) stream>>>(
            x, dyn, dyn_stride, base, h, gamma, xn, H, group, eps, static_cast<int8_t*>(xq), xd);
    else
        conv_rms_quant_kernel<0><<<(unsigned) rows, 1024, 0, (cudaStream_t) stream>>>(
            x, dyn, dyn_stride, base, h, gamma, xn, H, group, eps, static_cast<int8_t*>(xq), xd);
    check("conv_rms_quant");
}

#if defined(__HIP_PLATFORM_AMD__) && defined(__linux__)
void df2_swift_final_rms(const float* x, const float* dyn, int dyn_stride, const float* base, float* h, const float* gamma,
                        float* fn, int rows, int begin, float eps, void* xq, float* xd, void* stream) {
    if (begin < 0 || begin > 1 || rows < 1 || rows > kDf2Rows - begin || !fn || ((xq == nullptr) != (xd == nullptr)))
        throw std::invalid_argument("df2_swift_final_rms: invalid final output span");
    const auto cs = static_cast<cudaStream_t>(stream);
    auto* codes = static_cast<int8_t*>(xq);
    if (begin == 0) {
        if (codes) swift_final_rms_kernel<0,true><<<rows,1024,0,cs>>>(x,dyn,dyn_stride,base,h,gamma,fn,eps,codes,xd);
        else swift_final_rms_kernel<0,false><<<rows,1024,0,cs>>>(x,dyn,dyn_stride,base,h,gamma,fn,eps,nullptr,nullptr);
    } else {
        if (codes) swift_final_rms_kernel<1,true><<<rows,1024,0,cs>>>(x,dyn,dyn_stride,base,h,gamma,fn,eps,codes,xd);
        else swift_final_rms_kernel<1,false><<<rows,1024,0,cs>>>(x,dyn,dyn_stride,base,h,gamma,fn,eps,nullptr,nullptr);
    }
    check("swift_final_rms");
}
#endif

void df2_norm_rope_qk(const float* q, const float* k, const float* gq, const float* gk, const float* table, float* qo, float* ko, int rows, int q_heads, int k_heads,
                      float eps, void* stream) {
    if (rows <= 0 || q_heads < 0 || k_heads < 0 || q_heads + k_heads <= 0 || !table) return;
    if ((q_heads > 0 && (!q || !gq || !qo)) || (k_heads > 0 && (!k || !gk || !ko))) return;
    norm_rope_qk_kernel<<<dim3((unsigned) rows, (unsigned) (q_heads + k_heads)), HD, 0, (cudaStream_t) stream>>>(q, k, gq, gk, table, qo, ko, q_heads, k_heads, eps);
    check("norm_rope_qk");
}

void df2_kv_ring(const float* kin, const float* vin, const float* gk, const int32_t* pos, const float* table, float* kring, float* vring, int slots, int rows,
                 int heads, float eps, void* stream, int64_t* tag, const int32_t* epoch) {
    if (rows <= 0 || heads <= 0 || slots <= 0 || (tag != nullptr && epoch == nullptr) || !kin || !vin || !gk || !pos || !table || !kring || !vring) return;
    kv_ring_kernel<false><<<dim3((unsigned) rows, (unsigned) heads), HD, 0, (cudaStream_t) stream>>>(kin, vin, gk, pos, table, kring, vring, slots, heads, eps, tag, epoch);
    check("kv_ring");
}

#if !defined(__HIPCC__)
void df2_kv_ring_sm86_bf16(const float* kin,const float* vin,const float* gk,const int32_t* pos,const float* table,
                 uint16_t* kring,uint16_t* vring,int slots,int rows,int heads,float eps,void* stream,int64_t* tag,const int32_t* epoch) {
    if (rows<=0 || heads<=0 || slots<=0 || (tag && !epoch) || !kin || !vin || !gk || !pos || !table || !kring || !vring)
        throw std::invalid_argument("df2_kv_ring_sm86_bf16: invalid ring geometry");
    kv_ring_kernel<true><<<dim3((unsigned)rows,(unsigned)heads),HD,0,(cudaStream_t)stream>>>(kin,vin,gk,pos,table,kring,vring,slots,heads,eps,tag,epoch);
    check("kv_ring_sm86_bf16");
}
#endif

void df2_rope_inv(float theta, double* inv, void* stream) {
    if (!inv) return;
    rope_inv_kernel<<<1, 64, 0, (cudaStream_t) stream>>>(theta, inv);
    check("rope_inv");
}

void df2_rope_table_inv(const int32_t* pos, int rows, const double* inv, float* table, void* stream) {
    if (rows <= 0 || !pos || !inv || !table) return;
    rope_table_inv_kernel<<<(unsigned) rows, 64, 0, (cudaStream_t) stream>>>(pos, rows, inv, table);
    check("rope_table_inv");
}

#if !defined(__HIPCC__)
__global__ void __launch_bounds__(64) iota_rope_sm86_kernel(
        int32_t* __restrict__ pos,int32_t pos0,const double* __restrict__ inv,float* __restrict__ table) {
    const int row=blockIdx.x, i=threadIdx.x, p=pos0+row;
    if (!i) pos[row]=p;
    df2_rope_write_cos_sin_f32(static_cast<float>(inv[i]),p,table,row,i);
}
void df2_iota_rope_sm86(int32_t* pos,int32_t pos0,int rows,const double* inv,float* table,void* stream) {
    if (rows<=0 || !pos || !inv || !table || pos0<0 || rows-1>INT32_MAX-pos0)
        throw std::invalid_argument("df2_iota_rope_sm86: invalid position span");
    iota_rope_sm86_kernel<<<rows,64,0,(cudaStream_t)stream>>>(pos,pos0,inv,table);
    check("iota_rope_sm86");
}
__global__ void __launch_bounds__(64) rope_table_inv_sm86_live_kernel(
    const int32_t* __restrict__ pos, int live_context, const double* __restrict__ inv, float* __restrict__ table) {
    const int r=df2_sm86_rope_slot(blockIdx.x,live_context), i=threadIdx.x;
    df2_rope_write_cos_sin_f32(static_cast<float>(inv[i]),pos[r],table,r,i);
}
void df2_rope_table_inv_sm86_live(const int32_t* pos,int live_context,const double* inv,float* table,void* stream) {
    if (live_context<=0 || live_context>8 || !pos || !inv || !table) return;
    rope_table_inv_sm86_live_kernel<<<live_context+8,64,0,(cudaStream_t)stream>>>(pos,live_context,inv,table);
    check("rope_table_inv_sm86_live");
}
#endif


void df2_iota_pos(int32_t* pos, int32_t pos0, int rows, void* stream) {
    if (rows <= 0 || !pos) return;
    iota_pos_kernel<<<(rows + 255) / 256, 256, 0, (cudaStream_t) stream>>>(pos, pos0, rows);
    check("iota_pos");
}

#if defined(__HIPCC__) && defined(__linux__)
void df2_swift_iota_rope(int32_t* pos, int32_t pos0, int rows, const double* inv, float* table, void* stream) {
    if (rows <= 0 || !pos || !inv || !table) return;
    swift_iota_rope_kernel<<<rows, 64, 0, (cudaStream_t)stream>>>(pos, pos0, inv, table);
    check("swift_iota_rope");
}

bool df2_swift_context_grid(const Df2Mat* mats, int n, const void* xq, const float* xd, int in, int cols, void* stream) {
    if (!mats || !xq || !xd || cols <= 0 || (n != 1 && n != 2) || g_gemm_variant.load(std::memory_order_relaxed) ||
        !df2_swift_grid_shape(n, in, mats[0].n_out, n == 2 ? mats[1].n_out : 0, cols)) return false;
    Df2Segs segs{};
    segs.n = n;
    const bool q4 = mats[0].q4;
    int rows = 0;
    for (int i=0; i<n; ++i) {
        if (mats[i].q4 != q4 || !mats[i].w || !mats[i].y) return false;
        const auto* w = static_cast<const int8_t*>(mats[i].w);
        const auto* d = reinterpret_cast<const __half*>(w + size_t(mats[i].n_out) * in / (q4 ? 2 : 1));
        segs.s[i] = Df2Seg{w, d, mats[i].y, mats[i].n_out, rows};
        rows += mats[i].n_out;
    }
    const auto* q = static_cast<const int8_t*>(xq);
    auto cs = (cudaStream_t)stream;
    const unsigned tiles = (cols+7)/8;
    // Match gfx1101 defaults exactly: Q4 FC=26 and KV=31, Q8 FC=13 and KV=20.
    if (q4) {
        if (n == 1) swift_context_grid_kernel<true,2,2,1><<<dim3(rows/4,tiles),64,0,cs>>>(segs,q,xd,in,cols);
        else swift_context_grid_kernel<true,1,1,1><<<dim3(rows,tiles),32,0,cs>>>(segs,q,xd,in,cols);
    } else {
        if (n == 1) swift_context_grid_kernel<false,8,2,2><<<dim3(rows/16,tiles),256,0,cs>>>(segs,q,xd,in,cols);
        else swift_context_grid_kernel<false,4,1,8><<<dim3(rows/4,tiles),128,0,cs>>>(segs,q,xd,in,cols);
    }
    check("swift_context_grid");
    return true;
}
#endif

void df2_gemm_variant(int v) { g_gemm_variant.store(v, std::memory_order_relaxed); }
void df2_attention_variant(int v) { g_attn_variant.store(v, std::memory_order_relaxed); }

static int df2_q4_auto(int rows) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    const Df2DevicePropsEntry* props = df2_current_device_props();
    if (props != nullptr && props->is_rdna34) return rows <= 640 ? 31 : 26;
#endif
    (void) rows;
    return 17;
}
#ifndef DF2_Q4_AUTO
#define DF2_Q4_AUTO(rows) df2_q4_auto(rows)
#endif

static void df2_gemm_launch_chunk(const Df2Segs& segs, int rows, bool q4, int variant,
                                  const int8_t* xqp, const float* xd, int n_in, int ncols, cudaStream_t st) {
    if (q4) {
#define DF2_ROWS4_CASE(V, W, R, U) case V: gemm4_rows_kernel<W, R, U><<<(rows / 8) * (8 / R) / W, W * 32, 0, st>>>(segs, xqp, xd, n_in, ncols); break;
        switch (variant) {
            DF2_ROWS4_CASE(10, 4, 4, 2) DF2_ROWS4_CASE(11, 4, 2, 2) DF2_ROWS4_CASE(12, 4, 1, 2)
            DF2_ROWS4_CASE(13, 8, 2, 2) DF2_ROWS4_CASE(14, 8, 1, 2) DF2_ROWS4_CASE(15, 4, 2, 4)
            DF2_ROWS4_CASE(16, 4, 1, 4) DF2_ROWS4_CASE(17, 2, 2, 2) DF2_ROWS4_CASE(18, 8, 1, 4)
            DF2_ROWS4_CASE(19, 4, 4, 4) DF2_ROWS4_CASE(20, 4, 1, 8) DF2_ROWS4_CASE(21, 8, 1, 8)
            DF2_ROWS4_CASE(22, 8, 2, 4) DF2_ROWS4_CASE(23, 2, 1, 4) DF2_ROWS4_CASE(24, 1, 2, 2)
            DF2_ROWS4_CASE(25, 1, 4, 2) DF2_ROWS4_CASE(26, 2, 2, 1) DF2_ROWS4_CASE(27, 2, 4, 2)
            DF2_ROWS4_CASE(28, 1, 1, 2) DF2_ROWS4_CASE(29, 1, 2, 4) DF2_ROWS4_CASE(30, 2, 2, 4)
            DF2_ROWS4_CASE(31, 1, 1, 1) DF2_ROWS4_CASE(32, 1, 1, 4) DF2_ROWS4_CASE(33, 1, 1, 8)
            DF2_ROWS4_CASE(34, 2, 1, 2) DF2_ROWS4_CASE(36, 4, 2, 1) DF2_ROWS4_CASE(37, 8, 2, 1)
            DF2_ROWS4_CASE(38, 2, 1, 1) DF2_ROWS4_CASE(39, 4, 1, 1) DF2_ROWS4_CASE(40, 1, 2, 1)
            DF2_ROWS4_CASE(41, 1, 4, 1) DF2_ROWS4_CASE(42, 2, 4, 1) DF2_ROWS4_CASE(43, 4, 4, 1)
            DF2_ROWS4_CASE(44, 8, 1, 1) DF2_ROWS4_CASE(45, 1, 8, 1)
            case 2: gemm4_kernel<2><<<rows / 16, 64, 0, st>>>(segs, xqp, xd, n_in, ncols); break;
            default:
                if (rows % 32 == 0) gemm4_kernel<4><<<rows / 32, 128, 0, st>>>(segs, xqp, xd, n_in, ncols);
                else gemm4_kernel<2><<<rows / 16, 64, 0, st>>>(segs, xqp, xd, n_in, ncols);
                break;
        }
#undef DF2_ROWS4_CASE
        check("gemm4");
        return;
    }
#define DF2_ROWS_CASE(V, W, R, U) case V: gemm_rows_kernel<W, R, U><<<(rows / 8) * (8 / R) / W, W * 32, 0, st>>>(segs, xqp, xd, n_in, ncols); break;
    switch (variant) {
        DF2_ROWS_CASE(10, 4, 4, 2) DF2_ROWS_CASE(11, 4, 2, 2) DF2_ROWS_CASE(12, 4, 1, 2)
        DF2_ROWS_CASE(13, 8, 2, 2) DF2_ROWS_CASE(14, 8, 1, 2) DF2_ROWS_CASE(15, 4, 2, 4)
        DF2_ROWS_CASE(16, 4, 1, 4) DF2_ROWS_CASE(17, 2, 2, 2) DF2_ROWS_CASE(18, 8, 1, 4)
        DF2_ROWS_CASE(19, 4, 4, 4) DF2_ROWS_CASE(20, 4, 1, 8) DF2_ROWS_CASE(21, 8, 1, 8)
        DF2_ROWS_CASE(22, 8, 2, 4) DF2_ROWS_CASE(23, 2, 1, 4)
        case 3: gemm8_kernel<2, false><<<rows / 16, 64, 0, st>>>(segs, xqp, xd, n_in, ncols); break;
        case 4: gemm8_kernel<1, true, 2><<<rows / 8, 32, 0, st>>>(segs, xqp, xd, n_in, ncols); break;
        case 5: gemm8_kernel<2, true, 1><<<rows / 16, 64, 0, st>>>(segs, xqp, xd, n_in, ncols); break;
        case 6: gemm8_kernel<2, true, 4><<<rows / 16, 64, 0, st>>>(segs, xqp, xd, n_in, ncols); break;
        case 7:
            if (rows % 32 == 0) gemm8_kernel<4, true, 4><<<rows / 32, 128, 0, st>>>(segs, xqp, xd, n_in, ncols);
            else gemm8_kernel<2, true, 4><<<rows / 16, 64, 0, st>>>(segs, xqp, xd, n_in, ncols);
            break;
        case 8:
            if (rows % 64 == 0) gemm8_kernel<8, true, 2><<<rows / 64, 256, 0, st>>>(segs, xqp, xd, n_in, ncols);
            else gemm8_kernel<2, true><<<rows / 16, 64, 0, st>>>(segs, xqp, xd, n_in, ncols);
            break;
        case 9:
            if (rows % 32 == 0) gemm8_kernel<4, false><<<rows / 32, 128, 0, st>>>(segs, xqp, xd, n_in, ncols);
            else gemm8_kernel<2, false><<<rows / 16, 64, 0, st>>>(segs, xqp, xd, n_in, ncols);
            break;
        case 2: gemm8_kernel<2, true><<<rows / 16, 64, 0, st>>>(segs, xqp, xd, n_in, ncols); break;
        default:
            if (rows % 32 == 0) gemm8_kernel<4, true><<<rows / 32, 128, 0, st>>>(segs, xqp, xd, n_in, ncols);
            else gemm8_kernel<2, true><<<rows / 16, 64, 0, st>>>(segs, xqp, xd, n_in, ncols);
            break;
    }
#undef DF2_ROWS_CASE
    check("gemm8");
}

void df2_gemm(const Df2Mat* mats, int n, const void* xq, const float* xd, int n_in, int ncols, void* stream) {
    if (!mats || !xq || !xd || n < 1 || n > 3 || n_in <= 0 || n_in % 512 != 0 || ncols < 1)
        throw std::invalid_argument("df2_gemm: unsupported shape");
    Df2Segs segs{};
    int rows = 0;
    const bool q4 = mats[0].q4;
    for (int i = 0; i < n; ++i) {
        if (mats[i].n_out <= 0 || mats[i].n_out % 16 != 0 || !mats[i].w || !mats[i].y)
            throw std::invalid_argument("df2_gemm: n_out must be a positive multiple of 16");
        if (mats[i].q4 != q4) throw std::invalid_argument("df2_gemm: one launch, one weight format");
        const int8_t* q = static_cast<const int8_t*>(mats[i].w);
        segs.s[i] = Df2Seg{q, reinterpret_cast<const __half*>(q + (size_t) mats[i].n_out * (size_t) n_in / (q4 ? 2 : 1)), mats[i].y, mats[i].n_out, rows};
        rows += mats[i].n_out;
    }
    segs.n = n;
    const int8_t* xqp = static_cast<const int8_t*>(xq);
    cudaStream_t st = (cudaStream_t) stream;
#if !defined(__HIPCC__)
    if (ncols > 8) {
        const Df2DevicePropsEntry* props = df2_current_device_props();
        if (props != nullptr && props->cc_major >= 8 && (rows & 15) == 0) {
            const dim3 grid((unsigned) (rows / 16), (unsigned) ((ncols + 63) / 64));
            if (q4) {
                gemm_batch_tc_kernel<true><<<grid, 128, 0, st>>>(segs, xqp, xd, n_in, ncols);
                check("gemm4_batch_tc");
            } else {
                gemm_batch_tc_kernel<false><<<grid, 128, 0, st>>>(segs, xqp, xd, n_in, ncols);
                check("gemm8_batch_tc");
            }
            return;
        }
    } else {
        const bool tc_gemm_env_ok = df2_env_gemm_tc_ok();
        const Df2DevicePropsEntry* props = tc_gemm_env_ok ? df2_current_device_props() : nullptr;
        const int gv = g_gemm_variant.load(std::memory_order_relaxed);
        if (props != nullptr && props->cc_major >= 8 && gv == 0 && ncols >= 2 && rows >= 1024 && (rows & 15) == 0) {
            if (q4) {
                gemm_tc_kernel<true><<<rows / 16, 128, 0, st>>>(segs, xqp, xd, n_in, ncols);
                check("gemm4_tc");
            } else {
                gemm_tc_kernel<false><<<rows / 16, 128, 0, st>>>(segs, xqp, xd, n_in, ncols);
                check("gemm8_tc");
            }
            return;
        }
    }
#endif
    // Resolve variant, env overrides, and device properties once (hoisted out of the ncols > 8 chunk loop).
    int variant = 0;
    const int gv = g_gemm_variant.load(std::memory_order_relaxed);
    if (q4) {
        const int tune4 = df2_env_gemm4();
        variant = gv != 0 ? gv : tune4 >= 10 ? tune4 : tune4 != 0 ? 1 : DF2_Q4_AUTO(rows);
    } else {
        const int tune = df2_env_gemm();
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
        const Df2DevicePropsEntry* rdna_props = (gv == 0 && tune != 0) ? df2_current_device_props() : nullptr;
        if (rdna_props != nullptr && rdna_props->is_rdna34) {
            // gfx1101/RDNA34 verified via dflash2_gemm_bench (0 ULP bitwise): v19 (4w,R=4,U=4) & v15 (4w,R=2,U=4)
            // beat legacy v1 (V=232), v13, and v20 across all Q8 shapes (-9.6% qkv, -31% akp/sel).
            variant = (rows <= 512) ? 15 : 19;
        } else
#endif
        variant = gv != 0 ? gv
                  : tune == 0         ? (rows % 32 == 0 ? 1 : 2)
                  : rows <= 1024      ? 20
                  : rows <= 3072      ? 13
                  : rows >= 15000     ? 10
                                      : (rows % 32 == 0 ? 1 : 2);
    }
    if (ncols <= 8) {
        df2_gemm_launch_chunk(segs, rows, q4, variant, xqp, xd, n_in, ncols, st);
        return;
    }
    const int nb = n_in / 32;
    for (int c0 = 0; c0 < ncols; c0 += 8) {
        const int nc = (ncols - c0 < 8) ? (ncols - c0) : 8;
        Df2Segs sub = segs;
        for (int i = 0; i < n; ++i) {
            sub.s[i].y = segs.s[i].y + (size_t) c0 * (size_t) segs.s[i].n_out;
        }
        df2_gemm_launch_chunk(sub, rows, q4, variant, xqp + (size_t) c0 * (size_t) n_in,
                              xd + (size_t) c0 * (size_t) nb, n_in, nc, st);
    }
}

void df2_q4_tile(const void* blocks, void* qs, void* dpl, int n_in, int64_t count, void* stream) {
    if (count <= 0 || n_in < 512 || (n_in % 512) != 0 || !blocks || !qs || !dpl) return;
    q4_tile_kernel<<<(unsigned) ((count + 255) / 256), 256, 0, (cudaStream_t) stream>>>(static_cast<const uint8_t*>(blocks), static_cast<uint8_t*>(qs),
                                                                                         static_cast<__half*>(dpl), n_in, count);
    check("q4_tile");
}

void df2_quant_rows(const float* x, int K, int ncols, void* xq, float* xd, void* stream) {
    const int gx = (K / 32 + 7) / 8;
    if (K <= 0 || (K & 31) != 0 || ncols <= 0 || gx <= 0 || !x || !xq || !xd) return;
    quant_rows_kernel<<<dim3((unsigned) gx, (unsigned) ncols), 256, 0, (cudaStream_t) stream>>>(x, K, static_cast<int8_t*>(xq), xd);
    check("quant_rows");
}

#if !defined(__HIPCC__)
void df2_quant_rows_bf16_bits(const uint16_t* x,int K,int ncols,void* xq,float* xd,void* stream) {
    const int gx=(K/32+7)/8;
    if(K<=0||(K&31)!=0||ncols<=0||gx<=0||!x||!xq||!xd)return;
    quant_rows_bf16_bits_kernel<<<dim3((unsigned)gx,(unsigned)ncols),256,0,(cudaStream_t)stream>>>(
        x,K,static_cast<int8_t*>(xq),xd);
    check("quant_rows_bf16_bits");
}
#endif

#if defined(__HIP_PLATFORM_AMD__) && defined(__linux__)
void df2_mask_rms_quant(float* h, const float* gamma, float* xn, float eps, void* xq, float* xd, void* stream) {
    if (!h || !gamma || !xn || !xq || !xd) return;
    mask_rms_quant_kernel<<<2, 256, 0, (cudaStream_t) stream>>>(h, gamma, xn, 2048, eps, static_cast<int8_t*>(xq), xd);
    check("mask_rms_quant");
}
#endif

#if !defined(__HIPCC__)
void df2_mask_rms_quant_sm86(float* h,const float* gamma,float* xn,int width,float eps,void* xq,float* xd,void* stream) {
    if (width<=0 || width%32 || !h || !gamma || !xn || !xq || !xd) return;
    mask_rms_quant_kernel<<<2,256,0,(cudaStream_t)stream>>>(h,gamma,xn,width,eps,static_cast<int8_t*>(xq),xd);
    check("mask_rms_quant_sm86");
}
#endif

void df2_rms_quant(const float* h, const float* gamma, float* xn, int rows, int N, float eps, void* xq, float* xd, void* stream) {
    if (rows <= 0 || N <= 0 || (N & 31) != 0 || !h || !gamma || !xq || !xd) return;
    rms_quant_kernel<<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>(h, gamma, xn, N, eps, static_cast<int8_t*>(xq), xd);
    check("rms_quant");
}

void df2_conv_quant(const float* x, const float* dyn, int dyn_stride, const float* base, int rows, int H, int group, void* xq, float* xd, void* stream) {
    const int gx = (H / 32 + 7) / 8;
    if (rows <= 0 || H <= 0 || (H & 31) != 0 || group <= 0 || (H % group) != 0 || gx <= 0 || !x || !dyn || !base || !xq || !xd) return;
    conv_quant_kernel<<<dim3((unsigned) gx, (unsigned) rows), 256, 0, (cudaStream_t) stream>>>(x, dyn, dyn_stride, base, H, group, static_cast<int8_t*>(xq), xd);
    check("conv_quant");
}

void df2_swiglu_quant(const float* gate, const float* up, int rows, int I, void* xq, float* xd, void* stream) {
    const int gx = (I / 32 + 7) / 8;
    if (rows <= 0 || I <= 0 || (I & 31) != 0 || gx <= 0 || !gate || !up || !xq || !xd) return;
    swiglu_quant_kernel<<<dim3((unsigned) gx, (unsigned) rows), 256, 0, (cudaStream_t) stream>>>(gate, up, I, static_cast<int8_t*>(xq), xd);
    check("swiglu_quant");
}

void df2_q8_tile(const void* blocks, void* qs, void* dpl, int n_in, int64_t count, void* stream) {
    if (count <= 0 || n_in < 512 || (n_in % 512) != 0 || !blocks || !qs || !dpl) return;
    q8_tile_kernel<<<(unsigned) ((count + 255) / 256), 256, 0, (cudaStream_t) stream>>>(static_cast<const uint8_t*>(blocks), static_cast<int8_t*>(qs),
                                                                                      static_cast<__half*>(dpl), n_in, count);
    check("q8_tile");
}

void df2_topk(const float* logits, int n, const int32_t* idx_map, int rows, uint32_t* scratch, float* val,
              int32_t* tok, void* stream, bool lane_winners) {
    if (rows <= 0 || n <= 0 || !logits || !scratch || !val || !tok) return;
    const int span = 1 + (n - 1) / kDf2TopBlocks;
    if (span > TK_CHUNK_MAX) throw std::invalid_argument("df2_topk: too many logits per row");
    float* cval = reinterpret_cast<float*>(scratch);
    int32_t* cidx = reinterpret_cast<int32_t*>(scratch + (size_t) rows * kDf2TopBlocks * kDf2TopK);
    const dim3 grid((unsigned) rows, kDf2TopBlocks);
#if defined(__HIP_PLATFORM_AMD__) && defined(__linux__)
    if (lane_winners)
        topk_part_kernel<true><<<grid, 256, (size_t) span * sizeof(float), (cudaStream_t) stream>>>(logits, n, cval, cidx);
    else
#else
    (void) lane_winners;
#endif
        topk_part_kernel<false><<<grid, 256, 0, (cudaStream_t) stream>>>(logits, n, cval, cidx);
    check("topk_part");
    topk_merge_kernel<<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>(cval, cidx, idx_map, val, tok);
    check("topk_merge");
}

#if !defined(__HIP_PLATFORM_AMD__)
void df2_topk_sm86(const float* logits, int n, const int32_t* idx_map, int rows,
                   uint32_t* scratch, float* val, int32_t* tok, void* stream,
                   bool lane_winners, bool sorted_merge,bool wide) {
    if(wide && n>kDf2TopBlocks*TK_CHUNK_MAX) {
        if(rows<=0 || !logits || !scratch || !val || !tok)return;
        auto cs=static_cast<cudaStream_t>(stream);
        float* cv=reinterpret_cast<float*>(scratch);
        int32_t* ci=reinterpret_cast<int32_t*>(scratch+size_t(rows)*kDf2TopBlocks*kDf2TopK);
        topk_wide_part_sm86_kernel<<<dim3(rows,kDf2TopBlocks),256,0,cs>>>(logits,n,cv,ci);
        check("topk_wide_part_sm86");
        topk_merge_sorted_sm86_kernel<<<rows,64,0,cs>>>(cv,ci,idx_map,val,tok);
        check("topk_wide_merge_sm86");
        return;
    }
    if (!lane_winners && !sorted_merge)
        return df2_topk(logits,n,idx_map,rows,scratch,val,tok,stream,false);
    if (rows<=0 || n<=0 || !logits || !scratch || !val || !tok) return;
    const int span=1+(n-1)/kDf2TopBlocks;
    if (span>TK_CHUNK_MAX) throw std::invalid_argument("df2_topk_sm86: too many logits per row");
    float* cval=reinterpret_cast<float*>(scratch);
    int32_t* cidx=reinterpret_cast<int32_t*>(scratch+(size_t)rows*kDf2TopBlocks*kDf2TopK);
    const dim3 grid((unsigned)rows,kDf2TopBlocks);
    if (lane_winners)
        topk_part_kernel<true><<<grid,256,(size_t)span*sizeof(float),(cudaStream_t)stream>>>(logits,n,cval,cidx);
    else
        topk_part_kernel<false><<<grid,256,0,(cudaStream_t)stream>>>(logits,n,cval,cidx);
    check("topk_part_sm86");
    if (sorted_merge)
        topk_merge_sorted_sm86_kernel<<<(unsigned)rows,64,0,(cudaStream_t)stream>>>(cval,cidx,idx_map,val,tok);
    else
        topk_merge_kernel<<<(unsigned)rows,256,0,(cudaStream_t)stream>>>(cval,cidx,idx_map,val,tok);
    check("topk_merge_sm86");
}
#endif

void df2_select(const float* hp, const float* unary, const int32_t* tok, const uint16_t* pred_cb, const uint16_t* succ_cb, int rank, int rows,
                const int32_t* anchor_tok, int32_t* out_tok, float* out_prob, void* stream, bool cb_q4) {
    if (rank != 256) throw std::invalid_argument("df2_select: the selector rank must be 256");
    if (rows <= 0 || !hp || !unary || !tok || !pred_cb || !succ_cb || !anchor_tok || !out_tok || !out_prob) return;
    if (cb_q4) select_kernel<true><<<1, 256, 0, (cudaStream_t) stream>>>(hp, unary, tok, pred_cb, succ_cb, rank, rows, anchor_tok, out_tok, out_prob);
    else select_kernel<false><<<1, 256, 0, (cudaStream_t) stream>>>(hp, unary, tok, pred_cb, succ_cb, rank, rows, anchor_tok, out_tok, out_prob);
    check("select");
}

#if !defined(__HIPCC__)
void df2_select_sm86(const float* hp,const float* unary,const int32_t* tok,const uint16_t* pred_cb,const uint16_t* succ_cb,
                     int rank,int rows,const int32_t* anchor_tok,int32_t* out_tok,float* out_prob,void* stream,bool pred_q4,bool succ_q4) {
    if(pred_q4==succ_q4) return df2_select(hp,unary,tok,pred_cb,succ_cb,rank,rows,anchor_tok,out_tok,out_prob,stream,pred_q4);
    if(rank!=256)throw std::invalid_argument("df2_select_sm86: selector rank must be 256");
    if(rows<=0 || !hp || !unary || !tok || !pred_cb || !succ_cb || !anchor_tok || !out_tok || !out_prob)return;
    if(pred_q4)select_kernel<true,false><<<1,256,0,(cudaStream_t)stream>>>(hp,unary,tok,pred_cb,succ_cb,rank,rows,anchor_tok,out_tok,out_prob);
    else select_kernel<false,true><<<1,256,0,(cudaStream_t)stream>>>(hp,unary,tok,pred_cb,succ_cb,rank,rows,anchor_tok,out_tok,out_prob);
    check("mixed selector");
}
#endif
void df2_tap_rows(const float* R, float* out, int64_t out_stride, int64_t n_embd, int hc, int rows, void* stream) {
    if (rows <= 0 || n_embd <= 0 || hc <= 0 || !R || !out) return;
    tap_rows_kernel<<<dim3((unsigned) ((n_embd + 255) / 256), (unsigned) rows), 256, 0, (cudaStream_t) stream>>>(R, out, out_stride, n_embd, hc);
    check("tap_rows");
}

}  // namespace strata::kernels
