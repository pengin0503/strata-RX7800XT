// src/q4lite/q4_moe_kernels.cuh - device helpers and MoE / tensor-core kernels split from q4_moe.cu.
#pragma once

namespace strata::q4lite::gpu {

namespace {

namespace dk = strata::ling32::gpu::dev;

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__)
#define Q4_LDCG(p) (*reinterpret_cast<const volatile float*>(p))   // data of other blocks, read after their fence
__device__ __forceinline__ float4 q4_ldcg4(const float* p) {
    using f32x4 = float __attribute__((ext_vector_type(4)));
    const f32x4 v = *reinterpret_cast<const volatile f32x4*>(p);
    return make_float4(v[0], v[1], v[2], v[3]);
}
#else
#define Q4_LDCG(p) __ldcg(p)
__device__ __forceinline__ float4 q4_ldcg4(const float* p) {
    return __ldcg(reinterpret_cast<const float4*>(p));
}
#endif
#define Q4_MOE_LDS_BARRIER() STRATA_HIP_LDS_BARRIER()
#if defined(__HIP_PLATFORM_AMD__) && defined(__gfx1101__)
// RX 7800 XT (gfx1101, RDNA3 Wave32): 6 blocks/CU on memory-bound k_gemv (24 waves/CU, 128 VGPR cap);
// keep 2 blocks/CU on register-heavy k_fused / k_grouped / k_tc to prevent VGPR spilling.
#define Q4_MOE_LB_GEMV      __launch_bounds__(128, 6)
#define Q4_MOE_LB_FUSED     __launch_bounds__(256, 2)
#define Q4_MOE_LB_GROUPED   __launch_bounds__(128, 2)
#define Q4_MOE_LB_SPLIT_ACT __launch_bounds__(256, 4)
#define Q4_MOE_LB_TC        __launch_bounds__(128, 2)
#else
#define Q4_MOE_LB_GEMV      __launch_bounds__(128, 4)
#define Q4_MOE_LB_FUSED     __launch_bounds__(256, 2)
#define Q4_MOE_LB_GROUPED   __launch_bounds__(128, 2)
#define Q4_MOE_LB_SPLIT_ACT __launch_bounds__(256, 4)
#define Q4_MOE_LB_TC        __launch_bounds__(128, 2)
#endif
constexpr unsigned kFull = 0xFFFFFFFFu;
#ifndef Q4_RB
#define Q4_RB 2
#endif
#ifndef Q4_SB_UNROLL
#if defined(STRATA_USE_HIP)
#define Q4_SB_UNROLL 2   // HIP: plain decode on the R9700 87.1 tok/s at 2, 83.9 at 8 (unroll 1: 86.9; 4 rows per warp 86.3)
#else
#define Q4_SB_UNROLL 8
#endif
#endif
#ifndef Q4_FRB
#define Q4_FRB 4
#endif
constexpr int kFRB = Q4_FRB;   // rows per warp in the fused kernel
constexpr int kRB = Q4_RB;   // rows per warp in the per-pair kernels
constexpr int kSbUnroll = Q4_SB_UNROLL;
constexpr int kGRB = 2;      // rows per warp in the grouped kernels
constexpr int kGNT = 16;     // pairs per tile in the grouped kernels

// ---------------------------------------------------------------------------------------------------------------------------------------------- small helpers
__device__ __forceinline__ int q4_dp4a(int a, int b, int c) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__) || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610)
    return __dp4a(a, b, c);
#else
    int r = c;   // sm_60 and the host pass: four signed byte products in plain integer arithmetic (no asm)
    r += static_cast<int>(static_cast<int8_t>(a)) * static_cast<int>(static_cast<int8_t>(b));
    r += static_cast<int>(static_cast<int8_t>(a >> 8)) * static_cast<int>(static_cast<int8_t>(b >> 8));
    r += static_cast<int>(static_cast<int8_t>(a >> 16)) * static_cast<int>(static_cast<int8_t>(b >> 16));
    r += static_cast<int>(static_cast<int8_t>(a >> 24)) * static_cast<int>(static_cast<int8_t>(b >> 24));
    return r;
#endif
}

__device__ __forceinline__ float warp_sum(float v) { return strata::core::wave32_reduce_sum_f32(v); }
__device__ __forceinline__ float warp_max(float v) { return strata::core::wave32_reduce_max_f32(v); }
__device__ __forceinline__ uint32_t ld16(const uint8_t* p) { return *reinterpret_cast<const uint16_t*>(p); }
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__)
// Non-temporal streaming loads for cold expert weight payloads on gfx1101 (preserves 64 MiB MALL for activations/scales/KV).
__device__ __forceinline__ uint32_t q4_nt_u8(const uint8_t* p) {
    return static_cast<uint32_t>(__builtin_nontemporal_load(p));
}
__device__ __forceinline__ uint32_t q4_nt_u16(const uint8_t* p) {
    return static_cast<uint32_t>(__builtin_nontemporal_load(reinterpret_cast<const uint16_t*>(p)));
}
__device__ __forceinline__ uint32_t q4_nt_u32(const uint8_t* p) {
    return __builtin_nontemporal_load(reinterpret_cast<const uint32_t*>(p));
}
template <int C>
__device__ __forceinline__ void q4_nt_load_w8(const uint8_t* pl, int idx0, uint32_t& w0, uint32_t& w1) {
    if constexpr (C == 8) {
        const uintptr_t a = reinterpret_cast<uintptr_t>(pl + idx0);
        if (a & 2u) {
            const uint32_t lo16 = q4_nt_u16(pl + idx0);
            const uint32_t mid32 = q4_nt_u32(pl + idx0 + 2);
            const uint32_t hi16 = q4_nt_u16(pl + idx0 + 6);
            w0 = lo16 | (mid32 << 16);
            w1 = (mid32 >> 16) | (hi16 << 16);
        } else {
            w0 = q4_nt_u32(pl + idx0);
            w1 = q4_nt_u32(pl + idx0 + 4);
        }
    } else if constexpr (C == 2 || C == 3) {
        const int nb2 = idx0 >> 2;
        const uint32_t c01 = q4_nt_u16(pl + nb2);
        const uint32_t c0 = c01 & 0xFFu, c1 = c01 >> 8;
        uint32_t a = (c0 & 3u) | (((c0 >> 2) & 3u) << 8) | (((c0 >> 4) & 3u) << 16) | (((c0 >> 6) & 3u) << 24);
        uint32_t b = (c1 & 3u) | (((c1 >> 2) & 3u) << 8) | (((c1 >> 4) & 3u) << 16) | (((c1 >> 6) & 3u) << 24);
        if constexpr (C == 3) {
            const uint32_t hb = q4_nt_u8(pl + 64 + (idx0 >> 3));
            a |= ((hb & 1u) << 2) | (((hb >> 1) & 1u) << 10) | (((hb >> 2) & 1u) << 18) | (((hb >> 3) & 1u) << 26);
            b |= (((hb >> 4) & 1u) << 2) | (((hb >> 5) & 1u) << 10) | (((hb >> 6) & 1u) << 18) | (((hb >> 7) & 1u) << 26);
        }
        w0 = a;
        w1 = b;
    } else {
        const int nb = idx0 >> 1;
        const uint32_t b01 = q4_nt_u16(pl + nb);
        const uint32_t b23 = q4_nt_u16(pl + nb + 2);
        const uint32_t b0 = b01 & 0xFFu, b1 = b01 >> 8, b2 = b23 & 0xFFu, b3 = b23 >> 8;
        uint32_t a = (b0 & 0xFu) | ((b0 >> 4) << 8) | ((b1 & 0xFu) << 16) | ((b1 >> 4) << 24);
        uint32_t b = (b2 & 0xFu) | ((b2 >> 4) << 8) | ((b3 & 0xFu) << 16) | ((b3 >> 4) << 24);
        if constexpr (C == 5) {
            const uint32_t hb = q4_nt_u8(pl + 128 + (idx0 >> 3));
            a |= ((hb & 1u) << 4) | (((hb >> 1) & 1u) << 12) | (((hb >> 2) & 1u) << 20) | (((hb >> 3) & 1u) << 28);
            b |= (((hb >> 4) & 1u) << 4) | (((hb >> 5) & 1u) << 12) | (((hb >> 6) & 1u) << 20) | (((hb >> 7) & 1u) << 28);
        } else if constexpr (C == 6) {
            const uint32_t h01 = q4_nt_u16(pl + 128 + (idx0 >> 2));
            const uint32_t h0 = h01 & 0xFFu, h1 = h01 >> 8;
            a |= ((h0 & 3u) << 4) | (((h0 >> 2) & 3u) << 12) | (((h0 >> 4) & 3u) << 20) | (((h0 >> 6) & 3u) << 28);
            b |= ((h1 & 3u) << 4) | (((h1 >> 2) & 3u) << 12) | (((h1 >> 4) & 3u) << 20) | (((h1 >> 6) & 3u) << 28);
        }
        w0 = a;
        w1 = b;
    }
}
#endif
__device__ __forceinline__ uint32_t swar_sub4(uint32_t x, uint32_t y) {   // per-byte x - y modulo 256
    return ((x | 0x80808080u) - (y & 0x7F7F7F7Fu)) ^ ((x ^ ~y) & 0x80808080u);
}

// u / 255.0f correctly rounded without the slow division (reciprocal, then one fma residual step): checked against the true division for all 256 values by q4_moe_test
__device__ __forceinline__ float div255(uint32_t u) {
    const float uf = __uint_as_float(u | 0x4B000000u) - 8388608.0f;
    const float rcp = 1.0f / 255.0f;
    const float q = uf * rcp;
    const float r = fmaf(-q, 255.0f, uf);
    return fmaf(r, rcp, q);
}

template <class F>
__device__ __forceinline__ void dispatch_code(int code, F&& f) {
    switch (code) {
    case 1: f(std::integral_constant<int, 1>()); break;
    case 2: f(std::integral_constant<int, 2>()); break;
    case 3: f(std::integral_constant<int, 3>()); break;
    case 4: f(std::integral_constant<int, 4>()); break;
    case 5: f(std::integral_constant<int, 5>()); break;
    case 6: f(std::integral_constant<int, 6>()); break;
    case 7: f(std::integral_constant<int, 7>()); break;
    case 8: f(std::integral_constant<int, 8>()); break;
    default: break;
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------------------- the shared table
// Codes 1 and 7 need a 2 KiB table in shared memory: the E8P codebook (256 x 8 bytes, copied from global memory) or the S1.5 trit LUT (byte b -> its 5 signed trits as 5 bytes, 8 bytes per entry).
// A block-uniform call: it contains a __syncthreads().
template <int C>
__device__ __forceinline__ void fill_tab(uint32_t* s_tab, const uint32_t* e8p, int tid, int nt) {
    if constexpr (C == 7) {
        uint4* dst4 = reinterpret_cast<uint4*>(s_tab);
        const uint4* src4 = reinterpret_cast<const uint4*>(e8p);
        for (int i = tid; i < 128; i += nt) dst4[i] = src4[i];
        Q4_MOE_LDS_BARRIER();
    } else if constexpr (C == 1) {
        for (int b = tid; b < 256; b += nt) {
            uint32_t lo = 0, hi = 0;
            if (b < 243) {
                int x = b;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    lo |= static_cast<uint32_t>((x % 3 - 1) & 0xFF) << (8 * j);
                    x /= 3;
                }
                hi = static_cast<uint32_t>((x % 3 - 1) & 0xFF);
            }
            s_tab[2 * b] = lo;
            s_tab[2 * b + 1] = hi;
        }
        Q4_MOE_LDS_BARRIER();
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------------------- weight unpack: 8 weights of a lane as 2 words of 4 bytes
// bytes are the unsigned bit patterns of codes 2..6 (q = byte - half) and signed int8 integers for codes 1, 7, 8
template <int C>
__device__ __forceinline__ void unpack8(const uint8_t* blk, int lane, const uint32_t* tab, uint32_t& w0, uint32_t& w1) {
    if constexpr (C == 7) {
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__)
        const uint32_t v = q4_nt_u16(blk + 6 + 2 * lane);
#else
        const uint32_t v = ld16(blk + 6 + 2 * lane);
#endif
        const uint32_t idx = v & 0xFFu, sg = v >> 8;
        const uint32_t m0 = tab[idx * 2], m1 = tab[idx * 2 + 1];
        const uint32_t n0 = (((sg & 15u) * 0x00204081u) & 0x01010101u) * 255u;
        const uint32_t n1 = ((((sg >> 4) & 15u) * 0x00204081u) & 0x01010101u) * 255u;
        w0 = swar_sub4(m0 ^ n0, n0);
        w1 = swar_sub4(m1 ^ n1, n1);
    } else if constexpr (C == 1) {
        const uint8_t* pl = blk + 6;
        const int p = 8 * lane, k0 = p / 5, o = p - 5 * k0;   // weights p .. p+7 sit in payload bytes k0 .. k0+2, starting at trit o of byte k0
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__)
        const int b0 = static_cast<int>(q4_nt_u8(pl + k0));
        const int b1 = static_cast<int>(q4_nt_u8(pl + k0 + 1));
        const int b2 = static_cast<int>(q4_nt_u8(pl + k0 + 2));
#else
        const int b0 = pl[k0], b1 = pl[k0 + 1], b2 = pl[k0 + 2];
#endif
        const uint64_t u0 = static_cast<uint64_t>(tab[2 * b0]) | (static_cast<uint64_t>(tab[2 * b0 + 1]) << 32);
        const uint64_t u1 = static_cast<uint64_t>(tab[2 * b1]) | (static_cast<uint64_t>(tab[2 * b1 + 1]) << 32);
        const uint64_t u2 = static_cast<uint64_t>(tab[2 * b2]) | (static_cast<uint64_t>(tab[2 * b2 + 1]) << 32);
        const uint64_t lo = u0 | (u1 << 40);          // trit bytes 0..7 of the 15-trit window
        const uint64_t hi = (u1 >> 24) | (u2 << 16);  // trit bytes 8..14
        const uint64_t win = (lo >> (8 * o)) | ((hi << (63 - 8 * o)) << 1);
        w0 = static_cast<uint32_t>(win);
        w1 = static_cast<uint32_t>(win >> 32);
    } else {
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__)
        q4_nt_load_w8<C>(blk + 6, 8 * lane, w0, w1);
#else
        uint32_t w[2];
        dk::load_w8<C>(blk + 6, 8 * lane, w);
        w0 = w[0];
        w1 = w[1];
#endif
    }
}

template <int C>
__device__ __forceinline__ uint32_t qprep(uint32_t w) { return code_signed(C) ? (w ^ 0x80808080u) : w; }   // signed codes: bytes become q + 128 (unsigned)
// weight j (0..3) of a word (after qprep) as the float q of the CPU reference, without the slow int -> float conversion: 2^23 + byte as float bits, minus 2^23 (+ 128 / - half), all exact
template <int C>
__device__ __forceinline__ float qval(uint32_t wp, int j) {
    if constexpr (code_signed(C)) {
        const float f = __uint_as_float(((wp >> (8 * j)) & 0xFFu) | 0x4B000000u);
        return f - 8388736.0f;
    } else {
        // 2^22 = 4194304.0f has ULP = 0.5f, so 4194304.0f + sk_half(C) is exact in FP32 (1 sub instead of 2, bit-exact for all bytes 0..255)
        const uint32_t b2 = (j == 0) ? ((wp & 0xFFu) << 1) : ((wp >> (8 * j - 1)) & 0x1FEu);
        return __uint_as_float(b2 | 0x4A800000u) - (4194304.0f + sk_half(C));
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------------------- the row dot
// rowp[r]: the first superblock of RB rows; act[t]: the activation row of token t (float [K] or Q8Blk [K/64]); only the first ntok tokens are used.  acc[r][t] gets the butterfly-summed row dots.
template <int C, bool Q8, int RB, int NT>
__device__ __forceinline__ void row_dot(const uint8_t* const (&rowp)[RB], int nsb, const void* const (&act)[NT], int ntok, int lane, const uint32_t* tab, float (&acc)[RB][NT]) {
    constexpr int SB = sb_bytes(C);
    const int g = lane >> 3, idx0 = lane * 8;
#pragma unroll
    for (int r = 0; r < RB; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[r][t] = 0.0f;
#pragma unroll kSbUnroll
    for (int sb = 0; sb < nsb; ++sb) {
        uint32_t w0[RB], w1[RB];
        float eff[RB];
#pragma unroll
        for (int r = 0; r < RB; ++r) {
            const uint8_t* blk = rowp[r] + static_cast<size_t>(sb) * SB;
            const float D = __half2float(__ushort_as_half(static_cast<unsigned short>(ld16(blk))));
            eff[r] = D * div255(blk[2 + g]);
            unpack8<C>(blk, lane, tab, w0[r], w1[r]);
        }
        if constexpr (!Q8) {
            float q[RB][8];
#pragma unroll
            for (int r = 0; r < RB; ++r)
#pragma unroll
                for (int j = 0; j < 8; ++j) q[r][j] = qval<C>(qprep<C>(j < 4 ? w0[r] : w1[r]), j & 3);
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (t < ntok) {
                    const float4* xp = reinterpret_cast<const float4*>(static_cast<const float*>(act[t]) + sb * 256 + idx0);
                    const float4 xa = xp[0], xb = xp[1];
                    const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
                    for (int r = 0; r < RB; ++r) {
                        float s = 0.0f;
#pragma unroll
                        for (int j = 0; j < 8; ++j) s = fmaf(q[r][j], xs[j], s);
                        acc[r][t] = fmaf(eff[r], s, acc[r][t]);
                    }
                }
            }
        } else {
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (t < ntok) {
                    const Q8Blk& xb = static_cast<const Q8Blk*>(act[t])[sb * 4 + g];
                    const int x0 = *reinterpret_cast<const int*>(xb.qs + (lane & 7) * 8), x1 = *reinterpret_cast<const int*>(xb.qs + (lane & 7) * 8 + 4);
#pragma unroll
                    for (int r = 0; r < RB; ++r) {
                        int isum = q4_dp4a(static_cast<int>(w0[r]), x0, 0);
                        isum = q4_dp4a(static_cast<int>(w1[r]), x1, isum);
                        if constexpr (code_signed(C)) {
                            acc[r][t] = fmaf(eff[r] * xb.d, static_cast<float>(isum), acc[r][t]);
                        } else {
                            const float tt = fmaf(xb.d, static_cast<float>(isum), -((sk_half(C) * 0.125f) * xb.s));
                            acc[r][t] = fmaf(eff[r], tt, acc[r][t]);
                        }
                    }
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < RB; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t)
            if (t < ntok) acc[r][t] = warp_sum(acc[r][t]);
}

// ---------------------------------------------------------------------------------------------------------------------------------------------- per-pair gate/up and down
// DN = false: gu[p][r] = W_gu(row r) . act[token], rows = 2I, K = D;  DN = true: ye[p][r] = W_dn(row r) . act[p], rows = D, K = I
template <bool DN, bool Q8>
__global__ void Q4_MOE_LB_GEMV k_gemv(const uint8_t* __restrict__ sec4, const ExpertDesc* __restrict__ desc, int layer_base, const int* __restrict__ idx, int top_k, int rows, int K, int I,
                                              const void* __restrict__ act, float* __restrict__ out, const uint8_t* const* __restrict__ slab_ptrs, const uint32_t* __restrict__ e8p) {
    __shared__ __align__(16) uint32_t s_tab[512];
    const int p = blockIdx.y, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int e = layer_base + idx[p];
    const ExpertDesc d = desc[e];
    const uint8_t* slab = slab_ptrs ? slab_ptrs[e] : sec4 + d.off;
    if (!slab) return;   // another pass of the layer (tiering); uniform for the block
    const int code = DN ? d.dn_code : d.gu_code;
    const size_t a_off = DN ? static_cast<size_t>(p) : static_cast<size_t>(p / top_k);
    const void* a = Q8 ? static_cast<const void*>(static_cast<const Q8Blk*>(act) + a_off * (K >> 6)) : static_cast<const void*>(static_cast<const float*>(act) + a_off * K);
    const uint8_t* wbase = slab + (DN ? d.dn_off : 2 * I);
    const int row0 = (blockIdx.x * 4 + warp) * kRB;
    dispatch_code(code, [&](auto cc) {
        constexpr int C = decltype(cc)::value;
        fill_tab<C>(s_tab, e8p, threadIdx.x, blockDim.x);
        const int nsb = K >> 8;
        const uint8_t* rp[kRB];
#pragma unroll
        for (int r = 0; r < kRB; ++r) rp[r] = wbase + static_cast<size_t>(min(row0 + r, rows - 1)) * nsb * sb_bytes(C);
        float acc[kRB][1];
        const void* ap[1] = {a};
        row_dot<C, Q8, kRB, 1>(rp, nsb, ap, 1, lane, s_tab, acc);
        if (lane == 0) {
            if constexpr (kRB == 2) {
                if ((rows & 1) == 0 && row0 + 1 < rows) {
                    *reinterpret_cast<float2*>(out + static_cast<size_t>(p) * rows + row0) = make_float2(acc[0][0], acc[1][0]);
                } else {
#pragma unroll
                    for (int r = 0; r < kRB; ++r)
                        if (row0 + r < rows) out[static_cast<size_t>(p) * rows + row0 + r] = acc[r][0];
                }
            } else if constexpr (kRB == 4) {
                if ((rows & 3) == 0 && row0 + 3 < rows) {
                    *reinterpret_cast<float4*>(out + static_cast<size_t>(p) * rows + row0) = make_float4(acc[0][0], acc[1][0], acc[2][0], acc[3][0]);
                } else {
#pragma unroll
                    for (int r = 0; r < kRB; ++r)
                        if (row0 + r < rows) out[static_cast<size_t>(p) * rows + row0 + r] = acc[r][0];
                }
            } else {
#pragma unroll
                for (int r = 0; r < kRB; ++r)
                    if (row0 + r < rows) out[static_cast<size_t>(p) * rows + row0 + r] = acc[r][0];
            }
        }
    });
}

// pair p: a = swiglu(gu[p]) / S_xd[e] -> FWHT-128 -> Q8_1 (or float).  grid P, block (I / 128) * 32
template <bool Q8>
__global__ void __launch_bounds__(1024, 1) k_act(const uint8_t* __restrict__ sec4, const ExpertDesc* __restrict__ desc, int layer_base, const int* __restrict__ idx, const float* __restrict__ gu, int I, float lim, int post_silu,
                      void* __restrict__ out, const uint8_t* const* __restrict__ slab_ptrs) {
    const int p = blockIdx.x, lane = threadIdx.x & 31, b = threadIdx.x >> 5;
    const uint8_t* slab = slab_ptrs ? slab_ptrs[layer_base + idx[p]] : sec4 + desc[layer_base + idx[p]].off;
    if (!slab) return;
    const __half* sxd = reinterpret_cast<const __half*>(slab);
    const float* g = gu + static_cast<size_t>(p) * 2 * I;
    const int e0 = b * 128 + lane * 4;
    const float4 ga = *reinterpret_cast<const float4*>(g + e0);
    const float4 gb = *reinterpret_cast<const float4*>(g + I + e0);
    const __half2* sxd2 = reinterpret_cast<const __half2*>(sxd + e0);
    const float2 s0 = __half22float2(sxd2[0]);
    const float2 s1 = __half22float2(sxd2[1]);
    float v[4] = {
        q4_swiglu(ga.x, gb.x, lim, post_silu) / s0.x,
        q4_swiglu(ga.y, gb.y, lim, post_silu) / s0.y,
        q4_swiglu(ga.z, gb.z, lim, post_silu) / s1.x,
        q4_swiglu(ga.w, gb.w, lim, post_silu) / s1.y,
    };
    dk::fwht128_warp(v, lane);
    if (Q8) dk::q8_store_warp(v, lane, static_cast<Q8Blk*>(out) + (static_cast<size_t>(p) * (I >> 6) + b * 2));
    else *reinterpret_cast<float4*>(static_cast<float*>(out) + static_cast<size_t>(p) * I + b * 128 + lane * 4) = make_float4(v[0], v[1], v[2], v[3]);
}

// ---------------------------------------------------------------------------------------------------------------------------------------------- one token, all three stages
__device__ __forceinline__ int ld_volatile_int(const int* p) { return *reinterpret_cast<const volatile int*>(p); }

// A persistent grid takes work units from a queue (RB rows per warp, one unit = nwarps * RB rows): the gate/up rows of all experts first, then the down rows.  A down unit of expert p waits until all
// gate/up units of p are done (a counter per expert; the queue order guarantees that every unit it waits for is already running), builds the expert's activation vector in shared memory (the arithmetic
// of k_act, once per block and expert) and streams its rows.  The last block to leave resets the queue and the counters.
template <int C>
__device__ __forceinline__ void ensure_tab(int& kind, uint32_t* s_tab, const uint32_t* e8p, int tid, int nt) {
    constexpr int want = (C == 1) ? 1 : (C == 7) ? 7 : 0;
    if constexpr (want != 0) {
        if (kind != want) {
            Q4_MOE_LDS_BARRIER();   // nobody may still read the old table
            fill_tab<C>(s_tab, e8p, tid, nt);
            kind = want;
        }
    }
}

__global__ void Q4_MOE_LB_FUSED k_fused(const uint8_t* __restrict__ sec4, const ExpertDesc* __restrict__ desc, int layer_base, const int* __restrict__ idx, int top_k, int D, int I,
                                               const float* __restrict__ act_in, float lim, int post_silu, float* gu, float* __restrict__ ye, int* ctr, const uint8_t* const* __restrict__ slab_ptrs,
                                               const uint32_t* __restrict__ e8p) {
    __shared__ __align__(16) float act_s[1024];
    __shared__ __align__(16) uint32_t s_tab[512];
    __shared__ __align__(16) int s_unit[2];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, nw = blockDim.x >> 5, nt = blockDim.x;
    const int per_unit = nw * kFRB;
    const int rows1 = 2 * I, u1 = (rows1 + per_unit - 1) / per_unit, u2 = (D + per_unit - 1) / per_unit;
    const int n1 = top_k * u1, n2 = top_k * u2;
    int cur = -1, tab_kind = 0, u_slot = 0;
    for (;;) {
        if (tid == 0) s_unit[u_slot] = atomicAdd(&ctr[0], 1);
        Q4_MOE_LDS_BARRIER();
        const int u = s_unit[u_slot];
        u_slot ^= 1;
        if (u >= n1 + n2) break;
        if (u < n1) {   // gate/up rows of expert slot p
            const int p = u / u1, rbase = ((u % u1) * nw + warp) * kFRB;
            const ExpertDesc d = desc[layer_base + idx[p]];
            const uint8_t* slab = slab_ptrs ? slab_ptrs[layer_base + idx[p]] : sec4 + d.off;
            if (slab) {
                dispatch_code(d.gu_code, [&](auto cc) {
                    constexpr int C = decltype(cc)::value;
                    ensure_tab<C>(tab_kind, s_tab, e8p, tid, nt);
                    const int nsb = D >> 8;
                    const uint8_t* rp[kFRB];
#pragma unroll
                    for (int r = 0; r < kFRB; ++r) rp[r] = slab + 2 * I + static_cast<size_t>(min(rbase + r, rows1 - 1)) * nsb * sb_bytes(C);
                    float acc[kFRB][1];
                    const void* ap[1] = {act_in};
                    row_dot<C, false, kFRB, 1>(rp, nsb, ap, 1, lane, s_tab, acc);
                    if (lane == 0) {
                        if constexpr (kFRB == 4) {
                            if (rbase + 3 < rows1) {
                                *reinterpret_cast<float4*>(gu + static_cast<size_t>(p) * rows1 + rbase) = make_float4(acc[0][0], acc[1][0], acc[2][0], acc[3][0]);
                            } else {
#pragma unroll
                                for (int r = 0; r < kFRB; ++r)
                                    if (rbase + r < rows1) gu[static_cast<size_t>(p) * rows1 + rbase + r] = acc[r][0];
                            }
                        } else if constexpr (kFRB == 2) {
                            if (rbase + 1 < rows1) {
                                *reinterpret_cast<float2*>(gu + static_cast<size_t>(p) * rows1 + rbase) = make_float2(acc[0][0], acc[1][0]);
                            } else {
#pragma unroll
                                for (int r = 0; r < kFRB; ++r)
                                    if (rbase + r < rows1) gu[static_cast<size_t>(p) * rows1 + rbase + r] = acc[r][0];
                            }
                        } else {
#pragma unroll
                            for (int r = 0; r < kFRB; ++r)
                                if (rbase + r < rows1) gu[static_cast<size_t>(p) * rows1 + rbase + r] = acc[r][0];
                        }
                    }
                });
            }
            __syncthreads();
            if (tid == 0) {
                __threadfence();
                atomicAdd(&ctr[2 + p], 1);
            }
        } else {   // down rows of expert slot p
            const int v = u - n1, p = v / u2, rbase = ((v % u2) * nw + warp) * kFRB;
            const ExpertDesc d = desc[layer_base + idx[p]];
            const uint8_t* slab = slab_ptrs ? slab_ptrs[layer_base + idx[p]] : sec4 + d.off;
            if (!slab) continue;
            if (cur != p) {   // the activation vector of this expert: wait for its gate/up rows, then the arithmetic of k_act
                if (tid == 0) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700 || defined(STRATA_USE_HIP)
                    while (ld_volatile_int(&ctr[2 + p]) < u1) __nanosleep(64);
#else
                    while (ld_volatile_int(&ctr[2 + p]) < u1) {}   // __nanosleep is sm_70+ (Pascal: plain spin on the volatile counter)
#endif
                    __threadfence();
                }
                __syncthreads();
                if (warp * 128 < I) {
                    const __half* sxd = reinterpret_cast<const __half*>(slab);
                    const float* g = gu + static_cast<size_t>(p) * rows1;
                    const int e0 = warp * 128 + lane * 4;
                    const float4 ga = q4_ldcg4(g + e0);
                    const float4 gb = q4_ldcg4(g + I + e0);
                    const __half2* sxd2 = reinterpret_cast<const __half2*>(sxd + e0);
                    const float2 s0 = __half22float2(sxd2[0]);
                    const float2 s1 = __half22float2(sxd2[1]);
                    float vv[4] = {
                        q4_swiglu(ga.x, gb.x, lim, post_silu) / s0.x,
                        q4_swiglu(ga.y, gb.y, lim, post_silu) / s0.y,
                        q4_swiglu(ga.z, gb.z, lim, post_silu) / s1.x,
                        q4_swiglu(ga.w, gb.w, lim, post_silu) / s1.y,
                    };
                    dk::fwht128_warp(vv, lane);
                    *reinterpret_cast<float4*>(act_s + e0) = make_float4(vv[0], vv[1], vv[2], vv[3]);
                }
                Q4_MOE_LDS_BARRIER();
                cur = p;
            }
            dispatch_code(d.dn_code, [&](auto cc) {
                constexpr int C = decltype(cc)::value;
                ensure_tab<C>(tab_kind, s_tab, e8p, tid, nt);
                const int nsb = I >> 8;
                const uint8_t* rp[kFRB];
#pragma unroll
                for (int r = 0; r < kFRB; ++r) rp[r] = slab + d.dn_off + static_cast<size_t>(min(rbase + r, D - 1)) * nsb * sb_bytes(C);
                float acc[kFRB][1];
                const void* ap[1] = {act_s};
                row_dot<C, false, kFRB, 1>(rp, nsb, ap, 1, lane, s_tab, acc);
                if (lane == 0) {
                    if constexpr (kFRB == 4) {
                        if (rbase + 3 < D) {
                            *reinterpret_cast<float4*>(ye + static_cast<size_t>(p) * D + rbase) = make_float4(acc[0][0], acc[1][0], acc[2][0], acc[3][0]);
                        } else {
#pragma unroll
                            for (int r = 0; r < kFRB; ++r)
                                if (rbase + r < D) ye[static_cast<size_t>(p) * D + rbase + r] = acc[r][0];
                        }
                    } else if constexpr (kFRB == 2) {
                        if (rbase + 1 < D) {
                            *reinterpret_cast<float2*>(ye + static_cast<size_t>(p) * D + rbase) = make_float2(acc[0][0], acc[1][0]);
                        } else {
#pragma unroll
                            for (int r = 0; r < kFRB; ++r)
                                if (rbase + r < D) ye[static_cast<size_t>(p) * D + rbase + r] = acc[r][0];
                        }
                    } else {
#pragma unroll
                        for (int r = 0; r < kFRB; ++r)
                            if (rbase + r < D) ye[static_cast<size_t>(p) * D + rbase + r] = acc[r][0];
                    }
                }
            });
        }
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        if (atomicAdd(&ctr[1], 1) == static_cast<int>(gridDim.x) - 1) {   // the last block out resets the queue and the counters for the next layer / step
            ctr[0] = 0;
            ctr[1] = 0;
            for (int i = 0; i < top_k; ++i) ctr[2 + i] = 0;
            __threadfence();
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------------------------------- grouped by expert
// one block: sort the pairs by expert (counting sort), list the tiles of up to kGNT pairs
__global__ void __launch_bounds__(1024, 1) k_route(const int* __restrict__ idx, int P, int E, int* perm, int* tile_e, int* tile_j, int* exp_start, int* exp_cnt, int* ntiles, int tn) {
    extern __shared__ __align__(16) int sm[];   // cnt[E], cur[E]
    int* cnt = sm;
    int* cur = sm + E;
    for (int e = threadIdx.x; e < 2 * E; e += blockDim.x) sm[e] = 0;
    Q4_MOE_LDS_BARRIER();
    for (int p = threadIdx.x; p < P; p += blockDim.x) {
        const int e = idx[p];
        if (static_cast<unsigned>(e) < static_cast<unsigned>(E)) atomicAdd(&cnt[e], 1);
    }
    Q4_MOE_LDS_BARRIER();
    if (threadIdx.x == 0) {
        int run = 0, nt = 0;
        for (int e = 0; e < E; ++e) {
            const int c = cnt[e];
            exp_start[e] = run;
            exp_cnt[e] = c;
            cnt[e] = run;   // keep prefix sum in LDS so scatter stays LDS-coherent after Q4_MOE_LDS_BARRIER
            run += c;
            for (int j = 0; j * tn < c; ++j) {
                tile_e[nt] = e;
                tile_j[nt] = j;
                ++nt;
            }
        }
        ntiles[0] = nt;
    }
    Q4_MOE_LDS_BARRIER();
    for (int p = threadIdx.x; p < P; p += blockDim.x) {
        const int e = idx[p];
        if (static_cast<unsigned>(e) < static_cast<unsigned>(E)) perm[cnt[e] + atomicAdd(&cur[e], 1)] = p;
    }
}

// grid (row blocks, max_tiles), block 128 = 4 warps x kGRB rows.  DN = false: gu[pp][r] = W_gu(r) . x[pp / top_k]; DN = true: ye[pp][r] = W_dn(r) . act[pp]
template <bool DN>
__global__ void Q4_MOE_LB_GROUPED k_grouped(const uint8_t* __restrict__ sec4, const ExpertDesc* __restrict__ desc, int layer_base, const uint8_t* const* __restrict__ slab_ptrs,
                                                 const int* __restrict__ perm, const int* __restrict__ tile_e, const int* __restrict__ tile_j, const int* __restrict__ exp_start,
                                                 const int* __restrict__ exp_cnt, const int* __restrict__ ntiles, int top_k, int rows, int K, int I, const float* __restrict__ act,
                                                 float* __restrict__ out, const uint32_t* __restrict__ e8p) {
    __shared__ __align__(16) uint32_t s_tab[512];
    const int tile = blockIdx.y;
    if (tile >= ntiles[0]) return;
    const int e = tile_e[tile], j = tile_j[tile];
    const int e_glob = layer_base + e;
    const ExpertDesc d = desc[e_glob];
    const uint8_t* slab = slab_ptrs ? slab_ptrs[e_glob] : sec4 + d.off;
    if (!slab) return;
    const int start = exp_start[e] + j * kGNT;
    const int cnt = min(kGNT, exp_cnt[e] - j * kGNT);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const void* ap[kGNT];
    int pp[kGNT];
#pragma unroll
    for (int t = 0; t < kGNT; ++t) {
        pp[t] = t < cnt ? perm[start + t] : perm[start];
        ap[t] = act + static_cast<size_t>(DN ? pp[t] : pp[t] / top_k) * K;
    }
    const int code = DN ? d.dn_code : d.gu_code;
    const uint8_t* wbase = slab + (DN ? d.dn_off : 2 * I);
    const int row0 = (blockIdx.x * 4 + warp) * kGRB;
    dispatch_code(code, [&](auto cc) {
        constexpr int C = decltype(cc)::value;
        fill_tab<C>(s_tab, e8p, threadIdx.x, blockDim.x);
        const int nsb = K >> 8;
        const uint8_t* rp[kGRB];
#pragma unroll
        for (int r = 0; r < kGRB; ++r) rp[r] = wbase + static_cast<size_t>(min(row0 + r, rows - 1)) * nsb * sb_bytes(C);
        float acc[kGRB][kGNT];
        row_dot<C, false, kGRB, kGNT>(rp, nsb, ap, cnt, lane, s_tab, acc);
        if (lane == 0) {
            if constexpr (kGRB == 2) {
                if ((rows & 1) == 0 && row0 + 1 < rows) {
#pragma unroll
                    for (int t = 0; t < kGNT; ++t)
                        if (t < cnt) *reinterpret_cast<float2*>(out + static_cast<size_t>(pp[t]) * rows + row0) = make_float2(acc[0][t], acc[1][t]);
                } else {
#pragma unroll
                    for (int r = 0; r < kGRB; ++r)
                        if (row0 + r < rows)
#pragma unroll
                            for (int t = 0; t < kGNT; ++t)
                                if (t < cnt) out[static_cast<size_t>(pp[t]) * rows + row0 + r] = acc[r][t];
                }
            } else {
#pragma unroll
                for (int r = 0; r < kGRB; ++r)
                    if (row0 + r < rows)
#pragma unroll
                        for (int t = 0; t < kGNT; ++t)
                            if (t < cnt) out[static_cast<size_t>(pp[t]) * rows + row0 + r] = acc[r][t];
            }
        }
    });
}

// ---------------------------------------------------------------------------------------------------------------------------------------------- tensor-core grouped kernels (prefill)
// out[pair][r] = W_row(r) . x(pair) for the pairs of one expert tile.  The weights of a 64-row block are decoded to fp16 INTEGERS (exact: ternary, E8P, S8_K q, the doubled S3..S6_K q), the float
// activations come pre-split by k_split_act into fp16 terms (hi + lo = 22 bits, mid for the 3-term mode, MODE & 4: hi only) with a power-of-two scale per 64-group; the tensor cores form the
// group sums in fp32 (mma m16n8k16 on sm_80+, two k8 steps on sm_75, WMMA on sm_70: Ling's helpers) and each group sum is scaled by eff * (1 / activation scale) in fp32.  This is the arithmetic of
// Ling's moe_tc (ling32_moe_tc.cu) for the codes it has, extended by the codes 1 (S1.5) and 7 (S2_E8P) and by the activation pre-split.  Not on HIP (the scalar grouped kernels stay there).
constexpr int kTcM = 64, kTcLd = 72, kTcCl = kTcM + 4;

#if !defined(STRATA_USE_HIP)
template <int C>
struct TcStage {   // the staged superblock of 64 rows (4-byte cp.async words covering a span of sb_bytes(C) at any byte offset), padded to 128 B
    static constexpr int kB = sb_bytes(C);
    static constexpr int kNw = (kB + 3 + 3) / 4;
    static constexpr int kBytes = ((64 * kNw * 4) + 127) / 128 * 128;
};
template <int C>
__device__ __forceinline__ void tc_stage_issue(uint8_t* stage, const uint8_t* wbase, int row0, int rows, int nsb, int sb, int tid) {
    constexpr int NW = TcStage<C>::kNw, B = TcStage<C>::kB;
    for (int i = tid; i < 64 * NW; i += 128) {
        const int r = i / NW, w = i - r * NW;
        const int gr = row0 + r < rows ? row0 + r : row0;
        const uint64_t ua = reinterpret_cast<uint64_t>(wbase + static_cast<size_t>(gr) * nsb * B + static_cast<size_t>(sb) * B);
        if (w * 4 < static_cast<int>(ua & 3) + B) dk::cp_async4(stage + (r * NW + w) * 4, reinterpret_cast<const void*>((ua & ~3ull) + 4u * w));
    }
}
template <int C>
__device__ __forceinline__ const uint8_t* tc_stage_row(const uint8_t* stage, const uint8_t* wbase, int row, int r, int nsb, int sb) {
    const uint64_t ua = reinterpret_cast<uint64_t>(wbase + static_cast<size_t>(row) * nsb * TcStage<C>::kB + static_cast<size_t>(sb) * TcStage<C>::kB);
    return stage + r * TcStage<C>::kNw * 4 + (ua & 3);
}
#endif   // !STRATA_USE_HIP
constexpr int tc_nterms(int mode) { return (mode & 4) ? 1 : (mode & 1) ? 3 : 2; }
template <int C>
constexpr size_t tc_smem_bytes(int mode, int tn, size_t vx) {
#if defined(STRATA_USE_HIP)
    // HIP: no staging buffers (plain loads from global memory); the epilogue tile Cb aliases the start of the area and is at most TN * kTcCl * 4 = 17.4 KiB
    return kTcM * kTcLd * 2 + static_cast<size_t>(tc_nterms(mode)) * tn * kTcLd * 2 + ((C == 1 || C == 7) ? 2048 : 0) + tn * 4 + vx;
#else
    return 2 * TcStage<C>::kBytes + kTcM * kTcLd * 2 + static_cast<size_t>(tc_nterms(mode)) * tn * kTcLd * 2 + ((C == 1 || C == 7) ? 2048 : 0) + tn * 4 + vx;
#endif
}

// x [n_groups * 64] floats -> hi / lo / mid fp16 [n_groups * 64] and isc [n_groups] (the inverse of the group's power-of-two scale).  One warp per 64-group.
template <int MODE>
__global__ void Q4_MOE_LB_SPLIT_ACT k_split_act(const float* __restrict__ x, size_t n_groups, __half* __restrict__ xh, __half* __restrict__ xl, __half* __restrict__ xm, float* __restrict__ isc_out) {
    const size_t gi = static_cast<size_t>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (gi >= n_groups) return;
    const int lane = threadIdx.x & 31;
    const float2 v = *reinterpret_cast<const float2*>(x + gi * 64 + lane * 2);
    float am = fmaxf(fabsf(v.x), fabsf(v.y));
    am = warp_max(am);
    float sc, isc;
    dk::group_pow2(am, sc, isc);
    uint2 hi, mid, lo;
    dk::split_x4<(MODE & 1) != 0>(make_float4(v.x * sc, v.y * sc, 0.0f, 0.0f), hi, mid, lo);
    *reinterpret_cast<uint32_t*>(xh + gi * 64 + lane * 2) = hi.x;
    if (!(MODE & 4)) *reinterpret_cast<uint32_t*>(xl + gi * 64 + lane * 2) = lo.x;
    if (MODE & 1) *reinterpret_cast<uint32_t*>(xm + gi * 64 + lane * 2) = mid.x;
    if (lane == 0) isc_out[gi] = isc;
}

// grid (row blocks of 64, tiles), block 128 = 4 warps x 16 weight rows.  DN = false: out[p][r] = W_gu(r) . x[p / top_k] (x [N][K]); DN = true: out[p][r] = W_dn(r) . x[p] (x [P][K]).  Only the tiles whose
// expert has code C do any work (the launcher runs one grid per code that occurs).  Tokens of a tile beyond nt are not loaded and their 16-token MMA groups are skipped.
//
// tc_body: the tile itself.  wbase: the weight rows (row stride K / 256 superblocks); the K range is the superblocks [sb0, sb1) (split-K slices of the dense GEMM; the experts do all of them); pairs: the tile's
// pair ids (null: the tokens tok0 .. tok0 + nt - 1 of a dense GEMM); the x row of pair p is p (DN) or p / top_k, its output row is p, out[row * out_stride + r].
#if defined(STRATA_USE_HIP)
// HIP (wave32 WMMA, gfx11 / gfx12): the same tile, group arithmetic and epilogue as the CUDA body below; no cp.async / ldmatrix / mma.sync: the 64-row weight tile is decoded straight from global memory
// (each lane decodes 4 chunks of 8 weights of one row), the group step is 16x16x16 f16 WMMA with A = the weight tile (rows), B = the activation tile (tokens) from LDS, fp32 accumulators.  The accumulator
// element i of a lane is (row wmma_row_of(i, lane), token lane & 15), so the per-row group scale is read per element.
template <int C, bool DN, int MODE, int TN>
__device__ __forceinline__ void tc_body(uint8_t* smem, const uint8_t* wbase, int rows, int K, int sb0, int sb1, const int* pairs, int tok0, int nt, int top_k, const __half* __restrict__ xh,
                                        const __half* __restrict__ xl, const __half* __restrict__ xm, const float* __restrict__ xs, float* __restrict__ out, int out_stride, const uint32_t* __restrict__ e8p) {
    constexpr int NQ = TN / 16, SBB = sb_bytes(C);
    auto pair_of = [&](int tk) { return pairs ? pairs[tk] : tok0 + tk; };
    __half* Ws = reinterpret_cast<__half*>(smem);
    __half* Xh = Ws + kTcM * kTcLd;
    __half* Xl = Xh + TN * kTcLd;
    __half* Xm = Xl + ((MODE & 4) ? 0 : TN * kTcLd);
    uint32_t* s_tab = reinterpret_cast<uint32_t*>(Xm + ((MODE & 1) ? TN * kTcLd : 0));
    float* Sx = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(s_tab) + ((C == 1 || C == 7) ? 2048 : 0));
    float* Cb = reinterpret_cast<float*>(smem);   // the weight tile again, after the last group
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int row0 = blockIdx.x * kTcM;
    const int nsb = K >> 8, ngr = K >> 6;
    const int wr = tid >> 1;
    const int grow = row0 + wr < rows ? row0 + wr : row0;
    const uint8_t* wrow = wbase + static_cast<size_t>(grow) * nsb * SBB;
    const int xc8 = (tid & 7) * 8, xr0 = tid >> 3;
    int xrow[NQ];
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        const int tk = xr0 + 16 * q;
        xrow[q] = tk < nt ? (DN ? pair_of(tk) : pair_of(tk) / top_k) : -1;
    }
    const int sxrow = tid < nt ? (DN ? pair_of(tid) : pair_of(tid) / top_k) : -1;
    fill_tab<C>(s_tab, e8p, tid, 128);   // block-uniform (C is compile-time): contains a __syncthreads
    // accumulator rows of this lane (same for every token tile)
    int arow[8];
    bool aok[8];
    const uint8_t* abase[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        arow[i] = warp * 16 + dk::wmma_row_of(i, lane);
        aok[i] = row0 + arow[i] < rows;
        abase[i] = wbase + static_cast<size_t>(aok[i] ? row0 + arow[i] : row0) * nsb * SBB;
    }
    float tot[NQ][8];
#pragma unroll
    for (int q = 0; q < NQ; ++q)
#pragma unroll
        for (int i = 0; i < 8; ++i) tot[q][i] = 0.0f;
    uint4 rh[NQ], rl[NQ], rm[NQ];
    float rs = 1.0f;
    auto fetch_x = [&](int gi) {
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            if (xrow[q] >= 0) {
                const size_t o = static_cast<size_t>(xrow[q]) * K + static_cast<size_t>(gi) * 64 + xc8;
                rh[q] = *reinterpret_cast<const uint4*>(xh + o);
                if (!(MODE & 4)) rl[q] = *reinterpret_cast<const uint4*>(xl + o);
                if (MODE & 1) rm[q] = *reinterpret_cast<const uint4*>(xm + o);
            }
        }
        if (tid < TN) rs = sxrow >= 0 ? xs[static_cast<size_t>(sxrow) * ngr + gi] : 1.0f;
    };
    auto store_x = [&]() {
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            if (xrow[q] >= 0) {
                const int tk = xr0 + 16 * q;
                *reinterpret_cast<uint4*>(Xh + tk * kTcLd + xc8) = rh[q];
                if (!(MODE & 4)) *reinterpret_cast<uint4*>(Xl + tk * kTcLd + xc8) = rl[q];
                if (MODE & 1) *reinterpret_cast<uint4*>(Xm + tk * kTcLd + xc8) = rm[q];
            }
        }
        if (tid < TN) Sx[tid] = rs;
    };
    fetch_x(sb0 * 4);
    store_x();
    constexpr float kHalfScale = code_signed(C) ? 1.0f : 0.5f;
    for (int sb = sb0; sb < sb1; ++sb) {
        const uint8_t* blk = wrow + static_cast<size_t>(sb) * SBB;
        float Dh[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) Dh[i] = __half2float(__ushort_as_half(static_cast<unsigned short>(ld16(abase[i] + static_cast<size_t>(sb) * SBB))));
#pragma unroll 1
        for (int g = 0; g < 4; ++g) {
            const int gi = sb * 4 + g;
            if (gi + 1 < sb1 * 4) fetch_x(gi + 1);
            uint4* wd = reinterpret_cast<uint4*>(Ws + wr * kTcLd + (tid & 1) * 32);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                uint32_t w0, w1;
                unpack8<C>(blk, g * 8 + (tid & 1) * 4 + c, s_tab, w0, w1);
                const uint32_t w[2] = {w0, w1};
                wd[c] = dk::decode8_int<code_signed(C) ? 8 : C>(w);
            }
            Q4_MOE_LDS_BARRIER();   // lgkmcnt(0) only: keeps fetch_x(gi + 1) global loads in flight across WMMA
            dk::wacc_t cg[NQ];
#pragma unroll
            for (int q = 0; q < NQ; ++q) cg[q] = dk::wacc_t{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int k16 = 0; k16 < 4; ++k16) {
                const dk::wfrag_t a = dk::wmma_load(Ws + (warp * 16 + (lane & 15)) * kTcLd + k16 * 16, lane);
#pragma unroll
                for (int q = 0; q < NQ; ++q) {
                    if (q * 16 < nt) {   // block-uniform: 16-token groups beyond the tile's tokens are skipped
                        const int off = (q * 16 + (lane & 15)) * kTcLd + k16 * 16;
                        cg[q] = dk::wmma_f16(a, dk::wmma_load(Xh + off, lane), cg[q]);
                        if (MODE & 1) cg[q] = dk::wmma_f16(a, dk::wmma_load(Xm + off, lane), cg[q]);
                        if (!(MODE & 4)) cg[q] = dk::wmma_f16(a, dk::wmma_load(Xl + off, lane), cg[q]);
                    }
                }
            }
            float eff[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) eff[i] = aok[i] ? Dh[i] * div255(abase[i][static_cast<size_t>(sb) * SBB + 2 + g]) * kHalfScale : 0.0f;
#pragma unroll
            for (int q = 0; q < NQ; ++q) {
                const float c0 = Sx[q * 16 + (lane & 15)];
#pragma unroll
                for (int i = 0; i < 8; ++i) tot[q][i] = fmaf(eff[i] * c0, cg[q][i], tot[q][i]);
            }
            Q4_MOE_LDS_BARRIER();   // the weight and activation tiles are free again
            if (gi + 1 < sb1 * 4) store_x();
        }
    }
#pragma unroll
    for (int q = 0; q < NQ; ++q)
#pragma unroll
        for (int i = 0; i < 8; ++i) Cb[(q * 16 + (lane & 15)) * kTcCl + arow[i]] = tot[q][i];
    Q4_MOE_LDS_BARRIER();
    static_assert(kTcM == 64 && (kTcCl & 3) == 0, "tc_body: kTcM must be 64 and kTcCl a multiple of 4");
    const bool vec4_ok = ((out_stride & 3) == 0) && ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u);
    for (int i4 = tid; i4 < TN * (kTcM >> 2); i4 += 128) {
        const int c = i4 >> 4, r = (i4 & 15) << 2;
        if (c < nt) {
            float* dst = out + static_cast<size_t>(pair_of(c)) * out_stride + row0 + r;
            const float* src = Cb + c * kTcCl + r;
            if (vec4_ok && row0 + r + 3 < rows) {
                *reinterpret_cast<float4*>(dst) = *reinterpret_cast<const float4*>(src);
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    if (row0 + r + j < rows) dst[j] = src[j];
            }
        }
    }
}
#else
template <int C, bool DN, int MODE, int TN>
__device__ __forceinline__ void tc_body(uint8_t* smem, const uint8_t* wbase, int rows, int K, int sb0, int sb1, const int* pairs, int tok0, int nt, int top_k, const __half* __restrict__ xh,
                                        const __half* __restrict__ xl, const __half* __restrict__ xm, const float* __restrict__ xs, float* __restrict__ out, int out_stride, const uint32_t* __restrict__ e8p) {
    constexpr int SB = TcStage<C>::kBytes, NQ = TN / 16;
    auto pair_of = [&](int tk) { return pairs ? pairs[tk] : tok0 + tk; };
    uint8_t* stg[2] = {smem, smem + SB};
    __half* Ws = reinterpret_cast<__half*>(smem + 2 * SB);
    __half* Xh = Ws + kTcM * kTcLd;
    __half* Xl = Xh + TN * kTcLd;
    __half* Xm = Xl + ((MODE & 4) ? 0 : TN * kTcLd);
    uint32_t* s_tab = reinterpret_cast<uint32_t*>(Xm + ((MODE & 1) ? TN * kTcLd : 0));
    float* Sx = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(s_tab) + ((C == 1 || C == 7) ? 2048 : 0));
    float* Cb = reinterpret_cast<float*>(smem);   // the staging area and the weight tile again, after the last group
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int row0 = blockIdx.x * kTcM;
    const int nsb = K >> 8, ngr = K >> 6;   // nsb: superblocks per weight row
    const int wr = tid >> 1, half_ = (tid & 1) * 32;
    const bool row_ok = row0 + wr < rows;
    const int grow = row_ok ? row0 + wr : row0;
    const int gq = lane >> 2, tq = lane & 3;
    const int rA = warp * 16 + gq, rB = rA + 8;
    const bool okA = row0 + rA < rows, okB = row0 + rB < rows;
    // activation tile: thread = (row phase tid >> 3, 16-byte chunk tid & 7 of the 64 halves of a group)
    const int xc8 = (tid & 7) * 8, xr0 = tid >> 3;
    int xrow[NQ];
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        const int tk = xr0 + 16 * q;
        xrow[q] = tk < nt ? (DN ? pair_of(tk) : pair_of(tk) / top_k) : -1;
    }
    const int sxrow = tid < nt ? (DN ? pair_of(tid) : pair_of(tid) / top_k) : -1;
    fill_tab<C>(s_tab, e8p, tid, 128);   // block-uniform (C is compile-time): contains a __syncthreads
    float tot[TN / 8][4];
#pragma unroll
    for (int jj = 0; jj < TN / 8; ++jj) tot[jj][0] = tot[jj][1] = tot[jj][2] = tot[jj][3] = 0.0f;
    uint4 rh[NQ], rl[NQ], rm[NQ];
    float rs = 1.0f;
    auto fetch_x = [&](int gi) {
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            if (xrow[q] >= 0) {
                const size_t o = static_cast<size_t>(xrow[q]) * K + static_cast<size_t>(gi) * 64 + xc8;
                rh[q] = *reinterpret_cast<const uint4*>(xh + o);
                if (!(MODE & 4)) rl[q] = *reinterpret_cast<const uint4*>(xl + o);
                if (MODE & 1) rm[q] = *reinterpret_cast<const uint4*>(xm + o);
            }
        }
        if (tid < TN) rs = sxrow >= 0 ? xs[static_cast<size_t>(sxrow) * ngr + gi] : 1.0f;
    };
    auto store_x = [&]() {
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            if (xrow[q] >= 0) {
                const int tk = xr0 + 16 * q;
                *reinterpret_cast<uint4*>(Xh + tk * kTcLd + xc8) = rh[q];
                if (!(MODE & 4)) *reinterpret_cast<uint4*>(Xl + tk * kTcLd + xc8) = rl[q];
                if (MODE & 1) *reinterpret_cast<uint4*>(Xm + tk * kTcLd + xc8) = rm[q];
            }
        }
        if (tid < TN) Sx[tid] = rs;
    };
    tc_stage_issue<C>(stg[0], wbase, row0, rows, nsb, sb0, tid);
    dk::cp_async_commit();
    fetch_x(sb0 * 4);
    store_x();
    for (int sb = sb0; sb < sb1; ++sb) {
        if (sb + 1 < sb1) {
            tc_stage_issue<C>(stg[(sb - sb0 + 1) & 1], wbase, row0, rows, nsb, sb + 1, tid);
            dk::cp_async_commit();
            dk::cp_async_wait<1>();
        } else {
            dk::cp_async_wait<0>();
        }
        __syncthreads();   // the staged superblock (and the first activation tile) is visible
        const uint8_t* cur = stg[(sb - sb0) & 1];
        const uint8_t* blk = tc_stage_row<C>(cur, wbase, grow, wr, nsb, sb);
        const uint8_t* blkA = tc_stage_row<C>(cur, wbase, row0 + rA < rows ? row0 + rA : row0, rA, nsb, sb);
        const uint8_t* blkB = tc_stage_row<C>(cur, wbase, row0 + rB < rows ? row0 + rB : row0, rB, nsb, sb);
        const float DhA = __half2float(__ushort_as_half(static_cast<unsigned short>(ld16(blkA)))), DhB = __half2float(__ushort_as_half(static_cast<unsigned short>(ld16(blkB))));
        constexpr float kHalfScale = code_signed(C) ? 1.0f : 0.5f;
#pragma unroll 1
        for (int g = 0; g < 4; ++g) {
            const int gi = sb * 4 + g;
            if (gi + 1 < sb1 * 4) fetch_x(gi + 1);
            uint4* wd = reinterpret_cast<uint4*>(Ws + wr * kTcLd + half_);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                uint32_t w0, w1;
                unpack8<C>(blk, g * 8 + (tid & 1) * 4 + c, s_tab, w0, w1);
                const uint32_t w[2] = {w0, w1};
                wd[c] = dk::decode8_int<code_signed(C) ? 8 : C>(w);
            }
            Q4_MOE_LDS_BARRIER();   // the weight tile of the group is complete
            float cg[TN / 8][4];
#if defined(L32_VOLTA_PATH)   // sm_70: WMMA group step (ling32_dev.cuh); the host passes MODE without bit 2 there
            dk::volta_group_step<MODE & 3, NQ>(Ws + warp * 16 * kTcLd, Xh, Xl, Xm, kTcLd, Sx + TN + warp * 16 * dk::kVoltaCwLd, lane, cg);
#else
#pragma unroll
            for (int jj = 0; jj < TN / 8; ++jj) cg[jj][0] = cg[jj][1] = cg[jj][2] = cg[jj][3] = 0.0f;
#pragma unroll
            for (int k16 = 0; k16 < 4; ++k16) {
                uint32_t a[4];
                dk::ldsm_x4(a, Ws + (warp * 16 + ((lane >> 3) & 1) * 8 + (lane & 7)) * kTcLd + k16 * 16 + (lane >> 4) * 8);
#pragma unroll
                for (int q = 0; q < NQ; ++q) {
                    if (q * 16 < nt) {   // block-uniform: 16-token groups beyond the tile's tokens are skipped
                        uint32_t bh[4], bl[4], bm[4];
                        const int off = (q * 16 + ((lane >> 4) & 1) * 8 + (lane & 7)) * kTcLd + k16 * 16 + ((lane >> 3) & 1) * 8;
                        dk::ldsm_x4(bh, Xh + off);
                        if (!(MODE & 4)) dk::ldsm_x4(bl, Xl + off);
                        if (MODE & 1) dk::ldsm_x4(bm, Xm + off);
                        dk::mma16816(cg[2 * q], a, bh[0], bh[1]);
                        dk::mma16816(cg[2 * q + 1], a, bh[2], bh[3]);
                        if (MODE & 1) {
                            dk::mma16816(cg[2 * q], a, bm[0], bm[1]);
                            dk::mma16816(cg[2 * q + 1], a, bm[2], bm[3]);
                        }
                        if (!(MODE & 4)) {
                            dk::mma16816(cg[2 * q], a, bl[0], bl[1]);
                            dk::mma16816(cg[2 * q + 1], a, bl[2], bl[3]);
                        }
                    }
                }
            }
#endif
            const float effA = okA ? DhA * div255(blkA[2 + g]) * kHalfScale : 0.0f, effB = okB ? DhB * div255(blkB[2 + g]) * kHalfScale : 0.0f;
#pragma unroll
            for (int jj = 0; jj < TN / 8; ++jj) {
                const float c0 = Sx[jj * 8 + 2 * tq], c1 = Sx[jj * 8 + 2 * tq + 1];
                tot[jj][0] += (effA * c0) * cg[jj][0];
                tot[jj][1] += (effA * c1) * cg[jj][1];
                tot[jj][2] += (effB * c0) * cg[jj][2];
                tot[jj][3] += (effB * c1) * cg[jj][3];
            }
            Q4_MOE_LDS_BARRIER();   // the weight and activation tiles are free again
            if (gi + 1 < sb1 * 4) store_x();
        }
    }
#pragma unroll
    for (int jj = 0; jj < TN / 8; ++jj) {
        Cb[(jj * 8 + 2 * tq) * kTcCl + rA] = tot[jj][0];
        Cb[(jj * 8 + 2 * tq + 1) * kTcCl + rA] = tot[jj][1];
        Cb[(jj * 8 + 2 * tq) * kTcCl + rB] = tot[jj][2];
        Cb[(jj * 8 + 2 * tq + 1) * kTcCl + rB] = tot[jj][3];
    }
    Q4_MOE_LDS_BARRIER();
    static_assert(kTcM == 64 && (kTcCl & 3) == 0, "tc_body: kTcM must be 64 and kTcCl a multiple of 4");
    const bool vec4_ok = ((out_stride & 3) == 0) && ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u);
    for (int i4 = tid; i4 < TN * (kTcM >> 2); i4 += 128) {
        const int c = i4 >> 4, r = (i4 & 15) << 2;
        if (c < nt) {
            float* dst = out + static_cast<size_t>(pair_of(c)) * out_stride + row0 + r;
            const float* src = Cb + c * kTcCl + r;
            if (vec4_ok && row0 + r + 3 < rows) {
                *reinterpret_cast<float4*>(dst) = *reinterpret_cast<const float4*>(src);
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    if (row0 + r + j < rows) dst[j] = src[j];
            }
        }
    }
}

#endif   // STRATA_USE_HIP: tc_body

// the expert kernel: one tile of one expert per blockIdx.y; only the tiles whose expert has code C work
template <int C, bool DN, int MODE, int TN>
__global__ void Q4_MOE_LB_TC k_tc(const uint8_t* __restrict__ sec4, const ExpertDesc* __restrict__ desc, int layer_base, const uint8_t* const* __restrict__ slab_ptrs, const int* __restrict__ perm,
                                            const int* __restrict__ tile_e, const int* __restrict__ tile_j, const int* __restrict__ exp_start, const int* __restrict__ exp_cnt,
                                            const int* __restrict__ ntiles, int top_k, int rows, int K, int I, const __half* __restrict__ xh, const __half* __restrict__ xl, const __half* __restrict__ xm,
                                            const float* __restrict__ xs, float* __restrict__ out, const uint32_t* __restrict__ e8p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    return;   // no tensor cores below Volta: the host never launches this there
#else
    extern __shared__ __align__(128) uint8_t smem[];
    const int tile = blockIdx.y;
    if (tile >= ntiles[0]) return;
    const int e = tile_e[tile], j = tile_j[tile];
    const ExpertDesc d = desc[layer_base + e];
    if ((DN ? d.dn_code : d.gu_code) != C) return;
    const uint8_t* slab = slab_ptrs ? slab_ptrs[layer_base + e] : sec4 + d.off;
    if (!slab) return;
    const int first = exp_start[e] + j * TN, nt = min(TN, exp_cnt[e] - j * TN);
    tc_body<C, DN, MODE, TN>(smem, slab + (DN ? d.dn_off : 2 * I), rows, K, 0, K >> 8, perm + first, 0, nt, top_k, xh, xl, xm, xs, out, rows, e8p);
#endif
}

// dense GEMM: out[t][r] = W_row(r) . x[t] for tokens t < N (x pre-split like the experts' activations), tile (row block blockIdx.x, token tile blockIdx.y, K slice blockIdx.z of nz): the slice's
// partial sums go to out + z * zstride (the caller sums the slices)
template <int C, int MODE, int TN>
__global__ void Q4_MOE_LB_TC k_tc_dense(const uint8_t* __restrict__ W, int rows, int K, int N, const __half* __restrict__ xh, const __half* __restrict__ xl, const __half* __restrict__ xm,
                                                  const float* __restrict__ xs, float* __restrict__ out, int out_stride, size_t zstride, const uint32_t* __restrict__ e8p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    return;
#else
    extern __shared__ __align__(128) uint8_t smem[];
    const int nsb = K >> 8, per = nsb / gridDim.z;
    const int tok0 = blockIdx.y * TN;
    tc_body<C, true, MODE, TN>(smem, W, rows, K, blockIdx.z * per, (blockIdx.z + 1) * per, nullptr, tok0, min(TN, N - tok0), 1, xh, xl, xm, xs, out + blockIdx.z * zstride, out_stride, e8p);
#endif
}

}  // namespace

}  // namespace strata::q4lite::gpu
