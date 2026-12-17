// src/q4lite/q4_hc_kernels.cuh - device helpers and hyper-connection kernels split from q4_hc.cu.
#pragma once

namespace strata::q4lite::gpu {

namespace {

#define Q4_HC_LDS_BARRIER() STRATA_HIP_LDS_BARRIER()

// RDNA3 (gfx1101): standard MALL/L2-cached loads preserve 64 MiB Infinity Cache residency.
static __device__ __forceinline__ float q4_hc_ld_f32(const float* p) {
    return *p;
}
static __device__ __forceinline__ uint2 q4_hc_ld_u2(const uint2* p) {
    return *p;
}
static __device__ __forceinline__ uint32_t q4_hc_ld_u16(uintptr_t a) {
    return static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(a));
}
static __device__ __forceinline__ uint32_t q4_hc_ld_u32(uintptr_t a) {
    return *reinterpret_cast<const uint32_t*>(a);
}
#define Q4_HC_LD_F32(p) q4_hc_ld_f32(p)
#define Q4_HC_LD_U2(p)  q4_hc_ld_u2(p)

static __device__ __forceinline__ bool hc_is_aligned16(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

static __device__ __forceinline__ float4 hc_load_f4(const float* p, bool aligned16) {
    if (aligned16) {
        return *reinterpret_cast<const float4*>(p);
    }
    return make_float4(p[0], p[1], p[2], p[3]);
}

static __device__ __forceinline__ void hc_store_f4(float* p, float4 v, bool aligned16) {
    if (aligned16) {
        *reinterpret_cast<float4*>(p) = v;
    } else {
        p[0] = v.x;
        p[1] = v.y;
        p[2] = v.z;
        p[3] = v.w;
    }
}

template <int L>
static __device__ __forceinline__ float hc_quad_bcast(float v) {
    static_assert(L >= 0 && L <= 3, "quad broadcast lane must be 0..3");
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE == 32
    constexpr int kCtrl = (L << 6) | (L << 4) | (L << 2) | L;
    return __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), kCtrl, 0xF, 0xF, true));
#elif defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE == 64)
    return __shfl(v, L, 4);
#else
    return __shfl_sync(0xFFFFFFFFu, v, L, 4);
#endif
}

static __device__ __forceinline__ float hc_warp_sum(float v) {
    return strata::core::wave32_reduce_sum_f32(v);
}

// Bijective zero-overhead LDS bank swizzle for Wave32 (32 banks x 4B):
// eliminates 4-way conflicts on lane*4+i writes and 8-way conflicts on lane*8+j reads with 0 extra LDS bytes.
static __device__ __forceinline__ int hc_lds_swiz(int idx) {
    return idx ^ ((idx >> 5) & 7);
}

__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float siluf_(float x) { return x / (1.0f + expf(-x)); }

static __device__ __forceinline__ void hc_trot_fwht(const float* t, float inv_hc, int warp, int lane, float* trot) {
    const bool t_vec4 = hc_is_aligned16(t);
    const float4 tv = hc_load_f4(t + (warp * 32 + lane) * 4, t_vec4);
    float v[4] = {siluf_(tv.x * inv_hc), siluf_(tv.y * inv_hc), siluf_(tv.z * inv_hc), siluf_(tv.w * inv_hc)};
    dk::fwht128_warp(v, lane);
    const int base = warp * 128 + lane * 4;
#pragma unroll
    for (int i = 0; i < 4; ++i) trot[hc_lds_swiz(base + i)] = v[i];
}

static __device__ __forceinline__ float hc_dot8_s8_trot(uint32_t w0, uint32_t w1, const float* trot, int idx0) {
    const uint32_t ww[2] = {w0, w1};
    float s = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j)
        s += static_cast<float>(static_cast<int8_t>((ww[j >> 2] >> (8 * (j & 3))) & 0xFFu)) * trot[hc_lds_swiz(idx0 + j)];
    return s;
}

static __device__ __forceinline__ float hc_dot8_s8_vec(uint32_t w0, uint32_t w1, const float4& xa, const float4& xb) {
    const uint32_t ww[2] = {w0, w1};
    const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
    float s = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j)
        s += static_cast<float>(static_cast<int8_t>((ww[j >> 2] >> (8 * (j & 3))) & 0xFFu)) * xs[j];
    return s;
}

// grid (hc, N), block 256: one group of D values per block (fast single-read register-cached path for D == 2048; tail-safe fallback for arbitrary/odd D)
__global__ void __launch_bounds__(256, 4) k_hc_norm_rot(const float* __restrict__ h, const float* __restrict__ w, int hc, int D, float eps, float* __restrict__ hn, float* __restrict__ rot) {
    __shared__ alignas(16) float sh[8];
    __shared__ alignas(16) float tile[2048];
    const size_t base = (static_cast<size_t>(blockIdx.y) * hc + blockIdx.x) * D;
    const size_t wb = static_cast<size_t>(blockIdx.x) * D;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const bool rot_vec4 = hc_is_aligned16(rot + base);

    if (D == 2048) {
        // Cache h in 8 VGPRs/thread so Pass 2 eliminates the redundant global read of h (0-ULP identical summation order).
        float hv[8];
        float ss = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float v = h[base + threadIdx.x + 256 * k];
            hv[k] = v;
            ss += v * v;
        }
        ss = hc_warp_sum(ss);
        if (lane == 0) sh[warp] = ss;
        Q4_HC_LDS_BARRIER();
        float tot = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) tot += sh[i];   // fixed order
        const float r = rsqrtf(tot / 2048.0f + eps);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int d = threadIdx.x + 256 * k;
            const float v = __fmul_rn(__fmul_rn(hv[k], r), __fadd_rn(1.0f, w[wb + d]));
            hn[base + d] = v;
            tile[hc_lds_swiz(d)] = v;
        }
        Q4_HC_LDS_BARRIER();
        for (int sl = warp; sl < 16; sl += 8) {
            const int off = sl * 128 + lane * 4;
            float v[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = tile[hc_lds_swiz(off + i)];
            dk::fwht128_warp(v, lane);
            hc_store_f4(rot + base + off, make_float4(v[0], v[1], v[2], v[3]), rot_vec4);
        }
        return;
    }

    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) { const float v = h[base + d]; ss += v * v; }
    ss = hc_warp_sum(ss);
    if (lane == 0) sh[warp] = ss;
    Q4_HC_LDS_BARRIER();
    float tot = 0.0f;
    for (int i = 0; i < (blockDim.x >> 5); ++i) tot += sh[i];   // fixed order
    const float r = rsqrtf(tot / static_cast<float>(D) + eps);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const float v = __fmul_rn(__fmul_rn(h[base + d], r), __fadd_rn(1.0f, w[wb + d]));
        hn[base + d] = v;
        if (d < 2048) tile[hc_lds_swiz(d)] = v;
    }
    if (D <= 2048 && (D & 127) == 0) {
        Q4_HC_LDS_BARRIER();
        for (int sl = warp; sl < D / 128; sl += (blockDim.x >> 5)) {
            const int off = sl * 128 + lane * 4;
            float v[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = tile[hc_lds_swiz(off + i)];
            dk::fwht128_warp(v, lane);
            hc_store_f4(rot + base + off, make_float4(v[0], v[1], v[2], v[3]), rot_vec4);
        }
    }
}

// one row per block of 4 warps over a packed S8_K matrix with nsb = K / 256 superblocks split over the 4 warps; block b < rows_a reads matrix A, else matrix B; NT tokens share the weight reads
template <int NT>
static __device__ __forceinline__ void s8_split2_impl(const int8_t* __restrict__ qa, const float* __restrict__ epa, int rows_a, const int8_t* __restrict__ qb, const float* __restrict__ epb, int rows_b, int K,
                                                      const float* __restrict__ x, float* __restrict__ out_a, float* __restrict__ out_b) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const bool isb = static_cast<int>(blockIdx.x) >= rows_a;
    const int row = isb ? blockIdx.x - rows_a : blockIdx.x;
    const int8_t* qr = (isb ? qb : qa) + static_cast<size_t>(row) * K;
    const float* er = (isb ? epb : epa) + static_cast<size_t>(row) * (K >> 6);
    const int nsb = K >> 8, g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
#pragma unroll 4
    for (int sb = warp; sb < nsb; sb += 4) {
        const float eff = Q4_HC_LD_F32(er + sb * 4 + g);
        const uint2 w = Q4_HC_LD_U2(reinterpret_cast<const uint2*>(qr + sb * 256 + idx0));
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float* xp = x + static_cast<size_t>(t) * K + sb * 256 + idx0;
            const bool x_vec4 = hc_is_aligned16(xp);
            acc[t] += eff * hc_dot8_s8_vec(w.x, w.y, hc_load_f4(xp, x_vec4), hc_load_f4(xp + 4, x_vec4));
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t)
        acc[t] = hc_warp_sum(acc[t]);
    __shared__ alignas(16) float part[4][NT];
#pragma unroll
    for (int t = 0; t < NT; ++t)
        if (lane == 0) part[warp][t] = acc[t];
    Q4_HC_LDS_BARRIER();
    if (threadIdx.x == 0) {
#pragma unroll
        for (int t = 0; t < NT; ++t) (isb ? out_b + static_cast<size_t>(t) * rows_b : out_a + static_cast<size_t>(t) * rows_a)[row] = ((part[0][t] + part[1][t]) + part[2][t]) + part[3][t];
    }
}

template <int NT>
__global__ void __launch_bounds__(128, 4) k_s8_split2(const int8_t* __restrict__ qa, const float* __restrict__ epa, int rows_a, const int8_t* __restrict__ qb, const float* __restrict__ epb, int rows_b, int K,
                                                   const float* __restrict__ x, float* __restrict__ out_a, float* __restrict__ out_b) {
    s8_split2_impl<NT>(qa, epa, rows_a, qb, epb, rows_b, K, x, out_a, out_b);
}

// grid (D / 2, N), block 256 (8 warps = 2 output positions d x 4 branches c).  t [N][rank = 256] (the down GEMV output).  up: packed S8_K [hc * D rows, K = rank = 256].
__global__ void __launch_bounds__(256, 4) k_hc_up_mix(const float* __restrict__ t_all, const int8_t* __restrict__ qu, const float* __restrict__ epu, const float* __restrict__ hn_all, int hc, int D, float inv_hc,
                                                   float* __restrict__ x_all) {
    __shared__ alignas(16) float trot[256];
    __shared__ alignas(16) float part[8];
    const int tok = blockIdx.y;
    const float* t = t_all + static_cast<size_t>(tok) * 256;
    const float* hn = hn_all + static_cast<size_t>(tok) * hc * D;
    float* x = x_all + static_cast<size_t>(tok) * D;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (warp < 2) hc_trot_fwht(t, inv_hc, warp, lane, trot);
    Q4_HC_LDS_BARRIER();
    const int dloc = warp >> 2, c = warp & 3;
    const int d = blockIdx.x * 2 + dloc;
    const int row = c * D + d;
    const int g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
    const float eff = Q4_HC_LD_F32(epu + static_cast<size_t>(row) * 4 + g);
    const uint2 w = Q4_HC_LD_U2(reinterpret_cast<const uint2*>(qu + static_cast<size_t>(row) * 256 + idx0));
    float acc = eff * hc_dot8_s8_trot(w.x, w.y, trot, idx0);
    acc = hc_warp_sum(acc);
    if (lane == 0) part[warp] = sigmoidf_(acc) * hn[static_cast<size_t>(c) * D + d];
    Q4_HC_LDS_BARRIER();
    if (threadIdx.x < 2) {
        const int dd = blockIdx.x * 2 + threadIdx.x;
        float sum = 0.0f;
        for (int cc = 0; cc < 4; ++cc) sum += part[threadIdx.x * 4 + cc];   // fixed order over the branches (hc == 4)
        x[dd] = sum / static_cast<float>(hc);
    }
}

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
// Shared HIP DPB up+mix core: supports pre-normalized hn or on-the-fly h*rstd*(1+w), and scalar or float4 output.
template <int DPB, bool RECOMPUTE_HN, bool VEC4_OUT>
static __device__ __forceinline__ void hc_up_mix_dpb_impl(
    const float* __restrict__ t, const int8_t* __restrict__ qu, const float* __restrict__ epu,
    const float* __restrict__ hn_or_h, const float* __restrict__ w_norm, const float* __restrict__ rstd,
    int hc, int D, float inv_hc, float* __restrict__ x) {
    if constexpr (VEC4_OUT) static_assert(DPB == 4, "VEC4_OUT requires DPB == 4 for float4 output store");
    constexpr int IT = DPB / 2;
    __shared__ alignas(16) float trot[256];
    __shared__ alignas(16) float part[DPB * 4];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int c = warp & 3, pj = warp >> 2;
    const int g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
    uint2 wq[IT];
    float eff[IT], hv[IT];
    const float rc = (RECOMPUTE_HN && lane == 0) ? rstd[c] : 0.0f;
#pragma unroll
    for (int it = 0; it < IT; ++it) {   // the weight rows do not depend on trot: issue their loads before the FWHT
        const int d = blockIdx.x * DPB + it * 2 + pj;
        const int row = c * D + d;
        eff[it] = q4_hc_ld_f32(epu + static_cast<size_t>(row) * 4 + g);
        wq[it] = q4_hc_ld_u2(reinterpret_cast<const uint2*>(qu + static_cast<size_t>(row) * 256 + idx0));
        if constexpr (RECOMPUTE_HN) {
            hv[it] = (lane == 0)
                ? __fmul_rn(__fmul_rn(hn_or_h[static_cast<size_t>(c) * D + d], rc),
                            __fadd_rn(1.0f, w_norm[static_cast<size_t>(c) * D + d]))
                : 0.0f;
        } else {
            hv[it] = (lane == 0) ? hn_or_h[static_cast<size_t>(c) * D + d] : 0.0f;
        }
    }
    if (warp < 2) hc_trot_fwht(t, inv_hc, warp, lane, trot);
    Q4_HC_LDS_BARRIER();
#pragma unroll
    for (int it = 0; it < IT; ++it) {
        float acc = eff[it] * hc_dot8_s8_trot(wq[it].x, wq[it].y, trot, idx0);
        acc = hc_warp_sum(acc);
        if (lane == 0) part[(it * 2 + pj) * 4 + c] = sigmoidf_(acc) * hv[it];
    }
    Q4_HC_LDS_BARRIER();
    if constexpr (VEC4_OUT) {
        if (warp == 0) {
            float val = 0.0f;
            if (lane < 4) {
                float sum = 0.0f;
#pragma unroll
                for (int cc = 0; cc < 4; ++cc) sum += part[lane * 4 + cc];
                val = sum * inv_hc;
            }
            const float x0 = val;
            const float x1 = hc_quad_bcast<1>(val);
            const float x2 = hc_quad_bcast<2>(val);
            const float x3 = hc_quad_bcast<3>(val);
            if (lane == 0) hc_store_f4(x + blockIdx.x * 4, make_float4(x0, x1, x2, x3), hc_is_aligned16(x));
        }
    } else {
        if (threadIdx.x < DPB) {
            float sum = 0.0f;
            for (int cc = 0; cc < 4; ++cc) sum += part[threadIdx.x * 4 + cc];   // fixed order over the branches (hc == 4)
            x[blockIdx.x * DPB + threadIdx.x] = sum / static_cast<float>(hc);
        }
    }
}

// HIP: the same arithmetic as k_hc_up_mix (bit-identical), DPB output positions per block instead of 2.
template <int DPB>
__global__ void __launch_bounds__(256, 4) k_hc_up_mix_m(const float* __restrict__ t_all, const int8_t* __restrict__ qu, const float* __restrict__ epu, const float* __restrict__ hn_all, int hc, int D,
                                                     float inv_hc, float* __restrict__ x_all) {
    const int tok = blockIdx.y;
    hc_up_mix_dpb_impl<DPB, false, false>(t_all + static_cast<size_t>(tok) * 256, qu, epu,
                                          hn_all + static_cast<size_t>(tok) * hc * D, nullptr, nullptr,
                                          hc, D, inv_hc, x_all + static_cast<size_t>(tok) * D);
}

// HIP 2-launch companion for k_hc_nd (opt-in STRATA_Q4_D_HC=1): DPB=4 positions/block with on-the-fly hn = h * rstd * (1 + w), bit-identical to k_hc_up_mix_r
template <int DPB>
__global__ void __launch_bounds__(256, 4) k_hc_up_mix_r_m(
    const float* __restrict__ t, const int8_t* __restrict__ qu, const float* __restrict__ epu,
    const float* __restrict__ h, const float* __restrict__ w, const float* __restrict__ rstd,
    int hc, int D, float inv_hc, float* __restrict__ x) {
    hc_up_mix_dpb_impl<DPB, true, false>(t, qu, epu, h, w, rstd, hc, D, inv_hc, x);
}

// ---- Opt-in gfx1101 Wave32 optimizations (STRATA_Q4_HC_WAVE32_FUSE=1, default OFF -> bit-identical Delta-KLD=0 when unset) ----

// Wave32 k_hc_norm_rot for D == 2048: zero-LDS-tile (32B vs 8320B), single-pass float4 loads/stores,
// register-resident FWHT-128, 1 WGP-safe LDS barrier (no 4-way tile bank conflicts, no 2nd read of h).
__global__ void __launch_bounds__(256, 4) k_hc_norm_rot_w32(
    const float* __restrict__ h, const float* __restrict__ w, int hc, int D, float eps,
    float* __restrict__ hn, float* __restrict__ rot) {
    __shared__ alignas(16) float sh[8];
    const size_t base = (static_cast<size_t>(blockIdx.y) * hc + blockIdx.x) * D;
    const size_t wb = static_cast<size_t>(blockIdx.x) * D;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int sl0 = warp, sl1 = warp + 8;
    const float* hb = h + base;
    const float* wbase = w + wb;
    float* hnb = hn + base;
    float* rotb = rot + base;
    const bool h_vec4 = hc_is_aligned16(hb);
    const bool w_vec4 = hc_is_aligned16(wbase);
    const bool hn_vec4 = hc_is_aligned16(hnb);
    const bool rot_vec4 = hc_is_aligned16(rotb);
    const int off0 = (sl0 * 32 + lane) * 4;
    const int off1 = (sl1 * 32 + lane) * 4;

    const float4 h0 = hc_load_f4(hb + off0, h_vec4);
    const float4 h1 = hc_load_f4(hb + off1, h_vec4);
    const float4 w0 = hc_load_f4(wbase + off0, w_vec4);
    const float4 w1 = hc_load_f4(wbase + off1, w_vec4);

    float ss = (h0.x * h0.x + h0.y * h0.y) + (h0.z * h0.z + h0.w * h0.w) +
               (h1.x * h1.x + h1.y * h1.y) + (h1.z * h1.z + h1.w * h1.w);
    ss = hc_warp_sum(ss);
    if (lane == 0) sh[warp] = ss;
    Q4_HC_LDS_BARRIER();
    float tot = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) tot += sh[i];
    const float r = rsqrtf(tot * (1.0f / 2048.0f) + eps);

    {
        float v0[4] = {
            __fmul_rn(__fmul_rn(h0.x, r), __fadd_rn(1.0f, w0.x)),
            __fmul_rn(__fmul_rn(h0.y, r), __fadd_rn(1.0f, w0.y)),
            __fmul_rn(__fmul_rn(h0.z, r), __fadd_rn(1.0f, w0.z)),
            __fmul_rn(__fmul_rn(h0.w, r), __fadd_rn(1.0f, w0.w)),
        };
        hc_store_f4(hnb + off0, make_float4(v0[0], v0[1], v0[2], v0[3]), hn_vec4);
        dk::fwht128_warp(v0, lane);
        hc_store_f4(rotb + off0, make_float4(v0[0], v0[1], v0[2], v0[3]), rot_vec4);
    }
    {
        float v1[4] = {
            __fmul_rn(__fmul_rn(h1.x, r), __fadd_rn(1.0f, w1.x)),
            __fmul_rn(__fmul_rn(h1.y, r), __fadd_rn(1.0f, w1.y)),
            __fmul_rn(__fmul_rn(h1.z, r), __fadd_rn(1.0f, w1.z)),
            __fmul_rn(__fmul_rn(h1.w, r), __fadd_rn(1.0f, w1.w)),
        };
        hc_store_f4(hnb + off1, make_float4(v1[0], v1[1], v1[2], v1[3]), hn_vec4);
        dk::fwht128_warp(v1, lane);
        hc_store_f4(rotb + off1, make_float4(v1[0], v1[1], v1[2], v1[3]), rot_vec4);
    }
}

// Wave32 k_s8_split2 (NT = 1..4): delegates to shared s8_split2_impl (MALL-cached loads + WGP-safe LDS barrier).
template <int NT>
__global__ void __launch_bounds__(128, 4) k_s8_split2_w32(
    const int8_t* __restrict__ qa, const float* __restrict__ epa, int rows_a,
    const int8_t* __restrict__ qb, const float* __restrict__ epb, int rows_b, int K,
    const float* __restrict__ x, float* __restrict__ out_a, float* __restrict__ out_b) {
    s8_split2_impl<NT>(qa, epa, rows_a, qb, epb, rows_b, K, x, out_a, out_b);
}

// Wave32 fused norm + FWHT-128 + down/inject GEMV for N == 1 (gfx1101):
// - Streams hv/nw 1 float4 at a time instead of holding hv[16]+nw[16] (128 VGPRs -> 8 VGPRs, zero spills).
// - Exact 32 KiB LDS (reuses rot[0..3] for partial sum -> 2 blocks/CU = 8 waves/CU in 64 KiB CU LDS).
// - XOR-swizzled LDS eliminates 4-way FWHT write and 8-way GEMV read bank conflicts with 0 extra bytes.
// - MALL-cached streaming loads for packed S8_K weights/scales keep h and norm_w hot in L1/L2.
// - Register-only Wave32 RMS reduction (no __syncwarp, no 64-read LDS round-trip).
__global__ void __launch_bounds__(128, 2) k_hc_nd_w32(
    const int8_t* __restrict__ qa, const float* __restrict__ epa, int rows_a,
    const int8_t* __restrict__ qb, const float* __restrict__ epb,
    const float* __restrict__ h, const float* __restrict__ w, float eps,
    float* __restrict__ out_a, float* __restrict__ out_b, float* __restrict__ rstd_out) {
    constexpr int D = 2048, K = 8192;
    __shared__ alignas(16) float rot[K];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const bool isb = static_cast<int>(blockIdx.x) >= rows_a;
    const int row = isb ? blockIdx.x - rows_a : blockIdx.x;
    const int8_t* qr = (isb ? qb : qa) + static_cast<size_t>(row) * K;
    const float* er = (isb ? epb : epa) + static_cast<size_t>(row) * (K >> 6);
    const int g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;

    uint2 wv[8];
    float ev[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int sb = warp + 4 * i;
        ev[i] = q4_hc_ld_f32(er + sb * 4 + g);
        wv[i] = q4_hc_ld_u2(reinterpret_cast<const uint2*>(qr + sb * 256 + idx0));
    }

    const float* hg = h + static_cast<size_t>(warp) * D;
    const float* wg = w + static_cast<size_t>(warp) * D;
    const bool h_vec4 = hc_is_aligned16(hg);
    const bool w_vec4 = hc_is_aligned16(wg);
    float* mine = rot + warp * D;
    float ss = 0.0f;
#pragma unroll 4
    for (int sl = 0; sl < 16; ++sl) {
        const int base = sl * 128 + lane * 4;
        const float4 hv = hc_load_f4(hg + base, h_vec4);
        ss += (hv.x * hv.x + hv.y * hv.y) + (hv.z * hv.z + hv.w * hv.w);
        mine[hc_lds_swiz(base + 0)] = hv.x;
        mine[hc_lds_swiz(base + 1)] = hv.y;
        mine[hc_lds_swiz(base + 2)] = hv.z;
        mine[hc_lds_swiz(base + 3)] = hv.w;
    }
    ss = hc_warp_sum(ss);
    const float r = rsqrtf(ss * (1.0f / 2048.0f) + eps);
    if (blockIdx.x == 0 && lane == 0) rstd_out[warp] = r;

#pragma unroll 2
    for (int sl = 0; sl < 16; ++sl) {
        const int base = sl * 128 + lane * 4;
        const float4 nw = hc_load_f4(wg + base, w_vec4);
        float v[4] = {
            __fmul_rn(__fmul_rn(mine[hc_lds_swiz(base + 0)], r), __fadd_rn(1.0f, nw.x)),
            __fmul_rn(__fmul_rn(mine[hc_lds_swiz(base + 1)], r), __fadd_rn(1.0f, nw.y)),
            __fmul_rn(__fmul_rn(mine[hc_lds_swiz(base + 2)], r), __fadd_rn(1.0f, nw.z)),
            __fmul_rn(__fmul_rn(mine[hc_lds_swiz(base + 3)], r), __fadd_rn(1.0f, nw.w)),
        };
        dk::fwht128_warp(v, lane);
        mine[hc_lds_swiz(base + 0)] = v[0];
        mine[hc_lds_swiz(base + 1)] = v[1];
        mine[hc_lds_swiz(base + 2)] = v[2];
        mine[hc_lds_swiz(base + 3)] = v[3];
    }
    Q4_HC_LDS_BARRIER();

    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int sb = warp + 4 * i;
        acc += ev[i] * hc_dot8_s8_trot(wv[i].x, wv[i].y, rot, sb * 256 + idx0);
    }
    acc = hc_warp_sum(acc);
    Q4_HC_LDS_BARRIER();
    if (lane == 0) rot[warp] = acc;
    Q4_HC_LDS_BARRIER();
    if (threadIdx.x == 0) (isb ? out_b : out_a)[row] = ((rot[0] + rot[1]) + rot[2]) + rot[3];
}

// Wave32 k_hc_up_mix (3-launch path, DPB=4): MALL-cached weight loads, XOR-swizzled trot, WGP-safe LDS barriers, float4 output store.
template <int DPB>
__global__ void __launch_bounds__(256, 4) k_hc_up_mix_w32(
    const float* __restrict__ t_all, const int8_t* __restrict__ qu, const float* __restrict__ epu,
    const float* __restrict__ hn_all, int hc, int D, float inv_hc, float* __restrict__ x_all) {
    const int tok = blockIdx.y;
    hc_up_mix_dpb_impl<DPB, false, true>(t_all + static_cast<size_t>(tok) * 256, qu, epu,
                                         hn_all + static_cast<size_t>(tok) * hc * D, nullptr, nullptr,
                                         hc, D, inv_hc, x_all + static_cast<size_t>(tok) * D);
}

// Wave32 2-launch companion for k_hc_nd_w32 (DPB=4): MALL-cached weight loads, XOR-swizzled trot, on-the-fly hn, float4 output store.
template <int DPB>
__global__ void __launch_bounds__(256, 4) k_hc_up_mix_r_w32(
    const float* __restrict__ t, const int8_t* __restrict__ qu, const float* __restrict__ epu,
    const float* __restrict__ h, const float* __restrict__ w, const float* __restrict__ rstd,
    int hc, int D, float inv_hc, float* __restrict__ x) {
    hc_up_mix_dpb_impl<DPB, true, true>(t, qu, epu, h, w, rstd, hc, D, inv_hc, x);
}
#endif

// STRATA_Q4_D_HC (default on, =0 off), one token: norm + rotation + down + inject in ONE kernel (4 warps = the 4 branches).  Every block recomputes the group RMS and the FWHT-128 rotation of the whole 8192-vector in shared
// memory with the very operations of the three-kernel path (the summation order of the 256-thread block of k_hc_norm_rot is emulated; the products h * r * (1 + w) are explicit __fmul_rn / __fadd_rn: the
// compiler would contract them into an FMA and change the last bit, see phaseA-tests/qwen4/decode/hctest.cu), after it has issued every global load up front (weight row, the warp's group of h and of w).
// It writes t (down), raw (inject) and the four group rstd values (rstd_out, read by k_hc_up_mix_r: hn = h * rstd * (1 + w) is formed there, bit-identical to hn).
__global__ void __launch_bounds__(128, 2) k_hc_nd(const int8_t* __restrict__ qa, const float* __restrict__ epa, int rows_a, const int8_t* __restrict__ qb, const float* __restrict__ epb, const float* __restrict__ h,
                                                const float* __restrict__ w, float eps, float* __restrict__ out_a, float* __restrict__ out_b, float* __restrict__ rstd_out) {
    constexpr int D = 2048, K = 8192;
    __shared__ alignas(16) float rot[K];   // exact 32 KiB LDS (reuses rot[0..3] for warp reduction -> 2 blocks/CU on gfx1101)
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const bool isb = static_cast<int>(blockIdx.x) >= rows_a;
    const int row = isb ? blockIdx.x - rows_a : blockIdx.x;
    const int8_t* qr = (isb ? qb : qa) + static_cast<size_t>(row) * K;
    const float* er = (isb ? epb : epa) + static_cast<size_t>(row) * (K >> 6);
    const int g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
    uint2 wv[8];
    float ev[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int sb = warp + 4 * i;
        ev[i] = Q4_HC_LD_F32(er + sb * 4 + g);
        wv[i] = Q4_HC_LD_U2(reinterpret_cast<const uint2*>(qr + sb * 256 + idx0));
    }
    dk::pdl_trigger();   // STRATA_Q4_D_PDL: k_hc_up_mix_r (launched with the programmatic attribute) may start once every block of this grid is here; it waits for our completion before it reads t / rstd
    const float* hg = h + static_cast<size_t>(warp) * D;
    const float* wg = w + static_cast<size_t>(warp) * D;
    const bool h_vec4 = hc_is_aligned16(hg);
    const bool w_vec4 = hc_is_aligned16(wg);
    float4 hv[16], nw[16];
#pragma unroll
    for (int sl = 0; sl < 16; ++sl) {
        const int base = sl * 128 + lane * 4;
        hv[sl] = hc_load_f4(hg + base, h_vec4);
        nw[sl] = hc_load_f4(wg + base, w_vec4);
    }
    float* mine = rot + warp * D;
#pragma unroll
    for (int sl = 0; sl < 16; ++sl) *reinterpret_cast<float4*>(mine + sl * 128 + lane * 4) = hv[sl];
    strata::core::hip_lds_wait();
    float tot = 0.0f;
#pragma unroll
    for (int vw = 0; vw < 8; ++vw) {
        float ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) { const float v = mine[vw * 32 + lane + 256 * i]; ss += v * v; }
        ss = hc_warp_sum(ss);
        tot += ss;
    }
    const float r = rsqrtf(tot / static_cast<float>(D) + eps);
    if (blockIdx.x == 0 && lane == 0) rstd_out[warp] = r;
    strata::core::hip_lds_wait();   // finish intra-warp reads of mine before swizzled FWHT writes
#pragma unroll
    for (int sl = 0; sl < 16; ++sl) {
        float v[4] = {__fmul_rn(__fmul_rn(hv[sl].x, r), __fadd_rn(1.0f, nw[sl].x)), __fmul_rn(__fmul_rn(hv[sl].y, r), __fadd_rn(1.0f, nw[sl].y)), __fmul_rn(__fmul_rn(hv[sl].z, r), __fadd_rn(1.0f, nw[sl].z)), __fmul_rn(__fmul_rn(hv[sl].w, r), __fadd_rn(1.0f, nw[sl].w))};   // explicit: no contraction
        dk::fwht128_warp(v, lane);
        const int base = sl * 128 + lane * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) mine[hc_lds_swiz(base + i)] = v[i];
    }
    Q4_HC_LDS_BARRIER();
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int sb = warp + 4 * i;
        acc += ev[i] * hc_dot8_s8_trot(wv[i].x, wv[i].y, rot, sb * 256 + idx0);
    }
    acc = hc_warp_sum(acc);
    Q4_HC_LDS_BARRIER();   // finish all warps' reads of rot before reusing rot[0..3]
    if (lane == 0) rot[warp] = acc;
    Q4_HC_LDS_BARRIER();
    if (threadIdx.x == 0) (isb ? out_b : out_a)[row] = ((rot[0] + rot[1]) + rot[2]) + rot[3];
}

// k_hc_up_mix reading hn as h * rstd * (1 + w) (the same float operations that formed hn), for k_hc_nd
__global__ void __launch_bounds__(256, 4) k_hc_up_mix_r(const float* __restrict__ t_all, const int8_t* __restrict__ qu, const float* __restrict__ epu, const float* __restrict__ h, const float* __restrict__ w,
                                                     const float* __restrict__ rstd, int hc, int D, float inv_hc, float* __restrict__ x_all) {
    __shared__ alignas(16) float trot[256];
    __shared__ alignas(16) float part[8];
    const float* t = t_all;
    float* x = x_all;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int dloc = warp >> 2, c = warp & 3;
    const int d = blockIdx.x * 2 + dloc;
    const int row = c * D + d;
    const int g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
    const float eff = Q4_HC_LD_F32(epu + static_cast<size_t>(row) * 4 + g);   // the weight loads first
    const uint2 wq = Q4_HC_LD_U2(reinterpret_cast<const uint2*>(qu + static_cast<size_t>(row) * 256 + idx0));
    dk::pdl_wait();   // t and rstd come from k_hc_nd (the weight loads above do not depend on it)
    float hnv = 0.0f;
    if (lane == 0) hnv = __fmul_rn(__fmul_rn(h[static_cast<size_t>(c) * D + d], rstd[c]), __fadd_rn(1.0f, w[static_cast<size_t>(c) * D + d]));
    if (warp < 2) hc_trot_fwht(t, inv_hc, warp, lane, trot);
    Q4_HC_LDS_BARRIER();
    float acc = eff * hc_dot8_s8_trot(wq.x, wq.y, trot, idx0);
    acc = hc_warp_sum(acc);
    if (lane == 0) part[warp] = sigmoidf_(acc) * hnv;
    Q4_HC_LDS_BARRIER();
    if (threadIdx.x < 2) {
        const int dd = blockIdx.x * 2 + threadIdx.x;
        float sum = 0.0f;
        for (int cc = 0; cc < 4; ++cc) sum += part[threadIdx.x * 4 + cc];   // fixed order over the branches (hc == 4)
        x[dd] = sum / static_cast<float>(hc);
    }
}

// ---- STRATA_Q4_D_S8F=1, one token, cards without packed copies: the same kernels as k_s8_split2 / k_hc_up_mix over the FILE form of the S8_K matrices (262-byte superblocks; see k_s8f_split in q4_gemv.cu)
__device__ __forceinline__ void ld_s8f(const uint8_t* sbp, int g, int idx0, uint32_t ww[2], float& eff) {
    const float Dh = __half2float(__ushort_as_half(*reinterpret_cast<const unsigned short*>(sbp)));
    eff = Dh * (static_cast<float>(sbp[2 + g]) / 255.0f);
    const uintptr_t a = reinterpret_cast<uintptr_t>(sbp + 6 + idx0);
    if (a & 2) {
        // Read strictly [a .. a+7] (16b + aligned 32b + 16b) so idx0 == 248 never reads 2 bytes past the 262-byte superblock.
        const uint32_t lo16 = q4_hc_ld_u16(a);
        const uint32_t mid32 = q4_hc_ld_u32(a + 2);
        const uint32_t hi16 = q4_hc_ld_u16(a + 6);
        ww[0] = lo16 | (mid32 << 16);
        ww[1] = (mid32 >> 16) | (hi16 << 16);
    } else {
        ww[0] = q4_hc_ld_u32(a);
        ww[1] = q4_hc_ld_u32(a + 4);
    }
}

__global__ void __launch_bounds__(128, 4) k_s8_split2f(const uint8_t* __restrict__ wa, int rows_a, const uint8_t* __restrict__ wb, int K, const float* __restrict__ x, float* __restrict__ out_a, float* __restrict__ out_b) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const bool isb = static_cast<int>(blockIdx.x) >= rows_a;
    const int row = isb ? blockIdx.x - rows_a : blockIdx.x;
    const int nsb = K >> 8, g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
    const uint8_t* wr = (isb ? wb : wa) + static_cast<size_t>(row) * nsb * 262;
    float acc = 0.0f;
#pragma unroll 8
    for (int sb = warp; sb < nsb; sb += 4) {
        uint32_t ww[2];
        float eff;
        ld_s8f(wr + static_cast<size_t>(sb) * 262, g, idx0, ww, eff);
        const float* xp = x + sb * 256 + idx0;
        const bool x_vec4 = hc_is_aligned16(xp);
        acc += eff * hc_dot8_s8_vec(ww[0], ww[1], hc_load_f4(xp, x_vec4), hc_load_f4(xp + 4, x_vec4));
    }
    acc = hc_warp_sum(acc);
    __shared__ alignas(16) float part[4];
    if (lane == 0) part[warp] = acc;
    Q4_HC_LDS_BARRIER();
    if (threadIdx.x == 0) (isb ? out_b : out_a)[row] = ((part[0] + part[1]) + part[2]) + part[3];
}

__global__ void __launch_bounds__(256, 4) k_hc_up_mix_f(const float* __restrict__ t, const uint8_t* __restrict__ wu, const float* __restrict__ hn, int hc, int D, float inv_hc, float* __restrict__ x) {
    __shared__ alignas(16) float trot[256];
    __shared__ alignas(16) float part[8];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (warp < 2) hc_trot_fwht(t, inv_hc, warp, lane, trot);
    Q4_HC_LDS_BARRIER();
    const int dloc = warp >> 2, c = warp & 3;
    const int d = blockIdx.x * 2 + dloc;
    const int row = c * D + d;
    const int g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
    uint32_t ww[2];
    float eff;
    ld_s8f(wu + static_cast<size_t>(row) * 262, g, idx0, ww, eff);
    float acc = eff * hc_dot8_s8_trot(ww[0], ww[1], trot, idx0);
    acc = hc_warp_sum(acc);
    if (lane == 0) part[warp] = sigmoidf_(acc) * hn[static_cast<size_t>(c) * D + d];
    Q4_HC_LDS_BARRIER();
    if (threadIdx.x < 2) {
        const int dd = blockIdx.x * 2 + threadIdx.x;
        float sum = 0.0f;
        for (int cc = 0; cc < 4; ++cc) sum += part[threadIdx.x * 4 + cc];
        x[dd] = sum / static_cast<float>(hc);
    }
}

// ---- Fused hc_up_mix + trailing FWHT-128(x -> xr): 128 output positions per block (grid: (D / 128, N)) ----
// Eliminates the separate L::fwht128(x, xr, N, D, s) launch and VRAM read round-trip (80 launches/step).
// Bit-exact (Delta-KLD = 0.0) with k_hc_up_mix[_r|_f] + L::fwht128 on both gfx1101 (Wave32) and sm_86 (CUDA):
// - Same hc_trot_fwht(t, inv_hc) into XOR-swizzled trot[256] (computed once per 128 positions vs 32..64x).
// - Prefetches first position's 4 branch weights before pdl_wait() and trot FWHT, then frees those registers.
// - Explicit __fadd_rn / __fmul_rn for c = 0..3 accumulation (prevents FMA contraction vs part[0..3] sum).
// - Coalesced float4 stores to x and xr with dk::fwht128_warp(v, lane) directly on registers (zero bank conflicts via hc_lds_swiz).
template <int BLOCK_WARPS, bool RECOMPUTE_HN, bool FILE_FORM>
static __device__ __forceinline__ void hc_up_mix_fwht_impl(
    const float* __restrict__ t,
    const int8_t* __restrict__ qu, const float* __restrict__ epu,
    const uint8_t* __restrict__ wu,
    const float* __restrict__ hn_or_h, const float* __restrict__ w_norm, const float* __restrict__ rstd,
    int hc, int D, float inv_hc,
    float* __restrict__ x, float* __restrict__ xr) {
    static_assert(BLOCK_WARPS == 8 || BLOCK_WARPS == 16, "BLOCK_WARPS must divide 128 (8 or 16)");
    constexpr int POS_PER_WARP = 128 / BLOCK_WARPS;
    __shared__ alignas(16) float trot[256];
    __shared__ alignas(16) float x_tile[128];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 3;
    const int idx0 = g * 64 + (lane & 7) * 8;
    const int d_base = static_cast<int>(blockIdx.x) * 128;

    // Prefetch it == 0 (all 4 branches) before pdl_wait / trot FWHT to hide initial global load latency.
    uint2 w_first[4];
    float eff_first[4];
    {
        const int d0 = d_base + warp;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const size_t row = static_cast<size_t>(c) * D + d0;
            if constexpr (FILE_FORM) {
                uint32_t ww[2];
                ld_s8f(wu + row * 262, g, idx0, ww, eff_first[c]);
                w_first[c] = make_uint2(ww[0], ww[1]);
            } else {
                eff_first[c] = Q4_HC_LD_F32(epu + row * 4 + g);
                w_first[c] = Q4_HC_LD_U2(reinterpret_cast<const uint2*>(qu + row * 256 + idx0));
            }
        }
    }

    if constexpr (RECOMPUTE_HN) {
        dk::pdl_wait();
    }
    if (warp < 2) hc_trot_fwht(t, inv_hc, warp, lane, trot);
    Q4_HC_LDS_BARRIER();

    float rc0 = 0.0f, rc1 = 0.0f, rc2 = 0.0f, rc3 = 0.0f;
    if constexpr (RECOMPUTE_HN) {
        if (lane == 0) {
            rc0 = rstd[0];
            rc1 = rstd[1];
            rc2 = rstd[2];
            rc3 = rstd[3];
        }
    }

    // Peel it == 0 so w_first/eff_first registers are released immediately before the main loop.
    {
        const int pos = warp;
        const int d = d_base + pos;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const size_t row = static_cast<size_t>(c) * D + d;
            float acc = eff_first[c] * hc_dot8_s8_trot(w_first[c].x, w_first[c].y, trot, idx0);
            acc = hc_warp_sum(acc);
            if (lane == 0) {
                float hnv;
                if constexpr (RECOMPUTE_HN) {
                    const float rc = (c == 0) ? rc0 : (c == 1) ? rc1 : (c == 2) ? rc2 : rc3;
                    hnv = __fmul_rn(__fmul_rn(hn_or_h[row], rc), __fadd_rn(1.0f, w_norm[row]));
                } else {
                    hnv = hn_or_h[row];
                }
                sum = __fadd_rn(sum, __fmul_rn(sigmoidf_(acc), hnv));
            }
        }
        if (lane == 0) x_tile[hc_lds_swiz(pos)] = sum / static_cast<float>(hc);
    }

#pragma unroll 2
    for (int it = 1; it < POS_PER_WARP; ++it) {
        const int pos = it * BLOCK_WARPS + warp;
        const int d = d_base + pos;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const size_t row = static_cast<size_t>(c) * D + d;
            float acc;
            if constexpr (FILE_FORM) {
                uint32_t ww[2];
                float eff;
                ld_s8f(wu + row * 262, g, idx0, ww, eff);
                acc = eff * hc_dot8_s8_trot(ww[0], ww[1], trot, idx0);
            } else {
                const float eff = Q4_HC_LD_F32(epu + row * 4 + g);
                const uint2 w = Q4_HC_LD_U2(reinterpret_cast<const uint2*>(qu + row * 256 + idx0));
                acc = eff * hc_dot8_s8_trot(w.x, w.y, trot, idx0);
            }
            acc = hc_warp_sum(acc);
            if (lane == 0) {
                float hnv;
                if constexpr (RECOMPUTE_HN) {
                    const float rc = (c == 0) ? rc0 : (c == 1) ? rc1 : (c == 2) ? rc2 : rc3;
                    hnv = __fmul_rn(__fmul_rn(hn_or_h[row], rc), __fadd_rn(1.0f, w_norm[row]));
                } else {
                    hnv = hn_or_h[row];
                }
                sum = __fadd_rn(sum, __fmul_rn(sigmoidf_(acc), hnv));
            }
        }
        if (lane == 0) x_tile[hc_lds_swiz(pos)] = sum / static_cast<float>(hc);
    }

    Q4_HC_LDS_BARRIER();
    if (warp == 0) {
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = x_tile[hc_lds_swiz(lane * 4 + i)];
        float* xp = x + d_base + lane * 4;
        hc_store_f4(xp, make_float4(v[0], v[1], v[2], v[3]), hc_is_aligned16(xp));
        dk::fwht128_warp(v, lane);
        float* xrp = xr + d_base + lane * 4;
        hc_store_f4(xrp, make_float4(v[0], v[1], v[2], v[3]), hc_is_aligned16(xrp));
    }
}

__global__ void __launch_bounds__(512, 2) k_hc_up_mix_fwht_512(
    const float* __restrict__ t_all, const int8_t* __restrict__ qu, const float* __restrict__ epu,
    const float* __restrict__ hn_all, int hc, int D, float inv_hc,
    float* __restrict__ x_all, float* __restrict__ xr_all) {
    const int tok = blockIdx.y;
    hc_up_mix_fwht_impl<16, false, false>(
        t_all + static_cast<size_t>(tok) * 256, qu, epu, nullptr,
        hn_all + static_cast<size_t>(tok) * hc * D, nullptr, nullptr,
        hc, D, inv_hc, x_all + static_cast<size_t>(tok) * D, xr_all + static_cast<size_t>(tok) * D);
}

__global__ void __launch_bounds__(256, 4) k_hc_up_mix_fwht_256(
    const float* __restrict__ t_all, const int8_t* __restrict__ qu, const float* __restrict__ epu,
    const float* __restrict__ hn_all, int hc, int D, float inv_hc,
    float* __restrict__ x_all, float* __restrict__ xr_all) {
    const int tok = blockIdx.y;
    hc_up_mix_fwht_impl<8, false, false>(
        t_all + static_cast<size_t>(tok) * 256, qu, epu, nullptr,
        hn_all + static_cast<size_t>(tok) * hc * D, nullptr, nullptr,
        hc, D, inv_hc, x_all + static_cast<size_t>(tok) * D, xr_all + static_cast<size_t>(tok) * D);
}

__global__ void __launch_bounds__(512, 2) k_hc_up_mix_fwht_r_512(
    const float* __restrict__ t, const int8_t* __restrict__ qu, const float* __restrict__ epu,
    const float* __restrict__ h, const float* __restrict__ w, const float* __restrict__ rstd,
    int hc, int D, float inv_hc, float* __restrict__ x, float* __restrict__ xr) {
    hc_up_mix_fwht_impl<16, true, false>(
        t, qu, epu, nullptr, h, w, rstd, hc, D, inv_hc, x, xr);
}

__global__ void __launch_bounds__(512, 2) k_hc_up_mix_fwht_f_512(
    const float* __restrict__ t, const uint8_t* __restrict__ wu, const float* __restrict__ hn,
    int hc, int D, float inv_hc, float* __restrict__ x, float* __restrict__ xr) {
    hc_up_mix_fwht_impl<16, false, true>(
        t, nullptr, nullptr, wu, hn, nullptr, nullptr, hc, D, inv_hc, x, xr);
}

// Wide windows (NT 5..16): RB rows per block share every activation load (rot[t] is read once per superblock and token for RB rows).  The arithmetic of each (row, token) is the one of k_s8_split2:
// the superblocks split over the 4 warps by parity, the same sequence per lane, the same butterfly and the same ((p0 + p1) + p2) + p3 combine.  rows_a and rows_b are multiples of RB.
template <int NT, int RB>
__global__ void __launch_bounds__(128, 2) k_s8_split2_nt(const int8_t* __restrict__ qa, const float* __restrict__ epa, int rows_a, const int8_t* __restrict__ qb, const float* __restrict__ epb, int rows_b, int K,
                                                      const float* __restrict__ x, float* __restrict__ out_a, float* __restrict__ out_b) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r0 = blockIdx.x * RB;
    const bool isb = r0 >= rows_a;
    const int row0 = isb ? r0 - rows_a : r0;
    const int8_t* q = isb ? qb : qa;
    const float* ep = isb ? epb : epa;
    const int nsb = K >> 8, g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
    float acc[RB][NT];
#pragma unroll
    for (int r = 0; r < RB; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[r][t] = 0.0f;
#pragma unroll 2
    for (int sb = warp; sb < nsb; sb += 4) {
        uint2 w[RB];
        float eff[RB];
#pragma unroll
        for (int r = 0; r < RB; ++r) {
            eff[r] = Q4_HC_LD_F32(ep + static_cast<size_t>(row0 + r) * (K >> 6) + sb * 4 + g);
            w[r] = Q4_HC_LD_U2(reinterpret_cast<const uint2*>(q + static_cast<size_t>(row0 + r) * K + sb * 256 + idx0));
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float* xp = x + static_cast<size_t>(t) * K + sb * 256 + idx0;
            const bool x_vec4 = hc_is_aligned16(xp);
            const float4 xa = hc_load_f4(xp, x_vec4), xb = hc_load_f4(xp + 4, x_vec4);
#pragma unroll
            for (int r = 0; r < RB; ++r)
                acc[r][t] += eff[r] * hc_dot8_s8_vec(w[r].x, w[r].y, xa, xb);
        }
    }
#pragma unroll
    for (int r = 0; r < RB; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t)
            acc[r][t] = hc_warp_sum(acc[r][t]);
    __shared__ alignas(16) float part[4][RB][NT];
#pragma unroll
    for (int r = 0; r < RB; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t)
            if (lane == 0) part[warp][r][t] = acc[r][t];
    Q4_HC_LDS_BARRIER();
    for (int i = threadIdx.x; i < RB * NT; i += blockDim.x) {
        const int r = i / NT, t = i % NT;
        (isb ? out_b + static_cast<size_t>(t) * rows_b : out_a + static_cast<size_t>(t) * rows_a)[row0 + r] = ((part[0][r][t] + part[1][r][t]) + part[2][r][t]) + part[3][r][t];
    }
}

// the same for NT = 2..4 tokens in one block: the up weights of a position are read once for all NT tokens (grid D / 2, no token axis); every token's arithmetic is the one of k_hc_up_mix
template <int NT>
__global__ void __launch_bounds__(256, 2) k_hc_up_mix_n(const float* __restrict__ t_all, const int8_t* __restrict__ qu, const float* __restrict__ epu, const float* __restrict__ hn_all, int hc, int D,
                                                     float inv_hc, float* __restrict__ x_all) {
    __shared__ alignas(16) float trot[NT][256];
    __shared__ alignas(16) float part[NT][8];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (warp < 2) {   // silu(t / hc) then FWHT-128 of each half, per token
#pragma unroll
        for (int tk = 0; tk < NT; ++tk)
            hc_trot_fwht(t_all + static_cast<size_t>(tk) * 256, inv_hc, warp, lane, trot[tk]);
    }
    Q4_HC_LDS_BARRIER();
    const int dloc = warp >> 2, c = warp & 3;
    const int d = blockIdx.x * 2 + dloc;
    const int row = c * D + d;
    const int g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
    const float eff = Q4_HC_LD_F32(epu + static_cast<size_t>(row) * 4 + g);
    const uint2 w = Q4_HC_LD_U2(reinterpret_cast<const uint2*>(qu + static_cast<size_t>(row) * 256 + idx0));
#pragma unroll
    for (int tk = 0; tk < NT; ++tk) {
        float acc = eff * hc_dot8_s8_trot(w.x, w.y, trot[tk], idx0);
        acc = hc_warp_sum(acc);
        if (lane == 0) part[tk][warp] = sigmoidf_(acc) * hn_all[static_cast<size_t>(tk) * hc * D + static_cast<size_t>(c) * D + d];
    }
    Q4_HC_LDS_BARRIER();
    if (threadIdx.x < 2 * NT) {
        const int tk = threadIdx.x >> 1, dd = blockIdx.x * 2 + (threadIdx.x & 1);
        float sum = 0.0f;
        for (int cc = 0; cc < 4; ++cc) sum += part[tk][(threadIdx.x & 1) * 4 + cc];   // fixed order over the branches (hc == 4)
        x_all[static_cast<size_t>(tk) * D + dd] = sum / static_cast<float>(hc);
    }
}

}  // namespace

}  // namespace strata::q4lite::gpu
