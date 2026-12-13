// src/q4lite/q4_hc_kernels.cuh - device helpers and hyper-connection kernels split from q4_hc.cu.
#pragma once

namespace strata::q4lite::gpu {

namespace {

#if defined(STRATA_HIP_LDS_BARRIER)
#define Q4_HC_LDS_BARRIER() STRATA_HIP_LDS_BARRIER()
#elif defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__))
#define Q4_HC_LDS_BARRIER() asm volatile("s_wait_dscnt 0x0\n\ts_barrier_signal -1\n\ts_barrier_wait -1" ::: "memory")
#elif defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__))
// WGP-safe LDS-only barrier for RX 7800 XT (gfx1101, ROCm 10.2): waits on lgkmcnt(0) without draining in-flight vmcnt.
#define Q4_HC_LDS_BARRIER() do { \
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local"); \
    __builtin_amdgcn_s_waitcnt(0x7 | (0x3f << 10)); \
    __builtin_amdgcn_s_barrier(); \
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local"); \
} while (0)
#else
#define Q4_HC_LDS_BARRIER() __syncthreads()
#endif

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
static __device__ __forceinline__ float q4_hc_ldcg_f32(const float* p) {
    return __builtin_nontemporal_load(p);
}
static __device__ __forceinline__ uint2 q4_hc_ldcg_u2(const uint2* p) {
    // Clang __builtin_nontemporal_load requires a scalar/vector pointer (not struct uint2).
    const uint64_t raw = __builtin_nontemporal_load(reinterpret_cast<const uint64_t*>(p));
    return make_uint2(static_cast<uint32_t>(raw), static_cast<uint32_t>(raw >> 32));
}
#define Q4_HC_NT_F32(p) q4_hc_ldcg_f32(p)
#define Q4_HC_NT_U2(p)  q4_hc_ldcg_u2(p)
#else
#define Q4_HC_NT_F32(p) (*(p))
#define Q4_HC_NT_U2(p)  (*(p))
#endif

template <int M>
static __device__ __forceinline__ float hc_shfl_xor(float v) {
    static_assert((M >= 1 && M <= 15) || M == 16, "hc_shfl_xor mask must be 1..16");
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE == 32
    const int x = __float_as_int(v);
    if constexpr (M == 16) return __int_as_float(__builtin_amdgcn_permlanex16(x, x, 0x76543210u, 0xfedcba98u, false, false));
    else return __int_as_float(__builtin_amdgcn_mov_dpp(x, 0x160 | M, 0xF, 0xF, false));
#elif defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE == 64)
    return __shfl_xor(v, M, 32);
#else
    return __shfl_xor_sync(0xFFFFFFFFu, v, M);
#endif
}

template <int L>
static __device__ __forceinline__ float hc_quad_bcast(float v) {
    static_assert(L >= 0 && L <= 3, "quad broadcast lane must be 0..3");
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE == 32
    constexpr int kCtrl = (L << 6) | (L << 4) | (L << 2) | L;
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), kCtrl, 0xF, 0xF, false));
#elif defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE == 64)
    return __shfl(v, L, 4);
#else
    return __shfl_sync(0xFFFFFFFFu, v, L, 4);
#endif
}

static __device__ __forceinline__ float hc_warp_sum(float v) {
    v += hc_shfl_xor<16>(v);
    v += hc_shfl_xor<8>(v);
    v += hc_shfl_xor<4>(v);
    v += hc_shfl_xor<2>(v);
    v += hc_shfl_xor<1>(v);
    return v;
}

// Bijective zero-overhead LDS bank swizzle for Wave32 (32 banks x 4B):
// eliminates 4-way conflicts on lane*4+i writes and 8-way conflicts on lane*8+j reads with 0 extra LDS bytes.
static __device__ __forceinline__ int hc_lds_swiz(int idx) {
    return idx ^ ((idx >> 5) & 7);
}

__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float siluf_(float x) { return x / (1.0f + expf(-x)); }

// grid (hc, N), block 256: one group of D = 2048 values per block (D must be 2048: 8 warps x 2 slices x 128)
__global__ void __launch_bounds__(256, 4) k_hc_norm_rot(const float* __restrict__ h, const float* __restrict__ w, int hc, int D, float eps, float* __restrict__ hn, float* __restrict__ rot) {
    __shared__ float sh[8];
    __shared__ float tile[2048];
    const size_t base = (static_cast<size_t>(blockIdx.y) * hc + blockIdx.x) * D;
    const size_t wb = static_cast<size_t>(blockIdx.x) * D;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) { const float v = h[base + d]; ss += v * v; }
    ss = hc_warp_sum(ss);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) sh[warp] = ss;
    Q4_HC_LDS_BARRIER();
    float tot = 0.0f;
    for (int i = 0; i < (blockDim.x >> 5); ++i) tot += sh[i];   // fixed order
    const float r = rsqrtf(tot / static_cast<float>(D) + eps);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        const float v = h[base + d] * r * (1.0f + w[wb + d]);
        hn[base + d] = v;
        tile[d] = v;
    }
    Q4_HC_LDS_BARRIER();
    for (int sl = warp; sl < D / 128; sl += (blockDim.x >> 5)) {
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = tile[sl * 128 + lane * 4 + i];
        dk::fwht128_warp(v, lane);
#pragma unroll
        for (int i = 0; i < 4; ++i) rot[base + sl * 128 + lane * 4 + i] = v[i];
    }
}

// one row per block of 4 warps over a packed S8_K matrix with nsb = K / 256 superblocks split over the 4 warps; block b < rows_a reads matrix A, else matrix B; NT tokens share the weight reads
template <int NT>
__global__ void __launch_bounds__(128, 4) k_s8_split2(const int8_t* __restrict__ qa, const float* __restrict__ epa, int rows_a, const int8_t* __restrict__ qb, const float* __restrict__ epb, int rows_b, int K,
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
        const float eff = Q4_HC_NT_F32(er + sb * 4 + g);
        const uint2 w = Q4_HC_NT_U2(reinterpret_cast<const uint2*>(qr + sb * 256 + idx0));
        const uint32_t ww[2] = {w.x, w.y};
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float4* xp = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * K + sb * 256 + idx0);
            const float4 xa = xp[0], xb = xp[1];
            const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
            float s = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) s += static_cast<float>(static_cast<int8_t>((ww[j >> 2] >> (8 * (j & 3))) & 0xFFu)) * xs[j];
            acc[t] += eff * s;
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t)
        acc[t] = hc_warp_sum(acc[t]);
    __shared__ float part[4][NT];
#pragma unroll
    for (int t = 0; t < NT; ++t)
        if (lane == 0) part[warp][t] = acc[t];
    Q4_HC_LDS_BARRIER();
    if (threadIdx.x == 0) {
#pragma unroll
        for (int t = 0; t < NT; ++t) (isb ? out_b + static_cast<size_t>(t) * rows_b : out_a + static_cast<size_t>(t) * rows_a)[row] = ((part[0][t] + part[1][t]) + part[2][t]) + part[3][t];
    }
}

// grid (D / 2, N), block 256 (8 warps = 2 output positions d x 4 branches c).  t [N][rank = 256] (the down GEMV output).  up: packed S8_K [hc * D rows, K = rank = 256].
__global__ void __launch_bounds__(256, 4) k_hc_up_mix(const float* __restrict__ t_all, const int8_t* __restrict__ qu, const float* __restrict__ epu, const float* __restrict__ hn_all, int hc, int D, float inv_hc,
                                                   float* __restrict__ x_all) {
    __shared__ float trot[256];
    __shared__ float part[8];
    const int tok = blockIdx.y;
    const float* t = t_all + static_cast<size_t>(tok) * 256;
    const float* hn = hn_all + static_cast<size_t>(tok) * hc * D;
    float* x = x_all + static_cast<size_t>(tok) * D;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (warp < 2) {   // silu(t / hc) then FWHT-128 of each half
        const float4 tv = reinterpret_cast<const float4*>(t)[warp * 32 + lane];
        float v[4] = {siluf_(tv.x * inv_hc), siluf_(tv.y * inv_hc), siluf_(tv.z * inv_hc), siluf_(tv.w * inv_hc)};
        dk::fwht128_warp(v, lane);
        const int base = warp * 128 + lane * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) trot[hc_lds_swiz(base + i)] = v[i];
    }
    Q4_HC_LDS_BARRIER();
    const int dloc = warp >> 2, c = warp & 3;
    const int d = blockIdx.x * 2 + dloc;
    const int row = c * D + d;
    const int g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
    const float eff = Q4_HC_NT_F32(epu + static_cast<size_t>(row) * 4 + g);
    const uint2 w = Q4_HC_NT_U2(reinterpret_cast<const uint2*>(qu + static_cast<size_t>(row) * 256 + idx0));
    const uint32_t ww[2] = {w.x, w.y};
    float s = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) s += static_cast<float>(static_cast<int8_t>((ww[j >> 2] >> (8 * (j & 3))) & 0xFFu)) * trot[hc_lds_swiz(idx0 + j)];
    float acc = eff * s;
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
// HIP: the same arithmetic as k_hc_up_mix (bit-identical), DPB output positions per block instead of 2: the silu + FWHT of the 256 down outputs is done once per block (it was repeated by every
// 2-position block, 1024 times) and the DPB / 2 row loads of a warp are issued together.  grid (D / DPB, N), block 256.
template <int DPB>
__global__ void __launch_bounds__(256, 4) k_hc_up_mix_m(const float* __restrict__ t_all, const int8_t* __restrict__ qu, const float* __restrict__ epu, const float* __restrict__ hn_all, int hc, int D,
                                                     float inv_hc, float* __restrict__ x_all) {
    constexpr int IT = DPB / 2;
    __shared__ float trot[256];
    __shared__ float part[DPB * 4];
    const int tok = blockIdx.y;
    const float* t = t_all + static_cast<size_t>(tok) * 256;
    const float* hn = hn_all + static_cast<size_t>(tok) * hc * D;
    float* x = x_all + static_cast<size_t>(tok) * D;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int c = warp & 3, pj = warp >> 2;
    const int g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
    uint2 w[IT];
    float eff[IT], hv[IT];
#pragma unroll
    for (int it = 0; it < IT; ++it) {   // the weight rows do not depend on trot: issue their loads before the FWHT
        const int d = blockIdx.x * DPB + it * 2 + pj;
        const int row = c * D + d;
        eff[it] = q4_hc_ldcg_f32(epu + static_cast<size_t>(row) * 4 + g);
        w[it] = q4_hc_ldcg_u2(reinterpret_cast<const uint2*>(qu + static_cast<size_t>(row) * 256 + idx0));
        hv[it] = (lane == 0) ? hn[static_cast<size_t>(c) * D + d] : 0.0f;
    }
    if (warp < 2) {   // silu(t / hc) then FWHT-128 of each half
        const float4 tv = reinterpret_cast<const float4*>(t)[warp * 32 + lane];
        float v[4] = {siluf_(tv.x * inv_hc), siluf_(tv.y * inv_hc), siluf_(tv.z * inv_hc), siluf_(tv.w * inv_hc)};
        dk::fwht128_warp(v, lane);
#pragma unroll
        for (int i = 0; i < 4; ++i) trot[hc_lds_swiz(warp * 128 + lane * 4 + i)] = v[i];
    }
    Q4_HC_LDS_BARRIER();
#pragma unroll
    for (int it = 0; it < IT; ++it) {
        const uint32_t ww[2] = {w[it].x, w[it].y};
        float s = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) s += static_cast<float>(static_cast<int8_t>((ww[j >> 2] >> (8 * (j & 3))) & 0xFFu)) * trot[hc_lds_swiz(idx0 + j)];
        float acc = eff[it] * s;
        acc = hc_warp_sum(acc);
        if (lane == 0) part[(it * 2 + pj) * 4 + c] = sigmoidf_(acc) * hv[it];
    }
    Q4_HC_LDS_BARRIER();
    if (threadIdx.x < DPB) {
        float sum = 0.0f;
        for (int cc = 0; cc < 4; ++cc) sum += part[threadIdx.x * 4 + cc];   // fixed order over the branches (hc == 4)
        x[blockIdx.x * DPB + threadIdx.x] = sum / static_cast<float>(hc);
    }
}

// HIP 2-launch companion for k_hc_nd (opt-in STRATA_Q4_D_HC=1): DPB=4 positions/block with on-the-fly hn = h * rstd * (1 + w), bit-identical to k_hc_up_mix_r
template <int DPB>
__global__ void __launch_bounds__(256, 4) k_hc_up_mix_r_m(
    const float* __restrict__ t, const int8_t* __restrict__ qu, const float* __restrict__ epu,
    const float* __restrict__ h, const float* __restrict__ w, const float* __restrict__ rstd,
    int hc, int D, float inv_hc, float* __restrict__ x) {
    constexpr int IT = DPB / 2;
    __shared__ float trot[256];
    __shared__ float part[DPB * 4];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int c = warp & 3, pj = warp >> 2;
    const int g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
    uint2 wq[IT];
    float eff[IT], hnv[IT];
    const float rc = (lane == 0) ? rstd[c] : 0.0f;
#pragma unroll
    for (int it = 0; it < IT; ++it) {
        const int d = blockIdx.x * DPB + it * 2 + pj;
        const int row = c * D + d;
        eff[it] = q4_hc_ldcg_f32(epu + static_cast<size_t>(row) * 4 + g);
        wq[it] = q4_hc_ldcg_u2(reinterpret_cast<const uint2*>(qu + static_cast<size_t>(row) * 256 + idx0));
        hnv[it] = (lane == 0)
            ? __fmul_rn(__fmul_rn(h[static_cast<size_t>(c) * D + d], rc),
                        __fadd_rn(1.0f, w[static_cast<size_t>(c) * D + d]))
            : 0.0f;
    }
    if (warp < 2) {
        const float4 tv = reinterpret_cast<const float4*>(t)[warp * 32 + lane];
        float v[4] = {siluf_(tv.x * inv_hc), siluf_(tv.y * inv_hc), siluf_(tv.z * inv_hc), siluf_(tv.w * inv_hc)};
        dk::fwht128_warp(v, lane);
#pragma unroll
        for (int i = 0; i < 4; ++i) trot[hc_lds_swiz(warp * 128 + lane * 4 + i)] = v[i];
    }
    Q4_HC_LDS_BARRIER();
#pragma unroll
    for (int it = 0; it < IT; ++it) {
        const uint32_t ww[2] = {wq[it].x, wq[it].y};
        float s = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j)
            s += static_cast<float>(static_cast<int8_t>((ww[j >> 2] >> (8 * (j & 3))) & 0xFFu)) * trot[hc_lds_swiz(idx0 + j)];
        float acc = eff[it] * s;
        acc = hc_warp_sum(acc);
        if (lane == 0) part[(it * 2 + pj) * 4 + c] = sigmoidf_(acc) * hnv[it];
    }
    Q4_HC_LDS_BARRIER();
    if (threadIdx.x < DPB) {
        float sum = 0.0f;
        for (int cc = 0; cc < 4; ++cc) sum += part[threadIdx.x * 4 + cc];
        x[blockIdx.x * DPB + threadIdx.x] = sum / static_cast<float>(hc);
    }
}

// ---- Opt-in gfx1101 Wave32 optimizations (STRATA_Q4_HC_WAVE32_FUSE=1, default OFF -> bit-identical Delta-KLD=0 when unset) ----

// Wave32 k_hc_norm_rot for D == 2048: zero-LDS-tile (32B vs 8320B), single-pass float4 loads/stores,
// register-resident FWHT-128, 1 WGP-safe LDS barrier (no 4-way tile bank conflicts, no 2nd read of h).
__global__ void __launch_bounds__(256, 4) k_hc_norm_rot_w32(
    const float* __restrict__ h, const float* __restrict__ w, int hc, int D, float eps,
    float* __restrict__ hn, float* __restrict__ rot) {
    __shared__ float sh[8];
    const size_t base = (static_cast<size_t>(blockIdx.y) * hc + blockIdx.x) * D;
    const size_t wb = static_cast<size_t>(blockIdx.x) * D;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int sl0 = warp, sl1 = warp + 8;
    const float4* h4 = reinterpret_cast<const float4*>(h + base);
    const float4* w4 = reinterpret_cast<const float4*>(w + wb);
    float4* hn4 = reinterpret_cast<float4*>(hn + base);
    float4* rot4 = reinterpret_cast<float4*>(rot + base);

    const float4 h0 = h4[sl0 * 32 + lane];
    const float4 h1 = h4[sl1 * 32 + lane];
    const float4 w0 = w4[sl0 * 32 + lane];
    const float4 w1 = w4[sl1 * 32 + lane];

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
        hn4[sl0 * 32 + lane] = make_float4(v0[0], v0[1], v0[2], v0[3]);
        dk::fwht128_warp(v0, lane);
        rot4[sl0 * 32 + lane] = make_float4(v0[0], v0[1], v0[2], v0[3]);
    }
    {
        float v1[4] = {
            __fmul_rn(__fmul_rn(h1.x, r), __fadd_rn(1.0f, w1.x)),
            __fmul_rn(__fmul_rn(h1.y, r), __fadd_rn(1.0f, w1.y)),
            __fmul_rn(__fmul_rn(h1.z, r), __fadd_rn(1.0f, w1.z)),
            __fmul_rn(__fmul_rn(h1.w, r), __fadd_rn(1.0f, w1.w)),
        };
        hn4[sl1 * 32 + lane] = make_float4(v1[0], v1[1], v1[2], v1[3]);
        dk::fwht128_warp(v1, lane);
        rot4[sl1 * 32 + lane] = make_float4(v1[0], v1[1], v1[2], v1[3]);
    }
}

// Wave32 k_s8_split2 (NT = 1..4): non-temporal streaming loads for packed S8_K weights/scales
// (keeps rot hot in L1/L2) + WGP-safe LDS barrier.
template <int NT>
__global__ void __launch_bounds__(128, 4) k_s8_split2_w32(
    const int8_t* __restrict__ qa, const float* __restrict__ epa, int rows_a,
    const int8_t* __restrict__ qb, const float* __restrict__ epb, int rows_b, int K,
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
        const float eff = q4_hc_ldcg_f32(er + sb * 4 + g);
        const uint2 w = q4_hc_ldcg_u2(reinterpret_cast<const uint2*>(qr + sb * 256 + idx0));
        const uint32_t ww[2] = {w.x, w.y};
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float4* xp = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * K + sb * 256 + idx0);
            const float4 xa = xp[0], xb = xp[1];
            const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
            float s = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) s += static_cast<float>(static_cast<int8_t>((ww[j >> 2] >> (8 * (j & 3))) & 0xFFu)) * xs[j];
            acc[t] += eff * s;
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t)
        acc[t] = hc_warp_sum(acc[t]);
    __shared__ float part[4][NT];
#pragma unroll
    for (int t = 0; t < NT; ++t)
        if (lane == 0) part[warp][t] = acc[t];
    Q4_HC_LDS_BARRIER();
    if (threadIdx.x == 0) {
#pragma unroll
        for (int t = 0; t < NT; ++t)
            (isb ? out_b + static_cast<size_t>(t) * rows_b : out_a + static_cast<size_t>(t) * rows_a)[row] =
                ((part[0][t] + part[1][t]) + part[2][t]) + part[3][t];
    }
}

// Wave32 fused norm + FWHT-128 + down/inject GEMV for N == 1 (gfx1101):
// - Streams hv/nw 1 float4 at a time instead of holding hv[16]+nw[16] (128 VGPRs -> 8 VGPRs, zero spills).
// - Exact 32 KiB LDS (reuses rot[0..3] for partial sum -> 2 blocks/CU = 8 waves/CU in 64 KiB CU LDS).
// - XOR-swizzled LDS eliminates 4-way FWHT write and 8-way GEMV read bank conflicts with 0 extra bytes.
// - Non-temporal streaming loads for packed S8_K weights/scales keep h and norm_w hot in L1/L2.
// - Register-only Wave32 RMS reduction (no __syncwarp, no 64-read LDS round-trip).
__global__ void __launch_bounds__(128, 2) k_hc_nd_w32(
    const int8_t* __restrict__ qa, const float* __restrict__ epa, int rows_a,
    const int8_t* __restrict__ qb, const float* __restrict__ epb,
    const float* __restrict__ h, const float* __restrict__ w, float eps,
    float* __restrict__ out_a, float* __restrict__ out_b, float* __restrict__ rstd_out) {
    constexpr int D = 2048, K = 8192;
    __shared__ __align__(16) float rot[K];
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
        ev[i] = q4_hc_ldcg_f32(er + sb * 4 + g);
        wv[i] = q4_hc_ldcg_u2(reinterpret_cast<const uint2*>(qr + sb * 256 + idx0));
    }

    const float4* hg4 = reinterpret_cast<const float4*>(h + static_cast<size_t>(warp) * D);
    const float4* wg4 = reinterpret_cast<const float4*>(w + static_cast<size_t>(warp) * D);
    float* mine = rot + warp * D;
    float ss = 0.0f;
#pragma unroll 4
    for (int sl = 0; sl < 16; ++sl) {
        const float4 hv = hg4[sl * 32 + lane];
        ss += (hv.x * hv.x + hv.y * hv.y) + (hv.z * hv.z + hv.w * hv.w);
        const int base = sl * 128 + lane * 4;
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
        const float4 nw = wg4[sl * 32 + lane];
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
        const uint32_t ww[2] = {wv[i].x, wv[i].y};
        const int sb_base = sb * 256 + idx0;
        float s = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j)
            s += static_cast<float>(static_cast<int8_t>((ww[j >> 2] >> (8 * (j & 3))) & 0xFFu)) *
                 rot[hc_lds_swiz(sb_base + j)];
        acc += ev[i] * s;
    }
    acc = hc_warp_sum(acc);
    Q4_HC_LDS_BARRIER();
    if (lane == 0) rot[warp] = acc;
    Q4_HC_LDS_BARRIER();
    if (threadIdx.x == 0) (isb ? out_b : out_a)[row] = ((rot[0] + rot[1]) + rot[2]) + rot[3];
}

// Wave32 k_hc_up_mix (3-launch path, DPB=4): non-temporal weight loads, XOR-swizzled trot (zero bank conflicts),
// WGP-safe LDS barriers, and vectorized float4 output store.
template <int DPB>
__global__ void __launch_bounds__(256, 4) k_hc_up_mix_w32(
    const float* __restrict__ t_all, const int8_t* __restrict__ qu, const float* __restrict__ epu,
    const float* __restrict__ hn_all, int hc, int D, float inv_hc, float* __restrict__ x_all) {
    static_assert(DPB == 4, "k_hc_up_mix_w32 requires DPB == 4 for float4 output store");
    constexpr int IT = DPB / 2;
    __shared__ float trot[256];
    __shared__ float part[DPB * 4];
    const int tok = blockIdx.y;
    const float* t = t_all + static_cast<size_t>(tok) * 256;
    const float* hn = hn_all + static_cast<size_t>(tok) * hc * D;
    float* x = x_all + static_cast<size_t>(tok) * D;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int c = warp & 3, pj = warp >> 2;
    const int g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
    uint2 w[IT];
    float eff[IT], hv[IT];
#pragma unroll
    for (int it = 0; it < IT; ++it) {
        const int d = blockIdx.x * DPB + it * 2 + pj;
        const int row = c * D + d;
        eff[it] = q4_hc_ldcg_f32(epu + static_cast<size_t>(row) * 4 + g);
        w[it] = q4_hc_ldcg_u2(reinterpret_cast<const uint2*>(qu + static_cast<size_t>(row) * 256 + idx0));
        hv[it] = (lane == 0) ? hn[static_cast<size_t>(c) * D + d] : 0.0f;
    }
    if (warp < 2) {
        const float4 tv = reinterpret_cast<const float4*>(t)[warp * 32 + lane];
        float v[4] = {siluf_(tv.x * inv_hc), siluf_(tv.y * inv_hc), siluf_(tv.z * inv_hc), siluf_(tv.w * inv_hc)};
        dk::fwht128_warp(v, lane);
        const int base = warp * 128 + lane * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) trot[hc_lds_swiz(base + i)] = v[i];
    }
    Q4_HC_LDS_BARRIER();
#pragma unroll
    for (int it = 0; it < IT; ++it) {
        const uint32_t ww[2] = {w[it].x, w[it].y};
        float s = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j)
            s += static_cast<float>(static_cast<int8_t>((ww[j >> 2] >> (8 * (j & 3))) & 0xFFu)) *
                 trot[hc_lds_swiz(idx0 + j)];
        float acc = eff[it] * s;
        acc = hc_warp_sum(acc);
        if (lane == 0) part[(it * 2 + pj) * 4 + c] = sigmoidf_(acc) * hv[it];
    }
    Q4_HC_LDS_BARRIER();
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
        if (lane == 0) *reinterpret_cast<float4*>(x + blockIdx.x * 4) = make_float4(x0, x1, x2, x3);
    }
}

// Wave32 2-launch companion for k_hc_nd_w32 (DPB=4): non-temporal weight loads, XOR-swizzled trot,
// on-the-fly hn = h * rstd * (1 + w) (only lane 0), WGP-safe LDS barriers, and float4 output store.
template <int DPB>
__global__ void __launch_bounds__(256, 4) k_hc_up_mix_r_w32(
    const float* __restrict__ t, const int8_t* __restrict__ qu, const float* __restrict__ epu,
    const float* __restrict__ h, const float* __restrict__ w, const float* __restrict__ rstd,
    int hc, int D, float inv_hc, float* __restrict__ x) {
    static_assert(DPB == 4, "k_hc_up_mix_r_w32 requires DPB == 4 for float4 output store");
    constexpr int IT = DPB / 2;
    __shared__ float trot[256];
    __shared__ float part[DPB * 4];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int c = warp & 3, pj = warp >> 2;
    const int g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
    uint2 wq[IT];
    float eff[IT], hnv[IT];
    const float rc = (lane == 0) ? rstd[c] : 0.0f;
#pragma unroll
    for (int it = 0; it < IT; ++it) {
        const int d = blockIdx.x * DPB + it * 2 + pj;
        const int row = c * D + d;
        eff[it] = q4_hc_ldcg_f32(epu + static_cast<size_t>(row) * 4 + g);
        wq[it] = q4_hc_ldcg_u2(reinterpret_cast<const uint2*>(qu + static_cast<size_t>(row) * 256 + idx0));
        hnv[it] = (lane == 0)
            ? __fmul_rn(__fmul_rn(h[static_cast<size_t>(c) * D + d], rc),
                        __fadd_rn(1.0f, w[static_cast<size_t>(c) * D + d]))
            : 0.0f;
    }
    if (warp < 2) {
        const float4 tv = reinterpret_cast<const float4*>(t)[warp * 32 + lane];
        float v[4] = {siluf_(tv.x * inv_hc), siluf_(tv.y * inv_hc), siluf_(tv.z * inv_hc), siluf_(tv.w * inv_hc)};
        dk::fwht128_warp(v, lane);
        const int base = warp * 128 + lane * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) trot[hc_lds_swiz(base + i)] = v[i];
    }
    Q4_HC_LDS_BARRIER();
#pragma unroll
    for (int it = 0; it < IT; ++it) {
        const uint32_t ww[2] = {wq[it].x, wq[it].y};
        float s = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j)
            s += static_cast<float>(static_cast<int8_t>((ww[j >> 2] >> (8 * (j & 3))) & 0xFFu)) *
                 trot[hc_lds_swiz(idx0 + j)];
        float acc = eff[it] * s;
        acc = hc_warp_sum(acc);
        if (lane == 0) part[(it * 2 + pj) * 4 + c] = sigmoidf_(acc) * hnv[it];
    }
    Q4_HC_LDS_BARRIER();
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
        if (lane == 0) *reinterpret_cast<float4*>(x + blockIdx.x * 4) = make_float4(x0, x1, x2, x3);
    }
}
#endif

// STRATA_Q4_D_HC (default on, =0 off), one token: norm + rotation + down + inject in ONE kernel (4 warps = the 4 branches).  Every block recomputes the group RMS and the FWHT-128 rotation of the whole 8192-vector in shared
// memory with the very operations of the three-kernel path (the summation order of the 256-thread block of k_hc_norm_rot is emulated; the products h * r * (1 + w) are explicit __fmul_rn / __fadd_rn: the
// compiler would contract them into an FMA and change the last bit, see phaseA-tests/qwen4/decode/hctest.cu), after it has issued every global load up front (weight row, the warp's group of h and of w).
// It writes t (down), raw (inject) and the four group rstd values (rstd_out, read by k_hc_up_mix_r: hn = h * rstd * (1 + w) is formed there, bit-identical to hn).
__global__ void __launch_bounds__(128, 2) k_hc_nd(const int8_t* __restrict__ qa, const float* __restrict__ epa, int rows_a, const int8_t* __restrict__ qb, const float* __restrict__ epb, const float* __restrict__ h,
                                                const float* __restrict__ w, float eps, float* __restrict__ out_a, float* __restrict__ out_b, float* __restrict__ rstd_out) {
    constexpr int D = 2048, K = 8192;
    __shared__ __align__(16) float rot[K];
    __shared__ float part[4];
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
        ev[i] = Q4_HC_NT_F32(er + sb * 4 + g);
        wv[i] = Q4_HC_NT_U2(reinterpret_cast<const uint2*>(qr + sb * 256 + idx0));
    }
    dk::pdl_trigger();   // STRATA_Q4_D_PDL: k_hc_up_mix_r (launched with the programmatic attribute) may start once every block of this grid is here; it waits for our completion before it reads t / rstd
    const float4* hg4 = reinterpret_cast<const float4*>(h + static_cast<size_t>(warp) * D);
    const float4* wg4 = reinterpret_cast<const float4*>(w + static_cast<size_t>(warp) * D);
    float4 hv[16], nw[16];
#pragma unroll
    for (int sl = 0; sl < 16; ++sl) { hv[sl] = hg4[sl * 32 + lane]; nw[sl] = wg4[sl * 32 + lane]; }
    float* mine = rot + warp * D;
#pragma unroll
    for (int sl = 0; sl < 16; ++sl) *reinterpret_cast<float4*>(mine + sl * 128 + lane * 4) = hv[sl];
    __syncwarp();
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
#pragma unroll
    for (int sl = 0; sl < 16; ++sl) {
        float v[4] = {__fmul_rn(__fmul_rn(hv[sl].x, r), __fadd_rn(1.0f, nw[sl].x)), __fmul_rn(__fmul_rn(hv[sl].y, r), __fadd_rn(1.0f, nw[sl].y)), __fmul_rn(__fmul_rn(hv[sl].z, r), __fadd_rn(1.0f, nw[sl].z)), __fmul_rn(__fmul_rn(hv[sl].w, r), __fadd_rn(1.0f, nw[sl].w))};   // explicit: no contraction
        dk::fwht128_warp(v, lane);
        *reinterpret_cast<float4*>(mine + sl * 128 + lane * 4) = make_float4(v[0], v[1], v[2], v[3]);
    }
    Q4_HC_LDS_BARRIER();
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int sb = warp + 4 * i;
        const uint32_t ww[2] = {wv[i].x, wv[i].y};
        float s = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) s += static_cast<float>(static_cast<int8_t>((ww[j >> 2] >> (8 * (j & 3))) & 0xFFu)) * rot[sb * 256 + idx0 + j];
        acc += ev[i] * s;
    }
    acc = hc_warp_sum(acc);
    if (lane == 0) part[warp] = acc;
    Q4_HC_LDS_BARRIER();
    if (threadIdx.x == 0) (isb ? out_b : out_a)[row] = ((part[0] + part[1]) + part[2]) + part[3];
}

// k_hc_up_mix reading hn as h * rstd * (1 + w) (the same float operations that formed hn), for k_hc_nd
__global__ void __launch_bounds__(256, 4) k_hc_up_mix_r(const float* __restrict__ t_all, const int8_t* __restrict__ qu, const float* __restrict__ epu, const float* __restrict__ h, const float* __restrict__ w,
                                                     const float* __restrict__ rstd, int hc, int D, float inv_hc, float* __restrict__ x_all) {
    __shared__ float trot[256];
    __shared__ float part[8];
    const float* t = t_all;
    float* x = x_all;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int dloc = warp >> 2, c = warp & 3;
    const int d = blockIdx.x * 2 + dloc;
    const int row = c * D + d;
    const int g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
    const float eff = Q4_HC_NT_F32(epu + static_cast<size_t>(row) * 4 + g);   // the weight loads first
    const uint2 wq = Q4_HC_NT_U2(reinterpret_cast<const uint2*>(qu + static_cast<size_t>(row) * 256 + idx0));
    dk::pdl_wait();   // t and rstd come from k_hc_nd (the weight loads above do not depend on it)
    float hnv = 0.0f;
    if (lane == 0) hnv = __fmul_rn(__fmul_rn(h[static_cast<size_t>(c) * D + d], rstd[c]), __fadd_rn(1.0f, w[static_cast<size_t>(c) * D + d]));
    if (warp < 2) {   // silu(t / hc) then FWHT-128 of each half
        const float4 tv = reinterpret_cast<const float4*>(t)[warp * 32 + lane];
        float v[4] = {siluf_(tv.x * inv_hc), siluf_(tv.y * inv_hc), siluf_(tv.z * inv_hc), siluf_(tv.w * inv_hc)};
        dk::fwht128_warp(v, lane);
        const int base = warp * 128 + lane * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) trot[hc_lds_swiz(base + i)] = v[i];
    }
    Q4_HC_LDS_BARRIER();
    const uint32_t ww[2] = {wq.x, wq.y};
    float s = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) s += static_cast<float>(static_cast<int8_t>((ww[j >> 2] >> (8 * (j & 3))) & 0xFFu)) * trot[hc_lds_swiz(idx0 + j)];
    float acc = eff * s;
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
        const uint32_t lo16 = *reinterpret_cast<const uint16_t*>(a);
        const uint32_t mid32 = *reinterpret_cast<const uint32_t*>(a + 2);
        const uint32_t hi16 = *reinterpret_cast<const uint16_t*>(a + 6);
        ww[0] = lo16 | (mid32 << 16);
        ww[1] = (mid32 >> 16) | (hi16 << 16);
    } else {
        const uint32_t* wp = reinterpret_cast<const uint32_t*>(a);
        ww[0] = wp[0];
        ww[1] = wp[1];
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
        const float4* xp = reinterpret_cast<const float4*>(x + sb * 256 + idx0);
        const float4 xa = xp[0], xb = xp[1];
        const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
        float s = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) s += static_cast<float>(static_cast<int8_t>((ww[j >> 2] >> (8 * (j & 3))) & 0xFFu)) * xs[j];
        acc += eff * s;
    }
    acc = hc_warp_sum(acc);
    __shared__ float part[4];
    if (lane == 0) part[warp] = acc;
    Q4_HC_LDS_BARRIER();
    if (threadIdx.x == 0) (isb ? out_b : out_a)[row] = ((part[0] + part[1]) + part[2]) + part[3];
}

__global__ void __launch_bounds__(256, 4) k_hc_up_mix_f(const float* __restrict__ t, const uint8_t* __restrict__ wu, const float* __restrict__ hn, int hc, int D, float inv_hc, float* __restrict__ x) {
    __shared__ float trot[256];
    __shared__ float part[8];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (warp < 2) {
        const float4 tv = reinterpret_cast<const float4*>(t)[warp * 32 + lane];
        float v[4] = {siluf_(tv.x * inv_hc), siluf_(tv.y * inv_hc), siluf_(tv.z * inv_hc), siluf_(tv.w * inv_hc)};
        dk::fwht128_warp(v, lane);
        const int base = warp * 128 + lane * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) trot[hc_lds_swiz(base + i)] = v[i];
    }
    Q4_HC_LDS_BARRIER();
    const int dloc = warp >> 2, c = warp & 3;
    const int d = blockIdx.x * 2 + dloc;
    const int row = c * D + d;
    const int g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
    uint32_t ww[2];
    float eff;
    ld_s8f(wu + static_cast<size_t>(row) * 262, g, idx0, ww, eff);
    float s = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) s += static_cast<float>(static_cast<int8_t>((ww[j >> 2] >> (8 * (j & 3))) & 0xFFu)) * trot[hc_lds_swiz(idx0 + j)];
    float acc = eff * s;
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
            eff[r] = Q4_HC_NT_F32(ep + static_cast<size_t>(row0 + r) * (K >> 6) + sb * 4 + g);
            w[r] = Q4_HC_NT_U2(reinterpret_cast<const uint2*>(q + static_cast<size_t>(row0 + r) * K + sb * 256 + idx0));
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float4* xp = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * K + sb * 256 + idx0);
            const float4 xa = xp[0], xb = xp[1];
            const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
            for (int r = 0; r < RB; ++r) {
                const uint32_t ww[2] = {w[r].x, w[r].y};
                float s = 0.0f;
#pragma unroll
                for (int j = 0; j < 8; ++j) s += static_cast<float>(static_cast<int8_t>((ww[j >> 2] >> (8 * (j & 3))) & 0xFFu)) * xs[j];
                acc[r][t] += eff[r] * s;
            }
        }
    }
#pragma unroll
    for (int r = 0; r < RB; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t)
            acc[r][t] = hc_warp_sum(acc[r][t]);
    __shared__ float part[4][RB][NT];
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
    __shared__ float trot[NT][256];
    __shared__ float part[NT][8];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (warp < 2) {   // silu(t / hc) then FWHT-128 of each half, per token
#pragma unroll
        for (int tk = 0; tk < NT; ++tk) {
            const float* t = t_all + static_cast<size_t>(tk) * 256;
            const float4 tv = reinterpret_cast<const float4*>(t)[warp * 32 + lane];
            float v[4] = {siluf_(tv.x * inv_hc), siluf_(tv.y * inv_hc), siluf_(tv.z * inv_hc), siluf_(tv.w * inv_hc)};
            dk::fwht128_warp(v, lane);
            const int base = warp * 128 + lane * 4;
#pragma unroll
            for (int i = 0; i < 4; ++i) trot[tk][hc_lds_swiz(base + i)] = v[i];
        }
    }
    Q4_HC_LDS_BARRIER();
    const int dloc = warp >> 2, c = warp & 3;
    const int d = blockIdx.x * 2 + dloc;
    const int row = c * D + d;
    const int g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
    const float eff = Q4_HC_NT_F32(epu + static_cast<size_t>(row) * 4 + g);
    const uint2 w = Q4_HC_NT_U2(reinterpret_cast<const uint2*>(qu + static_cast<size_t>(row) * 256 + idx0));
    const uint32_t ww[2] = {w.x, w.y};
#pragma unroll
    for (int tk = 0; tk < NT; ++tk) {
        float s = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) s += static_cast<float>(static_cast<int8_t>((ww[j >> 2] >> (8 * (j & 3))) & 0xFFu)) * trot[tk][hc_lds_swiz(idx0 + j)];
        float acc = eff * s;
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
