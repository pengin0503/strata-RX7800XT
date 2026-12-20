// src/prefill/gdn_rec_parity_kernels.cuh - device kernels and per-device capability cache for gdn_rec_parity.cu.
// Included inside the anonymous namespace of gdn_rec_parity.cu.
// Supports AMD RX 7800 XT (gfx1101, Wave32, 60 CUs, ROCm 10.2 / HIP) and NVIDIA CUDA (sm_86 / sm_80+).
#pragma once

constexpr int S = 128, HK = 16, HV = 48, C = 10240;   // head size, key heads, value heads, q|k|v width
constexpr int RG = 4, RPG = S / RG;
constexpr int CB = 32, NCB = S / CB;

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
void ck(hipError_t e, const char* what) {
    if (e != hipSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, hipGetErrorString(e));
        std::exit(2);
    }
}
#else
void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}
#endif

struct GdnDevCaps {
    bool valid = false;
    int major = 0;
    int minor = 0;
    int sms = 0;
    int optin_smem = 0;
    int smem_per_sm = 0;
    int reserved_smem = 0;
    char name[256] = {};
};

inline const GdnDevCaps& gdn_dev_caps(int dev) {
    static constexpr int kMaxDev = 64;
    static std::atomic<int> state[kMaxDev]{};  // 0=uninit, 1=initing, 2=ready
    static GdnDevCaps caps[kMaxDev]{};
    static const GdnDevCaps empty{};
    if (dev < 0 || dev >= kMaxDev) return empty;
    if (state[dev].load(std::memory_order_acquire) == 2) return caps[dev];
    int expected = 0;
    if (state[dev].compare_exchange_strong(expected, 1, std::memory_order_acq_rel)) {
        GdnDevCaps c{};
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, dev) == hipSuccess) {
            c.valid = true;
            c.major = prop.major;
            c.minor = prop.minor;
            c.sms = prop.multiProcessorCount;
            std::snprintf(c.name, sizeof(c.name), "%s", prop.name);
            c.optin_smem = (int) prop.sharedMemPerBlock;
            c.smem_per_sm = (int) prop.maxSharedMemoryPerMultiProcessor;
            c.reserved_smem = 0;
        } else {
            (void) hipGetLastError();
        }
#else
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
            c.valid = true;
            c.major = prop.major;
            c.minor = prop.minor;
            c.sms = prop.multiProcessorCount;
            std::snprintf(c.name, sizeof(c.name), "%s", prop.name);
            int optin = 0, smem_sm = 0, reserved = 0;
            if (cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess)
                c.optin_smem = optin;
            else
                (void) cudaGetLastError();
            if (cudaDeviceGetAttribute(&smem_sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev) == cudaSuccess)
                c.smem_per_sm = smem_sm;
            else
                (void) cudaGetLastError();
            if (cudaDeviceGetAttribute(&reserved, cudaDevAttrReservedSharedMemoryPerBlock, dev) == cudaSuccess)
                c.reserved_smem = reserved;
            else
                (void) cudaGetLastError();
        } else {
            (void) cudaGetLastError();
        }
#endif
        caps[dev] = c;
        state[dev].store(2, std::memory_order_release);
        return caps[dev];
    }
    while (state[dev].load(std::memory_order_acquire) != 2) {}
    return caps[dev];
}

// RDNA3 Wave32 (gfx1101) DPP/permlanex16 warp primitives on HIP, standard warp shuffle/sync on CUDA.
__device__ __forceinline__ float warp_sum(float v) {
    return ::strata::core::wave32_reduce_sum_f32(v);
}

__device__ __forceinline__ unsigned long long warp_sum_u64(unsigned long long v) {
#if STRATA_HIP_DEVICE_WAVE32
    uint32_t lo = (uint32_t) (v & 0xffffffffull);
    uint32_t hi = (uint32_t) (v >> 32);
    auto pair_add = [](uint32_t a_lo, uint32_t a_hi, uint32_t b_lo, uint32_t b_hi, uint32_t& o_lo, uint32_t& o_hi) {
        const unsigned long long s = ((unsigned long long) a_hi << 32 | a_lo) + ((unsigned long long) b_hi << 32 | b_lo);
        o_lo = (uint32_t) (s & 0xffffffffull);
        o_hi = (uint32_t) (s >> 32);
    };
    {
        const uint32_t plo = (uint32_t) __builtin_amdgcn_permlanex16((int) lo, (int) lo, 0x76543210u, 0xfedcba98u, false, false);
        const uint32_t phi = (uint32_t) __builtin_amdgcn_permlanex16((int) hi, (int) hi, 0x76543210u, 0xfedcba98u, false, false);
        pair_add(lo, hi, plo, phi, lo, hi);
    }
#if STRATA_HIP_DEVICE_GFX11 || STRATA_HIP_DEVICE_GFX12
    // Zero-fill DPP (old=0, bound_ctrl=true) so inactive lanes contribute 0 (never doubling v).
    pair_add(lo, hi, (uint32_t) __builtin_amdgcn_update_dpp(0, (int) lo, 0x168, 0xF, 0xF, true),
             (uint32_t) __builtin_amdgcn_update_dpp(0, (int) hi, 0x168, 0xF, 0xF, true), lo, hi);
    pair_add(lo, hi, (uint32_t) __builtin_amdgcn_update_dpp(0, (int) lo, 0x164, 0xF, 0xF, true),
             (uint32_t) __builtin_amdgcn_update_dpp(0, (int) hi, 0x164, 0xF, 0xF, true), lo, hi);
    pair_add(lo, hi, (uint32_t) __builtin_amdgcn_update_dpp(0, (int) lo, 0x162, 0xF, 0xF, true),
             (uint32_t) __builtin_amdgcn_update_dpp(0, (int) hi, 0x162, 0xF, 0xF, true), lo, hi);
    pair_add(lo, hi, (uint32_t) __builtin_amdgcn_update_dpp(0, (int) lo, 0x161, 0xF, 0xF, true),
             (uint32_t) __builtin_amdgcn_update_dpp(0, (int) hi, 0x161, 0xF, 0xF, true), lo, hi);
#else
    pair_add(lo, hi, ::strata::core::wave32_shfl_xor_u32<8>(lo), ::strata::core::wave32_shfl_xor_u32<8>(hi), lo, hi);
    pair_add(lo, hi, ::strata::core::wave32_shfl_xor_u32<4>(lo), ::strata::core::wave32_shfl_xor_u32<4>(hi), lo, hi);
    pair_add(lo, hi, ::strata::core::wave32_shfl_xor_u32<2>(lo), ::strata::core::wave32_shfl_xor_u32<2>(hi), lo, hi);
    pair_add(lo, hi, ::strata::core::wave32_shfl_xor_u32<1>(lo), ::strata::core::wave32_shfl_xor_u32<1>(hi), lo, hi);
#endif
    return ((unsigned long long) hi << 32) | lo;
#elif defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, 32);
    return v;
#else
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
#endif
}

__device__ __forceinline__ float warp_incl_scan_f32(float v, int lane) {
#if STRATA_HIP_DEVICE_WAVE32
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x111, 0xF, 0xF, true));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x112, 0xF, 0xF, true));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x114, 0xF, 0xF, true));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x118, 0xF, 0xF, true));
    const int x = __float_as_int(v);
    const float carry = __int_as_float(__builtin_amdgcn_permlanex16(x, x, 0xffffffffu, 0xffffffffu, false, false));
    if (lane >= 16) v += carry;
    return v;
#elif defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const float u = __shfl_up(v, o, 32);
        if (lane >= o) v += u;
    }
    return v;
#else
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const float u = __shfl_up_sync(0xffffffffu, v, o);
        if (lane >= o) v += u;
    }
    return v;
#endif
}

__device__ __forceinline__ float warp_bcast_f32(float v, int src_lane) {
#if STRATA_HIP_DEVICE_WAVE32
    return __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), src_lane));
#elif defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    return __shfl(v, src_lane, 32);
#else
    return __shfl_sync(0xffffffffu, v, src_lane);
#endif
}

__device__ __forceinline__ void wave_sync() {
    ::strata::core::hip_lds_wait();
}

__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ uint16_t hf(float f) { return __half_as_ushort(__float2half_rn(f)); }

// ------------------------------------------------------------------ the engine's kernels (src/prefill/kernels.cu)
__global__ void __launch_bounds__(CB * RG, 2) gdn_rec_cols_pipe_kernel(float* __restrict__ state, const float* __restrict__ h,
                                                                      const float* __restrict__ gate,
                                                                      const float* __restrict__ beta,
                                                                      float* __restrict__ oc_out, int64_t T) {
    constexpr int NT = CB * RG, LPT = S / NT;
    __shared__ __align__(16) float sk[S];
    __shared__ __align__(16) float sq[S];
    __shared__ __align__(16) float red_kv[RG][CB];
    __shared__ __align__(16) float red_o[RG][CB];
    static_assert((NCB & (NCB - 1)) == 0 && (HK & (HK - 1)) == 0, "NCB and HK must be powers of two");
    const int head = blockIdx.x >> 2, cb = blockIdx.x & (NCB - 1);
    const int c = threadIdx.x, rg = threadIdx.y, tid = rg * CB + c, col = cb * CB + c;
    const int qh = head & (HK - 1);
    const float out_scale = rsqrtf((float) S);
    float s[RPG];
    float* base = state + ((size_t) (rg * RPG) * HV + head) * S + col;
    const size_t rs = (size_t) HV * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * rs];
    float nq[LPT], nk[LPT], nv = 0.0f, ng = 0.0f, nb = 0.0f;
    auto fetch = [&](int64_t t) {
        const float* ht = h + t * C;
#pragma unroll
        for (int u = 0; u < LPT; ++u) { nq[u] = ht[qh * S + tid + u * NT]; nk[u] = ht[HK * S + qh * S + tid + u * NT]; }
        nv = ht[2 * HK * S + head * S + col];
        ng = gate[t * HV + head];
        nb = beta[t * HV + head];
    };
    if (T > 0) fetch(0);
    for (int64_t t = 0; t < T; ++t) {
        float cq[LPT], ck[LPT];
#pragma unroll
        for (int u = 0; u < LPT; ++u) { cq[u] = nq[u]; ck[u] = nk[u]; }
        const float cv = nv, cg = ng, cbt = nb;
        STRATA_HIP_LDS_BARRIER();
#pragma unroll
        for (int u = 0; u < LPT; ++u) { sq[tid + u * NT] = cq[u]; sk[tid + u * NT] = ck[u]; }
        STRATA_HIP_LDS_BARRIER();
        if (t + 1 < T) fetch(t + 1);
        const float g = __expf(cg);
        float kv = 0.0f;
#pragma unroll
        for (int r4 = 0; r4 < RPG; r4 += 4) {
            const float4 k4 = *reinterpret_cast<const float4*>(&sk[rg * RPG + r4]);
            kv = fmaf(s[r4 + 0], k4.x, kv);
            kv = fmaf(s[r4 + 1], k4.y, kv);
            kv = fmaf(s[r4 + 2], k4.z, kv);
            kv = fmaf(s[r4 + 3], k4.w, kv);
        }
        red_kv[rg][c] = kv;
        STRATA_HIP_LDS_BARRIER();
        const float kv_col = red_kv[0][c] + red_kv[1][c] + red_kv[2][c] + red_kv[3][c];
        const float delta = (cv - g * kv_col) * cbt;
        float o = 0.0f;
#pragma unroll
        for (int r4 = 0; r4 < RPG; r4 += 4) {
            const float4 k4 = *reinterpret_cast<const float4*>(&sk[rg * RPG + r4]);
            const float4 q4 = *reinterpret_cast<const float4*>(&sq[rg * RPG + r4]);
            s[r4 + 0] = fmaf(g, s[r4 + 0], k4.x * delta); o = fmaf(s[r4 + 0], q4.x, o);
            s[r4 + 1] = fmaf(g, s[r4 + 1], k4.y * delta); o = fmaf(s[r4 + 1], q4.y, o);
            s[r4 + 2] = fmaf(g, s[r4 + 2], k4.z * delta); o = fmaf(s[r4 + 2], q4.z, o);
            s[r4 + 3] = fmaf(g, s[r4 + 3], k4.w * delta); o = fmaf(s[r4 + 3], q4.w, o);
        }
        red_o[rg][c] = o;
        STRATA_HIP_LDS_BARRIER();
        if (rg == 0) oc_out[t * HV * S + head * S + col] = (red_o[0][c] + red_o[1][c] + red_o[2][c] + red_o[3][c]) * out_scale;
    }
#pragma unroll
    for (int r = 0; r < RPG; ++r) base[r * rs] = s[r];
}

// Direct coalesced LDS staging for RDNA3/HIP; cp.async + L2 prefetch on CUDA sm_80+ (including sm_86).
#if !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800)
#define STRATA_GDN_CP_ASYNC 1
#else
#define STRATA_GDN_CP_ASYNC 0
#endif
__device__ __forceinline__ void gdn_cp4(float* smem, const float* gmem) {
#if STRATA_GDN_CP_ASYNC
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"((unsigned) __cvta_generic_to_shared(smem)), "l"(gmem));
#else
    *smem = *gmem;
#endif
}
__device__ __forceinline__ void gdn_cp16(float* smem, const float* gmem) {
#if STRATA_GDN_CP_ASYNC
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((unsigned) __cvta_generic_to_shared(smem)), "l"(gmem));
#else
    *reinterpret_cast<float4*>(smem) = *reinterpret_cast<const float4*>(gmem);
#endif
}
__device__ __forceinline__ void gdn_cp_commit() {
#if STRATA_GDN_CP_ASYNC
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}
__device__ __forceinline__ void gdn_cp_wait_prev() {
#if STRATA_GDN_CP_ASYNC
    asm volatile("cp.async.wait_group 1;\n" ::);
#endif
}
__device__ __forceinline__ void gdn_cp_wait_all() {
#if STRATA_GDN_CP_ASYNC
    asm volatile("cp.async.wait_all;\n" ::);
#endif
}
__device__ __forceinline__ void gdn_pf_l2(const float* p) {
#if !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    asm volatile("prefetch.global.L2 [%0];" ::"l"(p));
#else
    (void) p;
#endif
}

constexpr int GDN_TB = 8, VPK = HV / HK;
__global__ void __launch_bounds__(CB * RG, 2) gdn_rec_kh_kernel(float* __restrict__ state, const float* __restrict__ h,
                                                               const float* __restrict__ gate,
                                                               const float* __restrict__ beta,
                                                               float* __restrict__ oc_out, int64_t T) {
    constexpr int TB = GDN_TB, NT = CB * RG, QKP = S / 4, VP = CB / 4;
    __shared__ __align__(16) float sq[2][TB][S];
    __shared__ __align__(16) float sk[2][TB][S];
    __shared__ __align__(16) float sv[2][TB][VPK][CB];
    __shared__ __align__(16) float sg[2][TB][VPK];
    __shared__ __align__(16) float sb[2][TB][VPK];
    __shared__ __align__(16) float rkv[VPK][RG][CB];
    __shared__ __align__(16) float ro[VPK][RG][CB];
    const int qh = blockIdx.x >> 2, cb = blockIdx.x & (NCB - 1);
    const int c = threadIdx.x, rg = threadIdx.y, tid = rg * CB + c, col = cb * CB + c;
    float s[VPK][RPG];
    const size_t rs = (size_t) HV * S;
    const float out_scale = rsqrtf((float) S);
#pragma unroll
    for (int j = 0; j < VPK; ++j) {
        const float* base = state + ((size_t) (rg * RPG) * HV + qh + j * HK) * S + col;
#pragma unroll
        for (int r = 0; r < RPG; ++r) s[j][r] = base[r * rs];
    }
    const int64_t nblk = (T + TB - 1) / TB;
    auto stage = [&](int64_t k) {
        const int bb = (int) (k & 1);
        const int64_t t0 = k * TB;
        for (int p = tid; p < TB * 2 * QKP; p += NT) {
            const int i = p >> 6, w = p & 63, isk = w >> 5, jj = (w & 31) << 2;
            if (t0 + i < T)
                gdn_cp16(isk ? &sk[bb][i][jj] : &sq[bb][i][jj], h + (t0 + i) * C + (isk ? HK * S : 0) + qh * S + jj);
        }
        for (int p = tid; p < TB * VPK * VP; p += NT) {
            const int i = p / (VPK * VP), w = p - i * (VPK * VP), j = w >> 3, jj = (w & 7) << 2;
            if (t0 + i < T)
                gdn_cp16(&sv[bb][i][j][jj], h + (t0 + i) * C + 2 * HK * S + (qh + j * HK) * S + cb * CB + jj);
        }
        for (int p = tid; p < 2 * TB * VPK; p += NT) {
            const int isb = p / (TB * VPK), w = p % (TB * VPK), i = w / VPK, j = w % VPK;
            if (t0 + i < T)
                gdn_cp4(isb ? &sb[bb][i][j] : &sg[bb][i][j], (isb ? beta : gate) + (t0 + i) * HV + qh + j * HK);
        }
    };
    if (nblk > 0) stage(0);
    gdn_cp_commit();
    for (int64_t k = 0; k < nblk; ++k) {
        if (k + 1 < nblk) stage(k + 1);
        gdn_cp_commit();
        gdn_cp_wait_prev();
        STRATA_HIP_LDS_BARRIER();
        const int bb = (int) (k & 1);
        const int n = (int) ((T - k * TB) < TB ? (T - k * TB) : TB);
        for (int i = 0; i < n; ++i) {
            const int64_t t = k * TB + i;
            float kc[RPG];
#pragma unroll
            for (int r4 = 0; r4 < RPG; r4 += 4) {
                const float4 k4 = *reinterpret_cast<const float4*>(&sk[bb][i][rg * RPG + r4]);
                kc[r4 + 0] = k4.x; kc[r4 + 1] = k4.y; kc[r4 + 2] = k4.z; kc[r4 + 3] = k4.w;
            }
            float g[VPK], kv[VPK], delta[VPK], o[VPK];
#pragma unroll
            for (int j = 0; j < VPK; ++j) { g[j] = __expf(sg[bb][i][j]); kv[j] = 0.0f; o[j] = 0.0f; }
#pragma unroll
            for (int r = 0; r < RPG; ++r)
#pragma unroll
                for (int j = 0; j < VPK; ++j) kv[j] = fmaf(s[j][r], kc[r], kv[j]);
#pragma unroll
            for (int j = 0; j < VPK; ++j) rkv[j][rg][c] = kv[j];
            STRATA_HIP_LDS_BARRIER();
#pragma unroll
            for (int j = 0; j < VPK; ++j) {
                const float kv_col = rkv[j][0][c] + rkv[j][1][c] + rkv[j][2][c] + rkv[j][3][c];
                delta[j] = (sv[bb][i][j][c] - g[j] * kv_col) * sb[bb][i][j];
            }
#pragma unroll
            for (int r4 = 0; r4 < RPG; r4 += 4) {
                const float4 q4 = *reinterpret_cast<const float4*>(&sq[bb][i][rg * RPG + r4]);
                const float qr4[4] = {q4.x, q4.y, q4.z, q4.w};
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const int r = r4 + u;
#pragma unroll
                    for (int j = 0; j < VPK; ++j) {
                        s[j][r] = fmaf(g[j], s[j][r], kc[r] * delta[j]);
                        o[j] = fmaf(s[j][r], qr4[u], o[j]);
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < VPK; ++j) ro[j][rg][c] = o[j];
            STRATA_HIP_LDS_BARRIER();
            if (rg < VPK)
                oc_out[t * HV * S + (qh + rg * HK) * S + col] =
                    (ro[rg][0][c] + ro[rg][1][c] + ro[rg][2][c] + ro[rg][3][c]) * out_scale;
        }
    }
#pragma unroll
    for (int j = 0; j < VPK; ++j) {
        float* base = state + ((size_t) (rg * RPG) * HV + qh + j * HK) * S + col;
#pragma unroll
        for (int r = 0; r < RPG; ++r) base[r * rs] = s[j][r];
    }
}

constexpr int GCH = 32;
constexpr int GSB = 2048;
constexpr int GDV = 16;
constexpr int GKP = S + 4;
constexpr int GTP = GCH + 1;
static_assert(GCH == 32, "gdn_chunk_prep_kernel: a lane per token of the chunk");
constexpr size_t kChunkPrepSmem = sizeof(float) * (2 * GCH * (S + 1) + 2 * GCH * GTP);
static_assert(VPK * GCH * GTP <= 2 * GCH * (S + 1), "gdn_chunk_prep_kernel: A fits where k and q were");
constexpr size_t kChunkScanSmem = sizeof(float) * (3 * GCH * GKP + VPK * (S * GDV + 3 * GCH * GDV));

__global__ void __launch_bounds__(256, 2) gdn_chunk_prep_kernel(const float* __restrict__ h, const float* __restrict__ gate,
                                                             const float* __restrict__ beta, float* __restrict__ tm,
                                                             float* __restrict__ pm, float* __restrict__ gm, int64_t t0,
                                                             int64_t T) {
    extern __shared__ __align__(16) float gsm[];
    float* sk = gsm;
    float* sq = sk + GCH * (S + 1);
    float* skk = sq + GCH * (S + 1);
    float* sqk = skk + GCH * GTP;
    float* sa = gsm;
    const int qh = blockIdx.y, ch = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int64_t tb = t0 + (int64_t) ch * GCH;
    const int n = (int) min((int64_t) GCH, T - tb);
    {
        constexpr int NP = GCH * S / 4 / 256;
        float4 kv[NP], qv[NP];
#pragma unroll
        for (int m = 0; m < NP; ++m) {
            const int p = tid + 256 * m, t = p >> 5, r = (p & 31) << 2;
            kv[m] = t < n ? *reinterpret_cast<const float4*>(h + (tb + t) * C + HK * S + qh * S + r) : make_float4(0.f, 0.f, 0.f, 0.f);
            qv[m] = t < n ? *reinterpret_cast<const float4*>(h + (tb + t) * C + qh * S + r) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
#pragma unroll
        for (int m = 0; m < NP; ++m) {
            const int p = tid + 256 * m, t = p >> 5, r = (p & 31) << 2;
            float* dk = sk + t * (S + 1) + r;
            float* dq = sq + t * (S + 1) + r;
            dk[0] = kv[m].x; dk[1] = kv[m].y; dk[2] = kv[m].z; dk[3] = kv[m].w;
            dq[0] = qv[m].x; dq[1] = qv[m].y; dq[2] = qv[m].z; dq[3] = qv[m].w;
        }
    }
    STRATA_HIP_LDS_BARRIER();
    {
        constexpr int RW = GCH / 8;
        float kk[RW] = {}, qk[RW] = {};
        for (int r = 0; r < S; ++r) {
            const float ki = sk[lane * (S + 1) + r];
#pragma unroll
            for (int m = 0; m < RW; ++m) {
                kk[m] = fmaf(sk[(warp + 8 * m) * (S + 1) + r], ki, kk[m]);
                qk[m] = fmaf(sq[(warp + 8 * m) * (S + 1) + r], ki, qk[m]);
            }
        }
#pragma unroll
        for (int m = 0; m < RW; ++m) {
            const int t = warp + 8 * m;
            skk[t * GTP + lane] = lane <= t ? kk[m] : 0.0f;
            sqk[t * GTP + lane] = lane <= t ? qk[m] : 0.0f;
        }
    }
    STRATA_HIP_LDS_BARRIER();
    if (warp >= VPK) return;
    const int vh = qh + warp * HK, i = lane;
    float* a = sa + warp * GCH * GTP;
    const float b = i < n ? beta[(tb + i) * HV + vh] : 0.0f;
    float gam = i < n ? gate[(tb + i) * HV + vh] : 0.0f;
    gam = warp_incl_scan_f32(gam, lane);
    for (int t = 0; t < GCH; ++t) {
        const float gt = warp_bcast_f32(gam, t), bt = warp_bcast_f32(b, t);
        a[t * GTP + i] = i < t ? bt * __expf(gt - gam) * skk[t * GTP + i] : (i == t ? 1.0f : 0.0f);
    }
    wave_sync();
    // Keep lane i's column T[.][i] in registers: bit-exact to LDS in-place substitution with zero per-row barriers.
    float tv[GCH];
    tv[0] = i == 0 ? 1.0f : 0.0f;
    for (int t = 1; t < GCH; ++t) {
        float v = 0.0f;
#pragma unroll 8
        for (int k = 0; k < t; ++k) v = fmaf(-a[t * GTP + k], tv[k], v);
        tv[t] = i < t ? v : (i == t ? 1.0f : 0.0f);
    }
    float* T_ = tm + ((int64_t) ch * HV + vh) * GCH * GCH;
    float* P_ = pm + ((int64_t) ch * HV + vh) * GCH * GCH;
    for (int t = 0; t < GCH; ++t) {
        const float gt = warp_bcast_f32(gam, t);
        T_[t * GCH + i] = tv[t];
        P_[t * GCH + i] = i <= t ? __expf(gt - gam) * sqk[t * GTP + i] : 0.0f;
    }
    gm[((int64_t) ch * HV + vh) * GCH + i] = gam;
}

__global__ void __launch_bounds__(128 * VPK, 1) gdn_chunk_scan_kernel(float* __restrict__ state, const float* __restrict__ h,
                                                                   const float* __restrict__ beta, const float* __restrict__ tm,
                                                                   const float* __restrict__ pm, const float* __restrict__ gm,
                                                                   float* __restrict__ oc_out, int64_t t0, int nch, int64_t T) {
    extern __shared__ __align__(16) float gsm[];
    constexpr int NT = 128 * VPK, HEAD = S * GDV + 3 * GCH * GDV;
    float* kbuf = gsm;
    float* sq = kbuf + 2 * GCH * GKP;
    const int qh = blockIdx.x, c0 = blockIdx.y * GDV, j = threadIdx.x >> 7, tid = threadIdx.x & 127;
    const int vh = qh + j * HK;
    float* ss = sq + GCH * GKP + j * HEAD;
    float* sy = ss + S * GDV;
    float* sd = sy + GCH * GDV;
    float* sdd = sd + GCH * GDV;
    const int rq = tid >> 2, vq = tid & 3;
    const int tt = tid >> 2, vv = 4 * vq;
    const size_t rs = (size_t) HV * S;
    auto stage_kq = [&](int64_t c_t0, int n, float* dst, bool isq) {
        for (int p = threadIdx.x; p < GCH * (S / 4); p += NT) {
            const int t = p >> 5, r = (p & 31) << 2;
            if (t < n) gdn_cp16(dst + t * GKP + r, h + (c_t0 + t) * C + (isq ? 0 : HK * S) + qh * S + r);
            else *reinterpret_cast<float4*>(dst + t * GKP + r) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    };
    auto load_vgb = [&](int ch, int64_t c_t0, int n, float4& v4, float& gam, float& bet, float& glast) {
        v4 = tt < n ? __ldg(reinterpret_cast<const float4*>(h + (c_t0 + tt) * C + 2 * HK * S + vh * S + c0 + vv))
                    : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float* g = gm + ((int64_t) ch * HV + vh) * GCH;
        gam = __ldg(g + tt);
        glast = __ldg(g + GCH - 1);
        bet = tt < n ? __ldg(beta + (c_t0 + tt) * HV + vh) : 0.0f;
    };
    float s[4][4];
#pragma unroll
    for (int x = 0; x < 4; ++x) {
        const float4 s4 = *reinterpret_cast<const float4*>(&state[(size_t) (4 * rq + x) * rs + (size_t) vh * S + c0 + vv]);
        s[x][0] = s4.x; s[x][1] = s4.y; s[x][2] = s4.z; s[x][3] = s4.w;
        *reinterpret_cast<float4*>(&ss[(4 * rq + x) * GDV + vv]) = s4;
    }
    const float out_scale = rsqrtf((float) S);
    float4 v4;
    float gam, bet, glast;
    {
        const int n0 = (int) min((int64_t) GCH, T - t0);
        stage_kq(t0, n0, kbuf, false);
        stage_kq(t0, n0, sq, true);
        gdn_cp_commit();
        load_vgb(0, t0, n0, v4, gam, bet, glast);
        gdn_cp_wait_all();
        STRATA_HIP_LDS_BARRIER();
    }
    for (int ch = 0; ch < nch; ++ch) {
        const int64_t c_t0 = t0 + (int64_t) ch * GCH;
        const int n = (int) min((int64_t) GCH, T - c_t0);
        const bool more = ch + 1 < nch;
        const int64_t n_t0 = c_t0 + GCH;
        const int nn = more ? (int) min((int64_t) GCH, T - n_t0) : 0;
        const float* sk = kbuf + (ch & 1) * GCH * GKP;
        float tr[GCH], pr[GCH];
        {
            const float4* T4 = reinterpret_cast<const float4*>(tm + (((int64_t) ch * HV + vh) * GCH + tt) * GCH);
            const float4* P4 = reinterpret_cast<const float4*>(pm + (((int64_t) ch * HV + vh) * GCH + tt) * GCH);
#pragma unroll
            for (int i = 0; i < GCH / 4; ++i) {
                const float4 a = __ldg(T4 + i), b = __ldg(P4 + i);
                tr[4 * i] = a.x; tr[4 * i + 1] = a.y; tr[4 * i + 2] = a.z; tr[4 * i + 3] = a.w;
                pr[4 * i] = b.x; pr[4 * i + 1] = b.y; pr[4 * i + 2] = b.z; pr[4 * i + 3] = b.w;
            }
        }
        float4 nv4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float ngam = 0.0f, nbet = 0.0f, nglast = 0.0f;
        if (more) {
            load_vgb(ch + 1, n_t0, nn, nv4, ngam, nbet, nglast);
#if !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
            const int64_t f_t0 = n_t0 + GCH;
            const int t = threadIdx.x >> 3, l = threadIdx.x & 7;
            if (t < GCH && f_t0 + t < T) gdn_pf_l2(h + (f_t0 + t) * C + (l < 4 ? HK * S : 0) + qh * S + 32 * (l & 3));
            if (tid < GCH) {
                gdn_pf_l2(tm + (((int64_t) (ch + 1) * HV + vh) * GCH + tid) * GCH);
                gdn_pf_l2(pm + (((int64_t) (ch + 1) * HV + vh) * GCH + tid) * GCH);
            }
#endif
        }
        float x[4] = {0.f, 0.f, 0.f, 0.f}, qs[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 4
        for (int r = 0; r < S; r += 4) {
            const float4 k4 = *reinterpret_cast<const float4*>(&sk[tt * GKP + r]);
            const float4 q4 = *reinterpret_cast<const float4*>(&sq[tt * GKP + r]);
            const float kk[4] = {k4.x, k4.y, k4.z, k4.w}, qq[4] = {q4.x, q4.y, q4.z, q4.w};
#pragma unroll
            for (int jj = 0; jj < 4; ++jj) {
                const float4 s4 = *reinterpret_cast<const float4*>(&ss[(r + jj) * GDV + vv]);
                x[0] = fmaf(kk[jj], s4.x, x[0]); x[1] = fmaf(kk[jj], s4.y, x[1]);
                x[2] = fmaf(kk[jj], s4.z, x[2]); x[3] = fmaf(kk[jj], s4.w, x[3]);
                qs[0] = fmaf(qq[jj], s4.x, qs[0]); qs[1] = fmaf(qq[jj], s4.y, qs[1]);
                qs[2] = fmaf(qq[jj], s4.z, qs[2]); qs[3] = fmaf(qq[jj], s4.w, qs[3]);
            }
        }
        const float e = __expf(gam);
        *reinterpret_cast<float4*>(&sy[tt * GDV + vv]) = make_float4(bet * (v4.x - e * x[0]), bet * (v4.y - e * x[1]),
                                                                     bet * (v4.z - e * x[2]), bet * (v4.w - e * x[3]));
        STRATA_HIP_LDS_BARRIER();
        if (more) {
            stage_kq(n_t0, nn, kbuf + ((ch + 1) & 1) * GCH * GKP, false);
            stage_kq(n_t0, nn, sq, true);
            gdn_cp_commit();
        }
        float d[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int i = 0; i < GCH; ++i) {
            const float4 y4 = *reinterpret_cast<const float4*>(&sy[i * GDV + vv]);
            d[0] = fmaf(tr[i], y4.x, d[0]); d[1] = fmaf(tr[i], y4.y, d[1]);
            d[2] = fmaf(tr[i], y4.z, d[2]); d[3] = fmaf(tr[i], y4.w, d[3]);
        }
        const float f = __expf(glast - gam);
        *reinterpret_cast<float4*>(&sd[tt * GDV + vv]) = make_float4(d[0], d[1], d[2], d[3]);
        *reinterpret_cast<float4*>(&sdd[tt * GDV + vv]) = make_float4(f * d[0], f * d[1], f * d[2], f * d[3]);
        STRATA_HIP_LDS_BARRIER();
        float o[4] = {e * qs[0], e * qs[1], e * qs[2], e * qs[3]};
#pragma unroll
        for (int i = 0; i < GCH; ++i) {
            const float4 d4 = *reinterpret_cast<const float4*>(&sd[i * GDV + vv]);
            o[0] = fmaf(pr[i], d4.x, o[0]); o[1] = fmaf(pr[i], d4.y, o[1]);
            o[2] = fmaf(pr[i], d4.z, o[2]); o[3] = fmaf(pr[i], d4.w, o[3]);
        }
        if (tt < n)
            *reinterpret_cast<float4*>(oc_out + (c_t0 + tt) * HV * S + vh * S + c0 + vv) =
                make_float4(o[0] * out_scale, o[1] * out_scale, o[2] * out_scale, o[3] * out_scale);
        const float gL = __expf(glast);
#pragma unroll
        for (int xx = 0; xx < 4; ++xx)
#pragma unroll
            for (int y = 0; y < 4; ++y) s[xx][y] *= gL;
#pragma unroll 4
        for (int t = 0; t < GCH; ++t) {
            const float4 k4 = *reinterpret_cast<const float4*>(&sk[t * GKP + 4 * rq]);
            const float4 d4 = *reinterpret_cast<const float4*>(&sdd[t * GDV + vv]);
            const float kx[4] = {k4.x, k4.y, k4.z, k4.w}, dy[4] = {d4.x, d4.y, d4.z, d4.w};
#pragma unroll
            for (int xx = 0; xx < 4; ++xx)
#pragma unroll
                for (int y = 0; y < 4; ++y) s[xx][y] = fmaf(kx[xx], dy[y], s[xx][y]);
        }
#pragma unroll
        for (int xx = 0; xx < 4; ++xx)
            *reinterpret_cast<float4*>(&ss[(4 * rq + xx) * GDV + vv]) = make_float4(s[xx][0], s[xx][1], s[xx][2], s[xx][3]);
        v4 = nv4; gam = ngam; bet = nbet; glast = nglast;
        gdn_cp_wait_all();
        STRATA_HIP_LDS_BARRIER();
    }
#pragma unroll
    for (int xx = 0; xx < 4; ++xx)
        *reinterpret_cast<float4*>(&state[(size_t) (4 * rq + xx) * rs + (size_t) vh * S + c0 + vv]) =
            make_float4(s[xx][0], s[xx][1], s[xx][2], s[xx][3]);
}

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
using GdnGpuErr = hipError_t;
using GdnGpuStream = hipStream_t;
constexpr GdnGpuErr kGdnOk = hipSuccess;
constexpr GdnGpuErr kGdnUnsup = hipErrorNotSupported;
constexpr GdnGpuErr kGdnOom = hipErrorOutOfMemory;
inline GdnGpuErr gdn_get_dev(int* d) { return hipGetDevice(d); }
inline void gdn_clear_err() { (void) hipGetLastError(); }
inline GdnGpuErr gdn_malloc(void** p, size_t n) { return hipMalloc(p, n); }
template <typename F> inline GdnGpuErr gdn_set_smem_attr(F fn, size_t bytes) {
    return hipFuncSetAttribute(reinterpret_cast<const void*>(fn), hipFuncAttributeMaxDynamicSharedMemorySize, (int) bytes);
}
#else
using GdnGpuErr = cudaError_t;
using GdnGpuStream = cudaStream_t;
constexpr GdnGpuErr kGdnOk = cudaSuccess;
constexpr GdnGpuErr kGdnUnsup = cudaErrorNotSupported;
constexpr GdnGpuErr kGdnOom = cudaErrorMemoryAllocation;
inline GdnGpuErr gdn_get_dev(int* d) { return cudaGetDevice(d); }
inline void gdn_clear_err() { (void) cudaGetLastError(); }
inline GdnGpuErr gdn_malloc(void** p, size_t n) { return cudaMalloc(p, n); }
template <typename F> inline GdnGpuErr gdn_set_smem_attr(F fn, size_t bytes) {
    return cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) bytes);
}
#endif

float* gdn_chunk_scratch() {
    static std::atomic<float*> bufs[64]{};
    static std::mutex mu;
    int dev = 0;
    if (gdn_get_dev(&dev) != kGdnOk || dev < 0 || dev >= 64) { gdn_clear_err(); return nullptr; }
    float* p = bufs[dev].load(std::memory_order_acquire);
    if (p != nullptr) return p;
    std::lock_guard<std::mutex> lk(mu);
    p = bufs[dev].load(std::memory_order_relaxed);
    if (p == nullptr) {
        const size_t n = (size_t) (GSB / GCH) * HV * (2 * GCH * GCH + GCH);
        if (gdn_malloc((void**) &p, n * sizeof(float)) != kGdnOk) {
            gdn_clear_err();
            return nullptr;
        }
        bufs[dev].store(p, std::memory_order_release);
    }
    return p;
}

inline int gdn_chunked_env_mode() {
    static std::atomic<int> cached{-1};
    const int v = cached.load(std::memory_order_acquire);
    if (v >= 0) return v;
    int parsed = 0;
    if (const char* s = std::getenv("STRATA_GDN_CHUNKED"); s != nullptr && *s != '\0') {
        errno = 0;
        char* end = nullptr;
        const long val = std::strtol(s, &end, 10);
        if (errno == 0 && end != s && *end == '\0' && val > 0) parsed = val > 255 ? 255 : (int) val;
    }
    cached.store(parsed, std::memory_order_release);
    return parsed;
}

GdnGpuErr gdn_rec_chunked(float* state, const float* h, const float* gate, const float* beta, float* y, int64_t T,
                          GdnGpuStream s) {
    if (T <= 0) return kGdnOk;
    int dev = 0;
    if (gdn_get_dev(&dev) != kGdnOk || dev < 0 || dev >= 64) { gdn_clear_err(); return kGdnUnsup; }
    const GdnDevCaps& caps = gdn_dev_caps(dev);
    if (!caps.valid) return kGdnUnsup;
    const bool any_sms = gdn_chunked_env_mode() >= 2;
    if (caps.major < 8 || (!any_sms && caps.sms < HK * (S / GDV)) || (size_t) caps.optin_smem < kChunkScanSmem)
        return kGdnUnsup;
    float* scratch = gdn_chunk_scratch();
    if (scratch == nullptr) return kGdnOom;
    const int nb = (int) ((std::min<int64_t>(GSB, T) + GCH - 1) >> 5);
    const size_t tsz = (size_t) nb * HV * GCH * GCH;
    float *tm = scratch, *pm = tm + tsz, *gm = pm + tsz;
    {
        static std::atomic<bool> attrs[64]{};
        if (!attrs[dev].load(std::memory_order_acquire)) {
            GdnGpuErr err = gdn_set_smem_attr(gdn_chunk_prep_kernel, kChunkPrepSmem);
            if (err == kGdnOk) err = gdn_set_smem_attr(gdn_chunk_scan_kernel, kChunkScanSmem);
            if (err != kGdnOk) { gdn_clear_err(); return err; }
            attrs[dev].store(true, std::memory_order_release);
        }
    }
    for (int64_t t0 = 0; t0 < T; t0 += GSB) {
        const int nch = (int) ((std::min<int64_t>(GSB, T - t0) + GCH - 1) >> 5);
        gdn_chunk_prep_kernel<<<dim3((unsigned) nch, HK), 256, kChunkPrepSmem, s>>>(h, gate, beta, tm, pm, gm, t0, T);
        gdn_chunk_scan_kernel<<<dim3(HK, S / GDV), 128 * VPK, kChunkScanSmem, s>>>(state, h, beta, tm, pm, gm, y, t0, nch, T);
    }
#if defined(__HIPCC__)
    return hipGetLastError();
#else
    return cudaGetLastError();
#endif
}

#include "gdn_tc.cuh"
GdnGpuErr gdn_rec_tc(float* state, const float* h, const float* gate, const float* beta, float* y, int64_t T,
                     GdnGpuStream s) {
#if defined(__HIPCC__)
    (void) state; (void) h; (void) gate; (void) beta; (void) y; (void) T; (void) s;
    return kGdnUnsup;
#else
    if (T <= 0) return kGdnOk;
    int dev = 0;
    if (gdn_get_dev(&dev) != kGdnOk || dev < 0 || dev >= 64) { gdn_clear_err(); return kGdnUnsup; }
    const GdnDevCaps& caps = gdn_dev_caps(dev);
    if (!caps.valid || caps.major < 8 || caps.sms < HV || (size_t) caps.optin_smem < kTcScanSmem<false>)
        return kGdnUnsup;
    const GtcScratch sc = gdn_tc_scratch();
    if (sc.ti == nullptr) return kGdnOom;
    {
        static std::atomic<bool> attrs[64]{};
        if (!attrs[dev].load(std::memory_order_acquire)) {
            const GdnGpuErr err = gdn_set_smem_attr(gdn_tc_scan_kernel<false>, kTcScanSmem<false>);
            if (err != kGdnOk) { gdn_clear_err(); return err; }
            attrs[dev].store(true, std::memory_order_release);
        }
    }
    for (int64_t t0 = 0; t0 < T; t0 += GSB) {
        const int nch = (int) ((std::min<int64_t>(GSB, T - t0) + GCH - 1) >> 5);
        gdn_tc_prep_kernel<<<dim3((unsigned) nch, HK), 256, kTcPrepSmem, s>>>(h, gate, beta, sc.ti, sc.te, sc.sc, sc.kq, sc.pi, t0, T);
        gdn_tc_scan_kernel<false><<<HV, GTC_CW * 32, kTcScanSmem<false>, s>>>(state, h, sc.ti, sc.te, sc.sc, sc.kq, sc.pi, y, t0, nch, T);
    }
    return cudaGetLastError();
#endif
}

__device__ __forceinline__ float gdn_out_norm_val(const float* __restrict__ z, const float* __restrict__ gamma,
                                                  float eps, const float* __restrict__ y, size_t at, int col) {
    __shared__ __align__(16) float wsum[4];
    const float oc = y[at];
    const float sp = warp_sum(oc * oc);
    if ((col & 31) == 0) wsum[col >> 5] = sp;
    STRATA_HIP_LDS_BARRIER();
    const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
    return oc * rsqrtf(ss * (1.0f / (float) S) + eps) * gamma[col] * sigm(z[at]);
}

__global__ void __launch_bounds__(S, 4) gdn_out_norm_kernel(const float* __restrict__ z, const float* __restrict__ gamma,
                                                         float eps, const float* __restrict__ y,
                                                         uint16_t* __restrict__ y16) {
    const size_t at = (size_t) blockIdx.x * HV * S + (size_t) blockIdx.y * S + threadIdx.x;
    y16[at] = hf(gdn_out_norm_val(z, gamma, eps, y, at, threadIdx.x));
}

__global__ void __launch_bounds__(S, 4) gdn_out_norm_old_kernel(const float* __restrict__ z, const float* __restrict__ gamma,
                                                             float eps, float* __restrict__ y,
                                                             uint16_t* __restrict__ y16) {
    const size_t at = (size_t) blockIdx.x * HV * S + (size_t) blockIdx.y * S + threadIdx.x;
    const float v = gdn_out_norm_val(z, gamma, eps, y, at, threadIdx.x);
    y[at] = v;
    y16[at] = hf(v);
}

// ------------------------------------------------------------------ synthetic inputs
__device__ __forceinline__ uint32_t mix(uint64_t x) {
    x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL; x ^= x >> 33;
    return (uint32_t) x;
}
__device__ __forceinline__ float uni(uint64_t key) { return ((mix(key) >> 8) + 0.5f) * (1.0f / 16777216.0f); }
__device__ __forceinline__ float gauss(uint64_t key) {
    const float u1 = uni(key * 2 + 1), u2 = uni(key * 2 + 2);
    return sqrtf(-2.0f * logf(u1)) * cosf(6.2831853f * u2);
}
__global__ void __launch_bounds__(256, 4) fill_gauss(float* x, int64_t n, float scale, uint64_t seed, float offset = 0.0f) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        x[i] = offset + scale * gauss(seed * 0x9E3779B97F4A7C15ULL + (uint64_t) i);
}
__global__ void __launch_bounds__(S, 4) l2_rows(float* h, float eps) {
    float* x = h + (int64_t) blockIdx.y * C + (int64_t) blockIdx.x * S;
    const float v = x[threadIdx.x];
    __shared__ __align__(16) float part[4];
    const float sq = warp_sum(v * v);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = sq;
    STRATA_HIP_LDS_BARRIER();
    x[threadIdx.x] = v * rsqrtf(part[0] + part[1] + part[2] + part[3] + eps);
}
__global__ void __launch_bounds__(256, 4) fill_gates(float* gate, float* beta, int64_t n, uint64_t seed, bool slow = false) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const float u = uni(seed * 0x9E3779B97F4A7C15ULL + 7 * (uint64_t) i);
        gate[i] = slow ? -0.001f * u : -0.02f - 0.8f * u * u * u;
        beta[i] = 1.0f / (1.0f + expf(-gauss(seed * 0xD1B54A32D192ED03ULL + (uint64_t) i)));
    }
}
__global__ void __launch_bounds__(S, 4) coherent_k(float* h, uint64_t seed) {
    float* x = h + (int64_t) blockIdx.y * C + HK * S + (int64_t) blockIdx.x * S;
    x[threadIdx.x] = gauss(seed * 0x9E3779B97F4A7C15ULL + (uint64_t) (blockIdx.x * S + threadIdx.x)) + 0.05f * x[threadIdx.x];
}
__global__ void __launch_bounds__(256, 4) scale_v(float* h, int64_t T, float scale) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < T * HV * S; i += (int64_t) gridDim.x * blockDim.x)
        h[(i / (HV * S)) * C + 2 * HK * S + i % (HV * S)] *= scale;
}
__global__ void __launch_bounds__(256, 4) count_diff(const uint32_t* a, const uint32_t* b, int64_t n, unsigned long long* out) {
    unsigned long long d = 0;
    const int64_t idx0 = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t) gridDim.x * blockDim.x;
    if ((((uintptr_t) a | (uintptr_t) b) & 15u) == 0) {
        const int64_t n4 = n >> 2;
        const uint4* a4 = reinterpret_cast<const uint4*>(a);
        const uint4* b4 = reinterpret_cast<const uint4*>(b);
        for (int64_t i = idx0; i < n4; i += stride) {
            const uint4 va = a4[i], vb = b4[i];
            d += (unsigned long long) (va.x != vb.x) + (unsigned long long) (va.y != vb.y) +
                 (unsigned long long) (va.z != vb.z) + (unsigned long long) (va.w != vb.w);
        }
        for (int64_t i = (n4 << 2) + idx0; i < n; i += stride) d += a[i] != b[i];
    } else {
        for (int64_t i = idx0; i < n; i += stride) d += a[i] != b[i];
    }
    d = warp_sum_u64(d);
    if ((threadIdx.x & 31) == 0 && d) atomicAdd(out, d);
}

// ------------------------------------------------------------------ holding SMs/CUs (fewer_sms)
__device__ __forceinline__ uint64_t gtime() {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    return (uint64_t) __builtin_amdgcn_s_memrealtime();
#else
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
#endif
}
__device__ __forceinline__ int sm_id() {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    return (int) __smid();
#else
    unsigned id;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(id));
    return (int) id;
#endif
}
__device__ __forceinline__ void nap(unsigned ns) {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    const unsigned iters = ns > 1024u ? 16u : ((ns + 63u) >> 6);
    for (unsigned i = 0; i < iters; ++i) __builtin_amdgcn_s_sleep(1);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    __nanosleep(ns);
#else
    (void) ns;
#endif
}
constexpr uint64_t kHoldLimitNs = 1000000000ull, kWaitLimitNs = 500000000ull;
__global__ void __launch_bounds__(1) hold_sm(unsigned long long* sitting, const volatile unsigned* release, unsigned gen, int* where,
                        unsigned* late) {
    where[blockIdx.x] = sm_id();
    __threadfence();
    atomicAdd(sitting, 1ull);
    const uint64_t t0 = gtime();
    while (*release != gen) {
        if (gtime() - t0 > kHoldLimitNs) { atomicAdd(late, 1u); return; }
        nap(20000);
    }
}
__global__ void __launch_bounds__(1) wait_sitting(const volatile unsigned long long* sitting, unsigned long long all, unsigned* late) {
    const uint64_t t0 = gtime();
    while (*sitting < all) {
        if (gtime() - t0 > kWaitLimitNs) { atomicAdd(late, 1u); return; }
        nap(1000);
    }
}
__global__ void __launch_bounds__(1) release_sms(volatile unsigned* release, unsigned gen) { *release = gen; }
__global__ void __launch_bounds__(CB * RG) land(int* where, unsigned* landed, unsigned* apart) {
    extern __shared__ __align__(16) unsigned char land_smem[];
    if (threadIdx.x != 0 || threadIdx.y != 0) return;
    where[blockIdx.x] = sm_id();
    atomicAdd(landed, 1u);
    const uint64_t t0 = gtime();
    while (*(volatile unsigned*) landed < gridDim.x) {
        if (gtime() - t0 > kWaitLimitNs) { atomicAdd(apart, 1u); return; }
        nap(1000);
    }
    (void) land_smem;
}

__global__ void __launch_bounds__(S, 2) gdn_rec_f64_kernel(double* __restrict__ state, const float* __restrict__ h, const float* __restrict__ gate,
                                   const float* __restrict__ beta, double* __restrict__ out, int64_t T) {
    const int head = blockIdx.x, col = threadIdx.x, qh = head % HK;
    double s[S];
    for (int r = 0; r < S; ++r) s[r] = state[((size_t) r * HV + head) * S + col];
    for (int64_t t = 0; t < T; ++t) {
        const float* ht = h + t * C;
        const double g = exp((double) gate[t * HV + head]), b = beta[t * HV + head];
        double kv = 0.0;
        for (int r = 0; r < S; ++r) kv += s[r] * ht[HK * S + qh * S + r];
        const double delta = (ht[2 * HK * S + head * S + col] - g * kv) * b;
        double o = 0.0;
        for (int r = 0; r < S; ++r) {
            s[r] = g * s[r] + ht[HK * S + qh * S + r] * delta;
            o += s[r] * ht[qh * S + r];
        }
        out[(t * HV + head) * S + col] = o / sqrt((double) S);
    }
    for (int r = 0; r < S; ++r) state[((size_t) r * HV + head) * S + col] = s[r];
}
__global__ void __launch_bounds__(256, 4) to_f64(const float* x, double* y, int64_t n) {
    const int64_t idx0 = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t) gridDim.x * blockDim.x;
    if ((((uintptr_t) x | (uintptr_t) y) & 15u) == 0) {
        const int64_t n4 = n >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(x);
        double2* y2 = reinterpret_cast<double2*>(y);
        for (int64_t i = idx0; i < n4; i += stride) {
            const float4 v = x4[i];
            y2[2 * i] = make_double2((double) v.x, (double) v.y);
            y2[2 * i + 1] = make_double2((double) v.z, (double) v.w);
        }
        for (int64_t i = (n4 << 2) + idx0; i < n; i += stride) y[i] = x[i];
    } else {
        for (int64_t i = idx0; i < n; i += stride) y[i] = x[i];
    }
}

// ------------------------------------------------------------------ fragment self-test helpers (--selftest-frag)
#if !defined(__HIPCC__)
__device__ void st_stage_k(uint16_t* kh, uint16_t* kl, const float* k) {
    for (int p = threadIdx.x; p < GCH * S / 4; p += 32) {
        const int t = p >> 5, r = (p & 31) << 2;
        gtc_split_store4(kh + t * GTC_KP + r, kl + t * GTC_KP + r, *reinterpret_cast<const float4*>(k + t * S + r), 256.0f);
    }
    wave_sync();
}
template <int NT> __device__ void st_load_c(float (&c)[NT][4], const float* m, int ld) {
    const int lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
#pragma unroll
    for (int j = 0; j < NT; ++j) {
        c[j][0] = m[gid * ld + 8 * j + 2 * tig];
        c[j][1] = m[gid * ld + 8 * j + 2 * tig + 1];
        c[j][2] = m[(gid + 8) * ld + 8 * j + 2 * tig];
        c[j][3] = m[(gid + 8) * ld + 8 * j + 2 * tig + 1];
    }
}
template <int NT> __device__ void st_store_c(const float (&c)[NT][4], float* m, int ld, float scale) {
    const int lane = threadIdx.x & 31, gid = lane >> 2, tig = lane & 3;
#pragma unroll
    for (int j = 0; j < NT; ++j) {
        m[gid * ld + 8 * j + 2 * tig] = c[j][0] * scale;
        m[gid * ld + 8 * j + 2 * tig + 1] = c[j][1] * scale;
        m[(gid + 8) * ld + 8 * j + 2 * tig] = c[j][2] * scale;
        m[(gid + 8) * ld + 8 * j + 2 * tig + 1] = c[j][3] * scale;
    }
}
template <int NT> __device__ float st_max_abs(const float (&c)[NT][4]) {
    float m = 0.0f;
#pragma unroll
    for (int j = 0; j < NT; ++j)
#pragma unroll
        for (int q = 0; q < 4; ++q) { const float a = fabsf(c[j][q]); if (isnan(a) || a > m) m = a; }
    return gtc_warp_max(m);
}
__global__ void __launch_bounds__(32) st_state_kernel(const float* a, const float* k, float* out) {
    __shared__ __align__(16) uint16_t kh[GCH * GTC_KP];
    __shared__ __align__(16) uint16_t kl[GCH * GTC_KP];
    st_stage_k(kh, kl, k);
    float s[16][4];
    st_load_c<16>(s, a, S);
    const int es = gtc_scale_exp(st_max_abs<16>(s));
    float xt[4][4] = {}, qs[4][4] = {};
    gtc_prod_state(s, gtc_pow2(es), kh, kl, kh, kl, xt, qs);
    st_store_c<4>(xt, out, GCH, gtc_pow2(-(8 + es)));
}
__global__ void __launch_bounds__(32) st_update_kernel(const float* s0, const float* dd, const float* k, float eL, float* out) {
    __shared__ __align__(16) uint16_t kh[GCH * GTC_KP];
    __shared__ __align__(16) uint16_t kl[GCH * GTC_KP];
    st_stage_k(kh, kl, k);
    float s[16][4], dt[4][4], ddt[4][4];
    st_load_c<16>(s, s0, S);
    st_load_c<4>(dt, dd, GCH);
    const int ed = gtc_scale_exp(st_max_abs<4>(dt));
    const float sD = gtc_pow2(ed), sPre = eL * gtc_pow2(ed + 8);
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int q = 0; q < 4; ++q) ddt[j][q] = dt[j][q] * sD;
#pragma unroll
    for (int j = 0; j < 16; ++j)
#pragma unroll
        for (int q = 0; q < 4; ++q) s[j][q] *= sPre;
    gtc_update_state(s, ddt, kh, kl);
    st_store_c<16>(s, out, S, gtc_pow2(-(ed + 8)));
}
template <bool SKIP> __global__ void __launch_bounds__(32) st_dt_kernel(const float* d, const float* p, int eb, float* out) {
    __shared__ __align__(16) uint16_t ph[GCH * GTC_PP];
    __shared__ __align__(16) uint16_t pl[GCH * GTC_PP];
    for (int q = threadIdx.x; q < GCH * GCH / 4; q += 32) {
        const int t = q >> 3, i = (q & 7) << 2;
        gtc_split_store4(ph + t * GTC_PP + i, pl + t * GTC_PP + i, *reinterpret_cast<const float4*>(p + t * GCH + i), gtc_pow2(eb));
    }
    wave_sync();
    float dt[4][4], ot[4][4] = {};
    st_load_c<4>(dt, d, GCH);
    const int ed = gtc_scale_exp(st_max_abs<4>(dt));
    gtc_prod_dt<SKIP>(dt, gtc_pow2(ed), ph, pl, ot);
    st_store_c<4>(ot, out, GCH, gtc_pow2(-(ed + eb)));
}
#endif   // !__HIPCC__
