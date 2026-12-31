// Split from engine/src/kernels/cuda/dflash2.cu (Wave 19 modular split: core/attention/warp-GEMM kernels).

#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "dflash2_kernels.cuh requires Wave32 (gfx1101)");
#endif

constexpr int HD = kDf2Hd;
static_assert(HD == 128, "dflash2_kernels assumes HD == 128");
std::atomic<int> g_gemm_variant{0};   // bench only (df2_gemm_variant)
std::atomic<int> g_attn_variant{0};   // bench only (df2_attention_variant)

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "dflash2 kernel %s: %s\n", what, cudaGetErrorString(e));
        throw std::runtime_error(std::string("dflash2 kernel ") + what + ": " + cudaGetErrorString(e));
    }
}

__device__ __forceinline__ float bf16f(uint16_t h) { return __uint_as_float((uint32_t) h << 16); }

typedef int df2_i32x4 __attribute__((ext_vector_type(4)));
typedef uint32_t df2_u32x2 __attribute__((ext_vector_type(2)));

// RDNA3 (gfx1101 / 64 MiB MALL): DFlash2 Q4/Q8 weights (~213-515 MiB) exceed MALL;
// nontemporal streaming loads prevent evicting target KV/GDN state from MALL.
__device__ __forceinline__ int4 df2_nt_load_int4(const int4* ptr) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1200__) || defined(__gfx1201__))
    const df2_i32x4 v = __builtin_nontemporal_load(reinterpret_cast<const df2_i32x4*>(ptr));
    return make_int4(v[0], v[1], v[2], v[3]);
#else
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ uint2 df2_nt_load_uint2(const uint2* ptr) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1200__) || defined(__gfx1201__))
    const df2_u32x2 v = __builtin_nontemporal_load(reinterpret_cast<const df2_u32x2*>(ptr));
    return make_uint2(v[0], v[1]);
#else
    return __ldg(ptr);
#endif
}

__device__ __forceinline__ float df2_nt_load_half_f32(const __half* ptr) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1200__) || defined(__gfx1201__))
    const uint16_t bits = __builtin_nontemporal_load(reinterpret_cast<const uint16_t*>(ptr));
    return __half2float(__ushort_as_half(bits));
#else
    return __half2float(__ldg(ptr));
#endif
}

// Unified lock-free atomic per-device property cache (replaces repeated GetDeviceProperties / DeviceGetAttribute queries).
struct Df2DevicePropsEntry {
    std::atomic<int> state{0};  // 0 = uninit, 1 = populating, 2 = valid, 3 = failed
#if defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP) || defined(__HIPCC__)
    bool is_gfx11_wmma = false;
    bool is_rdna34 = false;
#endif
#if !defined(__HIPCC__)
    int cc_major = 0;
#endif
};

static const Df2DevicePropsEntry* df2_device_props_for(int dev) {
    if (dev < 0 || dev >= 64) return nullptr;
    static Df2DevicePropsEntry entries[64];
    Df2DevicePropsEntry& e = entries[dev];
    int s = e.state.load(std::memory_order_acquire);
    if (s == 2) return &e;
    if (s == 3) return nullptr;
    int expected = 0;
    if (e.state.compare_exchange_strong(expected, 1, std::memory_order_acq_rel, std::memory_order_acquire)) {
        bool ok = true;
#if defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP) || defined(__HIPCC__)
        cudaDeviceProp p{};
        ok = (cudaGetDeviceProperties(&p, dev) == cudaSuccess);
        if (ok) {
            e.is_gfx11_wmma = strata::kernels::gfx_arch_is_gfx11_wmma(p.gcnArchName);
            e.is_rdna34 = e.is_gfx11_wmma || strata::kernels::gfx_arch_is_gfx12(p.gcnArchName);
        }
#endif
#if !defined(__HIPCC__)
        int major = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) {
            e.cc_major = major;
        } else {
            ok = false;
        }
#endif
        if (!ok) {
            (void) cudaGetLastError();
            e.state.store(3, std::memory_order_release);
            return nullptr;
        }
        e.state.store(2, std::memory_order_release);
        return &e;
    }
    while ((s = e.state.load(std::memory_order_acquire)) == 1) {}
    return s == 2 ? &e : nullptr;
}

static const Df2DevicePropsEntry* df2_current_device_props() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    return df2_device_props_for(dev);
}

template <int O>
__device__ __forceinline__ int df2_xmov_i32(int v) { return strata::core::wave32_shfl_xor_i32<O>(v); }
template <int O>
__device__ __forceinline__ float df2_xmov_f32(float v) { return strata::core::wave32_shfl_xor_f32<O>(v); }
__device__ __forceinline__ float df2_wave_sum(float v) { return strata::core::wave32_reduce_sum_f32(v); }
__device__ __forceinline__ float df2_wave_max(float v) { return strata::core::wave32_reduce_max_f32(v); }

template <int O>
__device__ __forceinline__ void df2_topk_step(float& bv, int& bi) {
    const float ov = df2_xmov_f32<O>(bv);
    const int oi = df2_xmov_i32<O>(bi);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
}

template <int O>
__device__ __forceinline__ void df2_topk_step3(float& bv, int& bi, int& bp) {
    const float ov = df2_xmov_f32<O>(bv);
    const int oi = df2_xmov_i32<O>(bi);
    const int op = df2_xmov_i32<O>(bp);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bp = op; }
}

template <int R, typename SegT>
__device__ __forceinline__ void df2_reduce_store_cols(float (&acc)[R][8], int lane, int ncols, const SegT& sg, int row_base) {
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        if (c >= ncols) break;
        float vr[R];
#pragma unroll
        for (int r = 0; r < R; ++r) vr[r] = acc[r][c];
        const float sum = s26ts::tsum<R>(vr, lane);
        const int r_out = s26ts::tsum_token<R>(lane);
        if (lane == s26ts::tsum_lane<R>(r_out)) sg.y[(size_t) c * sg.n_out + row_base + r_out] = sum;
    }
}

#if defined(__HIP_PLATFORM_AMD__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__))
#define STRATA_DF2_WMMA_GFX11 1
#else
#define STRATA_DF2_WMMA_GFX11 0
#endif

// ---- the grouped dynamic 2-tap convolution over the block's rows
__global__ void __launch_bounds__(256) conv_kernel(const float* __restrict__ x, const float* __restrict__ dyn, int dyn_stride, const float* __restrict__ base,
                            const float* __restrict__ resid, float* __restrict__ out, int rows, int H, int group) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t) rows * (int64_t) H;
    if (i >= total) return;
    const int b = (int) (i / H), c = (int) (i - (int64_t) b * H);
    const int groups = H / group;
    const int g_idx = c / group;
    const float* const dyn_b = dyn + (size_t) b * (size_t) dyn_stride + g_idx;
    float acc = 0.0f;
#pragma unroll
    for (int o = 0; o < 2; ++o) {
        if (b - o < 0) continue;
        const float k = __ldg(base + (size_t) o * (size_t) H + c) + __ldg(dyn_b + (size_t) o * groups);
        acc = fmaf(k, __ldg(x + i - (int64_t) o * H), acc);
    }
    out[i] = resid ? __ldg(resid + i) + acc : acc;
}

// Wave s11p35: Pure-FP32 TwoProd FMA Cody-Waite 2pi phase reduction (zero FP64 ALU on RDNA3, <3e-7 rad at 1M ctx).
__device__ __forceinline__ void df2_rope_write_cos_sin_f32(float inv_f, int32_t pos_r, float* __restrict__ table, int r, int i) {
    constexpr float kInvTwoPi = 0.15915494309189533577f;
    constexpr float kTwoPiHi  = 6.2831854820251465f;
    constexpr float kTwoPiLo  = -1.7484555314695172e-7f;
    const float pf = static_cast<float>(pos_r);
    const float p_hi = pf * inv_f;
    const float p_lo = fmaf(pf, inv_f, -p_hi);
    const float k = rintf(p_hi * kInvTwoPi);
    const float ang = fmaf(-k, kTwoPiLo, fmaf(-k, kTwoPiHi, p_hi) + p_lo);
    float s, c;
    sincosf(ang, &s, &c);
    table[((size_t) r * 2 + 0) * 64 + i] = c;
    table[((size_t) r * 2 + 1) * 64 + i] = s;
}

__global__ void __launch_bounds__(64) rope_table_kernel(const int32_t* __restrict__ pos, int rows, float theta, float* __restrict__ table) {
    const int r = blockIdx.x, i = threadIdx.x;   // 64 threads
    if (r >= rows) return;
    const float inv_f = exp2f(-log2f(theta) * (static_cast<float>(2 * i) * (1.0f / static_cast<float>(HD))));
    df2_rope_write_cos_sin_f32(inv_f, pos[r], table, r, i);
}

__global__ void __launch_bounds__(64) rope_inv_kernel(float theta, double* __restrict__ inv) {
    const int i = threadIdx.x;   // 64 threads (ABI-compatible double* slot; pure-FP32 exp2f on RDNA3)
    const float inv_f = exp2f(-log2f(theta) * (static_cast<float>(2 * i) * (1.0f / static_cast<float>(HD))));
    inv[i] = static_cast<double>(inv_f);
}

__global__ void __launch_bounds__(256) iota_pos_kernel(int32_t* __restrict__ pos, int32_t pos0, int rows) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows) pos[i] = pos0 + i;
}

__global__ void __launch_bounds__(64) rope_table_inv_kernel(const int32_t* __restrict__ pos, int rows, const double* __restrict__ inv_tab, float* __restrict__ table) {
    const int r = blockIdx.x, i = threadIdx.x;   // 64 threads
    if (r >= rows) return;
    df2_rope_write_cos_sin_f32(static_cast<float>(inv_tab[i]), pos[r], table, r, i);
}

// ---- attention.  grid (8 K/V heads, kDf2MaxChunks), 128 threads.  The 32 queries (4 heads x 8 rows) of a K/V head share each key tile;
// S = Q K^T in 4 x 4 register tiles (64 threads), the online softmax per query, O += P V in 4 x 8 register tiles (128 threads).
constexpr int AS = 132;   // smem row stride of the Q / K / V tiles (float4 aligned, conflict-free for the 4 x 4 tiles)
constexpr int PS = 36;    // stride of the transposed probabilities P[key][query]
#if defined(__HIP_PLATFORM_AMD__)
#define STRATA_DF2_ATTN_BOUNDS __launch_bounds__(128, 2)
#else
#define STRATA_DF2_ATTN_BOUNDS __launch_bounds__(128)
#endif
template<bool SkipEmpty = false>
__global__ void STRATA_DF2_ATTN_BOUNDS attn_part_kernel(const float* __restrict__ q, const float* __restrict__ kring, const float* __restrict__ vring,
                                                       const float* __restrict__ kblk, const float* __restrict__ vblk,
                                                       const int32_t* __restrict__ anchor_pos, int ring_slots, int window, float* __restrict__ part, int variant,
                                                       const int64_t* __restrict__ tag, const int32_t* __restrict__ epoch_ptr, int nh, int nkv, bool causal) {
    __shared__ alignas(16) float Qs[32 * AS];
    __shared__ alignas(16) float Ks[32 * AS];   // the K tile, then the V tile
    __shared__ alignas(16) float Ps[32 * PS];
    __shared__ alignas(16) float Sc[32 * 33];
    __shared__ alignas(16) float m_s[32], l_s[32], corr_s[32];
    __shared__ alignas(16) unsigned char kvalid[32];   // key t of the tile holds the context row it should (ring tags, serve: a ring left by another conversation)
    const int qgrp = blockIdx.x, n_qgrp = nh >> 2, kvh = qgrp / (n_qgrp / nkv), chunk = blockIdx.y, tid = threadIdx.x;
    const int s = *anchor_pos;
    const int lo = s - (window - 1) > 0 ? s - (window - 1) : 0;
    const int nctx = s - lo;
    const int nkeys = nctx + kDf2Rows;
    const int k_begin = chunk * kDf2Chunk;
    const int64_t ep = tag != nullptr ? ((int64_t) *epoch_ptr << 32) : 0;
    float* const pbase = part + (((size_t) chunk * n_qgrp + qgrp) * 32) * 130;
    if (k_begin >= nkeys) {
        if constexpr (SkipEmpty) return;
        const float v0 = (tid == 0) ? -INFINITY : 0.0f;
#pragma unroll 4
        for (int r = 0; r < 32; ++r) pbase[r * 130 + tid] = v0;
        if (tid < 64) pbase[(tid >> 1) * 130 + 128 + (tid & 1)] = 0.0f;
        return;
    }
    const float scale = rsqrtf((float) HD);
    for (int i = tid; i < 32 * HD / 4; i += 128) {   // Q: 32 queries x 128, float4
        const int a = i >> 5, d4 = i & 31;
        const int row = a >> 2, g = a & 3;
        float4 v = __ldg(reinterpret_cast<const float4*>(q + ((size_t) row * nh + qgrp * kDf2Gqa + g) * HD + d4 * 4));
        v.x *= scale; v.y *= scale; v.z *= scale; v.w *= scale;
        *reinterpret_cast<float4*>(&Qs[a * AS + d4 * 4]) = v;
    }
    if (tid < 32) { m_s[tid] = -INFINITY; l_s[tid] = 0.0f; }
    float O[4][8];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) O[i][j] = 0.0f;
    const int qg_pv = tid >> 4, dg_pv = tid & 15;   // PV: queries qg*4 .. +3, dims dg*8 .. +7
    const int k_end = min(k_begin + kDf2Chunk, nkeys);
    const int fetch_t0 = tid >> 5, fetch_d4 = tid & 31;
    const size_t ring_head_off = (size_t) kvh * ring_slots * HD + fetch_d4 * 4;
    const size_t blk_head_off = (size_t) kvh * HD + fetch_d4 * 4;
    const size_t blk_row_stride = (size_t) nkv * HD;
    const int step4 = (ring_slots > 4) ? 4 : (4 % ring_slots);
    // a tile is 32 keys x 128 dims = 1024 float4: eight per thread, loaded into registers ahead of their use
    auto fetch = [&](int k0, float4 (&reg)[8], const float* ring, const float* blk) {
        const float* const rbase = ring + ring_head_off;
        const float* const bbase = blk + blk_head_off;
        int slot = (lo + k0 + fetch_t0) % ring_slots;
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int k = k0 + fetch_t0 + u * 4;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (k < nctx) v = __ldg(reinterpret_cast<const float4*>(rbase + (size_t) slot * HD));
            else if (k < nkeys) v = __ldg(reinterpret_cast<const float4*>(bbase + (size_t) (k - nctx) * blk_row_stride));
            reg[u] = v;
            slot += step4;
            if (slot >= ring_slots) slot -= ring_slots;
        }
    };
    auto put = [&](const float4 (&reg)[8]) {
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = tid + u * 128, t = i >> 5, d4 = i & 31;
            *reinterpret_cast<float4*>(&Ks[t * AS + d4 * 4]) = reg[u];
        }
    };
    float4 kreg[8], vreg[8];
    fetch(k_begin, kreg, kring, kblk);
    for (int k0 = k_begin; k0 < k_end; k0 += 32) {
        STRATA_HIP_LDS_BARRIER();   // Ks free (the last tile's V reads done); Qs / m_s written on the first pass
        put(kreg);
        if (tid < 32) {
            const int k = k0 + tid;
            kvalid[tid] = (tag == nullptr || k >= nctx || k >= nkeys) ? 1 : (tag[(lo + k) % ring_slots] == (ep | (int64_t) (lo + k)) ? 1 : 0);
        }
        fetch(k0, vreg, vring, vblk);   // this tile's V, hidden behind the S stage and the softmax
        STRATA_HIP_LDS_BARRIER();
        if (tid < 64) {   // S tile: 4 queries x 4 keys per thread
            const int qg = tid >> 3, kg = tid & 7;
            float acc[4][4];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;
#pragma unroll 4
            for (int d = 0; d < ((variant & 1) ? 0 : HD); d += 4) {
                float4 qv[4], kv[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) qv[i] = *reinterpret_cast<const float4*>(&Qs[(qg * 4 + i) * AS + d]);
#pragma unroll
                for (int j = 0; j < 4; ++j) kv[j] = *reinterpret_cast<const float4*>(&Ks[(kg * 4 + j) * AS + d]);
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        acc[i][j] += qv[i].x * kv[j].x + qv[i].y * kv[j].y + qv[i].z * kv[j].z + qv[i].w * kv[j].w;
            }
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int qi = qg * 4 + i, t = kg * 4 + j, k = k0 + t, row = qi >> 2;
                    bool ok = k < nkeys;
                    if (ok && k < nctx) ok = (lo + k) > (s + row - window) && kvalid[t];   // s + row - j < window, and the slot holds that row
                    else if (ok) ok = df2_block_key_visible(causal, row, k - nctx);
                    Sc[qi * 33 + t] = ok ? acc[i][j] : -INFINITY;
                }
        }
        STRATA_HIP_LDS_BARRIER();
        {   // online softmax: query = tid / 4, 8 keys each, 4 lanes per query
            const int qi = tid >> 2, sub = tid & 3;
            float v[8], tmax = -INFINITY;
#pragma unroll
            for (int u = 0; u < 8; ++u) { v[u] = Sc[qi * 33 + sub * 8 + u]; tmax = fmaxf(tmax, v[u]); }
            tmax = fmaxf(tmax, df2_xmov_f32<1>(tmax));
            tmax = fmaxf(tmax, df2_xmov_f32<2>(tmax));
            const float m_old = m_s[qi];
            const float mn = fmaxf(m_old, tmax);
            const float corr = (m_old == -INFINITY) ? 0.0f : __expf(m_old - mn);
            float psum = 0.0f;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const float p = v[u] == -INFINITY ? 0.0f : __expf(v[u] - mn);
                Ps[(sub * 8 + u) * PS + qi] = p;
                psum += p;
            }
            psum += df2_xmov_f32<1>(psum);
            psum += df2_xmov_f32<2>(psum);
            if (sub == 0) { l_s[qi] = l_s[qi] * corr + psum; m_s[qi] = mn; corr_s[qi] = corr; }
        }
        STRATA_HIP_LDS_BARRIER();   // Ps, corr_s complete; every read of Ks (the S tile) done
        put(vreg);
        if (k0 + 32 < k_end) fetch(k0 + 32, kreg, kring, kblk);   // the next tile's K, hidden behind the PV stage
        STRATA_HIP_LDS_BARRIER();
        {
            const float4 c4 = *reinterpret_cast<const float4*>(&corr_s[qg_pv * 4]);
            const float cr[4] = {c4.x, c4.y, c4.z, c4.w};
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j) O[i][j] *= cr[i];
#pragma unroll 4
            for (int t = 0; t < ((variant & 2) ? 0 : 32); ++t) {
                const float4 p4 = *reinterpret_cast<const float4*>(&Ps[t * PS + qg_pv * 4]);
                const float4 va = *reinterpret_cast<const float4*>(&Ks[t * AS + dg_pv * 8]);
                const float4 vb = *reinterpret_cast<const float4*>(&Ks[t * AS + dg_pv * 8 + 4]);
                const float pv[4] = {p4.x, p4.y, p4.z, p4.w};
                const float vv[8] = {va.x, va.y, va.z, va.w, vb.x, vb.y, vb.z, vb.w};
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 8; ++j) O[i][j] = fmaf(pv[i], vv[j], O[i][j]);
            }
        }
    }
    if (tid < 32) { pbase[tid * 130] = m_s[tid]; pbase[tid * 130 + 1] = l_s[tid]; }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float* o = pbase + (size_t) (qg_pv * 4 + i) * 130 + 2 + dg_pv * 8;
        *reinterpret_cast<float2*>(o) = make_float2(O[i][0], O[i][1]);
        *reinterpret_cast<float2*>(o + 2) = make_float2(O[i][2], O[i][3]);
        *reinterpret_cast<float2*>(o + 4) = make_float2(O[i][4], O[i][5]);
        *reinterpret_cast<float2*>(o + 6) = make_float2(O[i][6], O[i][7]);
    }
}

#if defined(__HIP_PLATFORM_AMD__)
// Wave32 FP16 WMMA DFlash2 attention (RX 7800 XT gfx1101, STRATA_DFLASH_WMMA=1):
// Stages Q[32][136] and K[32][136] / V^T[128][36] in _Float16 (~24.4 KiB LDS vs ~42 KiB FP32 -> 2x CTA occupancy).
// All 4 Wave32s stay 100% active on S = Q * K^T (2x2 tiles of 16x16x16) and O += P * V (2x8 tiles of 16x16x16)
// via direct __builtin_amdgcn_wmma_f32_16x16x16_f16_w32 (zero rocWMMA dependency).
typedef _Float16 df2_h16 __attribute__((ext_vector_type(16)));
typedef float df2_f8 __attribute__((ext_vector_type(8)));
__device__ __forceinline__ df2_f8 df2_wmma_f16(df2_h16 a, df2_h16 b, df2_f8 c) {
#if STRATA_DF2_WMMA_GFX11
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
    (void) a; (void) b;
    __builtin_trap();
    return c;
#endif
}
__device__ __forceinline__ df2_h16 df2_ld_h16(const _Float16* p) {
    const uint4 a = *reinterpret_cast<const uint4*>(p);
    const uint4 b = *reinterpret_cast<const uint4*>(p + 8);
    struct { uint4 x, y; } t{a, b};
    return __builtin_bit_cast(df2_h16, t);
}

constexpr int AS_H = 136;   // 16-byte aligned FP16 Q/K stride (272 B)
constexpr int VS_H = 40;    // 16-byte aligned FP16 transposed V[d][t] stride (80 B = 32 keys + 8 pad)
constexpr int PS_H = 40;    // 16-byte aligned FP16 P[q][t] stride (80 B = 32 keys + 8 pad)

template<bool HalfQueries>
__global__ void __launch_bounds__(128, 2) attn_part_wmma_gfx11_kernel(
    const float* __restrict__ q, const float* __restrict__ kring, const float* __restrict__ vring,
    const float* __restrict__ kblk, const float* __restrict__ vblk,
    const int32_t* __restrict__ anchor_pos, int ring_slots, int window, float* __restrict__ part,
    const int64_t* __restrict__ tag, const int32_t* __restrict__ epoch_ptr, int nh, int nkv, bool causal) {
#if STRATA_DF2_WMMA_GFX11
    constexpr int q_count = HalfQueries ? 16 : 32;
    __shared__ alignas(16) _Float16 Qs[q_count * AS_H];
    __shared__ alignas(16) union {
        _Float16 Ks[32 * AS_H];
        _Float16 Vt[HD * VS_H];
    } KV;
    __shared__ alignas(16) _Float16 Ps[q_count * PS_H];
    __shared__ alignas(16) float Sc[q_count * 33];
    __shared__ alignas(16) float m_s[q_count], l_s[q_count], corr_s[q_count];
    __shared__ alignas(16) unsigned char kvalid[32];

    const int qgrp = blockIdx.x, n_qgrp = nh >> 2, kvh = qgrp / (n_qgrp / nkv), chunk = blockIdx.y, tid = threadIdx.x;
    const int wave = tid >> 5, lane = tid & 31, l16 = lane & 15, hi = lane >> 4;
    const int s = *anchor_pos;
    const int lo = s - (window - 1) > 0 ? s - (window - 1) : 0;
    const int nctx = s - lo;
    const int nkeys = nctx + kDf2Rows;
    const int k_begin = chunk * kDf2Chunk;
    const int64_t ep = tag != nullptr ? ((int64_t) *epoch_ptr << 32) : 0;
    float* const pbase = part + (((size_t) chunk * n_qgrp + qgrp) * 32) * 130;
    if (k_begin >= nkeys) {
        const float v0 = (tid == 0) ? -INFINITY : 0.0f;
#pragma unroll 4
        for (int r = 0; r < q_count; ++r) pbase[r * 130 + tid] = v0;
        if (tid < 2 * q_count) pbase[(tid >> 1) * 130 + 128 + (tid & 1)] = 0.0f;
        return;
    }
    const float scale = rsqrtf((float) HD);
    for (int i = tid; i < q_count * HD / 4; i += 128) {
        const int a = i >> 5, d4 = i & 31;
        const int row = a >> 2, g = a & 3;
        const float4 v = __ldg(reinterpret_cast<const float4*>(q + ((size_t) row * nh + qgrp * kDf2Gqa + g) * HD + d4 * 4));
        _Float16 h4[4] = {(_Float16) (v.x * scale), (_Float16) (v.y * scale), (_Float16) (v.z * scale), (_Float16) (v.w * scale)};
        *reinterpret_cast<uint2*>(&Qs[a * AS_H + d4 * 4]) = *reinterpret_cast<const uint2*>(h4);
    }
    if (tid < q_count) { m_s[tid] = -INFINITY; l_s[tid] = 0.0f; }

    // Each wave covers 16 queries (q_tile = (wave >> 1) * 16) and 64 output dims (d_base = (wave & 1) * 64, 4 tiles of 16)
    const int q_tile = (wave >> 1) * 16;
    const bool query_wave = !HalfQueries || q_tile == 0;
    const int k_tile = (wave & 1) * 16;
    const int d_base = (wave & 1) * 64;
    df2_f8 O[4];
#pragma unroll
    for (int dt = 0; dt < 4; ++dt) O[dt] = df2_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const int k_end = min(k_begin + kDf2Chunk, nkeys);
    const int fetch_t0 = tid >> 5, fetch_d4 = tid & 31;
    const size_t ring_head_off = (size_t) kvh * ring_slots * HD + fetch_d4 * 4;
    const size_t blk_head_off = (size_t) kvh * HD + fetch_d4 * 4;
    const size_t blk_row_stride = (size_t) nkv * HD;
    const int step4 = (ring_slots > 4) ? 4 : (4 % ring_slots);
    auto fetch = [&](int k0, float4 (&reg)[8], const float* ring, const float* blk) {
        const float* const rbase = ring + ring_head_off;
        const float* const bbase = blk + blk_head_off;
        int slot = (lo + k0 + fetch_t0) % ring_slots;
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int k = k0 + fetch_t0 + u * 4;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (k < nctx) v = __ldg(reinterpret_cast<const float4*>(rbase + (size_t) slot * HD));
            else if (k < nkeys) v = __ldg(reinterpret_cast<const float4*>(bbase + (size_t) (k - nctx) * blk_row_stride));
            reg[u] = v;
            slot += step4;
            if (slot >= ring_slots) slot -= ring_slots;
        }
    };
    float4 kreg[8], vreg[8];
    fetch(k_begin, kreg, kring, kblk);
    for (int k0 = k_begin; k0 < k_end; k0 += 32) {
        STRATA_HIP_LDS_BARRIER();
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = tid + u * 128, t = i >> 5, d4 = i & 31;
            const float4 v = kreg[u];
            _Float16 h4[4] = {(_Float16) v.x, (_Float16) v.y, (_Float16) v.z, (_Float16) v.w};
            *reinterpret_cast<uint2*>(&KV.Ks[t * AS_H + d4 * 4]) = *reinterpret_cast<const uint2*>(h4);
        }
        if (tid < 32) {
            const int k = k0 + tid;
            kvalid[tid] = (tag == nullptr || k >= nctx || k >= nkeys) ? 1 : (tag[(lo + k) % ring_slots] == (ep | (int64_t) (lo + k)) ? 1 : 0);
        }
        fetch(k0, vreg, vring, vblk);
        STRATA_HIP_LDS_BARRIER();

        // S = Q * K^T: keep each live wave's 16x16 tile and all 8 K-steps
        if (query_wave) {
            df2_f8 sc_acc = df2_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int d = 0; d < HD; d += 16) {
                const df2_h16 qa = df2_ld_h16(&Qs[(q_tile + l16) * AS_H + d]);
                const df2_h16 kb = df2_ld_h16(&KV.Ks[(k_tile + l16) * AS_H + d]);
                sc_acc = df2_wmma_f16(qa, kb, sc_acc);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int qi = q_tile + 2 * i + hi;
                const int t = k_tile + l16;
                const int k = k0 + t;
                const int row = qi >> 2;
                bool ok = k < nkeys;
                if (ok && k < nctx) ok = (lo + k) > (s + row - window) && kvalid[t];
                else if (ok) ok = df2_block_key_visible(causal, row, k - nctx);
                Sc[qi * 33 + t] = ok ? sc_acc[i] : -INFINITY;
            }
        }
        STRATA_HIP_LDS_BARRIER();

        // Online softmax: 4 lanes per query, DPP register reduction, writes row-major FP16 Ps[qi][t]
        if (!HalfQueries || tid < 4 * q_count) {
            const int qi = tid >> 2, sub = tid & 3;
            float v[8], tmax = -INFINITY;
#pragma unroll
            for (int u = 0; u < 8; ++u) { v[u] = Sc[qi * 33 + sub * 8 + u]; tmax = fmaxf(tmax, v[u]); }
            tmax = fmaxf(tmax, df2_xmov_f32<1>(tmax));
            tmax = fmaxf(tmax, df2_xmov_f32<2>(tmax));
            const float m_old = m_s[qi];
            const float mn = fmaxf(m_old, tmax);
            const float corr = (m_old == -INFINITY) ? 0.0f : __expf(m_old - mn);
            float psum = 0.0f;
            _Float16 ph[8];
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const float p = v[u] == -INFINITY ? 0.0f : __expf(v[u] - mn);
                ph[u] = (_Float16) p;
                psum += p;
            }
            *reinterpret_cast<uint4*>(&Ps[qi * PS_H + sub * 8]) = *reinterpret_cast<const uint4*>(ph);
            psum += df2_xmov_f32<1>(psum);
            psum += df2_xmov_f32<2>(psum);
            if (sub == 0) { l_s[qi] = l_s[qi] * corr + psum; m_s[qi] = mn; corr_s[qi] = corr; }
        }
        STRATA_HIP_LDS_BARRIER();

        // Stage V transposed as Vt[d][t] so both P[q][0..15] and Vt[d][0..15] are contiguous 32B WMMA fragment loads
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = tid + u * 128, t = i >> 5, d4 = i & 31;
            const float4 v = vreg[u];
            KV.Vt[(d4 * 4 + 0) * VS_H + t] = (_Float16) v.x;
            KV.Vt[(d4 * 4 + 1) * VS_H + t] = (_Float16) v.y;
            KV.Vt[(d4 * 4 + 2) * VS_H + t] = (_Float16) v.z;
            KV.Vt[(d4 * 4 + 3) * VS_H + t] = (_Float16) v.w;
        }
        if (k0 + 32 < k_end) fetch(k0 + 32, kreg, kring, kblk);
        STRATA_HIP_LDS_BARRIER();

        // Rescale O and accumulate O += P * V via 2 K-steps of 16 keys across 4 dim tiles (64 dims/wave)
        if (query_wave) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float cr = corr_s[q_tile + 2 * i + hi];
#pragma unroll
                for (int dt = 0; dt < 4; ++dt) O[dt][i] *= cr;
            }
            const df2_h16 pa0 = df2_ld_h16(&Ps[(q_tile + l16) * PS_H + 0]);
            const df2_h16 pa1 = df2_ld_h16(&Ps[(q_tile + l16) * PS_H + 16]);
#pragma unroll
            for (int dt = 0; dt < 4; ++dt) {
                const df2_h16 vb0 = df2_ld_h16(&KV.Vt[(d_base + dt * 16 + l16) * VS_H + 0]);
                const df2_h16 vb1 = df2_ld_h16(&KV.Vt[(d_base + dt * 16 + l16) * VS_H + 16]);
                O[dt] = df2_wmma_f16(pa0, vb0, O[dt]);
                O[dt] = df2_wmma_f16(pa1, vb1, O[dt]);
            }
        }
    }
    if (tid < q_count) { pbase[tid * 130] = m_s[tid]; pbase[tid * 130 + 1] = l_s[tid]; }
    if (query_wave) {
#pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            const int col = d_base + dt * 16 + l16;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int qi = q_tile + 2 * i + hi;
                pbase[(size_t) qi * 130 + 2 + col] = O[dt][i];
            }
        }
    }
#else
    (void) q; (void) kring; (void) vring; (void) kblk; (void) vblk; (void) anchor_pos;
    (void) ring_slots; (void) window; (void) part; (void) tag; (void) epoch_ptr;
    (void) nh; (void) nkv; (void) causal;
    __builtin_trap();
#endif
}

static bool df2_attn_wmma_enabled() {
    const char* v = std::getenv("STRATA_DFLASH_WMMA");
    if (v != nullptr && v[0] != '\0') {
        if (v[0] == '0') return false;
    } else {
        const char* off11 = std::getenv("STRATA_GFX11_DEFAULTS");
        const char* woff11 = std::getenv("STRATA_GFX11_WMMA_DEFAULTS");
        if ((off11 != nullptr && off11[0] == '0') ||
            (woff11 != nullptr && woff11[0] == '0')) {
            return false;
        }
    }
    const Df2DevicePropsEntry* props = df2_current_device_props();
    return props != nullptr && props->is_gfx11_wmma;
}
#endif  // __HIP_PLATFORM_AMD__

// Clean-room MIT sm_80+ BF16 Tensor Core DFlash2 attention (Ampere RTX 3090 + Blackwell RTX 5090).
// Uses PTX mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 for both S = Q * K^T (all 128 threads active)
// and O = O * corr + P * V, keeping exact FP32 online softmax and full FP32 dynamic range via BF16 operands.
#if !defined(__HIPCC__) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800)
#define STRATA_DF2_TC_SM80 1
#else
#define STRATA_DF2_TC_SM80 0
#endif

#if STRATA_DF2_TC_SM80
__device__ __forceinline__ void df2_mma_bf16_m16n8k16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                      uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

constexpr int AS16 = 136;   // 128 bf16 + 8 pad (16-byte aligned, bank-conflict-free)
constexpr int VS16 = 36;    // 32 bf16 + 4 pad (8-byte aligned)
template<bool GeneralGeometry = false, bool SkipEmpty = false, bool PackedRing = false>
__global__ void __launch_bounds__(128) attn_part_tc_kernel(
    const float* __restrict__ q, const void* __restrict__ kring, const void* __restrict__ vring,
    const float* __restrict__ kblk, const float* __restrict__ vblk,
    const int32_t* __restrict__ anchor_pos, int ring_slots, int window, float* __restrict__ part, int variant,
    const int64_t* __restrict__ tag, const int32_t* __restrict__ epoch_ptr, bool causal, int nh, int nkv) {
#if STRATA_DF2_TC_SM80
    __shared__ alignas(16) uint16_t Qs[32 * AS16];        // 8,704 B
    __shared__ alignas(16) union {
        uint16_t K[32 * AS16];                              // 8,704 B: [t][d]
        uint16_t VT[HD * VS16];                             // 9,216 B: [d][t]
    } kv_s;
    __shared__ alignas(16) uint16_t Ps16[32 * VS16];      // 2,304 B: [qi][t]
    __shared__ alignas(16) float Sc[32 * 33];                           // 4,224 B
    __shared__ alignas(16) float m_s[32], l_s[32], corr_s[32];
    __shared__ alignas(16) unsigned char kvalid[32];

    const int qgrp = blockIdx.x, chunk = blockIdx.y, tid = threadIdx.x;
    const int kvh = GeneralGeometry ? df2_tc_kv_head(qgrp,nh,nkv) : qgrp;
    const int n_qgrp = GeneralGeometry ? nh/kDf2Gqa : kDf2Kv;
    const int query_heads = GeneralGeometry ? nh : 32;
    const int kv_heads = GeneralGeometry ? nkv : kDf2Kv;
    const int warp = tid >> 5, lane = tid & 31;
    const int wq = warp >> 1;      // 0..1: 16 queries each
    const int wk = warp & 1;       // 0..1: 16 keys (S) or 64 dims (PV)
    const int g = lane >> 2;       // 0..7
    const int tig = lane & 3;      // 0..3

    const int s = *anchor_pos;
    const int lo = s - (window - 1) > 0 ? s - (window - 1) : 0;
    const int nctx = s - lo;
    const int nkeys = nctx + kDf2Rows;
    const int k_begin = chunk * kDf2Chunk;
    const int64_t ep = tag != nullptr ? ((int64_t) *epoch_ptr << 32) : 0;
    float* const pbase = part + (((size_t) chunk * n_qgrp + qgrp) * 32) * 130;
    if (k_begin >= nkeys) {
        if constexpr (SkipEmpty) return;
        const float v0 = (tid == 0) ? -INFINITY : 0.0f;
#pragma unroll 4
        for (int r = 0; r < 32; ++r) pbase[r * 130 + tid] = v0;
        if (tid < 64) pbase[(tid >> 1) * 130 + 128 + (tid & 1)] = 0.0f;
        return;
    }

    auto f2bf16x2 = [](float a, float b) -> uint32_t {
        const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
        uint32_t u;
        memcpy(&u, &h, 4);
        return u;
    };

    const float scale = rsqrtf((float) HD);
    for (int i = tid; i < 32 * (HD / 4); i += 128) {
        const int a = i >> 5, d4 = i & 31;
        const int row = a >> 2, gq = a & 3;
        const float4 v = *reinterpret_cast<const float4*>(q + (static_cast<size_t>(df2_tc_query_head_index(row,qgrp,gq,query_heads))) * HD + d4 * 4);
        const uint32_t p0 = f2bf16x2(v.x * scale, v.y * scale);
        const uint32_t p1 = f2bf16x2(v.z * scale, v.w * scale);
        *reinterpret_cast<uint2*>(&Qs[a * AS16 + d4 * 4]) = make_uint2(p0, p1);
    }
    if (tid < 32) { m_s[tid] = -INFINITY; l_s[tid] = 0.0f; }

    float O[8][4];
#pragma unroll
    for (int nd = 0; nd < 8; ++nd) { O[nd][0] = 0.0f; O[nd][1] = 0.0f; O[nd][2] = 0.0f; O[nd][3] = 0.0f; }

    const int k_end = min(k_begin + kDf2Chunk, nkeys);
    const int fetch_t0 = tid >> 5, fetch_d4 = tid & 31;
    const size_t ring_head_off = (size_t) kvh * ring_slots * HD + fetch_d4 * 4;
    const size_t blk_head_off = (size_t) kvh * HD + fetch_d4 * 4;
    const size_t blk_row_stride = (size_t) kv_heads * HD;
    const int step4 = (ring_slots > 4) ? 4 : (4 % ring_slots);
    using FetchReg = typename std::conditional<PackedRing,uint2,float4>::type;
    auto fetch = [&](int k0, FetchReg (&reg)[8], const void* ring, const float* blk,bool values) {
        const float* const bbase = blk + blk_head_off;
        int slot = (lo + k0 + fetch_t0) % ring_slots;
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int k = k0 + fetch_t0 + u * 4;
            if constexpr (PackedRing) {
                uint2 v=make_uint2(0,0);
                if(k < nctx) {
                    const auto* rbase=static_cast<const uint16_t*>(ring)+ring_head_off;
                    v=__ldg(reinterpret_cast<const uint2*>(rbase+(size_t)slot*HD));
                } else if(k < nkeys) {
                    const float4 f=__ldg(reinterpret_cast<const float4*>(bbase+(size_t)(k-nctx)*blk_row_stride));
                    if (values) {
                        const uint16_t a=__bfloat16_as_ushort(__float2bfloat16_rn(f.x));
                        const uint16_t b=__bfloat16_as_ushort(__float2bfloat16_rn(f.y));
                        const uint16_t c=__bfloat16_as_ushort(__float2bfloat16_rn(f.z));
                        const uint16_t d=__bfloat16_as_ushort(__float2bfloat16_rn(f.w));
                        v=make_uint2(uint32_t(a)|(uint32_t(b)<<16),uint32_t(c)|(uint32_t(d)<<16));
                    } else v=make_uint2(f2bf16x2(f.x,f.y),f2bf16x2(f.z,f.w));
                }
                reg[u]=v;
            } else {
                const float* const rbase=static_cast<const float*>(ring)+ring_head_off;
                float4 v=make_float4(0.f,0.f,0.f,0.f);
                if(k < nctx) v=__ldg(reinterpret_cast<const float4*>(rbase+(size_t)slot*HD));
                else if(k < nkeys) v=__ldg(reinterpret_cast<const float4*>(bbase+(size_t)(k-nctx)*blk_row_stride));
                reg[u]=v;
            }
            slot += step4;
            if (slot >= ring_slots) slot -= ring_slots;
        }
    };
    auto put_k = [&](const FetchReg (&reg)[8]) {
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = tid + u * 128, t = i >> 5, d4 = i & 31;
            uint2 packed;
            if constexpr (PackedRing) packed=reg[u];
            else packed=make_uint2(f2bf16x2(reg[u].x,reg[u].y),f2bf16x2(reg[u].z,reg[u].w));
            *reinterpret_cast<uint2*>(&kv_s.K[t * AS16 + d4 * 4]) = packed;
        }
    };
    auto put_vt = [&](const FetchReg (&reg)[8]) {
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int i = tid + u * 128, t = i >> 5, d4 = i & 31;
            const int d0 = d4 * 4;
            uint16_t u0,u1,u2,u3;
            if constexpr (PackedRing) {
                u0=uint16_t(reg[u].x); u1=uint16_t(reg[u].x>>16);
                u2=uint16_t(reg[u].y); u3=uint16_t(reg[u].y>>16);
            } else {
                u0=__bfloat16_as_ushort(__float2bfloat16_rn(reg[u].x));
                u1=__bfloat16_as_ushort(__float2bfloat16_rn(reg[u].y));
                u2=__bfloat16_as_ushort(__float2bfloat16_rn(reg[u].z));
                u3=__bfloat16_as_ushort(__float2bfloat16_rn(reg[u].w));
            }
            kv_s.VT[(d0 + 0) * VS16 + t] = u0;
            kv_s.VT[(d0 + 1) * VS16 + t] = u1;
            kv_s.VT[(d0 + 2) * VS16 + t] = u2;
            kv_s.VT[(d0 + 3) * VS16 + t] = u3;
        }
    };

    FetchReg kreg[8],vreg[8];
    fetch(k_begin,kreg,kring,kblk,false);

    for (int k0 = k_begin; k0 < k_end; k0 += 32) {
        __syncthreads();
        put_k(kreg);
        if (tid < 32) {
            const int k = k0 + tid;
            kvalid[tid] = (tag == nullptr || k >= nctx || k >= nkeys) ? 1 : (tag[(lo + k) % ring_slots] == (ep | (int64_t) (lo + k)) ? 1 : 0);
        }
        fetch(k0,vreg,vring,vblk,true);
        __syncthreads();

        // Stage 1: S = Q * K^T (32 x 32 over HD=128) via BF16 Tensor Cores (all 4 warps active!).
        float sc0[4] = {0.f, 0.f, 0.f, 0.f};
        float sc1[4] = {0.f, 0.f, 0.f, 0.f};
        const int q0 = wq * 16;
        const int kb0 = wk * 16;
        if (!(variant & 1)) {
#pragma unroll
            for (int d = 0; d < HD; d += 16) {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&Qs[(q0 + g) * AS16 + d + 2 * tig]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&Qs[(q0 + g + 8) * AS16 + d + 2 * tig]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&Qs[(q0 + g) * AS16 + d + 8 + 2 * tig]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&Qs[(q0 + g + 8) * AS16 + d + 8 + 2 * tig]);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&kv_s.K[(kb0 + g) * AS16 + d + 2 * tig]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&kv_s.K[(kb0 + g) * AS16 + d + 8 + 2 * tig]);
                df2_mma_bf16_m16n8k16(sc0, a0, a1, a2, a3, b0, b1);
                const uint32_t b2 = *reinterpret_cast<const uint32_t*>(&kv_s.K[(kb0 + 8 + g) * AS16 + d + 2 * tig]);
                const uint32_t b3 = *reinterpret_cast<const uint32_t*>(&kv_s.K[(kb0 + 8 + g) * AS16 + d + 8 + 2 * tig]);
                df2_mma_bf16_m16n8k16(sc1, a0, a1, a2, a3, b2, b3);
            }
        }
        auto store_sc = [&](int qi, int t, float val) {
            const int k = k0 + t, row = qi >> 2;
            bool ok = k < nkeys;
            if (ok && k < nctx) ok = (lo + k) > (s + row - window) && kvalid[t];
            else if (ok) ok = df2_block_key_visible(causal, row, k - nctx);
            Sc[qi * 33 + t] = ok ? val : -INFINITY;
        };
        store_sc(q0 + g,     kb0 + 2 * tig,     sc0[0]);
        store_sc(q0 + g,     kb0 + 2 * tig + 1, sc0[1]);
        store_sc(q0 + g + 8, kb0 + 2 * tig,     sc0[2]);
        store_sc(q0 + g + 8, kb0 + 2 * tig + 1, sc0[3]);
        store_sc(q0 + g,     kb0 + 8 + 2 * tig,     sc1[0]);
        store_sc(q0 + g,     kb0 + 8 + 2 * tig + 1, sc1[1]);
        store_sc(q0 + g + 8, kb0 + 8 + 2 * tig,     sc1[2]);
        store_sc(q0 + g + 8, kb0 + 8 + 2 * tig + 1, sc1[3]);
        __syncthreads();

        // Stage 2: Exact FP32 online softmax -> write Ps16[qi][t] as BF16.
        {
            const int qi = tid >> 2, sub = tid & 3;
            float v[8], tmax = -INFINITY;
#pragma unroll
            for (int u = 0; u < 8; ++u) { v[u] = Sc[qi * 33 + sub * 8 + u]; tmax = fmaxf(tmax, v[u]); }
            tmax = fmaxf(tmax, df2_xmov_f32<1>(tmax));
            tmax = fmaxf(tmax, df2_xmov_f32<2>(tmax));
            const float m_old = m_s[qi];
            const float mn = fmaxf(m_old, tmax);
            const float corr = (m_old == -INFINITY) ? 0.0f : __expf(m_old - mn);
            float psum = 0.0f;
            float pf[8];
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const float p = v[u] == -INFINITY ? 0.0f : __expf(v[u] - mn);
                pf[u] = p;
                psum += p;
            }
            uint32_t* pdst = reinterpret_cast<uint32_t*>(&Ps16[qi * VS16 + sub * 8]);
            pdst[0] = f2bf16x2(pf[0], pf[1]);
            pdst[1] = f2bf16x2(pf[2], pf[3]);
            pdst[2] = f2bf16x2(pf[4], pf[5]);
            pdst[3] = f2bf16x2(pf[6], pf[7]);
            psum += df2_xmov_f32<1>(psum);
            psum += df2_xmov_f32<2>(psum);
            if (sub == 0) { l_s[qi] = l_s[qi] * corr + psum; m_s[qi] = mn; corr_s[qi] = corr; }
        }
        __syncthreads();

        // Stage 3: Transpose-store V into kv_s.VT, prefetch next K, run O = O*corr + P * V via BF16 TC!
        put_vt(vreg);
        if (k0 + 32 < k_end) fetch(k0+32,kreg,kring,kblk,false);
        __syncthreads();

        const float cr0 = corr_s[q0 + g];
        const float cr1 = corr_s[q0 + g + 8];
#pragma unroll
        for (int nd = 0; nd < 8; ++nd) {
            O[nd][0] *= cr0; O[nd][1] *= cr0;
            O[nd][2] *= cr1; O[nd][3] *= cr1;
        }
        if (!(variant & 2)) {
            const int d_base = wk * 64;
#pragma unroll
            for (int t = 0; t < 32; t += 16) {
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&Ps16[(q0 + g) * VS16 + t + 2 * tig]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&Ps16[(q0 + g + 8) * VS16 + t + 2 * tig]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&Ps16[(q0 + g) * VS16 + t + 8 + 2 * tig]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&Ps16[(q0 + g + 8) * VS16 + t + 8 + 2 * tig]);
#pragma unroll
                for (int nd = 0; nd < 8; ++nd) {
                    const int d_row = d_base + nd * 8 + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&kv_s.VT[d_row * VS16 + t + 2 * tig]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&kv_s.VT[d_row * VS16 + t + 8 + 2 * tig]);
                    df2_mma_bf16_m16n8k16(O[nd], a0, a1, a2, a3, b0, b1);
                }
            }
        }
    }

    if (tid < 32) { pbase[tid * 130] = m_s[tid]; pbase[tid * 130 + 1] = l_s[tid]; }
    const int q0 = wq * 16;
    const int d_base = wk * 64;
#pragma unroll
    for (int nd = 0; nd < 8; ++nd) {
        const int d_off = 2 + d_base + nd * 8 + 2 * tig;
        *reinterpret_cast<float2*>(pbase + (size_t) (q0 + g) * 130 + d_off) = make_float2(O[nd][0], O[nd][1]);
        *reinterpret_cast<float2*>(pbase + (size_t) (q0 + g + 8) * 130 + d_off) = make_float2(O[nd][2], O[nd][3]);
    }
#else
    (void) q; (void) kring; (void) vring; (void) kblk; (void) vblk; (void) anchor_pos;
    (void) ring_slots; (void) window; (void) part; (void) variant; (void) tag; (void) epoch_ptr;
#endif
}
__device__ __forceinline__ void quant_block(float v, int blk, int col, int K, int8_t* __restrict__ xq, float* __restrict__ xd);

#if defined(__HIP_PLATFORM_AMD__)
#define STRATA_DF2_MERGE_BOUNDS __launch_bounds__(HD, 4)
#else
#define STRATA_DF2_MERGE_BOUNDS __launch_bounds__(HD)
#endif
template<bool Prefix, bool SkipEmpty = false>
__global__ void STRATA_DF2_MERGE_BOUNDS attn_merge_kernel(const float* __restrict__ part, int8_t* __restrict__ xq, float* __restrict__ xd, int nh,
                                                         const int32_t* anchor_pos,int window) {
    const int a = blockIdx.x;                      // qgrp * 32 + qi
    const int qgrp = Prefix ? (int) blockIdx.y : a >> 5;
    const int qi = Prefix ? a : a & 31, d = threadIdx.x, n_qgrp = nh >> 2;
    const size_t chunk_stride = (size_t) n_qgrp * 32 * 130;
    const float* const p0 = part + ((size_t) qgrp * 32 + qi) * 130;
    const int live = SkipEmpty ? df2_live_attention_chunks(*anchor_pos,window) : kDf2MaxChunks;
    float mcs[kDf2MaxChunks];
    float M = -INFINITY;
#pragma unroll
    for (int c = 0; c < kDf2MaxChunks; ++c) {
        if constexpr (SkipEmpty) { if (c>=live) break; }
        const float mc = __ldg(p0 + (size_t) c * chunk_stride);
        mcs[c] = mc;
        M = fmaxf(M, mc);
    }
    float L = 0.0f, o = 0.0f;
#pragma unroll
    for (int c = 0; c < kDf2MaxChunks; ++c) {
        if constexpr (SkipEmpty) { if (c>=live) break; }
        const float mc = mcs[c];
        if (mc == -INFINITY) continue;
        const float* p = p0 + (size_t) c * chunk_stride;
        const float w = __expf(mc - M);
        L += __ldg(p + 1) * w;
        o = fmaf(__ldg(p + 2 + d), w, o);
    }
    const int row = qi >> 2, g = qi & 3;
    quant_block(L > 0.0f ? o / L : 0.0f, (qgrp * kDf2Gqa + g) * (HD / 32) + (d >> 5), row, nh * HD, xq, xd);
}

// ---- Q8 GEMM for up to 8 activation columns (the drafter's matrices)
//
// Weights are TILED (df2_q8_tile makes them from GGUF Q8_0 blocks): a group of 8 rows is one unit; per 512 values of the reduction axis (a "step",
// 16 Q8 blocks) the group stores the 8 rows' 512 int8 one after the other (4 KB), so a warp that works on a group reads 4 KB contiguous per step
// (lane = block * 2 + half: one 16-byte load per row).  The fp16 block scales follow all the int8 of the matrix, in the same tile order (8 rows x 16
// blocks = 256 bytes a step).  Activations: x_q (int8 [col][n_in]) and x_d (float [col][n_in / 32]); a column's 512 bytes of a step are contiguous.
struct Df2Seg { const int8_t* q; const __half* d; float* y; int n_out; int row0; };
struct Df2Segs { Df2Seg s[3]; int n; };

// The matrix a warp's rows belong to.  Constant indices only: a loop over segs.s[si] makes the by-value parameter struct live in local memory (STACK 104 in the spill guard).
__device__ __forceinline__ Df2Seg df2_pick(const Df2Segs& segs, int row_g) {
    Df2Seg sg = segs.s[0];
    if (segs.n > 1 && row_g >= segs.s[1].row0) sg = segs.s[1];
    if (segs.n > 2 && row_g >= segs.s[2].row0) sg = segs.s[2];
    return sg;
}

template <int R, bool Q4, bool COMPUTE, int UNR>
__device__ __forceinline__ void df2_gemm_core(
        const Df2Seg& sg, int row0, int sub, int lane,
        const int8_t* __restrict__ xq, const float* __restrict__ xd, int n_in, int ncols) {
    const int nb = n_in >> 5, steps = nb >> 4;
    const int half_lane = lane >> 1;
    const size_t xq_col_stride = (size_t) (n_in >> 4);
    const __half* wd = sg.d + (size_t) row0 * nb + half_lane + sub * R * 16;
    const float* xd_lane = xd + half_lane;
    const int4* xv = reinterpret_cast<const int4*>(xq) + lane;
    const int4* wq8 = Q4 ? nullptr : (reinterpret_cast<const int4*>(sg.q + (size_t) row0 * n_in) + lane + sub * R * 32);
    const uint2* wq4 = Q4 ? (reinterpret_cast<const uint2*>(sg.q + (size_t) row0 * (n_in >> 1)) + lane + sub * R * 32) : nullptr;
    float acc[R][8];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int c = 0; c < 8; ++c) acc[r][c] = 0.0f;
#pragma unroll UNR
    for (int st = 0; st < steps; ++st) {
        const size_t st_w_off = (size_t) st * 256;
        const size_t st_d_off = (size_t) st * 128;
        int4 w[R];
        float dw[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if constexpr (Q4) {
                const uint2 raw = df2_nt_load_uint2(wq4 + st_w_off + r * 32);   // 8 rows x 32 lanes x 8 bytes = 2 KB a step
                w[r] = make_int4((int) (raw.x & 0x0F0F0F0Fu), (int) ((raw.x >> 4) & 0x0F0F0F0Fu),
                                 (int) (raw.y & 0x0F0F0F0Fu), (int) ((raw.y >> 4) & 0x0F0F0F0Fu));
            } else {
                w[r] = df2_nt_load_int4(wq8 + st_w_off + r * 32);
            }
            dw[r] = df2_nt_load_half_f32(wd + st_d_off + r * 16);
        }
        if constexpr (!COMPUTE) {   // bench only: the same loads, almost no arithmetic
            for (int r = 0; r < R; ++r) acc[r][0] += (float) (w[r].x ^ w[r].y ^ w[r].z ^ w[r].w) * dw[r];
            continue;
        }
        const float* xd_st = xd_lane + (size_t) st * 16;
        const int4* xv_st = xv + (size_t) st * 32;
        float xs[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            if (c >= ncols) break;
            xs[c] = __ldg(xd_st + (size_t) c * nb);
        }
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            if (c >= ncols) break;
            const int4 x = __ldg(xv_st + (size_t) c * xq_col_stride);
            int xsum = 0;
            if constexpr (Q4) {
                xsum = STRATA_DP4A(0x01010101, x.x, 0);
                xsum = STRATA_DP4A(0x01010101, x.y, xsum);
                xsum = STRATA_DP4A(0x01010101, x.z, xsum);
                xsum = STRATA_DP4A(0x01010101, x.w, xsum);
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                int isum = STRATA_DP4A(w[r].x, x.x, 0);
                isum = STRATA_DP4A(w[r].y, x.y, isum);
                isum = STRATA_DP4A(w[r].z, x.z, isum);
                isum = STRATA_DP4A(w[r].w, x.w, isum);
                const float dot = Q4 ? (float) (isum - 8 * xsum) : (float) isum;
                acc[r][c] = fmaf(dw[r] * xs[c], dot, acc[r][c]);
            }
        }
    }
    df2_reduce_store_cols<R>(acc, lane, ncols, sg, row0 + sub * R);
}

template <int WARPS, bool COMPUTE, int UNR = 2>
__global__ void __launch_bounds__(WARPS * 32) gemm8_kernel(Df2Segs segs, const int8_t* __restrict__ xq, const float* __restrict__ xd, int n_in, int ncols) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row_g = (blockIdx.x * WARPS + warp) << 3;
    const Df2Seg sg = df2_pick(segs, row_g);
    df2_gemm_core<8, false, COMPUTE, UNR>(sg, row_g - sg.row0, 0, lane, xq, xd, n_in, ncols);
}

// The same GEMM with R rows a warp instead of 8 (R = 4, 2, 1): a group of 8 rows is shared by 8 / R warps, bitwise identical to gemm8_kernel.
template <int WARPS, int R, int UNR>
__global__ void __launch_bounds__(WARPS * 32) gemm_rows_kernel(Df2Segs segs, const int8_t* __restrict__ xq, const float* __restrict__ xd, int n_in, int ncols) {
    constexpr int SUBS = 8 / R;
    static_assert((SUBS & (SUBS - 1)) == 0 && SUBS > 0, "R must divide 8");
    constexpr int SUB_SHIFT = (SUBS == 1) ? 0 : (SUBS == 2) ? 1 : (SUBS == 4) ? 2 : 3;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int wi = blockIdx.x * WARPS + warp;
    const int row_g = (wi >> SUB_SHIFT) << 3, sub = wi & (SUBS - 1);
    const Df2Seg sg = df2_pick(segs, row_g);
    df2_gemm_core<R, false, true, UNR>(sg, row_g - sg.row0, sub, lane, xq, xd, n_in, ncols);
}

// ---- Q4_0 variant of the same GEMM (opt-in drafter pack, dtype "q4_0"; a weight is 4 bits, the activations stay int8).
template <int WARPS, int UNR = 2>
__global__ void __launch_bounds__(WARPS * 32) gemm4_kernel(Df2Segs segs, const int8_t* __restrict__ xq, const float* __restrict__ xd, int n_in, int ncols) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row_g = (blockIdx.x * WARPS + warp) << 3;
    const Df2Seg sg = df2_pick(segs, row_g);
    df2_gemm_core<8, true, true, UNR>(sg, row_g - sg.row0, 0, lane, xq, xd, n_in, ncols);
}

// The Q4_0 GEMM with R rows a warp (R = 4, 2, 1) instead of 8, bitwise identical to gemm4_kernel.
template <int WARPS, int R, int UNR>
__global__ void __launch_bounds__(WARPS * 32) gemm4_rows_kernel(Df2Segs segs, const int8_t* __restrict__ xq, const float* __restrict__ xd, int n_in, int ncols) {
    constexpr int SUBS = 8 / R;
    static_assert((SUBS & (SUBS - 1)) == 0 && SUBS > 0, "R must divide 8");
    constexpr int SUB_SHIFT = (SUBS == 1) ? 0 : (SUBS == 2) ? 1 : (SUBS == 4) ? 2 : 3;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int wi = blockIdx.x * WARPS + warp;
    const int row_g = (wi >> SUB_SHIFT) << 3, sub = wi & (SUBS - 1);
    const Df2Seg sg = df2_pick(segs, row_g);
    df2_gemm_core<R, true, true, UNR>(sg, row_g - sg.row0, sub, lane, xq, xd, n_in, ncols);
}

#if defined(__HIPCC__) && defined(__linux__)
// One workgroup Y slice replaces one 8-column HIP launch. Do not change
// K order, wave reductions, or introduce a larger per-thread accumulator.
template<bool Q4, int W, int R, int UNR>
__global__ void __launch_bounds__(W * 32) swift_context_grid_kernel(
        Df2Segs segs, const int8_t* __restrict__ xq, const float* __restrict__ xd, int in, int cols) {
    constexpr int subs = 8 / R;
    const int wi = blockIdx.x * W + (threadIdx.x >> 5);
    const int row = wi / subs * 8;
    Df2Seg sg = df2_pick(segs, row);
    const auto t = df2_swift_grid_tile(blockIdx.y, cols, in, sg.n_out);
    sg.y += t.y;
    df2_gemm_core<R,Q4,true,UNR>(sg, row - sg.row0, wi % subs, threadIdx.x & 31,
                                xq + t.q, xd + t.d, in, t.cols);
}

__global__ void __launch_bounds__(64) swift_iota_rope_kernel(
        int32_t* __restrict__ pos, int32_t pos0, const double* __restrict__ inv, float* __restrict__ table) {
    const int row = blockIdx.x, i = threadIdx.x, p = pos0 + row;
    if (!i) pos[row] = p;
    df2_rope_write_cos_sin_f32(inv[i], p, table, row, i);
}
#endif
