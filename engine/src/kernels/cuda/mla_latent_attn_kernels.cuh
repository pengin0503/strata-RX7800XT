#pragma once
// Split part of mla_latent_attn.cu: device helpers and MLA attention kernels.
// Included inside namespace strata::kernels { namespace { ... } } in mla_latent_attn.cu.

// ---- shared device helpers
__device__ __forceinline__ void mla_lds_barrier() {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__))
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_waitcnt(0x7 | (0x3f << 10));  // gfx11 simm16: lgkmcnt(0) only
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ int n_kv_of(const DevArgs& a, int t) {
    int n;
    if (a.n_kv_dev) n = __ldg(a.n_kv_dev + static_cast<int64_t>(t) * a.n_kv_dev_stride);
    else if (a.n_kv > 0) n = a.n_kv;
    else n = (a.kv_base_dev ? __ldg(a.kv_base_dev) : a.kv_base) + t + 1;
    if (a.nkv_cap) n = min(n, __ldg(a.q_pos + t) + 1);
    return n;
}

// physical cache row of dense slot / list entry `idx` for token t, or -1 when it is not visible
__device__ __forceinline__ int resolve_row(const DevArgs& a, int t, int nkv, int qpos, int idx, int end_idx) {
    if (idx >= end_idx) return -1;
    int slot = idx;
    if (a.sel) {
        slot = __ldg(a.sel + static_cast<int64_t>(t) * a.sel_tok + idx);
        if (slot < 0) return -1;
    }
    if (slot >= nkv) return -1;
    if (a.sel_mask && !((__ldg(a.sel_mask + static_cast<int64_t>(t) * a.mask_words + (slot >> 5)) >> (slot & 31)) & 1u)) return -1;
    if (a.kv_pos) {
        const int p = __ldg(a.kv_pos + slot);
        if (p > qpos) return -1;
        if (a.window > 0 && qpos - p >= a.window) return -1;
    }
    if (a.page_table) {
        const int pg = slot / a.page_size;
        return __ldg(a.page_table + static_cast<int64_t>(t) * a.pt_tok + pg) * a.page_size + (slot - pg * a.page_size);
    }
    return slot;
}

// same, over any row resolver (the pre-resolved shared-memory table or the global-memory path)
template <class F>
__device__ __forceinline__ bool unit_any_f(const DevArgs& a, F&& rowfn, int u0, int lane) {
    if (a.sel || !(a.kv_pos || a.sel_mask)) return true;
    const int p0 = rowfn(u0 + lane), p1 = rowfn(u0 + 32 + lane);
    return __ballot_sync(0xffffffffu, (p0 >= 0) | (p1 >= 0)) != 0u;
}

// multiplier that turns the unnormalised accumulator (relative to chunk max m, denominator l) into the final value, with an optional sink
__device__ __forceinline__ float final_mult(float m, float l, const float* sinks, int h) {
    if (sinks) {
        const float sk = __ldg(sinks + h);
        const float m2 = fmaxf(m, sk);
        const float f = (m == neg_inf()) ? 0.0f : expf(m - m2);
        const float sf = (sk == neg_inf()) ? 0.0f : expf(sk - m2);
        const float denom = l * f + sf;
        return denom > 0.0f ? f / denom : 0.0f;
    }
    return l > 0.0f ? 1.0f / l : 0.0f;
}

template <int O>
__device__ __forceinline__ float mla_shfl_xor(float v) {
#if defined(__HIP_PLATFORM_AMD__) && defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE == 32
    const int x = __float_as_int(v);
    if constexpr (O == 16) {
        return __int_as_float(__builtin_amdgcn_permlanex16(x, x, 0x76543210u, 0xfedcba98u, false, false));
    } else if constexpr (O == 1 || O == 2 || O == 4 || O == 8) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || \
    defined(__gfx1200__) || defined(__gfx1201__)
        return __int_as_float(__builtin_amdgcn_mov_dpp(x, 0x160 | O, 0xF, 0xF, false));
#else
        return __int_as_float(__builtin_amdgcn_ds_swizzle(x, 0x8000 | (O << 10) | 0x1F));
#endif
    } else {
        return __shfl_xor(v, O);
    }
#elif defined(__HIP_PLATFORM_AMD__)
    return __shfl_xor(v, O);
#else
    return __shfl_xor_sync(0xffffffffu, v, O);
#endif
}

// butterfly reduce-scatter
template <int N, int MASK> struct Rs {
    static __device__ __forceinline__ void run(float* v, int lane) {
        constexpr int H2 = N / 2;
        const bool hi = (lane & MASK) != 0;
#pragma unroll
        for (int i = 0; i < H2; ++i) {
            const float send = hi ? v[i] : v[i + H2];
            const float keep = hi ? v[i + H2] : v[i];
            v[i] = keep + mla_shfl_xor<MASK>(send);
        }
        Rs<H2, MASK / 2>::run(v, lane);
    }
};
template <int MASK> struct Rs<1, MASK> {
    static __device__ __forceinline__ void run(float* v, int lane) {
        v[0] += mla_shfl_xor<MASK>(v[0]);
        Rs<1, MASK / 2>::run(v, lane);
    }
};
template <> struct Rs<1, 0> {
    static __device__ __forceinline__ void run(float*, int) {}
};

// ---- tile loaders (global -> regs -> fp32 smem)
// A tile is 16 slots x 576 values.  `prow` holds the 16 physical rows (-1 = invalid: zero filled so 0 * p never meets garbage).
template <int CT, int CS = kW> struct Loader;

template <int CS> struct Loader<0, CS> {  // f32
    static constexpr int NU = 9;  // 16 * 144 float4 / 256 threads
    float4 r[NU];
    int old_below = 0;            // study switch (a.lat_old): rows below this come from the second cache
    __device__ __forceinline__ void issue(const DevArgs& a, const int* prow, int tid) {
#pragma unroll
        for (int u = 0; u < NU; ++u) {
            const int idx = tid + kThreads * u, key = idx / 144, c = idx - key * 144, pr = prow[key];
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (pr >= 0) {
                const float* src;
                const void* lb = pr < old_below ? a.lat_old : a.lat;
                if (c < 128) src = static_cast<const float*>(lb) + static_cast<int64_t>(pr) * a.lat_stride + c * 4;
                else if (a.pe) src = static_cast<const float*>(a.pe) + static_cast<int64_t>(pr) * a.pe_stride + (c - 128) * 4;
                else src = static_cast<const float*>(lb) + static_cast<int64_t>(pr) * a.lat_stride + kR + (c - 128) * 4;
                v = __ldg(reinterpret_cast<const float4*>(src));
            }
            r[u] = v;
        }
    }
    __device__ __forceinline__ void commit(float* Cs, int tid) {
#pragma unroll
        for (int u = 0; u < NU; ++u) {
            const int idx = tid + kThreads * u, key = idx / 144, c = idx - key * 144;
            *reinterpret_cast<float4*>(Cs + key * CS + c * 4) = r[u];
        }
    }
};

template <int CS> struct Loader<1, CS> {  // f16
    static constexpr int NU = 5;  // 16 * 72 uint4 / 256 threads (4.5)
    uint4 r[NU];
    __device__ __forceinline__ void issue(const DevArgs& a, const int* prow, int tid) {
#pragma unroll
        for (int u = 0; u < NU; ++u) {
            const int idx = tid + kThreads * u;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (idx < kBN * 72) {
                const int key = idx / 72, c = idx - key * 72, pr = prow[key];
                if (pr >= 0) {
                    const __half* src;
                    if (c < 64) src = static_cast<const __half*>(a.lat) + static_cast<int64_t>(pr) * a.lat_stride + c * 8;
                    else if (a.pe) src = static_cast<const __half*>(a.pe) + static_cast<int64_t>(pr) * a.pe_stride + (c - 64) * 8;
                    else src = static_cast<const __half*>(a.lat) + static_cast<int64_t>(pr) * a.lat_stride + kR + (c - 64) * 8;
                    v = __ldg(reinterpret_cast<const uint4*>(src));
                }
            }
            r[u] = v;
        }
    }
    __device__ __forceinline__ void commit_raw(__half* Cs, int tid) {  // tensor-core path: keep the fp16 rows as they are
#pragma unroll
        for (int u = 0; u < NU; ++u) {
            const int idx = tid + kThreads * u;
            if (idx < kBN * 72) {
                const int key = idx / 72, c = idx - key * 72;
                *reinterpret_cast<uint4*>(Cs + key * CS + c * 8) = r[u];
            }
        }
    }
    __device__ __forceinline__ void commit(float* Cs, int tid) {
#pragma unroll
        for (int u = 0; u < NU; ++u) {
            const int idx = tid + kThreads * u;
            if (idx < kBN * 72) {
                const int key = idx / 72, c = idx - key * 72;
                const uint4 v = r[u];
                const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x)), f1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y)),
                             f2 = __half22float2(*reinterpret_cast<const __half2*>(&v.z)), f3 = __half22float2(*reinterpret_cast<const __half2*>(&v.w));
                float4* dst = reinterpret_cast<float4*>(Cs + key * CS + c * 8);
                dst[0] = make_float4(f0.x, f0.y, f1.x, f1.y);
                dst[1] = make_float4(f2.x, f2.y, f3.x, f3.y);
            }
        }
    }
};

__device__ __forceinline__ float q8_at(uint32_t w, int i, float sc) { return static_cast<float>(static_cast<int8_t>((w >> (8 * i)) & 0xffu)) * sc; }

template <int CS> struct Loader<2, CS> {  // Q8_0 latent (int8 + f16 scale per 32) with f16 k_pe
    static constexpr int NU = 2;  // 16 keys * 24 units (16 q8 blocks + 8 pe uint4) / 256 threads (1.5)
    uint4 q0[NU], q1[NU];
    float sc[NU];
    __device__ __forceinline__ void issue(const DevArgs& a, const int* prow, int tid) {
#pragma unroll
        for (int u = 0; u < NU; ++u) {
            const int idx = tid + kThreads * u;
            uint4 v0 = make_uint4(0, 0, 0, 0), v1 = v0;
            float s = 0.0f;
            if (idx < kBN * 24) {
                const int key = idx / 24, c = idx - key * 24, pr = prow[key];
                if (pr >= 0) {
                    if (c < 16) {
                        const int8_t* src = static_cast<const int8_t*>(a.lat) + static_cast<int64_t>(pr) * a.lat_stride + c * 32;
                        v0 = __ldg(reinterpret_cast<const uint4*>(src));
                        v1 = __ldg(reinterpret_cast<const uint4*>(src) + 1);
                        s = __half2float(__ldg(static_cast<const __half*>(a.scales) + static_cast<int64_t>(pr) * a.scale_stride + c));
                    } else {
                        v0 = __ldg(reinterpret_cast<const uint4*>(static_cast<const __half*>(a.pe) + static_cast<int64_t>(pr) * a.pe_stride + (c - 16) * 8));
                    }
                }
            }
            q0[u] = v0; q1[u] = v1; sc[u] = s;
        }
    }
    __device__ __forceinline__ void commit_half(__half* Cs, int tid) {  // one fp16 plane: value = fp16(int8 * scale)
#pragma unroll
        for (int u = 0; u < NU; ++u) {
            const int idx = tid + kThreads * u;
            if (idx < kBN * 24) {
                const int key = idx / 24, c = idx - key * 24;
                if (c < 16) {
                    uint4* dst = reinterpret_cast<uint4*>(Cs + key * CS + c * 32);
                    const float s = sc[u];
                    const uint32_t w[8] = {q0[u].x, q0[u].y, q0[u].z, q0[u].w, q1[u].x, q1[u].y, q1[u].z, q1[u].w};
                    const __half2 s2 = __half2half2(__float2half_rn(s)), bias = __float2half2_rn(1152.0f);
                    auto dq2 = [&](uint32_t u, uint32_t sel_cuda, uint32_t sel_amd) {   // two bytes of u (already + 128) -> half2 (x0 * s, x1 * s)
#if defined(__HIP_DEVICE_COMPILE__)
                        (void) sel_cuda;
                        const uint32_t hb = __builtin_amdgcn_perm(u, 0x64646464u, sel_amd);
#else
                        (void) sel_amd;
                        const uint32_t hb = __byte_perm(u, 0x64646464u, sel_cuda);   // 0x64 b1 0x64 b0: halves 1024 + b0, 1024 + b1
#endif
                        const __half2 v = __hsub2(*reinterpret_cast<const __half2*>(&hb), bias);
                        const __half2 r = __hmul2(v, s2);
                        return *reinterpret_cast<const uint32_t*>(&r);
                    };
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const uint32_t x = w[2 * j] ^ 0x80808080u, y = w[2 * j + 1] ^ 0x80808080u;
                        uint4 o;
                        o.x = dq2(x, 0x5140u, 0x01050004u); o.y = dq2(x, 0x5342u, 0x03070206u);
                        o.z = dq2(y, 0x5140u, 0x01050004u); o.w = dq2(y, 0x5342u, 0x03070206u);
                        dst[j] = o;
                    }
                } else {
                    *reinterpret_cast<uint4*>(Cs + key * CS + kR + (c - 16) * 8) = q0[u];   // the rope key is fp16 already
                }
            }
        }
    }
    __device__ __forceinline__ void commit(float* Cs, int tid) {
#pragma unroll
        for (int u = 0; u < NU; ++u) {
            const int idx = tid + kThreads * u;
            if (idx < kBN * 24) {
                const int key = idx / 24, c = idx - key * 24;
                if (c < 16) {
                    float4* dst = reinterpret_cast<float4*>(Cs + key * CS + c * 32);
                    const float s = sc[u];
                    const uint32_t w[8] = {q0[u].x, q0[u].y, q0[u].z, q0[u].w, q1[u].x, q1[u].y, q1[u].z, q1[u].w};
#pragma unroll
                    for (int i = 0; i < 8; ++i) dst[i] = make_float4(q8_at(w[i], 0, s), q8_at(w[i], 1, s), q8_at(w[i], 2, s), q8_at(w[i], 3, s));
                } else {
                    const uint4 v = q0[u];
                    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x)), f1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y)),
                                 f2 = __half22float2(*reinterpret_cast<const __half2*>(&v.z)), f3 = __half22float2(*reinterpret_cast<const __half2*>(&v.w));
                    float4* dst = reinterpret_cast<float4*>(Cs + key * CS + kR + (c - 16) * 8);
                    dst[0] = make_float4(f0.x, f0.y, f1.x, f1.y);
                    dst[1] = make_float4(f2.x, f2.y, f3.x, f3.y);
                }
            }
        }
    }
};

// ---- fast fp32 kernel
constexpr size_t fast_smem_bytes(int rm) {
    return (static_cast<size_t>(rm) * kW + static_cast<size_t>(kBN) * kW + static_cast<size_t>(rm) * kBN * 2 + rm) * 4 + 2 * kBN * 4 + 20 + kPreCap * 4;
}

template <int RM, int SR, int CT>
__global__ void __launch_bounds__(kThreads) mla_fast_kernel(const DevArgs a) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    float* Qs = reinterpret_cast<float*>(smem_raw);   // [RM][kW]
    float* Cs = Qs + RM * kW;                         // [16][kW]
    float* Ss = Cs + kBN * kW;                        // [RM][16] scores; reused at the end for (l, m)
    float* Ps = Ss + RM * kBN;                        // [16][RM] probabilities
    float* Corr = Ps + kBN * RM;                      // [RM]
    int* Prow = reinterpret_cast<int*>(Corr + RM);    // [2][16]
    int* Pany = Prow + 2 * kBN;                       // [2] does the tile have a visible row
    int* Pnext = Pany + 2;                            // [3] next tile index of the two buffers, [2] the first tile
    int* PreRow = Pnext + 3;                          // [kPreCap] pre-resolved rows of the whole block
    constexpr int RP = RM / 4;                        // rows per thread in the PV phase
    constexpr int NV = SR * 4;                        // values per lane in the score phase

    pdl_wait();
    const int t = blockIdx.x, hb = blockIdx.y, s = blockIdx.z;   // token fastest: the blocks of a verify batch that read the same chunk of the cache are neighbours in the launch order and share it through L2
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const int h0 = hb * RM;
    const int nkv = n_kv_of(a, t);
    const int qpos = a.q_pos ? __ldg(a.q_pos + t) : 0;
    // chunk s owns the key units s, s + n_split, s + 2 n_split, ... of kUnit slots each (round-robin: every chunk has work whatever the real length)
    const int end = a.sel ? min(a.n_sel, a.max_idx) : min(nkv, a.max_idx);
    const int stride_units = a.nsplit;
    auto tile_start = [&](int tau) { return (s + (tau / (kUnit / kBN)) * stride_units) * kUnit + (tau % (kUnit / kBN)) * kBN; };
    const bool nonempty = tile_start(0) < end;
    // rows of every tile of this block, resolved once up front when that needs global loads and the table fits
    const int units_total = (end + kUnit - 1) / kUnit;
    const int n_blk_units = units_total > s ? (units_total - s + a.nsplit - 1) / a.nsplit : 0;
    const bool pre_ok = (a.kv_pos || a.sel || a.sel_mask || a.page_table) && n_blk_units * kUnit <= kPreCap;
    auto rowv = [&](int idx) -> int {
        if (idx >= end) return -1;
        if (!pre_ok) return resolve_row(a, t, nkv, qpos, idx, end);
        return PreRow[(((idx >> 6) - s) / a.nsplit) * kUnit + (idx & (kUnit - 1))];
    };

    float acc[RP][8];
#pragma unroll
    for (int r = 0; r < RP; ++r)
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[r][e] = 0.0f;
    float m_run = neg_inf(), l_run = 0.0f;

    if (nonempty) {
        // queries -> smem
        for (int idx = tid; idx < RM * (kW / 4); idx += kThreads) {
            const int r = idx / (kW / 4), c = idx - r * (kW / 4), h = h0 + r;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (h < a.H) {
                const float* src = c < 128 ? a.q_abs + t * a.qa_tok + static_cast<int64_t>(h) * a.qa_head + c * 4
                                            : a.q_rope + t * a.qr_tok + static_cast<int64_t>(h) * a.qr_head + (c - 128) * 4;
                v = *reinterpret_cast<const float4*>(src);
            }
            *reinterpret_cast<float4*>(Qs + r * kW + c * 4) = v;
        }
        if (pre_ok) {
            for (int e = tid; e < n_blk_units * kUnit; e += kThreads)
                PreRow[e] = resolve_row(a, t, nkv, qpos, (s + (e >> 6) * a.nsplit) * kUnit + (e & (kUnit - 1)), end);
            mla_lds_barrier();
        }
        if (tid < 32) {
            int tau0 = 0;
            while ((tau0 & 3) == 0 && tile_start(tau0) < end && !unit_any_f(a, rowv, tile_start(tau0), tid)) tau0 += 4;
            const int pr = tid < kBN ? rowv(tile_start(tau0) + tid) : -1;
            if (tid < kBN) Prow[tid] = pr;
            const unsigned any = __ballot_sync(0xffffffffu, pr >= 0);
            if (tid == 0) { Pany[0] = any != 0u ? 1 : 0; Pnext[2] = tau0; }
        }
        mla_lds_barrier();
    }
    Loader<CT> ld;
    if constexpr (CT == 0) ld.old_below = a.lat_old ? max(0, nkv - a.recent) : 0;
    if (nonempty) {
        ld.issue(a, Prow, tid);
        ld.commit(Cs, tid);
    }

    const int tau_first = nonempty ? Pnext[2] : 0;
    int buf = 0;
    for (int tau = tau_first; tile_start(tau) < end; buf ^= 1) {
        if (tid < 32) {   // warp 0 finds the next tile that has a visible slot (jumping over invisible units) and resolves its rows
            int tn = tau + 1;
            while ((tn & 3) == 0 && tile_start(tn) < end && !unit_any_f(a, rowv, tile_start(tn), tid)) tn += 4;
            const int jn = tile_start(tn);
            if (jn < end) {
                const int pr = tid < kBN ? rowv(jn + tid) : -1;
                if (tid < kBN) Prow[(buf ^ 1) * kBN + tid] = pr;
                const unsigned any = __ballot_sync(0xffffffffu, pr >= 0);
                if (tid == 0) Pany[buf ^ 1] = any != 0u ? 1 : 0;
            }
            if (tid == 0) Pnext[buf ^ 1] = tn;
        }
        mla_lds_barrier();  // A: Cs holds this tile, Prow of the next tile is visible
        const int tau_nx = Pnext[buf ^ 1];
        const bool has_next = tile_start(tau_nx) < end;
        const bool cur_valid = Pany[buf] != 0, nxt_valid = has_next && Pany[buf ^ 1] != 0;
        if (nxt_valid) ld.issue(a, Prow + (buf ^ 1) * kBN, tid);

        if (cur_valid) {
        // ---- scores: warp w -> rows [rgi*SR, +SR) x keys [kgi*4, +4); lanes split the 576-wide dot
        {
            const int rgi = w >> 2, kgi = w & 3;
            float v[NV];
#pragma unroll
            for (int i = 0; i < NV; ++i) v[i] = 0.0f;
            const float* qp = Qs + rgi * SR * kW;
            const float* cp = Cs + kgi * 4 * kW;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int k = 4 * lane + 128 * i;
                float4 qv[SR], cv[4];
#pragma unroll
                for (int r = 0; r < SR; ++r) qv[r] = *reinterpret_cast<const float4*>(qp + r * kW + k);
#pragma unroll
                for (int c = 0; c < 4; ++c) cv[c] = *reinterpret_cast<const float4*>(cp + c * kW + k);
#pragma unroll
                for (int r = 0; r < SR; ++r)
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        float x = v[r * 4 + c];
                        x = fmaf(qv[r].x, cv[c].x, x);
                        x = fmaf(qv[r].y, cv[c].y, x);
                        x = fmaf(qv[r].z, cv[c].z, x);
                        x = fmaf(qv[r].w, cv[c].w, x);
                        v[r * 4 + c] = x;
                    }
            }
            {
                float2 qv[SR], cv[4];
#pragma unroll
                for (int r = 0; r < SR; ++r) qv[r] = *reinterpret_cast<const float2*>(qp + r * kW + kR + 2 * lane);
#pragma unroll
                for (int c = 0; c < 4; ++c) cv[c] = *reinterpret_cast<const float2*>(cp + c * kW + kR + 2 * lane);
#pragma unroll
                for (int r = 0; r < SR; ++r)
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        float x = v[r * 4 + c];
                        x = fmaf(qv[r].x, cv[c].x, x);
                        x = fmaf(qv[r].y, cv[c].y, x);
                        v[r * 4 + c] = x;
                    }
            }
            Rs<NV, 16>::run(v, lane);
            int row_l, key_l;
            bool writer;
            if (NV == 32) { row_l = lane >> 2; key_l = lane & 3; writer = true; }
            else { row_l = lane >> 3; key_l = (lane >> 1) & 3; writer = (lane & 1) == 0; }
            if (writer) {
                const int key = kgi * 4 + key_l;
                Ss[(rgi * SR + row_l) * kBN + key] = Prow[buf * kBN + key] >= 0 ? v[0] * a.scale : neg_inf();
            }
        }
        mla_lds_barrier();  // B

        // ---- online softmax: thread -> (row, key)
        if (tid < RM * kBN) {
            const int row = tid >> 4, key = tid & 15;
            const float sv = Ss[row * kBN + key];
            float cm = sv;
            cm = fmaxf(cm, mla_shfl_xor<8>(cm)); cm = fmaxf(cm, mla_shfl_xor<4>(cm));
            cm = fmaxf(cm, mla_shfl_xor<2>(cm)); cm = fmaxf(cm, mla_shfl_xor<1>(cm));
            const float mn = fmaxf(m_run, cm);
            float p, corr;
            if (mn == neg_inf()) { p = 0.0f; corr = 1.0f; }
            else {
                p = (sv == neg_inf()) ? 0.0f : expf(sv - mn);
                corr = (m_run == neg_inf()) ? 0.0f : expf(m_run - mn);
            }
            float ps = p;
            ps += mla_shfl_xor<8>(ps); ps += mla_shfl_xor<4>(ps);
            ps += mla_shfl_xor<2>(ps); ps += mla_shfl_xor<1>(ps);
            l_run = l_run * corr + ps;
            m_run = mn;
            Ps[key * RM + row] = p;
            if (key == 0) Corr[row] = corr;
        }
        mla_lds_barrier();  // C

        // ---- O += P C : thread -> RP rows x 8 columns
        {
            const int rg = tid >> 6;
            const int c0 = lane * 4 + (w & 1) * 128, c1 = c0 + 256;
#pragma unroll
            for (int r = 0; r < RP; ++r) {
                const float cr = Corr[rg * RP + r];
#pragma unroll
                for (int e = 0; e < 8; ++e) acc[r][e] *= cr;
            }
#pragma unroll
            for (int key = 0; key < kBN; ++key) {
                float p[RP];
                if (RP == 4) {
                    const float4 pv = *reinterpret_cast<const float4*>(Ps + key * RM + rg * RP);
                    p[0] = pv.x; p[1] = pv.y; p[2] = pv.z; p[3] = pv.w;
                } else {
                    const float2 pv = *reinterpret_cast<const float2*>(Ps + key * RM + rg * RP);
                    p[0] = pv.x; p[1] = pv.y;
                }
                const float4 x = *reinterpret_cast<const float4*>(Cs + key * kW + c0);
                const float4 y = *reinterpret_cast<const float4*>(Cs + key * kW + c1);
#pragma unroll
                for (int r = 0; r < RP; ++r) {
                    acc[r][0] = fmaf(p[r], x.x, acc[r][0]);
                    acc[r][1] = fmaf(p[r], x.y, acc[r][1]);
                    acc[r][2] = fmaf(p[r], x.z, acc[r][2]);
                    acc[r][3] = fmaf(p[r], x.w, acc[r][3]);
                    acc[r][4] = fmaf(p[r], y.x, acc[r][4]);
                    acc[r][5] = fmaf(p[r], y.y, acc[r][5]);
                    acc[r][6] = fmaf(p[r], y.z, acc[r][6]);
                    acc[r][7] = fmaf(p[r], y.w, acc[r][7]);
                }
            }
        }
        }
        if (nxt_valid) {
            mla_lds_barrier();  // D: protect Cs before next-tile commit
            ld.commit(Cs, tid);
        } else if (has_next && !cur_valid) {
            mla_lds_barrier();  // D: protect Pany[buf] when barriers B/C were skipped
        }
        tau = tau_nx;
    }

    // ---- epilogue
    if (tid < RM * kBN && (tid & 15) == 0) {
        Ss[tid >> 4] = l_run;
        Ss[RM + (tid >> 4)] = m_run;
    }
    mla_lds_barrier();
    {
        const int rg = tid >> 6;
        const int c0 = lane * 4 + (w & 1) * 128, c1 = c0 + 256;
#pragma unroll
        for (int r = 0; r < RP; ++r) {
            const int row = rg * RP + r, h = h0 + row;
            if (h >= a.H) continue;
            const float l = Ss[row], m = Ss[RM + row];
            if (a.direct) {
                const float mult = final_mult(m, l, a.sinks, h);
                float* o = a.out + t * a.out_tok + static_cast<int64_t>(h) * a.out_head;
                *reinterpret_cast<float4*>(o + c0) = make_float4(acc[r][0] * mult, acc[r][1] * mult, acc[r][2] * mult, acc[r][3] * mult);
                *reinterpret_cast<float4*>(o + c1) = make_float4(acc[r][4] * mult, acc[r][5] * mult, acc[r][6] * mult, acc[r][7] * mult);
            } else {
                const int64_t base = (static_cast<int64_t>(h) * a.T + t) * a.nsplit + s;
                float* o = a.part + base * kR;
                if (nonempty || a.zero_empty) {
                    *reinterpret_cast<float4*>(o + c0) = make_float4(acc[r][0], acc[r][1], acc[r][2], acc[r][3]);
                    *reinterpret_cast<float4*>(o + c1) = make_float4(acc[r][4], acc[r][5], acc[r][6], acc[r][7]);
                }
                if (c0 == 0) { a.pmd[base * 2] = m; a.pmd[base * 2 + 1] = l; }
            }
        }
    }
}

#include "mla_latent_attn_tc.inc"
#include "mla_latent_attn_wmma.inc"

// ---- generic kernel
__device__ __forceinline__ float ld_lat(const DevArgs& a, int64_t pr, int i) {
    if (a.type == 0) return __ldg(static_cast<const float*>(a.lat) + pr * a.lat_stride + i);
    if (a.type == 1) return __half2float(__ldg(static_cast<const __half*>(a.lat) + pr * a.lat_stride + i));
    return static_cast<float>(__ldg(static_cast<const int8_t*>(a.lat) + pr * a.lat_stride + i)) *
           __half2float(__ldg(static_cast<const __half*>(a.scales) + pr * a.scale_stride + (i >> 5)));
}
__device__ __forceinline__ float ld_pe(const DevArgs& a, int64_t pr, int i) {
    if (a.pe) {
        if (a.type == 0) return __ldg(static_cast<const float*>(a.pe) + pr * a.pe_stride + i);
        return __half2float(__ldg(static_cast<const __half*>(a.pe) + pr * a.pe_stride + i));
    }
    if (a.type == 0) return __ldg(static_cast<const float*>(a.lat) + pr * a.lat_stride + a.R + i);
    return __half2float(__ldg(static_cast<const __half*>(a.lat) + pr * a.lat_stride + a.R + i));
}

template <int NC>
__global__ void __launch_bounds__(kThreads) mla_generic_kernel(const DevArgs a) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    const int R = a.R, P = a.P;
    float* qs = reinterpret_cast<float*>(smem_raw);       // [R + P]
    float* wacc = qs + R + P;                              // [8][R]
    float* wml = wacc + 8 * R;                             // [8][2]
    pdl_wait();
    const int h = blockIdx.x, s = blockIdx.y, t = blockIdx.z;
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const int nkv = n_kv_of(a, t);
    const int qpos = a.q_pos ? __ldg(a.q_pos + t) : 0;
    const int end_idx = a.sel ? min(a.n_sel, a.max_idx) : min(nkv, a.max_idx);
    for (int i = tid; i < R; i += kThreads) qs[i] = a.q_abs[t * a.qa_tok + static_cast<int64_t>(h) * a.qa_head + i];
    for (int i = tid; i < P; i += kThreads) qs[R + i] = a.q_rope[t * a.qr_tok + static_cast<int64_t>(h) * a.qr_head + i];
    __syncthreads();
    float m = neg_inf(), l = 0.0f, acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    for (int u = s; u * kUnit < end_idx; u += a.nsplit)
    for (int idx = u * kUnit + w; idx < min(u * kUnit + kUnit, end_idx); idx += 8) {
        const int pr = resolve_row(a, t, nkv, qpos, idx, end_idx);
        if (pr < 0) continue;
        float cv[NC];
        float sc = 0.0f;
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const int i = lane + 32 * c;
            cv[c] = i < R ? ld_lat(a, pr, i) : 0.0f;
            sc = fmaf(qs[i < R ? i : 0], cv[c], sc);  // padded lanes have cv == 0
        }
        for (int i = lane; i < P; i += 32) sc = fmaf(qs[R + i], ld_pe(a, pr, i), sc);
        sc += mla_shfl_xor<16>(sc); sc += mla_shfl_xor<8>(sc); sc += mla_shfl_xor<4>(sc);
        sc += mla_shfl_xor<2>(sc); sc += mla_shfl_xor<1>(sc);
        sc *= a.scale;
        const float mn = fmaxf(m, sc);
        const float corr = (m == neg_inf()) ? 0.0f : expf(m - mn);
        const float p = expf(sc - mn);
        l = l * corr + p;
        m = mn;
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[c] = fmaf(p, cv[c], acc[c] * corr);
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const int i = lane + 32 * c;
        if (i < R) wacc[w * R + i] = acc[c];
    }
    if (lane == 0) { wml[2 * w] = m; wml[2 * w + 1] = l; }
    __syncthreads();
    float M = neg_inf();
    for (int k = 0; k < 8; ++k) M = fmaxf(M, wml[2 * k]);
    float f[8], L = 0.0f;
    for (int k = 0; k < 8; ++k) { f[k] = (wml[2 * k] == neg_inf()) ? 0.0f : expf(wml[2 * k] - M); L += f[k] * wml[2 * k + 1]; }
    const float mult = a.direct ? final_mult(M, L, a.sinks, h) : 1.0f;
    const int64_t base = (static_cast<int64_t>(h) * a.T + t) * a.nsplit + s;
    for (int i = tid; i < R; i += kThreads) {
        float o = 0.0f;
        for (int k = 0; k < 8; ++k) o = fmaf(f[k], wacc[k * R + i], o);
        if (a.direct) a.out[t * a.out_tok + static_cast<int64_t>(h) * a.out_head + i] = o * mult;
        else a.part[base * R + i] = o;
    }
    if (!a.direct && tid == 0) { a.pmd[base * 2] = M; a.pmd[base * 2 + 1] = L; }
}

// ---- merge
__global__ void __launch_bounds__(128) mla_merge_kernel(const DevArgs a) {
    __shared__ float wsh[kMaxSplit], lsh[kMaxSplit];
    pdl_wait();
    const int row = blockIdx.x, h = row / a.T, t = row - h * a.T, tid = threadIdx.x;
    const int ns = a.nsplit;
    if (ns <= 0 || ns > kMaxSplit) return;
    const int64_t base = static_cast<int64_t>(row) * ns;
    float M = neg_inf();
    for (int k = 0; k < ns; ++k) M = fmaxf(M, __ldg(a.pmd + (base + k) * 2));
    float sk = neg_inf();
    if (a.sinks) { sk = __ldg(a.sinks + h); M = fmaxf(M, sk); }
    for (int k = tid; k < ns; k += 128) {
        const float mk = __ldg(a.pmd + (base + k) * 2);
        wsh[k] = (mk == neg_inf()) ? 0.0f : expf(mk - M);
        lsh[k] = __ldg(a.pmd + (base + k) * 2 + 1);
    }
    __syncthreads();
    float L = (a.sinks && sk != neg_inf()) ? expf(sk - M) : 0.0f;
    for (int k = 0; k < ns; ++k) L += wsh[k] * lsh[k];
    const float inv = L > 0.0f ? 1.0f / L : 0.0f;
    for (int i = tid * 4; i < a.R; i += 128 * 4) {
        float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 4
        for (int k = 0; k < ns; ++k) {
            const float wk = wsh[k];
            if (wk == 0.0f) continue;  // an empty chunk contributes nothing (its partial may not even have been written)
            const float4 v = __ldg(reinterpret_cast<const float4*>(a.part + (base + k) * a.R + i));
            o.x = fmaf(wk, v.x, o.x); o.y = fmaf(wk, v.y, o.y); o.z = fmaf(wk, v.z, o.z); o.w = fmaf(wk, v.w, o.w);
        }
        float* dst = a.out + t * a.out_tok + static_cast<int64_t>(h) * a.out_head + i;
        dst[0] = o.x * inv; dst[1] = o.y * inv; dst[2] = o.z * inv; dst[3] = o.w * inv;
    }
}
