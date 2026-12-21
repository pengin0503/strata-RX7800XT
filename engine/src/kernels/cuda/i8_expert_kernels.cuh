// src/kernels/cuda/i8_expert_kernels.cuh - tile kernels split from i8_expert.cuh (included once by i8_expert.cuh inside iq_kernels.cu's anonymous namespace).
// Dual-backend tile kernels: RX 7800 XT (gfx1101, Wave32, ROCm 10.2 / HIP) + CUDA (sm_86+):
//   - WGP-safe lgkmcnt(0)-only LDS barrier on RDNA3/4; __syncthreads() on CUDA.
//   - Direct __builtin_amdgcn_sudot4 on RDNA3/4; ggml_cuda_dp4a (__dp4a) on CUDA / other arches.
//   - Wave32 DPP prefix scan on HIP; __shfl_up_sync prefix scan on CUDA.
//   - Tuned __launch_bounds__: (256, 4) on i8_tiles_kernel, (I8_NT, 2) on i8_kernel and i8b_kernel.

// WGP-safe LDS-only barrier on RDNA3/4 (waits on lgkmcnt(0) without draining vmcnt); __syncthreads() on CUDA.
__device__ __forceinline__ void i8_lds_barrier() {
    STRATA_HIP_LDS_BARRIER();
}

// Signed 4xINT8 accumulate dot product: single-cycle v_dot4_i32_iu8 on RDNA3/4, ggml_cuda_dp4a on CUDA.
__device__ __forceinline__ int i8_dot(int a, int b, int c) {
#if defined(__HIPCC__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__))
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#else
    return ggml_cuda_dp4a(a, b, c);
#endif
}

__global__ void __launch_bounds__(256, 4) i8_tiles_kernel(const int32_t* __restrict__ grp_start, const int32_t* __restrict__ n_groups, int bm,
                                                          int32_t* __restrict__ tile_off) {
    __shared__ __align__(16) int s_wave[8];
    const int ng = *n_groups, tid = threadIdx.x;
    if (ng < 0 || bm <= 0) return;
    const int lane = tid & 31, wave = tid >> 5;
    const int per = (ng + 255) / 256;
    const int g0 = min(ng, tid * per), g1 = min(ng, g0 + per);
    int sum = 0;
    for (int g = g0; g < g1; ++g) sum += (grp_start[g + 1] - grp_start[g] + bm - 1) / bm;

    // Wave32 inclusive prefix sum: DPP on RDNA3/4 HIP, __shfl_up_sync on CUDA (sm_86+).
    int v = sum;
#if defined(__HIP_PLATFORM_AMD__) &&(defined(__gfx1101__) || (defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE == 32)))
    int t;
    t = __builtin_amdgcn_update_dpp(0, v, 0x111, 0xf, 0xf, true); if ((lane & 15) >= 1) v += t;
    t = __builtin_amdgcn_update_dpp(0, v, 0x112, 0xf, 0xf, true); if ((lane & 15) >= 2) v += t;
    t = __builtin_amdgcn_update_dpp(0, v, 0x114, 0xf, 0xf, true); if ((lane & 15) >= 4) v += t;
    t = __builtin_amdgcn_update_dpp(0, v, 0x118, 0xf, 0xf, true); if ((lane & 15) >= 8) v += t;
    const int hi_add = __builtin_amdgcn_permlanex16(v, v, 0xffffffffu, 0xffffffffu, false, false);
    if (lane >= 16) v += hi_add;
#else
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int t = __shfl_up_sync(0xffffffffu, v, off);
        if (lane >= off) v += t;
    }
#endif

    if (lane == 31) s_wave[wave] = v;
    i8_lds_barrier();
    if (tid == 0) {
#pragma unroll
        for (int w = 1; w < 8; ++w) s_wave[w] += s_wave[w - 1];
    }
    i8_lds_barrier();

    const int pref = v + (wave > 0 ? s_wave[wave - 1] : 0);
    int run = pref - sum;
    for (int g = g0; g < g1; ++g) {
        tile_off[g] = run;
        run += (grp_start[g + 1] - grp_start[g] + bm - 1) / bm;
    }
    if (tid == 255) tile_off[ng] = pref;
}

// The per-(row, entry) dot of one 32-value sub-block pair, the arithmetic of the tile kernel's inner loop: t = integer scale x integer sum (exact), added to the
// accumulator by one fmaf in the caller.  Used by the NR variant (8-entry slices); the original loop keeps its own copy of the same expressions.
template <int T>
__device__ __forceinline__ int i8_row_t(const uint4 (&w)[2], const uint4& rc, const uint4& a0, const uint4& a1) {
    int s0 = i8_dot0((int) w[0].x, (int) a0.x);
    s0 = i8_dot((int) w[0].y, (int) a0.y, s0);
    s0 = i8_dot((int) w[0].z, (int) a0.z, s0);
    s0 = i8_dot((int) w[0].w, (int) a0.w, s0);
    if constexpr (i8_two_scales(T)) {
        int s1 = i8_dot0((int) w[1].x, (int) a1.x);
        s1 = i8_dot((int) w[1].y, (int) a1.y, s1);
        s1 = i8_dot((int) w[1].z, (int) a1.z, s1);
        s1 = i8_dot((int) w[1].w, (int) a1.w, s1);
        return __mul24(s1, (int) rc.y) + __mul24(s0, (int) rc.x);
    } else {
        s0 = i8_dot((int) w[1].x, (int) a1.x, s0);
        s0 = i8_dot((int) w[1].y, (int) a1.y, s0);
        s0 = i8_dot((int) w[1].z, (int) a1.z, s0);
        s0 = i8_dot((int) w[1].w, (int) a1.w, s0);
        if constexpr (i8_unit_scale(T)) return s0;
        else if constexpr (i8_wide_scale(T)) return s0 * (int) rc.x;
        else return __mul24(s0, (int) rc.x);
    }
}

// NR = variant "N8" (tile 2 by default, STRATA_I8_N8=1 for tiles 2-4, 0 for none; i8_n8_takes): the entry slices are 8 entries wide instead of 16.  A thread owns 2 weight rows (the row pair `half` = ty / 8:
// rows tx + 16 (2 half + i2)) and one entry of each 8-entry slice (entry ty % 8 + 8 js), so a block with 6 entries runs one slice with all 256 threads busy
// where the 16-entry slice left 10 of 16 entry rows computing nothing.  Every (row, entry) accumulates the same terms in the same order: bit-identical output.
// The gate/up epilogue needs the gate (row pair 0) and up (row pair 1) values of one entry together: the up half hands them over through shared memory.
template <int T, bool GU, int TM, bool NR, bool GG = false>
__global__ void __launch_bounds__(I8_NT, 2)
i8_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start, const int32_t* __restrict__ n_groups,
          const int32_t* __restrict__ tile_off, const int32_t* __restrict__ ent_idx, const block_q8_1* __restrict__ A,
          block_q8_1* __restrict__ hq, float* __restrict__ out, NativeExpertLayout L, int bisect) {
    using SM = I8Smem<T, TM, GG>;
    constexpr int BM = SM::BM;
    extern __shared__ uint4 i8_dyn[];
    uint32_t* const smem = (uint32_t*) i8_dyn;
    uint32_t* const s_grid = smem;
    const uint32_t* const grid_rd = GG ? i8_grid_src<T>() : s_grid;   // GG: the grid words straight from global memory (through L1)
    uint32_t* const s_sg = smem + SM::o_sg;
    uint32_t* const s_w = smem + SM::o_w;
    uint32_t* const s_a = smem + SM::o_a;
    uint32_t* const s_r = smem + SM::o_r;
    float* const s_ad = (float*) (smem + SM::o_d);
    float* const s_as = (float*) (smem + SM::o_s);   // the minimum formats only: d_x * sum of the 32 activation codes, per (entry, block)
    // the BM source rows of the tile: word (i & 3) of the pad (words 16..19) of row i / 4 of the first record buffer (the records fill words 0..15 of a row)
    auto s_src = [&](int i) -> int& { return *(int*) (s_r + (i >> 2) * I8_RS + 16 + (i & 3)); };

    const int ng = *n_groups;
    const int ti = blockIdx.x;
    if (ng <= 0 || ti >= tile_off[ng]) return;
    int lo = 0, hi = ng - 1;
    while (lo < hi) {   // the largest group whose first tile is <= ti
        const int mid = (lo + hi + 1) >> 1;
        if (tile_off[mid] <= ti) lo = mid; else hi = mid - 1;
    }
    const int g = lo;
    const int e_lo = grp_start[g] + (ti - tile_off[g]) * BM;
    const int e_hi = min(grp_start[g + 1], e_lo + BM);
    const int nv = e_hi - e_lo;   // entries of this tile (the rest of the tile is empty)
    I8P blob = i8_uniform(I8_GPTR(grp_ptr[g]));
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
#if defined(STRATA_I8_DBG)
    if (tid == 0 && blockIdx.y == 0 && ti < 3)
        printf("i8 dbg T=%d GU=%d TM=%d ti=%d ng=%d total=%d g=%d e_lo=%d e_hi=%d blob=%p A=%p hq=%p out=%p tok=%p\n", T, (int) GU, TM, ti, ng,
               tile_off[ng], g, e_lo, e_hi, (const void*) blob, (const void*) A, (const void*) hq, (const void*) out, (const void*) ent_idx);
#endif
    if (bisect == 1) return;   // research (STRATA_I8_BISECT = n): return at point n, uniform over the block (the HIP fault hunt)
    const int K = GU ? (int) L.n_embd : (int) L.n_ff;
    const int ns = K / I8_KS;
    if (ns <= 0) return;
    const size_t wrb = GU ? L.gu_row : L.d_row;

    if constexpr (i8_grid_words(T) > 4 && !GG) {
        const uint32_t* src = i8_grid_src<T>();
        for (int i = tid; i < i8_grid_words(T); i += I8_NT) s_grid[i] = src[i];
    }
    if constexpr (i8_sign_type(T)) {   // entry b = tid: the 8 sign bits (the ksigns formats: 7 bits and their parity), as byte masks and +1s
        const uint32_t b = (uint32_t) tid;
        uint32_t sb = b;
        if constexpr (T != 21 && T != 22) sb = (b & 127u) | (((uint32_t) __popc(b & 127u) & 1u) << 7);
        uint32_t mlo = 0, mhi = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            mlo |= ((sb >> k) & 1u) ? (0xFFu << (8 * k)) : 0u;
            mhi |= ((sb >> (4 + k)) & 1u) ? (0xFFu << (8 * k)) : 0u;
        }
        *(uint2*) (s_sg + 2 * b) = make_uint2(mlo, mhi);
    }
    uint32_t kv[4] = {0, 0, 0, 0};
    if constexpr (T == 20 || T == 23) {
        const uint32_t* t = (const uint32_t*) kvalues_iq4nl;
#pragma unroll
        for (int i = 0; i < 4; ++i) kv[i] = t[i];
    }
    if (bisect == 2) return;
    if (tid < BM) s_src(tid) = (e_lo + tid < e_hi) ? (GU ? ent_idx[e_lo + tid] : e_lo + tid) : -1;
    i8_lds_barrier();
    if (bisect == 3) return;

    // the weight sub-block of this thread: row wr of the tile, 32 values wp of each stage
    const int wr = tid >> 2, wp = tid & 3;
    uint32_t row_off;
    if constexpr (GU) row_off = (uint32_t) ((wr >= 32 ? L.up_off : (size_t) 0) + (size_t) (blockIdx.y * 32 + (wr & 31)) * wrb);
    else row_off = (uint32_t) (L.down_off + (size_t) (blockIdx.y * 64 + wr) * wrb);
    const I8Off woff = i8_offs<T>(row_off, wp);
    // the activation blocks of this thread (the first 4 BM threads, a whole number of waves): q8_1 block (tid & 3) of row (tid >> 2) of the tile, 9 dwords
    I8P const abase = I8_GPTR(A);
    const bool a_thr = tid < 4 * BM;
    uint32_t a_vo = 0;
    if (a_thr) {
        const int src = s_src(tid >> 2);
        a_vo = (uint32_t) ((size_t) (src >= 0 ? src : 0) * (size_t) ((K / 32) * 36) + (size_t) (tid & 3) * 36);
    }

    auto load_w = [&](int st, uint32_t (&r)[I8NR<T>]) { i8_load<T>(blob, woff, st, r); };
    auto store_w = [&](int b, int st, const uint32_t (&r)[I8NR<T>]) {
        uint32_t q[8], w[I8NW<T>];
        int m0, m1;
        float base, minv = 0.0f;
        const int ibs = (st * 4 + wp) & 7;
        i8_pack<T>(r, ibs, w);   // (ib of a 256-value super-block; the K-quants and IQ3_S read it)
        i8_convert<T>(w, grid_rd, (const uint2*) s_sg, kv, q, m0, m1, base, ibs, &minv);
        uint4* dst = (uint4*) (s_w + b * SM::SZ_W + wr * I8_LD + wp * 8);
        dst[0] = make_uint4(q[0], q[1], q[2], q[3]);
        dst[1] = make_uint4(q[4], q[5], q[6], q[7]);
        *(uint4*) (s_r + b * SM::SZ_R + wr * I8_RS + wp * 4) = make_uint4((uint32_t) m0, (uint32_t) m1, __float_as_uint(base), __float_as_uint(minv));
    };
    auto load_a = [&](int st, uint32_t (&ar)[9]) {
        if (a_thr) {
            I8P p = abase + (size_t) st * 144 + a_vo;
#pragma unroll
            for (int k = 0; k < 9; ++k) ar[k] = i8_ldw(p + 4 * k);
        }
    };
    auto store_a = [&](int b, const uint32_t (&ar)[9]) {
        if (a_thr) {
            uint4* d = (uint4*) (s_a + b * SM::SZ_A + (tid >> 2) * I8_LD + (tid & 3) * 8);
            d[0] = make_uint4(ar[1], ar[2], ar[3], ar[4]);
            d[1] = make_uint4(ar[5], ar[6], ar[7], ar[8]);
            s_ad[b * SM::SZ_D + tid] = __uint_as_float(ar[0]);
            if constexpr (i8_min_type(T)) {   // d_x * the sum of the block's 32 codes (exact integer sum, then one float multiply)
                int sum = i8_dot0((int) ar[1], 0x01010101);
#pragma unroll
                for (int k = 2; k < 9; ++k) sum = i8_dot((int) ar[k], 0x01010101, sum);
                s_as[b * SM::SZ_D + tid] = __uint_as_float(ar[0]) * (float) sum;
            }
        }
    };

    constexpr int NJ = NR ? 2 * TM : TM, NI = NR ? 2 : 4;   // slices of this thread, rows of this thread
    const int half = ty >> 3, ey = ty & 7;                  // NR: the row pair and the entry within a slice (a warp holds two ty of one half)
    float acc[NJ][NI];
#pragma unroll
    for (int j = 0; j < NJ; ++j)
#pragma unroll
        for (int i = 0; i < NI; ++i) acc[j][i] = 0.0f;

    uint32_t wraw[I8NR<T>], ar[9];
#pragma unroll
    for (int k = 0; k < 9; ++k) ar[k] = 0;
    load_w(0, wraw);
    if (bisect == 4) { if (wraw[0] == 0x12345678u) out[0] = 0.0f; return; }
    load_a(0, ar);
    if (bisect == 5) { if (wraw[0] + ar[0] == 0x12345678u) out[0] = 0.0f; return; }
    store_w(0, 0, wraw);
    if (bisect == 6) return;
    store_a(0, ar);
    i8_lds_barrier();
    if (bisect == 7) return;
    for (int st = 0; st < ns; ++st) {
        const int b = st & 1;
        if (st + 1 < ns) { load_w(st + 1, wraw); load_a(st + 1, ar); }
        const uint32_t* const W = s_w + b * SM::SZ_W;
        const uint32_t* const Ab = s_a + b * SM::SZ_A;
        const uint32_t* const Rb = s_r + b * SM::SZ_R;
        const float* const Db = s_ad + b * SM::SZ_D;
        const float* const Sb = s_as + b * SM::SZ_D;   // (the minimum formats' activation sums; unused otherwise)
        if constexpr (NR) {
            I8_PRAGMA_UNROLL(I8_BLK_UNROLL)
            for (int blk = 0; blk < 4; ++blk) {
                uint4 rc[2], wv[2][2];
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int row = tx + 16 * (2 * half + i);
                    rc[i] = *(const uint4*) (Rb + row * I8_RS + blk * 4);
                    wv[i][0] = *(const uint4*) (W + row * I8_LD + blk * 8);
                    wv[i][1] = *(const uint4*) (W + row * I8_LD + blk * 8 + 4);
                }
#pragma unroll
                for (int j = 0; j < NJ; ++j) {
                    if (8 * j >= nv) break;   // uniform: the 8-entry slices at and beyond nv hold no entry of this tile
                    const int arow = ey + 8 * j;
                    const float ax = Db[arow * 4 + blk];
                    const uint4 a0 = *(const uint4*) (Ab + arow * I8_LD + blk * 8);
                    const uint4 a1 = *(const uint4*) (Ab + arow * I8_LD + blk * 8 + 4);
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const int t = i8_row_t<T>(wv[i], rc[i], a0, a1);
                        acc[j][i] = fmaf((float) t, __uint_as_float(rc[i].z) * ax, acc[j][i]);
                        if constexpr (i8_min_type(T)) acc[j][i] = fmaf(__uint_as_float(rc[i].w), Sb[arow * 4 + blk], acc[j][i]);
                    }
                }
            }
        } else {
        I8_PRAGMA_UNROLL(I8_BLK_UNROLL)
        for (int blk = 0; blk < 4; ++blk) {
            uint4 rc[4], wv[4][2];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int row = tx + 16 * i;
                rc[i] = *(const uint4*) (Rb + row * I8_RS + blk * 4);
                wv[i][0] = *(const uint4*) (W + row * I8_LD + blk * 8);
                wv[i][1] = *(const uint4*) (W + row * I8_LD + blk * 8 + 4);
            }
#pragma unroll
            for (int j = 0; j < TM; ++j) {
                if (16 * j >= nv) break;   // uniform: the 16-entry slices at and beyond nv hold no entry of this tile (the loop is unrolled: a forward branch)
                const int arow = ty + 16 * j;
                const float ax = Db[arow * 4 + blk];
                const uint4 a0 = *(const uint4*) (Ab + arow * I8_LD + blk * 8);
                const uint4 a1 = *(const uint4*) (Ab + arow * I8_LD + blk * 8 + 4);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    int s0 = i8_dot0((int) wv[i][0].x, (int) a0.x);
                    s0 = i8_dot((int) wv[i][0].y, (int) a0.y, s0);
                    s0 = i8_dot((int) wv[i][0].z, (int) a0.z, s0);
                    s0 = i8_dot((int) wv[i][0].w, (int) a0.w, s0);
                    int t;
                    if constexpr (i8_two_scales(T)) {
                        int s1 = i8_dot0((int) wv[i][1].x, (int) a1.x);
                        s1 = i8_dot((int) wv[i][1].y, (int) a1.y, s1);
                        s1 = i8_dot((int) wv[i][1].z, (int) a1.z, s1);
                        s1 = i8_dot((int) wv[i][1].w, (int) a1.w, s1);
                        t = __mul24(s1, (int) rc[i].y) + __mul24(s0, (int) rc[i].x);   // |s * m| < 8.0e6 < 2^23 for every format (IQ3_XXS: 32 x 62 x 127 x 31): exact; v_mul_i32_i24 + v_mad_i32_i24
                    } else {
                        s0 = i8_dot((int) wv[i][1].x, (int) a1.x, s0);
                        s0 = i8_dot((int) wv[i][1].y, (int) a1.y, s0);
                        s0 = i8_dot((int) wv[i][1].z, (int) a1.z, s0);
                        s0 = i8_dot((int) wv[i][1].w, (int) a1.w, s0);
                        if constexpr (i8_unit_scale(T)) t = s0;
                        else if constexpr (i8_wide_scale(T)) t = s0 * (int) rc[i].x;
                        else t = __mul24(s0, (int) rc[i].x);
                    }
                    acc[j][i] = fmaf((float) t, __uint_as_float(rc[i].z) * ax, acc[j][i]);
                    if constexpr (i8_min_type(T)) acc[j][i] = fmaf(__uint_as_float(rc[i].w), Sb[arow * 4 + blk], acc[j][i]);
                }
            }
        }
        }
        if (st + 1 < ns) { store_w(b ^ 1, st + 1, wraw); store_a(b ^ 1, ar); }
        i8_lds_barrier();
    }

    // epilogues
    if constexpr (NR) {
        if constexpr (GU) {
            // the up half (row pair 1: up rows of features tx, tx + 16) hands its sums to the gate half (row pair 0) of the same entry: after the loop's last
            // barrier the weight stage buffers are free
            float* const ex = (float*) s_w;   // [slice][entry ey][tx][2]
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
                if (8 * j >= nv) break;   // uniform
                if (half == 1) *(float2*) (ex + ((j * 8 + ey) * 16 + tx) * 2) = make_float2(acc[j][0], acc[j][1]);
            }
            i8_lds_barrier();
            if (half == 0) {
                const int nb = (int) (L.n_ff / 32);
#pragma unroll
                for (int j = 0; j < NJ; ++j) {
                    if (8 * j >= nv) break;   // uniform
                    const int e = e_lo + ey + 8 * j;
                    const float2 u = *(const float2*) (ex + ((j * 8 + ey) * 16 + tx) * 2);
                    const float g0 = acc[j][0], g1 = acc[j][1];
                    auto i8_silu_safe = [](float g) -> float {
                        if (!isfinite(g)) return 0.0f;
                        if (g <= -80.0f) return 0.0f;
                        if (g >= 80.0f) return g;
                        return g / (1.0f + __expf(-g));
                    };
                    const float h0_raw = i8_silu_safe(g0) * (isfinite(u.x) ? u.x : 0.0f);
                    const float h1_raw = i8_silu_safe(g1) * (isfinite(u.y) ? u.y : 0.0f);
                    const float h0 = isfinite(h0_raw) ? h0_raw : 0.0f;
                    const float h1 = isfinite(h1_raw) ? h1_raw : 0.0f;
                    float amax = fmaxf(fabsf(h0), fabsf(h1));
                    amax = i8_dpp_max_f32<8>(amax);
                    if (e < e_hi) {
                        const float d_inv = (amax > 0.0f && isfinite(amax)) ? (127.0f / amax) : 0.0f;
                        block_q8_1* hb = hq + (size_t) e * nb + blockIdx.y;
                        hb->qs[tx] = i8_code(h0, d_inv, amax);
                        hb->qs[tx + 16] = i8_code(h1, d_inv, amax);
                        if (tx == 0) i8_put_scale(hb, amax, d_inv);
                    }
                }
            }
        } else {
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
                const int e = e_lo + ey + 8 * j;
                if (e < e_hi) {
                    float* o = out + (size_t) ent_idx[e] * L.n_embd + (size_t) blockIdx.y * 64 + tx + 32 * half;
#pragma unroll
                    for (int i = 0; i < 2; ++i) o[16 * i] = acc[j][i];
                }
            }
        }
    } else
    if constexpr (GU) {
        // thread rows i = 0, 1: gate features tx, tx + 16 of the tile; i = 2, 3: the up rows of the same features
        const int nb = (int) (L.n_ff / 32);
#pragma unroll
        for (int j = 0; j < TM; ++j) {
            if (16 * j >= nv) break;   // uniform
            const int e = e_lo + ty + 16 * j;
            const float g0 = acc[j][0], g1 = acc[j][1];
            auto i8_silu_safe = [](float g) -> float {
                if (!isfinite(g)) return 0.0f;
                if (g <= -80.0f) return 0.0f;
                if (g >= 80.0f) return g;
                return g / (1.0f + __expf(-g));
            };
            const float u0 = isfinite(acc[j][2]) ? acc[j][2] : 0.0f;
            const float u1 = isfinite(acc[j][3]) ? acc[j][3] : 0.0f;
            const float h0_raw = i8_silu_safe(g0) * u0;
            const float h1_raw = i8_silu_safe(g1) * u1;
            const float h0 = isfinite(h0_raw) ? h0_raw : 0.0f;
            const float h1 = isfinite(h1_raw) ? h1_raw : 0.0f;
            float amax = fmaxf(fabsf(h0), fabsf(h1));
            amax = i8_dpp_max_f32<8>(amax);
            if (e < e_hi) {
                const float d_inv = (amax > 0.0f && isfinite(amax)) ? (127.0f / amax) : 0.0f;
                block_q8_1* hb = hq + (size_t) e * nb + blockIdx.y;
                hb->qs[tx] = i8_code(h0, d_inv, amax);
                hb->qs[tx + 16] = i8_code(h1, d_inv, amax);
                if (tx == 0) i8_put_scale(hb, amax, d_inv);
            }
        }
    } else {
#pragma unroll
        for (int j = 0; j < TM; ++j) {
            const int e = e_lo + ty + 16 * j;
            if (e < e_hi) {
                float* o = out + (size_t) ent_idx[e] * L.n_embd + (size_t) blockIdx.y * 64 + tx;
#pragma unroll
                for (int i = 0; i < 4; ++i) o[16 * i] = acc[j][i];
            }
        }
    }
}

// ---------------------------------------------------------------- variant B (tile code 8): 128 weight rows x 128 entries, 4 rows x 16 entries per thread
// Iteration 5.  Iteration 4 cut the instructions of the dot loop by a quarter and the 20K time by 3 %: the loop is limited by the shared-memory reads
// (a b128 read takes 4 cycles of the LDS pipe whatever the lanes read; the 4 x 4 register tile needs 16 of them per 128 dots).  Here a lane owns 4 weight
// rows (lane + 32 i: a wave covers 32 rows with full 16-byte reads) and a wave owns 16 entries, which every lane of the wave reads from the same address
// (one request): 8 + 32 b128 reads per 512 dots instead of 4 x 16 = 64 (and half the scale reads).  The arithmetic per (row, entry) is the one of the
// other tiles in the same order (so the output is bit-identical); the stage is 64 values (two sub-blocks) because 128 rows x 128 values would not fit.
// Per stage: thread (row tid / 2, sub-block tid % 2) decodes one sub-block, thread (entry tid / 2, q8_1 block tid % 2) stages one activation block.
constexpr int I8B_BM = 128, I8B_LD = 20, I8B_KS = 64;
template <int T>
struct I8BSmem {
    static constexpr int GW = (i8_grid_words(T) + 3) / 4 * 4;
    static constexpr int SG = i8_sign_type(T) ? 512 : 0;
    static constexpr int SZ_W = 128 * I8B_LD, SZ_A = 128 * I8B_LD, SZ_R = 2 * 128 * 4, SZ_D = 2 * 128;
    static constexpr int o_sg = GW, o_w = o_sg + SG, o_a = o_w + 2 * SZ_W, o_r = o_a + 2 * SZ_A, o_d = o_r + 2 * SZ_R, o_src = o_d + 2 * SZ_D,
                         total = (o_src + I8B_BM + 3) / 4 * 4;
    static constexpr size_t bytes = (size_t) total * 4;
};
// the raw pieces of sub-block `ib` of the block at bp (one load per piece, see i8_load for the stage-uniform form used by the other tiles)
template <int T>
__device__ __forceinline__ void i8_load_bp(I8P bp, int ib, uint32_t (&r)[I8NR<T>]) {
    if constexpr (T == 23) {
        r[0] = i8_ld32(bp + 8 + 16 * ib); r[1] = i8_ld32(bp + 12 + 16 * ib); r[2] = i8_ld32(bp + 16 + 16 * ib); r[3] = i8_ld32(bp + 20 + 16 * ib);
        r[4] = i8_ld32(bp); r[5] = i8_ld32(bp + 4);
    } else if constexpr (T == 29) {
        r[0] = i8_ld32(bp + 4 * ib); r[1] = i8_ld16(bp + 32 + 2 * ib); r[2] = i8_ld32(bp + 48); r[3] = i8_ld32(bp + 52);
    } else if constexpr (T == 6) {
        r[0] = i8_ld32(bp + 6); r[1] = i8_ld32(bp + 10); r[2] = i8_ld32(bp + 14); r[3] = i8_ld32(bp + 18); r[4] = i8_ld32(bp + 2); r[5] = i8_ld16(bp);
    } else if constexpr (T == 8) {
#pragma unroll
        for (int k = 0; k < 8; ++k) r[k] = i8_ld32(bp + 2 + 4 * k);
        r[8] = i8_ld16(bp);
    } else if constexpr (T == 16 || T == 17 || T == 42) {
        r[0] = i8_ld32(bp + 2 + 8 * ib); r[1] = i8_ld32(bp + 6 + 8 * ib); r[2] = i8_ld16(bp);
        if constexpr (T == 17) r[3] = i8_ld8(bp + 66 + ib);
    } else if constexpr (T == 22) {
        r[0] = i8_ld32(bp + 2 + 4 * ib); r[1] = i8_ld32(bp + 34 + 4 * ib);
        r[2] = i8_ld16(bp); r[3] = i8_ld8(bp + 66 + ib); r[4] = i8_ld8(bp + 74 + ib);
    } else if constexpr (T == 18) {
        r[0] = i8_ld32(bp + 2 + 8 * ib); r[1] = i8_ld32(bp + 6 + 8 * ib); r[2] = i8_ld32(bp + 66 + 4 * ib); r[3] = i8_ld16(bp);
    } else if constexpr (T == 21) {
        r[0] = i8_ld32(bp + 2 + 8 * ib); r[1] = i8_ld32(bp + 6 + 8 * ib); r[2] = i8_ld32(bp + 74 + 4 * ib);
        r[3] = i8_ld16(bp); r[4] = i8_ld8(bp + 66 + ib); r[5] = i8_ld8(bp + 106 + ib / 2);
    } else {   // IQ4_NL
#pragma unroll
        for (int k = 0; k < 4; ++k) r[k] = i8_ld32(bp + 2 + 4 * k);
        r[4] = i8_ld16(bp);
    }
}

template <int T, bool GU>
__global__ void __launch_bounds__(I8_NT, 2)
i8b_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start, const int32_t* __restrict__ n_groups,
           const int32_t* __restrict__ tile_off, const int32_t* __restrict__ ent_idx, const block_q8_1* __restrict__ A,
           block_q8_1* __restrict__ hq, float* __restrict__ out, NativeExpertLayout L, int bisect) {
    (void) bisect;
    using SM = I8BSmem<T>;
    extern __shared__ uint4 i8_dyn[];
    uint32_t* const smem = (uint32_t*) i8_dyn;
    uint32_t* const s_grid = smem;
    uint32_t* const s_sg = smem + SM::o_sg;
    uint32_t* const s_w = smem + SM::o_w;
    uint32_t* const s_a = smem + SM::o_a;
    uint32_t* const s_r = smem + SM::o_r;
    float* const s_ad = (float*) (smem + SM::o_d);
    int* const s_src = (int*) (smem + SM::o_src);

    const int ng = *n_groups;
    const int ti = blockIdx.x;
    if (ng <= 0 || ti >= tile_off[ng]) return;
    int lo = 0, hi = ng - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (tile_off[mid] <= ti) lo = mid; else hi = mid - 1;
    }
    const int g = lo;
    const int e_lo = grp_start[g] + (ti - tile_off[g]) * I8B_BM;
    const int e_hi = min(grp_start[g + 1], e_lo + I8B_BM);
    const int nv = e_hi - e_lo;
    I8P blob = i8_uniform(I8_GPTR(grp_ptr[g]));
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int K = GU ? (int) L.n_embd : (int) L.n_ff;
    const int ns = K / I8B_KS;
    if (ns <= 0) return;
    const size_t wrb = GU ? L.gu_row : L.d_row;

    if constexpr (i8_grid_words(T) > 4) {
        const uint32_t* src = i8_grid_src<T>();
        for (int i = tid; i < i8_grid_words(T); i += I8_NT) s_grid[i] = src[i];
    }
    if constexpr (i8_sign_type(T)) {
        const uint32_t b = (uint32_t) tid;
        uint32_t sb = b;
        if constexpr (T != 21 && T != 22) sb = (b & 127u) | (((uint32_t) __popc(b & 127u) & 1u) << 7);
        uint32_t mlo = 0, mhi = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            mlo |= ((sb >> k) & 1u) ? (0xFFu << (8 * k)) : 0u;
            mhi |= ((sb >> (4 + k)) & 1u) ? (0xFFu << (8 * k)) : 0u;
        }
        *(uint2*) (s_sg + 2 * b) = make_uint2(mlo, mhi);
    }
    uint32_t kv[4] = {0, 0, 0, 0};
    if constexpr (T == 20 || T == 23) {
        const uint32_t* t = (const uint32_t*) kvalues_iq4nl;
#pragma unroll
        for (int i = 0; i < 4; ++i) kv[i] = t[i];
    }
    if (tid < I8B_BM) s_src[tid] = (e_lo + tid < e_hi) ? (GU ? ent_idx[e_lo + tid] : e_lo + tid) : -1;
    i8_lds_barrier();

    // weights: thread = (tile row wr, sub-block wp of the stage's two); the tile's rows 0..63 are gate features, 64..127 up features (GU), or 128 down rows
    const int wr = tid >> 1, wp = tid & 1;
    size_t row_off;
    if constexpr (GU) row_off = (wr >= 64 ? L.up_off : (size_t) 0) + (size_t) (blockIdx.y * 64 + (wr & 63)) * wrb;
    else row_off = L.down_off + (size_t) (blockIdx.y * 128 + wr) * wrb;
    I8P const wrowb = blob + row_off;
    // activations: thread = (entry ea, q8_1 block ba of the stage's two)
    const int ea = tid >> 1, ba = tid & 1;
    I8P const abase = I8_GPTR(A);
    uint32_t a_vo;
    {
        const int src = s_src[ea];
        a_vo = (uint32_t) ((size_t) (src >= 0 ? src : 0) * (size_t) ((K / 32) * 36) + (size_t) ba * 36);
    }

    auto load_w = [&](int st, uint32_t (&r)[I8NR<T>]) {
        const int sb = 2 * st + wp;
        int bi, ib;
        if constexpr (i8_block_vals(T) == 256) { bi = sb >> 3; ib = sb & 7; }
        else if constexpr (i8_block_vals(T) == 64) { bi = sb >> 1; ib = sb & 1; }
        else { bi = sb; ib = 0; }
        i8_load_bp<T>(wrowb + (size_t) bi * i8_block_bytes(T), ib, r);
    };
    auto store_w = [&](int b, int st, const uint32_t (&r)[I8NR<T>]) {
        uint32_t q[8], w[I8NW<T>];
        int m0, m1;
        float base;
        i8_pack<T>(r, (2 * st + wp) & 7, w);
        i8_convert<T>(w, s_grid, (const uint2*) s_sg, kv, q, m0, m1, base);
        uint4* dst = (uint4*) (s_w + b * SM::SZ_W + wr * I8B_LD + wp * 8);
        dst[0] = make_uint4(q[0], q[1], q[2], q[3]);
        dst[1] = make_uint4(q[4], q[5], q[6], q[7]);
        *(uint4*) (s_r + b * SM::SZ_R + (wp * 128 + wr) * 4) = make_uint4((uint32_t) m0, (uint32_t) m1, __float_as_uint(base), 0u);
    };
    auto load_a = [&](int st, uint32_t (&ar)[9]) {
        I8P p = abase + (size_t) st * 72 + a_vo;
#pragma unroll
        for (int k = 0; k < 9; ++k) ar[k] = i8_ldw(p + 4 * k);
    };
    auto store_a = [&](int b, const uint32_t (&ar)[9]) {
        uint4* d = (uint4*) (s_a + b * SM::SZ_A + ea * I8B_LD + ba * 8);
        d[0] = make_uint4(ar[1], ar[2], ar[3], ar[4]);
        d[1] = make_uint4(ar[5], ar[6], ar[7], ar[8]);
        s_ad[b * SM::SZ_D + ba * 128 + ea] = __uint_as_float(ar[0]);
    };

    float acc[16][4];
#pragma unroll
    for (int j = 0; j < 16; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[j][i] = 0.0f;

    uint32_t wraw[I8NR<T>], ar[9];
    load_w(0, wraw);
    load_a(0, ar);
    store_w(0, 0, wraw);
    store_a(0, ar);
    i8_lds_barrier();
    const int ebase = 16 * wave;
    for (int st = 0; st < ns; ++st) {
        const int b = st & 1;
        if (st + 1 < ns) { load_w(st + 1, wraw); load_a(st + 1, ar); }
        const uint32_t* const W = s_w + b * SM::SZ_W;
        const uint32_t* const Ab = s_a + b * SM::SZ_A;
        const uint32_t* const Rb = s_r + b * SM::SZ_R;
        const float* const Db = s_ad + b * SM::SZ_D;
#pragma unroll 1
        for (int blk = 0; blk < 2; ++blk) {
            uint4 rc[4], wv[4][2];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int row = lane + 32 * i;
                rc[i] = *(const uint4*) (Rb + blk * 512 + row * 4);
                wv[i][0] = *(const uint4*) (W + row * I8B_LD + blk * 8);
                wv[i][1] = *(const uint4*) (W + row * I8B_LD + blk * 8 + 4);
            }
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                if (ebase + j < nv) {   // uniform per wave: no entry of this tile from here on otherwise
                const int e = ebase + j;
                const float ax = Db[blk * 128 + e];
                const uint4 a0 = *(const uint4*) (Ab + e * I8B_LD + blk * 8);
                const uint4 a1 = *(const uint4*) (Ab + e * I8B_LD + blk * 8 + 4);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    int s0 = i8_dot0((int) wv[i][0].x, (int) a0.x);
                    s0 = i8_dot((int) wv[i][0].y, (int) a0.y, s0);
                    s0 = i8_dot((int) wv[i][0].z, (int) a0.z, s0);
                    s0 = i8_dot((int) wv[i][0].w, (int) a0.w, s0);
                    int t;
                    if constexpr (i8_two_scales(T)) {
                        int s1 = i8_dot0((int) wv[i][1].x, (int) a1.x);
                        s1 = i8_dot((int) wv[i][1].y, (int) a1.y, s1);
                        s1 = i8_dot((int) wv[i][1].z, (int) a1.z, s1);
                        s1 = i8_dot((int) wv[i][1].w, (int) a1.w, s1);
                        t = __mul24(s1, (int) rc[i].y) + __mul24(s0, (int) rc[i].x);
                    } else {
                        s0 = i8_dot((int) wv[i][1].x, (int) a1.x, s0);
                        s0 = i8_dot((int) wv[i][1].y, (int) a1.y, s0);
                        s0 = i8_dot((int) wv[i][1].z, (int) a1.z, s0);
                        s0 = i8_dot((int) wv[i][1].w, (int) a1.w, s0);
                        if constexpr (i8_unit_scale(T)) t = s0;
                        else if constexpr (i8_wide_scale(T)) t = s0 * (int) rc[i].x;
                        else t = __mul24(s0, (int) rc[i].x);
                    }
                    acc[j][i] = fmaf((float) t, __uint_as_float(rc[i].z) * ax, acc[j][i]);
                }
            }}
        }
        if (st + 1 < ns) { store_w(b ^ 1, st + 1, wraw); store_a(b ^ 1, ar); }
        i8_lds_barrier();
    }

    if constexpr (GU) {
        // lane = feature; thread rows i = 0, 1: gate features lane, lane + 32; i = 2, 3: up features of the same; the 32 lanes of a wave are one q8_1 block of H
        const int nb = (int) (L.n_ff / 32);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            if (ebase + j < nv) {   // uniform
            const int e = e_lo + ebase + j;
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const float g0 = acc[j][half], u0 = isfinite(acc[j][2 + half]) ? acc[j][2 + half] : 0.0f;
                const float silu0 = (!isfinite(g0) || g0 <= -80.0f) ? 0.0f : (g0 >= 80.0f ? g0 : (g0 / (1.0f + __expf(-g0))));
                const float h0_raw = silu0 * u0;
                const float h0 = isfinite(h0_raw) ? h0_raw : 0.0f;
                float amax = fabsf(h0);
                amax = i8_dpp_max_f32<16>(amax);
                const float d_inv = (amax > 0.0f && isfinite(amax)) ? (127.0f / amax) : 0.0f;
                block_q8_1* hb = hq + (size_t) e * nb + 2 * blockIdx.y + half;
                hb->qs[lane] = i8_code(h0, d_inv, amax);
                if (lane == 0) i8_put_scale(hb, amax, d_inv);
            }
            }}
    } else {
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            if (ebase + j < nv) {
            const int e = e_lo + ebase + j;
            float* o = out + (size_t) ent_idx[e] * L.n_embd + (size_t) blockIdx.y * 128 + lane;
#pragma unroll
            for (int i = 0; i < 4; ++i) o[32 * i] = acc[j][i];
        }}
    }
}
