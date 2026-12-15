// Split from engine/src/kernels/cuda/qsa_prompt_attn.cu (Wave 23 modular split: S6 HIP RDNA3 WMMA prompt attention).
// RX 7800 XT (gfx1101, Wave32, ROCm 10.2 / HIP) EXCLUSIVE:
//   - Specializes directly to gfx1101 Wave32 16x16x16 WMMA (PA_KL=16, uint4 16B K-loads, v_wmma_f32_16x16x16_{f16,bf16}_w32).
//   - Replaces __shfl(row, nt * 16 + col) (4 ds_bpermute LDS ops/chunk) with 2 register-only __builtin_amdgcn_permlanex16 ops.
//   - Pure gfx1101 WGP-safe lgkmcnt(0)-only LDS barrier (hip_lds_barrier).
//   - Tuned __launch_bounds__(THREADS, 3) on prompt_attn_wmma_kernel.
//   - Strips dead gfx12 / non-WMMA trap branches while preserving all public hooks and dynamic env toggles.
namespace {

#if defined(__HIPCC__)
constexpr int PA_KL = 16;
#define PA_ROW(i, half) (2 * (i) + (half))

typedef _Float16 wh8 __attribute__((ext_vector_type(PA_KL)));
typedef _Float16 wh2 __attribute__((ext_vector_type(2)));
typedef short wb8 __attribute__((ext_vector_type(PA_KL)));
typedef float wf8 __attribute__((ext_vector_type(8)));
struct PaVec8U32 { uint32_t w[8]; };
constexpr int WCH = 32;          // cells per chunk (two 16-cell tiles)

// TR (STRATA_PA_TRIM): rows = G instead of 16 in part/p/alpha/lsum/mrow, plus 4x4 quad-DPP packed
// S.v4 (0 bank conflicts via XOR swizzle) and aliased part/p union (protected by uniform cross-chunk barrier).
template <int R>
struct alignas(16) SmemWT {
    union {
        float part[4][R][WCH + 1];   // q.k per dim group (written after cross-chunk barrier)
        float p[R][WCH + 1];         // softmax weights (aliases part[0], same-thread WAR in softmax)
    };
    union {
        uint32_t v4[4][WCH / 4][64]; // 4x4 quad-DPP packed V codes, XOR-swizzled by (cg << 2), 0 bank conflicts
        uint4 v_loom[4][WCH][4];     // CellLoom raw V codes: 32 cells x 4 uint4 (64 B), XOR-swizzled by (cell & 3)
    };
    float vs[4][WCH];                // V scale per (group, cell)
    float qmax[4];
    float alpha[R];
    float lsum[R];
    float mrow[R];
    uint32_t valid_mask;             // bit c (0..31): cell c has a resident pool row
};

// WGP-safe LDS-only barrier for gfx1101 / ROCm 10.2: prevents clang from dropping lgkmcnt(0) before s_barrier
// in WGP mode while keeping in-flight global memory loads (vmcnt) active.
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__)
#define STRATA_PA_RDNA3_DEVICE 1
#else
#define STRATA_PA_RDNA3_DEVICE 0
#endif

__device__ __forceinline__ void hip_lds_barrier() {
    STRATA_HIP_LDS_BARRIER();
}

__device__ __forceinline__ wf8 wmma_f16(wh8 a, wh8 b, wf8 c) {
#if STRATA_PA_RDNA3_DEVICE
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
    (void) a; (void) b;
    return c;
#endif
}

__device__ __forceinline__ wh8 i8_to_h(const uint32_t* x) {   // PA_KL codes, exact: |code| <= 128
    wh8 h;
#pragma unroll
    for (int i = 0; i < PA_KL; ++i) h[i] = (_Float16) (int) (int8_t) (x[i / 4] >> (8 * (i % 4)));
    return h;
}

// CellLoom packed int8 -> exact FP16 (gfx1101): v_perm_b32 + v_pk_add_f16(-1152.0h), bit-exact for all int8_t.
__device__ __forceinline__ wh8 i8_to_h_packed(const uint32_t* x) {
#if STRATA_PA_RDNA3_DEVICE
    const wh2 kSub = __builtin_bit_cast(wh2, 0xe480e480u);   // {-1152.0h, -1152.0h}
    PaVec8U32 out;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint32_t u  = x[k] ^ 0x80808080u;
        const uint32_t p0 = __builtin_amdgcn_perm(0x64646464u, u, 0x07010700u);
        const uint32_t p1 = __builtin_amdgcn_perm(0x64646464u, u, 0x07030702u);
        const wh2 h0 = __builtin_bit_cast(wh2, p0) + kSub;
        const wh2 h1 = __builtin_bit_cast(wh2, p1) + kSub;
        out.w[2 * k]     = __builtin_bit_cast(uint32_t, h0);
        out.w[2 * k + 1] = __builtin_bit_cast(uint32_t, h1);
    }
    return __builtin_bit_cast(wh8, out);
#else
    return i8_to_h(x);
#endif
}

__device__ __forceinline__ wf8 wmma_bf16(wb8 a, wb8 b, wf8 c) {
#if STRATA_PA_RDNA3_DEVICE
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
#else
    (void) a; (void) b;
    return c;
#endif
}

__device__ __forceinline__ short f32_to_bf16_s(float f) {
    return static_cast<short>(strata::kernels::rdna3_bf16_fa::f32_to_bf16_rne(f));
}

__device__ __forceinline__ wb8 i8_to_b(const uint32_t* x) {   // PA_KL int8 codes -> exact BF16 (|code| <= 128)
    wb8 b;
#pragma unroll
    for (int i = 0; i < PA_KL; ++i) b[i] = f32_to_bf16_s((float) (int) (int8_t) (x[i / 4] >> (8 * (i % 4))));
    return b;
}

// SPLIT = true (default): q and p carried as FP16 hi + lo pairs (two WMMAs each: FP32-level). S23 (opt-in
// STRATA_PA_FAST=1): SPLIT = false, one FP16 image each - half the matrix work, rounding-level (FP16 attention).
// GATE = true (STRATA_QSA_FUSE_GATE): the attention output gate of the QSA layer in the epilogue.
// RPF (STRATA_PA_RPF): chunk ci + 1's id and page-table reads are issued before chunk ci's compute.
template <bool SPLIT, bool GATE, bool RPF, int TR, bool BF16 = false, bool NT_KV = false, int CELL_LOOM = 0>
__device__ __forceinline__ void prompt_attn_wmma_body(const float* __restrict__ q, QsaAttnPools p,
                                                      const int32_t* __restrict__ ids,
                                                      const int32_t* __restrict__ steps, int n_kv_heads,
                                                      int page_size, float scale_log2,
                                                      float* __restrict__ attn, int cap,
                                                      const float* __restrict__ qf,
                                                      uint16_t* __restrict__ o16, int64_t ld16) {
    constexpr int R = TR ? G : 16;
    __shared__ __align__(16) SmemWT<R> S;
    static_assert(sizeof(S) <= 65536u, "prompt_attn_wmma_body LDS exceeds gfx1101 64 KB/CU");
    const int qi = blockIdx.x, kvh = blockIdx.y;
    const int n_head = n_kv_heads * G;
    q += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    attn += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    if (ids) ids += (size_t) qi * cap;
    const int n = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int col = lane & 15, half = lane >> 4;   // fragment column / k half
    const int dim0 = warp * 64;

    float qm = 0.0f;
    for (int i = t; i < G * HD; i += THREADS) qm = fmaxf(qm, fabsf(q[i]));
    qm = qsa_pa_warp_max_desc(qm);
    if (lane == 0) S.qmax[warp] = qm;
    if (t < R) { S.mrow[t] = -INFINITY; S.lsum[t] = 0.0f; S.alpha[t] = 0.0f; }
    hip_lds_barrier();
    qm = fmaxf(fmaxf(S.qmax[0], S.qmax[1]), fmaxf(S.qmax[2], S.qmax[3]));
    int qe = 0;
    if (qm > 0.0f && isfinite(qm)) frexpf(qm, &qe);
    const float qup = ldexpf(1.0f, 14 - qe), qdown = ldexpf(scale_log2, qe - 14);
    // q A fragments of this wave's 64 dims: row = col (heads 12..15 zero), k = dim0 + kk*16 + i (gfx1101 holds all 16 k per lane)
    wh8 qh[4], ql[4];
    wb8 qb[4];
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        float x[PA_KL];
        if (col < G) {
            const float4* src = reinterpret_cast<const float4*>(q + (size_t) col * HD + dim0 + kk * 16);
#pragma unroll
            for (int j = 0; j < PA_KL / 4; ++j) {
                const float4 a = src[j];
                x[4 * j] = a.x; x[4 * j + 1] = a.y; x[4 * j + 2] = a.z; x[4 * j + 3] = a.w;
            }
        } else {
#pragma unroll
            for (int i = 0; i < PA_KL; ++i) x[i] = 0.0f;
        }
#pragma unroll
        for (int i = 0; i < PA_KL; ++i) {
            const float v = x[i] * qup;
            if constexpr (BF16) {
                qb[kk][i] = f32_to_bf16_s(v);
            } else {
                const _Float16 hi = (_Float16) v;
                qh[kk][i] = hi;
                if constexpr (SPLIT) ql[kk][i] = (_Float16) (v - (float) hi);
            }
        }
    }

    wf8 acc[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[j] = wf8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const int n_chunks = (n + WCH - 1) / WCH;
    const bool ps_pow2 = (page_size > 0) && ((page_size & (page_size - 1)) == 0);
    const int ps_shift = ps_pow2 ? (__ffs(page_size) - 1) : 0;
    const int ps_mask = page_size - 1;
    // Hoist wave-invariant Q8 K/V and scale base pointers out of the chunk loop.
    const uint16_t* const k_scale_base = p.k_scale + warp;
    const uint16_t* const v_scale_base = p.v_scale + warp;
    const int8_t* const k_q_base = p.k_q + dim0;
    const int8_t* const v_q_base = p.v_q + dim0;
    // chunk ci's cell for this lane (lane = cell index): its pool row, or -1 (past the selection, or non-resident page)
    auto row_of = [&](int ci) -> long long {
        const int c0 = ci * WCH;
        long long r = -1;
        if (c0 + lane < n) {
            const int cell = ids ? __ldg(ids + c0 + lane) : (c0 + lane);
            if (cell >= 0) {
                const int blk = ps_pow2 ? (cell >> ps_shift) : (cell / page_size);
                const int off = ps_pow2 ? (cell & ps_mask)   : (cell % page_size);
                const long long page = (long long) __ldg(p.page_table + blk);
                if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + off;
            }
        }
        return r;
    };
    // a chunk's global reads: this wave's V slice (64 bytes of each row) and V scale, and the K fragments (16
    // consecutive codes per lane via uint4) and K scales of its two 16-cell tiles
    // R28: Each lane loads only its own cell's K (1x instead of 2x) and exchanges B-fragments across half-waves via permlanex16.
    // R35: Store raw u16 k_scale/v_scale bits in Chunk so all K/V/scale global loads issue back-to-back without
    //      intermediate FP16->FP32 waitcnt stalls; defer ksc/vsc conversion to their exact consumption points.
    struct Chunk {
        long long row;
        uint4 v[4];
        uint16_t ksc_bits, vsc_bits;
        uint32_t kx[4][PA_KL / 4];
    };
    auto fetch = [&](long long row, Chunk& d) {
        d.row = row;
        d.ksc_bits = 0u;
        d.vsc_bits = 0u;
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
#pragma unroll
            for (int i = 0; i < PA_KL / 4; ++i) d.kx[kk][i] = 0;
        }
        d.v[0] = d.v[1] = d.v[2] = d.v[3] = make_uint4(0, 0, 0, 0);
        if (row >= 0) {
            const long long row_scale_off = row * (HD / KV_Q8_GROUP);
            const long long row_kv_off = row * HD;
            d.ksc_bits = kv_load_u16<NT_KV>(k_scale_base + row_scale_off);
            const uint4* ksrc = reinterpret_cast<const uint4*>(k_q_base + row_kv_off);
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const uint4 v = kv_load_u4<NT_KV>(ksrc + kk);
                d.kx[kk][0] = v.x; d.kx[kk][1] = v.y; d.kx[kk][2] = v.z; d.kx[kk][3] = v.w;
            }
            const uint4* vsrc = reinterpret_cast<const uint4*>(v_q_base + row_kv_off);
            d.v[0] = kv_load_u4<NT_KV>(vsrc);     d.v[1] = kv_load_u4<NT_KV>(vsrc + 1);
            d.v[2] = kv_load_u4<NT_KV>(vsrc + 2); d.v[3] = kv_load_u4<NT_KV>(vsrc + 3);
            d.vsc_bits = kv_load_u16<NT_KV>(v_scale_base + row_scale_off);
        }
    };
    auto chunk = [&](const Chunk& cd, int ci) {
        if (warp == 0) {
            const uint32_t vm = static_cast<uint32_t>(__ballot(cd.row >= 0));
            if (lane == 0) S.valid_mask = vm;
        }
        // q.k over this wave's 64 dims for two 16-cell tiles, exchanging converted B-fragments across half-waves.
        wf8 s0 = wf8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        wf8 s1 = wf8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            if constexpr (BF16) {
                const wb8 b_self = i8_to_b(cd.kx[kk]);
                const PaVec8U32 ps = __builtin_bit_cast(PaVec8U32, b_self);
                PaVec8U32 po;
#pragma unroll
                for (int w = 0; w < 8; ++w)
                    po.w[w] = static_cast<uint32_t>(__builtin_amdgcn_permlanex16(ps.w[w], ps.w[w], 0x76543210u, 0xfedcba98u, false, false));
                const wb8 b_other = __builtin_bit_cast(wb8, po);
                const wb8 b0 = (half == 0) ? b_self : b_other;
                const wb8 b1 = (half == 1) ? b_self : b_other;
                s0 = wmma_bf16(qb[kk], b0, s0);
                s1 = wmma_bf16(qb[kk], b1, s1);
            } else {
                wh8 b_self;
                if constexpr (CELL_LOOM >= 1) b_self = i8_to_h_packed(cd.kx[kk]);
                else b_self = i8_to_h(cd.kx[kk]);
                const PaVec8U32 ps = __builtin_bit_cast(PaVec8U32, b_self);
                PaVec8U32 po;
#pragma unroll
                for (int w = 0; w < 8; ++w)
                    po.w[w] = static_cast<uint32_t>(__builtin_amdgcn_permlanex16(ps.w[w], ps.w[w], 0x76543210u, 0xfedcba98u, false, false));
                const wh8 b_other = __builtin_bit_cast(wh8, po);
                const wh8 b0 = (half == 0) ? b_self : b_other;
                const wh8 b1 = (half == 1) ? b_self : b_other;
                s0 = wmma_f16(qh[kk], b0, s0);
                if constexpr (SPLIT) s0 = wmma_f16(ql[kk], b0, s0);
                s1 = wmma_f16(qh[kk], b1, s1);
                if constexpr (SPLIT) s1 = wmma_f16(ql[kk], b1, s1);
            }
        }
        // Deferred k_scale conversion & half-wave exchange: k_scale latency stays hidden behind q.k WMMA.
        const float ks_raw = __half2float(__ushort_as_half(cd.ksc_bits));
        const float ksc = isfinite(ks_raw) ? ks_raw : 0.0f;
        const float ksc_other = __int_as_float(__builtin_amdgcn_permlanex16(
            __float_as_int(ksc), __float_as_int(ksc), 0x76543210u, 0xfedcba98u, false, false));
        const float ksc0 = (half == 0) ? ksc : ksc_other;
        const float ksc1 = (half == 1) ? ksc : ksc_other;
        // Uniform cross-chunk barrier: ensure all waves finished reading S.p from chunk ci - 1 before overwriting S.part[0].
        if (ci > 0) hip_lds_barrier();
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (!TR || PA_ROW(i, half) < G) {
                S.part[warp][PA_ROW(i, half)][col]      = s0[i] * ksc0;
                S.part[warp][PA_ROW(i, half)][16 + col] = s1[i] * ksc1;
            }
        }
        hip_lds_barrier();
        // online softmax over the four groups' sum (fixed order): row t/8, 4 cells per thread
        if (!TR || t < G * 8) {   // (TR: the 4th wave has only the padding rows 12..15 and skips: a whole wave, so the shuffles stay uniform)
            const int r = t >> 3, sub = t & 7;
            const uint32_t vmask = S.valid_mask;
            float x[4], mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = sub * 4 + j;
                x[j] = ((vmask >> c) & 1u)
                           ? (((S.part[0][r][c] + S.part[1][r][c]) + S.part[2][r][c]) + S.part[3][r][c]) * qdown
                           : -INFINITY;
                mx = fmaxf(mx, x[j]);
            }
            mx = qsa_pa_sub8_max_asc(mx);
            const float m_old = S.mrow[r];
            const float m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float e = (isfinite(x[j]) && isfinite(m_new)) ? exp2f(x[j] - m_new) : 0.0f;
                S.p[r][sub * 4 + j] = e;
                sum += e;
            }
            sum = qsa_pa_sub8_sum_asc(sum);
            if (sub == 0) {
                const float a = (isfinite(m_old) && isfinite(m_new)) ? exp2f(m_old - m_new) : 0.0f;
                S.alpha[r] = a;
                S.lsum[r] = fmaf(S.lsum[r], a, sum);
                S.mrow[r] = m_new;
            }
        }
        // R28/R35: Delayed wave-private S.v / S.vs staging after softmax so V + v_scale gathers overlap with q.k WMMA + softmax.
        const float vs_raw = __half2float(__ushort_as_half(cd.vsc_bits));
        const float vsc = isfinite(vs_raw) ? vs_raw : 0.0f;
        float vmax = qsa_pa_warp_max_desc(vsc);
        const bool vmax_ok = (vmax > 0.0f && isfinite(vmax));
        const float vup = vmax_ok ? 16384.0f / vmax : 0.0f;
        const float vdown = vmax_ok ? vmax * (1.0f / 16384.0f) : 0.0f;
        if constexpr (CELL_LOOM >= 2 && !BF16) {
            const int sw = lane & 3;
            S.v_loom[warp][lane][0 ^ sw] = cd.v[0];
            S.v_loom[warp][lane][1 ^ sw] = cd.v[1];
            S.v_loom[warp][lane][2 ^ sw] = cd.v[2];
            S.v_loom[warp][lane][3 ^ sw] = cd.v[3];
            S.vs[warp][lane] = vsc * vup;
        } else {
            const int cg = lane >> 2, ql = lane & 3;
            const uint32_t sel1 = (ql & 1) ? 0x03070105u : 0x06020400u;
            const uint32_t sel2 = (ql & 2) ? 0x03020706u : 0x05040100u;
            const uint32_t words[16] = {
                cd.v[0].x, cd.v[0].y, cd.v[0].z, cd.v[0].w,
                cd.v[1].x, cd.v[1].y, cd.v[1].z, cd.v[1].w,
                cd.v[2].x, cd.v[2].y, cd.v[2].z, cd.v[2].w,
                cd.v[3].x, cd.v[3].y, cd.v[3].z, cd.v[3].w,
            };
#pragma unroll
            for (int g = 0; g < 16; ++g) {
                const uint32_t x = words[g];
#if STRATA_PA_RDNA3_DEVICE
                const uint32_t x1 = static_cast<uint32_t>(__builtin_amdgcn_update_dpp(x, x, 0xB1, 0xf, 0xf, false));
                const uint32_t y  = __builtin_amdgcn_perm(x1, x, sel1);
                const uint32_t y2 = static_cast<uint32_t>(__builtin_amdgcn_update_dpp(y, y, 0x4E, 0xf, 0xf, false));
                const uint32_t z  = __builtin_amdgcn_perm(y2, y, sel2);
#else
                const uint32_t z = 0u;
                (void) x; (void) sel1; (void) sel2;
#endif
                S.v4[warp][cg][(4 * g + ql) ^ (cg << 2)] = z;
            }
            S.vs[warp][lane] = vsc * vup;
        }
        hip_lds_barrier();
        // p.v over this wave's 64 dims: 4 tiles of 16 dims, 2 k-steps of 16 cells (4x fewer ds_read_b32 via S.v4)
        {
            wf8 tmp[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) tmp[j] = wf8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int cb = ks * 16;   // gfx1101: every lane holds all 16 cells of the k-step
                if constexpr (BF16) {
                    wb8 ab;
#pragma unroll
                    for (int i = 0; i < PA_KL; ++i) {
                        const float pv = (!TR || col < G ? S.p[col][cb + i] : 0.0f) * S.vs[warp][cb + i];
                        ab[i] = f32_to_bf16_s(pv);
                    }
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int d = j * 16 + col;
                        uint32_t vx[4];
#pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            const int cg = ks * 4 + q;
                            vx[q] = S.v4[warp][cg][d ^ (cg << 2)];
                        }
                        tmp[j] = wmma_bf16(ab, i8_to_b(vx), tmp[j]);
                    }
                } else {
                    wh8 ah, al;
#pragma unroll
                    for (int i = 0; i < PA_KL; ++i) {
                        const float pv = (!TR || col < G ? S.p[col][cb + i] : 0.0f) * S.vs[warp][cb + i];
                        const _Float16 hi = (_Float16) pv;
                        ah[i] = hi;
                        if constexpr (SPLIT) al[i] = (_Float16) (pv - (float) hi);
                    }
                    if constexpr (CELL_LOOM >= 2) {
                        const uint32_t* v_base = reinterpret_cast<const uint32_t*>(S.v_loom[warp]);
#if STRATA_PA_RDNA3_DEVICE
                        const wh2 kSub = __builtin_bit_cast(wh2, 0xe480e480u);   // {-1152.0h, -1152.0h}
                        PaVec8U32 b_u32[4];
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            const int c0 = cb + 2 * r;
                            const int c1 = c0 + 1;
                            const uint32_t x = v_base[c0 * 16 + (col ^ ((c0 & 3) << 2))];
                            const uint32_t y = v_base[c1 * 16 + (col ^ ((c1 & 3) << 2))];
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                const uint32_t sel  = 0x0c040c00u + static_cast<uint32_t>(j) * 0x00010001u;
                                const uint32_t pair = __builtin_amdgcn_perm(y, x, sel) ^ 0x64806480u;
                                const wh2 h = __builtin_bit_cast(wh2, pair) + kSub;
                                b_u32[j].w[r] = __builtin_bit_cast(uint32_t, h);
                            }
                        }
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const wh8 b = __builtin_bit_cast(wh8, b_u32[j]);
                            tmp[j] = wmma_f16(ah, b, tmp[j]);
                            if constexpr (SPLIT) tmp[j] = wmma_f16(al, b, tmp[j]);
                        }
#else
                        wh8 b_vec[4];
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            const int c0 = cb + 2 * r;
                            const int c1 = c0 + 1;
                            const uint32_t x = v_base[c0 * 16 + (col ^ ((c0 & 3) << 2))];
                            const uint32_t y = v_base[c1 * 16 + (col ^ ((c1 & 3) << 2))];
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                b_vec[j][2 * r]     = (_Float16) (int) (int8_t) (x >> (8 * j));
                                b_vec[j][2 * r + 1] = (_Float16) (int) (int8_t) (y >> (8 * j));
                            }
                        }
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            tmp[j] = wmma_f16(ah, b_vec[j], tmp[j]);
                            if constexpr (SPLIT) tmp[j] = wmma_f16(al, b_vec[j], tmp[j]);
                        }
#endif
                    } else {
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int d = j * 16 + col;
                            uint32_t vx[4];
#pragma unroll
                            for (int q = 0; q < 4; ++q) {
                                const int cg = ks * 4 + q;
                                vx[q] = S.v4[warp][cg][d ^ (cg << 2)];
                            }
                            wh8 b;
                            if constexpr (CELL_LOOM >= 1) b = i8_to_h_packed(vx);
                            else b = i8_to_h(vx);
                            tmp[j] = wmma_f16(ah, b, tmp[j]);
                            if constexpr (SPLIT) tmp[j] = wmma_f16(al, b, tmp[j]);
                        }
                    }
                }
            }
            float a[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int row = PA_ROW(i, half);
                a[i] = (row < R) ? S.alpha[row] : 0.0f;
            }
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[j][i] = fmaf(acc[j][i], a[i], tmp[j][i] * vdown);
        }
        // no barrier here: `v`/`vs` are this wave's own, and `p`/`alpha`/`valid` are rewritten only after the next
        // chunk's first barrier (which every wave reaches after its p.v)
    };
    if constexpr (RPF) {
        long long nrow = n_chunks > 0 ? row_of(0) : -1;
        for (int ci = 0; ci < n_chunks; ++ci) {
            Chunk d;
            fetch(nrow, d);
            if (ci + 1 < n_chunks) nrow = row_of(ci + 1);
            chunk(d, ci);
        }
    } else {
        for (int ci = 0; ci < n_chunks; ++ci) {
            Chunk d;
            fetch(row_of(ci), d);
            chunk(d, ci);
        }
    }
    float inv[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int row = PA_ROW(i, half);
        const float l = (row < R) ? S.lsum[row] : 0.0f;
        inv[i] = (l > 0.0f && isfinite(l)) ? 1.0f / l : 0.0f;
    }
    if constexpr (CELL_LOOM >= 2 && !BF16) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = PA_ROW(i, half);
            if (row < G) {
                const float inv_i = inv[i];
                if constexpr (GATE) {
                    const int h = kvh * G + row, d0 = dim0 + 4 * col;
                    const float* qf_ptr = qf + (size_t) qi * n_head * 2 * HD + (size_t) h * 2 * HD + HD + d0;
                    uint16_t* o16_ptr = o16 + (size_t) qi * ld16 + (size_t) h * HD + d0;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float a = acc[j][i] * inv_i;
                        o16_ptr[j] = __half_as_ushort(__float2half_rn(
                            a * (1.0f / (1.0f + __expf(-qf_ptr[j])))));
                    }
                } else {
                    float* dst = attn + (size_t) row * HD + dim0 + 4 * col;
#pragma unroll
                    for (int j = 0; j < 4; ++j) dst[j] = acc[j][i] * inv_i;
                }
            }
        }
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int row = PA_ROW(i, half);
                if (row < G) {
                    if constexpr (GATE) {
                        const int h = kvh * G + row, d = dim0 + j * 16 + col;
                        const float a = acc[j][i] * inv[i];
                        o16[(size_t) qi * ld16 + (size_t) h * HD + d] =
                            __half_as_ushort(__float2half_rn(a * (1.0f / (1.0f + __expf(-qf[(size_t) qi * n_head * 2 * HD + (size_t) h * 2 * HD + HD + d])))));
                    } else {
                        attn[(size_t) row * HD + dim0 + j * 16 + col] = acc[j][i] * inv[i];
                    }
                }
            }
    }
}

template <bool SPLIT, bool GATE = false, bool RPF = false, int TR = 0, bool BF16 = false, bool NT_KV = false, int CELL_LOOM = 0>
__global__ void __launch_bounds__(THREADS, TR ? (G <= 8 ? 5 : 4) : 3) prompt_attn_wmma_kernel(const float* __restrict__ q, QsaAttnPools p,
                                                                      const int32_t* __restrict__ ids,
                                                                      const int32_t* __restrict__ steps, int n_kv_heads,
                                                                      int page_size, float scale_log2,
                                                                      float* __restrict__ attn, int cap,
                                                                      const float* __restrict__ qf = nullptr,
                                                                      uint16_t* __restrict__ o16 = nullptr, int64_t ld16 = 0) {
    prompt_attn_wmma_body<SPLIT, GATE, RPF, TR, BF16, NT_KV, CELL_LOOM>(q, p, ids, steps, n_kv_heads, page_size, scale_log2, attn, cap, qf, o16, ld16);
}

int hip_wmma_mode_env() {   // -1 unset (the arch default), 0 off, 1 forced, 2 auto
    static std::atomic<int> cached{-2};
    int v = cached.load(std::memory_order_acquire);
    if (v == -2) {
        const char* e = std::getenv("STRATA_HIP_WMMA");
        if (e == nullptr || e[0] == '\0') v = -1;
        else if (e[0] == '1') v = 1;
        else if (!std::strcmp(e, "auto")) v = 2;
        else v = 0;
        cached.store(v, std::memory_order_release);
    }
    return v;
}
std::atomic<bool> g_wmma_failed{false};

// Check runtime device architecture starts with "gfx11" before enabling RDNA3 Wave32 WMMA (cached per device).
int hip_wmma_arch(int dev) {
    if (dev < 0 || dev >= 64) return 3;
    static std::atomic<int> cached_arch[64]{};   // 0 unknown, 1 gfx11, 3 unsupported
    int arch = cached_arch[dev].load(std::memory_order_acquire);
    if (arch == 0) {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, dev) != hipSuccess) {
            (void) hipGetLastError();
            return 3;
        }
        arch = (std::strncmp(prop.gcnArchName, "gfx11", 5) == 0) ? 1 : 3;
        cached_arch[dev].store(arch, std::memory_order_release);
    }
    if (arch != 1) return 3;
    static std::atomic<bool> told{false};
    if (!told.load(std::memory_order_relaxed)) {
        const int mode = hip_wmma_mode_env();
        if (mode >= 1 && !told.exchange(true, std::memory_order_relaxed)) {
            std::fprintf(stderr, "strata: STRATA_HIP_WMMA: the prompt attention on matrix cores %s (gfx11)\n",
                         mode == 2 ? "chosen per call" : "on");
        }
    }
    return 1;
}

bool qsa_prefill_fuse_gfx11_on() {
    static std::atomic<int> cached{-1};
    int v = cached.load(std::memory_order_acquire);
    if (v < 0) {
        const char* e = std::getenv("STRATA_QSA_PREFILL_FUSE_GFX11");
        v = !(e != nullptr && e[0] == '0') ? 1 : 0;
        cached.store(v, std::memory_order_release);
    }
    return v != 0;
}

// Phase B2 (opt-in STRATA_RDNA3_BF16_FA=1, default OFF): native RDNA3 BF16 Wave32 16x16x16 WMMA QSA Flash Attention.
bool rdna3_bf16_fa_on() {
    static std::atomic<int> cached{-1};
    int v = cached.load(std::memory_order_acquire);
    if (v < 0) {
        v = strata::kernels::rdna3_bf16_fa::bf16_fa_env_enabled() ? 1 : 0;
        cached.store(v, std::memory_order_release);
    }
    return v != 0;
}

int64_t hip_wmma_min_q_env() {
    static std::atomic<int64_t> cached{std::numeric_limits<int64_t>::min()};
    int64_t v = cached.load(std::memory_order_acquire);
    if (v == std::numeric_limits<int64_t>::min()) {
        const char* eq = std::getenv("STRATA_HIP_WMMA_MIN_Q");
        v = eq ? (int64_t) std::atoll(eq) : (int64_t) 64;
        cached.store(v, std::memory_order_release);
    }
    return v;
}

int64_t hip_wmma_min_cap_env() {
    static std::atomic<int64_t> cached{std::numeric_limits<int64_t>::min()};
    int64_t v = cached.load(std::memory_order_acquire);
    if (v == std::numeric_limits<int64_t>::min()) {
        const char* ec = std::getenv("STRATA_HIP_WMMA_MIN_CAP");
        v = ec ? (int64_t) std::atoll(ec) : (int64_t) 0;
        cached.store(v, std::memory_order_release);
    }
    return v;
}

bool hip_wmma_auto_pick(int arch, int64_t n_q, int64_t cap) {
    if (arch != 1 || !qsa_prefill_fuse_gfx11_on()) return false;
    return n_q >= hip_wmma_min_q_env() && cap >= hip_wmma_min_cap_env();
}

bool hip_wmma_usable(int64_t n_q, int64_t cap) {
    const int mode = hip_wmma_mode_env();
    if (mode == 0 || g_wmma_failed.load(std::memory_order_relaxed)) return false;
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) { (void) hipGetLastError(); return false; }
    const int arch = hip_wmma_arch(dev);
    if (arch == 3) return false;
    if (mode == 1) return true;
    if (mode == 2) return hip_wmma_auto_pick(arch, n_q, cap);
    if (rdna3_bf16_fa_on()) return true;
    if (qsa_prefill_fuse_gfx11_on()) return hip_wmma_auto_pick(arch, n_q, cap);
    return false;
}

// STRATA_PA_TRIM (0 off, 1 padding rows out of LDS, 2 also 72-byte V rows; default PA_TRIM_DEFAULT) and STRATA_PA_RPF (0/1; default on).
constexpr int PA_TRIM_DEFAULT = 2;
int pa_trim_env() {
    static std::atomic<int> cached{std::numeric_limits<int>::min()};
    int v = cached.load(std::memory_order_acquire);
    if (v == std::numeric_limits<int>::min()) {
        const char* e = std::getenv("STRATA_PA_TRIM");
        v = (e != nullptr && e[0] != '\0') ? std::atoi(e) : PA_TRIM_DEFAULT;
        cached.store(v, std::memory_order_release);
    }
    return v;
}

bool pa_rpf_env() {
    static std::atomic<int> cached{-1};
    int v = cached.load(std::memory_order_acquire);
    if (v < 0) {
        const char* e = std::getenv("STRATA_PA_RPF");
        v = !(e != nullptr && e[0] == '0') ? 1 : 0;
        cached.store(v, std::memory_order_release);
    }
    return v != 0;
}

bool pa_stat_env() {
    static std::atomic<int> cached{-1};
    int v = cached.load(std::memory_order_acquire);
    if (v < 0) {
        v = std::getenv("STRATA_QSA_STAT") != nullptr ? 1 : 0;
        cached.store(v, std::memory_order_release);
    }
    return v != 0;
}

bool pa_fast_env() {
    static std::atomic<int> cached{-1};
    int v = cached.load(std::memory_order_acquire);
    if (v < 0) {
        const char* e = std::getenv("STRATA_PA_FAST");
        v = (e != nullptr && e[0] == '1') ? 1 : 0;
        cached.store(v, std::memory_order_release);
    }
    return v != 0;
}

int64_t pa_switch_min_t_env() {
    static std::atomic<int64_t> cached{std::numeric_limits<int64_t>::min()};
    int64_t v = cached.load(std::memory_order_acquire);
    if (v == std::numeric_limits<int64_t>::min()) {
        const char* e = std::getenv("STRATA_PF_SWITCH_MIN_T");
        v = e ? (int64_t) std::atoll(e) : (int64_t) 0;
        cached.store(v, std::memory_order_release);
    }
    return v;
}

// STRATA_QSA_CELL_LOOM (0 off [default], 1 packed K/V i8_to_h_packed on S.v4, 2 full CellLoom:
// packed K + fused V transpose/FP16 decode via v_perm_b32 + v_pk_add_f16 with contiguous 4*col+j epilogue).
int pa_cell_loom_env() {
    static std::atomic<int> cached{-1};
    int v = cached.load(std::memory_order_acquire);
    if (v < 0) {
        const char* e = std::getenv("STRATA_QSA_CELL_LOOM");
        if (e != nullptr && e[0] == '2') v = 2;
        else if (e != nullptr && e[0] == '1') v = 1;
        else v = 0;
        cached.store(v, std::memory_order_release);
        if (v > 0) {
            std::fprintf(stderr, "strata: STRATA_QSA_CELL_LOOM=%d (%s, gfx1101 FP16 WMMA)\n",
                         v, v == 2 ? "packed K + CellLoom fused V" : "packed K/V decode");
        }
    }
    return v;
}

template <bool SPLIT, bool GATE, bool NT_KV>
void pa_launch_nt(dim3 grid, cudaStream_t st, const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                  int n_kv_heads, int page_size, float scale_log2, float* attn, int cap, const float* qf, uint16_t* o16, int64_t ld16) {
    const int trim = pa_trim_env();
    const bool rpf = pa_rpf_env();
    if (rdna3_bf16_fa_on()) {
#define STRATA_PA_BF16(R, T) prompt_attn_wmma_kernel<false, GATE, R, T, true, NT_KV, 0><<<grid, THREADS, 0, st>>>(q, pools, ids, steps, n_kv_heads, page_size, scale_log2, attn, cap, qf, o16, ld16)
        if (trim >= 1) { if (rpf) STRATA_PA_BF16(true, 1); else STRATA_PA_BF16(false, 1); }
        else { if (rpf) STRATA_PA_BF16(true, 0); else STRATA_PA_BF16(false, 0); }
#undef STRATA_PA_BF16
        return;
    }
#define STRATA_PA_L(R, T, CL) prompt_attn_wmma_kernel<SPLIT, GATE, R, T, false, NT_KV, CL><<<grid, THREADS, 0, st>>>(q, pools, ids, steps, n_kv_heads, page_size, scale_log2, attn, cap, qf, o16, ld16)
    const int cell_loom = pa_cell_loom_env();
    if (trim >= 1) {
        if (rpf) {
            if (cell_loom == 2) STRATA_PA_L(true, 1, 2);
            else if (cell_loom == 1) STRATA_PA_L(true, 1, 1);
            else STRATA_PA_L(true, 1, 0);
        } else {
            STRATA_PA_L(false, 1, 0);
        }
    } else {
        if (rpf) STRATA_PA_L(true, 0, 0); else STRATA_PA_L(false, 0, 0);
    }
#undef STRATA_PA_L
}

template <bool SPLIT, bool GATE>
void pa_launch(dim3 grid, cudaStream_t st, const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
               int n_kv_heads, int page_size, float scale_log2, float* attn, int cap, const float* qf, uint16_t* o16, int64_t ld16) {
    constexpr uint64_t kInt8BytesPerCell = 2ULL * (static_cast<uint64_t>(HD) + static_cast<uint64_t>(HD / KV_Q8_GROUP) * 2ULL);
    const uint64_t active_bytes = estimate_kv_working_set_bytes(static_cast<int64_t>(grid.x), cap, n_kv_heads, kInt8BytesPerCell);
    if (kv_mall_stream_nt(active_bytes)) {
        pa_launch_nt<SPLIT, GATE, true>(grid, st, q, pools, ids, steps, n_kv_heads, page_size, scale_log2, attn, cap, qf, o16, ld16);
    } else {
        pa_launch_nt<SPLIT, GATE, false>(grid, st, q, pools, ids, steps, n_kv_heads, page_size, scale_log2, attn, cap, qf, o16, ld16);
    }
}

bool launch_wmma(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                 const QsaShapes& s, float* attn, int64_t n_q, cudaStream_t st, const float* gate_qf = nullptr,
                 uint16_t* gate_o16 = nullptr, int64_t gate_ld = 0) {
    {   // STRATA_QSA_STAT=1 (diagnostic): how much consecutive queries' selections overlap
        const bool stat_on = pa_stat_env();
        static std::atomic<int> stat_calls{0};
        const int call_no = stat_on && n_q >= 2048 ? stat_calls.fetch_add(1, std::memory_order_relaxed) + 1 : 0;
        if (call_no >= 1 && call_no <= 4 && ids != nullptr) {
            cudaStreamSynchronize(st);
            std::vector<int32_t> h((size_t) (n_q * cap)), hs((size_t) (n_q * kStepCount));
            cudaMemcpy(h.data(), ids, h.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(hs.data(), steps, hs.size() * 4, cudaMemcpyDeviceToHost);
            for (int R : {4, 8, 16, 32}) {
                double mean_n = 0, mean_u = 0; int64_t groups = 0;
                for (int64_t g0 = n_q / 2; g0 + R <= n_q; g0 += 4 * R) {
                    std::vector<int32_t> all;
                    int64_t sum_n = 0;
                    for (int r = 0; r < R; ++r) {
                        const int n = hs[(size_t) (g0 + r) * kStepCount + kStepWidth];
                        sum_n += n;
                        all.insert(all.end(), h.begin() + (size_t) (g0 + r) * cap, h.begin() + (size_t) (g0 + r) * cap + n);
                    }
                    std::sort(all.begin(), all.end());
                    const int64_t u = std::unique(all.begin(), all.end()) - all.begin();
                    mean_n += (double) sum_n / R; mean_u += (double) u; ++groups;
                }
                if (groups) std::fprintf(stderr, "strata qsa stat: call %d n_q %lld cap %lld rows/group %d: mean selection %.0f, mean union %.0f (x%.2f; K/V reads per row %.2fx lower)\n",
                                         call_no, (long long) n_q, (long long) cap, R, mean_n / groups, mean_u / groups, mean_u / mean_n, R * mean_n / mean_u);
            }
        }
    }
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    const bool fast = pa_fast_env();
    const int64_t min_t = pa_switch_min_t_env();
    for (int64_t q0 = 0; q0 < n_q; q0 += 65535) {
        const int64_t nb = n_q - q0 < 65535 ? n_q - q0 : 65535;
        const dim3 grid((unsigned) nb, (unsigned) s.n_head_kv);
        const float* qq = q + q0 * s.n_head * HD;
        const int32_t* idq = ids ? (ids + q0 * cap) : nullptr;
        const int32_t* stq = steps + q0 * kStepCount;
        if (gate_qf != nullptr) {   // STRATA_QSA_FUSE_GATE: the gated FP16 image straight from the epilogue
            const float* qfq = gate_qf + (size_t) q0 * s.n_head * 2 * HD;
            uint16_t* o16q = gate_o16 + (size_t) q0 * gate_ld;
            if (fast && n_q >= min_t)
                pa_launch<false, true>(grid, st, qq, pools, idq, stq, (int) s.n_head_kv, (int) s.page_size, scale_log2, nullptr, (int) cap, qfq, o16q, gate_ld);
            else
                pa_launch<true, true>(grid, st, qq, pools, idq, stq, (int) s.n_head_kv, (int) s.page_size, scale_log2, nullptr, (int) cap, qfq, o16q, gate_ld);
        } else if (fast && n_q >= min_t)
            pa_launch<false, false>(grid, st, qq, pools, idq, stq, (int) s.n_head_kv, (int) s.page_size, scale_log2, attn + q0 * s.n_head * HD, (int) cap, nullptr, nullptr, 0);
        else
            pa_launch<true, false>(grid, st, qq, pools, idq, stq, (int) s.n_head_kv, (int) s.page_size, scale_log2, attn + q0 * s.n_head * HD, (int) cap, nullptr, nullptr, 0);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_prompt_attn_batch (wmma): %s; the FP32 prompt attention runs from here on\n", cudaGetErrorString(e));
        g_wmma_failed.store(true);
        return false;
    }
    return true;
}

#endif  // defined(__HIPCC__)

}  // namespace
