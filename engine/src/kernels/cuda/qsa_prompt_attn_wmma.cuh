// Split from engine/src/kernels/cuda/qsa_prompt_attn.cu (Wave 23 modular split: S6 HIP RDNA3 WMMA prompt attention).
// RX 7800 XT (gfx1101, Wave32, ROCm 10.2 / HIP) EXCLUSIVE:
//   - Specializes directly to gfx1101 Wave32 16x16x16 WMMA (PA_KL=16, uint4 16B K-loads, v_wmma_f32_16x16x16_{f16,bf16}_w32).
//   - Replaces __shfl(row, nt * 16 + col) (4 ds_bpermute LDS ops/chunk) with 2 register-only __builtin_amdgcn_permlanex16 ops.
//   - Pure gfx1101 WGP-safe lgkmcnt(0)-only LDS barrier (hip_lds_barrier).
//   - Tuned __launch_bounds__(THREADS, 3) on prompt_attn_wmma_kernel.
//   - Strips dead gfx12 / non-WMMA trap branches while preserving all public hooks and dynamic env toggles.
namespace {

#if defined(__HIPCC__)
#if defined(__HIP_PLATFORM_AMD__)
#include "../../prefill/qsa_prompt_attn_wave2_gfx1101.hpp"
#endif
constexpr int PA_KL = 16;
#define PA_ROW(i, half) (2 * (i) + (half))

typedef _Float16 wh8 __attribute__((ext_vector_type(PA_KL)));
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
    uint32_t v4[4][WCH / 4][64];     // 4x4 quad-DPP packed V codes, XOR-swizzled by (cg << 2), 0 bank conflicts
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
#if STRATA_PA_RDNA3_DEVICE
    // Bit-exact RDNA3 v_perm_b32 + v_pk_add_f16: 0x6400 | (b ^ 0x80) = 1024 + (b + 128) = 1152 + b (exact for int8 [-128..127]).
    typedef _Float16 wh2 __attribute__((ext_vector_type(2)));
    const wh2 off = {(_Float16) -1152.0f, (_Float16) -1152.0f};
    uint32_t hw[8];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint32_t u = x[k] ^ 0x80808080u;
        const uint32_t lo_p = __builtin_amdgcn_perm(0x64646464u, u, 0x07010700u);
        const uint32_t hi_p = __builtin_amdgcn_perm(0x64646464u, u, 0x07030702u);
        hw[2 * k + 0] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(wh2, lo_p) + off);
        hw[2 * k + 1] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(wh2, hi_p) + off);
    }
    return __builtin_bit_cast(wh8, hw);
#else
    wh8 h;
#pragma unroll
    for (int i = 0; i < PA_KL; ++i) h[i] = (_Float16) (int) (int8_t) (x[i / 4] >> (8 * (i % 4)));
    return h;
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
    return static_cast<short>(::strata::kernels::rdna3_bf16_fa::f32_to_bf16_rne(f));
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
template <bool SPLIT, bool GATE, bool RPF, int TR, bool BF16 = false, bool NT_KV = false, bool IDENTITY = false, bool PAGE_WAVE = false, bool STAGE_ROWS = false, bool STAGE_Q = false>
__device__ __forceinline__ void prompt_attn_wmma_body(const float* __restrict__ q, QsaAttnPools p,
                                                      const int32_t* __restrict__ ids,
                                                      const int32_t* __restrict__ steps, int n_kv_heads,
                                                      int page_size, float scale_log2,
                                                      float* __restrict__ attn, int cap,
                                                      const float* __restrict__ qf,
                                                      uint16_t* __restrict__ o16, int64_t ld16, int identity_pages) {
    constexpr int R = TR ? G : 16;
    __shared__ __align__(16) SmemWT<R> S;
    static_assert(sizeof(S) <= 65536u, "prompt_attn_wmma_body LDS exceeds gfx1101 64 KB/CU");
    const int qi = blockIdx.x, kvh = blockIdx.y;
    const int n_head = n_kv_heads * G;
    q += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    if constexpr (!GATE) attn += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    ids += (size_t) qi * cap;
    const int n = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int col = lane & 15, half = lane >> 4;   // fragment column / k half
    const int dim0 = warp * 64;

    // FlashInfer decode.cuh (1f30a397) shares paged offsets across
    // consumers. Here one non-softmax wave resolves arbitrary selected
    // ranks, then all four Wave32 dimension slices consume the same row.
    // Unlike that CUDA pipeline we need no cp.async or extra barrier.
    __shared__ __align__(16) long long staged_rows[STAGE_ROWS ? WCH : 1];
    auto publish = [&](int start) {
        staged_rows[lane] = qsa_staged_row4(start + lane, n, kvh,
            [&](int rank) { return __ldg(ids + rank); },
            [&](int blk) { return __ldg(p.page_table + blk); });
    };
    if constexpr (STAGE_ROWS) {
        static_assert(RPF && TR && !BF16 && !PAGE_WAVE && !IDENTITY);
        if (warp == 3) publish(0);  // published by the Q-max barrier below
    }

    float qm = 0.0f;
    for (int i = t; i < G * HD; i += THREADS) {
        const float v = q[i];
        qm = fmaxf(qm, fabsf(v));
        if constexpr (STAGE_Q && G == 8) {
            const int head = i / HD;
            S.v4[(i / 64) & 3][head][qsa_staged_q_slot(head, i & 63)] = __float_as_uint(v);
        }
    }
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
            if constexpr (STAGE_Q && G == 8) {
                // Q-max barrier publishes the full image. The first
                // Q.K barrier retires all Q reads before V reuses it.
#pragma unroll
                for (int j = 0; j < PA_KL; ++j)
                    x[j] = __uint_as_float(S.v4[warp][col][qsa_staged_q_slot(col, kk * 16 + j)]);
            } else {
                const float4* src = reinterpret_cast<const float4*>(q + (size_t) col * HD + dim0 + kk * 16);
#pragma unroll
                for (int j = 0; j < PA_KL / 4; ++j) {
                    const float4 a = src[j];
                    x[4 * j] = a.x; x[4 * j + 1] = a.y; x[4 * j + 2] = a.z; x[4 * j + 3] = a.w;
                }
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

    const bool dense = PAGE_WAVE && n == __ldg(steps + (size_t) qi * kStepCount + kStepNKv);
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
        if constexpr (PAGE_WAVE) {
            // Four consecutive output ranks meet at most two pages. Load
            // only their endpoints (even for the final short quad). Keep
            // exchange outside the endpoint and validity predicates so
            // every source lane participates, including lane 3 in a tail.
            const int rank = c0 + lane;
            int cell = rank;
            if (!dense) {
                const int i = lane & 3, base = rank - i;
                const int last_i = n - base >= 4 ? 3 : n - base - 1;
                int endpoint = 0;
                if (last_i >= 0 && (i == 0 || (i == 3 && last_i > 0)))
                    endpoint = __ldg(ids + base + (i == 0 ? 0 : last_i));
#if STRATA_PA_RDNA3_DEVICE
                const int first = __builtin_amdgcn_update_dpp(endpoint, endpoint, 0x00, 0xf, 0xf, false);
                const int last = __builtin_amdgcn_update_dpp(endpoint, endpoint, 0xff, 0xf, 0xf, false);
#else
                const int first = __shfl(endpoint, 0, 4), last = __shfl(endpoint, 3, 4);
#endif
                cell = qsa_page_quad_cell(i, last_i, first, last_i > 0 ? last : first);
            }
            const int owner = qsa_page_lane_owner(lane, cell);
            int page = -1;
            if (rank < n && lane == owner) page = __ldg(p.page_table + (cell >> 2));
            page = __shfl(page, owner, 32);
            return rank < n && page >= 0 ? (long long) page * 8 + kvh * 4 + (cell & 3) : -1;
        }
        long long r = -1;
        if (c0 + lane < n) {
            const int cell = __ldg(ids + c0 + lane);
            if constexpr (IDENTITY) {
                r = qsa_identity_row(cell, kvh, identity_pages);
            } else if (cell >= 0) {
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
                const wh8 b_self = i8_to_h(cd.kx[kk]);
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
        // The barrier above retires every read of the current map.
        // Refill alongside waves 0/1 doing softmax. The V staging barrier
        // publishes this map before the next iteration can read it.
        if constexpr (STAGE_ROWS) {
            if (warp == 3 && ci + 1 < n_chunks) publish((ci + 1) * WCH);
        }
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
        {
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
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int d = j * 16 + col;
                        uint32_t vx[4];
#pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            const int cg = ks * 4 + q;
                            vx[q] = S.v4[warp][cg][d ^ (cg << 2)];
                        }
                        const wh8 b = i8_to_h(vx);
                        tmp[j] = wmma_f16(ah, b, tmp[j]);
                        if constexpr (SPLIT) tmp[j] = wmma_f16(al, b, tmp[j]);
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
    if constexpr (STAGE_ROWS) {
        for (int ci = 0; ci < n_chunks; ++ci) {
            Chunk d;
            fetch(staged_rows[lane], d);
            chunk(d, ci);
        }
    } else if constexpr (RPF) {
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

template <bool SPLIT, bool GATE = false, bool RPF = false, int TR = 0, bool BF16 = false, bool NT_KV = false, bool IDENTITY = false, bool PAGE_WAVE = false>
__global__ void __launch_bounds__(THREADS, TR ? (G <= 8 ? 5 : 4) : 3) prompt_attn_wmma_kernel(const float* __restrict__ q, QsaAttnPools p,
                                                                      const int32_t* __restrict__ ids,
                                                                      const int32_t* __restrict__ steps, int n_kv_heads,
                                                                      int page_size, float scale_log2,
                                                                      float* __restrict__ attn, int cap,
                                                                      const float* __restrict__ qf = nullptr,
                                                                      uint16_t* __restrict__ o16 = nullptr, int64_t ld16 = 0, int identity_pages = 0) {
    prompt_attn_wmma_body<SPLIT, GATE, RPF, TR, BF16, NT_KV, IDENTITY, PAGE_WAVE>(q, p, ids, steps, n_kv_heads, page_size,
                                                                    scale_log2, attn, cap, qf, o16, ld16, identity_pages);
}

#if defined(__linux__) && !defined(STRATA_HIP_GFX906)
template <bool SPLIT, bool GATE, bool NT, bool STAGE_Q>
__global__ void __launch_bounds__(THREADS, G <= 8 ? 5 : 4) prompt_attn_staged_rows_kernel(
        const float* q, QsaAttnPools p, const int32_t* ids, const int32_t* steps, float scale,
        float* attn, int cap, const float* qf, uint16_t* o16, int64_t ld16) {
    prompt_attn_wmma_body<SPLIT, GATE, true, 1, false, NT, false, false, true, STAGE_Q>(
        q, p, ids, steps, 2, 4, scale, attn, cap, qf, o16, ld16, 0);
}

// Wave P4 (STRATA_PA_PAIR, default ON on gfx1101 for G=8 FP16 PA_FAST, =0 disables):
// Packs 2 consecutive queries (qi0, qi1) x 8 heads = 16 rows into a SINGLE 16x16x16 WMMA,
// filling 100% of WMMA M-rows (was 50% empty zeros) and 100% of softmax threads (128/128),
// while merging their sorted selected cell IDs on-the-fly so shared K/V cells are loaded ONCE.
struct alignas(16) SmemPair {
    union {
        float part[4][16][WCH + 1];
        float p[16][WCH + 1];
    };
    uint32_t v4[4][WCH / 4][64];
    float vs[4][WCH];
    float qmax[2][4];
    float alpha[16];
    float lsum[16];
    float mrow[16];
    int32_t id_buf0[64];
    int32_t id_buf1[64];
    int32_t u_cell[WCH];
    uint32_t u_m0;
    uint32_t u_m1;
    uint32_t valid_mask;
    int32_t u_p0;
    int32_t u_p1;
};

template <int Group, bool GATE, bool NT_KV>
__global__ void __launch_bounds__(THREADS, 3) prompt_attn_wmma_pair_kernel(
        const float* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ ids,
        const int32_t* __restrict__ steps, int n_kv_heads, int page_size, float scale_log2,
        float* __restrict__ attn, int cap, const float* __restrict__ qf,
        uint16_t* __restrict__ o16, int64_t ld16, int n_q) {
#if STRATA_PA_RDNA3_DEVICE
    static_assert(Group == G && Group == 8, "prompt_attn_wmma_pair_kernel requires G == 8");
    __shared__ __align__(16) SmemPair S;
    static_assert(sizeof(S) <= 65536u, "prompt_attn_wmma_pair_kernel LDS exceeds 64 KiB/CU");
    const int qi0 = 2 * (int) blockIdx.x;
    if (qi0 >= n_q) return;
    const int qi1 = qi0 + 1;
    const bool has1 = (qi1 < n_q);
    const int kvh = (int) blockIdx.y;
    const int n_head = n_kv_heads * G;
    const float* q0 = q + (size_t) qi0 * n_head * HD + (size_t) kvh * G * HD;
    const float* q1 = has1 ? (q + (size_t) qi1 * n_head * HD + (size_t) kvh * G * HD) : q0;
    const int32_t* ids0 = ids + (size_t) qi0 * cap;
    const int32_t* ids1 = has1 ? (ids + (size_t) qi1 * cap) : ids0;
    const int n0 = __ldg(steps + (size_t) qi0 * kStepCount + kStepWidth);
    const int n1 = has1 ? __ldg(steps + (size_t) qi1 * kStepCount + kStepWidth) : 0;
    const int nkv0 = __ldg(steps + (size_t) qi0 * kStepCount + kStepNKv);
    const int nkv1 = has1 ? __ldg(steps + (size_t) qi1 * kStepCount + kStepNKv) : 0;
    const bool both_dense = (n0 == nkv0) && (!has1 || n1 == nkv1);

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int col = lane & 15, half = lane >> 4;
    const int dim0 = warp * 64;

    float qm0 = 0.0f, qm1 = 0.0f;
    for (int i = t; i < G * HD; i += THREADS) {
        qm0 = fmaxf(qm0, fabsf(q0[i]));
        if (has1) qm1 = fmaxf(qm1, fabsf(q1[i]));
    }
    qm0 = qsa_pa_warp_max_desc(qm0);
    qm1 = qsa_pa_warp_max_desc(qm1);
    if (lane == 0) { S.qmax[0][warp] = qm0; S.qmax[1][warp] = qm1; }
    if (t < 16) { S.mrow[t] = -INFINITY; S.lsum[t] = 0.0f; S.alpha[t] = 0.0f; }
    hip_lds_barrier();

    qm0 = fmaxf(fmaxf(S.qmax[0][0], S.qmax[0][1]), fmaxf(S.qmax[0][2], S.qmax[0][3]));
    qm1 = fmaxf(fmaxf(S.qmax[1][0], S.qmax[1][1]), fmaxf(S.qmax[1][2], S.qmax[1][3]));
    int qe0 = 0, qe1 = 0;
    if (qm0 > 0.0f && isfinite(qm0)) frexpf(qm0, &qe0);
    if (qm1 > 0.0f && isfinite(qm1)) frexpf(qm1, &qe1);
    const float qup0 = ldexpf(1.0f, 14 - qe0), qdown0 = ldexpf(scale_log2, qe0 - 14);
    const float qup1 = ldexpf(1.0f, 14 - qe1), qdown1 = ldexpf(scale_log2, qe1 - 14);

    // Pack q0 (rows 0..7) and q1 (rows 8..15) into qh[4] -> 100% WMMA M-utilization!
    const bool is_q1 = (col >= G);
    const int qrow = col & 7;
    const float my_qup = is_q1 ? qup1 : qup0;
    const float* my_q = is_q1 ? q1 : q0;
    const bool active_row = !is_q1 || has1;
    wh8 qh[4];
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        if (active_row) {
            const float4* src = reinterpret_cast<const float4*>(my_q + (size_t) qrow * HD + dim0 + kk * 16);
#pragma unroll
            for (int j = 0; j < PA_KL / 4; ++j) {
                const float4 a = src[j];
                qh[kk][4 * j + 0] = (_Float16) (a.x * my_qup);
                qh[kk][4 * j + 1] = (_Float16) (a.y * my_qup);
                qh[kk][4 * j + 2] = (_Float16) (a.z * my_qup);
                qh[kk][4 * j + 3] = (_Float16) (a.w * my_qup);
            }
        } else {
#pragma unroll
            for (int i = 0; i < PA_KL; ++i) qh[kk][i] = (_Float16) 0.0f;
        }
    }

    wf8 acc[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[j] = wf8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const bool ps_pow2 = (page_size > 0) && ((page_size & (page_size - 1)) == 0);
    const int ps_shift = ps_pow2 ? (__ffs(page_size) - 1) : 0;
    const int ps_mask = page_size - 1;
    const uint16_t* const k_scale_base = p.k_scale + warp;
    const uint16_t* const v_scale_base = p.v_scale + warp;
    const int8_t* const k_q_base = p.k_q + dim0;
    const int8_t* const v_q_base = p.v_q + dim0;

    auto cell_to_row = [&](int cell) -> long long {
        if (cell < 0) return -1;
        const int blk = ps_pow2 ? (cell >> ps_shift) : (cell / page_size);
        const int off = ps_pow2 ? (cell & ps_mask)   : (cell % page_size);
        const long long page = (long long) __ldg(p.page_table + blk);
        return (page >= 0) ? (page * n_kv_heads + kvh) * page_size + off : -1;
    };

    struct KChunk {
        long long row;
        uint16_t ksc_bits;
        uint32_t kx[4][PA_KL / 4];
    };
    struct VChunk {
        uint4 v[4];
        uint16_t vsc_bits;
    };
    auto fetch_k = [&](long long row, KChunk& kd) {
        kd.row = row;
        kd.ksc_bits = 0u;
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)
#pragma unroll
            for (int i = 0; i < PA_KL / 4; ++i) kd.kx[kk][i] = 0u;
        if (row >= 0) {
            const long long row_scale_off = row * (HD / KV_Q8_GROUP);
            const long long row_kv_off = row * HD;
            kd.ksc_bits = kv_load_u16<NT_KV>(k_scale_base + row_scale_off);
            const uint4* ksrc = reinterpret_cast<const uint4*>(k_q_base + row_kv_off);
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const uint4 v = kv_load_u4<NT_KV>(ksrc + kk);
                kd.kx[kk][0] = v.x; kd.kx[kk][1] = v.y; kd.kx[kk][2] = v.z; kd.kx[kk][3] = v.w;
            }
        }
    };
    auto fetch_v = [&](long long row, VChunk& vd) {
        vd.vsc_bits = 0u;
        vd.v[0] = vd.v[1] = vd.v[2] = vd.v[3] = make_uint4(0, 0, 0, 0);
        if (row >= 0) {
            const long long row_scale_off = row * (HD / KV_Q8_GROUP);
            const long long row_kv_off = row * HD;
            const uint4* vsrc = reinterpret_cast<const uint4*>(v_q_base + row_kv_off);
            vd.v[0] = kv_load_u4<NT_KV>(vsrc);     vd.v[1] = kv_load_u4<NT_KV>(vsrc + 1);
            vd.v[2] = kv_load_u4<NT_KV>(vsrc + 2); vd.v[3] = kv_load_u4<NT_KV>(vsrc + 3);
            vd.vsc_bits = kv_load_u16<NT_KV>(v_scale_base + row_scale_off);
        }
    };

    // Session 10 Wave 1D (Lean 4 Theorem 60): split-phase software pipeline.
    // Issue V[cur] load BEFORE QK WMMA (hiding 100% of V latency behind QK + softmax),
    // and issue K[next] load BEFORE V transpose + PV WMMA (reusing dead K[cur] VGPRs,
    // hiding 100% of K[next] latency behind V transpose + PV WMMA).
    auto run_chunk_pipe = [&](KChunk& kd, uint32_t m0, uint32_t m1, bool need_pre_bar,
                              bool has_next, long long next_row) {
        const long long cur_row = kd.row;
        VChunk vd;
        fetch_v(cur_row, vd);
        __builtin_amdgcn_sched_barrier(0);
        if (warp == 0) {
            const uint32_t vm = static_cast<uint32_t>(__ballot(cur_row >= 0));
            if (lane == 0) S.valid_mask = vm;
        }
        wf8 s0 = wf8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        wf8 s1 = wf8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const wh8 b_self = i8_to_h(kd.kx[kk]);
            const PaVec8U32 ps = __builtin_bit_cast(PaVec8U32, b_self);
            PaVec8U32 po;
#pragma unroll
            for (int w = 0; w < 8; ++w)
                po.w[w] = static_cast<uint32_t>(__builtin_amdgcn_permlanex16(ps.w[w], ps.w[w], 0x76543210u, 0xfedcba98u, false, false));
            const wh8 b_other = __builtin_bit_cast(wh8, po);
            const wh8 b0 = (half == 0) ? b_self : b_other;
            const wh8 b1 = (half == 1) ? b_self : b_other;
            s0 = wmma_f16(qh[kk], b0, s0);
            s1 = wmma_f16(qh[kk], b1, s1);
        }
        const float ks_raw = __half2float(__ushort_as_half(kd.ksc_bits));
        const float ksc = isfinite(ks_raw) ? ks_raw : 0.0f;
        const float ksc_other = __int_as_float(__builtin_amdgcn_permlanex16(
            __float_as_int(ksc), __float_as_int(ksc), 0x76543210u, 0xfedcba98u, false, false));
        const float ksc0 = (half == 0) ? ksc : ksc_other;
        const float ksc1 = (half == 1) ? ksc : ksc_other;
        if (need_pre_bar) hip_lds_barrier();
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = PA_ROW(i, half);
            S.part[warp][row][col]      = s0[i] * ksc0;
            S.part[warp][row][16 + col] = s1[i] * ksc1;
        }
        hip_lds_barrier();
        // Online softmax across ALL 16 rows (all 128 threads active, zero idle waves!)
        {
            const int r = t >> 3, sub = t & 7;
            const uint32_t vmask = S.valid_mask & ((r < 8) ? m0 : m1);
            const float qd = (r < 8) ? qdown0 : qdown1;
            float x[4], mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = sub * 4 + j;
                x[j] = ((vmask >> c) & 1u)
                           ? (((S.part[0][r][c] + S.part[1][r][c]) + S.part[2][r][c]) + S.part[3][r][c]) * qd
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
        // kd is now dead -> prefetch K[next] overlapped with V transpose + PV WMMA!
        if (has_next) {
            fetch_k(next_row, kd);
            __builtin_amdgcn_sched_barrier(0);
        }
        const float vs_raw = __half2float(__ushort_as_half(vd.vsc_bits));
        const float vsc = isfinite(vs_raw) ? vs_raw : 0.0f;
        float vmax = qsa_pa_warp_max_desc(vsc);
        const bool vmax_ok = (vmax > 0.0f && isfinite(vmax));
        const float vup = vmax_ok ? 16384.0f / vmax : 0.0f;
        const float vdown = vmax_ok ? vmax * (1.0f / 16384.0f) : 0.0f;
        {
            const int cg = lane >> 2, ql = lane & 3;
            const uint32_t sel1 = (ql & 1) ? 0x03070105u : 0x06020400u;
            const uint32_t sel2 = (ql & 2) ? 0x03020706u : 0x05040100u;
            const uint32_t words[16] = {
                vd.v[0].x, vd.v[0].y, vd.v[0].z, vd.v[0].w,
                vd.v[1].x, vd.v[1].y, vd.v[1].z, vd.v[1].w,
                vd.v[2].x, vd.v[2].y, vd.v[2].z, vd.v[2].w,
                vd.v[3].x, vd.v[3].y, vd.v[3].z, vd.v[3].w,
            };
#pragma unroll
            for (int g = 0; g < 16; ++g) {
                const uint32_t x = words[g];
                const uint32_t x1 = static_cast<uint32_t>(__builtin_amdgcn_update_dpp(x, x, 0xB1, 0xf, 0xf, false));
                const uint32_t y  = __builtin_amdgcn_perm(x1, x, sel1);
                const uint32_t y2 = static_cast<uint32_t>(__builtin_amdgcn_update_dpp(y, y, 0x4E, 0xf, 0xf, false));
                const uint32_t z  = __builtin_amdgcn_perm(y2, y, sel2);
                S.v4[warp][cg][(4 * g + ql) ^ (cg << 2)] = z;
            }
            S.vs[warp][lane] = vsc * vup;
        }
        hip_lds_barrier();
        {
            wf8 tmp[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) tmp[j] = wf8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int cb = ks * 16;
                wh8 ah;
#pragma unroll
                for (int i = 0; i < PA_KL; ++i) {
                    ah[i] = (_Float16) (S.p[col][cb + i] * S.vs[warp][cb + i]);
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
                    tmp[j] = wmma_f16(ah, i8_to_h(vx), tmp[j]);
                }
            }
            float a[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) a[i] = S.alpha[PA_ROW(i, half)];
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[j][i] = fmaf(acc[j][i], a[i], tmp[j][i] * vdown);
        }
    };

    if (both_dense) {
        const int n_max = max(n0, n1);
        const int n_chunks = (n_max + WCH - 1) / WCH;
        if (n_chunks > 0) {
            KChunk kd;
            fetch_k(cell_to_row(lane < n_max ? lane : -1), kd);
            for (int ci = 0; ci < n_chunks; ++ci) {
                const int c0 = ci * WCH;
                const bool has_next = (ci + 1 < n_chunks);
                const long long next_row = has_next ? cell_to_row(((ci + 1) * WCH + lane) < n_max ? ((ci + 1) * WCH + lane) : -1) : -1;
                const int rem0 = min(WCH, max(0, n0 - c0));
                const int rem1 = min(WCH, max(0, n1 - c0));
                const uint32_t m0 = (rem0 >= 32) ? 0xFFFFFFFFu : ((1u << rem0) - 1u);
                const uint32_t m1 = (rem1 >= 32) ? 0xFFFFFFFFu : ((1u << rem1) - 1u);
                run_chunk_pipe(kd, m0, m1, ci > 0, has_next, next_row);
            }
        }
    } else {
        // Streaming 2-pointer sorted merge of ids0[0..n0-1] and ids1[0..n1-1] via 64-int LDS windows,
        // pipelined 1 chunk ahead so K[next] fetches overlap 100% with V transpose + PV WMMA!
        int p0 = 0, p1 = 0, b0 = 0, b1 = 0;
        if (warp == 0) {
            S.id_buf0[lane]      = (lane < n0) ? __ldg(ids0 + lane) : INT_MAX;
            S.id_buf0[lane + 32] = (lane + 32 < n0) ? __ldg(ids0 + lane + 32) : INT_MAX;
        }
        if (warp == 1) {
            S.id_buf1[lane]      = (lane < n1) ? __ldg(ids1 + lane) : INT_MAX;
            S.id_buf1[lane + 32] = (lane + 32 < n1) ? __ldg(ids1 + lane + 32) : INT_MAX;
        }
        hip_lds_barrier();
        auto merge_next = [&](uint32_t& out_m0, uint32_t& out_m1, long long& out_row) {
            const bool rf0 = (p0 + 36 > b0 + 64) && (b0 + 64 < n0);
            const bool rf1 = (p1 + 36 > b1 + 64) && (b1 + 64 < n1);
            if (rf0 || rf1) {
                if (rf0) {
                    b0 = p0;
                    if (warp == 0) {
                        S.id_buf0[lane]      = (b0 + lane < n0) ? __ldg(ids0 + b0 + lane) : INT_MAX;
                        S.id_buf0[lane + 32] = (b0 + lane + 32 < n0) ? __ldg(ids0 + b0 + lane + 32) : INT_MAX;
                    }
                }
                if (rf1) {
                    b1 = p1;
                    if (warp == 1) {
                        S.id_buf1[lane]      = (b1 + lane < n1) ? __ldg(ids1 + b1 + lane) : INT_MAX;
                        S.id_buf1[lane + 32] = (b1 + lane + 32 < n1) ? __ldg(ids1 + b1 + lane + 32) : INT_MAX;
                    }
                }
                hip_lds_barrier();
            }
            if (t == 0) {
                uint32_t m0 = 0u, m1 = 0u;
                int k = 0;
                int c0 = p0, c1 = p1;
                while (k < WCH && (c0 < n0 || c1 < n1)) {
                    const int o0 = c0 - b0, o1 = c1 - b1;
                    const int v0 = (c0 < n0) ? S.id_buf0[o0] : INT_MAX;
                    const int v1 = (c1 < n1) ? S.id_buf1[o1] : INT_MAX;
                    const int vmin = (v0 < v1) ? v0 : v1;
                    if (k <= WCH - 4 && (vmin & 3) == 0 && vmin <= INT_MAX - 4) {
                        const bool eq0 = (v0 == vmin);
                        const bool eq1 = (v1 == vmin);
                        const bool sep0 = eq0 || (v0 >= vmin + 4);
                        const bool sep1 = eq1 || (v1 >= vmin + 4);
                        const bool blk0 = !eq0 || (c0 + 3 < n0 && o0 + 3 < 64 && S.id_buf0[o0 + 3] == vmin + 3);
                        const bool blk1 = !eq1 || (c1 + 3 < n1 && o1 + 3 < 64 && S.id_buf1[o1 + 3] == vmin + 3);
                        if (sep0 && sep1 && blk0 && blk1) {
                            S.u_cell[k + 0] = vmin;
                            S.u_cell[k + 1] = vmin + 1;
                            S.u_cell[k + 2] = vmin + 2;
                            S.u_cell[k + 3] = vmin + 3;
                            if (eq0) { m0 |= (0xFu << k); c0 += 4; }
                            if (eq1) { m1 |= (0xFu << k); c1 += 4; }
                            k += 4;
                            continue;
                        }
                    }
                    S.u_cell[k] = vmin;
                    if (v0 == vmin) { m0 |= (1u << k); ++c0; }
                    if (v1 == vmin) { m1 |= (1u << k); ++c1; }
                    ++k;
                }
                for (int j = k; j < WCH; ++j) S.u_cell[j] = -1;
                S.u_m0 = m0;
                S.u_m1 = m1;
                S.u_p0 = c0;
                S.u_p1 = c1;
            }
            hip_lds_barrier();
            p0 = S.u_p0;
            p1 = S.u_p1;
            out_m0 = S.u_m0;
            out_m1 = S.u_m1;
            out_row = cell_to_row(S.u_cell[lane]);
        };
        if (p0 < n0 || p1 < n1) {
            uint32_t cur_m0 = 0u, cur_m1 = 0u;
            long long cur_row = -1;
            merge_next(cur_m0, cur_m1, cur_row);
            KChunk kd;
            fetch_k(cur_row, kd);
            for (int iter = 0; ; ++iter) {
                const bool has_next = (p0 < n0 || p1 < n1);
                uint32_t nxt_m0 = 0u, nxt_m1 = 0u;
                long long nxt_row = -1;
                if (has_next) merge_next(nxt_m0, nxt_m1, nxt_row);
                run_chunk_pipe(kd, cur_m0, cur_m1, !has_next && iter > 0, has_next, nxt_row);
                if (!has_next) break;
                cur_m0 = nxt_m0;
                cur_m1 = nxt_m1;
            }
        }
    }

    float inv[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float l = S.lsum[PA_ROW(i, half)];
        inv[i] = (l > 0.0f && isfinite(l)) ? 1.0f / l : 0.0f;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = PA_ROW(i, half);
            const bool r_q1 = (row >= G);
            if (r_q1 && !has1) continue;
            const int qi = r_q1 ? qi1 : qi0;
            const int h_local = row & 7;
            const int d = dim0 + j * 16 + col;
            if constexpr (GATE) {
                const int h = kvh * G + h_local;
                const float a = acc[j][i] * inv[i];
                o16[(size_t) qi * ld16 + (size_t) h * HD + d] =
                    __half_as_ushort(__float2half_rn(a * (1.0f / (1.0f + __expf(-qf[(size_t) qi * n_head * 2 * HD + (size_t) h * 2 * HD + HD + d])))));
            } else {
                attn[(size_t) qi * n_head * HD + (size_t) (kvh * G + h_local) * HD + d] = acc[j][i] * inv[i];
            }
        }
#endif
}

// Stage 4A (model/quant-agnostic gfx1101 WMMA Pair Prompt Attention for Q4_0 / K8V4 / K8+TQ4):
// KV_MODE == 2: Q4_0 K + Q4_0 V (rotated); KV_MODE == 3: INT8 K + Q4_0 V; KV_MODE == 4: INT8 K + TQ4(V).
struct alignas(16) SmemPairQ4 {
    union {
        struct {
            union {
                float part[4][16][WCH + 1];
                float p[16][WCH + 1];
            };
            uint32_t v4[4][WCH / 4][64];
        };
        // Aliased epilogue staging for fused inverse FWHT-256 + sigmoid(qf) gate + FP16 store:
        // 16 rows x 257 floats = 16,448 B <= sizeof(part) + sizeof(v4) = 16,640 B (0 extra LDS, 0 bank conflicts).
        float epi_o[16][HD + 1];
    };
    float vs[4][2][WCH];
    float qmax[2][4];
    float alpha[16];
    float lsum[16];
    float mrow[16];
    int32_t id_buf0[64];
    int32_t id_buf1[64];
    int32_t u_cell[WCH];
    uint32_t u_m0;
    uint32_t u_m1;
    uint32_t valid_mask;
    int32_t u_p0;
    int32_t u_p1;
};

template <bool TQ4>
__device__ __forceinline__ void pa_unpack_q4_64_to_i8(
    const uint32_t w[9], uint16_t& d0_bits, uint16_t& d1_bits, uint32_t out[16]) {
    d0_bits = static_cast<uint16_t>(w[0] & 0xFFFFu);
    d1_bits = static_cast<uint16_t>(w[4] >> 16);
    auto unpack4 = [&](uint32_t q4_word, uint32_t& lo_i8, uint32_t& hi_i8) {
        const uint32_t lo_nib = q4_word & 0x0F0F0F0Fu;
        const uint32_t hi_nib = (q4_word >> 4) & 0x0F0F0F0Fu;
        if constexpr (TQ4) {
            lo_i8 = octave_gfx1101::unpack_lut4_4x(lo_nib);
            hi_i8 = octave_gfx1101::unpack_lut4_4x(hi_nib);
        } else {
            lo_i8 = (lo_nib + 0x78787878u) ^ 0x80808080u;
            hi_i8 = (hi_nib + 0x78787878u) ^ 0x80808080u;
        }
    };
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint32_t q4w = (w[k] >> 16) | (w[k + 1] << 16);
        unpack4(q4w, out[k], out[4 + k]);
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        unpack4(w[5 + k], out[8 + k], out[12 + k]);
    }
}

template <int H>
__device__ __forceinline__ void pa_fwht256_lane_stage(float (&reg)[8], int lane) {
    const bool lo = (lane & H) == 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float val = reg[j];
        const float val2 = qsa_pa_shfl_xor<H>(val);
        reg[j] = lo ? (val + val2) : (val2 - val);
    }
}

template <int Group, int KV_MODE, bool NT_KV, bool GATE = false>
__global__ void __launch_bounds__(THREADS, 3) prompt_attn_wmma_pair_q4_kernel(
        const float* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ ids,
        const int32_t* __restrict__ steps, int n_kv_heads, int page_size, float scale_log2,
        float* __restrict__ attn, int cap, const float* __restrict__ qf,
        uint16_t* __restrict__ o16, int64_t ld16, int n_q) {
#if STRATA_PA_RDNA3_DEVICE
    static_assert(Group >= 1 && Group <= 16, "prompt_attn_wmma_pair_q4_kernel requires 1 <= Group <= 16");
    static_assert(KV_MODE == 2 || KV_MODE == 3 || KV_MODE == 4, "KV_MODE must be 2 (Q4_0), 3 (K8V4), or 4 (K8+TQ4)");
    constexpr bool kPair = (Group <= 8);
    __shared__ __align__(16) SmemPairQ4 S;
    static_assert(sizeof(S) <= 65536u, "prompt_attn_wmma_pair_q4_kernel LDS exceeds 64 KiB/CU");
    constexpr int kQ4RowBytes = (HD / QK4_0) * sizeof(block_q4_0);
    static_assert(kQ4RowBytes == 144, "Q4_0 head_dim=256 row must be 144 bytes");

    const int qi0 = kPair ? (2 * (int) blockIdx.x) : (int) blockIdx.x;
    if (qi0 >= n_q) return;
    const int qi1 = qi0 + 1;
    const bool has1 = kPair && (qi1 < n_q);
    const int kvh = (int) blockIdx.y;
    const int n_head = n_kv_heads * Group;
    const float* q0 = q + (size_t) qi0 * n_head * HD + (size_t) kvh * Group * HD;
    const float* q1 = has1 ? (q + (size_t) qi1 * n_head * HD + (size_t) kvh * Group * HD) : q0;
    const int32_t* ids0 = ids + (size_t) qi0 * cap;
    const int32_t* ids1 = has1 ? (ids + (size_t) qi1 * cap) : ids0;
    const int n0 = __ldg(steps + (size_t) qi0 * kStepCount + kStepWidth);
    const int n1 = has1 ? __ldg(steps + (size_t) qi1 * kStepCount + kStepWidth) : 0;
    const int nkv0 = __ldg(steps + (size_t) qi0 * kStepCount + kStepNKv);
    const int nkv1 = has1 ? __ldg(steps + (size_t) qi1 * kStepCount + kStepNKv) : 0;
    const bool both_dense = (n0 == nkv0) && (!has1 || n1 == nkv1);

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int col = lane & 15, half = lane >> 4;
    const int dim0 = warp * 64;

    float qm0 = 0.0f, qm1 = 0.0f;
    for (int i = t; i < Group * HD; i += THREADS) {
        qm0 = fmaxf(qm0, fabsf(q0[i]));
        if (has1) qm1 = fmaxf(qm1, fabsf(q1[i]));
    }
    qm0 = qsa_pa_warp_max_desc(qm0);
    qm1 = qsa_pa_warp_max_desc(qm1);
    if (lane == 0) { S.qmax[0][warp] = qm0; S.qmax[1][warp] = qm1; }
    if (t < 16) { S.mrow[t] = -INFINITY; S.lsum[t] = 0.0f; S.alpha[t] = 0.0f; }
    hip_lds_barrier();

    qm0 = fmaxf(fmaxf(S.qmax[0][0], S.qmax[0][1]), fmaxf(S.qmax[0][2], S.qmax[0][3]));
    qm1 = fmaxf(fmaxf(S.qmax[1][0], S.qmax[1][1]), fmaxf(S.qmax[1][2], S.qmax[1][3]));
    int qe0 = 0, qe1 = 0;
    if (qm0 > 0.0f && isfinite(qm0)) frexpf(qm0, &qe0);
    if (qm1 > 0.0f && isfinite(qm1)) frexpf(qm1, &qe1);
    const float qup0 = ldexpf(1.0f, 14 - qe0), qdown0 = ldexpf(scale_log2, qe0 - 14);
    const float qup1 = ldexpf(1.0f, 14 - qe1), qdown1 = ldexpf(scale_log2, qe1 - 14);

    const bool is_q1 = kPair && (col >= 8);
    const int qrow = kPair ? (col & 7) : col;
    const float my_qup = is_q1 ? qup1 : qup0;
    const float* my_q = is_q1 ? q1 : q0;
    const bool active_row = (qrow < Group) && (!is_q1 || has1);
    wh8 qh[4];
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        if (active_row) {
            const float4* src = reinterpret_cast<const float4*>(my_q + (size_t) qrow * HD + dim0 + kk * 16);
#pragma unroll
            for (int j = 0; j < PA_KL / 4; ++j) {
                const float4 a = src[j];
                qh[kk][4 * j + 0] = (_Float16) (a.x * my_qup);
                qh[kk][4 * j + 1] = (_Float16) (a.y * my_qup);
                qh[kk][4 * j + 2] = (_Float16) (a.z * my_qup);
                qh[kk][4 * j + 3] = (_Float16) (a.w * my_qup);
            }
        } else {
#pragma unroll
            for (int i = 0; i < PA_KL; ++i) qh[kk][i] = (_Float16) 0.0f;
        }
    }

    wf8 acc[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[j] = wf8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const bool ps_pow2 = (page_size > 0) && ((page_size & (page_size - 1)) == 0);
    const int ps_shift = ps_pow2 ? (__ffs(page_size) - 1) : 0;
    const int ps_mask = page_size - 1;
    const uint16_t* const k_scale_base = p.k_scale + warp;
    const int8_t* const k_q_base = p.k_q + dim0;
    const uint8_t* const k_q4_base = p.k_q4 + warp * 36;
    const uint8_t* const v_q4_base = p.v_q4 + warp * 36;

    auto cell_to_row = [&](int cell) -> long long {
        if (cell < 0) return -1;
        const int blk = ps_pow2 ? (cell >> ps_shift) : (cell / page_size);
        const int off = ps_pow2 ? (cell & ps_mask)   : (cell % page_size);
        const long long page = (long long) __ldg(p.page_table + blk);
        return (page >= 0) ? (page * n_kv_heads + kvh) * page_size + off : -1;
    };

    struct KChunkQ4 {
        long long row;
        uint16_t ksc_bits;
        uint32_t raw[(KV_MODE == 2) ? 9 : 16];
    };
    struct VChunkQ4 {
        uint32_t raw[9];
    };
    auto fetch_k = [&](long long row, KChunkQ4& kd) {
        kd.row = row;
        kd.ksc_bits = 0u;
        if constexpr (KV_MODE == 2) {
#pragma unroll
            for (int i = 0; i < 9; ++i) kd.raw[i] = 0u;
            if (row >= 0) {
                const uint32_t* p32 = reinterpret_cast<const uint32_t*>(k_q4_base + row * kQ4RowBytes);
#pragma unroll
                for (int i = 0; i < 9; ++i) kd.raw[i] = kv_load_u32<NT_KV>(p32 + i);
            }
        } else {
#pragma unroll
            for (int i = 0; i < 16; ++i) kd.raw[i] = 0u;
            if (row >= 0) {
                const long long row_scale_off = row * (HD / KV_Q8_GROUP);
                const long long row_kv_off = row * HD;
                kd.ksc_bits = kv_load_u16<NT_KV>(k_scale_base + row_scale_off);
                const uint4* ksrc = reinterpret_cast<const uint4*>(k_q_base + row_kv_off);
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const uint4 v = kv_load_u4<NT_KV>(ksrc + kk);
                    kd.raw[kk * 4 + 0] = v.x; kd.raw[kk * 4 + 1] = v.y;
                    kd.raw[kk * 4 + 2] = v.z; kd.raw[kk * 4 + 3] = v.w;
                }
            }
        }
    };
    auto fetch_v = [&](long long row, VChunkQ4& vd) {
#pragma unroll
        for (int i = 0; i < 9; ++i) vd.raw[i] = 0u;
        if (row >= 0) {
            const uint32_t* p32 = reinterpret_cast<const uint32_t*>(v_q4_base + row * kQ4RowBytes);
#pragma unroll
            for (int i = 0; i < 9; ++i) vd.raw[i] = kv_load_u32<NT_KV>(p32 + i);
        }
    };

    auto run_chunk_pipe = [&](KChunkQ4& kd, uint32_t m0, uint32_t m1, bool need_pre_bar,
                              bool has_next, long long next_row) {
        const long long cur_row = kd.row;
        VChunkQ4 vd;
        fetch_v(cur_row, vd);
        __builtin_amdgcn_sched_barrier(0);
        if (warp == 0) {
            const uint32_t vm = static_cast<uint32_t>(__ballot(cur_row >= 0));
            if (lane == 0) S.valid_mask = vm;
        }
        if constexpr (KV_MODE == 2) {
            uint16_t ksc0_bits = 0u, ksc1_bits = 0u;
            uint32_t kx[16];
            pa_unpack_q4_64_to_i8<false>(kd.raw, ksc0_bits, ksc1_bits, kx);
            wf8 s0 = wf8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            wf8 s1 = wf8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                const wh8 b_self = i8_to_h(kx + kk * 4);
                const PaVec8U32 ps = __builtin_bit_cast(PaVec8U32, b_self);
                PaVec8U32 po;
#pragma unroll
                for (int w = 0; w < 8; ++w)
                    po.w[w] = static_cast<uint32_t>(__builtin_amdgcn_permlanex16(ps.w[w], ps.w[w], 0x76543210u, 0xfedcba98u, false, false));
                const wh8 b_other = __builtin_bit_cast(wh8, po);
                s0 = wmma_f16(qh[kk], (half == 0) ? b_self : b_other, s0);
                s1 = wmma_f16(qh[kk], (half == 1) ? b_self : b_other, s1);
            }
            const float ks0_r = __half2float(__ushort_as_half(ksc0_bits));
            const float ksc0 = isfinite(ks0_r) ? ks0_r : 0.0f;
            const float ksc0_o = __int_as_float(__builtin_amdgcn_permlanex16(
                __float_as_int(ksc0), __float_as_int(ksc0), 0x76543210u, 0xfedcba98u, false, false));
            const float k0a = (half == 0) ? ksc0 : ksc0_o;
            const float k0b = (half == 1) ? ksc0 : ksc0_o;
            if (need_pre_bar) hip_lds_barrier();
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int row = PA_ROW(i, half);
                S.part[warp][row][col]      = s0[i] * k0a;
                S.part[warp][row][16 + col] = s1[i] * k0b;
            }
            s0 = wf8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            s1 = wf8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int kk = 2; kk < 4; ++kk) {
                const wh8 b_self = i8_to_h(kx + kk * 4);
                const PaVec8U32 ps = __builtin_bit_cast(PaVec8U32, b_self);
                PaVec8U32 po;
#pragma unroll
                for (int w = 0; w < 8; ++w)
                    po.w[w] = static_cast<uint32_t>(__builtin_amdgcn_permlanex16(ps.w[w], ps.w[w], 0x76543210u, 0xfedcba98u, false, false));
                const wh8 b_other = __builtin_bit_cast(wh8, po);
                s0 = wmma_f16(qh[kk], (half == 0) ? b_self : b_other, s0);
                s1 = wmma_f16(qh[kk], (half == 1) ? b_self : b_other, s1);
            }
            const float ks1_r = __half2float(__ushort_as_half(ksc1_bits));
            const float ksc1 = isfinite(ks1_r) ? ks1_r : 0.0f;
            const float ksc1_o = __int_as_float(__builtin_amdgcn_permlanex16(
                __float_as_int(ksc1), __float_as_int(ksc1), 0x76543210u, 0xfedcba98u, false, false));
            const float k1a = (half == 0) ? ksc1 : ksc1_o;
            const float k1b = (half == 1) ? ksc1 : ksc1_o;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int row = PA_ROW(i, half);
                S.part[warp][row][col]      = fmaf(s0[i], k1a, S.part[warp][row][col]);
                S.part[warp][row][16 + col] = fmaf(s1[i], k1b, S.part[warp][row][16 + col]);
            }
        } else {
            wf8 s0 = wf8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            wf8 s1 = wf8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const wh8 b_self = i8_to_h(kd.raw + kk * 4);
                const PaVec8U32 ps = __builtin_bit_cast(PaVec8U32, b_self);
                PaVec8U32 po;
#pragma unroll
                for (int w = 0; w < 8; ++w)
                    po.w[w] = static_cast<uint32_t>(__builtin_amdgcn_permlanex16(ps.w[w], ps.w[w], 0x76543210u, 0xfedcba98u, false, false));
                const wh8 b_other = __builtin_bit_cast(wh8, po);
                s0 = wmma_f16(qh[kk], (half == 0) ? b_self : b_other, s0);
                s1 = wmma_f16(qh[kk], (half == 1) ? b_self : b_other, s1);
            }
            const float ks_raw = __half2float(__ushort_as_half(kd.ksc_bits));
            const float ksc = isfinite(ks_raw) ? ks_raw : 0.0f;
            const float ksc_other = __int_as_float(__builtin_amdgcn_permlanex16(
                __float_as_int(ksc), __float_as_int(ksc), 0x76543210u, 0xfedcba98u, false, false));
            const float ksc0 = (half == 0) ? ksc : ksc_other;
            const float ksc1 = (half == 1) ? ksc : ksc_other;
            if (need_pre_bar) hip_lds_barrier();
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int row = PA_ROW(i, half);
                S.part[warp][row][col]      = s0[i] * ksc0;
                S.part[warp][row][16 + col] = s1[i] * ksc1;
            }
        }
        hip_lds_barrier();
        {
            const int r = t >> 3, sub = t & 7;
            const bool r_is_q1 = kPair && (r >= 8);
            const uint32_t vmask = S.valid_mask & (r_is_q1 ? m1 : m0);
            const float qd = r_is_q1 ? qdown1 : qdown0;
            float x[4], mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = sub * 4 + j;
                x[j] = ((vmask >> c) & 1u)
                           ? (((S.part[0][r][c] + S.part[1][r][c]) + S.part[2][r][c]) + S.part[3][r][c]) * qd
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
        if (has_next) {
            fetch_k(next_row, kd);
            __builtin_amdgcn_sched_barrier(0);
        }
        uint16_t vsc0_bits = 0u, vsc1_bits = 0u;
        uint32_t words[16];
        pa_unpack_q4_64_to_i8<KV_MODE == 4>(vd.raw, vsc0_bits, vsc1_bits, words);
        const float tq4_mul = (KV_MODE == 4) ? (1.0f / octave_gfx1101::kLutOne) : 1.0f;
        const float vs0_r = __half2float(__ushort_as_half(vsc0_bits)) * tq4_mul;
        const float vs1_r = __half2float(__ushort_as_half(vsc1_bits)) * tq4_mul;
        const float vsc0 = isfinite(vs0_r) ? vs0_r : 0.0f;
        const float vsc1 = isfinite(vs1_r) ? vs1_r : 0.0f;
        const float vmax0 = qsa_pa_warp_max_desc(fabsf(vsc0));
        const float vmax1 = qsa_pa_warp_max_desc(fabsf(vsc1));
        const bool ok0 = (vmax0 > 0.0f && isfinite(vmax0));
        const bool ok1 = (vmax1 > 0.0f && isfinite(vmax1));
        const float vup0 = ok0 ? 16384.0f / vmax0 : 0.0f;
        const float vdown0 = ok0 ? vmax0 * (1.0f / 16384.0f) : 0.0f;
        const float vup1 = ok1 ? 16384.0f / vmax1 : 0.0f;
        const float vdown1 = ok1 ? vmax1 * (1.0f / 16384.0f) : 0.0f;
        {
            const int cg = lane >> 2, ql = lane & 3;
            const uint32_t sel1 = (ql & 1) ? 0x03070105u : 0x06020400u;
            const uint32_t sel2 = (ql & 2) ? 0x03020706u : 0x05040100u;
#pragma unroll
            for (int g = 0; g < 16; ++g) {
                const uint32_t x = words[g];
                const uint32_t x1 = static_cast<uint32_t>(__builtin_amdgcn_update_dpp(x, x, 0xB1, 0xf, 0xf, false));
                const uint32_t y  = __builtin_amdgcn_perm(x1, x, sel1);
                const uint32_t y2 = static_cast<uint32_t>(__builtin_amdgcn_update_dpp(y, y, 0x4E, 0xf, 0xf, false));
                const uint32_t z  = __builtin_amdgcn_perm(y2, y, sel2);
                S.v4[warp][cg][(4 * g + ql) ^ (cg << 2)] = z;
            }
            S.vs[warp][0][lane] = vsc0 * vup0;
            S.vs[warp][1][lane] = vsc1 * vup1;
        }
        hip_lds_barrier();
        {
            wf8 tmp[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) tmp[j] = wf8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int cb = ks * 16;
                wh8 ah0, ah1;
#pragma unroll
                for (int i = 0; i < PA_KL; ++i) {
                    const float p_v = S.p[col][cb + i];
                    ah0[i] = (_Float16) (p_v * S.vs[warp][0][cb + i]);
                    ah1[i] = (_Float16) (p_v * S.vs[warp][1][cb + i]);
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
                    tmp[j] = wmma_f16((j < 2) ? ah0 : ah1, i8_to_h(vx), tmp[j]);
                }
            }
            float a[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) a[i] = S.alpha[PA_ROW(i, half)];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float vd_sc = (j < 2) ? vdown0 : vdown1;
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[j][i] = fmaf(acc[j][i], a[i], tmp[j][i] * vd_sc);
            }
        }
    };

    if (both_dense) {
        const int n_max = max(n0, n1);
        const int n_chunks = (n_max + WCH - 1) / WCH;
        if (n_chunks > 0) {
            KChunkQ4 kd;
            fetch_k(cell_to_row(lane < n_max ? lane : -1), kd);
            for (int ci = 0; ci < n_chunks; ++ci) {
                const int c0 = ci * WCH;
                const bool has_next = (ci + 1 < n_chunks);
                const long long next_row = has_next ? cell_to_row(((ci + 1) * WCH + lane) < n_max ? ((ci + 1) * WCH + lane) : -1) : -1;
                const int rem0 = min(WCH, max(0, n0 - c0));
                const int rem1 = min(WCH, max(0, n1 - c0));
                const uint32_t m0 = (rem0 >= 32) ? 0xFFFFFFFFu : ((1u << rem0) - 1u);
                const uint32_t m1 = (rem1 >= 32) ? 0xFFFFFFFFu : ((1u << rem1) - 1u);
                run_chunk_pipe(kd, m0, m1, ci > 0, has_next, next_row);
            }
        }
    } else {
        int p0 = 0, p1 = 0, b0 = 0, b1 = 0;
        if (warp == 0) {
            S.id_buf0[lane]      = (lane < n0) ? __ldg(ids0 + lane) : INT_MAX;
            S.id_buf0[lane + 32] = (lane + 32 < n0) ? __ldg(ids0 + lane + 32) : INT_MAX;
        }
        if (warp == 1) {
            S.id_buf1[lane]      = (lane < n1) ? __ldg(ids1 + lane) : INT_MAX;
            S.id_buf1[lane + 32] = (lane + 32 < n1) ? __ldg(ids1 + lane + 32) : INT_MAX;
        }
        hip_lds_barrier();
        auto merge_next = [&](uint32_t& out_m0, uint32_t& out_m1, long long& out_row) {
            const bool rf0 = (p0 + 36 > b0 + 64) && (b0 + 64 < n0);
            const bool rf1 = (p1 + 36 > b1 + 64) && (b1 + 64 < n1);
            if (rf0 || rf1) {
                if (rf0) {
                    b0 = p0;
                    if (warp == 0) {
                        S.id_buf0[lane]      = (b0 + lane < n0) ? __ldg(ids0 + b0 + lane) : INT_MAX;
                        S.id_buf0[lane + 32] = (b0 + lane + 32 < n0) ? __ldg(ids0 + b0 + lane + 32) : INT_MAX;
                    }
                }
                if (rf1) {
                    b1 = p1;
                    if (warp == 1) {
                        S.id_buf1[lane]      = (b1 + lane < n1) ? __ldg(ids1 + b1 + lane) : INT_MAX;
                        S.id_buf1[lane + 32] = (b1 + lane + 32 < n1) ? __ldg(ids1 + b1 + lane + 32) : INT_MAX;
                    }
                }
                hip_lds_barrier();
            }
            if (t == 0) {
                uint32_t m0 = 0u, m1 = 0u;
                int k = 0;
                int c0 = p0, c1 = p1;
                while (k < WCH && (c0 < n0 || c1 < n1)) {
                    const int o0 = c0 - b0, o1 = c1 - b1;
                    const int v0 = (c0 < n0) ? S.id_buf0[o0] : INT_MAX;
                    const int v1 = (c1 < n1) ? S.id_buf1[o1] : INT_MAX;
                    const int vmin = (v0 < v1) ? v0 : v1;
                    if (k <= WCH - 4 && (vmin & 3) == 0 && vmin <= INT_MAX - 4) {
                        const bool eq0 = (v0 == vmin);
                        const bool eq1 = (v1 == vmin);
                        const bool sep0 = eq0 || (v0 >= vmin + 4);
                        const bool sep1 = eq1 || (v1 >= vmin + 4);
                        const bool blk0 = !eq0 || (c0 + 3 < n0 && o0 + 3 < 64 && S.id_buf0[o0 + 3] == vmin + 3);
                        const bool blk1 = !eq1 || (c1 + 3 < n1 && o1 + 3 < 64 && S.id_buf1[o1 + 3] == vmin + 3);
                        if (sep0 && sep1 && blk0 && blk1) {
                            S.u_cell[k + 0] = vmin;
                            S.u_cell[k + 1] = vmin + 1;
                            S.u_cell[k + 2] = vmin + 2;
                            S.u_cell[k + 3] = vmin + 3;
                            if (eq0) { m0 |= (0xFu << k); c0 += 4; }
                            if (eq1) { m1 |= (0xFu << k); c1 += 4; }
                            k += 4;
                            continue;
                        }
                    }
                    S.u_cell[k] = vmin;
                    if (v0 == vmin) { m0 |= (1u << k); ++c0; }
                    if (v1 == vmin) { m1 |= (1u << k); ++c1; }
                    ++k;
                }
                for (int j = k; j < WCH; ++j) S.u_cell[j] = -1;
                S.u_m0 = m0;
                S.u_m1 = m1;
                S.u_p0 = c0;
                S.u_p1 = c1;
            }
            hip_lds_barrier();
            p0 = S.u_p0;
            p1 = S.u_p1;
            out_m0 = S.u_m0;
            out_m1 = S.u_m1;
            out_row = cell_to_row(S.u_cell[lane]);
        };
        if (p0 < n0 || p1 < n1) {
            uint32_t cur_m0 = 0u, cur_m1 = 0u;
            long long cur_row = -1;
            merge_next(cur_m0, cur_m1, cur_row);
            KChunkQ4 kd;
            fetch_k(cur_row, kd);
            for (int iter = 0; ; ++iter) {
                const bool has_next = (p0 < n0 || p1 < n1);
                uint32_t nxt_m0 = 0u, nxt_m1 = 0u;
                long long nxt_row = -1;
                if (has_next) merge_next(nxt_m0, nxt_m1, nxt_row);
                run_chunk_pipe(kd, cur_m0, cur_m1, !has_next && iter > 0, has_next, nxt_row);
                if (!has_next) break;
                cur_m0 = nxt_m0;
                cur_m1 = nxt_m1;
            }
        }
    }

    float inv[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float l = S.lsum[PA_ROW(i, half)];
        inv[i] = (l > 0.0f && isfinite(l)) ? 1.0f / l : 0.0f;
    }
    if constexpr (GATE) {
        // Ensure every warp has finished reading S.v4 / S.p from the last K/V chunk before aliasing S.epi_o.
        hip_lds_barrier();
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int row = PA_ROW(i, half);
                const int d = dim0 + j * 16 + col;
                S.epi_o[row][d] = acc[j][i] * inv[i];
            }
        hip_lds_barrier();
        // 4 Wave32 warps x 4 rows = 16 rows (row 0..7 -> qi0, row 8..15 -> qi1).
        // Each wave computes bit-exact orthonormal inverse FWHT-256 (scale 1/16) in registers,
        // applies sigmoid(qf) gate, and writes coalesced FP16 directly to o16.
#pragma unroll
        for (int r_it = 0; r_it < 4; ++r_it) {
            const int row = r_it * 4 + warp;
            const bool r_q1 = kPair && (row >= 8);
            const int h_local = kPair ? (row & 7) : row;
            if (h_local >= Group || (r_q1 && !has1)) continue;
            const int qi = r_q1 ? qi1 : qi0;
            const int h = kvh * Group + h_local;
            float reg[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) reg[i] = S.epi_o[row][i * 32 + lane] * 0.0625f;
            pa_fwht256_lane_stage<1>(reg, lane);
            pa_fwht256_lane_stage<2>(reg, lane);
            pa_fwht256_lane_stage<4>(reg, lane);
            pa_fwht256_lane_stage<8>(reg, lane);
            pa_fwht256_lane_stage<16>(reg, lane);
#pragma unroll
            for (int step = 1; step < 8; step <<= 1) {
#pragma unroll
                for (int j = 0; j < 8; j += 2 * step) {
#pragma unroll
                    for (int k = 0; k < step; ++k) {
                        const float x = reg[j + k];
                        const float y = reg[j + k + step];
                        reg[j + k] = x + y;
                        reg[j + k + step] = x - y;
                    }
                }
            }
            const float* qf_row = qf + (size_t) qi * n_head * 2 * HD + (size_t) h * 2 * HD + HD;
            uint16_t* o16_row = o16 + (size_t) qi * ld16 + (size_t) h * HD;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int d = i * 32 + lane;
                o16_row[d] = __half_as_ushort(__float2half_rn(
                    reg[i] * (1.0f / (1.0f + expf(-qf_row[d])))));
            }
        }
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int row = PA_ROW(i, half);
                const bool r_q1 = kPair && (row >= 8);
                const int h_local = kPair ? (row & 7) : row;
                if (h_local >= Group || (r_q1 && !has1)) continue;
                const int qi = r_q1 ? qi1 : qi0;
                const int d = dim0 + j * 16 + col;
                attn[(size_t) qi * n_head * HD + (size_t) (kvh * Group + h_local) * HD + d] = acc[j][i] * inv[i];
            }
    }
#endif
}

#endif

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
        v = ::strata::kernels::rdna3_bf16_fa::bf16_fa_env_enabled() ? 1 : 0;
        cached.store(v, std::memory_order_release);
    }
    return v != 0;
}

int64_t pa_parse_env_i64(const char* name, int64_t fallback) {
    const char* s = std::getenv(name);
    if (s == nullptr || s[0] == '\0') return fallback;
    char* end = nullptr;
    const long long parsed = std::strtoll(s, &end, 10);
    return (end != s) ? (int64_t) parsed : fallback;
}

int64_t hip_wmma_min_q_env() {
    return pa_parse_env_i64("STRATA_HIP_WMMA_MIN_Q", 64);
}

int64_t hip_wmma_min_cap_env() {
    return pa_parse_env_i64("STRATA_HIP_WMMA_MIN_CAP", 0);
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
    return (int) pa_parse_env_i64("STRATA_PA_TRIM", PA_TRIM_DEFAULT);
}

bool pa_rpf_env() {
    const char* e = std::getenv("STRATA_PA_RPF");
    return !(e != nullptr && e[0] == '0');
}

bool pa_stat_env() {
    return std::getenv("STRATA_QSA_STAT") != nullptr;
}

bool pa_fast_env() {
    const char* e = std::getenv("STRATA_PA_FAST");
    return e != nullptr && e[0] == '1';
}

int64_t pa_switch_min_t_env() {
    return pa_parse_env_i64("STRATA_PF_SWITCH_MIN_T", 0);
}

template <bool SPLIT, bool GATE, bool NT_KV>
void pa_launch_nt(dim3 grid, cudaStream_t st, const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                  int n_kv_heads, int page_size, float scale_log2, float* attn, int cap, const float* qf, uint16_t* o16, int64_t ld16) {
    const int trim = pa_trim_env();
    const bool rpf = pa_rpf_env();
    if (rdna3_bf16_fa_on()) {
#define STRATA_PA_BF16(R, T) prompt_attn_wmma_kernel<false, GATE, R, T, true, NT_KV><<<grid, THREADS, 0, st>>>(q, pools, ids, steps, n_kv_heads, page_size, scale_log2, attn, cap, qf, o16, ld16)
        if (trim >= 1) { if (rpf) STRATA_PA_BF16(true, 1); else STRATA_PA_BF16(false, 1); }
        else { if (rpf) STRATA_PA_BF16(true, 0); else STRATA_PA_BF16(false, 0); }
#undef STRATA_PA_BF16
        return;
    }
#define STRATA_PA_L(R, T) prompt_attn_wmma_kernel<SPLIT, GATE, R, T, false, NT_KV><<<grid, THREADS, 0, st>>>(q, pools, ids, steps, n_kv_heads, page_size, scale_log2, attn, cap, qf, o16, ld16)
    if (trim >= 1) { if (rpf) STRATA_PA_L(true, 1); else STRATA_PA_L(false, 1); }
    else { if (rpf) STRATA_PA_L(true, 0); else STRATA_PA_L(false, 0); }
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

#if defined(__linux__) && !defined(STRATA_HIP_GFX906)
template <bool SPLIT, bool GATE, bool STAGE_Q>
void pa_launch_staged_rows(dim3 grid, cudaStream_t st, const float* q, const QsaAttnPools& pools,
                           const int32_t* ids, const int32_t* steps, float scale_log2,
                           float* attn, int cap, const float* qf, uint16_t* o16, int64_t ld16) {
    constexpr uint64_t kv_cell_bytes = 2ULL * (HD + (HD / KV_Q8_GROUP) * 2);
    const uint64_t active_bytes = estimate_kv_working_set_bytes(grid.x, cap, 2, kv_cell_bytes);
    if (kv_mall_stream_nt(active_bytes)) {
        prompt_attn_staged_rows_kernel<SPLIT, GATE, true, STAGE_Q><<<grid, THREADS, 0, st>>>(
            q, pools, ids, steps, scale_log2, attn, cap, qf, o16, ld16);
    } else {
        prompt_attn_staged_rows_kernel<SPLIT, GATE, false, STAGE_Q><<<grid, THREADS, 0, st>>>(
            q, pools, ids, steps, scale_log2, attn, cap, qf, o16, ld16);
    }
}

template <bool GATE, bool PAGE_WAVE = false>
void pa_launch_exact_map(dim3 grid, cudaStream_t st, const float* q, const QsaAttnPools& pools,
                              const int32_t* ids, const int32_t* steps, float scale_log2,
                              float* attn, int cap, const float* qf, uint16_t* o16, int64_t ld16, int pages) {
    constexpr uint64_t kv_cell_bytes = 2ULL * (HD + (HD / KV_Q8_GROUP) * 2);
    const uint64_t active_bytes = estimate_kv_working_set_bytes(grid.x, cap, 2, kv_cell_bytes);
    if (kv_mall_stream_nt(active_bytes)) {
        prompt_attn_wmma_kernel<true, GATE, true, 1, false, true, !PAGE_WAVE, PAGE_WAVE><<<grid, THREADS, 0, st>>>(
            q, pools, ids, steps, 2, 4, scale_log2, attn, cap, qf, o16, ld16, pages);
    } else {
        prompt_attn_wmma_kernel<true, GATE, true, 1, false, false, !PAGE_WAVE, PAGE_WAVE><<<grid, THREADS, 0, st>>>(
            q, pools, ids, steps, 2, 4, scale_log2, attn, cap, qf, o16, ld16, pages);
    }
}
#endif

template <int Group = G>
bool launch_wmma(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                 const QsaShapes& s, float* attn, int64_t n_q, cudaStream_t st, const float* gate_qf = nullptr,
                 uint16_t* gate_o16 = nullptr, int64_t gate_ld = 0, int64_t policy_rows = 0) {
    {   // STRATA_QSA_STAT=1 (diagnostic): how much consecutive queries' selections overlap
        const bool stat_on = pa_stat_env();
        static std::atomic<int> stat_calls{0};
        const int call_no = stat_on && n_q >= 2048 ? stat_calls.fetch_add(1, std::memory_order_relaxed) + 1 : 0;
        if (call_no >= 1 && call_no <= 4 && cap > 0) {
            if (cudaStreamSynchronize(st) == cudaSuccess) {
                std::vector<int32_t> h((size_t) n_q * (size_t) cap), hs((size_t) n_q * kStepCount);
                if (cudaMemcpy(h.data(), ids, h.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess &&
                    cudaMemcpy(hs.data(), steps, hs.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess) {
                    for (int R : {4, 8, 16, 32}) {
                        double mean_n = 0, mean_u = 0; int64_t groups = 0;
                        for (int64_t g0 = n_q / 2; g0 + R <= n_q; g0 += 4 * R) {
                            std::vector<int32_t> all;
                            int64_t sum_n = 0;
                            for (int r = 0; r < R; ++r) {
                                int n = hs[(size_t) (g0 + r) * kStepCount + kStepWidth];
                                if (n < 0) n = 0;
                                if ((int64_t) n > cap) n = (int) cap;
                                sum_n += n;
                                all.insert(all.end(), h.begin() + (size_t) (g0 + r) * cap, h.begin() + (size_t) (g0 + r) * cap + n);
                            }
                            std::sort(all.begin(), all.end());
                            const int64_t u = std::unique(all.begin(), all.end()) - all.begin();
                            mean_n += (double) sum_n / R; mean_u += (double) u; ++groups;
                        }
                        if (groups && mean_n > 0.0 && mean_u > 0.0)
                            std::fprintf(stderr, "strata qsa stat: call %d n_q %lld cap %lld rows/group %d: mean selection %.0f, mean union %.0f (x%.2f; K/V reads per row %.2fx lower)\n",
                                         call_no, (long long) n_q, (long long) cap, R, mean_n / groups, mean_u / groups, mean_u / mean_n, R * mean_n / mean_u);
                    }
                } else {
                    (void) cudaGetLastError();
                }
            } else {
                (void) cudaGetLastError();
            }
        }
    }
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    const bool fast = pa_fast_env();
    const int64_t min_t = pa_switch_min_t_env();
    const int64_t logical_rows = policy_rows > 0 ? policy_rows : n_q;
#if defined(__linux__) && !defined(STRATA_HIP_GFX906)
    // A runtime-only check still instantiates the G=8 kernel for Flash-Next (G=12).
    if constexpr (Group == 8) {
        const char* pair_env = std::getenv("STRATA_PA_PAIR");
        const bool use_pair = (!pair_env || pair_env[0] != '0') && fast && logical_rows >= min_t &&
                              !rdna3_bf16_fa_on() && n_q >= 256;
        if (use_pair) {
            constexpr uint64_t kInt8BytesPerCell = 2ULL * (static_cast<uint64_t>(HD) + static_cast<uint64_t>(HD / KV_Q8_GROUP) * 2ULL);
            for (int64_t q0 = 0; q0 < n_q; q0 += 65534) {
                const int64_t nb = n_q - q0 < 65534 ? n_q - q0 : 65534;
                const dim3 grid((unsigned) ((nb + 1) / 2), (unsigned) s.n_head_kv);
                const float* qq = q + q0 * s.n_head * HD;
                const int32_t* idq = ids + q0 * cap;
                const int32_t* stq = steps + q0 * kStepCount;
                const uint64_t active_bytes = estimate_kv_working_set_bytes(nb, cap, s.n_head_kv, kInt8BytesPerCell);
                const bool nt_kv = kv_mall_stream_nt(active_bytes);
                if (gate_qf != nullptr) {
                    const float* qfq = gate_qf + (size_t) q0 * s.n_head * 2 * HD;
                    uint16_t* o16q = gate_o16 + (size_t) q0 * gate_ld;
                    if (nt_kv) prompt_attn_wmma_pair_kernel<Group, true, true><<<grid, THREADS, 0, st>>>(qq, pools, idq, stq, (int) s.n_head_kv, (int) s.page_size, scale_log2, nullptr, (int) cap, qfq, o16q, gate_ld, (int) nb);
                    else       prompt_attn_wmma_pair_kernel<Group, true, false><<<grid, THREADS, 0, st>>>(qq, pools, idq, stq, (int) s.n_head_kv, (int) s.page_size, scale_log2, nullptr, (int) cap, qfq, o16q, gate_ld, (int) nb);
                } else {
                    float* aq = attn + q0 * s.n_head * HD;
                    if (nt_kv) prompt_attn_wmma_pair_kernel<Group, false, true><<<grid, THREADS, 0, st>>>(qq, pools, idq, stq, (int) s.n_head_kv, (int) s.page_size, scale_log2, aq, (int) cap, nullptr, nullptr, 0, (int) nb);
                    else       prompt_attn_wmma_pair_kernel<Group, false, false><<<grid, THREADS, 0, st>>>(qq, pools, idq, stq, (int) s.n_head_kv, (int) s.page_size, scale_log2, aq, (int) cap, nullptr, nullptr, 0, (int) nb);
                }
            }
            const cudaError_t e = cudaGetLastError();
            if (e == cudaSuccess) return true;
            std::fprintf(stderr, "qsa_prompt_attn_batch (wmma pair): %s; falling back\n", cudaGetErrorString(e));
        }
    }
#endif
    for (int64_t q0 = 0; q0 < n_q; q0 += 65535) {
        const int64_t nb = n_q - q0 < 65535 ? n_q - q0 : 65535;
        const dim3 grid((unsigned) nb, (unsigned) s.n_head_kv);
        const float* qq = q + q0 * s.n_head * HD;
        const int32_t* idq = ids + q0 * cap;
        const int32_t* stq = steps + q0 * kStepCount;
        if (gate_qf != nullptr) {   // STRATA_QSA_FUSE_GATE: the gated FP16 image straight from the epilogue
            const float* qfq = gate_qf + (size_t) q0 * s.n_head * 2 * HD;
            uint16_t* o16q = gate_o16 + (size_t) q0 * gate_ld;
            if (fast && logical_rows >= min_t)
                pa_launch<false, true>(grid, st, qq, pools, idq, stq, (int) s.n_head_kv, (int) s.page_size, scale_log2, nullptr, (int) cap, qfq, o16q, gate_ld);
            else
                pa_launch<true, true>(grid, st, qq, pools, idq, stq, (int) s.n_head_kv, (int) s.page_size, scale_log2, nullptr, (int) cap, qfq, o16q, gate_ld);
        } else if (fast && logical_rows >= min_t)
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

template <int Group = G>
bool launch_wmma_q4(int kv_mode, const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                    int64_t cap, const QsaShapes& s, float* attn, int64_t n_q, cudaStream_t st,
                    const float* gate_qf = nullptr, uint16_t* gate_o16 = nullptr, int64_t gate_ld = 0,
                    int64_t policy_rows = 0) {
#if defined(__linux__) && !defined(STRATA_HIP_GFX906)
    (void) policy_rows;
    if constexpr (Group < 1 || Group > 16) {
        return false;  // Caller retains the non-paired attention path.
    } else {
        constexpr bool kPair = (Group <= 8);
        const bool gated = (gate_qf != nullptr);
        if (n_q <= 0 || (!gated && attn == nullptr) || (gated && (gate_o16 == nullptr || gate_ld < s.n_head * HD))) return false;
        const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
        const uint64_t cell_bytes = (kv_mode == 2) ? 288ULL : 408ULL;
        const int64_t max_nb = kPair ? 65534 : 65535;
        for (int64_t q0 = 0; q0 < n_q; q0 += max_nb) {
            const int64_t nb = n_q - q0 < max_nb ? n_q - q0 : max_nb;
            const dim3 grid((unsigned) (kPair ? ((nb + 1) / 2) : nb), (unsigned) s.n_head_kv);
            const float* qq = q + q0 * s.n_head * HD;
            const int32_t* idq = ids + q0 * cap;
            const int32_t* stq = steps + q0 * kStepCount;
            float* aq = gated ? nullptr : (attn + q0 * s.n_head * HD);
            const float* qfq = gated ? (gate_qf + (size_t) q0 * s.n_head * 2 * HD) : nullptr;
            uint16_t* o16q = gated ? (gate_o16 + (size_t) q0 * gate_ld) : nullptr;
            const uint64_t active_bytes = estimate_kv_working_set_bytes(nb, cap, s.n_head_kv, cell_bytes);
            const bool nt_kv = kv_mall_stream_nt(active_bytes);
            auto dispatch_mode = [&](auto kv_tag) {
                constexpr int KM = decltype(kv_tag)::value;
                if (gated) {
                    if (nt_kv) prompt_attn_wmma_pair_q4_kernel<Group, KM, true, true><<<grid, THREADS, 0, st>>>(qq, pools, idq, stq, (int) s.n_head_kv, (int) s.page_size, scale_log2, nullptr, (int) cap, qfq, o16q, gate_ld, (int) nb);
                    else       prompt_attn_wmma_pair_q4_kernel<Group, KM, false, true><<<grid, THREADS, 0, st>>>(qq, pools, idq, stq, (int) s.n_head_kv, (int) s.page_size, scale_log2, nullptr, (int) cap, qfq, o16q, gate_ld, (int) nb);
                } else {
                    if (nt_kv) prompt_attn_wmma_pair_q4_kernel<Group, KM, true, false><<<grid, THREADS, 0, st>>>(qq, pools, idq, stq, (int) s.n_head_kv, (int) s.page_size, scale_log2, aq, (int) cap, nullptr, nullptr, 0, (int) nb);
                    else       prompt_attn_wmma_pair_q4_kernel<Group, KM, false, false><<<grid, THREADS, 0, st>>>(qq, pools, idq, stq, (int) s.n_head_kv, (int) s.page_size, scale_log2, aq, (int) cap, nullptr, nullptr, 0, (int) nb);
                }
            };
            if (kv_mode == 2) dispatch_mode(std::integral_constant<int, 2>{});
            else if (kv_mode == 3) dispatch_mode(std::integral_constant<int, 3>{});
            else if (kv_mode == 4) dispatch_mode(std::integral_constant<int, 4>{});
            else return false;
        }
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            std::fprintf(stderr, "qsa_prompt_attn_batch (wmma q4): %s; falling back\n", cudaGetErrorString(e));
            return false;
        }
        return true;
    }
#else
    (void) kv_mode; (void) q; (void) pools; (void) ids; (void) steps; (void) cap; (void) s; (void) attn; (void) n_q; (void) st;
    (void) gate_qf; (void) gate_o16; (void) gate_ld; (void) policy_rows;
    return false;
#endif
}


#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)

// Internal HIP epilogue descriptor (avoids any edit to engine/include/strata/).
struct QsaHipEpiArgs {
    const float* xform_smooth_inv = nullptr; // optional [n_head * 256], 16B aligned
    const uint8_t* xform_sign = nullptr;     // optional packed 1-bit signs [(n_head * 256) / 8]
    int8_t* out_xq = nullptr;                // [n_q * n_head * 256], 16B aligned
    float* out_xs = nullptr;                 // [n_q * n_head * 2] (per-128-dim-half scale)
    float act_scale = 1.0f;
    uint32_t flags = 0u; // bit 1: rot128, bit 3: rot256, bit 4: zero_empty_scale
};

// In-register Wave32 FWHT-128 (32 lanes x 4 floats/lane = 128 dims, zero LDS barriers).
__device__ __forceinline__ void hip_fwht128_wave32_vec4(float (&v)[4]) {
    // Stage 0 & 1: local 4-point butterfly
    {
        const float a0 = v[0] + v[1], a1 = v[0] - v[1];
        const float a2 = v[2] + v[3], a3 = v[2] - v[3];
        v[0] = a0 + a2; v[1] = a1 + a3;
        v[2] = a0 - a2; v[3] = a1 - a3;
    }
    // Stages 2..6: across 32 lanes via in-register DPP / shuffle XOR
    const int lane = threadIdx.x & 31;
    auto bfly = [&](int offset) {
        const bool hi = (lane & offset) != 0;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float p = __shfl_xor_sync(0xffffffffu, v[c], offset);
            v[c] = hi ? (p - v[c]) : (v[c] + p);
        }
    };
    bfly(1);
    bfly(2);
    bfly(4);
    bfly(8);
    bfly(16);
}

// Splice inside prompt_attn_wmma_body after line 509 (when EPI == 2 and epi != nullptr):
// Stages normalized acc[j][i] * inv[i] into static __shared__ float s_epi[kEpiRows][HD]
// (for G <= 8, kEpiRows = 4 -> 4 KiB; reused/disjoint from KV stage barrier), then each
// wave loads a FULL 256-dim head (v0[4], v1[4]) in registers:
template <int kEpiRows>
__device__ __forceinline__ void hip_wmma_epi2_store(
    float* __restrict__ s_epi, const QsaHipEpiArgs& epi,
    int qi, int kvh, int n_head, int nr, int r_base,
    int warp, int lane, int n_warps) {
    const bool rot128 = (epi.flags & 2u) != 0u;
    const bool rot256 = (epi.flags & 8u) != 0u;
    const bool zero_empty = (epi.flags & 16u) != 0u;

    for (int r_loc = warp; r_loc < kEpiRows; r_loc += n_warps) {
        const int r = r_base + r_loc;
        if (r >= nr) continue;
        const float4 f0 = *reinterpret_cast<const float4*>(s_epi + (size_t) r_loc * HD + (size_t) lane * 4u);
        const float4 f1 = *reinterpret_cast<const float4*>(s_epi + (size_t) r_loc * HD + 128u + (size_t) lane * 4u);
        float v0[4] = {f0.x, f0.y, f0.z, f0.w};
        float v1[4] = {f1.x, f1.y, f1.z, f1.w};

        if (rot128 || rot256) {
            const size_t col0 = (size_t)(kvh * G + r) * 256u + (size_t) lane * 4u;
            const size_t col1 = col0 + 128u;
            if (epi.xform_smooth_inv != nullptr) {
                const float4 sm0 = *reinterpret_cast<const float4*>(epi.xform_smooth_inv + col0);
                const float4 sm1 = *reinterpret_cast<const float4*>(epi.xform_smooth_inv + col1);
                v0[0] *= sm0.x; v0[1] *= sm0.y; v0[2] *= sm0.z; v0[3] *= sm0.w;
                v1[0] *= sm1.x; v1[1] *= sm1.y; v1[2] *= sm1.z; v1[3] *= sm1.w;
            }
            if (epi.xform_sign != nullptr) {
                const uint32_t sb0 = epi.xform_sign[col0 >> 3];
                const uint32_t sb1 = epi.xform_sign[col1 >> 3];
                const int bshift = (lane & 1) * 4;
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const uint32_t m0 = ((sb0 >> (bshift + c)) & 1u) << 31u;
                    const uint32_t m1 = ((sb1 >> (bshift + c)) & 1u) << 31u;
                    v0[c] = __uint_as_float(__float_as_uint(v0[c]) ^ m0);
                    v1[c] = __uint_as_float(__float_as_uint(v1[c]) ^ m1);
                }
            }
            hip_fwht128_wave32_vec4(v0);
            hip_fwht128_wave32_vec4(v1);
            if (rot256) {
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const float a0 = v0[c], a1 = v1[c];
                    v0[c] = a0 + a1;
                    v1[c] = a0 - a1;
                }
            }
            if (epi.act_scale != 1.0f) {
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    v0[c] *= epi.act_scale;
                    v1[c] *= epi.act_scale;
                }
            }
        }

        const size_t head_idx = (size_t) qi * (size_t) n_head + (size_t)(kvh * G + r);
        auto quant_store_half = [&](const float (&vh)[4], size_t half_b) {
            float amax = fmaxf(fmaxf(fabsf(vh[0]), fabsf(vh[1])),
                               fmaxf(fabsf(vh[2]), fabsf(vh[3])));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1)
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            const float sc = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : (zero_empty ? 0.0f : 1.0f);
            const float inv_s = (amax > 0.0f) ? (1.0f / sc) : 0.0f;
            auto q_u8 = [](float x) -> uint32_t {
                const int qi8 = (int) rintf(x);
                const int cl = (qi8 < -127) ? -127 : ((qi8 > 127) ? 127 : qi8);
                return (uint32_t)(uint8_t)(int8_t) cl;
            };
            const uint32_t p4 = q_u8(vh[0] * inv_s) | (q_u8(vh[1] * inv_s) << 8) |
                                (q_u8(vh[2] * inv_s) << 16) | (q_u8(vh[3] * inv_s) << 24);
            *reinterpret_cast<uint32_t*>(epi.out_xq + head_idx * HD + half_b * 128u + (size_t) lane * 4u) = p4;
            if (lane == 0) epi.out_xs[head_idx * 2u + half_b] = sc;
        };
        quant_store_half(v0, 0u);
        quant_store_half(v1, 1u);
    }
}

#endif // defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)

#endif  // defined(__HIPCC__)

}  // namespace
