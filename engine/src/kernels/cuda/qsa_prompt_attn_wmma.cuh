// Split from engine/src/kernels/cuda/qsa_prompt_attn.cu (Wave 23 modular split: S6 HIP RDNA3 WMMA prompt attention).
// RX 7800 XT (gfx1101, Wave32, ROCm 10.2 / HIP) EXCLUSIVE:
//   - Specializes directly to gfx1101 Wave32 16x16x16 WMMA (PA_KL=16, uint4 16B K-loads, v_wmma_f32_16x16x16_{f16,bf16}_w32).
//   - Replaces __shfl(row, nt * 16 + col) (4 ds_bpermute LDS ops/chunk) with 2 register-only __builtin_amdgcn_permlanex16 ops.
//   - Pure gfx1101 WGP-safe lgkmcnt(0)-only LDS barrier (hip_lds_barrier).
//   - Tuned __launch_bounds__(THREADS, 3) on prompt_attn_wmma_kernel.
//   - Strips dead gfx12 / non-WMMA trap branches while preserving all public hooks and dynamic env toggles.
namespace {

#if defined(__HIPCC__)
#define STRATA_PA_WMMA 1
#define STRATA_PA_GFX11 1
constexpr int PA_KL = 16;
#define PA_KOFF(half) 0
#define PA_ROW(i, half) (2 * (i) + (half))

typedef _Float16 wh8 __attribute__((ext_vector_type(PA_KL)));
typedef short wb8 __attribute__((ext_vector_type(PA_KL)));
typedef float wf8 __attribute__((ext_vector_type(8)));
constexpr int WCH = 32;          // cells per chunk (two 16-cell tiles)
constexpr int WVS = 80;          // staged V row stride in bytes (64 codes, 16-byte aligned, banks spread)

// TR (STRATA_PA_TRIM, experiment): rows = G (12) instead of 16 in part and p. The WMMA's rows 12..15 are zero queries whose scores
// nothing reads; the kernel never stores or reads them then, and the 12 real rows see the same values in the same order.
// Less LDS a block = more blocks resident on gfx1101 (64 KB LDS/CU, 128 KB/WGP).
template <int R, int VS = WVS>
struct alignas(16) SmemWT {
    float part[4][R][WCH + 1];   // q.k per dim group
    float p[R][WCH + 1];
    float vs[4][WCH];            // V scale per (group, cell)
    int valid[WCH];              // the cell has a resident pool row
    uint8_t v[4][WCH][VS];       // per wave: the chunk's V codes of its group, one row per cell
    float qmax[4];
    float alpha[16];
    float lsum[16];
    float mrow[16];
};
using SmemW = SmemWT<16>;

// WGP-safe LDS-only barrier for gfx1101 / ROCm 10.2: prevents clang from dropping lgkmcnt(0) before s_barrier
// in WGP mode while keeping in-flight global memory loads (vmcnt) active.
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__)
#define STRATA_PA_RDNA3_DEVICE 1
#else
#define STRATA_PA_RDNA3_DEVICE 0
#endif

__device__ __forceinline__ void hip_lds_barrier() {
#if STRATA_PA_RDNA3_DEVICE
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_waitcnt(0x7 | (0x3f << 10));  // lgkmcnt(0) only
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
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
template <bool SPLIT, bool GATE, bool RPF, int TR, bool BF16 = false, bool NT_KV = false>
__device__ __forceinline__ void prompt_attn_wmma_body(const float* __restrict__ q, QsaAttnPools p,
                                                      const int32_t* __restrict__ ids,
                                                      const int32_t* __restrict__ steps, int n_kv_heads,
                                                      int page_size, float scale_log2,
                                                      float* __restrict__ attn, int cap,
                                                      const float* __restrict__ qf,
                                                      uint16_t* __restrict__ o16, int64_t ld16) {
    __shared__ SmemWT<TR ? G : 16, TR >= 2 ? 72 : WVS> S;
    static_assert(sizeof(S) <= 65536u, "prompt_attn_wmma_body LDS exceeds gfx1101 64 KB/CU");
    const int qi = blockIdx.x, kvh = blockIdx.y;
    const int n_head = n_kv_heads * G;
    q += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    attn += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    ids += (size_t) qi * cap;
    const int n = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int col = lane & 15, half = lane >> 4;   // fragment column / k half
    const int dim0 = warp * 64;

    float qm = 0.0f;
    for (int i = t; i < G * HD; i += THREADS) qm = fmaxf(qm, fabsf(q[i]));
    qm = qsa_pa_warp_max_desc(qm);
    if (lane == 0) S.qmax[warp] = qm;
    if (t < 16) { S.mrow[t] = -INFINITY; S.lsum[t] = 0.0f; S.alpha[t] = 0.0f; }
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
                ql[kk][i] = (_Float16) (v - (float) hi);
            }
        }
    }

    wf8 acc[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[j] = wf8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const int n_chunks = (n + WCH - 1) / WCH;
    // chunk ci's cell for this lane (lane = cell index): its pool row, or -1 (past the selection, or non-resident page)
    auto row_of = [&](int ci) -> long long {
        const int c0 = ci * WCH;
        long long r = -1;
        if (c0 + lane < n) {
            const int cell = __ldg(ids + c0 + lane);
            if (cell >= 0) {
                const bool ps4 = (page_size == 4);
                const int blk = ps4 ? (cell >> 2) : (cell / page_size);
                const int off = ps4 ? (cell & 3)  : (cell % page_size);
                const long long page = (long long) __ldg(p.page_table + blk);
                if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + off;
            }
        }
        return r;
    };
    // a chunk's global reads: this wave's V slice (64 bytes of each row) and V scale, and the K fragments (16
    // consecutive codes per lane via uint4) and K scales of its two 16-cell tiles
    struct Chunk {
        long long row;
        uint4 v[4];
        float vsc, ksc[2];
        uint32_t kx[2][4][PA_KL / 4];
    };
    auto fetch = [&](long long row, Chunk& d) {
        d.row = row;
        d.v[0] = d.v[1] = d.v[2] = d.v[3] = make_uint4(0, 0, 0, 0);
        d.vsc = 0.0f;
        if (row >= 0) {
            const uint4* src = reinterpret_cast<const uint4*>(p.v_q + row * HD + dim0);
            d.v[0] = kv_load_u4<NT_KV>(src);     d.v[1] = kv_load_u4<NT_KV>(src + 1);
            d.v[2] = kv_load_u4<NT_KV>(src + 2); d.v[3] = kv_load_u4<NT_KV>(src + 3);
            const float vs_raw = __half2float(__ushort_as_half(kv_load_u16<NT_KV>(p.v_scale + row * (HD / KV_Q8_GROUP) + warp)));
            d.vsc = isfinite(vs_raw) ? vs_raw : 0.0f;
        }
        // Pure Wave32 register-only cross-half exchange via permlanex16 (replaces 4 ds_bpermute LDS shuffles).
        const uint64_t r_u64 = static_cast<uint64_t>(row);
        const int r_lo = static_cast<int>(static_cast<uint32_t>(r_u64));
        const int r_hi = static_cast<int>(static_cast<uint32_t>(r_u64 >> 32));
        const uint32_t o_lo = static_cast<uint32_t>(__builtin_amdgcn_permlanex16(r_lo, r_lo, 0x76543210u, 0xfedcba98u, false, false));
        const uint32_t o_hi = static_cast<uint32_t>(__builtin_amdgcn_permlanex16(r_hi, r_hi, 0x76543210u, 0xfedcba98u, false, false));
        const long long row_other = static_cast<long long>((static_cast<uint64_t>(o_hi) << 32) | o_lo);
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const long long rr = (half == nt) ? row : row_other;
            d.ksc[nt] = 0.0f;
            if (rr >= 0) {
                const float ks_raw = __half2float(__ushort_as_half(kv_load_u16<NT_KV>(p.k_scale + rr * (HD / KV_Q8_GROUP) + warp)));
                d.ksc[nt] = isfinite(ks_raw) ? ks_raw : 0.0f;
            }
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
#pragma unroll
                for (int i = 0; i < PA_KL / 4; ++i) d.kx[nt][kk][i] = 0;
                if (rr >= 0) {
                    const uint4 v = kv_load_u4<NT_KV>(reinterpret_cast<const uint4*>(p.k_q + rr * HD + dim0 + kk * 16));
                    d.kx[nt][kk][0] = v.x; d.kx[nt][kk][1] = v.y; d.kx[nt][kk][2] = v.z; d.kx[nt][kk][3] = v.w;
                }
            }
        }
    };
    auto chunk = [&](const Chunk& cd) {
        // stage this wave's V slice and scale
        {
            if constexpr (TR >= 2) {   // 72-byte rows (8-byte aligned): 1,024 bytes less LDS a block
                uint2* dst = reinterpret_cast<uint2*>(&S.v[warp][lane][0]);
                dst[0] = make_uint2(cd.v[0].x, cd.v[0].y); dst[1] = make_uint2(cd.v[0].z, cd.v[0].w);
                dst[2] = make_uint2(cd.v[1].x, cd.v[1].y); dst[3] = make_uint2(cd.v[1].z, cd.v[1].w);
                dst[4] = make_uint2(cd.v[2].x, cd.v[2].y); dst[5] = make_uint2(cd.v[2].z, cd.v[2].w);
                dst[6] = make_uint2(cd.v[3].x, cd.v[3].y); dst[7] = make_uint2(cd.v[3].z, cd.v[3].w);
            } else {
                uint4* dst = reinterpret_cast<uint4*>(&S.v[warp][lane][0]);
                dst[0] = cd.v[0]; dst[1] = cd.v[1]; dst[2] = cd.v[2]; dst[3] = cd.v[3];
            }
            S.vs[warp][lane] = cd.vsc;
            if (warp == 0) S.valid[lane] = cd.row >= 0;
        }
        // q.k over this wave's 64 dims for two 16-cell tiles, times the cell's K scale for this group
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            wf8 s = wf8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                if constexpr (BF16) {
                    const wb8 b = i8_to_b(cd.kx[nt][kk]);
                    s = wmma_bf16(qb[kk], b, s);
                } else {
                    const wh8 b = i8_to_h(cd.kx[nt][kk]);
                    s = wmma_f16(qh[kk], b, s);
                    if constexpr (SPLIT) s = wmma_f16(ql[kk], b, s);
                }
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) if (!TR || PA_ROW(i, half) < G) S.part[warp][PA_ROW(i, half)][nt * 16 + col] = s[i] * cd.ksc[nt];
        }
        hip_lds_barrier();
        // online softmax over the four groups' sum (fixed order): row t/8, 4 cells per thread
        if (!TR || t < G * 8) {   // (TR: the 4th wave has only the padding rows 12..15 and skips: a whole wave, so the shuffles stay uniform)
            const int r = t >> 3, sub = t & 7;
            float x[4], mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = sub * 4 + j;
                x[j] = S.valid[c] ? (((S.part[0][r][c] + S.part[1][r][c]) + S.part[2][r][c]) + S.part[3][r][c]) * qdown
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
        hip_lds_barrier();
        // p.v over this wave's 64 dims: 4 tiles of 16 dims, 2 k-steps of 16 cells
        {
            float vmax = S.vs[warp][lane];
            vmax = qsa_pa_warp_max_desc(vmax);
            const bool vmax_ok = (vmax > 0.0f && isfinite(vmax));
            const float vup = vmax_ok ? 16384.0f / vmax : 0.0f;
            const float vdown = vmax_ok ? vmax * (1.0f / 16384.0f) : 0.0f;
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
                        const float pv = (!TR || col < G ? S.p[col][cb + i] : 0.0f) * (S.vs[warp][cb + i] * vup);
                        ab[i] = f32_to_bf16_s(pv);
                    }
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int d = j * 16 + col;
                        wb8 b;
#pragma unroll
                        for (int i = 0; i < PA_KL; ++i) b[i] = f32_to_bf16_s((float) (int) (int8_t) S.v[warp][cb + i][d]);
                        tmp[j] = wmma_bf16(ab, b, tmp[j]);
                    }
                } else {
                    wh8 ah, al;
#pragma unroll
                    for (int i = 0; i < PA_KL; ++i) {
                        const float pv = (!TR || col < G ? S.p[col][cb + i] : 0.0f) * (S.vs[warp][cb + i] * vup);
                        const _Float16 hi = (_Float16) pv;
                        ah[i] = hi;
                        al[i] = (_Float16) (pv - (float) hi);
                    }
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int d = j * 16 + col;
                        wh8 b;
#pragma unroll
                        for (int i = 0; i < PA_KL; ++i) b[i] = (_Float16) (int) (int8_t) S.v[warp][cb + i][d];
                        tmp[j] = wmma_f16(ah, b, tmp[j]);
                        if constexpr (SPLIT) tmp[j] = wmma_f16(al, b, tmp[j]);
                    }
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
        // no barrier here: `v`/`vs` are this wave's own, and `p`/`alpha`/`valid` are rewritten only after the next
        // chunk's first barrier (which every wave reaches after its p.v)
    };
    if constexpr (RPF) {
        long long nrow = n_chunks > 0 ? row_of(0) : -1;
        for (int ci = 0; ci < n_chunks; ++ci) {
            Chunk d;
            fetch(nrow, d);
            if (ci + 1 < n_chunks) nrow = row_of(ci + 1);
            chunk(d);
        }
    } else {
        for (int ci = 0; ci < n_chunks; ++ci) {
            Chunk d;
            fetch(row_of(ci), d);
            chunk(d);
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

template <bool SPLIT, bool GATE = false, bool RPF = false, int TR = 0, bool BF16 = false, bool NT_KV = false>
__global__ void __launch_bounds__(THREADS, 3) prompt_attn_wmma_kernel(const float* __restrict__ q, QsaAttnPools p,
                                                                      const int32_t* __restrict__ ids,
                                                                      const int32_t* __restrict__ steps, int n_kv_heads,
                                                                      int page_size, float scale_log2,
                                                                      float* __restrict__ attn, int cap,
                                                                      const float* __restrict__ qf = nullptr,
                                                                      uint16_t* __restrict__ o16 = nullptr, int64_t ld16 = 0) {
    prompt_attn_wmma_body<SPLIT, GATE, RPF, TR, BF16, NT_KV>(q, p, ids, steps, n_kv_heads, page_size, scale_log2, attn, cap, qf, o16, ld16);
}

int hip_wmma_mode_env() {   // -1 unset (the arch default), 0 off, 1 forced, 2 auto
    const char* e = std::getenv("STRATA_HIP_WMMA");
    if (e == nullptr || e[0] == '\0') return -1;
    if (e[0] == '1') return 1;
    if (!std::strcmp(e, "auto")) return 2;
    return 0;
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
    const int mode = hip_wmma_mode_env();
    if (mode >= 1 && !told.exchange(true, std::memory_order_relaxed)) {
        std::fprintf(stderr, "strata: STRATA_HIP_WMMA: the prompt attention on matrix cores %s (gfx11)\n",
                     mode == 2 ? "chosen per call" : "on");
    }
    return 1;
}

bool qsa_prefill_fuse_gfx11_on() {
    const char* e = std::getenv("STRATA_QSA_PREFILL_FUSE_GFX11");
    return !(e != nullptr && e[0] == '0');
}

// Phase B2 (opt-in STRATA_RDNA3_BF16_FA=1, default OFF): native RDNA3 BF16 Wave32 16x16x16 WMMA QSA Flash Attention.
bool rdna3_bf16_fa_on() {
    return strata::kernels::rdna3_bf16_fa::bf16_fa_env_enabled();
}

bool hip_wmma_auto_pick(int arch, int64_t n_q, int64_t cap) {
    if (arch != 1 || !qsa_prefill_fuse_gfx11_on()) return false;
    const char* eq = std::getenv("STRATA_HIP_WMMA_MIN_Q");
    const char* ec = std::getenv("STRATA_HIP_WMMA_MIN_CAP");
    const int64_t min_q = eq ? (int64_t) std::atoll(eq) : (int64_t) 64;
    const int64_t min_cap = ec ? (int64_t) std::atoll(ec) : (int64_t) 0;
    return n_q >= min_q && cap >= min_cap;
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
template <bool SPLIT, bool GATE, bool NT_KV>
void pa_launch_nt(dim3 grid, cudaStream_t st, const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                  int n_kv_heads, int page_size, float scale_log2, float* attn, int cap, const float* qf, uint16_t* o16, int64_t ld16) {
    const char* e_trim = std::getenv("STRATA_PA_TRIM");
    const int trim = (e_trim != nullptr && e_trim[0] != '\0') ? std::atoi(e_trim) : PA_TRIM_DEFAULT;
    const char* e_rpf = std::getenv("STRATA_PA_RPF");
    const bool rpf = !(e_rpf != nullptr && e_rpf[0] == '0');
    if (rdna3_bf16_fa_on()) {
#define STRATA_PA_BF16(R, T) prompt_attn_wmma_kernel<false, GATE, R, T, true, NT_KV><<<grid, THREADS, 0, st>>>(q, pools, ids, steps, n_kv_heads, page_size, scale_log2, attn, cap, qf, o16, ld16)
        if (trim >= 2) { if (rpf) STRATA_PA_BF16(true, 2); else STRATA_PA_BF16(false, 2); }
        else if (trim == 1) { if (rpf) STRATA_PA_BF16(true, 1); else STRATA_PA_BF16(false, 1); }
        else { if (rpf) STRATA_PA_BF16(true, 0); else STRATA_PA_BF16(false, 0); }
#undef STRATA_PA_BF16
        return;
    }
#define STRATA_PA_L(R, T) prompt_attn_wmma_kernel<SPLIT, GATE, R, T, false, NT_KV><<<grid, THREADS, 0, st>>>(q, pools, ids, steps, n_kv_heads, page_size, scale_log2, attn, cap, qf, o16, ld16)
    if (trim >= 2) { if (rpf) STRATA_PA_L(true, 2); else STRATA_PA_L(false, 2); }
    else if (trim == 1) { if (rpf) STRATA_PA_L(true, 1); else STRATA_PA_L(false, 1); }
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

bool launch_wmma(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                 const QsaShapes& s, float* attn, int64_t n_q, cudaStream_t st, const float* gate_qf = nullptr,
                 uint16_t* gate_o16 = nullptr, int64_t gate_ld = 0) {
    {   // STRATA_QSA_STAT=1 (diagnostic): how much consecutive queries' selections overlap
        const bool stat_on = std::getenv("STRATA_QSA_STAT") != nullptr;
        static std::atomic<int> stat_calls{0};
        const int call_no = stat_on && n_q >= 2048 ? stat_calls.fetch_add(1, std::memory_order_relaxed) + 1 : 0;
        if (call_no >= 1 && call_no <= 4) {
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
    for (int64_t q0 = 0; q0 < n_q; q0 += 65535) {
        const int64_t nb = n_q - q0 < 65535 ? n_q - q0 : 65535;
        const char* e_fast = std::getenv("STRATA_PA_FAST");
        const bool fast = e_fast != nullptr && e_fast[0] == '1';
        const char* e_min_t = std::getenv("STRATA_PF_SWITCH_MIN_T");
        const int64_t min_t = e_min_t ? (int64_t) std::atoll(e_min_t) : (int64_t) 0;
        const dim3 grid((unsigned) nb, (unsigned) s.n_head_kv);
        const float* qq = q + q0 * s.n_head * HD;
        const int32_t* idq = ids + q0 * cap;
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
