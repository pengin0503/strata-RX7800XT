// Split from native_mmvq.cu: multi-column traits, native_mmvq_multi_kernel, and B6 rows kernel.
// RX 7800 XT (gfx1101, Wave32, ROCm 10.2 / HIP) exclusive.
#pragma once

namespace {

// ============================ plan v0.3 P3: ncols = 2..8 (speculative verify, small batches) ============================
//
// One generic kernel for every format, parameterized by the format's iteration traits below, which are
// transcribed from the ncols = 1 kernels above (same thread-to-block mapping, same blocks per iteration, same
// small-K rule). Column j reads activation blocks x + j * (n_in / 32) and writes y + j * n_out. Each (column,
// row) value is accumulated over kbx in the same order, summed across warps in the same order and reduced with
// the same warp tree as the ncols = 1 kernel, so every column is BITWISE equal to a single-column call on that
// column (checked by bench/micro/native_mmvq_multi.cpp).
constexpr int MAX_NCOLS = STRATA_VERIFY_MAX_T > 8 ? STRATA_VERIFY_MAX_T : 8;

__device__ __forceinline__ void mmvq_k45_scale_min(const uint8_t* scales8, int bq8_offset, uint16_t aux[2]) {
    const uint16_t* scales = reinterpret_cast<const uint16_t*>(scales8);
    const int j = bq8_offset >> 1;
    const int jm = j & 1;
    const uint32_t s0 = scales[jm];
    const uint32_t s2 = scales[jm + 2];
    const uint32_t s4 = scales[jm + 4];
    const uint32_t hi = uint32_t(-int32_t(j >= 2));
    aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
    aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
}
__device__ __forceinline__ void mmvq_k45_load_q8(const Q81Block* __restrict__ bq8, int bq8_offset, int iqs,
                                                 int u[4], float d8[2]) {
    const int qsub = (iqs >> 1) & 3;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const Q81Block* bq8i = bq8 + bq8_offset + i;
        d8[i] = __low2float(bq8i->ds);
        const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + qsub;
        u[2 * i] = q8[0];
        u[2 * i + 1] = q8[4];
    }
}

struct Q5KTraits {
    using Block = Q5KBlock;
    [[maybe_unused]] static constexpr int TYPE = 13;   // ggml type
    static constexpr int DIV = QK, T = QI / VDR, KBY = QK / Q8K, BPI = VDR * WARPS * WARP / QI;
    __device__ static int kqs(int tid) { return VDR * (tid & (T - 1)); }
    struct W { int vl[2], vh[2]; uint16_t aux[2]; half2 dm; int bq8_offset; };
    template<bool NT = false>
    __device__ static W load_nt(const Block* __restrict__ bq5, int iqs) {
        W r;
        r.bq8_offset = (iqs >> 2) & ~1;
        const int qsub = (iqs >> 1) & 3;
        const int* ql = reinterpret_cast<const int*>(bq5->qs + 16 * r.bq8_offset + 4 * qsub);
        const int* qh = reinterpret_cast<const int*>(bq5->qh + 4 * qsub);
        r.vl[0] = load_int_aligned_nt<NT>(ql);
        r.vl[1] = load_int_aligned_nt<NT>(ql + 4);
        r.vh[0] = load_int_aligned_nt<NT>(qh) >> r.bq8_offset;
        r.vh[1] = load_int_aligned_nt<NT>(qh + 4) >> r.bq8_offset;
        mmvq_k45_scale_min(bq5->scales, r.bq8_offset, r.aux);
        r.dm = load_half2_nt<NT>(&bq5->dm);
        return r;
    }
    __device__ static W load(const Block* __restrict__ bq5, int iqs) { return load_nt<false>(bq5, iqs); }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ bq8, int iqs) {
        int u[4];
        float d8[2];
        mmvq_k45_load_q8(bq8, r.bq8_offset, iqs, u, d8);
        const uint8_t* sc = reinterpret_cast<const uint8_t*>(r.aux);
        return q5_q8_dot_impl(r.vl, r.vh, u, sc, sc + 2, r.dm, d8);
    }
};
struct Q4KTraits {
    using Block = Q4KBlock;
    [[maybe_unused]] static constexpr int TYPE = 12;   // ggml type
    static constexpr int DIV = QK, T = QI / VDR, KBY = QK / Q8K, BPI = VDR * WARPS * WARP / QI;
    __device__ static int kqs(int tid) { return VDR * (tid & (T - 1)); }
    struct W { int v[2]; uint16_t aux[2]; half2 dm; int bq8_offset; };
    template<bool NT = false>
    __device__ static W load_nt(const Block* __restrict__ bq4, int iqs) {
        W r;
        r.bq8_offset = (iqs >> 2) & ~1;
        const int* ql = reinterpret_cast<const int*>(bq4->qs + 16 * r.bq8_offset + 4 * ((iqs >> 1) & 3));
        r.v[0] = load_int_aligned_nt<NT>(ql);
        r.v[1] = load_int_aligned_nt<NT>(ql + 4);
        mmvq_k45_scale_min(bq4->scales, r.bq8_offset, r.aux);
        r.dm = load_half2_nt<NT>(&bq4->dm);
        return r;
    }
    __device__ static W load(const Block* __restrict__ bq4, int iqs) { return load_nt<false>(bq4, iqs); }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ bq8, int iqs) {
        int u[4];
        float d8[2];
        mmvq_k45_load_q8(bq8, r.bq8_offset, iqs, u, d8);
        const uint8_t* sc = reinterpret_cast<const uint8_t*>(r.aux);
        return q4_q8_dot_impl(r.v, u, sc, sc + 2, r.dm, d8);
    }
};
struct Q20Traits {
    using Block = Q20Block;
    static constexpr int DIV = 64, T = 2, KBY = 2, BPI = WARPS * WARP / 2;
    __device__ static int kqs(int tid) { return tid & 1; }
    struct W { int qx[4], qy[4]; float d2; };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
        r.d2 = w->d;
        const int16_t* qs = reinterpret_cast<const int16_t*>(w->qs) + iqs * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int q = qs[j];
            const int qe = __byte_perm(0x020100ff, 0x020100ff, q >> 0);
            const int qo = __byte_perm(0x020100ff, 0x020100ff, q >> 2);
            r.qx[j] = __byte_perm(qe, qo, 0x5140);
            r.qy[j] = __byte_perm(qe, qo, 0x7362);
        }
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        const Q81Block* chunk = x + iqs;
        const int* q8 = reinterpret_cast<const int*>(chunk->qs);
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            sumi = mmvq_dp4a(q8[j * 2], r.qx[j], sumi);
            sumi = mmvq_dp4a(q8[j * 2 + 1], r.qy[j], sumi);
        }
        const float d8 = __low2float(chunk->ds);
        return r.d2 * d8 * sumi;
    }
};
struct Q3KTraits {
    using Block = Q3KBlock;
    [[maybe_unused]] static constexpr int TYPE = 11;   // ggml type
    static constexpr int DIV = 256, T = 16, KBY = 8, BPI = WARPS * WARP / 16;
    __device__ static int kqs(int tid) { return tid & 15; }
    struct W { int vl, vh; float d; const uint8_t* scales; int scale_offset, bq8_offset; };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
        r.bq8_offset = 4 * (iqs >> 3);
        r.scale_offset = (iqs & ~7) + ((iqs & 7) >> 2);
        r.d = w->d;
        r.vl = load_int_b2(w->qs, iqs);
        r.vh = ~load_int_b2(w->hmask, iqs & 7) >> r.bq8_offset;
        r.scales = w->scales;
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        int u[4];
        float d8[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            u[i] = reinterpret_cast<const int*>(x[r.bq8_offset + i].qs)[iqs & 7];
            d8[i] = __low2float(x[r.bq8_offset + i].ds);
        }
        return q3_q8_dot_impl(r.vl, r.vh, u, r.scales, r.scale_offset, r.d, d8);
    }
};
struct Q6KTraits {
    using Block = Q6KBlock;
    [[maybe_unused]] static constexpr int TYPE = 14;   // ggml type
    static constexpr int DIV = 256, T = 32, KBY = 8, BPI = WARPS * WARP / 32;
    __device__ static int kqs(int tid) { return tid & 31; }
    struct W { int vi0, vi1, sc0, sc1; float d; int bq8_offset; };
    template<bool NT = false>
    __device__ static W load_nt(const Block* __restrict__ w, int iqs) {
        W r;
        r.bq8_offset = 4 * (iqs >> 4) + ((iqs & 15) >> 3);
        const int scale_offset = 8 * (iqs >> 4) + ((iqs & 15) >> 2);
        const int vh_shift = 2 * ((iqs & 15) >> 3);
        const int vl = load_int_b2_nt<NT>(w->ql, iqs);
        const int vh = load_int_b2_nt<NT>(w->qh, 8 * (iqs >> 4) + (iqs & 7)) >> vh_shift;
        r.vi0 = mmvq_sub32_bytes((vl & 0x0f0f0f0f) | ((vh << 4) & 0x30303030));
        r.vi1 = mmvq_sub32_bytes(((vl >> 4) & 0x0f0f0f0f) | (vh & 0x30303030));
        r.sc0 = w->scales[scale_offset];
        r.sc1 = w->scales[scale_offset + 4];
        r.d = load_half_nt<NT>(&w->d);
        return r;
    }
    __device__ static W load(const Block* __restrict__ w, int iqs) { return load_nt<false>(w, iqs); }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        int u[2];
        float d8[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            u[i] = reinterpret_cast<const int*>(x[r.bq8_offset + 2 * i].qs)[iqs & 7];
            d8[i] = __low2float(x[r.bq8_offset + 2 * i].ds);
        }
        const float sumf = d8[0] * (mmvq_dp4a(r.vi0, u[0], 0) * r.sc0) +
                           d8[1] * (mmvq_dp4a(r.vi1, u[1], 0) * r.sc1);
        return r.d * sumf;
    }
};
struct IQ4XSTraits {
    using Block = IQ4XSBlock;
    [[maybe_unused]] static constexpr int TYPE = 23;   // ggml type
    static constexpr int DIV = 256, T = 8, KBY = 8, BPI = 4 * WARPS * WARP / 32;
    __device__ static int kqs(int tid) { return 4 * (tid & 7); }
    struct W { int2 v[4]; int ls; float dw; };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
#pragma unroll
        for (int j = 0; j < 4; ++j) r.v[j] = iq4_table_lookup(reinterpret_cast<const int*>(w->qs)[iqs + j]);
        r.ls = ((w->scales_l[iqs >> 3] >> (iqs & 0x04)) & 0x0f) | (((w->scales_h >> (iqs >> 1)) & 0x03) << 4);
        r.dw = __half2float(w->d);
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        const Q81Block& xi = x[iqs >> 2];
        const int* q8 = reinterpret_cast<const int*>(xi.qs);
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            sumi = mmvq_dp4a(r.v[j].x, q8[j], sumi);
            sumi = mmvq_dp4a(r.v[j].y, q8[j + 4], sumi);
        }
        sumi *= r.ls - 32;
        const float d = r.dw * __low2float(xi.ds);
        return d * sumi;
    }
};

// The four 32-element formats: `load` decodes the two 32-bit weight chunks and block scale once per (row, block),
// and `apply` runs the exact same mmvq_dp4a and scale arithmetic per activation column as `small_q8_dot`.
template<typename Weight, int Qi>
struct SmallTraits;

template<>
struct SmallTraits<Q40Block, 4> {
    using Block = Q40Block;
    static constexpr int DIV = 32, T = 2, KBY = 1, BPI = 2 * WARPS * WARP / 4;
    __device__ static int kqs(int tid) { return 2 * (tid & 1); }
    struct W { int vi0[2], vi1[2]; float d; };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int v = load_int_b2(w->qs, iqs + i);
            r.vi0[i] = (v >> 0) & 0x0f0f0f0f;
            r.vi1[i] = (v >> 4) & 0x0f0f0f0f;
        }
        r.d = w->d;
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        int sumi = 0;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            sumi = mmvq_dp4a(r.vi0[i], reinterpret_cast<const int*>(x->qs)[iqs + i], sumi);
            sumi = mmvq_dp4a(r.vi1[i], reinterpret_cast<const int*>(x->qs)[iqs + i + 4], sumi);
        }
        const float2 ds = __half22float2(x->ds);
        return r.d * (sumi * ds.x - 4 * ds.y);
    }
};

template<>
struct SmallTraits<Q50Block, 4> {
    using Block = Q50Block;
    static constexpr int DIV = 32, T = 2, KBY = 1, BPI = 2 * WARPS * WARP / 4;
    __device__ static int kqs(int tid) { return 2 * (tid & 1); }
    struct W { int vi0[2], vi1[2]; float d; };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
        const int qh = load_int_b2(w->qh, 0);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int vl = load_int_b2(w->qs, iqs + i);
            const int vh = qh >> (4 * (iqs + i));
            int vi0 = (vl >> 0) & 0x0f0f0f0f;
            vi0 |= (vh << 4) & 0x00000010;
            vi0 |= (vh << 11) & 0x00001000;
            vi0 |= (vh << 18) & 0x00100000;
            vi0 |= (vh << 25) & 0x10000000;
            r.vi0[i] = vi0;
            int vi1 = (vl >> 4) & 0x0f0f0f0f;
            vi1 |= (vh >> 12) & 0x00000010;
            vi1 |= (vh >> 5) & 0x00001000;
            vi1 |= (vh << 2) & 0x00100000;
            vi1 |= (vh << 9) & 0x10000000;
            r.vi1[i] = vi1;
        }
        r.d = w->d;
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        int sumi = 0;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            sumi = mmvq_dp4a(r.vi0[i], reinterpret_cast<const int*>(x->qs)[iqs + i], sumi);
            sumi = mmvq_dp4a(r.vi1[i], reinterpret_cast<const int*>(x->qs)[iqs + i + 4], sumi);
        }
        const float2 ds = __half22float2(x->ds);
        return r.d * (sumi * ds.x - 8 * ds.y);
    }
};

template<>
struct SmallTraits<Q80Block, 8> {
    using Block = Q80Block;
    static constexpr int DIV = 32, T = 4, KBY = 1, BPI = 2 * WARPS * WARP / 8;
    __device__ static int kqs(int tid) { return 2 * (tid & 3); }
    struct W { int v[2]; float d0; };
    template<bool NT = false>
    __device__ static W load_nt(const Block* __restrict__ w, int iqs) {
        W r;
        const uint64_t v64 = load_u64_b2_nt<NT>(w->qs, iqs);
        r.v[0] = static_cast<int>(static_cast<uint32_t>(v64));
        r.v[1] = static_cast<int>(static_cast<uint32_t>(v64 >> 32));
        r.d0 = load_half_nt<NT>(&w->d);
        return r;
    }
    __device__ static W load(const Block* __restrict__ w, int iqs) { return load_nt<false>(w, iqs); }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        const uint64_t u64 = load_u64_b2(x->qs, iqs);
        int sumi = mmvq_dp4a(r.v[0], static_cast<int>(static_cast<uint32_t>(u64)), 0);
        sumi = mmvq_dp4a(r.v[1], static_cast<int>(static_cast<uint32_t>(u64 >> 32)), sumi);
        const float d1 = __low2float(x->ds);
        return r.d0 * d1 * float(sumi);
    }
};

template<>
struct SmallTraits<IQ4NLBlock, 4> {
    using Block = IQ4NLBlock;
    static constexpr int DIV = 32, T = 2, KBY = 1, BPI = 2 * WARPS * WARP / 4;
    __device__ static int kqs(int tid) { return 2 * (tid & 1); }
    struct W { int2 v[2]; float dw; };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
#pragma unroll
        for (int i = 0; i < 2; ++i) r.v[i] = iq4_table_lookup(load_int_b2(w->qs, iqs + i));
        r.dw = __half2float(w->d);
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        const int* q8 = reinterpret_cast<const int*>(x->qs) + iqs;
        int sumi = 0;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            sumi = mmvq_dp4a(r.v[i].x, q8[i], sumi);
            sumi = mmvq_dp4a(r.v[i].y, q8[i + 4], sumi);
        }
        const float d = r.dw * __low2float(x->ds);
        return d * sumi;
    }
};

bool g_multi_exact = true;
// B6 STRATA_B6_MMVQ_ROWS (lab, default 0 = off): see native_mmvq_set_b6_rows
int g_b6_rows = -1;
inline int mmvq_parse_env_int_strtol(const char* v, int fallback) noexcept {
    if (!v || v[0] == '\0') return fallback;
    char* end = nullptr;
    const long parsed = std::strtol(v, &end, 10);
    if (end == v) return fallback;
    return static_cast<int>(parsed);
}

inline int8_t mmvq_env_tristate_strtol(const char* name) noexcept {
    const char* v = std::getenv(name);
    if (!v || v[0] == '\0') return -1;
    if (mmvq_env_disabled(v)) return 0;
    if (mmvq_env_enabled(v)) return 1;
    char* end = nullptr;
    const long parsed = std::strtol(v, &end, 10);
    if (end != v) return parsed != 0 ? 1 : 0;
    return 0;
}

int b6_rows_mode() {
    if (g_b6_rows >= 0) return g_b6_rows;
    static std::atomic<int> cached{-1};
    int val = cached.load(std::memory_order_acquire);
    if (val < 0) {
        const char* v = std::getenv("STRATA_B6_MMVQ_ROWS");
        if (!v || v[0] == '\0' || mmvq_env_disabled(v)) {
            val = 0;
        } else {
            val = std::max(0, mmvq_parse_env_int_strtol(v, 0));
        }
        cached.store(val, std::memory_order_release);
    }
    return val;
}

// S26 STRATA_TSUM=1 (TS): warp 0's NCOLS x ROWS sums as one transposed butterfly (s26_tsum.cuh), bitwise the same
static bool s26_tsum_on() {
    return mmvq_env_flag("STRATA_TSUM", false);
}

template<typename F, bool NT>
__device__ __forceinline__ typename F::W mmvq_trait_load(const typename F::Block* __restrict__ w, int kqs) {
    if constexpr (std::is_same_v<F, Q5KTraits> || std::is_same_v<F, Q4KTraits> ||
                  std::is_same_v<F, Q6KTraits> || std::is_same_v<F, SmallTraits<Q80Block, 8>>) {
        return F::template load_nt<NT>(w, kqs);
    } else {
        return F::load(w, kqs);
    }
}

#if defined(__HIP_PLATFORM_AMD__)
#define STRATA_MULTI_HI_ROWS_MIN_BLOCKS 2
#else
#define STRATA_MULTI_HI_ROWS_MIN_BLOCKS 1
#endif
// The normal, S26 pair and multi-projection grids differ only in which
// matrix and *local* block number they supply. Keep a single reduction body.
template<typename F, int NCOLS, int NW, int ROWS, bool TS, bool NT = false>
__device__ __forceinline__ void native_mmvq_multi_block(const typename F::Block* __restrict__ w,
        const Q81Block* x_, float* y_, int n_in, int n_out, int bxi) {
    const Q81Block* STRATA_PDL_RESTRICT x = x_;   // __restrict__ below sm_70 only (pdl.hpp, #1469)
    float* STRATA_PDL_RESTRICT y = y_;
    constexpr int BPI = F::BPI * NW / WARPS;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * bxi;
    const int blocks_per_row = n_in / F::DIV;
    const int x_stride = n_in / Q8K;
    const int kqs = F::kqs(tid);
    float tmp[NCOLS][ROWS] = {};
    int kbx = tid / F::T;
    if constexpr (kPdlPrefetch) {
        // PDL (pdl.hpp): the first block's weights are loaded before waiting for the activations, then that block
        // is applied exactly as the loop below would apply it (the same rows, columns and order)
        typename F::W w0[ROWS];
        if (kbx < blocks_per_row) {
#pragma unroll
            for (int i = 0; i < ROWS; ++i)
                if (row0 + i < n_out) w0[i] = mmvq_trait_load<F, NT>(w + std::size_t(row0 + i) * blocks_per_row + kbx, kqs);
        }
        pdl_trigger();
        pdl_wait();
        if (kbx < blocks_per_row) {
            const int kby = kbx * F::KBY;
#pragma unroll
            for (int i = 0; i < ROWS; ++i) {
                if (row0 + i < n_out) {
#pragma unroll
                    for (int j = 0; j < NCOLS; ++j)
                        tmp[j][i] += F::apply(w0[i], x + std::size_t(j) * x_stride + kby, kqs);
                }
            }
        }
        kbx += BPI;
    }
    for (; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * F::KBY;
        typename F::W wv[ROWS];
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                wv[i] = mmvq_trait_load<F, NT>(w + block, kqs);
            }
        }
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
#pragma unroll
                for (int j = 0; j < NCOLS; ++j)
                    tmp[j][i] += F::apply(wv[i], x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    if constexpr (NW > 1) {
        __shared__ __align__(16) float partial[NW - 1][NCOLS][ROWS][WARP];
        if (threadIdx.y > 0) {
#pragma unroll
            for (int j = 0; j < NCOLS; ++j)
#pragma unroll
                for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
        }
        mmvq_lds_barrier();
        if (threadIdx.y > 0) return;
#pragma unroll
        for (int j = 0; j < NCOLS; ++j)
#pragma unroll
            for (int i = 0; i < ROWS; ++i)
#pragma unroll
                for (int l = 0; l < NW - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
    }
    if constexpr (TS) {
        constexpr int V = NCOLS * ROWS, P = s26ts::pow2_ceil(V);
        float v[P];
#pragma unroll
        for (int j = 0; j < NCOLS; ++j)
#pragma unroll
            for (int i = 0; i < ROWS; ++i) v[j * ROWS + i] = tmp[j][i];
#pragma unroll
        for (int k = V; k < P; ++k) v[k] = 0.0f;
        const float sum = s26ts::tsum<P>(v, int(threadIdx.x));
        const int k = s26ts::tsum_token<P>(int(threadIdx.x));
        const int j = k / ROWS, i = k % ROWS;
        if (int(threadIdx.x) == s26ts::tsum_lane<P>(k) && k < V && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = sum;
        return;
    }
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

// S26 STRATA_LFUSE (PAIR): blocks n_out.. compute the same rows of w2 into y2.
template<typename F, int NCOLS, int NW, int ROWS, bool TS = false, bool PAIR = false, bool NT = false>
__launch_bounds__(NW * WARP, (ROWS <= 2 ? 4 : STRATA_MULTI_HI_ROWS_MIN_BLOCKS))
__global__ void native_mmvq_multi_kernel(const typename F::Block* __restrict__ w, const Q81Block* x_, float* y_,
                                         int n_in, int n_out,
                                         const typename F::Block* __restrict__ w2 = nullptr, float* __restrict__ y2 = nullptr) {
    int bxi = int(blockIdx.x);
    if constexpr (PAIR) {
        if (bxi >= n_out / ROWS) { bxi -= n_out / ROWS; w = w2; y_ = y2; }
    }
    native_mmvq_multi_block<F, NCOLS, NW, ROWS, TS, NT>(w, x_, y_, n_in, n_out, bxi);
}

int dev_class() {   // 1 = gfx12, 2 = sm_86, 3 = sm_120, 4 = gfx1101, 0 = the rest; lock-free per-device cache
    static std::atomic<int> cls[64]{};   // 0 unknown, else class + 1
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return 0;
    }
    const int cached = cls[dev].load(std::memory_order_acquire);
    if (cached != 0) return cached - 1;
    int c = 0;
#if defined(__HIPCC__)
    cudaDeviceProp p;
    if (cudaGetDeviceProperties(&p, dev) == cudaSuccess) {
        if (strata::kernels::gfx_arch_is_gfx12(p.gcnArchName)) c = 1;
        else if (strata::kernels::gfx_arch_is(p.gcnArchName, "gfx1101") && p.warpSize == 32) c = 4;
    }
#else
    int major = 0, minor = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess) {
        if (major == 8 && minor == 6) c = 2;
        else if (major == 12 && minor == 0) c = 3;
    }
#endif
    (void) cudaGetLastError();
    cls[dev].store(c + 1, std::memory_order_release);
    return c;
}
template<typename F>
bool q8_0_rows1(int n_in, int n_out) {
    if constexpr (!std::is_same_v<F, SmallTraits<Q80Block, 8>>) {
        (void) n_in; (void) n_out;
        return false;
    } else {
        const int c = dev_class();
        if (c == 0 || c == 4) return false;
        if (const char* v = std::getenv("STRATA_NO_MMVQ_ROWS2"); v != nullptr && v[0] != '\0' && mmvq_env_disabled(v)) {
            return false;
        }
#if defined(__HIPCC__)
        return (c == 1 && n_in <= 4096 && n_out >= 4096);
#else
        return (c == 1 && n_in <= 4096 && n_out >= 4096) || (c == 2 && n_out >= 2048) ||
               (c == 3 && mmvq_env_flag("STRATA_Q80_ROWS1", false));
#endif
    }
}

// ---- B6 STRATA_B6_MMVQ_ROWS (lab, opt-in): exact multi-column layout with each column's activation fragment
// loaded ONCE per weight block and reused across ROWS rows of the block.
template<typename F> struct B6X { static constexpr bool ok = false; };
template<> struct B6X<Q6KTraits> {
    static constexpr bool ok = true;
    struct X { int u[2]; float d8[2]; };
    struct W { int vi[2], sc[2]; float d; };
    __device__ static X xload(const Q81Block* x, int iqs) {
        X r;
        const int off = 4 * (iqs >> 4) + ((iqs & 15) >> 3);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            r.u[i] = reinterpret_cast<const int*>(x[off + 2 * i].qs)[iqs & 7];
            r.d8[i] = __low2float(x[off + 2 * i].ds);
        }
        return r;
    }
    __device__ static W wload(const Q6KBlock* __restrict__ w, int iqs) {
        const Q6KTraits::W t = Q6KTraits::load(w, iqs);
        W r;
        r.vi[0] = t.vi0;
        r.vi[1] = t.vi1;
        r.sc[0] = t.sc0;
        r.sc[1] = t.sc1;
        r.d = t.d;
        return r;
    }
    __device__ static float dot(const W& w, const X& x) {
        const float sumf = x.d8[0] * (mmvq_dp4a(w.vi[0], x.u[0], 0) * w.sc[0]) +
                           x.d8[1] * (mmvq_dp4a(w.vi[1], x.u[1], 0) * w.sc[1]);
        return w.d * sumf;
    }
};
template<typename T, int KIND> struct B6XK {
    static constexpr bool ok = true;
    struct X { int u[4]; float d8[2]; };
    using W = typename T::W;
    __device__ static X xload(const Q81Block* bq8, int iqs) {
        X r;
        mmvq_k45_load_q8(bq8, (iqs >> 2) & ~1, iqs, r.u, r.d8);
        return r;
    }
    __device__ static W wload(const typename T::Block* __restrict__ w, int iqs) { return T::load(w, iqs); }
    __device__ static float dot(const W& w, const X& x) {
        const uint8_t* sc = reinterpret_cast<const uint8_t*>(w.aux);
        if constexpr (KIND == 4) return q4_q8_dot_impl(w.v, x.u, sc, sc + 2, w.dm, x.d8);
        else return q5_q8_dot_impl(w.vl, w.vh, x.u, sc, sc + 2, w.dm, x.d8);
    }
};
template<> struct B6X<Q4KTraits> : B6XK<Q4KTraits, 4> {};
template<> struct B6X<Q5KTraits> : B6XK<Q5KTraits, 5> {};
template<> struct B6X<IQ4XSTraits> {
    static constexpr bool ok = true;
    struct X { int u0[4], u1[4]; float dx; };
    using W = IQ4XSTraits::W;
    __device__ static X xload(const Q81Block* x, int iqs) {
        X r;
        const Q81Block& xi = x[iqs >> 2];
        const int* q8 = reinterpret_cast<const int*>(xi.qs);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            r.u0[j] = q8[j];
            r.u1[j] = q8[j + 4];
        }
        r.dx = __low2float(xi.ds);
        return r;
    }
    __device__ static W wload(const IQ4XSBlock* __restrict__ w, int iqs) { return IQ4XSTraits::load(w, iqs); }
    __device__ static float dot(const W& w, const X& x) {
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            sumi = mmvq_dp4a(w.v[j].x, x.u0[j], sumi);
            sumi = mmvq_dp4a(w.v[j].y, x.u1[j], sumi);
        }
        sumi *= w.ls - 32;
        const float d = w.dw * x.dx;
        return d * sumi;
    }
};

#if defined(__HIP_PLATFORM_AMD__)
#define STRATA_B6_MIN_BLOCKS(ROWS) ((ROWS) <= 2 ? 4 : 2)
#else
#define STRATA_B6_MIN_BLOCKS(ROWS) 1
#endif
template<typename F, int NCOLS, int ROWS>
__launch_bounds__(WARPS * WARP, STRATA_B6_MIN_BLOCKS(ROWS))
__global__ void b6_mmvq_rows_kernel(const typename F::Block* __restrict__ w, const Q81Block* __restrict__ x,
                                    float* __restrict__ y, int n_in, int n_out) {
    using XB = B6X<F>;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / F::DIV;
    const int x_stride = n_in / Q8K;
    const int kqs = F::kqs(tid);
    float tmp[NCOLS][ROWS] = {};
    for (int kbx = tid / F::T; kbx < blocks_per_row; kbx += F::BPI) {
        const int kby = kbx * F::KBY;
        typename XB::X xv[NCOLS];
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) xv[j] = XB::xload(x + std::size_t(j) * x_stride + kby, kqs);
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const typename XB::W wv = XB::wload(w + std::size_t(row0 + i) * blocks_per_row + kbx, kqs);
#pragma unroll
                for (int j = 0; j < NCOLS; ++j) tmp[j][i] += XB::dot(wv, xv[j]);
            }
        }
    }
    __shared__ __align__(16) float partial[WARPS - 1][NCOLS][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < NCOLS; ++j)
#pragma unroll
            for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    mmvq_lds_barrier();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
#pragma unroll
            for (int l = 0; l < WARPS - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

// the B6 launch for a format that has a B6X: true when it ran.
template<typename F, int NCOLS>
bool b6_launch(const typename F::Block* w, const Q81Block* x, float* y, int n_in, int n_out, cudaStream_t s) {
    if constexpr (!B6X<F>::ok) {
        return false;
    } else {
        const int mode = b6_rows_mode();
        if (mode <= 0 || !g_multi_exact || n_in / F::DIV < 1) return false;
        const int rows = mode == 1 ? 2 : mode;
        const dim3 threads(WARP, WARPS);
        if (rows == 2)
            b6_mmvq_rows_kernel<F, NCOLS, 2><<<unsigned((n_out + 1) >> 1), threads, 0, s>>>(w, x, y, n_in, n_out);
        else if (rows == 8)
            b6_mmvq_rows_kernel<F, NCOLS, 8><<<unsigned((n_out + 7) >> 3), threads, 0, s>>>(w, x, y, n_in, n_out);
        else
            b6_mmvq_rows_kernel<F, NCOLS, 4><<<unsigned((n_out + 3) >> 2), threads, 0, s>>>(w, x, y, n_in, n_out);
        return true;
    }
}

#if !defined(__HIPCC__)
// ---- STRATA_Q8_V70=1 (opt-in, Volta sm_70 only): the dense Q8_0 GEMV of 2..4 columns with its block loop unrolled.
// The default multi-column kernel (native_mmvq_multi_kernel<SmallTraits<Q80Block, 8>, NCOLS, WARPS, 2>) walks a row's
// blocks in a loop whose trip count is only known at run time, so a thread has one block of weights in flight at a time;
// with the 34-byte blocks (16-bit loads) a V100 reads Flash-Next's 6144 -> 2560 projections (ssm_out, attn_output) at
// 540-570 GB/s for 3 columns.  Here the trip count NIT = n_in / 1024 is a template parameter and every iteration's
// weights are loaded (F::load) before the first dot.  Each thread keeps the default kernel's blocks (kbx = tid / 4 +
// 32 it, the same two ints), adds F::apply's values in the same order per (column, row), and the cross-warp sum and xor
// tree are the default's, so every output is bitwise the default kernel's (and so a single-column call's).
// Taken for 2..4 columns, n_in a multiple of 1024 (2..8 x 1024) and an even n_out, not with STRATA_TSUM (another
// reduction; STRATA_B6_MMVQ_ROWS has no Q8_0 kernel, b6_launch declines it first).  Device code for sm_70 only (an
// empty kernel elsewhere, never launched: q8_v70_on asks for compute capability 7.0).
template<typename F, int NCOLS, int NIT>
__launch_bounds__(WARPS * WARP, 4)
__global__ void q8_v70_kernel(const typename F::Block* __restrict__ w, const Q81Block* __restrict__ x, float* __restrict__ y,
                              int n_in, int n_out) {
    static_assert(F::BPI == 32 && F::T == 4, "the Q8_0 traits' thread layout");
    static_assert(NCOLS >= 2 && NCOLS <= 4 && NIT >= 2 && NIT <= 8, "q8_v70_launch's instantiations");
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 700
    (void) w; (void) x; (void) y; (void) n_in; (void) n_out;
#else
    constexpr int ROWS = 2;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / F::DIV;
    const int x_stride = n_in / Q8K;
    const int kqs = F::kqs(tid);
    typename F::W wv[NIT][ROWS];
#pragma unroll
    for (int it = 0; it < NIT; ++it)
#pragma unroll
        for (int i = 0; i < ROWS; ++i)
            wv[it][i] = F::load(w + std::size_t(row0 + i) * blocks_per_row + tid / F::T + it * F::BPI, kqs);
    float tmp[NCOLS][ROWS] = {};
#pragma unroll
    for (int it = 0; it < NIT; ++it) {
        const int kby = (tid / F::T + it * F::BPI) * F::KBY;
#pragma unroll
        for (int i = 0; i < ROWS; ++i)
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) tmp[j][i] += F::apply(wv[it][i], x + std::size_t(j) * x_stride + kby, kqs);
    }
    __shared__ __align__(16) float partial[WARPS - 1][NCOLS][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < NCOLS; ++j)
#pragma unroll
            for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
#pragma unroll
            for (int l = 0; l < WARPS - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
#endif
}
bool q8_v70_on() {
    const bool env = mmvq_env_flag("STRATA_Q8_V70", false);
    if (!env) return false;
    static std::atomic<int> per_dev[64]{};   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
    int st = per_dev[dev].load(std::memory_order_acquire);
    if (st == 0) {
        int maj = 0, mnr = 0;
        const bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        if (!ok) (void) cudaGetLastError();
        st = ok && maj == 7 && mnr == 0 ? 2 : 1;
        per_dev[dev].store(st, std::memory_order_release);
        if (st == 2) std::fprintf(stderr, "strata: STRATA_Q8_V70=1: the unrolled Q8_0 GEMV for 2-4 columns on CUDA%d "
                                          "(bitwise the default kernel)\n", dev);
    }
    return st == 2;
}
template<typename F, int NCOLS>
bool q8_v70_launch(const typename F::Block* w, const Q81Block* x, float* y, int n_in, int n_out, cudaStream_t s) {
    if constexpr (!std::is_same_v<F, SmallTraits<Q80Block, 8>> || NCOLS < 2 || NCOLS > 4) {
        (void) w; (void) x; (void) y; (void) n_in; (void) n_out; (void) s;
        return false;
    } else {
        if (!g_multi_exact || s26_tsum_on() || n_in % 1024 != 0 || n_out % 2 != 0) return false;
        const int nit = n_in / 1024;
        if (nit < 2 || nit > 8 || !q8_v70_on()) return false;
        const dim3 threads(WARP, WARPS), blocks(unsigned(n_out / 2));
        switch (nit) {
        case 2: q8_v70_kernel<F, NCOLS, 2><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out); break;
        case 3: q8_v70_kernel<F, NCOLS, 3><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out); break;
        case 4: q8_v70_kernel<F, NCOLS, 4><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out); break;
        case 5: q8_v70_kernel<F, NCOLS, 5><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out); break;
        case 6: q8_v70_kernel<F, NCOLS, 6><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out); break;
        case 7: q8_v70_kernel<F, NCOLS, 7><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out); break;
        case 8: q8_v70_kernel<F, NCOLS, 8><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out); break;
        default: return false;
        }
        return true;
    }
}
#endif
inline bool mmvq_force_rows1() {
    return mmvq_env_flag("STRATA_NO_MMVQ_ROWS2", false);
}

template<typename F, int NCOLS>
void launch_multi_n(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, cudaStream_t s) {
    const auto* w = static_cast<const typename F::Block*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    if (b6_launch<F, NCOLS>(w, x, y, n_in, n_out, s)) return;   // STRATA_B6_MMVQ_ROWS
#if !defined(__HIPCC__)
    if (q8_v70_launch<F, NCOLS>(w, x, y, n_in, n_out, s)) return;   // STRATA_Q8_V70 (Volta)
#endif
    if (!g_multi_exact) {
        constexpr int NW = NCOLS <= 4 ? 4 : 2;
        const unsigned blocks = unsigned((std::size_t(n_out) + 1) / 2);
        launch_pdl(native_mmvq_multi_kernel<F, NCOLS, NW, 2, false, false>, dim3(blocks), dim3(WARP, NW), 0, s, w, x, y, n_in, n_out,
                   (const typename F::Block*) nullptr, (float*) nullptr);
        return;
    }
    const dim3 threads(WARP, WARPS);
    const typename F::Block* const no_w2 = nullptr;
    float* const no_y2 = nullptr;
    constexpr bool kHasNt = std::is_same_v<F, Q5KTraits> || std::is_same_v<F, Q4KTraits> ||
                            std::is_same_v<F, Q6KTraits> || std::is_same_v<F, SmallTraits<Q80Block, 8>>;
    const std::size_t weight_bytes = std::size_t(n_out) * std::size_t(n_in / F::DIV) * sizeof(typename F::Block);
    const bool use_nt = kHasNt && dev_class() == 4 && mmvq_nt_weights_enabled(weight_bytes);
    const bool use_ts = s26_tsum_on();
    auto dispatch_rows = [&](auto rows_tag, unsigned blocks) {
        constexpr int R = decltype(rows_tag)::value;
        if (use_nt) {
            if (use_ts) launch_pdl(native_mmvq_multi_kernel<F, NCOLS, WARPS, R, true, false, true>, dim3(blocks), threads, 0, s, w, x, y, n_in, n_out, no_w2, no_y2);
            else        launch_pdl(native_mmvq_multi_kernel<F, NCOLS, WARPS, R, false, false, true>, dim3(blocks), threads, 0, s, w, x, y, n_in, n_out, no_w2, no_y2);
        } else {
            if (use_ts) launch_pdl(native_mmvq_multi_kernel<F, NCOLS, WARPS, R, true, false, false>, dim3(blocks), threads, 0, s, w, x, y, n_in, n_out, no_w2, no_y2);
            else        launch_pdl(native_mmvq_multi_kernel<F, NCOLS, WARPS, R, false, false, false>, dim3(blocks), threads, 0, s, w, x, y, n_in, n_out, no_w2, no_y2);
        }
    };
    if ((mmvq_force_rows1() || q8_0_rows1<F>(n_in, n_out)) && n_in / F::DIV >= F::BPI) {
        dispatch_rows(std::integral_constant<int, 1>{}, unsigned(n_out));
        return;
    }
    dispatch_rows(std::integral_constant<int, 2>{}, unsigned((std::size_t(n_out) + 1) >> 1));
}

template<typename F>
void launch_multi(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
                  void* stream) {
    const auto s = static_cast<cudaStream_t>(stream);
    if (ncols > 8) {
        const std::size_t x_col_bytes = std::size_t(n_in / 32) * sizeof(Q81Block);
        const auto* xb = static_cast<const uint8_t*>(x_q8_1);
        int c0 = 0;
        while (c0 < ncols) {
            int rem = ncols - c0;
            int chunk = rem > 8 ? (rem == 9 ? 5 : 8) : rem;
            launch_multi<F>(weights, xb + std::size_t(c0) * x_col_bytes, y + std::size_t(c0) * std::size_t(n_out),
                            n_in, n_out, chunk, stream);
            c0 += chunk;
        }
        return;
    }
    switch (ncols) {
        case 2: launch_multi_n<F, 2>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 3: launch_multi_n<F, 3>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 4: launch_multi_n<F, 4>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 5: launch_multi_n<F, 5>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 6: launch_multi_n<F, 6>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 7: launch_multi_n<F, 7>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 8: launch_multi_n<F, 8>(weights, x_q8_1, y, n_in, n_out, s); break;
        default: throw std::invalid_argument("native MMVQ multi-column launch requires 2 <= ncols <= MAX_NCOLS");
    }
}

// ============================ gfx1101 Wave32 Super-Fused Multi-Projection & SwiGLU-Q8_1 ============================
// STRATA_GFX11_MMVQ_SUPERFUSE: default ON on gfx1101 (Wave32), lock-free atomic + std::strtol parsing.
// Stages/quantizes the shared Q8_1 activation tile ONCE in __align__(16) LDS and streams across up to 4
// sibling weight matrices in a single grid launch, with optional fused gate+up -> SwiGLU -> block_q8_1 epilogue.
constexpr std::size_t kMmvqGfx1101MaxLdsBytes = 65536u;

inline int8_t mmvq_superfuse_env_tristate() noexcept {
    static std::atomic<int8_t> cached{-2};  // -2 unknown, -1 unset, 0 off, 1 on
    int8_t v = cached.load(std::memory_order_acquire);
    if (v == -2) {
        v = mmvq_env_tristate_strtol("STRATA_GFX11_MMVQ_SUPERFUSE");
        cached.store(v, std::memory_order_release);
    }
    return v;
}

inline int8_t mmvq_legacy_fuse_env_tristate() noexcept {
    static std::atomic<int8_t> cached{-2};
    int8_t v = cached.load(std::memory_order_acquire);
    if (v == -2) {
        v = mmvq_env_tristate_strtol("STRATA_FUSE_DENSE_PROJ");
        cached.store(v, std::memory_order_release);
    }
    return v;
}

inline bool mmvq_superfuse_enabled() noexcept {
    const int8_t sf = mmvq_superfuse_env_tristate();
    if (sf >= 0) return sf == 1;
    const int8_t leg = mmvq_legacy_fuse_env_tristate();
    if (leg == 0) return false;
    return dev_class() == 4;  // Default ON on RX 7800 XT (gfx1101, Wave32)
}

inline bool mmvq_superfuse_type_ok(int type) noexcept {
    return type == 2 || type == 6 || type == 8 || type == 11 || type == 12 ||
           type == 13 || type == 14 || type == 20 || type == 23;
}

inline int mmvq_superfuse_type_div(int type) noexcept {
    return (type == 2 || type == 6 || type == 8 || type == 20) ? 32 : 256;
}

struct SuperfusePlan {
    NativeMmvqProjection proj[kMmvqSuperfuseMaxProjections] = {};
    int tile_offsets[kMmvqSuperfuseMaxProjections + 1] = {};
    int active_count = 0;
    int blocks = 0;
    int type = 0;
    unsigned mask = 0u;
    bool uniform_rows = false;

#if defined(__HIPCC__) || defined(__CUDACC__)
    __host__ __device__
#endif
    NativeMmvqProjection select(int& block) const {
        for (int idx = active_count - 1; idx > 0; --idx) {
            if (block >= tile_offsets[idx]) {
                block -= tile_offsets[idx];
                return proj[idx];
            }
        }
        return proj[0];
    }
};

inline SuperfusePlan build_superfuse_plan(const NativeMmvqProjection* p, int count, int n_in, int ncols,
                                          bool allow_null_y = false) {
    SuperfusePlan plan{};
    if (!p || count < 2 || count > kMmvqSuperfuseMaxProjections || ncols < 1 || ncols > 8 ||
        n_in <= 0 || n_in > std::numeric_limits<int>::max() / ncols) {
        return plan;
    }
    // Select the largest sibling group sharing a supported GGML type (2..4 projections).
    int best_type = 0;
    int best_cnt = 0;
    unsigned best_mask = 0u;
    for (int i = 0; i < count; ++i) {
        const int t = p[i].type;
        if (!mmvq_superfuse_type_ok(t)) continue;
        if (n_in % mmvq_superfuse_type_div(t) != 0) continue;
        unsigned m = 0u;
        int c = 0;
        for (int j = i; j < count; ++j) {
            if (p[j].type == t) {
                m |= (1u << j);
                ++c;
            }
        }
        if (c > best_cnt) {
            best_cnt = c;
            best_type = t;
            best_mask = m;
        }
    }
    if (best_cnt < 2) return plan;

    const auto tiles = [](int rows) -> int { return (rows + 1) >> 1; };
    int total_rows = 0;
    int out_idx = 0;
    int offset = 0;
    bool same_rows = true;
    int first_rows = 0;
    const uintptr_t w_align_mask = (best_type == 12 || best_type == 13) ? 3u : 1u;
    for (int k = 0; k < count; ++k) {
        if ((best_mask & (1u << k)) == 0u) continue;
        const auto& q = p[k];
        if (q.rows <= 0 || q.rows > std::numeric_limits<int>::max() / ncols ||
            q.rows > std::numeric_limits<int>::max() - total_rows || !q.weights ||
            (reinterpret_cast<std::uintptr_t>(q.weights) & w_align_mask) != 0u) {
            return {};
        }
        if (!allow_null_y && (!q.y || (reinterpret_cast<std::uintptr_t>(q.y) & 3u) != 0u)) {
            return {};
        }
        if (out_idx == 0) first_rows = q.rows;
        else if (q.rows != first_rows) same_rows = false;
        plan.proj[out_idx] = q;
        plan.tile_offsets[out_idx] = offset;
        offset += tiles(q.rows);
        total_rows += q.rows;
        ++out_idx;
    }
    plan.tile_offsets[out_idx] = offset;
    plan.active_count = out_idx;
    plan.blocks = offset;
    plan.type = best_type;
    plan.mask = best_mask;
    plan.uniform_rows = same_rows;
    return plan;
}

// Cooperatively stage or on-the-fly quantize (float -> Q81Block) one K-tile of shared activations
// into __align__(16) LDS once per K-tile. Uses Wave32 DPP warp_max / warp_sum (zero bound_ctrl=false).
template <int NCOLS, int TILE_Q8, bool QUANT_F32>
__device__ __forceinline__ void mmvq_stage_q8_1_tile_lds(
    Q81Block (&s_x)[NCOLS][TILE_Q8], const float* __restrict__ x_f32, const Q81Block* __restrict__ x_q8_1,
    int n_in, int x_stride, int kby0) {
    const int lane = int(threadIdx.x);
    const int wid = int(threadIdx.y);
    const int tid = WARP * wid + lane;
    if constexpr (QUANT_F32) {
        // Each Wave32 (32 lanes) quantizes one 32-element Q8_1 block in registers and writes to LDS.
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            const float* xcol = x_f32 + std::size_t(j) * std::size_t(n_in);
            for (int b = wid; b < TILE_Q8; b += WARPS) {
                const int gb = kby0 + b;
                if (gb < x_stride) {
                    const float xi = xcol[gb * Q8K + lane];
                    const float amax = warp_max(fabsf(xi));
                    const float sum = warp_sum(xi);
                    const float d = q8_1_finite(amax / 127.0f);
                    const int8_t q = q8_1_quant(xi, d, amax);
                    s_x[j][b].qs[lane] = q;
                    if (lane == 0) s_x[j][b].ds = q8_1_ds(d, sum);
                }
            }
        }
    } else {
        // Coalesced 32-bit copy of Q81Block (9 uint32_t per 36B block) from global memory into LDS.
        constexpr int kDwordsPerBlk = int(sizeof(Q81Block) / sizeof(uint32_t));
        const int valid_blks = (kby0 + TILE_Q8 <= x_stride) ? TILE_Q8 : (x_stride - kby0);
        const int total_dwords = valid_blks * kDwordsPerBlk;
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            const auto* src = reinterpret_cast<const uint32_t*>(x_q8_1 + std::size_t(j) * std::size_t(x_stride) + kby0);
            auto* dst = reinterpret_cast<uint32_t*>(&s_x[j][0]);
            for (int idx = tid; idx < total_dwords; idx += WARPS * WARP) {
                dst[idx] = src[idx];
            }
        }
    }
    mmvq_lds_barrier();
}

// Shared-row multi-projection Wave32 block: stages/quantizes each activation K-tile ONCE into
// __align__(16) LDS and streams across up to 4 sibling weight matrices sharing the same row count.
template <typename F, int NCOLS, int NW, int ROWS, bool NT, bool QUANT_F32>
__device__ __forceinline__ void native_mmvq_superfuse_shared_block(
    const SuperfusePlan& plan, const float* __restrict__ x_f32, const Q81Block* __restrict__ x_q8_1,
    int n_in, int bxi) {
    constexpr int kTileQ8 = F::BPI * F::KBY;
    __shared__ __align__(16) Q81Block s_x[NCOLS][kTileQ8];
    __shared__ __align__(16) float partial[NW - 1][NCOLS][ROWS][WARP];
    static_assert(sizeof(s_x) + sizeof(partial) <= kMmvqGfx1101MaxLdsBytes,
                  "native_mmvq_superfuse_shared_block LDS exceeds gfx1101 64 KB/CU");

    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * bxi;
    const int n_out = plan.proj[0].rows;
    const int blocks_per_row = n_in / F::DIV;
    const int x_stride = n_in / Q8K;
    const int kqs = F::kqs(tid);
    const int local_kbx = tid / F::T;
    const int local_kby = local_kbx * F::KBY;

    float acc[kMmvqSuperfuseMaxProjections][NCOLS][ROWS] = {};
    for (int kbx0 = 0; kbx0 < blocks_per_row; kbx0 += F::BPI) {
        mmvq_stage_q8_1_tile_lds<NCOLS, kTileQ8, QUANT_F32>(s_x, x_f32, x_q8_1, n_in, x_stride, kbx0 * F::KBY);
        const int kbx = kbx0 + local_kbx;
        if (kbx < blocks_per_row) {
            for (int p = 0; p < plan.active_count; ++p) {
                const auto* wp = static_cast<const typename F::Block*>(plan.proj[p].weights);
#pragma unroll
                for (int i = 0; i < ROWS; ++i) {
                    if (row0 + i < n_out) {
                        const typename F::W wv = mmvq_trait_load<F, NT>(
                            wp + std::size_t(row0 + i) * std::size_t(blocks_per_row) + kbx, kqs);
#pragma unroll
                        for (int j = 0; j < NCOLS; ++j) {
                            acc[p][j][i] += F::apply(wv, &s_x[j][local_kby], kqs);
                        }
                    }
                }
            }
        }
        mmvq_lds_barrier();
    }

    for (int p = 0; p < plan.active_count; ++p) {
        if constexpr (NW > 1) {
            if (threadIdx.y > 0) {
#pragma unroll
                for (int j = 0; j < NCOLS; ++j)
#pragma unroll
                    for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = acc[p][j][i];
            }
            mmvq_lds_barrier();
            if (threadIdx.y == 0) {
                float* __restrict__ yp = plan.proj[p].y;
#pragma unroll
                for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
                    for (int i = 0; i < ROWS; ++i) {
                        float v = acc[p][j][i];
#pragma unroll
                        for (int l = 0; l < NW - 1; ++l) v += partial[l][j][i][threadIdx.x];
                        v = warp_sum(v);
                        if (threadIdx.x == i && row0 + i < n_out) yp[std::size_t(j) * n_out + row0 + i] = v;
                    }
                }
            }
            mmvq_lds_barrier();
        }
    }
}

// Heterogeneous-row multi-projection Wave32 block (up to 4 sibling projections, e.g. GQA Q+K+V or GDN):
// stages/quantizes each activation K-tile ONCE into __align__(16) LDS and reuses across ROWS weight rows.
template <typename F, int NCOLS, int NW, int ROWS, bool NT, bool QUANT_F32>
__device__ __forceinline__ void native_mmvq_superfuse_hetero_block(
    const SuperfusePlan& plan, const float* __restrict__ x_f32, const Q81Block* __restrict__ x_q8_1,
    int n_in, int bxi) {
    constexpr int kTileQ8 = F::BPI * F::KBY;
    __shared__ __align__(16) Q81Block s_x[NCOLS][kTileQ8];
    __shared__ __align__(16) float partial[NW - 1][NCOLS][ROWS][WARP];
    static_assert(sizeof(s_x) + sizeof(partial) <= kMmvqGfx1101MaxLdsBytes,
                  "native_mmvq_superfuse_hetero_block LDS exceeds gfx1101 64 KB/CU");

    int local_block = bxi;
    const NativeMmvqProjection p = plan.select(local_block);
    const auto* w = static_cast<const typename F::Block*>(p.weights);
    float* __restrict__ y = p.y;
    const int n_out = p.rows;

    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * local_block;
    const int blocks_per_row = n_in / F::DIV;
    const int x_stride = n_in / Q8K;
    const int kqs = F::kqs(tid);
    const int local_kbx = tid / F::T;
    const int local_kby = local_kbx * F::KBY;

    float tmp[NCOLS][ROWS] = {};
    for (int kbx0 = 0; kbx0 < blocks_per_row; kbx0 += F::BPI) {
        mmvq_stage_q8_1_tile_lds<NCOLS, kTileQ8, QUANT_F32>(s_x, x_f32, x_q8_1, n_in, x_stride, kbx0 * F::KBY);
        const int kbx = kbx0 + local_kbx;
        if (kbx < blocks_per_row) {
#pragma unroll
            for (int i = 0; i < ROWS; ++i) {
                if (row0 + i < n_out) {
                    const typename F::W wv = mmvq_trait_load<F, NT>(
                        w + std::size_t(row0 + i) * std::size_t(blocks_per_row) + kbx, kqs);
#pragma unroll
                    for (int j = 0; j < NCOLS; ++j) tmp[j][i] += F::apply(wv, &s_x[j][local_kby], kqs);
                }
            }
        }
        mmvq_lds_barrier();
    }

    if constexpr (NW > 1) {
        if (threadIdx.y > 0) {
#pragma unroll
            for (int j = 0; j < NCOLS; ++j)
#pragma unroll
                for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
        }
        mmvq_lds_barrier();
        if (threadIdx.y > 0) return;
#pragma unroll
        for (int j = 0; j < NCOLS; ++j)
#pragma unroll
            for (int i = 0; i < ROWS; ++i)
#pragma unroll
                for (int l = 0; l < NW - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
    }
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

// Direct Consumer Handoff Wave32 block: computes 32 output rows (exact Q8_1 block width) of
// gate + up simultaneously from shared LDS-staged (or on-the-fly quantized) Q8_1 activations,
// then runs SwiGLU (silu(gate) * up) + optional direct block_q8_1 requantization inside Warp 0,
// eliminating intermediate gate/up FP32 buffers and the separate SwiGLU+Q8_1 launch.
template <typename F, int NCOLS, bool NT, bool QUANT_F32, MmvqSuperfuseEpilogue EPILOGUE>
__device__ __forceinline__ void native_mmvq_swiglu_q8_1_block(
    const typename F::Block* __restrict__ w_gate, const typename F::Block* __restrict__ w_up,
    const float* __restrict__ x_f32, const Q81Block* __restrict__ x_q8_1,
    float* __restrict__ swiglu_fp32_out, Q81Block* __restrict__ swiglu_q8_1_out,
    int n_in, int n_ff, int bxi) {
    constexpr int kTileQ8 = F::BPI * F::KBY;
    constexpr int kWaveBpi = WARP / F::T;
    static_assert(WARP % F::T == 0 && F::BPI == WARPS * kWaveBpi,
                  "native_mmvq_swiglu_q8_1_block requires Wave32-aligned format traits");

    __shared__ __align__(16) Q81Block s_x[NCOLS][kTileQ8];
    __shared__ __align__(16) float s_gate[NCOLS][Q8K];
    __shared__ __align__(16) float s_up[NCOLS][Q8K];
    static_assert(sizeof(s_x) + sizeof(s_gate) + sizeof(s_up) <= kMmvqGfx1101MaxLdsBytes,
                  "native_mmvq_swiglu_q8_1_block LDS exceeds gfx1101 64 KB/CU");

    const int lane = int(threadIdx.x);
    const int wid = int(threadIdx.y);
    const int tid = WARP * wid + lane;
    const int row_base = bxi * Q8K;
    const int blocks_per_row = n_in / F::DIV;
    const int x_stride = n_in / Q8K;
    const int kqs = F::kqs(lane);
    const int lane_kbx = lane / F::T;

    for (int idx = tid; idx < NCOLS * Q8K; idx += WARPS * WARP) {
        s_gate[idx / Q8K][idx % Q8K] = 0.0f;
        s_up[idx / Q8K][idx % Q8K] = 0.0f;
    }
    mmvq_lds_barrier();

    for (int kbx0 = 0; kbx0 < blocks_per_row; kbx0 += F::BPI) {
        mmvq_stage_q8_1_tile_lds<NCOLS, kTileQ8, QUANT_F32>(s_x, x_f32, x_q8_1, n_in, x_stride, kbx0 * F::KBY);
        // Each of the 4 Wave32s owns 8 of the 32 output rows; zero cross-warp partial buffer needed.
        for (int rr = 0; rr < Q8K / WARPS; ++rr) {
            const int r = wid + rr * WARPS;
            const int row = row_base + r;
            if (row >= n_ff) continue;
            const typename F::Block* wg_row = w_gate + std::size_t(row) * std::size_t(blocks_per_row);
            const typename F::Block* wu_row = w_up + std::size_t(row) * std::size_t(blocks_per_row);
            float g_acc[NCOLS] = {};
            float u_acc[NCOLS] = {};
#pragma unroll
            for (int step = 0; step < WARPS; ++step) {
                const int local_kbx = step * kWaveBpi + lane_kbx;
                const int kbx = kbx0 + local_kbx;
                if (kbx < blocks_per_row) {
                    const int local_kby = local_kbx * F::KBY;
                    const typename F::W wg = mmvq_trait_load<F, NT>(wg_row + kbx, kqs);
                    const typename F::W wu = mmvq_trait_load<F, NT>(wu_row + kbx, kqs);
#pragma unroll
                    for (int j = 0; j < NCOLS; ++j) {
                        const Q81Block* x_ptr = &s_x[j][local_kby];
                        g_acc[j] += F::apply(wg, x_ptr, kqs);
                        u_acc[j] += F::apply(wu, x_ptr, kqs);
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
                const float g_sum = warp_sum(g_acc[j]);
                const float u_sum = warp_sum(u_acc[j]);
                if (lane == 0) {
                    s_gate[j][r] += g_sum;
                    s_up[j][r] += u_sum;
                }
            }
        }
        mmvq_lds_barrier();
    }

    // Direct Consumer Handoff Epilogue in Warp 0 (32 lanes == 1 Q8_1 block of 32 output rows).
    if (wid == 0) {
        const int row = row_base + lane;
        const bool valid = row < n_ff;
        const int out_q8_stride = n_ff / Q8K;
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            const float g = valid ? s_gate[j][lane] : 0.0f;
            const float u = valid ? s_up[j][lane] : 0.0f;
            const float act = valid ? __fmul_rn(__fdividef(g, __fadd_rn(1.0f, __expf(-g))), u) : 0.0f;
            if constexpr (EPILOGUE == MmvqSuperfuseEpilogue::kSwiGluFp32) {
                if (valid && swiglu_fp32_out) {
                    swiglu_fp32_out[std::size_t(j) * std::size_t(n_ff) + std::size_t(row)] = act;
                }
            } else if constexpr (EPILOGUE == MmvqSuperfuseEpilogue::kSwiGluQ8_1) {
                if (valid && swiglu_fp32_out) {
                    swiglu_fp32_out[std::size_t(j) * std::size_t(n_ff) + std::size_t(row)] = act;
                }
                const float amax = warp_max(fabsf(act));
                const float sum = warp_sum(act);
                const float d = q8_1_finite(amax / 127.0f);
                const int8_t q = q8_1_quant(act, d, amax);
                if (swiglu_q8_1_out && bxi < out_q8_stride) {
                    const std::size_t blk_idx = std::size_t(j) * std::size_t(out_q8_stride) + std::size_t(bxi);
                    swiglu_q8_1_out[blk_idx].qs[lane] = q;
                    if (lane == 0) swiglu_q8_1_out[blk_idx].ds = q8_1_ds(d, sum);
                }
            }
        }
    }
}

} // namespace
