// Modular fragment of src/prefill/moe_fused_iq.cu: RX 7800 XT (gfx1101) HIP FP16 WMMA native_h11p_kernel.
// STRATA_PF_F16=2 (gfx1101, 60 CUs / 30 WGPs, Wave32, 64 KiB LDS/CU, 128 KiB LDS/WGP):
// 128-token pair FP16 WMMA kernel (native_h11p_kernel, MIT, ported from Strata-rdna3).
// Decodes each 64-value K stage once for 128 routed tokens (halving VALU decode/FLOP), stages B[128][72] in LDS, skips empty
// 16-token columns (STRATA_NH_COLSKIP), uses FP16 IQ codebooks + 128-byte nibble sign-bit masks (STRATA_NH_HGRID -> 3 blocks/WGP),
// and writes FP16 H directly from accumulators plus FP16 down rows when D16=true (moe_combine16).
#ifndef STRATA_NH_COLSKIP
#define STRATA_NH_COLSKIP 1
#endif
#ifndef STRATA_NH_Q2FAST
#define STRATA_NH_Q2FAST 1
#endif
#ifndef STRATA_NH_HGRID
#define STRATA_NH_HGRID 1
#endif
#ifndef STRATA_NH_WPE
#define STRATA_NH_WPE 1
#endif
#include "moe_fused_iq_h11p_wave2.hpp"
#include "h11p_boverlap_qsa_scan_w3_gfx1101.hpp"
#if defined(__HIP_PLATFORM_AMD__) && defined(__gfx1101__)
#include "swift_w7_prefill_callsite_bridge_gfx1101.hpp"
#endif
// The HIP host pass has no __gfx*__ target macros. Check every device pass.
#if defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__
static_assert(STRATA_NAT_W11 != 0, "RX 7800 XT (gfx1101) requires STRATA_NAT_W11=1");
#if defined(__HIP_PLATFORM_AMD__) && defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "moe_fused_iq_hip_h11p.cuh requires RDNA3 Wave32");
#endif
#endif
static_assert(NW_THREADS % 32 == 0, "gfx1101 Wave32 requires NW_THREADS multiple of 32");

typedef _Float16 nh_h16 __attribute__((ext_vector_type(16)));
typedef _Float16 nh_h2 __attribute__((ext_vector_type(2)));
typedef float nh_f8 __attribute__((ext_vector_type(8)));
constexpr int HLD = 72;   // 64 halves + 8 pad for bank-conflict-free 32B loads

__device__ __forceinline__ nh_f8 nh_wmma(nh_h16 a, nh_h16 b, nh_f8 c) {
#if defined(__HIP_PLATFORM_AMD__) && defined(__gfx1101__) && defined(__HIP_DEVICE_COMPILE__)
    return strata::prefill::w7_bridge::w7_native_h11p_wmma_step(a, b, c);
#elif STRATA_F16_DEVICE
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
    (void) a; (void) b;
    __builtin_trap();
    return c;
#endif
}
__device__ __forceinline__ float nh_clamp_f16(float v) {
    return isnan(v) ? v : fminf(fmaxf(v, -65504.0f), 65504.0f);
}
__device__ __forceinline__ uint32_t nh_pack(float a, float b) {
    const nh_h2 v = {(_Float16) a, (_Float16) b};
    return __builtin_bit_cast(uint32_t, v);
}
__device__ __forceinline__ nh_h16 nh_ld(const _Float16* p) {
    const uint4* q = reinterpret_cast<const uint4*>(p);
    const uint4 a = q[0], b = q[1];
    struct { uint4 x, y; } t{a, b};
    return __builtin_bit_cast(nh_h16, t);
}

// MALL-preserving cached loads for IQ3_XXS / IQ3_S expert weight payloads (qs + signs) on gfx1101.
// Preserves 2-byte GGUF block alignment safety (BS = 98 / 110) with zero UB while keeping
// expert weights eligible for GL1/GL2/MALL (64 MiB) reuse across routed prefill tiles.
__device__ __forceinline__ uint32_t nh_cached_ld32(const uint8_t* p) {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    if (((uintptr_t) p & 3u) == 0u) {
        uint32_t v;
        __builtin_memcpy(&v, p, 4);
        return v;
    }
    uint16_t lo = 0, hi = 0;
    __builtin_memcpy(&lo, p, 2);
    __builtin_memcpy(&hi, p + 2, 2);
    return (uint32_t) lo | ((uint32_t) hi << 16);
#else
    return ld32(p);
#endif
}
__device__ __forceinline__ uint2 nh_cached_ld64(const uint8_t* p) {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    const uintptr_t a = (uintptr_t) p;
    if ((a & 7u) == 0u) {
        uint64_t v;
        __builtin_memcpy(&v, p, 8);
        return make_uint2((uint32_t) v, (uint32_t) (v >> 32));
    }
    if ((a & 3u) == 0u) {
        uint32_t v0, v1;
        __builtin_memcpy(&v0, p, 4);
        __builtin_memcpy(&v1, p + 4, 4);
        return make_uint2(v0, v1);
    }
    // 2-byte aligned (a % 4 == 2): p + 2 is 4-byte aligned -> 3 aligned cached loads instead of 4.
    uint16_t h0 = 0, h3 = 0;
    uint32_t mid = 0;
    __builtin_memcpy(&h0, p, 2);
    __builtin_memcpy(&mid, p + 2, 4);
    __builtin_memcpy(&h3, p + 6, 2);
    return make_uint2((uint32_t) h0 | (mid << 16), (mid >> 16) | ((uint32_t) h3 << 16));
#else
    return ld64(p);
#endif
}
template <int T, bool WIDE_IQ3, bool IQ3SCALE, int NW>
__device__ __forceinline__ void nh_load_unit(const uint8_t* bp, int ib, uint32_t (&w)[NW]) {
    if constexpr (WIDE_IQ3) {
        static_assert(T == T_IQ3_XXS || T == T_IQ3_S);
        if constexpr (IQ3SCALE)
            h11p_iq3_wide_unit_d<T == T_IQ3_S>(bp, ib, h11p_iq3_d_at(bp, ib >> 1, w[3]), w);
        else
            h11p_iq3_wide_unit<T == T_IQ3_S>(bp, ib, w);
    } else if constexpr (T == T_IQ3_XXS) {
        // Load qs (64B) + signs (32B) via MALL-preserving cached loads; keep block scale d cached in L1/L2/MALL.
        const uint2 q01 = nh_cached_ld64(bp + 2 + 8 * ib);
        w[0] = q01.x;
        w[1] = q01.y;
        w[2] = nh_cached_ld32(bp + 66 + 4 * ib);
        w[3] = ld16(bp);
    } else if constexpr (T == T_IQ3_S) {
        // Load qs (64B) + signs (32B) via MALL-preserving cached loads; keep d, qh, and scales cached in L1/L2/MALL.
        const uint2 q01 = nh_cached_ld64(bp + 2 + 8 * ib);
        w[0] = q01.x;
        w[1] = q01.y;
        w[2] = nh_cached_ld32(bp + 74 + 4 * ib);
        w[3] = ld16(bp) | ((uint32_t) bp[66 + ib] << 16) |
               ((uint32_t) ((bp[106 + ib / 2] >> (4 * (ib & 1))) & 15) << 24);
    } else {
        load_unit<T>(bp, ib, w);
    }
}

template <int T>
__device__ __forceinline__ void nh_put_fast(const uint32_t (&w)[raw_words(T)], const uint8_t* grid,
                                            uint32_t (&hw)[16]) {
    const nh_h2 z2 = {(_Float16) 0.0f, (_Float16) 0.0f};
    if constexpr (T == T_Q2_0) {
        const _Float16 d = (_Float16) half_at(w[2]);
        const nh_h2 s2 = {d, d};
        const nh_h2 k256 = {(_Float16) 0.00390625f, (_Float16) 0.00390625f}, m5 = {(_Float16) -5.0f, (_Float16) -5.0f};
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint32_t x = w[h];
            const uint32_t A = (x & 0x03030303u) | 0x64646464u, B = ((x >> 2) & 0x03030303u) | 0x64646464u;
            const uint32_t C = ((x >> 4) & 0x03030303u) | 0x64646464u, D = ((x >> 6) & 0x03030303u) | 0x64646464u;
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const uint32_t sel = 0x0Cu | ((uint32_t) b << 8) | (0x0Cu << 16) | ((uint32_t) (4 + b) << 24);
                const nh_h2 p0 = __builtin_bit_cast(nh_h2, __builtin_amdgcn_perm(B, A, sel));
                const nh_h2 p1 = __builtin_bit_cast(nh_h2, __builtin_amdgcn_perm(D, C, sel));
                const nh_h2 q0 = p0 * k256 + m5, q1 = p1 * k256 + m5;
                hw[8 * h + 2 * b] = __builtin_bit_cast(uint32_t, q0 * s2 + z2);
                hw[8 * h + 2 * b + 1] = __builtin_bit_cast(uint32_t, q1 * s2 + z2);
            }
        }
    } else {
        float s0, s1;
        uint32_t gi[8], si[4];
        if constexpr (T == T_IQ2_XXS) {
#pragma unroll
            for (int l = 0; l < 4; ++l) { gi[l] = (w[0] >> (8 * l)) & 255; si[l] = (w[1] >> (7 * l)) & 127; }
            s0 = s1 = half_at(w[2]) * (float) ((w[1] >> 27) | 1) * 0.125f;
        } else if constexpr (T == T_IQ2_XS) {
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t c = (w[l >> 1] >> (16 * (l & 1))) & 0xFFFF;
                gi[l] = c & 511; si[l] = (c >> 9) & 127;
            }
            const float d = half_at(w[2]);
            const uint32_t sc = w[2] >> 16;
            s0 = d * (float) (2 * (sc & 15) + 1) * 0.125f;
            s1 = d * (float) (2 * ((sc >> 4) & 15) + 1) * 0.125f;
        } else if constexpr (T == T_IQ2_S) {
            const uint32_t qh = (w[2] >> 16) & 255;
#pragma unroll
            for (int l = 0; l < 4; ++l) { gi[l] = ((w[0] >> (8 * l)) & 255) | ((qh << (8 - 2 * l)) & 0x300); }
            const float d = half_at(w[2]);
            const uint32_t sc = w[2] >> 24;
            s0 = d * (float) (2 * (sc & 15) + 1) * 0.125f;
            s1 = d * (float) (2 * (sc >> 4) + 1) * 0.125f;
        } else if constexpr (T == T_IQ3_XXS) {
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                gi[2 * l] = (w[l >> 1] >> (16 * (l & 1))) & 255; gi[2 * l + 1] = (w[l >> 1] >> (16 * (l & 1) + 8)) & 255;
                si[l] = (w[2] >> (7 * l)) & 127;
            }
            s0 = s1 = half_at(w[3]) * fmaf((float) (w[2] >> 28), 0.5f, 0.25f);
        } else {   // IQ3_S
            const uint32_t qh = (w[3] >> 16) & 255;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                gi[2 * l] = ((w[l >> 1] >> (16 * (l & 1))) & 255) | ((qh << (8 - 2 * l)) & 256);
                gi[2 * l + 1] = ((w[l >> 1] >> (16 * (l & 1) + 8)) & 255) | ((qh << (7 - 2 * l)) & 256);
            }
            s0 = s1 = half_at(w[3]) * fmaf((float) (w[3] >> 24), 2.0f, 1.0f);
        }
        const nh_h2 sa = {(_Float16) s0, (_Float16) s0}, sb = {(_Float16) s1, (_Float16) s1};
        // R28+R29: Register sign-bit injection for all 5 IQ formats (zero ssign LDS reads under HG).
        constexpr bool kSign32 = (T == T_IQ3_S || T == T_IQ2_S);
        const uint32_t sw = (T == T_IQ3_S) ? w[2] : (T == T_IQ2_S ? w[1] : 0u);
        const uint32_t p_lo = kSign32 ? ((sw & 0x00005555u) | ((sw & 0x0000AAAAu) << 15)) : 0u;
        const uint32_t p_hi = kSign32 ? (((sw & 0x55550000u) >> 15) | (sw & 0xAAAA0000u)) : 0u;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            uint32_t g[4];
            if constexpr (T == T_IQ3_XXS || T == T_IQ3_S) {
                const uint2 a = ((const uint2*) grid)[gi[2 * l]], b = ((const uint2*) grid)[gi[2 * l + 1]];
                g[0] = a.x; g[1] = a.y; g[2] = b.x; g[3] = b.y;
            } else {
                const uint4 a = ((const uint4*) grid)[gi[l]];
                g[0] = a.x; g[1] = a.y; g[2] = a.z; g[3] = a.w;
            }
            const nh_h2 sc = (per16(T) && l >= 2) ? sb : sa;
            uint32_t ps;
            int sh0;
            if constexpr (kSign32) {
                ps = (l < 2) ? p_lo : p_hi;
                sh0 = (l < 2) ? (15 - 8 * l) : (14 - 8 * (l - 2));
            } else {
                // Bit-exact VALU-saving sign pack: s is 7-bit (bits 0..6); disjoint ranges [9..15], [24..30], [31]
                // eliminate &1, <<7, &0x55, &0xAA, and the final k=3 shift (sh0-6 == 0).
                const uint32_t s = si[l];
                ps = (s << 9) | (s << 24) | (__popc(s) << 31);
                sh0 = 6;
            }
            hw[4 * l + 0] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(nh_h2, g[0] | ((ps << sh0)       & 0x80008000u)) * sc + z2);
            hw[4 * l + 1] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(nh_h2, g[1] | ((ps << (sh0 - 2)) & 0x80008000u)) * sc + z2);
            hw[4 * l + 2] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(nh_h2, g[2] | ((ps << (sh0 - 4)) & 0x80008000u)) * sc + z2);
            hw[4 * l + 3] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(nh_h2, g[3] | ((ps << (sh0 - 6)) & 0x80008000u)) * sc + z2);
        }
    }
}

__host__ __device__ constexpr int nh_wpe(int t, bool gu) {
    if (!STRATA_NH_WPE) return 1;
    if (!gu && t == T_Q2_0) return 6;
    if (t == T_IQ3_S || t == T_IQ3_XXS) return 4;
    return 1;
}

template <int WT, bool GU, bool D16 = false, bool BSHORT = false, bool WIDE_IQ3 = false, bool PAIR_PREFIX = false, bool FOLD = false, bool TAILZERO = false, bool IQ3SCALE = false, bool W2_DB = false>
__global__ void __launch_bounds__(NW_THREADS) __attribute__((amdgpu_waves_per_eu(nh_wpe(WT, GU))))
native_h11p_kernel(const Batch b, const NativeGeom geo, const Tables tb, const _Float16* __restrict__ act,
                   const int32_t* __restrict__ src, _Float16* __restrict__ out, float* __restrict__ dm) {
#if STRATA_F16_DEVICE
    constexpr int KD = GU ? GU_ROWS_K : D_ROWS_K;
    constexpr int NS = KD / 64;
    constexpr int NFB = (GU ? GU_ROWS_N : D_ROWS_N) / NW_ROWS;
    static_assert(NS > 0 && KD % 64 == 0, "native_h11p_kernel: KD must be a positive multiple of 64");
    static_assert(NFB > 0, "native_h11p_kernel: NFB must be positive");
    constexpr int BS = block_bytes(WT);
    constexpr bool K16 = per16(WT);
    constexpr int GB = grid_bytes(WT) > 0 ? grid_bytes(WT) : 16;
    constexpr int TP = 2 * kTileRows;
    constexpr int NTH = NW_THREADS;
    __shared__ __align__(32) _Float16 smem[(NW_ROWS + TP) * HLD];
    _Float16(*wt)[HLD] = reinterpret_cast<_Float16(*)[HLD]>(smem);
    _Float16(*bt)[HLD] = reinterpret_cast<_Float16(*)[HLD]>(smem + NW_ROWS * HLD);
    constexpr bool HG = STRATA_NH_HGRID && grid_bytes(WT) > 0;
    __shared__ __align__(16) uint8_t sgrid[HG ? 2 * GB : GB];
    constexpr int SGN = (!HG && (WT == T_IQ2_XXS || WT == T_IQ2_XS || WT == T_IQ2_S || WT == T_IQ3_XXS || WT == T_IQ3_S))
                            ? sign_entries(WT) : 1;
    __shared__ __align__(16) uint4 ssign[SGN];
    __shared__ __align__(16) int spp[kMaxBatch + 1];
    static_assert(sizeof(smem) + sizeof(sgrid) + sizeof(ssign) + sizeof(spp) <= 65536u,
                  "native_h11p_kernel LDS exceeds gfx1101 64 KiB/CU budget");
    const int ne = b.e1 - b.e0;
    if (ne <= 0 || ne > kMaxBatch) return;
    if (!act || !b.blob || !tb.ts || !tb.tiles || !tb.off || (PAIR_PREFIX && !tb.cnt) || (GU ? (!src || !out) : !dm)) return;
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int wm = wave & 3, wn = wave >> 2, l16 = lane & 15, hi = lane >> 4;
    if constexpr (grid_bytes(WT) > 0) {
        const uint32_t* gs = (const uint32_t*) grid_src<WT>();
        if constexpr (HG) {
            for (int i = tid; i < grid_bytes(WT) / 4; i += NTH) {
                const uint32_t g = gs[i];
                const nh_h2 lo = {(_Float16) (float) (g & 255), (_Float16) (float) ((g >> 8) & 255)};
                const nh_h2 hi2 = {(_Float16) (float) ((g >> 16) & 255), (_Float16) (float) (g >> 24)};
                ((uint2*) sgrid)[i] = make_uint2(__builtin_bit_cast(uint32_t, lo), __builtin_bit_cast(uint32_t, hi2));
            }
        } else {
            for (int i = tid; i < grid_bytes(WT) / 4; i += NTH) ((uint32_t*) sgrid)[i] = gs[i];
        }
    }
    if constexpr (SGN > 1) {
        for (int i = tid; i < SGN; i += NTH) ssign[i] = sign_entry(i, SGN == 128);
    }
    if constexpr (PAIR_PREFIX) {
        if (tid == 0) spp[0] = 0;
        if (tid < ne) spp[tid + 1] = h11p_local_pair_prefix(tb.cnt, b.e0, b.e0 + tid);
    } else {
        if (tid < ne) spp[tid + 1] = (tb.ts[b.e0 + tid + 1] - tb.ts[b.e0 + tid] + 1) >> 1;
        STRATA_HIP_LDS_BARRIER();
        if (tid == 0) {
            spp[0] = 0;
            for (int i = 1; i <= ne; ++i) spp[i] += spp[i - 1];
        }
    }
    uint32_t kv[4] = {0, 0, 0, 0};
    if constexpr (WT == T_IQ4_XS || WT == T_IQ4_NL) {
#pragma unroll
        for (int k = 0; k < 16; ++k) kv[k >> 2] |= (uint32_t) (uint8_t) kvalues_iq4nl[k] << (8 * (k & 3));
    }
    if constexpr (WT == T_NVFP4) {
#pragma unroll
        for (int k = 0; k < 16; ++k) kv[k >> 2] |= (uint32_t) (uint8_t) kvalues_fp4[k] << (8 * (k & 3));
    }
    STRATA_HIP_LDS_BARRIER();
    const int ur = tid >> 1, uj = tid & 1;
    const int nwork = spp[ne] * NFB;
    if (nwork <= (int) blockIdx.x) return;
    constexpr bool GU256 = (WT != T_Q2_0 && WT != T_Q8_0 && WT != T_NVFP4 && WT != T_IQ4_NL && WT != T_Q5_0 && WT != T_Q5_1);
    for (int w = blockIdx.x; w < nwork; w += gridDim.x) {
        const int p = w / NFB, fb = w % NFB;
        int lo = 0, hi2 = ne - 1;
        while (lo < hi2) {
            const int mid = (lo + hi2 + 1) >> 1;
            if (spp[mid] <= p) lo = mid; else hi2 = mid - 1;
        }
        const int t = tb.ts[b.e0 + lo] + 2 * (p - spp[lo]);
        const int2 tl = tb.tiles[t];
        const int e = tl.x, row0 = tl.y, nrows = min(TP, tb.off[e + 1] - row0);
        if (nrows <= 0) continue;
        if (e < b.e0 || e >= b.e1) continue;
        const uint8_t* blob = b.blob[e - b.e0];
        if (!blob) continue;
        float t_gate = 1.0f, t_up = 1.0f, t_down = 1.0f;
        if constexpr (WT == T_NVFP4) {
            const uint8_t* tlp = blob + geo.down_off + geo.d_row * (size_t) D_ROWS_N;
            if constexpr (GU) { t_gate = __uint_as_float(ld32(tlp)); t_up = __uint_as_float(ld32(tlp + 4)); }
            else t_down = __uint_as_float(ld32(tlp + 8));
        }
        const int rbase = fb * NW_ROWS;
        const uint8_t* wrow = GU ? blob + ((ur & 1) ? geo.up_off : 0) + (size_t) (fb * (NW_ROWS / 2) + (ur >> 1)) * geo.gu_row
                                 : blob + geo.down_off + (size_t) (rbase + ur) * geo.d_row;
        auto unit = [&](int s) -> const uint8_t* {
            if (GU256) return wrow + (size_t) (s >> 2) * (size_t) BS;
            return (WT == T_IQ4_NL || WT == T_Q5_0 || WT == T_Q5_1 || WT == T_Q8_0)
                       ? wrow + (size_t) (2 * s + uj) * (size_t) BS
                       : wrow + (size_t) s * (size_t) BS;
        };
        auto sub = [&](int s) { return GU256 ? 2 * (s & 3) + uj : uj; };
        auto put = [&](const uint32_t (&raw)[raw_words(WT)]) {
            if constexpr (HG || (STRATA_NH_Q2FAST && WT == T_Q2_0)) {
                uint32_t hw[16];
                nh_put_fast<WT>(raw, sgrid, hw);
                uint4* d = reinterpret_cast<uint4*>(&wt[ur][32 * uj]);
#pragma unroll
                for (int k = 0; k < 4; ++k) d[k] = make_uint4(hw[4 * k], hw[4 * k + 1], hw[4 * k + 2], hw[4 * k + 3]);
                return;
            }
            uint32_t q[8];
            float s0, s1;
            convert<WT>(raw, sgrid, kv, q, s0, s1, ssign);
            const nh_h2 sa = {(_Float16) s0, (_Float16) s0};
            const nh_h2 sb = {(_Float16) (K16 ? s1 : s0), (_Float16) (K16 ? s1 : s0)};
            const _Float16 mh = (_Float16) (has_min(WT) ? s1 : 0.0f);
            const nh_h2 mn2 = {mh, mh};
            const nh_h2 off = {(_Float16) -1152.0f, (_Float16) -1152.0f};
            uint32_t hw[16];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const uint32_t u = q[k] ^ 0x80808080u;
                const uint32_t lo_p = __builtin_amdgcn_perm(0x64646464u, u, 0x07010700u);
                const uint32_t hi_p = __builtin_amdgcn_perm(0x64646464u, u, 0x07030702u);
                const nh_h2 sc = (K16 && k >= 4) ? sb : sa;
                const nh_h2 a0 = __builtin_bit_cast(nh_h2, lo_p) + off, a1 = __builtin_bit_cast(nh_h2, hi_p) + off;
                hw[2 * k] = __builtin_bit_cast(uint32_t, a0 * sc + mn2);
                hw[2 * k + 1] = __builtin_bit_cast(uint32_t, a1 * sc + mn2);
            }
            uint4* d = reinterpret_cast<uint4*>(&wt[ur][32 * uj]);
#pragma unroll
            for (int k = 0; k < 4; ++k) d[k] = make_uint4(hw[4 * k], hw[4 * k + 1], hw[4 * k + 2], hw[4 * k + 3]);
        };
        if (w != (int) blockIdx.x) STRATA_HIP_LDS_BARRIER();
        const bool b_on = (wave << 4) < nrows;
        static_assert(!TAILZERO || (BSHORT && !FOLD));
        const bool b_live = h11p_b_live(ur, nrows);
        const int r_act = row0 + min(ur, nrows - 1);
        const int sr = (GU && b_on && (!TAILZERO || b_live)) ? src[r_act] : r_act;
        // Clipped routed-row indices are not activation-row indices:
        // no pointer into the original GU activation may be formed for a zero pad.
        const uint4* bsrc = TAILZERO && !b_live ? nullptr :
            reinterpret_cast<const uint4*>(act + (size_t) sr * KD + 32 * uj);
        auto h11p_copy_b_stage = [b_live](uint4* dst, const uint4* input, int stage) {
            if constexpr (TAILZERO) h11p_copy_b_live(dst, input, stage, b_live);
            else ::strata::prefill::h11p_copy_b_stage(dst, input, stage);
        };
        uint32_t raw[raw_words(WT)] = {};
        uint32_t raw_db[W2_DB ? 2 : 1][raw_words(WT)] = {};
        static_assert(!IQ3SCALE || (BSHORT && WIDE_IQ3 && (WT == T_IQ3_S || WT == T_IQ3_XXS)));
        static_assert(!W2_DB || (!BSHORT && !FOLD && !TAILZERO && !IQ3SCALE &&
                                 (WT == T_IQ2_XXS || WT == T_IQ2_XS || WT == T_IQ2_S ||
                                  WT == T_IQ3_XXS || WT == T_IQ3_S)),
                      "native_h11p_kernel: W2_DB requires BSHORT=false, standard non-folded IQ2/IQ3 path");
        uint4* bdst = reinterpret_cast<uint4*>(&bt[ur][32 * uj]);
        uint4 b0{}, b1{}, b2{}, b3{};
        if constexpr (W2_DB) {
            nh_load_unit<WT, WIDE_IQ3, IQ3SCALE>(unit(0), sub(0), raw_db[0]);
            if (b_on) { b0 = bsrc[0]; b1 = bsrc[1]; b2 = bsrc[2]; b3 = bsrc[3]; }
            if (NS > 1) nh_load_unit<WT, WIDE_IQ3, IQ3SCALE>(unit(1), sub(1), raw_db[1]);
            put(raw_db[0]);
            if (b_on) { bdst[0] = b0; bdst[1] = b1; bdst[2] = b2; bdst[3] = b3; }
            if (NS > 1 && b_on) { b0 = bsrc[8]; b1 = bsrc[9]; b2 = bsrc[10]; b3 = bsrc[11]; }
        } else {
            nh_load_unit<WT, WIDE_IQ3, IQ3SCALE>(unit(0), sub(0), raw);
            if constexpr (BSHORT) {
                // Put the same B vectors directly into LDS for the upcoming
                // stage. Keeping four uint4s across the WMMA body can turn
                // the legacy prefetch into compiler private scratch accesses.
                put(raw);
                if (b_on) h11p_copy_b_stage(bdst, bsrc, 0);
                if (NS > 1) nh_load_unit<WT, WIDE_IQ3, IQ3SCALE>(unit(1), sub(1), raw);
            } else {
                if (b_on) { b0 = bsrc[0]; b1 = bsrc[1]; b2 = bsrc[2]; b3 = bsrc[3]; }
                put(raw);
                if (b_on) { bdst[0] = b0; bdst[1] = b1; bdst[2] = b2; bdst[3] = b3; }
                if (NS > 1) {
                    nh_load_unit<WT, WIDE_IQ3, IQ3SCALE>(unit(1), sub(1), raw);
                    if (b_on) { b0 = bsrc[8]; b1 = bsrc[9]; b2 = bsrc[10]; b3 = bsrc[11]; }
                }
            }
        }
        const bool on = 64 * wn < nrows;
        nh_f8 acc[2][4];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) acc[mt][nt] = nh_f8{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 1
        for (int s = 0; s < NS; ++s) {
            STRATA_HIP_LDS_BARRIER();
            if (on) {
#if STRATA_NH_COLSKIP
                const int ncol = min(4, (nrows - 64 * wn + 15) >> 4);
                if (ncol == 4) {
#endif
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const nh_h16 A0 = nh_ld(&wt[32 * wm + l16][16 * q]);
                    const nh_h16 A1 = nh_ld(&wt[32 * wm + 16 + l16][16 * q]);
                    nh_h16 B_cur = nh_ld(&bt[64 * wn + l16][16 * q]);
                    nh_h16 B_nxt = nh_ld(&bt[64 * wn + 16 + l16][16 * q]);
                    __builtin_amdgcn_sched_barrier(0);
                    acc[0][0] = nh_wmma(A0, B_cur, acc[0][0]);
                    acc[1][0] = nh_wmma(A1, B_cur, acc[1][0]);
                    B_cur = nh_ld(&bt[64 * wn + 32 + l16][16 * q]);
                    __builtin_amdgcn_sched_barrier(0);
                    acc[0][1] = nh_wmma(A0, B_nxt, acc[0][1]);
                    acc[1][1] = nh_wmma(A1, B_nxt, acc[1][1]);
                    B_nxt = nh_ld(&bt[64 * wn + 48 + l16][16 * q]);
                    __builtin_amdgcn_sched_barrier(0);
                    acc[0][2] = nh_wmma(A0, B_cur, acc[0][2]);
                    acc[1][2] = nh_wmma(A1, B_cur, acc[1][2]);
                    __builtin_amdgcn_sched_barrier(0);
                    acc[0][3] = nh_wmma(A0, B_nxt, acc[0][3]);
                    acc[1][3] = nh_wmma(A1, B_nxt, acc[1][3]);
                    __builtin_amdgcn_sched_barrier(0);
                }
#if STRATA_NH_COLSKIP
                } else {
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const nh_h16 A0 = nh_ld(&wt[32 * wm + l16][16 * q]);
                        const nh_h16 A1 = nh_ld(&wt[32 * wm + 16 + l16][16 * q]);
                        nh_h16 B_cur = nh_ld(&bt[64 * wn + l16][16 * q]);
                        nh_h16 B_nxt = (ncol >= 2) ? nh_ld(&bt[64 * wn + 16 + l16][16 * q]) : B_cur;
                        __builtin_amdgcn_sched_barrier(0);
                        acc[0][0] = nh_wmma(A0, B_cur, acc[0][0]);
                        acc[1][0] = nh_wmma(A1, B_cur, acc[1][0]);
                        if (ncol >= 2) {
                            if (ncol >= 3) B_cur = nh_ld(&bt[64 * wn + 32 + l16][16 * q]);
                            __builtin_amdgcn_sched_barrier(0);
                            acc[0][1] = nh_wmma(A0, B_nxt, acc[0][1]);
                            acc[1][1] = nh_wmma(A1, B_nxt, acc[1][1]);
                            if (ncol >= 3) {
                                __builtin_amdgcn_sched_barrier(0);
                                acc[0][2] = nh_wmma(A0, B_cur, acc[0][2]);
                                acc[1][2] = nh_wmma(A1, B_cur, acc[1][2]);
                            }
                        }
                        __builtin_amdgcn_sched_barrier(0);
                    }
                }
#endif
            }
            if (s + 1 < NS) {
                STRATA_HIP_LDS_BARRIER();
                if constexpr (W2_DB) {
                    if (s + 2 < NS) nh_load_unit<WT, WIDE_IQ3, IQ3SCALE>(unit(s + 2), sub(s + 2), raw_db[s & 1]);
                    put(raw_db[(s + 1) & 1]);
                    if (b_on) { bdst[0] = b0; bdst[1] = b1; bdst[2] = b2; bdst[3] = b3; }
                    if (s + 2 < NS && b_on) {
                        b0 = bsrc[8 * (s + 2)]; b1 = bsrc[8 * (s + 2) + 1]; b2 = bsrc[8 * (s + 2) + 2]; b3 = bsrc[8 * (s + 2) + 3];
                    }
                } else if constexpr (BSHORT) {
                    if (b_on) h11p_copy_b_stage(bdst, bsrc, s + 1);
                    put(raw);
                    if (s + 2 < NS) nh_load_unit<WT, WIDE_IQ3, IQ3SCALE>(unit(s + 2), sub(s + 2), raw);
                } else {
                    put(raw);
                    if (b_on) { bdst[0] = b0; bdst[1] = b1; bdst[2] = b2; bdst[3] = b3; }
                    if (s + 2 < NS) {
                        nh_load_unit<WT, WIDE_IQ3, IQ3SCALE>(unit(s + 2), sub(s + 2), raw);
                        if (b_on) { b0 = bsrc[8 * (s + 2)]; b1 = bsrc[8 * (s + 2) + 1]; b2 = bsrc[8 * (s + 2) + 2]; b3 = bsrc[8 * (s + 2) + 3]; }
                    }
                }
            }
        }
        if constexpr (FOLD) {
            static_assert(!D16 && BSHORT && (WT == T_IQ3_XXS || WT == T_IQ3_S));
            // Each lane owns eight adjacent gate/up pairs, or 16
            // contiguous down channels. Exchange on the entire wave,
            // even when only some output rows are live.
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                if (64 * wn + 16 * nt >= nrows) break;
                const int r = 64 * wn + 16 * nt + l16;
                float v[GU ? 8 : 16];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const auto p = h11p_fold_pair(acc[0][nt][i], acc[1][nt][i], hi, [](float x) {
                        return __int_as_float(__builtin_amdgcn_permlanex16(
                            __float_as_int(x), __float_as_int(x), 0x76543210u, 0xfedcba98u, false, false));
                    });
                    if constexpr (GU) { const float hv = ((p.even < -88.0f) ? 0.0f : (p.even / (1.0f + __expf(-p.even)))) * p.odd; v[i] = isfinite(hv) ? hv : 0.0f; }
                    else { v[2*i] = p.even; v[2*i+1] = p.odd; }
                }
                if (r < nrows) {
                    if constexpr (GU) {
                        uint32_t hw[4];
#pragma unroll
                        for (int j = 0; j < 4; ++j)
                            hw[j] = nh_pack(nh_clamp_f16(v[2*j]), nh_clamp_f16(v[2*j+1]));
                        *reinterpret_cast<uint4*>(out + (size_t)(row0 + r) * kMoeFF + fb * 64 + 16 * wm + 8 * hi) =
                            make_uint4(hw[0], hw[1], hw[2], hw[3]);
                    } else {
                        auto* dst = reinterpret_cast<float4*>(dm + (size_t)(row0 + r) * kMoeEmbd + rbase + 32 * wm + 16 * hi);
#pragma unroll
                        for (int j = 0; j < 4; ++j) dst[j] = make_float4(v[4*j], v[4*j+1], v[4*j+2], v[4*j+3]);
                    }
                }
            }
        } else if constexpr (GU) {
            if (on) {
#pragma unroll
                for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        if (64 * wn + 16 * nt >= nrows) break;      // wave-uniform skip of empty 16-row columns
                        float hv[8];
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            float up = __int_as_float(__builtin_amdgcn_permlanex16(
                                __float_as_int(acc[mt][nt][i]), __float_as_int(acc[mt][nt][i]), 0x76543210u, 0xfedcba98u, false, false));
                            float gt = acc[mt][nt][i];
                            if constexpr (WT == T_NVFP4) { gt *= t_gate; up *= t_up; }
                            const float raw_hv = ((gt < -88.0f) ? 0.0f : (gt / (1.0f + __expf(-gt)))) * up;
                            hv[i] = isfinite(raw_hv) ? raw_hv : 0.0f;
                        }
                        const int r = 64 * wn + 16 * nt + l16;
                        if (hi == 0 && r < nrows) {
                            uint32_t hw[4];
#pragma unroll
                            for (int j = 0; j < 4; ++j)
                                hw[j] = nh_pack(nh_clamp_f16(hv[2 * j]), nh_clamp_f16(hv[2 * j + 1]));
                            *reinterpret_cast<uint4*>(out + (size_t) (row0 + r) * kMoeFF + fb * 64 + 16 * wm + 8 * mt) =
                                make_uint4(hw[0], hw[1], hw[2], hw[3]);
                        }
                    }
            }
        } else {
            if (on) {
                if constexpr (D16) {
                    // Fold even/odd half-wave pairs across mt=0/1 so every lane emits two contiguous 16B uint4 stores
                    // (16 _Float16 values) instead of 8 strided 2B scalar stores per tile. Bit-exact to scalar D16.
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        if (64 * wn + 16 * nt >= nrows) break;      // wave-uniform skip of empty 16-row columns
                        uint32_t hw[8];
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const auto p = h11p_fold_pair(acc[0][nt][i], acc[1][nt][i], hi, [](float x) {
                                return __int_as_float(__builtin_amdgcn_permlanex16(
                                    __float_as_int(x), __float_as_int(x), 0x76543210u, 0xfedcba98u, false, false));
                            });
                            float ve = p.even, vo = p.odd;
                            if constexpr (WT == T_NVFP4) { ve *= t_down; vo *= t_down; }
                            hw[i] = nh_pack(nh_clamp_f16(ve), nh_clamp_f16(vo));
                        }
                        const int r = 64 * wn + 16 * nt + l16;
                        if (r < nrows) {
                            uint4* dst = reinterpret_cast<uint4*>(
                                reinterpret_cast<_Float16*>(dm) + (size_t) (row0 + r) * kMoeEmbd + rbase + 32 * wm + 16 * hi);
                            dst[0] = make_uint4(hw[0], hw[1], hw[2], hw[3]);
                            dst[1] = make_uint4(hw[4], hw[5], hw[6], hw[7]);
                        }
                    }
                } else {
#pragma unroll
                    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                        for (int nt = 0; nt < 4; ++nt) {
                            if (64 * wn + 16 * nt >= nrows) break;      // wave-uniform skip of empty 16-row columns
                            const int r = 64 * wn + 16 * nt + l16;
                            if (r < nrows) {
                                float* d = dm + (size_t) (row0 + r) * kMoeEmbd + rbase + 32 * wm + 16 * mt + hi;
#pragma unroll
                                for (int i = 0; i < 8; ++i) {
                                    float v = acc[mt][nt][i];
                                    if constexpr (WT == T_NVFP4) v *= t_down;
                                    d[2 * i] = v;
                                }
                            }
                        }
                }
            }
        }
    }
#else
    (void) b; (void) geo; (void) tb; (void) act; (void) src; (void) out; (void) dm;
    __builtin_trap();
#endif
}

// Resident blocks per WGP on RX 7800 XT (gfx1101: 30 WGPs, 128 KiB LDS/WGP, 1536 VGPRs/SIMD, 24-VGPR granularity).
template <int T, bool GU, bool D16 = false, bool BSHORT = false, bool WIDE_IQ3 = false, bool FOLD = false, bool TAILZERO = false, bool IQ3SCALE = false, bool PREFIX = false, bool W2_DB = false>
int nh_blocks_wgp() {
    static std::atomic<int> cache[32]{};
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 32) {
        (void) hipGetLastError();
        dev = 0;
    }
    const int cached = cache[dev].load(std::memory_order_acquire);
    if (cached > 0) return cached;
    hipFuncAttributes fa{};
    if (hipFuncGetAttributes(&fa, reinterpret_cast<const void*>(native_h11p_kernel<T, GU, D16, BSHORT, WIDE_IQ3, PREFIX, FOLD, TAILZERO, IQ3SCALE, W2_DB>)) != hipSuccess || fa.numRegs <= 0) {
        (void) hipGetLastError();
        cache[dev].store(2, std::memory_order_release);
        return 2;
    }
    const int lds = std::max<int>(1, (int) fa.sharedSizeBytes);
    const int reg_gran = std::min(256, std::max(24, ((fa.numRegs + 23) / 24) * 24));
    const int waves = std::min(16, 1536 / reg_gran);
    const int v = std::max(1, std::min({3, 131072 / lds, waves / 2}));
    cache[dev].store(v, std::memory_order_release);
    return v;
}
