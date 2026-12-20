// Split from engine/src/kernels/cuda/iq_kernels.cu (Wave 20 modular split: nibble public API & Volta PF_WMMA).
// ---------------------------------------------------------------- STRATA_EXPERT_NIBBLE: expert_nibble.hpp's functions
namespace strata::core::nibble {

#if STRATA_NIBBLE_KERNELS_BUILT
namespace {
std::atomic<int> g_rev_ready[64];   // per device: 0 not built, 1 built, 2 a grid entry not unique (refused)

bool rev_ready() {
    int dev = 0;
    return cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64 &&
           g_rev_ready[dev].load(std::memory_order_acquire) == 1;
}
}  // namespace
#endif

int prepare(void* stream) {
#if STRATA_NIBBLE_KERNELS_BUILT
    int dev = 0;
#if (defined(STRATA_HIP_NIBBLE_PARITY) || defined(STRATA_HIP_NIBBLE_MIRROR))
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 64) return (int) hipErrorInvalidDevice;
#else
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return (int) cudaErrorInvalidDevice;
#endif
    const int state = g_rev_ready[dev].load(std::memory_order_acquire);
    if (state == 1) return 0;
    if (state == 2) return (int) cudaErrorInvalidValue;
    cudaStream_t s = (cudaStream_t) stream;
    strata::kernels::nib_rev_clear_kernel<<<(strata::kernels::kNibRev22 + 255) / 256, 256, 0, s>>>();
    strata::kernels::nib_rev_fill_kernel<<<(1024 + 256 + 512 + 255) / 256, 256, 0, s>>>();
    cudaError_t e = cudaGetLastError();
    unsigned long long bad = 0;
    if (e == cudaSuccess) e = cudaStreamSynchronize(s);
    if (e == cudaSuccess) e = cudaMemcpyFromSymbol(&bad, strata::kernels::g_nib_rev_bad, sizeof bad);
    if (e != cudaSuccess) return (int) e;
    g_rev_ready[dev].store(bad == 0 ? 1 : 2, std::memory_order_release);
    return bad == 0 ? 0 : (int) cudaErrorInvalidValue;
#else
    (void) stream;
    return 1;   // cudaErrorInvalidValue: not in this build
#endif
}

int transcode(const LayerVram& L, const void* staging, int64_t n, const unsigned long long* slot_ptrs,
              unsigned long long* bad, void* stream) {
#if STRATA_NIBBLE_KERNELS_BUILT
    if (n <= 0) return 0;
    if (!L.on || !fmt_built(L.gu_type) || L.raw_gu_row != raw_gu_row(L.gu_type) ||
        L.raw_up_off != (uint64_t) kNFf * L.raw_gu_row || L.raw_bytes < 2 * L.raw_up_off)
        return (int) cudaErrorInvalidValue;
    const long long nthr = (long long) n * kRows * kItems;
    const dim3 grid((unsigned) ((nthr + 255) / 256));
    cudaStream_t s = (cudaStream_t) stream;
    const uint8_t* src = (const uint8_t*) staging;
#define STRATA_NIB_TC(TG) \
    strata::kernels::nib_transcode_kernel<TG><<<grid, 256, 0, s>>>(src, L.raw_bytes, L.raw_gu_row, L.raw_up_off, slot_ptrs, n, bad)
    switch (L.gu_type) {
        case kIQ2_S: STRATA_NIB_TC(22); break;
        case kIQ3_XXS: STRATA_NIB_TC(18); break;
        case kIQ3_S: STRATA_NIB_TC(21); break;
        default: return (int) cudaErrorInvalidValue;
    }
#undef STRATA_NIB_TC
    return (int) cudaGetLastError();
#else
    (void) L; (void) staging; (void) n; (void) slot_ptrs; (void) bad; (void) stream;
    return 1;   // cudaErrorInvalidValue: not in this build
#endif
}

#if STRATA_NIBBLE_KERNELS_BUILT
namespace {
int launch_gguf(const LayerVram& L, strata::kernels::NibGgufArgs& a, bool check, cudaStream_t s) {
    namespace K = strata::kernels;
    if (!L.on || !fmt_built(L.gu_type) || L.raw_gu_row != raw_gu_row(L.gu_type) || L.down_bytes % 16 != 0 ||
        L.raw_up_off != (uint64_t) kNFf * L.raw_gu_row || L.raw_down_off != 2 * L.raw_up_off)
        return (int) cudaErrorInvalidValue;
    if (!rev_ready()) return (int) cudaErrorNotReady;   // prepare() was not run on this device
    a.gu_row = L.raw_gu_row;
    a.down16 = L.down_bytes / 16;
    const int64_t tail = (int64_t) (a.down16 + 2 * a.zero16);
    const int64_t per = (int64_t) K::kNibGgufThreads * K::kNibGgufWords;
    const dim3 grid((unsigned) (kRows / K::kNibGgufRows + (tail + per - 1) / per), (unsigned) (a.n - a.first));
#define STRATA_NIB_GG(TG) \
    (check ? K::nib_gguf_kernel<TG, true><<<grid, K::kNibGgufThreads, 0, s>>>(a) \
           : K::nib_gguf_kernel<TG, false><<<grid, K::kNibGgufThreads, 0, s>>>(a))
    switch (L.gu_type) {
        case kIQ2_S: STRATA_NIB_GG(22); break;
        case kIQ3_XXS: STRATA_NIB_GG(18); break;
        case kIQ3_S: STRATA_NIB_GG(21); break;
        default: return (int) cudaErrorInvalidValue;
    }
#undef STRATA_NIB_GG
    return (int) cudaGetLastError();
}
}  // namespace
#endif

int check_gguf(const LayerVram& L, const void* staging, int64_t n, const unsigned long long* slot_ptrs,
               unsigned long long* bad, void* stream) {
#if STRATA_NIBBLE_KERNELS_BUILT
    if (n <= 0) return 0;
    if (n > 65535) return (int) cudaErrorInvalidValue;
    strata::kernels::NibGgufArgs a{};
    a.dev = slot_ptrs;
    a.first = 0;
    a.n = (int) n;
    a.gu = (uint8_t*) staging;
    a.gu_stride = L.raw_bytes;
    a.d = (uint8_t*) staging + L.raw_down_off;
    a.d_stride = L.raw_bytes;
    a.zero16 = 0;
    a.bad = bad;
    if (((uintptr_t) staging | L.raw_bytes) % 16 != 0) return (int) cudaErrorInvalidValue;
    return launch_gguf(L, a, true, (cudaStream_t) stream);
#else
    (void) L; (void) staging; (void) n; (void) slot_ptrs; (void) bad; (void) stream;
    return 1;   // cudaErrorInvalidValue: not in this build
#endif
}

int gather_gguf(const LayerVram& L, const uint8_t* const* slots, int first, int n, void* gu_dst, uint64_t gu_stride,
                void* d_dst, uint64_t d_stride, uint64_t zero_bytes, void* stream) {
#if STRATA_NIBBLE_KERNELS_BUILT
    if (first < 0 || n <= first || n > 16) return (int) cudaErrorInvalidValue;
    uintptr_t al = (uintptr_t) gu_dst | (uintptr_t) d_dst | gu_stride | d_stride | zero_bytes;
    for (int q = first; q < n; ++q) al |= (uintptr_t) slots[q];
    if (al % 16 != 0 || gu_stride < (uint64_t) kRows * L.raw_gu_row || d_stride < L.down_bytes) return (int) cudaErrorInvalidValue;
    strata::kernels::NibGgufArgs a{};
    a.dev = nullptr;
    for (int q = first; q < n; ++q) a.p[q] = slots[q];
    a.first = first;
    a.n = n;
    a.gu = (uint8_t*) gu_dst;
    a.gu_stride = gu_stride;
    a.d = (uint8_t*) d_dst;
    a.d_stride = d_stride;
    a.zero16 = zero_bytes / 16;
    a.bad = nullptr;
    return launch_gguf(L, a, false, (cudaStream_t) stream);
#else
    (void) L; (void) slots; (void) first; (void) n; (void) gu_dst; (void) gu_stride; (void) d_dst; (void) d_stride;
    (void) zero_bytes; (void) stream;
    return 1;   // cudaErrorInvalidValue: not in this build
#endif
}

int hash_slots(const LayerVram& L, const unsigned long long* slot_ptrs, int64_t n, unsigned long long* out, void* stream) {
#if STRATA_NIBBLE_KERNELS_BUILT
    if (n <= 0) return 0;
    if (L.hashed == 0) return (int) cudaErrorInvalidValue;
    cudaStream_t s = (cudaStream_t) stream;
    const cudaError_t e = cudaMemsetAsync(out, 0, (size_t) n * sizeof(unsigned long long), s);
    if (e != cudaSuccess) return (int) e;
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    // RX 7800 XT (60 CUs): saturate all 60 CUs on single-slot hash, 30 blocks/slot when batching multiple slots.
    const unsigned hash_blocks = (n == 1) ? 60u : 30u;
#else
    // ~2.7 MB a slot: 32 blocks of 256 threads each, ~21 16-byte loads a thread
    const unsigned hash_blocks = 32u;
#endif
    strata::kernels::nib_hash_kernel<<<dim3(hash_blocks, (unsigned) n), 256, 0, s>>>(slot_ptrs, L.hashed, out);
    return (int) cudaGetLastError();
#else
    (void) L; (void) slot_ptrs; (void) n; (void) out; (void) stream;
    return 1;   // cudaErrorInvalidValue: not in this build
#endif
}

}  // namespace strata::core::nibble

// ---- Volta prompt experts (STRATA_PF_WMMA): a group's experts as one launch of FP16 tensor-core tiles, the weights
// dequantized into shared memory by dq_dispatch (the FP16 path's own formulas), the activations FP16, FP32 sums.
// Replaces MMQ's dp4a products on sm_70, and the FP16 path's dequantize-to-global + one cuBLAS call per expert.
#if !defined(__HIPCC__)
#include <mma.h>
namespace strata::kernels {
namespace {
constexpr int WG_BM = 64, WG_BN = 128, WG_THREADS = 256, WG_XK = 128, WG_MT = 4;
// A block: BN = 128 weight rows of one expert x up to WG_MT * BM = 256 of its token rows (blockIdx.y walks an expert's
// rows in such chunks), so every weight superblock is dequantized ONCE per chunk into shared memory (WK 256: an IQ
// superblock through dq_dispatch; WK 128: two Q2_0 blocks, or four IQ4_NL blocks); the activations stream through a
// BM x 128 tile.  8 warps of 32 x 32 per m-tile (2 x 2 fragments), FP32 accumulators for the chunk's m-tiles in registers.
template<int WK, bool Q20, bool IQNL = false>
__global__ void __launch_bounds__(WG_THREADS) gemm_iq_f16_grouped_kernel(int ty, const uint8_t* __restrict__ W,
                                                                         size_t expert_bytes, size_t row_bytes, int K,
                                                                         const __half* __restrict__ X, int ldx,
                                                                         const int32_t* __restrict__ bounds, int ch_per_e,
                                                                         float* __restrict__ Y, int ldy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700   // the sm_60 pass of a multi-arch build has no nvcuda::wmma (the host never launches these there)
    using namespace nvcuda;
    constexpr int LDW = WK + 8, LDX = WG_XK + 8;
    extern __shared__ __align__(16) unsigned char wg_smem[];
    __half* sw = reinterpret_cast<__half*>(wg_smem);            // [BN][LDW]
    __half* sx = sw + WG_BN * LDW;                               // [BM][LDX]
    const int e = blockIdx.y / ch_per_e, ch = blockIdx.y % ch_per_e;
    const int c0 = bounds[e] + ch * WG_MT * WG_BM, r1 = bounds[e + 1];
    if (c0 >= r1) return;
    const int crow = min(WG_MT * WG_BM, r1 - c0);
    const int nmt = (crow + WG_BM - 1) / WG_BM;
    const int n0 = blockIdx.x * WG_BN;
    const uint8_t* we = W + (size_t) e * expert_bytes;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = warp >> 2, wn = warp & 3;                     // rows wm*32, cols wn*32 of an m-tile
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[WG_MT][2][2];
#pragma unroll
    for (int t = 0; t < WG_MT; ++t)
#pragma unroll
        for (int a = 0; a < 2; ++a)
#pragma unroll
            for (int b = 0; b < 2; ++b) wmma::fill_fragment(acc[t][a][b], 0.0f);
    // the activation tiles in order (k0, m-tile, half): the next one's 4 uint4 per thread are loaded into registers
    // while the current one is multiplied (the first before the weights' dequantization)
    constexpr int XQ = WG_BM * (WG_XK / 8) / WG_THREADS;        // 4
    const int nx = WK / WG_XK, per_k = nmt * nx, total = (K / WK) * per_k;
    uint4 xr[XQ];
    auto load_x = [&](int it) {
        const int kb = it / per_k, rem = it % per_k, t = rem / nx, xh = rem % nx;
        const int rows = min(WG_BM, crow - t * WG_BM);
#pragma unroll
        for (int q = 0; q < XQ; ++q) {
            const int i = tid + q * WG_THREADS, r = i / (WG_XK / 8), c = (i % (WG_XK / 8)) * 8;
            xr[q] = r < rows ? *reinterpret_cast<const uint4*>(X + (size_t) (c0 + t * WG_BM + r) * ldx + kb * WK + xh * WG_XK + c)
                             : make_uint4(0, 0, 0, 0);
        }
    };
    load_x(0);
    int it = 0;
    for (int k0 = 0; k0 < K; k0 += WK) {
        if constexpr (IQNL) {
            // IQ4_NL down (WK 128 = 4 x block_iq4_nl): one thread per (row, 64-value half) - the four blocks of the
            // 128-value window sit in two halves of two blocks, and each thread's values are exactly dq_iq4_nl's
            const int r = tid >> 1, half = tid & 1;
            const block_iq4_nl* bp = reinterpret_cast<const block_iq4_nl*>(we + (size_t) (n0 + r) * row_bytes) + k0 / 32 + half * 2;
            __half* o = sw + r * LDW + half * 64;
#pragma unroll
            for (int bl = 0; bl < 2; ++bl) {
                const block_iq4_nl* b = bp + bl;
                const float d = (float) b->d;
#pragma unroll
                for (int p = 0; p < 16; ++p) {
                    o[bl * 32 + p] = cvt<__half>(d * kvalues_iq4nl[b->qs[p] & 0xf]);
                    o[bl * 32 + p + 16] = cvt<__half>(d * kvalues_iq4nl[b->qs[p] >> 4]);
                }
            }
        } else if constexpr (!Q20) {
            for (int r = warp; r < WG_BN; r += WG_THREADS / 32)
                dq_dispatch<__half>(ty, we + (size_t) (n0 + r) * row_bytes, k0 / 256, sw + r * LDW, lane);
        } else {
            const int r = tid >> 1, blk = tid & 1;   // one thread per (row, 64-value block)
            const block_q2_0* b = reinterpret_cast<const block_q2_0*>(we + (size_t) (n0 + r) * row_bytes) + k0 / 64 + blk;
            const float d = (float) b->d;
            uint4 q4;
            memcpy(&q4, b->qs, 16);
            const uint8_t* qb = reinterpret_cast<const uint8_t*>(&q4);
            __half* o = sw + r * LDW + blk * 64;
#pragma unroll
            for (int c = 0; c < 16; ++c) {
                const int v = qb[c];
                *reinterpret_cast<__half2*>(o + 4 * c) = __floats2half2_rn(d * (float) ((v & 3) - 1), d * (float) (((v >> 2) & 3) - 1));
                *reinterpret_cast<__half2*>(o + 4 * c + 2) = __floats2half2_rn(d * (float) (((v >> 4) & 3) - 1), d * (float) (((v >> 6) & 3) - 1));
            }
        }
#pragma unroll
        for (int t = 0; t < WG_MT; ++t) {
            if (t >= nmt) break;
#pragma unroll 1
            for (int xh = 0; xh < WK / WG_XK; ++xh, ++it) {
                __syncthreads();                                 // the previous X tile is consumed (and W is written)
#pragma unroll
                for (int q = 0; q < XQ; ++q) {
                    const int i = tid + q * WG_THREADS, r = i / (WG_XK / 8), c = (i % (WG_XK / 8)) * 8;
                    *reinterpret_cast<uint4*>(sx + r * LDX + c) = xr[q];
                }
                __syncthreads();
                if (it + 1 < total) load_x(it + 1);
#pragma unroll
                for (int kk = 0; kk < WG_XK; kk += 16) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a[2];
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b[2];
#pragma unroll
                    for (int f = 0; f < 2; ++f) {
                        wmma::load_matrix_sync(a[f], sx + (wm * 32 + f * 16) * LDX + kk, LDX);
                        wmma::load_matrix_sync(b[f], sw + (wn * 32 + f * 16) * LDW + xh * WG_XK + kk, LDW);
                    }
#pragma unroll
                    for (int fa = 0; fa < 2; ++fa)
#pragma unroll
                        for (int fb = 0; fb < 2; ++fb) wmma::mma_sync(acc[t][fa][fb], a[fa], b[fb], acc[t][fa][fb]);
                }
            }
        }
        __syncthreads();                                         // W is consumed before the next superblock
    }
    float* so = reinterpret_cast<float*>(wg_smem);               // [BM][BN + 4] per m-tile
    constexpr int LDO = WG_BN + 4;
#pragma unroll
    for (int t = 0; t < WG_MT; ++t) {
        if (t >= nmt) break;
        const int rows = min(WG_BM, crow - t * WG_BM);
#pragma unroll
        for (int fa = 0; fa < 2; ++fa)
#pragma unroll
            for (int fb = 0; fb < 2; ++fb)
                wmma::store_matrix_sync(so + (wm * 32 + fa * 16) * LDO + wn * 32 + fb * 16, acc[t][fa][fb], LDO, wmma::mem_row_major);
        __syncthreads();
        for (int i = tid; i < rows * (WG_BN / 4); i += WG_THREADS) {
            const int r = i / (WG_BN / 4), c = (i % (WG_BN / 4)) * 4;
            *reinterpret_cast<float4*>(Y + (size_t) (c0 + t * WG_BM + r) * ldy + n0 + c) = *reinterpret_cast<const float4*>(so + r * LDO + c);
        }
        __syncthreads();
    }
#endif
}

// ---- STRATA_PF_WMMA2=1 (opt-in): IQ2_S gate/up and IQ4_NL down, tiled like a Volta MoE kernel in the
// PR author's own unpublished llama.cpp patches.
// A block: W2_RB = 128 weight rows of one expert x W2_CB = 64 of its sorted rows, K stages of W2_KT = 64. Thread t dequantizes
// row t % 128, 32-value sub-block t / 128 of each K stage from the raw stage in shared memory (one IQ2_S super-block or four IQ4_NL
// blocks per row, read by the whole block as 4-byte words, the next one already in registers). 8 warps = 4 (32 weight rows) x 2
// (32 sorted rows), 2 x 2 wmma 16x16x16 fragments each, FP32 sums.
constexpr int W2_RB = 128, W2_CB = 64, W2_KT = 64, W2_NT = 256, W2_LD = W2_KT + 8;
template <int TY> struct w2_traits;
template <> struct w2_traits<22> { static constexpr int raw_k = 256, raw_b = 82, segw = 21, segw_s = 21, ntab = 1024 + 16; };
template <> struct w2_traits<20> { static constexpr int raw_k = 128, raw_b = 72, segw = 18, segw_s = 19, ntab = 128; };
template <int TY> __host__ __device__ constexpr int w2_nl() { return (W2_RB * w2_traits<TY>::segw + W2_NT - 1) / W2_NT; }

__device__ __forceinline__ uint32_t w2_ld_b2(const uint8_t* p) {   // 4 bytes at a 2-byte aligned address
    const uint16_t* q = reinterpret_cast<const uint16_t*>(p);
    return (uint32_t) q[0] | ((uint32_t) q[1] << 16);
}
__device__ __forceinline__ uint32_t w2_u32(half2 h) { uint32_t v; memcpy(&v, &h, 4); return v; }

// the raw stage rs of the block's 128 rows: segw words per row from the 4-byte aligned start at or below rs * raw_b
template <int TY>
__device__ __forceinline__ void w2_raw_ld(uint32_t (&R)[w2_nl<TY>()], const uint8_t* __restrict__ xb, size_t row_bytes, int rs, int tid) {
    using tr = w2_traits<TY>;
    const int off = (rs * tr::raw_b) & ~3;
#pragma unroll
    for (int i = 0; i < w2_nl<TY>(); ++i) {
        const int w = tid + i * W2_NT;
        if ((W2_RB * tr::segw) % W2_NT == 0 || w < W2_RB * tr::segw)
            R[i] = *reinterpret_cast<const uint32_t*>(xb + (size_t) (w / tr::segw) * row_bytes + off + 4 * (w % tr::segw));
    }
}
template <int TY>
__device__ __forceinline__ void w2_raw_st(const uint32_t (&R)[w2_nl<TY>()], uint32_t* __restrict__ raw, int tid) {
    using tr = w2_traits<TY>;
#pragma unroll
    for (int i = 0; i < w2_nl<TY>(); ++i) {
        const int w = tid + i * W2_NT;
        if ((W2_RB * tr::segw) % W2_NT == 0 || w < W2_RB * tr::segw) raw[(w / tr::segw) * tr::segw_s + w % tr::segw] = R[i];
    }
}

// sub-block `sb` (0..7) of the IQ2_S super-block at rr -> 32 halves at o, natural order, bit for bit dq_iq2_s's values:
// cvt<__half>(dl * grid[j] * +-1) with dl = d * (0.5 + scale) * 0.25 in FP32 (the sign flips the rounded half, which is the same)
__device__ __forceinline__ float w2_b2f(uint32_t w, int j) { return __int_as_float(0x4B000000 | ((w >> 8 * j) & 0xff)) - 8388608.0f; }
__device__ __forceinline__ void w2_dq_iq2_s(const uint8_t* rr, int sb, __half* o, const uint2* __restrict__ tab) {
    const uint2* sgn = tab + 1024;
    const uint32_t sc = rr[2 + 64 + 8 + sb], qh = rr[2 + 64 + sb];
    const uint32_t qs = w2_ld_b2(rr + 2 + 4 * sb), sg = w2_ld_b2(rr + 2 + 32 + 4 * sb);
    const float d = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(rr)));
    const float dl0 = d * (0.5f + (float) (sc & 0xf)) * 0.25f;
    const float dl1 = d * (0.5f + (float) (sc >> 4)) * 0.25f;
#pragma unroll
    for (int il = 0; il < 4; ++il) {
        const float dl = il < 2 ? dl0 : dl1;
        const int idx = (int) (((qs >> 8 * il) & 0xff) | ((qh << (8 - 2 * il)) & 0x300));
        const uint2 gw = tab[idx];
        const uint32_t sbits = (sg >> 8 * il) & 0xff;
        const uint2 s0 = sgn[sbits & 15], s1 = sgn[sbits >> 4];
        uint4 out;
        out.x = w2_u32(__floats2half2_rn(dl * w2_b2f(gw.x, 0), dl * w2_b2f(gw.x, 1))) ^ s0.x;
        out.y = w2_u32(__floats2half2_rn(dl * w2_b2f(gw.x, 2), dl * w2_b2f(gw.x, 3))) ^ s0.y;
        out.z = w2_u32(__floats2half2_rn(dl * w2_b2f(gw.y, 0), dl * w2_b2f(gw.y, 1))) ^ s1.x;
        out.w = w2_u32(__floats2half2_rn(dl * w2_b2f(gw.y, 2), dl * w2_b2f(gw.y, 3))) ^ s1.y;
        *reinterpret_cast<uint4*>(o + 8 * il) = out;
    }
}
// IQ4_NL block at b -> 32 halves at o, natural order (value j: the low nibble of byte j, value j + 16: its high nibble); the product
// of two exact halves rounded once, as cvt<__half>(d * kvalues_iq4nl[q])
__device__ __forceinline__ void w2_dq_iq4_nl(const uint8_t* b, __half* o, const half2* __restrict__ kv) {
    const half2 d2 = __half2half2(__ushort_as_half(*reinterpret_cast<const uint16_t*>(b)));
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t q = w2_ld_b2(b + 2 + 4 * i);
        const half2 t0 = kv[q & 0xff], t1 = kv[(q >> 8) & 0xff], t2 = kv[(q >> 16) & 0xff], t3 = kv[q >> 24];
        uint2 lo, hi;
        lo.x = w2_u32(__hmul2(__lows2half2(t0, t1), d2));
        lo.y = w2_u32(__hmul2(__lows2half2(t2, t3), d2));
        hi.x = w2_u32(__hmul2(__highs2half2(t0, t1), d2));
        hi.y = w2_u32(__hmul2(__highs2half2(t2, t3), d2));
        *reinterpret_cast<uint2*>(o + 4 * i) = lo;
        *reinterpret_cast<uint2*>(o + 16 + 4 * i) = hi;
    }
}

template <int TY>
__global__ void __launch_bounds__(W2_NT, 2) gemm_iq_f16_w2_kernel(const uint8_t* __restrict__ W, size_t expert_bytes, size_t row_bytes,
                                                                  int K, const __half* __restrict__ X, int ldx,
                                                                  const int32_t* __restrict__ bounds, int ch_per_e,
                                                                  float* __restrict__ Y, int ldy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700   // the sm_60 pass of a multi-arch build has no nvcuda::wmma (the host never launches these there)
    using namespace nvcuda;
    using tr = w2_traits<TY>;
    constexpr int NL = w2_nl<TY>(), NSUB = tr::raw_k / W2_KT;
    __shared__ __align__(128) __half xs[W2_RB * W2_LD];
    __shared__ __align__(128) __half ys[W2_CB * W2_LD];
    __shared__ __align__(16) uint2 tab[tr::ntab];
    __shared__ __align__(16) uint32_t raw[W2_RB * tr::segw_s];

    const int e = blockIdx.y / ch_per_e, ch = blockIdx.y % ch_per_e;
    const int c0 = bounds[e] + ch * W2_CB, r1 = bounds[e + 1];
    if (c0 >= r1) return;
    const int ncol = min(W2_CB, r1 - c0);
    const int n0 = blockIdx.x * W2_RB;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wr = warp & 3, wc = warp >> 2;                     // weight rows wr*32, sorted rows wc*32
    const uint8_t* xb = W + (size_t) e * expert_bytes + (size_t) n0 * row_bytes;
    const int nrs = K / tr::raw_k;

    uint32_t R[NL];
    w2_raw_ld<TY>(R, xb, row_bytes, 0, tid);
    const int yq = tid & 7, yc = tid >> 3;                       // 16-byte part yq of sorted rows yc and yc + 32
    uint4 Yr[2];
    auto load_y = [&](int k0) {
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int c = yc + 32 * u;
            Yr[u] = c < ncol ? *reinterpret_cast<const uint4*>(X + (size_t) (c0 + c) * ldx + k0 + 8 * yq) : make_uint4(0, 0, 0, 0);
        }
    };
    load_y(0);
    if constexpr (TY == 20) {
        reinterpret_cast<half2*>(tab)[tid] = __halves2half2(__int2half_rn(kvalues_iq4nl[tid & 15]), __int2half_rn(kvalues_iq4nl[tid >> 4]));
    } else {
        for (int i = tid; i < 1024; i += W2_NT) tab[i] = reinterpret_cast<const uint2*>(iq2s_grid)[i];
        if (tid < 16)   // a sign nibble -> masks of its bits 0-1 and 2-3 (bit 2p -> bit 15, bit 2p + 1 -> bit 31)
            tab[1024 + tid] = make_uint2(((tid >> 0) & 1u) << 15 | ((tid >> 1) & 1u) << 31, ((tid >> 2) & 1u) << 15 | ((tid >> 3) & 1u) << 31);
    }
    w2_raw_st<TY>(R, raw, tid);
    if (nrs > 1) w2_raw_ld<TY>(R, xb, row_bytes, 1, tid);
    __syncthreads();

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b = 0; b < 2; ++b) wmma::fill_fragment(acc[a][b], 0.0f);
    const int xr = tid % W2_RB, sub = tid / W2_RB;
    __half* xrow = xs + xr * W2_LD + 32 * sub;
    const uint8_t* rawrow = reinterpret_cast<const uint8_t*>(raw + xr * tr::segw_s);

    for (int rs = 0; rs < nrs; ++rs) {
        const uint8_t* rr = rawrow + ((rs * tr::raw_b) & 3);
#pragma unroll
        for (int h = 0; h < NSUB; ++h) {
            const int k0 = (rs * NSUB + h) * W2_KT;
            if constexpr (TY == 20) w2_dq_iq4_nl(rr + 18 * (2 * h + sub), xrow, reinterpret_cast<const half2*>(tab));
            else w2_dq_iq2_s(rr, 2 * h + sub, xrow, tab);
#pragma unroll
            for (int u = 0; u < 2; ++u) *reinterpret_cast<uint4*>(ys + (yc + 32 * u) * W2_LD + 8 * yq) = Yr[u];
            __syncthreads();
            if (k0 + W2_KT < K) load_y(k0 + W2_KT);
            if (wc * 32 < ncol) {                                // warp-uniform: sorted rows past the expert's skip their mma
#pragma unroll
                for (int kk = 0; kk < W2_KT; kk += 16) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a[2];
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b[2];
#pragma unroll
                    for (int f = 0; f < 2; ++f) {
                        wmma::load_matrix_sync(a[f], ys + (wc * 32 + f * 16) * W2_LD + kk, W2_LD);
                        wmma::load_matrix_sync(b[f], xs + (wr * 32 + f * 16) * W2_LD + kk, W2_LD);
                    }
#pragma unroll
                    for (int fa = 0; fa < 2; ++fa) {
                        if (wc * 32 + fa * 16 >= ncol) break;
#pragma unroll
                        for (int fb = 0; fb < 2; ++fb) wmma::mma_sync(acc[fa][fb], a[fa], b[fb], acc[fa][fb]);
                    }
                }
            }
            if (h == NSUB - 1 && rs + 1 < nrs) {                 // nobody reads raw between the barrier above and the one below
                w2_raw_st<TY>(R, raw, tid);
                if (rs + 2 < nrs) w2_raw_ld<TY>(R, xb, row_bytes, rs + 2, tid);
            }
            __syncthreads();
        }
    }
    // full 16-row tiles straight to Y; the expert's last partial one through the warp's 16 x 16 scratch (ys is free now)
    float* scr = reinterpret_cast<float*>(ys) + warp * 256;
#pragma unroll
    for (int fa = 0; fa < 2; ++fa) {
        const int t0 = wc * 32 + fa * 16;
        if (t0 >= ncol) break;
#pragma unroll
        for (int fb = 0; fb < 2; ++fb) {
            const int nb = n0 + wr * 32 + fb * 16;
            if (t0 + 16 <= ncol) {
                wmma::store_matrix_sync(Y + (size_t) (c0 + t0) * ldy + nb, acc[fa][fb], ldy, wmma::mem_row_major);
            } else {
                wmma::store_matrix_sync(scr, acc[fa][fb], 16, wmma::mem_row_major);
                __syncwarp();
                for (int i = lane; i < 256; i += 32)
                    if (t0 + i / 16 < ncol) Y[(size_t) (c0 + t0 + i / 16) * ldy + nb + i % 16] = scr[i];
                __syncwarp();
            }
        }
    }
#endif
}

bool w2_on() {
    static const bool v = env_eq1("STRATA_PF_WMMA2");
    return v;
}
}  // namespace

bool gemm_iq_f16_grouped(int ty, const void* W, size_t expert_bytes, int n_out, int K, const void* X, int ldx,
                         const int32_t* bounds, int n_experts, int max_rows, float* Y, int ldy, void* stream) {
    if (!W || !X || !bounds || !Y || n_out <= 0 || K <= 0 || n_out % WG_BN != 0 || n_experts <= 0 || max_rows <= 0 || ldy % 4 != 0) return false;
    {   // the tiles are tensor-core kernels: a pre-Volta card has no body for them (the sm_60 pass compiles them empty)
        int cur = 0, major = 0;
        if (cudaGetDevice(&cur) != cudaSuccess || cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, cur) != cudaSuccess ||
            major < 7)
            return false;
    }
    // STRATA_PF_WMMA2=1 (opt-in): IQ2_S gate/up and IQ4_NL down through gemm_iq_f16_w2_kernel (above)
    if (w2_on() && n_out % W2_RB == 0 && ldx % 8 == 0 && ldy % 8 == 0 && (uintptr_t) X % 16 == 0 && (uintptr_t) Y % 32 == 0 &&
        (uintptr_t) W % 4 == 0 && expert_bytes % 4 == 0 && ((ty == 22 && K % 512 == 0) || (ty == 20 && K % 128 == 0))) {
        const size_t rb = iq_row_bytes(ty, K);
        const int ch = (max_rows + W2_CB - 1) / W2_CB;
        if (rb % 4 == 0 && (long long) n_experts * ch <= 65535) {
            const dim3 grid2((unsigned) (n_out / W2_RB), (unsigned) (n_experts * ch));
            cudaStream_t s2 = (cudaStream_t) stream;
            if (ty == 22)
                gemm_iq_f16_w2_kernel<22><<<grid2, W2_NT, 0, s2>>>((const uint8_t*) W, expert_bytes, rb, K, (const __half*) X, ldx, bounds, ch, Y, ldy);
            else
                gemm_iq_f16_w2_kernel<20><<<grid2, W2_NT, 0, s2>>>((const uint8_t*) W, expert_bytes, rb, K, (const __half*) X, ldx, bounds, ch, Y, ldy);
            return cudaGetLastError() == cudaSuccess;
        }
    }
    const bool q20 = ty == 42;
    const bool nl = ty == 20 && K % 256 != 0;   // IQ4_NL down (K=640): there is no WK=256 path for this K
    if (q20 || nl ? K % 128 != 0 : (K % 256 != 0 || !is_iq(ty))) return false;
    const size_t row_bytes = iq_row_bytes(ty, K);
    if (ldx % 8 != 0 || ((uintptr_t) X & 15u) != 0u || ((uintptr_t) Y & 15u) != 0u) return false;
    const int mt = (max_rows + WG_MT * WG_BM - 1) / (WG_MT * WG_BM);   // row chunks per expert
    if ((long long) n_experts * mt > 65535) return false;
    const dim3 grid((unsigned) (n_out / WG_BN), (unsigned) (n_experts * mt));
    cudaStream_t s = (cudaStream_t) stream;
    auto smem = [](int wk) { return (size_t) WG_BN * (wk + 8) * 2 + (size_t) WG_BM * (WG_XK + 8) * 2; };
    // the shared-memory attribute belongs to the current device, so it is set on each card: with one flag for the
    // process a layer split's second card launched without it and the prompt stopped ("the WMMA expert tiles could not launch")
    static std::atomic<bool> attr[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (!attr[dev].load(std::memory_order_acquire)) {
        const cudaError_t e1 = cudaFuncSetAttribute(gemm_iq_f16_grouped_kernel<256, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem(256));
        const cudaError_t e2 = cudaFuncSetAttribute(gemm_iq_f16_grouped_kernel<128, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem(128));
        const cudaError_t e3 = cudaFuncSetAttribute(gemm_iq_f16_grouped_kernel<128, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem(128));
        if (e1 != cudaSuccess || e2 != cudaSuccess || e3 != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        attr[dev].store(true, std::memory_order_release);
    }
    if (q20)
        gemm_iq_f16_grouped_kernel<128, true><<<grid, WG_THREADS, smem(128), s>>>(ty, (const uint8_t*) W, expert_bytes, row_bytes, K,
                                                                                 (const __half*) X, ldx, bounds, mt, Y, ldy);
    else if (nl)
        gemm_iq_f16_grouped_kernel<128, false, true><<<grid, WG_THREADS, smem(128), s>>>(ty, (const uint8_t*) W, expert_bytes, row_bytes, K,
                                                                                         (const __half*) X, ldx, bounds, mt, Y, ldy);
    else
        gemm_iq_f16_grouped_kernel<256, false><<<grid, WG_THREADS, smem(256), s>>>(ty, (const uint8_t*) W, expert_bytes, row_bytes, K,
                                                                                  (const __half*) X, ldx, bounds, mt, Y, ldy);
    return cudaGetLastError() == cudaSuccess;
}
}  // namespace strata::kernels
#else
namespace strata::kernels {
bool gemm_iq_f16_grouped(int, const void*, size_t, int, int, const void*, int, const int32_t*, int, int, float*, int, void*) {
    return false;
}
}  // namespace strata::kernels
#endif
