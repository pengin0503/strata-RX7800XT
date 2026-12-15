// Split from engine/src/kernels/cuda/fused_gr.cu (Wave 17 modular split: split/staged/v70/AMD fast kernels).
// ================================ #315: split / staged - the same arithmetic, split differently ==================
// The multi read's variants beside the plain read (0.1.31's default; not main's opt-in STRATA_GR_V3 read, which sums
// in another order).  Every variant computes each output with exactly the plain read's operations in its order (so
// bitwise the plain read and the single-token read); only who does what, and when, changes.  `fused_gr_check`
// compares them on the card before a verify window uses them (STRATA_HC_SPLIT below).
//  - the norm (split and staged): one block per token AND stream instead of one per token.  Each thread visits
//    exactly the elements, in the order, it visited for that stream in the plain read, so every sum of squares and rs
//    is the same; it stores R' * w_norm and scales it in place, with the plain read's two roundings.
//    Before this scratch reuse, the split norm measured 0.23 ms per 4-token round (96 launches) on an RTX 4080
//    SUPER, compared with 0.58 ms for the plain read's norm.
//  - the down projection, split: the plain read's kernel.
//  - the down projection, staged: the plain read's 8 rows per block and lane order, but the activations arrive by
//    cp.async in half-stream tiles, two in flight, so no thread waits on a chain of loads, and they sit in shared
//    memory as two planes (floats 0-3 and 4-7 of every 8), so a warp's reads hit no bank twice.  The next tile's
//    weights are loaded while the current one is used.  A tile is 160 = 5 x 32 chunks of 8, so a lane still
//    accumulates its chunks lane + 32 q in ascending order, as in the plain read with either tile.  Before sm_80
//    (and on HIP) the staging is a plain copy: the same bits, only not asynchronous.
constexpr int kHcPlain = 1, kHcSplit = 2, kHcStaged = 3;
constexpr int H_TILE = N / 2;                         // staged tile: half a stream = 160 chunks of 8, 5 per lane (1280 for Flash-Next)
constexpr int HQ = H_TILE / 8 / 32;
constexpr int N_HTILES = D / H_TILE;                  // 8
static_assert(N % H_TILE == 0 && N % 512 == 0, "a staged tile never straddles two streams");
static_assert(H_TILE % 256 == 0, "a staged tile holds whole rounds of 32 chunks: the plain read's lane order");

__global__ void __launch_bounds__(THREADS, 4) gr_norm_split_kernel(GrMulti m) {
    __shared__ __align__(16) float part[WARPS];
    __shared__ float s_rs;
    const FusedGrArgs& a = m.a[blockIdx.x];
    const int c = blockIdx.y;
    float* xn = m.xn + (size_t) blockIdx.x * D;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const float gw = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
    float ss = 0.0f;
    for (int i = t * 4; i < D; i += THREADS * 4) {
        if (i / N != c) continue;                       // another stream's element: another block's
        const int d = i - c * N;
        float4 r = *reinterpret_cast<const float4*>(a.R + i);
        if (a.apply) {
            const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + d);
            r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y);
            r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
        }
        const float sq = r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
        ss += sq;
        // Retain the unscaled product in the existing scratch instead of reloading R
        // and recomputing the pending write after the reduction.
        const float4 g = *reinterpret_cast<const float4*>(a.w_norm + i);
        *reinterpret_cast<float4*>(xn + i) = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
    }
    const float v = warp_sum(ss);
    if (lane == 0) part[warp] = v;
    gr_lds_barrier();
    if (t == 0) {
        float s = 0.0f;
        for (int w = 0; w < WARPS; ++w) s += part[w];
        s_rs = rsqrtf(s / (float) N + a.eps);
        a.rs[c] = s_rs;
    }
    gr_lds_barrier();
    const float rs = s_rs;
    for (int d = t * 4; d < N; d += THREADS * 4) {
        float4 vx = *reinterpret_cast<const float4*>(xn + c * N + d);
        vx.x *= rs; vx.y *= rs; vx.z *= rs; vx.w *= rs;
        *reinterpret_cast<float4*>(xn + c * N + d) = vx;
    }
}

// 143-amdk: gr_norm_split_kernel with the loads of a thread's (at most three) float4 issued together and the scaled
// product written once from registers.  The same elements go through the same operations in the same order (the
// thread's own sum of squares ascends in k; the warp sum, part[] sum and rsqrt are the kernel's), so rs and xn are
// bitwise the same; what goes is the loop's one-iteration-at-a-time loads and the second pass that read xn back from
// global memory (a write, a barrier, a read: two memory latencies).
__global__ void __launch_bounds__(THREADS, 4) gr_norm_split_fast_kernel(GrMulti m) {
    __shared__ __align__(16) float part[WARPS];
    __shared__ float s_rs;
    const FusedGrArgs& a = m.a[blockIdx.x];
    const int c = blockIdx.y;
    float* xn = m.xn + (size_t) blockIdx.x * D;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const float gw = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
    // the thread's float4 of stream c: i = 4 t + 1024 k in [c N, (c + 1) N), ascending k; N / 1024 = 2.5 -> at most 3
    constexpr int KS = 3;
    static_assert(N <= KS * THREADS * 4, "gr_norm_split_fast_kernel: KS too small for N");
    int k0 = (c * N - 4 * t + THREADS * 4 - 1) / (THREADS * 4);
    if (k0 < 0) k0 = 0;
    float4 r[KS], g[KS];
    bool ok[KS];
#pragma unroll
    for (int j = 0; j < KS; ++j) {
        const int i = t * 4 + (k0 + j) * THREADS * 4;
        ok[j] = i < (c + 1) * N;
        if (ok[j]) {
            r[j] = *reinterpret_cast<const float4*>(a.R + i);
            g[j] = *reinterpret_cast<const float4*>(a.w_norm + i);
            if (a.apply) {
                const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + (i - c * N));
                r[j].x = fmaf(b.x, gw, r[j].x); r[j].y = fmaf(b.y, gw, r[j].y);
                r[j].z = fmaf(b.z, gw, r[j].z); r[j].w = fmaf(b.w, gw, r[j].w);
            }
        }
    }
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < KS; ++j) {
        if (ok[j]) {
            const float sq = r[j].x * r[j].x + r[j].y * r[j].y + r[j].z * r[j].z + r[j].w * r[j].w;
            ss += sq;
            r[j] = make_float4(r[j].x * g[j].x, r[j].y * g[j].y, r[j].z * g[j].z, r[j].w * g[j].w);
        }
    }
    const float v = warp_sum(ss);
    if (lane == 0) part[warp] = v;
    gr_lds_barrier();
    if (t == 0) {
        float s = 0.0f;
        for (int w = 0; w < WARPS; ++w) s += part[w];
        s_rs = rsqrtf(s / (float) N + a.eps);
        a.rs[c] = s_rs;
    }
    gr_lds_barrier();
    const float rs = s_rs;
#pragma unroll
    for (int j = 0; j < KS; ++j)
        if (ok[j])
            *reinterpret_cast<float4*>(xn + t * 4 + (k0 + j) * THREADS * 4) =
                make_float4(r[j].x * rs, r[j].y * rs, r[j].z * rs, r[j].w * rs);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && !defined(__HIPCC__)
#define STRATA_GR_CP_ASYNC 1
#endif
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
#if defined(STRATA_GR_CP_ASYNC)
    const unsigned sa = (unsigned) __cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(sa), "l"(gmem) : "memory");
#else
    *reinterpret_cast<float4*>(smem) = *reinterpret_cast<const float4*>(gmem);
#endif
}
__device__ __forceinline__ void cp_async_commit() {
#if defined(STRATA_GR_CP_ASYNC)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}
__device__ __forceinline__ void cp_async_wait1() {
#if defined(STRATA_GR_CP_ASYNC)
    asm volatile("cp.async.wait_group 1;\n" ::: "memory");
#endif
}
__device__ __forceinline__ void cp_async_wait0() {
#if defined(STRATA_GR_CP_ASYNC)
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
}

// `dot8` with its 8 activations as two float4: the same eight fmaf in the same order
__device__ __forceinline__ float dot8v(const uint4 w, const float4 x0, const float4 x1) {
    float acc = 0.0f;
    acc = fmaf(__uint_as_float(w.x << 16), x0.x, acc);
    acc = fmaf(__uint_as_float(w.x & 0xffff0000u), x0.y, acc);
    acc = fmaf(__uint_as_float(w.y << 16), x0.z, acc);
    acc = fmaf(__uint_as_float(w.y & 0xffff0000u), x0.w, acc);
    acc = fmaf(__uint_as_float(w.z << 16), x1.x, acc);
    acc = fmaf(__uint_as_float(w.z & 0xffff0000u), x1.y, acc);
    acc = fmaf(__uint_as_float(w.w << 16), x1.z, acc);
    acc = fmaf(__uint_as_float(w.w & 0xffff0000u), x1.w, acc);
    return acc;
}

// Stage tile `h` of every token into `buf`: [T][2 planes][160 chunks] float4, plane 0 = floats 0-3 of a chunk.
__device__ __forceinline__ void stage_htile(const GrMulti& m, int T, int h, float4* buf, int t, int k0 = 0) {
    for (int i = t; i < T * (H_TILE / 4); i += THREADS) {
        const int k = i / (H_TILE / 4), s4 = i - k * (H_TILE / 4);   // s4: float4 of the tile, chunk s4/2, half s4&1
        const float* src = m.xn + (size_t) (k0 + k) * D + (size_t) h * H_TILE + (size_t) s4 * 4;
        cp_async16(buf + (size_t) k * (H_TILE / 4) + (s4 & 1) * (H_TILE / 8) + (s4 >> 1), src);
    }
}

template <int MAX_T = kFusedGrMaxT, bool EXACT_T = false>
__global__ void __launch_bounds__(THREADS, 2) gr_down_staged_kernel(GrMulti m) {
    extern __shared__ __align__(16) float4 hbuf[];      // 2 buffers x [T][2][160] float4
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int T = EXACT_T ? MAX_T : m.T;
    // sm_75: a launch of EXACT_T groups of MAX_T tokens, one per blockIdx.y (gridDim.y 1: the whole launch); every
    // (row, token) is summed by one warp exactly as before - only more blocks share the card (#down-tg)
    const int k0 = EXACT_T ? (int) blockIdx.y * MAX_T : 0;
    const bool inject_block = blockIdx.x == DOWN_BLOCKS;
    const int row = inject_block ? warp : blockIdx.x * WARPS + warp;
    const bool active = !(inject_block && (m.a[0].w_inject == nullptr || warp >= HC));
    const uint16_t* wrow = (inject_block ? m.a[0].w_inject : m.a[0].w_down) + (size_t) (active ? row : 0) * D;
    const uint4* w4 = reinterpret_cast<const uint4*>(wrow);
    const size_t buf_f4 = (size_t) T * (H_TILE / 4);    // float4 per buffer (the second one follows the first)
    float acc[MAX_T];
#pragma unroll
    for (int k = 0; k < MAX_T; ++k) acc[k] = 0.0f;
    uint4 wv[HQ], wnext[HQ];
    if (active) {
#pragma unroll
        for (int q = 0; q < HQ; ++q) wv[q] = gr_ldw_nt_u4(w4 + lane + 32 * q);
    }
    stage_htile(m, T, 0, hbuf, t, k0);
    cp_async_commit();
    stage_htile(m, T, 1, hbuf + buf_f4, t, k0);
    cp_async_commit();
#pragma unroll 1
    for (int h = 0; h < N_HTILES; ++h) {
        if (active && h + 1 < N_HTILES) {
#pragma unroll
            for (int q = 0; q < HQ; ++q) wnext[q] = gr_ldw_nt_u4(w4 + (h + 1) * (H_TILE / 8) + lane + 32 * q);
        }
        if (h + 1 < N_HTILES) cp_async_wait1();         // tile h has landed (h + 1 may still be on its way)
        else cp_async_wait0();
        gr_lds_barrier();
        const float4* cur = hbuf + (h & 1) * buf_f4;
        if (active) {
#pragma unroll
            for (int q = 0; q < HQ; ++q) {
                const int j = lane + 32 * q;
                const Bf16x8 wvq = unpack8(wv[q]);
#pragma unroll
                for (int k = 0; k < MAX_T; ++k) {
                    if (EXACT_T || k < T) {
                        const float4* pk = cur + (size_t) k * (H_TILE / 4);
                        acc[k] += dot8u(wvq, pk[j], pk[H_TILE / 8 + j]);
                    }
                }
            }
        }
        if (h + 2 < N_HTILES) {
            gr_lds_barrier();                           // every warp is done with buffer h & 1
            stage_htile(m, T, h + 2, hbuf + (h & 1) * buf_f4, t, k0);
        }
        cp_async_commit();                              // an empty group at the end keeps the wait counts simple
        if (h + 1 < N_HTILES) {
#pragma unroll
            for (int q = 0; q < HQ; ++q) wv[q] = wnext[q];
        }
    }
    if (!active) return;
    float s[MAX_T];
#pragma unroll
    for (int k = 0; k < MAX_T; ++k) s[k] = (EXACT_T || k < T) ? warp_sum(acc[k]) : 0.0f;
    // lane k writes token k (every lane holds every sum after the xor reduction)
#pragma unroll
    for (int k = 0; k < MAX_T; ++k) {
        if ((!EXACT_T && k >= T) || lane != k) continue;
        if (inject_block) {
            m.a[k0 + k].inject_out[row] = s[k];
        } else {
            const float x = s[k] / (float) HC;
            m.a[k0 + k].lo[row] = x / (1.0f + __expf(-x));
        }
    }
}

// the current device is Volta (sm_70): the fast norm/up is its default
bool cur_dev_volta() {
#if defined(__HIPCC__)
    return false;
#else
    static std::atomic<int8_t> per_dev[64]{};   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    int8_t v = per_dev[dev].load(std::memory_order_relaxed);
    if (!v) {
        int major = 0, minor = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
        v = major == 7 && minor == 0 ? 2 : 1;
        per_dev[dev].store(v, std::memory_order_relaxed);
    }
    return v == 2;
#endif
}

#include "fused_gr_device.cuh"

// Per-device dynamic smem opt-in and token-chunk capacity for down kernels.
int down_chunk(bool staged, int* tile_out, GrReadDevice device) {
    static std::atomic<int8_t> attr[64]{};
    static std::atomic<int> chunk[64]{};
    static std::atomic<int> chunk_staged[64]{};
    static std::atomic<int> tile[64]{};
    int dev = 0;
    (void) device.get(dev);
    if (dev < 0 || dev >= 64) {
        if (tile_out != nullptr) *tile_out = N;
        return kFusedGrMaxT;
    }
    if (!attr[dev].load(std::memory_order_acquire)) {
        int optin = 0;
        cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
        optin = strata::smem_optin_of(optin);
#if defined(__HIPCC__)
#if defined(STRATA_HIP_GFX906)
        const bool small_tile = false;
#else
        const bool small_tile = true;
#endif
#else
        int cc_maj = 0, cc_min = 0;
        cudaDeviceGetAttribute(&cc_maj, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&cc_min, cudaDevAttrComputeCapabilityMinor, dev);
        const bool small_tile = strata::cc_of(cc_maj, cc_min) == 75;
#endif
        const int tv = small_tile ? (N / 2) : N;
        tile[dev].store(tv, std::memory_order_relaxed);
        int want = (int) (kFusedGrMaxT * tv * sizeof(float));
        if (optin > 0 && want > optin) want = optin;
        if (small_tile) {
            cudaFuncSetAttribute(gr_down_multi_kernel<(N / 2)>, cudaFuncAttributeMaxDynamicSharedMemorySize, want);
            cudaFuncSetAttribute(gr_down_multi_kernel<(N / 2), kFusedGrMaxT, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, want);
            cudaFuncSetAttribute(gr_down_multi_kernel<(N / 2), 4, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, want);
        } else {
            cudaFuncSetAttribute(gr_down_multi_kernel<N>, cudaFuncAttributeMaxDynamicSharedMemorySize, want);
            cudaFuncSetAttribute(gr_down_multi_kernel<N, kFusedGrMaxT, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, want);
            cudaFuncSetAttribute(gr_down_multi_kernel<N, 4, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, want);
        }
        auto set_staged_attr = [&](auto kernel, int max_t) {
            int ws = (int) (2 * max_t * H_TILE * sizeof(float));
            if (optin > 0 && ws > optin) ws = optin;
            if (ws > 48 * 1024)
                cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, ws);
            cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        };
        set_staged_attr(gr_down_staged_kernel<1, true>, 1);
        set_staged_attr(gr_down_staged_kernel<2, true>, 2);
        set_staged_attr(gr_down_staged_kernel<3, true>, 3);
        set_staged_attr(gr_down_staged_kernel<4, true>, 4);
        set_staged_attr(gr_down_staged_kernel<5, true>, 5);
        set_staged_attr(gr_down_staged_kernel<6, true>, 6);
        set_staged_attr(gr_down_staged_kernel<4, false>, 4);
        set_staged_attr(gr_down_staged_kernel<kFusedGrMaxT, false>, kFusedGrMaxT);
        cudaGetLastError();
#if defined(__HIPCC__)
        const int usable = optin > 0 ? optin : 48 * 1024;
#else
        int cc = 0, per_block = 0;
        cudaDeviceGetAttribute(&cc, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&per_block, cudaDevAttrMaxSharedMemoryPerBlock, dev);
        cc = strata::cc_major_of(cc);
        const int usable = (cc >= 7 && optin > 0) ? optin : per_block;
#endif
        const int capacity = usable / (int) (tv * sizeof(float));
        chunk[dev].store(capacity < 1 ? 1 : (capacity > kFusedGrMaxT ? kFusedGrMaxT : capacity), std::memory_order_relaxed);
        const int capacity_staged = usable / (int) (2 * H_TILE * sizeof(float));
        chunk_staged[dev].store(capacity_staged < 1 ? 1 : (capacity_staged > kFusedGrMaxT ? kFusedGrMaxT : capacity_staged), std::memory_order_relaxed);
        attr[dev].store(1, std::memory_order_release);
    }
    const int tv = tile[dev].load(std::memory_order_relaxed);
    if (tile_out != nullptr) *tile_out = tv ? tv : N;
    const int ret = (staged ? chunk_staged[dev] : chunk[dev]).load(std::memory_order_relaxed);
    return ret > 0 ? ret : 1;
}

// The multi read as `variant` (kHcPlain, kHcSplit or kHcStaged): the norm, the down projection in launches of as
// many tokens as fit the card, the up projection; the profile's stamps after the norm and after the down projection.
// kHcPlain is the default read exactly as before (never main's opt-in STRATA_GR_V3 path, which fused_gr_read_multi
// takes first).
#if STRATA_GR_FAST_BUILD
__global__ void __launch_bounds__(THREADS, 2) gr_norm_fast_kernel(GrMulti m);   // below, with the AMD fast path
__global__ void __launch_bounds__(THREADS, 2) gr_up_fast_kernel(GrMulti m);
}  // namespace
static bool gr_fast();
namespace {
#endif
// STRATA_GR_DOWN_MAX4=1 (opt-in): launches of up to 4 tokens hold 4 tokens' sums per thread instead of kFusedGrMaxT (the
// same bits; checked bitwise on the 5070 for 0.1.40). Default off: a 10-pair interleaved decode A/B on the RTX 5070 (Q2_0,
// default config) did not show the +2.8-3.5% of bench #832 (medians 0.97-0.99 of the off arm).
bool gr_down_max4() {
    static std::atomic<int> cached{-2};
    int v = cached.load(std::memory_order_relaxed);
    if (v == -2) {
        v = fgr_env_bool_tri("STRATA_GR_DOWN_MAX4");
        cached.store(v, std::memory_order_relaxed);
    }
    return v == 1;
}

// the split norm with registers (gr_norm_split_fast_kernel): on by default on gfx11/gfx12; CUDA opt-in (measured on sm_70 only);
// STRATA_GR_NORM_FAST=0 / 1 forces it off / on
bool norm_fast_on(GrReadDevice device) {
    static std::atomic<int> env_cache{-2};
    int env = env_cache.load(std::memory_order_relaxed);
    if (env == -2) {
        env = fgr_env_bool_tri("STRATA_GR_NORM_FAST");
        env_cache.store(env, std::memory_order_relaxed);
    }
#if defined(__HIPCC__)
    if (env >= 0) return env != 0;
    static std::atomic<int8_t> per_dev[64]{};   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (!device.get(dev) || dev < 0 || dev >= 64) return false;
    int8_t v = per_dev[dev].load(std::memory_order_acquire);
    if (!v) {
        cudaDeviceProp p;
        v = cudaGetDeviceProperties(&p, dev) == cudaSuccess &&
            (strata::kernels::gfx_arch_is_gfx12(p.gcnArchName) || strata::kernels::gfx_arch_is_gfx11_wmma(p.gcnArchName)) ? 2 : 1;
        per_dev[dev].store(v, std::memory_order_release);
    }
    return v == 2;
#else
    (void) device;
    // CUDA: opt-in with STRATA_GR_NORM_FAST=1 (measured on sm_70 only)
    return env == 1;
#endif
}

// STRATA_QFUSE_HC_LOCAL=0 puts the atomic-tail up kernel back under STRATA_QFUSE_HC (default: the 32-column kernel)
bool qfuse_hc_local() {
    static std::atomic<int> cached{-2};
    int v = cached.load(std::memory_order_relaxed);
    if (v == -2) {
        v = fgr_env_bool_tri("STRATA_QFUSE_HC_LOCAL");
        cached.store(v, std::memory_order_relaxed);
    }
    return v != 0;
}

// STRATA_GFX11_HC_SUPERFUSE: unified gfx1101 Wave32 fused HC + direct block_q8_1 producer.
// Default ON on gfx1101 via lock-free std::atomic + std::strtol parser (fgr_env_bool_tri).
bool hc_gfx11_superfuse_env_enabled(GrReadDevice device = {}) {
    static std::atomic<int> env_cache{-2};
    int env = env_cache.load(std::memory_order_relaxed);
    if (env == -2) {
        env = fgr_env_bool_tri("STRATA_GFX11_HC_SUPERFUSE");
        env_cache.store(env, std::memory_order_relaxed);
    }
    if (env >= 0) return env != 0;
#if defined(__HIPCC__)
    static std::atomic<int8_t> per_dev[64]{};   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (!device.get(dev) || dev < 0 || dev >= 64) return false;
    int8_t v = per_dev[dev].load(std::memory_order_acquire);
    if (!v) {
        cudaDeviceProp p;
        const bool ok = cudaGetDeviceProperties(&p, dev) == cudaSuccess;
        if (!ok) (void) cudaGetLastError();
        v = (ok && strata::kernels::gfx_arch_is(p.gcnArchName, "gfx1101")) ? 2 : 1;
        per_dev[dev].store(v, std::memory_order_release);
    }
    return v == 2;
#else
    (void) device;
    return false;
#endif
}

// gfx1101 Wave32 fused HC up + direct block_q8_1 producer (32 columns per CTA = 1 full block_q8_1 per token).
// Emits block_q8_1 directly from LDS/registers without q8_cnt atomics or FP32 global memory roundtrip.
template <int MAX_T = kFusedGrMaxT, bool EXACT_T = false>
__global__ void __launch_bounds__(THREADS, 2) gr_up_gfx11_wave32_q81_kernel(GrMulti m, bool use_packed, bool mall_hot) {
    constexpr int SF_COLS = 32;
    __shared__ __align__(16) float lo[MAX_T][LR];
    __shared__ __align__(16) float g[MAX_T][HC][SF_COLS + 1];
    __shared__ __align__(16) float mixed_s[MAX_T][SF_COLS + 1];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int T = EXACT_T ? MAX_T : m.T;
    const int d0 = blockIdx.x * SF_COLS;
    const uint16_t* up_base = (use_packed && m.a[0].wave32_layout != nullptr && m.a[0].wave32_layout->packed_up != nullptr)
                                  ? m.a[0].wave32_layout->packed_up
                                  : m.a[0].w_up;
    gr_stage_lo_vec4<THREADS>(m, lo, T, t);
    gr_lds_barrier();
    constexpr int RPW_SF = (HC * SF_COLS) / WARPS;   // 16 rows per warp
#pragma unroll 1
    for (int qq = 0; qq < RPW_SF; ++qq) {
        const int r = warp + qq * WARPS;
        const int c = r / SF_COLS, dd = r - c * SF_COLS, i = c * N + d0 + dd;
        const uint4* w4 = reinterpret_cast<const uint4*>(up_base + (size_t) i * LR);
        constexpr int NQ_UP = LR / 8;
        float acc[MAX_T];
#pragma unroll
        for (int k = 0; k < MAX_T; ++k) acc[k] = 0.0f;
#pragma unroll
        for (int q = lane; q < NQ_UP; q += 32) {
            const uint4 wv = mall_hot ? __ldg(w4 + q) : gr_ldw_nt_u4(w4 + q);
            const Bf16x8 wu = unpack8(wv);
#pragma unroll
            for (int k = 0; k < MAX_T; ++k) {
                if (EXACT_T || k < T) acc[k] += dot8u_ptr(wu, &lo[k][q * 8]);
            }
        }
        float mine = 0.0f;
#pragma unroll
        for (int k = 0; k < MAX_T; ++k) {
            if (EXACT_T || k < T) {
                const float s = warp_sum(acc[k]);
                if (lane == k) mine = s;
            }
        }
        if (lane < T) {
            const FusedGrArgs& a = m.a[lane];
            float rv = a.R[i];
            if (a.apply) {
                rv = fmaf(a.bo_prev[d0 + dd], 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC), rv);
                a.R_out[i] = rv;
            }
            const float x = rv * a.w_norm[i] * a.rs[c];
            g[lane][c][dd] = x * sigmoidf_(mine);
        }
    }
    gr_lds_barrier();
    for (int i = t; i < T * SF_COLS; i += THREADS) {
        const int k = i / SF_COLS, col = i - k * SF_COLS;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) sum += g[k][c][col];
        const float v = sum / (float) HC;
        mixed_s[k][col] = v;
        if (!(m.a[k].skip_fp32_mixed_write && m.a[k].q8_mixed != nullptr)) {
            m.a[k].mixed[d0 + col] = v;
        }
    }
    gr_lds_barrier();
    if (m.a[0].q8_mixed != nullptr && warp < T) {
        const float xi = mixed_s[warp][lane];
        const float amax = warp_max(fabsf(xi)), sum = warp_sum(xi);
        const float d = q8_1_finite(q81_div(amax, 127.0f));
        const int8_t qv = q8_1_quant(xi, d, amax);
        GrQ81* y = reinterpret_cast<GrQ81*>(m.a[warp].q8_mixed) + d0 / 32;
        y->qs[lane] = qv;
        if (lane == 0) y->ds = q8_1_ds(d, sum);
    }
}
// Turing: gr_up75_kernel for 3+ tokens (bitwise gr_up_multi_kernel; fused_gr_bench cold on an RTX 2080 Ti, up incl. a
// stamp: T 3 27.3 -> 24.6 us, T 4 33.2 -> 28.7, T 6 46.6 -> 36.6); STRATA_GR_UP75=0 / 1 forces it off / on
bool up75_on() {
    if (LR != 320 && LR != 256) return false;   // 320 (Flash-Next) or 256 (q4_lite)
    static std::atomic<int> env_cache{-2};
    int env = env_cache.load(std::memory_order_relaxed);
    if (env == -2) {
        env = fgr_env_bool_tri("STRATA_GR_UP75");
        env_cache.store(env, std::memory_order_relaxed);
    }
    if (env >= 0) return env != 0;
#if defined(__HIPCC__)
    return false;   // default OFF on HIP; STRATA_GR_UP75=1 opts in on gfx1101
#else
    static std::atomic<int8_t> per_dev[64]{};   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    int8_t v = per_dev[dev].load(std::memory_order_relaxed);
    if (!v) {
        int major = 0, minor = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
        v = strata::sm75_default(major, minor) || strata::sm12x_default(major, minor, strata::kGb10GrUp75) ? 2 : 1;
        per_dev[dev].store(v, std::memory_order_relaxed);
    }
    return v == 2;
#endif
}
// sm_75 / a 12.0 card: the staged down kernel's tokens per block (gridDim.y = ct / tg), 0 = one block row for all of them.
// STRATA_GR_DOWN_TG=n forces n where it divides the launch (0 = off).
int down_tg(int ct) {
#if defined(__HIPCC__)
    (void) ct;
    return 0;
#else
    if (ct < 2) return 0;
    static std::atomic<int> env_cache{-2};
    int env = env_cache.load(std::memory_order_relaxed);
    if (env == -2) {
        env = fgr_env_int("STRATA_GR_DOWN_TG", -1);
        env_cache.store(env, std::memory_order_relaxed);
    }
    if (env >= 0) return env > 0 && env <= 3 && ct % env == 0 ? env : 0;
    static std::atomic<int8_t> per_dev[64]{};   // 0 unknown, 1 no, 2 sm_75, 3 sm_120 80+ SMs, 4 smaller sm_120
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return 0;
    int8_t v = per_dev[dev].load(std::memory_order_relaxed);
    if (!v) {
        int major = 0, minor = 0, sms = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        v = strata::sm75_default(major, minor) ? 2 : strata::sm12x_default(major, minor, strata::kGb10GrDownTg) ? (sms >= 80 ? 3 : 4) : 1;
        per_dev[dev].store(v, std::memory_order_relaxed);
    }
    if (v == 3) return ct >= 2 ? 1 : 0;
    if (v == 4) return ct % 2 == 0 ? 2 : 0;
    return v == 2 && (ct == 4 || ct == 6) ? 2 : 0;
#endif
}
// STRATA_GR_R2 (v3 read, 5..8-token launches; default 2): 0 = the generic kernels as before, 1 / 2 / 4 = the exact-T kernels with that many down
// rows per warp (the same dots in the same order, so the same bits; fewer blocks stage the same activations less often)
static int gr_r2() {
    static std::atomic<int> cached{-2};
    int v = cached.load(std::memory_order_relaxed);
    if (v == -2) {
        const int raw = fgr_env_int("STRATA_GR_R2", 2);
        v = (raw == 1 || raw == 2 || raw == 4) ? raw : 0;
        cached.store(v, std::memory_order_relaxed);
    }
    return v;
}

#if !defined(__HIPCC__)
// ---- STRATA_GR_V70=1 (opt-in, Volta sm_70 only): the token-split read.  On a V100 the default read keeps one warp
// per row for all of a window's tokens: 41 blocks of 8 rows for the down projection (half of the 80 SMs idle) and
// the activations staged by a plain copy (sm_70 has no cp.async), so each extra token adds ~4-5 us of latency-bound
// work.  Here a warp owns one (row, token) pair instead - the down read is 324 blocks of T warps (one row, warp k =
// token k), the up read N/2 blocks of 2 columns x HC streams x T tokens with 8 threads a (row, token).  Every value is
// computed with exactly the default kernels' operations in their order: the down lane L sums the chunks L + 32 q in
// ascending q (acc += the chunk's 8-FMA dot) and the xor butterfly, as gr_down_staged / gr_down_multi do; the up's
// group of 8 does gr_up_fast_kernel's old lanes j, j+8, j+16, j+24 and the tail chunk 32 + j with the same xor8 tree;
// the epilogues are theirs.  Only who computes what changes: more warps in flight, the T warps of a row reading its
// weights through L1.  The norm is the variant's own (plain / split / split-fast).  Not taken with Q8 weights
// (STRATA_HC_REQ8 / HC_Q8) or the q8_1 tail (STRATA_QFUSE).  fused_gr_check compares it bit for bit with the default
// read at 1-8 tokens on the card and turns it off there if any output differs.  Compiled for the shape it was
// written for (LR 320: the tail chunk 32 + j, HC 4) and for sm_70 device code only; any other build or card keeps the
// default read.
constexpr int V70_UC = 2;   // up: columns a block
constexpr bool kV70Shape = LR == 320 && HC == 4 && (D / 8) % 32 == 0 && N % V70_UC == 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 700
#define STRATA_GR_V70_DEVICE 0   // device code for another architecture: empty kernels the host never launches
#else
#define STRATA_GR_V70_DEVICE 1
#endif
__device__ __forceinline__ float v70_xor8(float v) {
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
template <int T>
__global__ void __launch_bounds__(32 * T) gr_down_ts_kernel(GrMulti m) {
    static_assert(T >= 1 && T <= kFusedGrMaxT, "one warp a token");
#if STRATA_GR_V70_DEVICE
    if constexpr (kV70Shape) {
        constexpr int NQ = D / 8 / 32;                               // chunks of 8 a lane: 40 in Flash-Next
        constexpr int BQ = NQ % 20 == 0 ? 20 : (NQ % 16 == 0 ? 16 : (NQ % 8 == 0 ? 8 : 1));
        const int lane = threadIdx.x & 31, k = threadIdx.x >> 5, row = blockIdx.x;
        const bool inj = row >= LR;                                  // launched only when w_inject is set
        const uint16_t* wrow = inj ? m.a[0].w_inject + (size_t) (row - LR) * D : m.a[0].w_down + (size_t) row * D;
        const uint4* w4 = reinterpret_cast<const uint4*>(wrow);
        const float4* x4 = reinterpret_cast<const float4*>(m.xn + (size_t) k * D);
        float acc = 0.0f;
#pragma unroll
        for (int q0 = 0; q0 < NQ; q0 += BQ) {
            uint4 w[BQ];
#pragma unroll
            for (int b = 0; b < BQ; ++b) w[b] = __ldg(w4 + lane + 32 * (q0 + b));
#pragma unroll
            for (int b = 0; b < BQ; ++b) {
                const int j = lane + 32 * (q0 + b);
                acc += dot8v(w[b], __ldg(x4 + 2 * j), __ldg(x4 + 2 * j + 1));
            }
        }
        const float s = warp_sum(acc);
        if (lane != 0) return;
        if (inj) {
            m.a[k].inject_out[row - LR] = s;
        } else {
            const float x = s / (float) HC;
            m.a[k].lo[row] = x / (1.0f + __expf(-x));
        }
    }
#endif
}
template <int T>
__global__ void __launch_bounds__(32 * V70_UC * T) gr_up_ts_kernel(GrMulti m) {
    static_assert(T >= 1 && T <= kFusedGrMaxT, "8 threads a (row, token)");
    static_assert(HC == 4, "32 UC T threads = HC x UC x T groups of 8");
#if STRATA_GR_V70_DEVICE
    if constexpr (kV70Shape) {   // LR 320: chunks 0..31 in 4 steps of 8, the tail chunk 32 + j (as gr_up_fast_kernel)
        constexpr int UC = V70_UC, NT = 32 * UC * T;
        static_assert(UC == 2, "V70_UC bit-shift geometry");
        __shared__ __align__(16) float lo[T][LR];
        __shared__ __align__(16) float g[T][HC][UC];
        const int t = threadIdx.x, j = t & 7, grp = t >> 3;
        const int k = grp % T, r = grp / T, c = r >> 1, dd = r & 1, d0 = blockIdx.x * UC, i = c * N + d0 + dd;
        const FusedGrArgs& a = m.a[k];
        const uint4* w4 = reinterpret_cast<const uint4*>(m.a[0].w_up + (size_t) i * LR);
        uint4 w[5];
#pragma unroll
        for (int q = 0; q < 4; ++q) w[q] = __ldg(w4 + j + 8 * q);
        w[4] = __ldg(w4 + 32 + j);
        const bool apply = a.apply;
        float rv = 0.0f, wn = 0.0f, rsc = 0.0f, bo = 0.0f, ip = 0.0f;
        if (j == 0) {
            rv = a.R[i];
            wn = a.w_norm[i];
            rsc = a.rs[c];
            if (apply) { bo = a.bo_prev[d0 + dd]; ip = a.inj_prev[c]; }
        }
        for (int x = t; x < T * LR; x += NT) lo[x / LR][x % LR] = m.a[x / LR].lo[x % LR];
        __syncthreads();
        const float* l = lo[k];
        const float p0 = dot8(w[0], l + j * 8) + dot8(w[4], l + (32 + j) * 8);   // old lane j and its tail chunk
        const float p1 = dot8(w[1], l + (j + 8) * 8);
        const float p2 = dot8(w[2], l + (j + 16) * 8);
        const float p3 = dot8(w[3], l + (j + 24) * 8);
        const float mine = v70_xor8((p0 + p2) + (p1 + p3));
        if (j == 0) {
            float x0 = rv;
            if (apply) {
                x0 = fmaf(bo, 2.0f * sigmoidf_(ip / (float) HC), x0);
                a.R_out[i] = x0;
            }
            const float x = x0 * wn * rsc;
            g[k][c][dd] = x * sigmoidf_(mine);
        }
        __syncthreads();
        for (int x = t; x < T * UC; x += NT) {
            const int kk = x >> 1, col = x & 1;
            float s = 0.0f;
#pragma unroll
            for (int cc = 0; cc < HC; ++cc) s += g[kk][cc][col];
            m.a[kk].mixed[d0 + col] = s / (float) HC;
        }
    }
#endif
}
// per device: fused_gr_check's verdict on the token-split read (0 = not checked, 1 = differs: off, 2 = bitwise)
std::atomic<int> g_v70_ok[64];
// STRATA_GR_V70=1 asked for, the build has the kernels and the current card is Volta (fused_gr_check's question)
bool gr_v70_wanted() {
    if constexpr (!kV70Shape) {
        return false;
    } else {
        static std::atomic<int> env_cache{-2};
        int env = env_cache.load(std::memory_order_relaxed);
        if (env == -2) {
            env = fgr_env_bool_tri("STRATA_GR_V70");
            env_cache.store(env, std::memory_order_relaxed);
        }
        return (env == 1) && cur_dev_volta();
    }
}
bool gr_v70_on() {
    if (!gr_v70_wanted()) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    return g_v70_ok[dev].load(std::memory_order_relaxed) != 1;   // unchecked (a bench) or checked bitwise
}
template <int T>
void launch_v70_t(const GrMulti& m, cudaStream_t st, unsigned long long* stamp_buf, int stamp_i0) {
    const unsigned rows = (unsigned) (LR + (m.a[0].w_inject != nullptr ? HC : 0));
    gr_down_ts_kernel<T><<<rows, 32 * T, 0, st>>>(m);
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
    gr_up_ts_kernel<T><<<N / V70_UC, 32 * V70_UC * T, 0, st>>>(m);
}
// false (nothing launched) for a token count the kernels are not instantiated for
bool launch_v70(const GrMulti& m, cudaStream_t st, unsigned long long* stamp_buf, int stamp_i0) {
    static_assert(kFusedGrMaxT == 8, "launch_v70 instantiates T = 1..8");
    if constexpr (!kV70Shape) {
        (void) m; (void) st; (void) stamp_buf; (void) stamp_i0;
        return false;
    } else {
        switch (m.T) {
            case 1: launch_v70_t<1>(m, st, stamp_buf, stamp_i0); return true;
            case 2: launch_v70_t<2>(m, st, stamp_buf, stamp_i0); return true;
            case 3: launch_v70_t<3>(m, st, stamp_buf, stamp_i0); return true;
            case 4: launch_v70_t<4>(m, st, stamp_buf, stamp_i0); return true;
            case 5: launch_v70_t<5>(m, st, stamp_buf, stamp_i0); return true;
            case 6: launch_v70_t<6>(m, st, stamp_buf, stamp_i0); return true;
            case 7: launch_v70_t<7>(m, st, stamp_buf, stamp_i0); return true;
            case 8: launch_v70_t<8>(m, st, stamp_buf, stamp_i0); return true;
            default: return false;
        }
    }
}
#endif
// v70 = false: never the STRATA_GR_V70 read (fused_gr_selftest's default-read sets)
void launch_multi(const GrMulti& m, int variant, cudaStream_t st, unsigned long long* stamp_buf, int stamp_i0,
                  bool v70 = true, GrReadDevice device = {}) {
    const int n_tok = m.T;
    const bool q8w = m.a[0].s_down != nullptr;   // STRATA_HC_REQ8: w_down / w_up hold int8 codes
#if STRATA_GR_FAST_BUILD
    // gfx906: the latency-hidden norm/up (STRATA_GR_FAST=0: off) - the same sums in the same order as the kernels
    // they replace (gr_parity checks the multi-token read against single-token calls bitwise)
    const bool fast = gr_fast();
    if (variant >= kHcSplit) {
        if (norm_fast_on(device)) gr_norm_split_fast_kernel<<<dim3((unsigned) n_tok, HC), THREADS, 0, st>>>(m);
        else gr_norm_split_kernel<<<dim3((unsigned) n_tok, HC), THREADS, 0, st>>>(m);
    } else if (fast) gr_norm_fast_kernel<<<n_tok, THREADS, 0, st>>>(m);
    else gr_norm_multi_kernel<<<n_tok, THREADS, 0, st>>>(m);
#else
    if (variant >= kHcSplit) {
        if (norm_fast_on(device)) gr_norm_split_fast_kernel<<<dim3((unsigned) n_tok, HC), THREADS, 0, st>>>(m);
        else gr_norm_split_kernel<<<dim3((unsigned) n_tok, HC), THREADS, 0, st>>>(m);
    } else gr_norm_multi_kernel<<<n_tok, THREADS, 0, st>>>(m);
#endif
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
#if !defined(__HIPCC__)
    // STRATA_GR_V70=1 (Volta, opt-in): the token-split down and up reads above, bitwise the plain / split / staged kernels
    if (v70 && !q8w && m.a[0].q8_mixed == nullptr && gr_v70_on() && launch_v70(m, st, stamp_buf, stamp_i0)) {
        // BW-MEASURE: var 30 = the token-split read (as the stream-split read counts 20 + split), n_in = N, n_out = LR
        strata::dispatch::kernel(strata::dispatch::kHc, 30, 0, N, LR, n_tok);
        return;
    }
#else
    (void) v70;
#endif
    // STRATA_HC_Q8: the staged down kernel reads bf16 only, so Q8 weights take split's down kernel (the plain one)
    const bool staged = variant >= kHcStaged && m.a[0].s_down == nullptr;
    int tv = N;
    const int chunk_tok = down_chunk(staged, &tv, device);
    // BW-MEASURE: the hyper-connection read's form: var = layout variant (0 plain, 1 split, 2 staged), type = 1 for Q8 weights, n_in = down tile,
    // n_out = tokens a down launch, ncols = tokens
    strata::dispatch::kernel(strata::dispatch::kHc, variant, m.a[0].s_down != nullptr ? 1 : 0, tv, chunk_tok, n_tok);
    const size_t per_tok = (staged ? (size_t) 2 * H_TILE : (size_t) tv) * sizeof(float);
    static std::atomic<int> no_multi_cache{-2};
    int no_multi_val = no_multi_cache.load(std::memory_order_relaxed);
    if (no_multi_val == -2) {
        no_multi_val = fgr_env_bool_tri("STRATA_NO_MULTI_GR");
        no_multi_cache.store(no_multi_val, std::memory_order_relaxed);
    }
    const bool no_multi_gr = no_multi_val == 1;
    const bool exact_t = !no_multi_gr;
    const bool down_max4 = gr_down_max4();
    auto dispatch_exact_t6 = [](int t_val, bool exact, auto&& fn) {
        switch (exact ? t_val : kFusedGrMaxT) {
            case 1:  fn(std::integral_constant<int, 1>{}, std::true_type{}); break;
            case 2:  fn(std::integral_constant<int, 2>{}, std::true_type{}); break;
            case 3:  fn(std::integral_constant<int, 3>{}, std::true_type{}); break;
            case 4:  fn(std::integral_constant<int, 4>{}, std::true_type{}); break;
            case 5:  fn(std::integral_constant<int, 5>{}, std::true_type{}); break;
            case 6:  fn(std::integral_constant<int, 6>{}, std::true_type{}); break;
            default: fn(std::integral_constant<int, kFusedGrMaxT>{}, std::false_type{}); break;
        }
    };
    for (int c0 = 0; c0 < n_tok; c0 += chunk_tok) {
        const int ct = n_tok - c0 < chunk_tok ? n_tok - c0 : chunk_tok;
        GrMulti c{};
        if (ct == n_tok) {
            c = m;
        } else {
            c.xn = m.xn + (size_t) c0 * D;
            c.T = ct;
            for (int k = 0; k < ct; ++k) c.a[k] = m.a[c0 + k];
        }
        const size_t smem = (size_t) ct * per_tok;
        // #443, STRATA_GR_DOWN_MAX4: launches of up to 4 tokens hold 4 tokens' sums per thread instead of
        // kFusedGrMaxT - the same tile, block size, accumulation order and plain/split/staged path, so the same bits
        const bool max4 = ct <= 4 && down_max4;
        if (staged) {
            // #783 PR-g (stuchapin909): a launch of exactly ct <= 6 tokens is its own instantiation, the loop bounds
            // are compile-time (the same sums in the same order); STRATA_NO_MULTI_GR=1 keeps the generic kernels
            const int tg = down_tg(ct);
            if (exact_t && tg > 0 && tg < ct) {
                const dim3 grid(DOWN_BLOCKS + 1, (unsigned) (ct / tg));
                const size_t sm_g = (size_t) tg * per_tok;
                if (tg == 1) gr_down_staged_kernel<1, true><<<grid, THREADS, sm_g, st>>>(c);
                else if (tg == 2) gr_down_staged_kernel<2, true><<<grid, THREADS, sm_g, st>>>(c);
                else gr_down_staged_kernel<3, true><<<grid, THREADS, sm_g, st>>>(c);
            } else if (exact_t && ct >= 1 && ct <= 6) {
                dispatch_exact_t6(ct, true, [&](auto tk, auto ex) {
                    gr_down_staged_kernel<decltype(tk)::value, decltype(ex)::value><<<DOWN_BLOCKS + 1, THREADS, smem, st>>>(c);
                });
            } else if (max4) gr_down_staged_kernel<4><<<DOWN_BLOCKS + 1, THREADS, smem, st>>>(c);
            else gr_down_staged_kernel<><<<DOWN_BLOCKS + 1, THREADS, smem, st>>>(c);
        } else if (tv == (N / 2)) {
            if (q8w) {   // STRATA_HC_REQ8
                if (max4) gr_down_multi_kernel<(N / 2), 4, true><<<DOWN_BLOCKS + 1, THREADS, smem, st>>>(c);
                else gr_down_multi_kernel<(N / 2), kFusedGrMaxT, true><<<DOWN_BLOCKS + 1, THREADS, smem, st>>>(c);
            } else if (max4) gr_down_multi_kernel<(N / 2), 4><<<DOWN_BLOCKS + 1, THREADS, smem, st>>>(c);
            else gr_down_multi_kernel<(N / 2)><<<DOWN_BLOCKS + 1, THREADS, smem, st>>>(c);
        } else {
            if (q8w) {   // STRATA_HC_REQ8
                if (max4) gr_down_multi_kernel<N, 4, true><<<DOWN_BLOCKS + 1, THREADS, smem, st>>>(c);
                else gr_down_multi_kernel<N, kFusedGrMaxT, true><<<DOWN_BLOCKS + 1, THREADS, smem, st>>>(c);
            } else if (max4) gr_down_multi_kernel<N, 4><<<DOWN_BLOCKS + 1, THREADS, smem, st>>>(c);
            else gr_down_multi_kernel<N><<<DOWN_BLOCKS + 1, THREADS, smem, st>>>(c);
        }
    }
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
    // 149-cuda: the wide up read (test arm; STRATA_GR_UP_WIDE=1).  The q8_1 tail of S26 needs the 16-column
    // blocks, so the wide kernel is only used when no q8_1 image is written.
    if (!q8w && m.a[0].q8_mixed == nullptr && gr_up_wide_on()) {
        dispatch_exact_t6(n_tok, exact_t, [&](auto tk, auto ex) {
            gr_up_wide_kernel<decltype(tk)::value, decltype(ex)::value><<<UPW_BLOCKS, THREADS, 0, st>>>(m);
        });
    } else
#if STRATA_GR_FAST_BUILD
    if (fast && !q8w) gr_up_fast_kernel<<<UPM_BLOCKS, THREADS, 0, st>>>(m);
    else
#endif
#if !STRATA_GR_FAST_BUILD
    if (!q8w && m.a[0].q8_mixed != nullptr && hc_gfx11_superfuse_env_enabled(device)) {
        const HcWave32LayoutDesc* desc = m.a[0].wave32_layout;
        const bool use_packed = desc != nullptr && desc->is_wave32_coalesced();
        const bool mall_hot = desc != nullptr && desc->mall_hint == HcMallResidencyHint::MallResidentHot;
        dispatch_exact_t6(n_tok, exact_t, [&](auto tk, auto ex) {
            gr_up_gfx11_wave32_q81_kernel<decltype(tk)::value, decltype(ex)::value><<<N / 32, THREADS, 0, st>>>(m, use_packed, mall_hot);
        });
        return;
    }
    if (!q8w && m.a[0].q8_mixed != nullptr && qfuse_hc_local()) {
        dispatch_exact_t6(n_tok, exact_t, [&](auto tk, auto ex) {
            gr_up_q32_kernel<decltype(tk)::value, decltype(ex)::value><<<Q32_BLOCKS, Q32_THREADS, 0, st>>>(m);
        });
        return;
    }
#endif
    if (q8w) {   // STRATA_HC_REQ8: the up kernel on int8 rows
        dispatch_exact_t6(n_tok, exact_t, [&](auto tk, auto ex) {
            gr_up_multi_kernel<decltype(tk)::value, decltype(ex)::value, true><<<UPM_BLOCKS, THREADS, 0, st>>>(m);
        });
    } else if (n_tok >= 3 && up75_on()) {   // T 1-2: gr_up_multi_kernel is as fast or faster (fused_gr_bench, cold)
        dispatch_exact_t6(n_tok, exact_t, [&](auto tk, auto ex) {
            constexpr int TK = decltype(tk)::value;
            constexpr bool EX = decltype(ex)::value;
            if constexpr (!EX || TK >= 3) gr_up75_kernel<TK, EX><<<UPM_BLOCKS, THREADS, 0, st>>>(m);
        });
    } else {
        dispatch_exact_t6(n_tok, exact_t, [&](auto tk, auto ex) {
            gr_up_multi_kernel<decltype(tk)::value, decltype(ex)::value><<<UPM_BLOCKS, THREADS, 0, st>>>(m);
        });
    }
}

/// STRATA_HC_SPLIT: unset or 2 = the newest the check accepts (staged), 1 = at most split, 0 = the plain read
int env_variant() {
    static std::atomic<int> cached{0};
    int v = cached.load(std::memory_order_relaxed);
    if (v != 0) return v;
    const char* e = std::getenv("STRATA_HC_SPLIT");
    if (e == nullptr || e[0] == '\0') v = kHcStaged;
    else if (e[0] == '0' && e[1] == '\0') v = kHcPlain;
    else if (e[0] == '1' && e[1] == '\0') v = kHcSplit;
    else if (e[0] == '2' && e[1] == '\0') v = kHcStaged;
    else if (fgr_env_bool_tri("STRATA_HC_SPLIT") == 0) v = kHcPlain;
    else if (e[0] == '1') v = kHcSplit;
    else v = kHcStaged;
    cached.store(v, std::memory_order_relaxed);
    return v;
}

// per device: the variant `fused_gr_check` chose (0 = not checked yet)
std::atomic<int> g_variant[64];


#if STRATA_GR_FAST_BUILD
// ---- AMD fast path (STRATA_GR_FAST, default 1; 0 = the old kernels): the same arithmetic per value in the same order, latency
// hidden.  gr_norm: one block per token (as before) but a thread's 10 float4 of R / bo / w_norm are loaded
// before any is used, and xn stays in registers until rs is known (was: store, then re-read the 40 KB).
// gr_up: a warp's 8 rows of w_up and their epilogue inputs are loaded before the dots (was: one row's load chain
// after another).
constexpr int NQ = D / (THREADS * 4);   // 10 float4 per thread
static_assert(D % (THREADS * 4) == 0, "whole float4 per thread");
__global__ void __launch_bounds__(THREADS, 2) gr_norm_fast_kernel(GrMulti m) {
    __shared__ __align__(16) float part[WARPS][HC];
    __shared__ __align__(16) float s_rs[HC];
    const FusedGrArgs& a = m.a[blockIdx.x];
    float* xn = m.xn + (size_t) blockIdx.x * D;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    float gw[HC];
#pragma unroll
    for (int c = 0; c < HC; ++c) gw[c] = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
    float4 r[NQ], g[NQ];
#pragma unroll
    for (int k = 0; k < NQ; ++k) {
        const int i = t * 4 + k * THREADS * 4;
        r[k] = *reinterpret_cast<const float4*>(a.R + i);
        g[k] = *reinterpret_cast<const float4*>(a.w_norm + i);
    }
    if (a.apply) {
#pragma unroll
        for (int k = 0; k < NQ; ++k) {
            const int i = t * 4 + k * THREADS * 4, c = i / N, d = i - c * N;
            const float4 b = *reinterpret_cast<const float4*>(a.bo_prev + d);
            r[k].x = fmaf(b.x, gw[c], r[k].x); r[k].y = fmaf(b.y, gw[c], r[k].y);
            r[k].z = fmaf(b.z, gw[c], r[k].z); r[k].w = fmaf(b.w, gw[c], r[k].w);
        }
    }
    float ss[HC] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int k = 0; k < NQ; ++k) {
        const int i = t * 4 + k * THREADS * 4, c = i / N;
        const float sq = r[k].x * r[k].x + r[k].y * r[k].y + r[k].z * r[k].z + r[k].w * r[k].w;
#pragma unroll
        for (int cc = 0; cc < HC; ++cc) if (cc == c) ss[cc] += sq;
        r[k] = make_float4(r[k].x * g[k].x, r[k].y * g[k].y, r[k].z * g[k].z, r[k].w * g[k].w);
    }
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        const float v = warp_sum(ss[c]);
        if (lane == 0) part[warp][c] = v;
    }
    gr_lds_barrier();
    if (t < HC) {
        float s = 0.0f;
        for (int w = 0; w < WARPS; ++w) s += part[w][t];
        s_rs[t] = rsqrtf(s / (float) N + a.eps);
        a.rs[t] = s_rs[t];
    }
    gr_lds_barrier();
#pragma unroll
    for (int k = 0; k < NQ; ++k) {
        const int i = t * 4 + k * THREADS * 4;
        const float sr = s_rs[i / N];
        *reinterpret_cast<float4*>(xn + i) = make_float4(r[k].x * sr, r[k].y * sr, r[k].z * sr, r[k].w * sr);
    }
}
// gr_up: 8 lanes per row instead of a 32-lane warp.  Lane j holds the old lanes j, j+8, j+16, j+24 (and chunk
// 32+j, the old lane j's second chunk): the xor tree's stages 16 and 8 are its own adds (a + b == b + a), stages
// 4, 2, 1 are shuffles inside the 8 - the same tree, bitwise the same sum, 3 shuffles a token instead of 5 and no
// idle lanes on the tail chunks.  A block's 64 rows are 2 passes of 32 groups, their weights loaded up front.
__device__ __forceinline__ float xor8(float v) {
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    v += strata::core::wave32_shfl_xor_f32_sum<4>(v);
    v += strata::core::wave32_shfl_xor_f32_sum<2>(v);
    return v + strata::core::wave32_shfl_xor_f32_sum<1>(v);
#elif defined(__HIPCC__)
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) v += __shfl_xor(v, o, 64);
    return v;
#else
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
#endif
}
__global__ void __launch_bounds__(THREADS, 2) gr_up_fast_kernel(GrMulti m) {
    __shared__ __align__(16) float lo[kFusedGrMaxT][LR];
    __shared__ __align__(16) float g[kFusedGrMaxT][HC][UPM_COLS + 1];
    const int t = threadIdx.x, j = t & 7, grp = t >> 3;
    const int T = m.T;
    const int d0 = blockIdx.x * UPM_COLS;
    static_assert(LR % 64 == 0 && LR >= 256 && LR <= 512 && UPM_COLS == 16 && HC * UPM_COLS == 64 && THREADS == 256, "geometry");
    constexpr int TM = (LR / 8 - 32) / 8;   // 8-chunk tails past the first 32 chunks: 0 (LR 256), 1 (320, Flash-Next), 2 (384), 4 (512)
    uint4 w[2][4 + TM + (TM == 0)];
    float rv[2] = {0.0f, 0.0f}, wn[2] = {0.0f, 0.0f}, rsc[2] = {0.0f, 0.0f}, bo[2] = {0.0f, 0.0f}, ip[2] = {0.0f, 0.0f};
    const bool apply = j < T && m.a[j < T ? j : 0].apply;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int r = grp + 32 * p, c = r >> 4, dd = r & 15, i = c * N + d0 + dd;
        const uint4* w4 = reinterpret_cast<const uint4*>(m.a[0].w_up + (size_t) i * LR);
#pragma unroll
        for (int q = 0; q < 4; ++q) w[p][q] = gr_ldw_nt_u4(w4 + j + 8 * q);
#pragma unroll
        for (int mm = 0; mm < TM; ++mm) w[p][4 + mm] = gr_ldw_nt_u4(w4 + 32 + j + 8 * mm);
        if (j < T) {
            const FusedGrArgs& a = m.a[j];
            rv[p] = a.R[i];
            wn[p] = a.w_norm[i];
            rsc[p] = a.rs[c];
            if (apply) { bo[p] = a.bo_prev[d0 + dd]; ip[p] = a.inj_prev[c]; }
        }
    }
    gr_stage_lo_vec4<THREADS>(m, lo, T, t);
    gr_lds_barrier();
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int r = grp + 32 * p, c = r >> 4, dd = r & 15, i = c * N + d0 + dd;
        float mine = 0.0f;
#pragma unroll
        for (int k = 0; k < kFusedGrMaxT; ++k) {
            if (k >= T) break;
            const float* l = lo[k];
            // old lane j + 8 m: its chunk, then (when the row has a tail chunk 32 + j + 8 m) the tail's dot added to it
            float p0, p1, p2, p3;
            if constexpr (TM == 1) {   // Flash-Next: the expressions this replaced (device code unchanged)
                p0 = dot8(w[p][0], l + j * 8) + dot8(w[p][4], l + (32 + j) * 8);   // old lane j
                p1 = dot8(w[p][1], l + (j + 8) * 8);                               // old lane j + 8
                p2 = dot8(w[p][2], l + (j + 16) * 8);                              // old lane j + 16
                p3 = dot8(w[p][3], l + (j + 24) * 8);                              // old lane j + 24
            } else {
                float pq[4];
#pragma unroll
                for (int mm = 0; mm < 4; ++mm) {
                    pq[mm] = dot8(w[p][mm], l + (j + 8 * mm) * 8);
                    if (mm < TM) pq[mm] += dot8(w[p][4 + mm], l + (32 + j + 8 * mm) * 8);
                }
                p0 = pq[0]; p1 = pq[1]; p2 = pq[2]; p3 = pq[3];
            }
            const float s = xor8((p0 + p2) + (p1 + p3));   // stage 16: (j, j+16), (j+8, j+24); stage 8; then 4, 2, 1
            if (j == k) mine = s;
        }
        if (j < T) {
            float x0 = rv[p];
            if (apply) {
                x0 = fmaf(bo[p], 2.0f * sigmoidf_(ip[p] / (float) HC), x0);
                m.a[j].R_out[i] = x0;
            }
            const float x = x0 * wn[p] * rsc[p];
            g[j][c][dd] = x * sigmoidf_(mine);
        }
    }
    gr_lds_barrier();
    for (int i = t; i < T * UPM_COLS; i += THREADS) {
        const int k = i >> 4, col = i & 15;
        float s = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) s += g[k][c][col];
        m.a[k].mixed[d0 + col] = s / (float) HC;
    }
    if (m.a[0].q8_mixed != nullptr) gr_q8_tail(m, d0);   // S26 STRATA_QFUSE, as gr_up_multi_kernel
}
#endif

#if defined(STRATA_HIP_GFX906)
// ---- AMD: `gr_down_multi` split along K.  The CUDA kernel is one warp per row of w_down (320 + 4 rows), 41
// blocks: on a 60-CU gfx906 that left most of the card idle and read the 6.5 MB matrix at ~100 GB/s.  Here a block
// is 8 wavefronts = 8 rows of one K-slice of 2048 (the slice of every token's xn staged in LDS once), 41 x 5
// blocks, and a second kernel adds the 5 slice sums in a fixed order and runs the epilogue.  A token's result does
// not depend on how many tokens share the window (each column is reduced on its own).
constexpr int GS_SL = 2048;                   // K per slice
constexpr int GS_S = D / GS_SL;               // 5 slices
constexpr int GS_ROWS = LR + HC;              // 324: the down rows, then the inject rows
constexpr int GS_WAVES = 8;
static_assert(D % GS_SL == 0 && GS_SL == 64 * 8 * 4, "a lane takes 4 chunks of 8 per slice");
// the slice sums: a module-scope device array is per device by construction, and needs no allocation during a
// graph capture
__device__ float g_gr_part[GS_S * kFusedGrMaxT * GS_ROWS];
__global__ void __launch_bounds__(GS_WAVES * 64) gr_down_split_kernel(GrMulti m) {
    float* part = g_gr_part;
    extern __shared__ __align__(16) float tile[];   // [T][GS_SL]
    const int t = threadIdx.x, lane = t & 63, wave = t >> 6;
    const int T = m.T, sl = blockIdx.y;
    const bool inject_block = blockIdx.x == DOWN_BLOCKS;
    const int row = inject_block ? wave : blockIdx.x * GS_WAVES + wave;
    const bool active = !(inject_block && (m.a[0].w_inject == nullptr || wave >= HC));
    const uint16_t* wrow = (inject_block ? m.a[0].w_inject : m.a[0].w_down) + (size_t) (active ? row : 0) * D;
    const uint4* w4 = reinterpret_cast<const uint4*>(wrow) + sl * (GS_SL / 8);
    uint4 wv[4];
    if (active) {
#pragma unroll
        for (int q = 0; q < 4; ++q) wv[q] = __ldg(w4 + lane + 64 * q);
    }
    const float4* src4 = reinterpret_cast<const float4*>(m.xn);
    float4* tile4 = reinterpret_cast<float4*>(tile);
    for (int i = t; i < T * (GS_SL / 4); i += GS_WAVES * 64) {
        const int k = i >> 9, off = i & 511;
        tile4[i] = src4[(((size_t) k * D + (size_t) sl * GS_SL) >> 2) + off];
    }
    __syncthreads();
    if (!active) return;
    float acc[kFusedGrMaxT];
#pragma unroll
    for (int k = 0; k < kFusedGrMaxT; ++k) acc[k] = 0.0f;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int j = lane + 64 * q;
#pragma unroll
        for (int k = 0; k < kFusedGrMaxT; ++k)
            if (k < T) acc[k] += dot8(wv[q], tile + k * GS_SL + j * 8);
    }
#pragma unroll
    for (int k = 0; k < kFusedGrMaxT; ++k) {
        if (k >= T) break;
        float v = acc[k];
#pragma unroll
        for (int off = 32; off > 0; off >>= 1) v += __shfl_xor(v, off, 64);
        if (lane == 0) part[((size_t) sl * kFusedGrMaxT + k) * GS_ROWS + (inject_block ? LR + row : row)] = v;
    }
}
__global__ void __launch_bounds__(256) gr_down_finish_kernel(GrMulti m) {
    const float* part = g_gr_part;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int k = i / GS_ROWS, r = i - k * GS_ROWS;
    if (k >= m.T) return;
    const bool inject = r >= LR;
    if (inject && m.a[0].w_inject == nullptr) return;
    float s = 0.0f;
#pragma unroll
    for (int sl = 0; sl < GS_S; ++sl) s += part[((size_t) sl * kFusedGrMaxT + k) * GS_ROWS + r];
    if (inject) {
        m.a[k].inject_out[r - LR] = s;
    } else {
        const float x = s / (float) HC;
        m.a[k].lo[r] = x / (1.0f + __expf(-x));
    }
}

#endif
