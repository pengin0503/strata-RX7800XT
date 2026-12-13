// src/q4lite/q4_router.cu - single-token router in ONE launch: logits = gate . x (fp32 [E, D]), the shared-expert gate dot sigmoid input, then softmax + top-k + renormalise by the
// last block to finish (ticket counter, self-resetting: graph safe).  Replaces gemv_f32 + route_topk + gemv_f32 (3 launches, ~15 us) of the MoE layer.
// Also: gemv_f32_pair, two fp32 matrices of the same shape over the same x in one launch (the GDN a / b projections).
#include "q4_router.hpp"

#include <cstdint>
#include "q4_env.hpp"

namespace strata::q4lite::gpu {

namespace {

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
static __device__ __forceinline__ float q4_router_ldcg(const float* p) { return __builtin_nontemporal_load(p); }   // HIP has no __ldcg: a cache-global load
#else
static __device__ __forceinline__ float q4_router_ldcg(const float* p) { return __ldcg(p); }
#endif

__device__ __forceinline__ void router_lds_barrier() {
#if defined(STRATA_HIP_LDS_BARRIER)
    STRATA_HIP_LDS_BARRIER();
#elif defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__))
    asm volatile("s_wait_dscnt 0x0\n\ts_barrier_signal -1\n\ts_barrier_wait -1" ::: "memory");
#elif defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__))
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_waitcnt(0x7 | (0x3f << 10));  // lgkmcnt(0) only
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

#if defined(__HIPCC__) && (!defined(__AMDGCN_WAVEFRONT_SIZE) || __AMDGCN_WAVEFRONT_SIZE == 32) && \
    (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__))
#define STRATA_Q4_ROUTER_DPP_W32 1
#else
#define STRATA_Q4_ROUTER_DPP_W32 0
#endif

template <int M>
__device__ __forceinline__ float router_shfl_xor_f32(float v) {
#if STRATA_Q4_ROUTER_DPP_W32
    const int x = __float_as_int(v);
    if constexpr (M == 16) return __int_as_float(__builtin_amdgcn_permlanex16(x, x, 0x76543210u, 0xfedcba98u, false, false));
    else return __int_as_float(__builtin_amdgcn_mov_dpp(x, 0x160 | M, 0xF, 0xF, false));
#else
    return __shfl_xor_sync(0xFFFFFFFFu, v, M);
#endif
}

template <int M>
__device__ __forceinline__ int router_shfl_xor_i32(int v) {
#if STRATA_Q4_ROUTER_DPP_W32
    if constexpr (M == 16) return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, false, false);
    else return __builtin_amdgcn_mov_dpp(v, 0x160 | M, 0xF, 0xF, false);
#else
    return __shfl_xor_sync(0xFFFFFFFFu, v, M);
#endif
}

__device__ __forceinline__ float warp_sum(float v) {
    v += router_shfl_xor_f32<16>(v);
    v += router_shfl_xor_f32<8>(v);
    v += router_shfl_xor_f32<4>(v);
    v += router_shfl_xor_f32<2>(v);
    v += router_shfl_xor_f32<1>(v);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    v = fmaxf(v, router_shfl_xor_f32<16>(v));
    v = fmaxf(v, router_shfl_xor_f32<8>(v));
    v = fmaxf(v, router_shfl_xor_f32<4>(v));
    v = fmaxf(v, router_shfl_xor_f32<2>(v));
    v = fmaxf(v, router_shfl_xor_f32<1>(v));
    return v;
}

template <int M>
__device__ __forceinline__ void warp_argmax_step(float& mv, int& mi) {
    const float ov = router_shfl_xor_f32<M>(mv);
    const int oi = router_shfl_xor_i32<M>(mi);
    if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
}

__device__ __forceinline__ void warp_argmax(float& mv, int& mi) {
    warp_argmax_step<16>(mv, mi);
    warp_argmax_step<8>(mv, mi);
    warp_argmax_step<4>(mv, mi);
    warp_argmax_step<2>(mv, mi);
    warp_argmax_step<1>(mv, mi);
}

#if defined(__HIP_DEVICE_COMPILE__)
// One Wave32 owns one token. Keep the existing strided softmax reduction order.
// Each rank stays in its destination lane until the final coalesced stores.
__device__ __forceinline__ void wave_topk(float (&p)[8], int E, int top_k, int norm_topk,
                                          int lane, int* idx, float* weights, int32_t* s_idx_out = nullptr) {
#pragma unroll
    for (int i = 0; i < 8; ++i)
        if (32 * i + lane >= E) p[i] = -1.0f;

    float sum = 0.0f, weight = 0.0f;
    int id = 0;
    for (int k = 0; k < top_k; ++k) {
        float local = p[0];
#pragma unroll
        for (int i = 1; i < 8; ++i) local = fmaxf(local, p[i]);
        float best = warp_max(local);
        // Ties are ordered by expert ID, not lane. Reduce the first matching
        // ID in each lane, including when every probability rounded to zero.
        int winner = 0x7fffffff;
#pragma unroll
        for (int i = 7; i >= 0; --i)
            if (p[i] == best) winner = 32 * i + lane;
        winner = min(winner, router_shfl_xor_i32<16>(winner));
        winner = min(winner, router_shfl_xor_i32<8>(winner));
        winner = min(winner, router_shfl_xor_i32<4>(winner));
        winner = min(winner, router_shfl_xor_i32<2>(winner));
        winner = min(winner, router_shfl_xor_i32<1>(winner));
        if (best < 0.0f || winner >= E) { winner = 0; best = 0.0f; }
        if (lane == k) { id = winner; weight = best; }
        sum += best;
#pragma unroll
        for (int i = 0; i < 8; ++i)
            if (32 * i + lane == winner) p[i] = -1.0f;
    }
    if (lane < top_k) {
        idx[lane] = id;
        if (s_idx_out != nullptr) s_idx_out[lane] = id;
        weights[lane] = norm_topk && sum > 0.0f && isfinite(sum) ? weight / sum : weight;
    }
}
#endif

// dot of an fp32 row (D % 128 == 0) with x: lane l reads float4 chunks l, l + 32, ...
__device__ __forceinline__ float row_dot_f32(const float* __restrict__ w, const float* __restrict__ x, int D, int lane, bool fast) {
    float acc = 0.0f;
    if (fast && D == 2048) {   // STRATA_Q4_D_ROUTER (default on, =0 off): all 16 weight and 16 activation float4 loads in flight before the first use; the same arithmetic in the same order
#if defined(__HIP_DEVICE_COMPILE__)
        // Stage 4 float4 pairs per chunk (32 VGPRs live instead of 128) to avoid gfx1101 Wave32 VGPR spills while preserving exact FMA order.
#pragma unroll 1
        for (int base = 0; base < 16; base += 4) {
            float4 a[4], b[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                a[k] = reinterpret_cast<const float4*>(w)[lane + 32 * (base + k)];
                b[k] = reinterpret_cast<const float4*>(x)[lane + 32 * (base + k)];
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) acc += a[k].x * b[k].x + a[k].y * b[k].y + a[k].z * b[k].z + a[k].w * b[k].w;
        }
#else
        float4 a[16], b[16];
#pragma unroll
        for (int k = 0; k < 16; ++k) { a[k] = reinterpret_cast<const float4*>(w)[lane + 32 * k]; b[k] = reinterpret_cast<const float4*>(x)[lane + 32 * k]; }
#pragma unroll
        for (int k = 0; k < 16; ++k) acc += a[k].x * b[k].x + a[k].y * b[k].y + a[k].z * b[k].z + a[k].w * b[k].w;
#endif
        return warp_sum(acc);
    }
    for (int i = lane; i < D / 4; i += 32) {
        const float4 a = reinterpret_cast<const float4*>(w)[i], b = reinterpret_cast<const float4*>(x)[i];
        acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    return warp_sum(acc);
}

// grid E / 8 + 1 blocks of 256 threads (8 warps): warp (b, w) computes row b * 8 + w; the extra last block computes the shared-expert gate dot in its warp 0.
__global__ void __launch_bounds__(256, 4) k_router(const float* __restrict__ gate, const float* __restrict__ x, const float* __restrict__ sgw, int E, int D, int top_k, int norm_topk,
                                                   float* __restrict__ logits, float* __restrict__ sg, int* __restrict__ out_idx, float* __restrict__ out_w, unsigned int* __restrict__ ctr, bool fast) {
    __shared__ int is_last;
    const int tok = blockIdx.y;
    x += static_cast<size_t>(tok) * D;
    logits += static_cast<size_t>(tok) * E;
    sg += tok;
    out_idx += tok * top_k;
    out_w += tok * top_k;
    ctr += tok;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (blockIdx.x < E / 8) {
        const int row = blockIdx.x * 8 + warp;
        const float v = row_dot_f32(gate + static_cast<size_t>(row) * D, x, D, lane, fast);
        if (lane == 0) logits[row] = v;
    } else if (warp == 0) {
        const float v = row_dot_f32(sgw, x, D, lane, fast);
        if (lane == 0) *sg = v;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        is_last = (atomicAdd(ctr, 1u) == gridDim.x - 1) ? 1 : 0;
    }
    router_lds_barrier();
    if (!is_last) return;
    __threadfence();
    if (warp != 0) return;
    // softmax over E (E <= 256 -> 8 per lane), then top-k with the lowest index winning ties
    float p[8];
    float m = -INFINITY;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        p[i] = (i * 32 + lane < E) ? q4_router_ldcg(logits + i * 32 + lane) : -INFINITY;
        m = fmaxf(m, p[i]);
    }
    m = warp_max(m);
    float ssum = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) { const float lv = p[i]; p[i] = (i * 32 + lane < E && isfinite(lv) && isfinite(m)) ? expf(lv - m) : 0.0f; ssum += p[i]; }
    ssum = warp_sum(ssum);
#pragma unroll
    for (int i = 0; i < 8; ++i) { const float pv = (ssum > 0.0f && isfinite(ssum)) ? (p[i] / ssum) : 0.0f; p[i] = isfinite(pv) ? pv : 0.0f; }
#if defined(__HIP_DEVICE_COMPILE__)
    wave_topk(p, E, top_k, norm_topk, lane, out_idx, out_w);
    if (lane == 0) *ctr = 0;
#else
    float chosen[16];
    int cidx[16];
    float csum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        float bv = -1.0f;
        int bi = 0x7fffffff;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int e = i * 32 + lane;
            if (e < E && p[i] > bv) { bv = p[i]; bi = e; }
        }
        float mv = bv;
        int mi = bi;
        warp_argmax(mv, mi);
        if (mi < 0 || mi >= E || !isfinite(mv)) { mi = (k < E ? k : 0); mv = 0.0f; }
        chosen[k] = mv;
        cidx[k] = mi;
        csum += mv;
        if ((mi & 31) == lane) p[mi >> 5] = -1.0f;
    }
    if (lane == 0) {
        for (int k = 0; k < top_k; ++k) {
            out_idx[k] = cidx[k];
            out_w[k] = (norm_topk && csum > 0.0f && isfinite(csum)) ? (chosen[k] / csum) : chosen[k];
        }
        *ctr = 0;
    }
#endif
}

// rows_each rows of A then rows_each rows of B (both [rows_each, D] fp32) against the same x; out_a / out_b [rows_each].  grid (2 * rows_each + 7) / 8, 256 threads.
__global__ void __launch_bounds__(256, 4) k_gemv_pair(const float* __restrict__ A, const float* __restrict__ B, int rows_each, int D, const float* __restrict__ x, float* __restrict__ out_a, float* __restrict__ out_b, bool fast) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + warp;
    if (r >= 2 * rows_each) return;
    const int tok = blockIdx.y;
    const bool isb = r >= rows_each;
    const int row = isb ? r - rows_each : r;
    const float v = row_dot_f32((isb ? B : A) + static_cast<size_t>(row) * D, x + static_cast<size_t>(tok) * D, D, lane, fast);
    if (lane == 0) (isb ? out_b : out_a)[static_cast<size_t>(tok) * rows_each + row] = v;
}


// Wave AA (AA-9, upstream PR #8284): opt-in BF16 router & GDN a/b uint2 bit-shift unpack path.
// Default OFF (STRATA_Q4_BF16_ROUTER=1 to enable); ΔKLD = 0.0 (bit-identical to host BF16->FP32 widening),
// cuts router VRAM & decode bandwidth 2x. Preserves Wave Z's q4_router_ldcg and gfx1101 4-chunk staging.
inline bool bf16_router_enabled() {
    static const bool on = [] {
        return env_is_one("STRATA_Q4_BF16_ROUTER");
    }();
    return on;
}

__device__ __forceinline__ float row_dot_bf16(const uint16_t* __restrict__ w, const float* __restrict__ x, int D, int lane, bool fast) {
    float acc = 0.0f;
    if (fast && D == 2048) {
#if defined(__HIP_DEVICE_COMPILE__)
        // Stage 4 uint2/float4 pairs per chunk to avoid gfx1101 Wave32 VGPR spills while preserving exact FMA order.
#pragma unroll 1
        for (int base = 0; base < 16; base += 4) {
            uint2 a[4];
            float4 b[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                a[k] = reinterpret_cast<const uint2*>(w)[lane + 32 * (base + k)];
                b[k] = reinterpret_cast<const float4*>(x)[lane + 32 * (base + k)];
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float w0 = __uint_as_float((a[k].x & 0xFFFFu) << 16);
                const float w1 = __uint_as_float(a[k].x & 0xFFFF0000u);
                const float w2 = __uint_as_float((a[k].y & 0xFFFFu) << 16);
                const float w3 = __uint_as_float(a[k].y & 0xFFFF0000u);
                acc += w0 * b[k].x + w1 * b[k].y + w2 * b[k].z + w3 * b[k].w;
            }
        }
#else
        uint2 a[16];
        float4 b[16];
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            a[k] = reinterpret_cast<const uint2*>(w)[lane + 32 * k];
            b[k] = reinterpret_cast<const float4*>(x)[lane + 32 * k];
        }
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            const float w0 = __uint_as_float((a[k].x & 0xFFFFu) << 16);
            const float w1 = __uint_as_float(a[k].x & 0xFFFF0000u);
            const float w2 = __uint_as_float((a[k].y & 0xFFFFu) << 16);
            const float w3 = __uint_as_float(a[k].y & 0xFFFF0000u);
            acc += w0 * b[k].x + w1 * b[k].y + w2 * b[k].z + w3 * b[k].w;
        }
#endif
        return warp_sum(acc);
    }
    for (int i = lane; i < D / 4; i += 32) {
        const uint2 a = reinterpret_cast<const uint2*>(w)[i];
        const float4 b = reinterpret_cast<const float4*>(x)[i];
        const float w0 = __uint_as_float((a.x & 0xFFFFu) << 16);
        const float w1 = __uint_as_float(a.x & 0xFFFF0000u);
        const float w2 = __uint_as_float((a.y & 0xFFFFu) << 16);
        const float w3 = __uint_as_float(a.y & 0xFFFF0000u);
        acc += w0 * b.x + w1 * b.y + w2 * b.z + w3 * b.w;
    }
    return warp_sum(acc);
}

__global__ void __launch_bounds__(256, 4) k_router_bf16(const uint16_t* __restrict__ gate, const float* __restrict__ x, const uint16_t* __restrict__ sgw, int E, int D, int top_k, int norm_topk,
                                                        float* __restrict__ logits, float* __restrict__ sg, int* __restrict__ out_idx, float* __restrict__ out_w, unsigned int* __restrict__ ctr, bool fast) {
    __shared__ int is_last;
    const int tok = blockIdx.y;
    x += static_cast<size_t>(tok) * D;
    logits += static_cast<size_t>(tok) * E;
    sg += tok;
    out_idx += tok * top_k;
    out_w += tok * top_k;
    ctr += tok;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (blockIdx.x < E / 8) {
        const int row = blockIdx.x * 8 + warp;
        const float v = row_dot_bf16(gate + static_cast<size_t>(row) * D, x, D, lane, fast);
        if (lane == 0) logits[row] = v;
    } else if (warp == 0) {
        const float v = row_dot_bf16(sgw, x, D, lane, fast);
        if (lane == 0) *sg = v;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        is_last = (atomicAdd(ctr, 1u) == gridDim.x - 1) ? 1 : 0;
    }
    router_lds_barrier();
    if (!is_last) return;
    __threadfence();
    if (warp != 0) return;
    float p[8];
    float m = -INFINITY;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        p[i] = (i * 32 + lane < E) ? q4_router_ldcg(logits + i * 32 + lane) : -INFINITY;
        m = fmaxf(m, p[i]);
    }
    m = warp_max(m);
    float ssum = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) { const float lv = p[i]; p[i] = (i * 32 + lane < E && isfinite(lv) && isfinite(m)) ? expf(lv - m) : 0.0f; ssum += p[i]; }
    ssum = warp_sum(ssum);
#pragma unroll
    for (int i = 0; i < 8; ++i) { const float pv = (ssum > 0.0f && isfinite(ssum)) ? (p[i] / ssum) : 0.0f; p[i] = isfinite(pv) ? pv : 0.0f; }
#if defined(__HIP_DEVICE_COMPILE__)
    wave_topk(p, E, top_k, norm_topk, lane, out_idx, out_w);
    if (lane == 0) *ctr = 0;
#else
    float chosen[16];
    int cidx[16];
    float csum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        float bv = -1.0f;
        int bi = 0x7fffffff;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int e = i * 32 + lane;
            if (e < E && p[i] > bv) { bv = p[i]; bi = e; }
        }
        float mv = bv;
        int mi = bi;
        warp_argmax(mv, mi);
        if (mi < 0 || mi >= E || !isfinite(mv)) { mi = (k < E ? k : 0); mv = 0.0f; }
        chosen[k] = mv;
        cidx[k] = mi;
        csum += mv;
        if ((mi & 31) == lane) p[mi >> 5] = -1.0f;
    }
    if (lane == 0) {
        for (int k = 0; k < top_k; ++k) {
            out_idx[k] = cidx[k];
            out_w[k] = (norm_topk && csum > 0.0f && isfinite(csum)) ? (chosen[k] / csum) : chosen[k];
        }
        *ctr = 0;
    }
#endif
}

__global__ void __launch_bounds__(256, 4) k_gemv_pair_bf16(const uint16_t* __restrict__ A, const uint16_t* __restrict__ B, int rows_each, int D, const float* __restrict__ x, float* __restrict__ out_a, float* __restrict__ out_b, bool fast) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + warp;
    if (r >= 2 * rows_each) return;
    const int tok = blockIdx.y;
    const bool isb = r >= rows_each;
    const int row = isb ? r - rows_each : r;
    const float v = row_dot_bf16((isb ? B : A) + static_cast<size_t>(row) * D, x + static_cast<size_t>(tok) * D, D, lane, fast);
    if (lane == 0) (isb ? out_b : out_a)[static_cast<size_t>(tok) * rows_each + row] = v;
}

template <int NT>
__global__ void __launch_bounds__(128, 4) k_gemv_bf16(const uint16_t* __restrict__ W, int rows, int D, const float* __restrict__ x, int N, float* __restrict__ out) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    const int t0 = blockIdx.y * NT;
    if (row >= rows) return;
    const uint16_t* wr = W + static_cast<size_t>(row) * D;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    for (int i = lane; i < D / 4; i += 32) {
        const uint2 a = reinterpret_cast<const uint2*>(wr)[i];
        const float w0 = __uint_as_float((a.x & 0xFFFFu) << 16);
        const float w1 = __uint_as_float(a.x & 0xFFFF0000u);
        const float w2 = __uint_as_float((a.y & 0xFFFFu) << 16);
        const float w3 = __uint_as_float(a.y & 0xFFFF0000u);
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t0 + t < N) {
                const float4 b = reinterpret_cast<const float4*>(x + static_cast<size_t>(t0 + t) * D)[i];
                acc[t] += w0 * b.x + w1 * b.y + w2 * b.z + w3 * b.w;
            }
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        acc[t] = warp_sum(acc[t]);
        if (lane == 0 && t0 + t < N) out[static_cast<size_t>(t0 + t) * rows + row] = acc[t];
    }
}

template <int NT, int NR>
__global__ void __launch_bounds__(128, 4) k_gemv_bf16_rows(const uint16_t* __restrict__ W, int rows, int D, const float* __restrict__ x, int N, float* __restrict__ out) {
    const int row0 = (blockIdx.x * 4 + (threadIdx.x >> 5)) * NR;
    if (row0 >= rows) return;
    const int lane = threadIdx.x & 31, t0 = blockIdx.y * NT;
    float acc[NR][NT];
#pragma unroll
    for (int r = 0; r < NR; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[r][t] = 0.0f;
    const uint2* wr[NR];
#pragma unroll
    for (int r = 0; r < NR; ++r) wr[r] = reinterpret_cast<const uint2*>(W + static_cast<size_t>(min(row0 + r, rows - 1)) * D);
    for (int i = lane; i < (D >> 2); i += 32) {
        float w0[NR], w1[NR], w2[NR], w3[NR];
#pragma unroll
        for (int r = 0; r < NR; ++r) {
            const uint2 a = wr[r][i];
            w0[r] = __uint_as_float((a.x & 0xFFFFu) << 16);
            w1[r] = __uint_as_float(a.x & 0xFFFF0000u);
            w2[r] = __uint_as_float((a.y & 0xFFFFu) << 16);
            w3[r] = __uint_as_float(a.y & 0xFFFF0000u);
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t0 + t >= N) break;
            const float4 b = reinterpret_cast<const float4*>(x + static_cast<size_t>(t0 + t) * D)[i];
#pragma unroll
            for (int r = 0; r < NR; ++r) acc[r][t] += w0[r] * b.x + w1[r] * b.y + w2[r] * b.z + w3[r] * b.w;
        }
    }
#pragma unroll
    for (int r = 0; r < NR; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            acc[r][t] = warp_sum(acc[r][t]);
            if (lane == 0 && row0 + r < rows && t0 + t < N) out[static_cast<size_t>(t0 + t) * rows + row0 + r] = acc[r][t];
        }
}

}  // namespace

bool router_fused_ok(int E, int D, int top_k, int N) { return E % 8 == 0 && E <= 256 && D % 128 == 0 && top_k <= 16 && N >= 1 && N <= 16; }   // one ticket per token row (ctr[tok]): the engine allocates 32

struct alignas(16) RouterDedupGroup {
    int32_t eid;
    uint8_t count;
    uint8_t pad;
    uint8_t slots[5];
    uint8_t toks[5];
};
static_assert(sizeof(RouterDedupGroup) == 16, "RouterDedupGroup must match Mix1DedupGroup");

template <int NT>
__global__ void __launch_bounds__(256, 2) k_router_n(const float* __restrict__ gate, const float* __restrict__ x, const float* __restrict__ sgw, int E, int D, int top_k, int norm_topk,
                                                     float* __restrict__ logits, float* __restrict__ sg, int* __restrict__ out_idx, float* __restrict__ out_w, unsigned int* __restrict__ ctr,
                                                     void* __restrict__ dedup_plan) {
    __shared__ int is_last;
    __shared__ int32_t s_ids[64];
    __shared__ uint8_t s_rep[64];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;
    if (blockIdx.x < static_cast<unsigned>(E / 8)) {
        const int row = static_cast<int>(blockIdx.x) * 8 + warp;
        const float4* wp = reinterpret_cast<const float4*>(gate + static_cast<size_t>(row) * D);
        float acc[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
        for (int i = lane; i < D / 4; i += 32) {
            const float4 a = wp[i];
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float4 b = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * D)[i];
                acc[t] += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
            }
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float v = warp_sum(acc[t]);
            if (lane == 0) logits[static_cast<size_t>(t) * E + row] = v;
        }
    } else if (warp == 0) {
        const float4* wp = reinterpret_cast<const float4*>(sgw);
        float acc[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
        for (int i = lane; i < D / 4; i += 32) {
            const float4 a = wp[i];
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float4 b = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * D)[i];
                acc[t] += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
            }
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float v = warp_sum(acc[t]);
            if (lane == 0) sg[t] = v;
        }
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        is_last = (atomicAdd(ctr, 1u) == gridDim.x - 1) ? 1 : 0;
    }
    router_lds_barrier();
    if (!is_last) return;
    __threadfence();
    if (warp < NT) {
        const int tok = warp;
        const float* ltok = logits + static_cast<size_t>(tok) * E;
        int* oidx = out_idx + tok * top_k;
        float* ow = out_w + tok * top_k;
        float p[8];
        float m = -INFINITY;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            p[i] = (i * 32 + lane < E) ? q4_router_ldcg(ltok + i * 32 + lane) : -INFINITY;
            m = fmaxf(m, p[i]);
        }
        m = warp_max(m);
        float ssum = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) { const float lv = p[i]; p[i] = (i * 32 + lane < E && isfinite(lv) && isfinite(m)) ? expf(lv - m) : 0.0f; ssum += p[i]; }
        ssum = warp_sum(ssum);
#pragma unroll
        for (int i = 0; i < 8; ++i) { const float pv = (ssum > 0.0f && isfinite(ssum)) ? (p[i] / ssum) : 0.0f; p[i] = isfinite(pv) ? pv : 0.0f; }
#if defined(__HIP_DEVICE_COMPILE__)
        int32_t* s_dst = (dedup_plan != nullptr && tok * top_k + top_k <= 40) ? (s_ids + tok * top_k) : nullptr;
        wave_topk(p, E, top_k, norm_topk, lane, oidx, ow, s_dst);
        if (tok == 0 && lane == 0) *ctr = 0;
#else
        float chosen[16];
        int cidx[16];
        float csum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            float bv = -1.0f;
            int bi = 0x7fffffff;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int e = i * 32 + lane;
                if (e < E && p[i] > bv) { bv = p[i]; bi = e; }
            }
            float mv = bv;
            int mi = bi;
            warp_argmax(mv, mi);
            if (mi < 0 || mi >= E || !isfinite(mv)) { mi = (k < E ? k : 0); mv = 0.0f; }
            chosen[k] = mv;
            cidx[k] = mi;
            csum += mv;
            if ((mi & 31) == lane) p[mi >> 5] = -1.0f;
        }
        if (lane == 0) {
            for (int k = 0; k < top_k; ++k) {
                oidx[k] = cidx[k];
                ow[k] = (norm_topk && csum > 0.0f && isfinite(csum)) ? (chosen[k] / csum) : chosen[k];
                if (dedup_plan != nullptr && tok * top_k + k < 40) {
                    s_ids[tok * top_k + k] = cidx[k];
                }
            }
            if (tok == 0) *ctr = 0;
        }
#endif
    }
    if (dedup_plan != nullptr) {
        const int M = min(NT * top_k, 40);
        if (tid < 64 && tid >= M) s_ids[tid] = -1;
        router_lds_barrier();
        if (tid < 64) {
            const int32_t my_eid = (tid < M) ? s_ids[tid] : -1;
            bool is_rep = (tid < M && my_eid >= 0);
            if (is_rep) {
                for (int j = 0; j < tid; ++j) {
                    if (s_ids[j] == my_eid) {
                        is_rep = false;
                        break;
                    }
                }
            }
            s_rep[tid] = is_rep ? 1 : 0;
            // All 64 threads participate before reading s_rep; rest of block waits at barrier below.
        }
        router_lds_barrier();
        if (tid < M) {
            const int32_t my_eid = s_ids[tid];
            const bool is_rep = (s_rep[tid] != 0);
            int n_uniq = 0;
            int g = 0;
            for (int j = 0; j < M; ++j) {
                if (j < tid) g += s_rep[j];
                n_uniq += s_rep[j];
            }
            RouterDedupGroup* groups = reinterpret_cast<RouterDedupGroup*>(dedup_plan);
            if (is_rep) {
                RouterDedupGroup grp{};
                grp.eid = my_eid;
                uint8_t cnt = 0;
                for (int j = tid; j < M; ++j) {
                    if (s_ids[j] == my_eid && cnt < 5) {
                        grp.slots[cnt] = static_cast<uint8_t>(j);
                        grp.toks[cnt] = static_cast<uint8_t>(j / top_k);
                        ++cnt;
                    }
                }
                grp.count = cnt;
                groups[g] = grp;
            }
            if (tid >= n_uniq) {
                RouterDedupGroup empty{};
                empty.eid = -1;
                empty.count = 0;
                groups[tid] = empty;
            }
        }
    }
}

template <int NT>
__global__ void __launch_bounds__(256, 2) k_router_bf16_n(const uint16_t* __restrict__ gate, const float* __restrict__ x, const uint16_t* __restrict__ sgw, int E, int D, int top_k, int norm_topk,
                                                          float* __restrict__ logits, float* __restrict__ sg, int* __restrict__ out_idx, float* __restrict__ out_w, unsigned int* __restrict__ ctr,
                                                          void* __restrict__ dedup_plan = nullptr) {
    __shared__ int is_last;
    __shared__ int32_t s_ids[64];
    __shared__ uint8_t s_rep[64];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;
    if (blockIdx.x < E / 8) {
        const int row = blockIdx.x * 8 + warp;
        const uint4* wp = reinterpret_cast<const uint4*>(gate + static_cast<size_t>(row) * D);
        float acc[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
        for (int i = lane; i < D / 8; i += 32) {
            const uint4 a = wp[i];
            const float w0 = __uint_as_float((a.x & 0xFFFFu) << 16);
            const float w1 = __uint_as_float(a.x & 0xFFFF0000u);
            const float w2 = __uint_as_float((a.y & 0xFFFFu) << 16);
            const float w3 = __uint_as_float(a.y & 0xFFFF0000u);
            const float w4 = __uint_as_float((a.z & 0xFFFFu) << 16);
            const float w5 = __uint_as_float(a.z & 0xFFFF0000u);
            const float w6 = __uint_as_float((a.w & 0xFFFFu) << 16);
            const float w7 = __uint_as_float(a.w & 0xFFFF0000u);
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float4* xp = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * D) + (i * 2);
                const float4 b0 = xp[0];
                const float4 b1 = xp[1];
                float s = fmaf(w0, b0.x, acc[t]);
                s = fmaf(w1, b0.y, s);
                s = fmaf(w2, b0.z, s);
                s = fmaf(w3, b0.w, s);
                s = fmaf(w4, b1.x, s);
                s = fmaf(w5, b1.y, s);
                s = fmaf(w6, b1.z, s);
                acc[t] = fmaf(w7, b1.w, s);
            }
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float v = warp_sum(acc[t]);
            if (lane == 0) logits[static_cast<size_t>(t) * E + row] = v;
        }
    } else if (warp == 0) {
        const uint4* wp = reinterpret_cast<const uint4*>(sgw);
        float acc[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
        for (int i = lane; i < D / 8; i += 32) {
            const uint4 a = wp[i];
            const float w0 = __uint_as_float((a.x & 0xFFFFu) << 16);
            const float w1 = __uint_as_float(a.x & 0xFFFF0000u);
            const float w2 = __uint_as_float((a.y & 0xFFFFu) << 16);
            const float w3 = __uint_as_float(a.y & 0xFFFF0000u);
            const float w4 = __uint_as_float((a.z & 0xFFFFu) << 16);
            const float w5 = __uint_as_float(a.z & 0xFFFF0000u);
            const float w6 = __uint_as_float((a.w & 0xFFFFu) << 16);
            const float w7 = __uint_as_float(a.w & 0xFFFF0000u);
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float4* xp = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * D) + (i * 2);
                const float4 b0 = xp[0];
                const float4 b1 = xp[1];
                float s = fmaf(w0, b0.x, acc[t]);
                s = fmaf(w1, b0.y, s);
                s = fmaf(w2, b0.z, s);
                s = fmaf(w3, b0.w, s);
                s = fmaf(w4, b1.x, s);
                s = fmaf(w5, b1.y, s);
                s = fmaf(w6, b1.z, s);
                acc[t] = fmaf(w7, b1.w, s);
            }
        }
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float v = warp_sum(acc[t]);
            if (lane == 0) sg[t] = v;
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        is_last = (atomicAdd(ctr, 1u) == gridDim.x - 1) ? 1 : 0;
    }
    router_lds_barrier();
    if (!is_last) return;
    __threadfence();
    if (warp < NT) {
        const int tok = warp;
        const float* ltok = logits + static_cast<size_t>(tok) * E;
        int* oidx = out_idx + tok * top_k;
        float* ow = out_w + tok * top_k;
        float p[8];
        float m = -INFINITY;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            p[i] = (i * 32 + lane < E) ? q4_router_ldcg(ltok + i * 32 + lane) : -INFINITY;
            m = fmaxf(m, p[i]);
        }
        m = warp_max(m);
        float ssum = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) { const float lv = p[i]; p[i] = (i * 32 + lane < E && isfinite(lv) && isfinite(m)) ? expf(lv - m) : 0.0f; ssum += p[i]; }
        ssum = warp_sum(ssum);
#pragma unroll
        for (int i = 0; i < 8; ++i) { const float pv = (ssum > 0.0f && isfinite(ssum)) ? (p[i] / ssum) : 0.0f; p[i] = isfinite(pv) ? pv : 0.0f; }
#if defined(__HIP_DEVICE_COMPILE__)
        wave_topk(p, E, top_k, norm_topk, lane, oidx, ow,
                  (dedup_plan != nullptr && tok * top_k + top_k <= 40) ? (s_ids + tok * top_k) : nullptr);
        if (tok == 0 && lane == 0) *ctr = 0;
#else
        float chosen[16];
        int cidx[16];
        float csum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            float bv = -1.0f;
            int bi = 0x7fffffff;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int e = i * 32 + lane;
                if (e < E && p[i] > bv) { bv = p[i]; bi = e; }
            }
            float mv = bv;
            int mi = bi;
            warp_argmax(mv, mi);
            if (mi < 0 || mi >= E || !isfinite(mv)) { mi = (k < E ? k : 0); mv = 0.0f; }
            chosen[k] = mv;
            cidx[k] = mi;
            csum += mv;
            if ((mi & 31) == lane) p[mi >> 5] = -1.0f;
        }
        if (lane == 0) {
            for (int k = 0; k < top_k; ++k) {
                oidx[k] = cidx[k];
                ow[k] = (norm_topk && csum > 0.0f && isfinite(csum)) ? (chosen[k] / csum) : chosen[k];
                if (dedup_plan != nullptr && tok * top_k + k < 40) {
                    s_ids[tok * top_k + k] = cidx[k];
                }
            }
            if (tok == 0) *ctr = 0;
        }
#endif
    }
    if (dedup_plan != nullptr) {
        const int M = min(NT * top_k, 40);
        if (tid < 64 && tid >= M) s_ids[tid] = -1;
        router_lds_barrier();
        if (tid < 64) {
            const int32_t my_eid = (tid < M) ? s_ids[tid] : -1;
            bool is_rep = (tid < M && my_eid >= 0);
            if (is_rep) {
                for (int j = 0; j < tid; ++j) {
                    if (s_ids[j] == my_eid) {
                        is_rep = false;
                        break;
                    }
                }
            }
            s_rep[tid] = is_rep ? 1 : 0;
        }
        router_lds_barrier();
        if (tid < M) {
            const int32_t my_eid = s_ids[tid];
            const bool is_rep = (s_rep[tid] != 0);
            int n_uniq = 0;
            int g = 0;
            for (int j = 0; j < M; ++j) {
                if (j < tid) g += s_rep[j];
                n_uniq += s_rep[j];
            }
            RouterDedupGroup* groups = reinterpret_cast<RouterDedupGroup*>(dedup_plan);
            if (is_rep) {
                RouterDedupGroup grp{};
                grp.eid = my_eid;
                uint8_t cnt = 0;
                for (int j = tid; j < M; ++j) {
                    if (s_ids[j] == my_eid && cnt < 5) {
                        grp.slots[cnt] = static_cast<uint8_t>(j);
                        grp.toks[cnt] = static_cast<uint8_t>(j / top_k);
                        ++cnt;
                    }
                }
                grp.count = cnt;
                groups[g] = grp;
            }
            if (tid >= n_uniq) {
                RouterDedupGroup empty{};
                empty.eid = -1;
                empty.count = 0;
                groups[tid] = empty;
            }
        }
    }
}

template <int NT>
__global__ void __launch_bounds__(256, 2) k_gemv_pair_n(const float* __restrict__ A, const float* __restrict__ B, int rows_each, int D, const float* __restrict__ x, float* __restrict__ out_a, float* __restrict__ out_b) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + warp;
    if (r >= 2 * rows_each) return;
    const bool isb = r >= rows_each;
    const int row = isb ? r - rows_each : r;
    const float4* wp = reinterpret_cast<const float4*>((isb ? B : A) + static_cast<size_t>(row) * D);
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    for (int i = lane; i < D / 4; i += 32) {
        const float4 a = wp[i];
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float4 b = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * D)[i];
            acc[t] += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
        }
    }
    float* dst = isb ? out_b : out_a;
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const float v = warp_sum(acc[t]);
        if (lane == 0) dst[static_cast<size_t>(t) * rows_each + row] = v;
    }
}

template <int NT>
__global__ void __launch_bounds__(256, 2) k_gemv_pair_bf16_n(const uint16_t* __restrict__ A, const uint16_t* __restrict__ B, int rows_each, int D, const float* __restrict__ x, float* __restrict__ out_a, float* __restrict__ out_b) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + warp;
    if (r >= 2 * rows_each) return;
    const bool isb = r >= rows_each;
    const int row = isb ? r - rows_each : r;
    const uint2* wp = reinterpret_cast<const uint2*>((isb ? B : A) + static_cast<size_t>(row) * D);
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    for (int i = lane; i < D / 4; i += 32) {
        const uint2 a = wp[i];
        const float w0 = __uint_as_float((a.x & 0xFFFFu) << 16);
        const float w1 = __uint_as_float(a.x & 0xFFFF0000u);
        const float w2 = __uint_as_float((a.y & 0xFFFFu) << 16);
        const float w3 = __uint_as_float(a.y & 0xFFFF0000u);
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float4 b = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * D)[i];
            acc[t] += w0 * b.x + w1 * b.y + w2 * b.z + w3 * b.w;
        }
    }
    float* dst = isb ? out_b : out_a;
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const float v = warp_sum(acc[t]);
        if (lane == 0) dst[static_cast<size_t>(t) * rows_each + row] = v;
    }
}

bool router_fused_builds_dedup_plan(int N, int top_k) {
    static const bool fast = env_default_on("STRATA_Q4_D_ROUTER");
    const bool router_n_opt_in = env_default_on("STRATA_Q4_ROUTER_N");
    return fast && router_n_opt_in && N >= 2 && N <= 8 && top_k > 0 && N * top_k <= 40;
}

void router_fused(const float* gate, const float* x, const float* sgw, int E, int D, int top_k, bool norm_topk, int N, float* logits, float* sg, int* idx, float* w, unsigned int* ctr, cudaStream_t s, void* dedup_plan) {
    static const bool fast = env_default_on("STRATA_Q4_D_ROUTER");
    const bool router_n_opt_in = env_default_on("STRATA_Q4_ROUTER_N");
    const int ntk = norm_topk ? 1 : 0;
    if (fast && router_n_opt_in) {
        const int gx = E / 8 + 1;
        switch (N) {
        case 2: k_router_n<2><<<gx, 256, 0, s>>>(gate, x, sgw, E, D, top_k, ntk, logits, sg, idx, w, ctr, dedup_plan); return;
        case 3: k_router_n<3><<<gx, 256, 0, s>>>(gate, x, sgw, E, D, top_k, ntk, logits, sg, idx, w, ctr, dedup_plan); return;
        case 4: k_router_n<4><<<gx, 256, 0, s>>>(gate, x, sgw, E, D, top_k, ntk, logits, sg, idx, w, ctr, dedup_plan); return;
        case 5: k_router_n<5><<<gx, 256, 0, s>>>(gate, x, sgw, E, D, top_k, ntk, logits, sg, idx, w, ctr, dedup_plan); return;
        case 6: k_router_n<6><<<gx, 256, 0, s>>>(gate, x, sgw, E, D, top_k, ntk, logits, sg, idx, w, ctr, dedup_plan); return;
        case 7: k_router_n<7><<<gx, 256, 0, s>>>(gate, x, sgw, E, D, top_k, ntk, logits, sg, idx, w, ctr, dedup_plan); return;
        case 8: k_router_n<8><<<gx, 256, 0, s>>>(gate, x, sgw, E, D, top_k, ntk, logits, sg, idx, w, ctr, dedup_plan); return;
        default: break;
        }
    }
    k_router<<<dim3(E / 8 + 1, N), 256, 0, s>>>(gate, x, sgw, E, D, top_k, ntk, logits, sg, idx, w, ctr, fast);
}

void gemv_f32_pair(const float* A, const float* B, int rows_each, int D, const float* x, int N, float* out_a, float* out_b, cudaStream_t s) {
    static const bool fast = env_default_on("STRATA_Q4_D_ROUTER");
    const bool router_n_opt_in = env_default_on("STRATA_Q4_ROUTER_N");
    const int gx = (2 * rows_each + 7) / 8;
    if (fast && router_n_opt_in) {
        switch (N) {
        case 2: k_gemv_pair_n<2><<<gx, 256, 0, s>>>(A, B, rows_each, D, x, out_a, out_b); return;
        case 3: k_gemv_pair_n<3><<<gx, 256, 0, s>>>(A, B, rows_each, D, x, out_a, out_b); return;
        case 4: k_gemv_pair_n<4><<<gx, 256, 0, s>>>(A, B, rows_each, D, x, out_a, out_b); return;
        case 5: k_gemv_pair_n<5><<<gx, 256, 0, s>>>(A, B, rows_each, D, x, out_a, out_b); return;
        case 6: k_gemv_pair_n<6><<<gx, 256, 0, s>>>(A, B, rows_each, D, x, out_a, out_b); return;
        case 7: k_gemv_pair_n<7><<<gx, 256, 0, s>>>(A, B, rows_each, D, x, out_a, out_b); return;
        case 8: k_gemv_pair_n<8><<<gx, 256, 0, s>>>(A, B, rows_each, D, x, out_a, out_b); return;
        default: break;
        }
    }
    k_gemv_pair<<<dim3(gx, N), 256, 0, s>>>(A, B, rows_each, D, x, out_a, out_b, fast);
}


bool router_bf16_enabled() { return bf16_router_enabled(); }

void router_fused_bf16(const uint16_t* gate, const float* x, const uint16_t* sgw, int E, int D, int top_k, bool norm_topk, int N, float* logits, float* sg, int* idx, float* w, unsigned int* ctr, cudaStream_t s, void* dedup_plan) {
    static const bool fast = env_default_on("STRATA_Q4_D_ROUTER");
    const bool router_n_opt_in = env_default_on("STRATA_Q4_ROUTER_N");
    const int ntk = norm_topk ? 1 : 0;
    void* dp = (dedup_plan != nullptr && N * top_k <= 40) ? dedup_plan : nullptr;
    if (fast && router_n_opt_in) {
        switch (N) {
        case 2: k_router_bf16_n<2><<<E / 8 + 1, 256, 0, s>>>(gate, x, sgw, E, D, top_k, ntk, logits, sg, idx, w, ctr, dp); return;
        case 3: k_router_bf16_n<3><<<E / 8 + 1, 256, 0, s>>>(gate, x, sgw, E, D, top_k, ntk, logits, sg, idx, w, ctr, dp); return;
        case 4: k_router_bf16_n<4><<<E / 8 + 1, 256, 0, s>>>(gate, x, sgw, E, D, top_k, ntk, logits, sg, idx, w, ctr, dp); return;
        case 5: k_router_bf16_n<5><<<E / 8 + 1, 256, 0, s>>>(gate, x, sgw, E, D, top_k, ntk, logits, sg, idx, w, ctr, dp); return;
        case 6: k_router_bf16_n<6><<<E / 8 + 1, 256, 0, s>>>(gate, x, sgw, E, D, top_k, ntk, logits, sg, idx, w, ctr, dp); return;
        case 7: k_router_bf16_n<7><<<E / 8 + 1, 256, 0, s>>>(gate, x, sgw, E, D, top_k, ntk, logits, sg, idx, w, ctr, dp); return;
        case 8: k_router_bf16_n<8><<<E / 8 + 1, 256, 0, s>>>(gate, x, sgw, E, D, top_k, ntk, logits, sg, idx, w, ctr, dp); return;
        default: break;
        }
    }
    k_router_bf16<<<dim3(E / 8 + 1, N), 256, 0, s>>>(gate, x, sgw, E, D, top_k, ntk, logits, sg, idx, w, ctr, fast);
}

void gemv_bf16_pair(const uint16_t* A, const uint16_t* B, int rows_each, int D, const float* x, int N, float* out_a, float* out_b, cudaStream_t s) {
    if (rows_each <= 0 || N <= 0) return;
    static const bool fast = env_default_on("STRATA_Q4_D_ROUTER");
    const bool router_n_opt_in = env_default_on("STRATA_Q4_ROUTER_N");
    const int gx = (2 * rows_each + 7) / 8;
    if (fast && router_n_opt_in) {
        switch (N) {
        case 2: k_gemv_pair_bf16_n<2><<<gx, 256, 0, s>>>(A, B, rows_each, D, x, out_a, out_b); return;
        case 3: k_gemv_pair_bf16_n<3><<<gx, 256, 0, s>>>(A, B, rows_each, D, x, out_a, out_b); return;
        case 4: k_gemv_pair_bf16_n<4><<<gx, 256, 0, s>>>(A, B, rows_each, D, x, out_a, out_b); return;
        case 5: k_gemv_pair_bf16_n<5><<<gx, 256, 0, s>>>(A, B, rows_each, D, x, out_a, out_b); return;
        case 6: k_gemv_pair_bf16_n<6><<<gx, 256, 0, s>>>(A, B, rows_each, D, x, out_a, out_b); return;
        case 7: k_gemv_pair_bf16_n<7><<<gx, 256, 0, s>>>(A, B, rows_each, D, x, out_a, out_b); return;
        case 8: k_gemv_pair_bf16_n<8><<<gx, 256, 0, s>>>(A, B, rows_each, D, x, out_a, out_b); return;
        default: break;
        }
    }
    k_gemv_pair_bf16<<<dim3(gx, N), 256, 0, s>>>(A, B, rows_each, D, x, out_a, out_b, fast);
}

void gemv_bf16(const uint16_t* W, int rows, int D, const float* x, int N, float* out, cudaStream_t s) {
    if (rows <= 0 || N <= 0) return;
    if (N <= 1) k_gemv_bf16<1><<<dim3((rows + 3) / 4, N), 128, 0, s>>>(W, rows, D, x, N, out);
    else if (N <= 4) k_gemv_bf16<4><<<dim3((rows + 3) / 4, (N + 3) / 4), 128, 0, s>>>(W, rows, D, x, N, out);
    else if (N >= 64 && rows % 4 == 0 && (D & 3) == 0) k_gemv_bf16_rows<8, 4><<<dim3((rows + 15) / 16, (N + 7) / 8), 128, 0, s>>>(W, rows, D, x, N, out);
    else k_gemv_bf16<8><<<dim3((rows + 3) / 4, (N + 7) / 8), 128, 0, s>>>(W, rows, D, x, N, out);
}

}  // namespace strata::q4lite::gpu
