// src/q4lite/q4_router.cu - single-token router in ONE launch: logits = gate . x (fp32/bf16 [E, D]), the shared-expert gate dot sigmoid input, then softmax + top-k + renormalise by the
// last block to finish (ticket counter, self-resetting: graph safe).  Replaces gemv_f32 + route_topk + gemv_f32 (3 launches, ~15 us) of the MoE layer.
// Also: gemv_f32_pair / gemv_bf16_pair, two matrices of the same shape over the same x in one launch (the GDN a / b projections).
#include "q4_router.hpp"
#include "strata/core/hip_wave32_primitives.cuh"

#include <atomic>
#include <cstdint>
#include "q4_env.hpp"

namespace strata::q4lite::gpu {

struct alignas(16) RouterDedupGroup {
    int32_t eid;
    uint8_t count;
    uint8_t pad;
    uint8_t slots[5];
    uint8_t toks[5];
};
static_assert(sizeof(RouterDedupGroup) == 16, "RouterDedupGroup must match Mix1DedupGroup");

namespace {

// Lock-free atomic env caches (zero per-layer std::getenv, zero static-const caching).
inline bool q4_router_env_cached(std::atomic<int>& slot, const char* name, bool default_on) {
    const int c = slot.load(std::memory_order_relaxed);
    if (c != 0) return c == 2;
    const bool v = default_on ? env_default_on(name) : env_is_one(name);
    slot.store(v ? 2 : 1, std::memory_order_relaxed);
    return v;
}

inline bool q4_router_env_d_router() {
    static std::atomic<int> cache{0};
    return q4_router_env_cached(cache, "STRATA_Q4_D_ROUTER", true);
}

inline bool q4_router_env_router_n() {
    static std::atomic<int> cache{0};
    return q4_router_env_cached(cache, "STRATA_Q4_ROUTER_N", true);
}

inline bool q4_router_env_bf16() {
    static std::atomic<int> cache{0};
    return q4_router_env_cached(cache, "STRATA_Q4_BF16_ROUTER", false);
}

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
static __device__ __forceinline__ float q4_router_ldcg(const float* p) { return __builtin_nontemporal_load(p); }   // HIP has no __ldcg: a cache-global load
#else
static __device__ __forceinline__ float q4_router_ldcg(const float* p) { return __ldcg(p); }
#endif

// Streaming non-temporal weight loads on AMD HIP (avoids polluting L0/L1/MALL so x stays hot across all E rows); bit-exact.
__device__ __forceinline__ float4 q4_router_nt_f4(const float4* p) {
#if defined(__HIP_PLATFORM_AMD__)
    using f32x4 = float __attribute__((ext_vector_type(4)));
    const f32x4 v = __builtin_nontemporal_load(reinterpret_cast<const f32x4*>(p));
    return make_float4(v[0], v[1], v[2], v[3]);
#else
    return *p;
#endif
}

__device__ __forceinline__ uint2 q4_router_nt_u2(const uint2* p) {
#if defined(__HIP_PLATFORM_AMD__)
    using u32x2 = uint32_t __attribute__((ext_vector_type(2)));
    const u32x2 v = __builtin_nontemporal_load(reinterpret_cast<const u32x2*>(p));
    return make_uint2(v[0], v[1]);
#else
    return *p;
#endif
}

__device__ __forceinline__ uint4 q4_router_nt_u4(const uint4* p) {
#if defined(__HIP_PLATFORM_AMD__)
    using u32x4 = uint32_t __attribute__((ext_vector_type(4)));
    const u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(p));
    return make_uint4(v[0], v[1], v[2], v[3]);
#else
    return *p;
#endif
}

__device__ __forceinline__ void router_lds_barrier() {
    STRATA_HIP_LDS_BARRIER();
}

template <int M>
__device__ __forceinline__ float router_shfl_xor_f32(float v) {
    return strata::core::wave32_shfl_xor_f32<M>(v);
}

template <int M>
__device__ __forceinline__ int router_shfl_xor_i32(int v) {
    return strata::core::wave32_shfl_xor_i32<M>(v);
}

__device__ __forceinline__ int router_shfl_bcast0_i32(int v) {
#if STRATA_HIP_DEVICE_WAVE32
    return __builtin_amdgcn_readlane(v, 0);
#elif defined(__HIP_DEVICE_COMPILE__)
    return __shfl(v, 0, 32);
#else
    return __shfl_sync(0xFFFFFFFFu, v, 0);
#endif
}

__device__ __forceinline__ float warp_sum(float v) {
    return strata::core::wave32_reduce_sum_f32(v);
}

__device__ __forceinline__ float warp_max(float v) {
    return strata::core::wave32_reduce_max_f32(v);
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

__device__ __forceinline__ float4 unpack_bf16x4(uint2 a) {
    return make_float4(
        __uint_as_float((a.x & 0xFFFFu) << 16),
        __uint_as_float(a.x & 0xFFFF0000u),
        __uint_as_float((a.y & 0xFFFFu) << 16),
        __uint_as_float(a.y & 0xFFFF0000u));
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

// Softmax over E (E <= 256 -> 8 per lane), then top-k with the lowest index winning ties.
__device__ __forceinline__ void router_softmax_topk_warp(
    const float* __restrict__ ltok, int E, int top_k, int norm_topk, int lane,
    int* __restrict__ oidx, float* __restrict__ ow,
    int32_t* s_ids_dst, int s_ids_rem, unsigned int* __restrict__ ctr, bool reset_ctr) {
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
    for (int i = 0; i < 8; ++i) {
        const float lv = p[i];
        p[i] = (i * 32 + lane < E && isfinite(lv) && isfinite(m)) ? expf(lv - m) : 0.0f;
        ssum += p[i];
    }
    ssum = warp_sum(ssum);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float pv = (ssum > 0.0f && isfinite(ssum)) ? (p[i] / ssum) : 0.0f;
        p[i] = isfinite(pv) ? pv : 0.0f;
    }
#if defined(__HIP_DEVICE_COMPILE__)
    wave_topk(p, E, top_k, norm_topk, lane, oidx, ow,
              (s_ids_dst != nullptr && top_k <= s_ids_rem) ? s_ids_dst : nullptr);
    if (reset_ctr && lane == 0) *ctr = 0;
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
            if (s_ids_dst != nullptr && k < s_ids_rem) s_ids_dst[k] = cidx[k];
        }
        if (reset_ctr) *ctr = 0;
    }
#endif
}

__device__ __forceinline__ void router_build_dedup_plan(
    int tid, int NT, int top_k, int32_t* s_ids, uint8_t* s_rep, void* __restrict__ dedup_plan) {
    const int M = min(NT * top_k, 40);
    if (tid < 64 && tid >= M) s_ids[tid] = -1;
    router_lds_barrier();
#if STRATA_HIP_DEVICE_WAVE32 || (!defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__))
    if (M <= 32) {
        if (tid < 32) {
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
#if STRATA_HIP_DEVICE_WAVE32
            const uint32_t rep_mask = static_cast<uint32_t>(__ballot(is_rep));
#else
            const uint32_t rep_mask = __ballot_sync(0xFFFFFFFFu, is_rep);
#endif
            if (tid < M) {
                const int n_uniq = __popc(rep_mask);
                const int g = __popc(rep_mask & ((1u << tid) - 1u));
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
        return;
    }
#endif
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

// dot of an fp32 row (D % 128 == 0) with x: lane l reads float4 chunks l, l + 32, ...
__device__ __forceinline__ float row_dot(const float* __restrict__ w, const float* __restrict__ x, int D, int lane, bool fast) {
    float acc = 0.0f;
    const float4* wp = reinterpret_cast<const float4*>(w);
    const float4* xp = reinterpret_cast<const float4*>(x);
#if defined(__HIP_DEVICE_COMPILE__)
    if (fast && (D & 511) == 0) {
        // Stage 4 float4 pairs per chunk (32 VGPRs live instead of 128) to avoid gfx1101 Wave32 VGPR spills while preserving exact FMA order.
        const int n_chunks = D >> 7;
#pragma unroll 1
        for (int base = 0; base < n_chunks; base += 4) {
            float4 a[4], b[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                a[k] = q4_router_nt_f4(wp + lane + 32 * (base + k));
                b[k] = xp[lane + 32 * (base + k)];
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) acc += a[k].x * b[k].x + a[k].y * b[k].y + a[k].z * b[k].z + a[k].w * b[k].w;
        }
        return warp_sum(acc);
    }
#else
    if (fast && D == 2048) {   // STRATA_Q4_D_ROUTER (default on, =0 off): all 16 weight and 16 activation float4 loads in flight before the first use; the same arithmetic in the same order
        float4 a[16], b[16];
#pragma unroll
        for (int k = 0; k < 16; ++k) { a[k] = wp[lane + 32 * k]; b[k] = xp[lane + 32 * k]; }
#pragma unroll
        for (int k = 0; k < 16; ++k) acc += a[k].x * b[k].x + a[k].y * b[k].y + a[k].z * b[k].z + a[k].w * b[k].w;
        return warp_sum(acc);
    }
#endif
    for (int i = lane; i < (D >> 2); i += 32) {
        const float4 a = q4_router_nt_f4(wp + i), b = xp[i];
        acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    return warp_sum(acc);
}

// Wave AA (AA-9, upstream PR #8284): opt-in BF16 router & GDN a/b uint2 bit-shift unpack path.
// Default OFF (STRATA_Q4_BF16_ROUTER=1 to enable); ΔKLD = 0.0 (bit-identical to host BF16->FP32 widening),
// cuts router VRAM & decode bandwidth 2x. Preserves Wave Z's q4_router_ldcg and gfx1101 4-chunk staging.
__device__ __forceinline__ float row_dot(const uint16_t* __restrict__ w, const float* __restrict__ x, int D, int lane, bool fast) {
    float acc = 0.0f;
    const uint2* wp = reinterpret_cast<const uint2*>(w);
    const float4* xp = reinterpret_cast<const float4*>(x);
#if defined(__HIP_DEVICE_COMPILE__)
    if (fast && (D & 511) == 0) {
        // Stage 4 uint2/float4 pairs per chunk to avoid gfx1101 Wave32 VGPR spills while preserving exact FMA order.
        const int n_chunks = D >> 7;
#pragma unroll 1
        for (int base = 0; base < n_chunks; base += 4) {
            uint2 a[4];
            float4 b[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                a[k] = q4_router_nt_u2(wp + lane + 32 * (base + k));
                b[k] = xp[lane + 32 * (base + k)];
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float4 wf = unpack_bf16x4(a[k]);
                acc += wf.x * b[k].x + wf.y * b[k].y + wf.z * b[k].z + wf.w * b[k].w;
            }
        }
        return warp_sum(acc);
    }
#else
    if (fast && D == 2048) {
        uint2 a[16];
        float4 b[16];
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            a[k] = wp[lane + 32 * k];
            b[k] = xp[lane + 32 * k];
        }
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            const float4 wf = unpack_bf16x4(a[k]);
            acc += wf.x * b[k].x + wf.y * b[k].y + wf.z * b[k].z + wf.w * b[k].w;
        }
        return warp_sum(acc);
    }
#endif
    for (int i = lane; i < (D >> 2); i += 32) {
        const float4 wf = unpack_bf16x4(q4_router_nt_u2(wp + i));
        const float4 b = xp[i];
        acc += wf.x * b.x + wf.y * b.y + wf.z * b.z + wf.w * b.w;
    }
    return warp_sum(acc);
}

template <int NT>
__device__ __forceinline__ void row_dot_router_n(const float* __restrict__ w, const float* __restrict__ x, int D, int lane, float (&acc)[NT]) {
    const float4* wp = reinterpret_cast<const float4*>(w);
    const float4* xp[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        acc[t] = 0.0f;
        xp[t] = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * D);
    }
    const int d4 = D >> 2;
#if defined(__HIP_DEVICE_COMPILE__)
    if ((D & 255) == 0) {
        for (int i = lane; i < d4; i += 64) {
            const float4 a0 = q4_router_nt_f4(wp + i);
            const float4 a1 = q4_router_nt_f4(wp + i + 32);
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float4 b0 = xp[t][i];
                const float4 b1 = xp[t][i + 32];
                acc[t] += a0.x * b0.x + a0.y * b0.y + a0.z * b0.z + a0.w * b0.w;
                acc[t] += a1.x * b1.x + a1.y * b1.y + a1.z * b1.z + a1.w * b1.w;
            }
        }
        return;
    }
#endif
    for (int i = lane; i < d4; i += 32) {
        const float4 a = q4_router_nt_f4(wp + i);
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float4 b = xp[t][i];
            acc[t] += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
        }
    }
}

template <int NT>
__device__ __forceinline__ void row_dot_router_n(const uint16_t* __restrict__ w, const float* __restrict__ x, int D, int lane, float (&acc)[NT]) {
    const uint4* wp = reinterpret_cast<const uint4*>(w);
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    for (int i = lane; i < (D >> 3); i += 32) {
        const uint4 a = q4_router_nt_u4(wp + i);
        const float4 w03 = unpack_bf16x4(make_uint2(a.x, a.y));
        const float4 w47 = unpack_bf16x4(make_uint2(a.z, a.w));
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float4* xp = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * D) + (i * 2);
            const float4 b0 = xp[0];
            const float4 b1 = xp[1];
            float s = fmaf(w03.x, b0.x, acc[t]);
            s = fmaf(w03.y, b0.y, s);
            s = fmaf(w03.z, b0.z, s);
            s = fmaf(w03.w, b0.w, s);
            s = fmaf(w47.x, b1.x, s);
            s = fmaf(w47.y, b1.y, s);
            s = fmaf(w47.z, b1.z, s);
            acc[t] = fmaf(w47.w, b1.w, s);
        }
    }
}

template <int NT>
__device__ __forceinline__ void row_dot_pair_n(const float* __restrict__ w, const float* __restrict__ x, int D, int lane, float (&acc)[NT]) {
    row_dot_router_n<NT>(w, x, D, lane, acc);
}

template <int NT>
__device__ __forceinline__ void row_dot_pair_n(const uint16_t* __restrict__ w, const float* __restrict__ x, int D, int lane, float (&acc)[NT]) {
    const uint2* wp = reinterpret_cast<const uint2*>(w);
    const float4* xp[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        acc[t] = 0.0f;
        xp[t] = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * D);
    }
    const int d4 = D >> 2;
#if defined(__HIP_DEVICE_COMPILE__)
    if ((D & 255) == 0) {
        for (int i = lane; i < d4; i += 64) {
            const uint2 a0 = q4_router_nt_u2(wp + i);
            const uint2 a1 = q4_router_nt_u2(wp + i + 32);
            const float4 wf0 = unpack_bf16x4(a0);
            const float4 wf1 = unpack_bf16x4(a1);
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float4 b0 = xp[t][i];
                const float4 b1 = xp[t][i + 32];
                acc[t] += wf0.x * b0.x + wf0.y * b0.y + wf0.z * b0.z + wf0.w * b0.w;
                acc[t] += wf1.x * b1.x + wf1.y * b1.y + wf1.z * b1.z + wf1.w * b1.w;
            }
        }
        return;
    }
#endif
    for (int i = lane; i < d4; i += 32) {
        const float4 wf = unpack_bf16x4(q4_router_nt_u2(wp + i));
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float4 b = xp[t][i];
            acc[t] += wf.x * b.x + wf.y * b.y + wf.z * b.z + wf.w * b.w;
        }
    }
}

// grid E / 8 + 1 blocks of 256 threads (8 warps): warp (b, w) computes row b * 8 + w; the extra last block computes the shared-expert gate dot in its warp 0.
// Zero LDS, zero second barrier: sgw block exits without touching ctr; warps 1..7 exit after __syncthreads(); warp 0 broadcasts ticket result in-register.
template <typename WType>
__global__ void __launch_bounds__(256, 4) k_router(
    const WType* __restrict__ gate, const float* __restrict__ x, const WType* __restrict__ sgw,
    int E, int D, int top_k, int norm_topk,
    float* __restrict__ logits, float* __restrict__ sg, int* __restrict__ out_idx, float* __restrict__ out_w,
    unsigned int* __restrict__ ctr, bool fast) {
    const int tok = blockIdx.y;
    x += static_cast<size_t>(tok) * D;
    logits += static_cast<size_t>(tok) * E;
    sg += tok;
    out_idx += tok * top_k;
    out_w += tok * top_k;
    ctr += tok;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const unsigned n_logit_blocks = static_cast<unsigned>(E >> 3);
    if (blockIdx.x >= n_logit_blocks) {
        if (warp == 0) {
            const float v = row_dot(sgw, x, D, lane, fast);
            if (lane == 0) *sg = v;
        }
        return;
    }
    const int row = static_cast<int>(blockIdx.x) * 8 + warp;
    const float v = row_dot(gate + static_cast<size_t>(row) * D, x, D, lane, fast);
    if (lane == 0) logits[row] = v;
    __syncthreads();
    if (warp != 0) return;
    int last = 0;
    bool reset_ctr = false;
    if (n_logit_blocks == 1u) {
        if (lane == 0) __threadfence();
        last = 1;
    } else {
        if (lane == 0) {
            __threadfence();
            last = (atomicAdd(ctr, 1u) == n_logit_blocks - 1u) ? 1 : 0;
        }
        last = router_shfl_bcast0_i32(last);
        reset_ctr = true;
    }
    if (!last) return;
    __threadfence();
    router_softmax_topk_warp(logits, E, top_k, norm_topk, lane, out_idx, out_w, nullptr, 0, ctr, reset_ctr);
}

// rows_each rows of A then rows_each rows of B (both [rows_each, D]) against the same x; out_a / out_b [rows_each].  grid (2 * rows_each + 7) / 8, 256 threads.
template <typename WType>
__global__ void __launch_bounds__(256, 4) k_gemv_pair(
    const WType* __restrict__ A, const WType* __restrict__ B, int rows_each, int D,
    const float* __restrict__ x, float* __restrict__ out_a, float* __restrict__ out_b, bool fast) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + warp;
    if (r >= 2 * rows_each) return;
    const int tok = blockIdx.y;
    const bool isb = r >= rows_each;
    const int row = isb ? r - rows_each : r;
    const float v = row_dot((isb ? B : A) + static_cast<size_t>(row) * D, x + static_cast<size_t>(tok) * D, D, lane, fast);
    if (lane == 0) (isb ? out_b : out_a)[static_cast<size_t>(tok) * rows_each + row] = v;
}

template <typename WType, int NT>
__global__ void __launch_bounds__(256, 2) k_router_n(
    const WType* __restrict__ gate, const float* __restrict__ x, const WType* __restrict__ sgw,
    int E, int D, int top_k, int norm_topk,
    float* __restrict__ logits, float* __restrict__ sg, int* __restrict__ out_idx, float* __restrict__ out_w,
    unsigned int* __restrict__ ctr, void* __restrict__ dedup_plan) {
    __shared__ int is_last;
    __shared__ __align__(16) int32_t s_ids[64];
    __shared__ __align__(16) uint8_t s_rep[64];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;
    const unsigned n_logit_blocks = static_cast<unsigned>(E >> 3);
    if (blockIdx.x >= n_logit_blocks) {
        if (warp == 0) {
            float acc[NT];
            row_dot_router_n<NT>(sgw, x, D, lane, acc);
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float v = warp_sum(acc[t]);
                if (lane == 0) sg[t] = v;
            }
        }
        return;
    }
    const int row = static_cast<int>(blockIdx.x) * 8 + warp;
    float acc[NT];
    row_dot_router_n<NT>(gate + static_cast<size_t>(row) * D, x, D, lane, acc);
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const float v = warp_sum(acc[t]);
        if (lane == 0) logits[static_cast<size_t>(t) * E + row] = v;
    }
    __syncthreads();
    const bool use_ctr = (n_logit_blocks > 1u);
    if (tid == 0) {
        __threadfence();
        is_last = use_ctr ? ((atomicAdd(ctr, 1u) == n_logit_blocks - 1u) ? 1 : 0) : 1;
    }
    router_lds_barrier();
    if (!is_last) return;
    __threadfence();
    if (warp < NT) {
        const int tok = warp;
        const int base = tok * top_k;
        int32_t* s_dst = (dedup_plan != nullptr && base < 40) ? (s_ids + base) : nullptr;
        const int s_rem = (s_dst != nullptr) ? (40 - base) : 0;
        router_softmax_topk_warp(
            logits + static_cast<size_t>(tok) * E, E, top_k, norm_topk, lane,
            out_idx + base, out_w + base, s_dst, s_rem, ctr, use_ctr && tok == 0);
    }
    if (dedup_plan != nullptr) {
        router_build_dedup_plan(tid, NT, top_k, s_ids, s_rep, dedup_plan);
    }
}

template <typename WType, int NT>
__global__ void __launch_bounds__(256, 2) k_gemv_pair_n(
    const WType* __restrict__ A, const WType* __restrict__ B, int rows_each, int D,
    const float* __restrict__ x, float* __restrict__ out_a, float* __restrict__ out_b) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + warp;
    if (r >= 2 * rows_each) return;
    const bool isb = r >= rows_each;
    const int row = isb ? r - rows_each : r;
    float acc[NT];
    row_dot_pair_n<NT>((isb ? B : A) + static_cast<size_t>(row) * D, x, D, lane, acc);
    float* dst = isb ? out_b : out_a;
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const float v = warp_sum(acc[t]);
        if (lane == 0) dst[static_cast<size_t>(t) * rows_each + row] = v;
    }
}

template <int NT>
__global__ void __launch_bounds__(128, 4) k_gemv_bf16(const uint16_t* __restrict__ W, int rows, int D, const float* __restrict__ x, int N, float* __restrict__ out) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    const int t0 = blockIdx.y * NT;
    if (row >= rows) return;
    const uint2* wr = reinterpret_cast<const uint2*>(W + static_cast<size_t>(row) * D);
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    for (int i = lane; i < (D >> 2); i += 32) {
        const float4 wf = unpack_bf16x4(q4_router_nt_u2(wr + i));
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t0 + t < N) {
                const float4 b = reinterpret_cast<const float4*>(x + static_cast<size_t>(t0 + t) * D)[i];
                acc[t] += wf.x * b.x + wf.y * b.y + wf.z * b.z + wf.w * b.w;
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
        float4 wf[NR];
#pragma unroll
        for (int r = 0; r < NR; ++r) wf[r] = unpack_bf16x4(q4_router_nt_u2(wr[r] + i));
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t0 + t >= N) break;
            const float4 b = reinterpret_cast<const float4*>(x + static_cast<size_t>(t0 + t) * D)[i];
#pragma unroll
            for (int r = 0; r < NR; ++r) acc[r][t] += wf[r].x * b.x + wf[r].y * b.y + wf[r].z * b.z + wf[r].w * b.w;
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

template <typename WType>
void launch_router_fused(
    const WType* gate, const float* x, const WType* sgw, int E, int D, int top_k, bool norm_topk, int N,
    float* logits, float* sg, int* idx, float* w, unsigned int* ctr, cudaStream_t s, void* dedup_plan,
    int fast_router, int router_n) {
    const bool fast = (fast_router >= 0) ? (fast_router != 0) : q4_router_env_d_router();
    const int ntk = norm_topk ? 1 : 0;
    const int gx = (E >> 3) + 1;
    void* dp = (dedup_plan != nullptr && N * top_k <= 40) ? dedup_plan : nullptr;
    if (fast && N >= 2 && N <= 8 && ((router_n >= 0) ? (router_n != 0) : q4_router_env_router_n())) {
        switch (N) {
        case 2: k_router_n<WType, 2><<<gx, 256, 0, s>>>(gate, x, sgw, E, D, top_k, ntk, logits, sg, idx, w, ctr, dp); return;
        case 3: k_router_n<WType, 3><<<gx, 256, 0, s>>>(gate, x, sgw, E, D, top_k, ntk, logits, sg, idx, w, ctr, dp); return;
        case 4: k_router_n<WType, 4><<<gx, 256, 0, s>>>(gate, x, sgw, E, D, top_k, ntk, logits, sg, idx, w, ctr, dp); return;
        case 5: k_router_n<WType, 5><<<gx, 256, 0, s>>>(gate, x, sgw, E, D, top_k, ntk, logits, sg, idx, w, ctr, dp); return;
        case 6: k_router_n<WType, 6><<<gx, 256, 0, s>>>(gate, x, sgw, E, D, top_k, ntk, logits, sg, idx, w, ctr, dp); return;
        case 7: k_router_n<WType, 7><<<gx, 256, 0, s>>>(gate, x, sgw, E, D, top_k, ntk, logits, sg, idx, w, ctr, dp); return;
        case 8: k_router_n<WType, 8><<<gx, 256, 0, s>>>(gate, x, sgw, E, D, top_k, ntk, logits, sg, idx, w, ctr, dp); return;
        default: break;
        }
    }
    k_router<WType><<<dim3(gx, N), 256, 0, s>>>(gate, x, sgw, E, D, top_k, ntk, logits, sg, idx, w, ctr, fast);
}

template <typename WType>
void launch_gemv_pair(
    const WType* A, const WType* B, int rows_each, int D, const float* x, int N,
    float* out_a, float* out_b, cudaStream_t s, int fast_router, int router_n) {
    if (rows_each <= 0 || N <= 0) return;
    const bool fast = (fast_router >= 0) ? (fast_router != 0) : q4_router_env_d_router();
    const int gx = (2 * rows_each + 7) >> 3;
    if (fast && N >= 2 && N <= 8 && ((router_n >= 0) ? (router_n != 0) : q4_router_env_router_n())) {
        switch (N) {
        case 2: k_gemv_pair_n<WType, 2><<<gx, 256, 0, s>>>(A, B, rows_each, D, x, out_a, out_b); return;
        case 3: k_gemv_pair_n<WType, 3><<<gx, 256, 0, s>>>(A, B, rows_each, D, x, out_a, out_b); return;
        case 4: k_gemv_pair_n<WType, 4><<<gx, 256, 0, s>>>(A, B, rows_each, D, x, out_a, out_b); return;
        case 5: k_gemv_pair_n<WType, 5><<<gx, 256, 0, s>>>(A, B, rows_each, D, x, out_a, out_b); return;
        case 6: k_gemv_pair_n<WType, 6><<<gx, 256, 0, s>>>(A, B, rows_each, D, x, out_a, out_b); return;
        case 7: k_gemv_pair_n<WType, 7><<<gx, 256, 0, s>>>(A, B, rows_each, D, x, out_a, out_b); return;
        case 8: k_gemv_pair_n<WType, 8><<<gx, 256, 0, s>>>(A, B, rows_each, D, x, out_a, out_b); return;
        default: break;
        }
    }
    k_gemv_pair<WType><<<dim3(gx, N), 256, 0, s>>>(A, B, rows_each, D, x, out_a, out_b, fast);
}

}  // namespace

bool router_fused_ok(int E, int D, int top_k, int N) { return E > 0 && E % 8 == 0 && E <= 256 && D % 128 == 0 && top_k <= 16 && N >= 1 && N <= 16; }   // one ticket per token row (ctr[tok]): the engine allocates 32

bool router_fused_builds_dedup_plan(int N, int top_k, int fast_router, int router_n) {
    if (N < 2 || N > 8 || top_k <= 0 || N * top_k > 40) return false;
    const bool fast = (fast_router >= 0) ? (fast_router != 0) : q4_router_env_d_router();
    const bool rn = (router_n >= 0) ? (router_n != 0) : q4_router_env_router_n();
    return fast && rn;
}

void router_fused(const float* gate, const float* x, const float* sgw, int E, int D, int top_k, bool norm_topk, int N, float* logits, float* sg, int* idx, float* w, unsigned int* ctr, cudaStream_t s, void* dedup_plan, int fast_router, int router_n) {
    launch_router_fused(gate, x, sgw, E, D, top_k, norm_topk, N, logits, sg, idx, w, ctr, s, dedup_plan, fast_router, router_n);
}

void gemv_f32_pair(const float* A, const float* B, int rows_each, int D, const float* x, int N, float* out_a, float* out_b, cudaStream_t s, int fast_router, int router_n) {
    launch_gemv_pair(A, B, rows_each, D, x, N, out_a, out_b, s, fast_router, router_n);
}

bool router_bf16_enabled() { return q4_router_env_bf16(); }

void router_fused_bf16(const uint16_t* gate, const float* x, const uint16_t* sgw, int E, int D, int top_k, bool norm_topk, int N, float* logits, float* sg, int* idx, float* w, unsigned int* ctr, cudaStream_t s, void* dedup_plan, int fast_router, int router_n) {
    launch_router_fused(gate, x, sgw, E, D, top_k, norm_topk, N, logits, sg, idx, w, ctr, s, dedup_plan, fast_router, router_n);
}

void gemv_bf16_pair(const uint16_t* A, const uint16_t* B, int rows_each, int D, const float* x, int N, float* out_a, float* out_b, cudaStream_t s) {
    launch_gemv_pair(A, B, rows_each, D, x, N, out_a, out_b, s, -1, -1);
}

void gemv_bf16(const uint16_t* W, int rows, int D, const float* x, int N, float* out, cudaStream_t s) {
    if (rows <= 0 || N <= 0) return;
    if (N <= 1) k_gemv_bf16<1><<<dim3((rows + 3) >> 2, N), 128, 0, s>>>(W, rows, D, x, N, out);
    else if (N <= 4) k_gemv_bf16<4><<<dim3((rows + 3) >> 2, (N + 3) >> 2), 128, 0, s>>>(W, rows, D, x, N, out);
    else if (N >= 64 && (rows & 3) == 0 && (D & 3) == 0) k_gemv_bf16_rows<8, 4><<<dim3((rows + 15) >> 4, (N + 7) >> 3), 128, 0, s>>>(W, rows, D, x, N, out);
    else k_gemv_bf16<8><<<dim3((rows + 3) >> 2, (N + 7) >> 3), 128, 0, s>>>(W, rows, D, x, N, out);
}

}  // namespace strata::q4lite::gpu
