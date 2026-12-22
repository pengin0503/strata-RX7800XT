// src/q4lite/q4_router.cu - single-token router in ONE launch: logits = gate . x (fp32/bf16 [E, D]), the shared-expert gate dot sigmoid input, then softmax + top-k + renormalise by the
// last block to finish (ticket counter, self-resetting: graph safe).  Replaces gemv_f32 + route_topk + gemv_f32 (3 launches, ~15 us) of the MoE layer.
// Also: gemv_f32_pair / gemv_bf16_pair, two matrices of the same shape over the same x in one launch (the GDN a / b projections).
#include "q4_router.hpp"
#include "strata/core/hip_wave32_primitives.cuh"
#include "strata/kernels/bf16_bits.hpp"

#include <atomic>
#include <cstdint>
#include "q4_env.hpp"

#if defined(__HIP_PLATFORM_AMD__)
#include "../kernels/hip/swift_w7_moe_router_callsite_bridge_gfx1101.hpp"
#include "../kernels/hip/swift_w3_to_w11_master_wiring_gfx1101.hpp"
#endif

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

#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "q4_router.cu requires RDNA3 Wave32");
#endif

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

// Cross-workgroup coherent load for freshly written logits (hits L2/MALL without slc=1 eviction on RDNA3).
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
static __device__ __forceinline__ float q4_router_ldcg(const float* p) {
    return *reinterpret_cast<const volatile float*>(p);
}
#else
static __device__ __forceinline__ float q4_router_ldcg(const float* p) { return __ldcg(p); }
#endif

// Cached 128-bit/64-bit vector weight loads (keeps compact router weights resident in RDNA3 64 MiB MALL).
__device__ __forceinline__ float4 q4_router_ld_f4(const float4* p) { return *p; }
__device__ __forceinline__ uint2 q4_router_ld_u2(const uint2* p) { return *p; }
__device__ __forceinline__ uint4 q4_router_ld_u4(const uint4* p) { return *p; }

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
    return strata::core::wave32_bcast0_i32(v);
}

__device__ __forceinline__ float warp_sum(float v) {
    return strata::core::wave32_reduce_sum_f32(v);
}

__device__ __forceinline__ float warp_max(float v) {
    return strata::core::wave32_reduce_max_f32(v);
}

// 5-step Wave32 register butterfly argmax (16 -> 8 -> 4 -> 2 -> 1), lowest expert ID wins exact ties.
__device__ __forceinline__ void warp_argmax(float& mv, int& mi) {
    strata::core::wave32_reduce_argmax_f32(mv, mi);
}

__device__ __forceinline__ float4 unpack_bf16x4(uint2 a) {
    float f[4];
    strata::kernels::unpack_bf16x4(a, f);
    return make_float4(f[0], f[1], f[2], f[3]);
}

// Single-pass in-register Wave32 Top-K selection:
//  - One scan over p[0..MAX_CHUNKS-1] finds each lane's (max_val, min_tied_id).
//  - One 5-step Wave32 register butterfly argmax selects the global winner (halving serial shuffle depth
//    and eliminating the redundant second value-match scan over p[]).
//  - Lane-guarded mask-out touches only the owning lane (skipped on the final k == top_k - 1).
//  - Each rank stays in its destination lane until the final coalesced stores (zero chosen[]/cidx[] spills).
template <int MAX_CHUNKS>
__device__ __forceinline__ void wave_topk_inreg(
    float (&p)[MAX_CHUNKS], int E, int top_k, int norm_topk, int lane,
    int* __restrict__ idx, float* __restrict__ weights,
    int32_t* s_idx_out, int s_idx_rem) {
    float sum = 0.0f;
    float weight = 0.0f;
    int id = 0;
    for (int k = 0; k < top_k; ++k) {
        float bv = -1.0f;
        int bi = 0x7fffffff;
#pragma unroll
        for (int i = 0; i < MAX_CHUNKS; ++i) {
            const float v = p[i];
            if (v > bv) {
                bv = v;
                bi = (i << 5) + lane;
            }
        }
        warp_argmax(bv, bi);
        if (bv < 0.0f || bi >= E) {
            bi = 0;
            bv = 0.0f;
        }
        if (lane == k) {
            id = bi;
            weight = bv;
        }
        sum += bv;
        if (k + 1 < top_k && (bi & 31) == lane) {
            const int chunk = bi >> 5;
#pragma unroll
            for (int i = 0; i < MAX_CHUNKS; ++i) {
                if (i == chunk) p[i] = -1.0f;
            }
        }
    }
    if (lane < top_k) {
        idx[lane] = id;
        if (s_idx_out != nullptr && lane < s_idx_rem) s_idx_out[lane] = id;
        weights[lane] = (norm_topk && sum > 0.0f && isfinite(sum)) ? (weight / sum) : weight;
    }
}

// Softmax over E (E <= 32 * MAX_CHUNKS, up to 512), then in-register Wave32 top-k with lowest index winning ties.
// Keeps exact strided FP32 exp/sum reduction order and division for 0-ULP parity.
template <int MAX_CHUNKS>
__device__ __forceinline__ void router_softmax_topk_warp(
    const float* __restrict__ ltok, int E, int top_k, int norm_topk, int lane,
    int* __restrict__ oidx, float* __restrict__ ow,
    int32_t* s_ids_dst, int s_ids_rem, unsigned int* __restrict__ ctr, bool reset_ctr) {
    float p[MAX_CHUNKS];
    float m = -INFINITY;
#pragma unroll
    for (int i = 0; i < MAX_CHUNKS; ++i) {
        const int e = (i << 5) + lane;
        p[i] = (e < E) ? q4_router_ldcg(ltok + e) : -INFINITY;
        m = fmaxf(m, p[i]);
    }
    m = warp_max(m);
    float ssum = 0.0f;
#pragma unroll
    for (int i = 0; i < MAX_CHUNKS; ++i) {
        const int e = (i << 5) + lane;
        const float lv = p[i];
        p[i] = (e < E && isfinite(lv) && isfinite(m)) ? expf(lv - m) : 0.0f;
        ssum += p[i];
    }
    ssum = warp_sum(ssum);
    const bool valid_sum = (ssum > 0.0f && isfinite(ssum));
#pragma unroll
    for (int i = 0; i < MAX_CHUNKS; ++i) {
        if ((i << 5) + lane < E) {
            const float pv = valid_sum ? (p[i] / ssum) : 0.0f;
            p[i] = isfinite(pv) ? pv : 0.0f;
        } else {
            p[i] = -1.0f;
        }
    }
    wave_topk_inreg<MAX_CHUNKS>(p, E, top_k, norm_topk, lane, oidx, ow, s_ids_dst, s_ids_rem);
    if (reset_ctr && lane == 0) *ctr = 0;
}

__device__ __forceinline__ void router_build_dedup_plan(
    int tid, int NT, int top_k, int32_t* s_ids, uint8_t* s_rep, void* __restrict__ dedup_plan) {
    if (top_k <= 0 || NT <= 0 || !dedup_plan) return;
    const int M = min(NT * top_k, kRouterDedupMaxSlots);
    if (tid < 64 && tid >= M) s_ids[tid] = -1;
    router_lds_barrier();
    // Single-wave ballot+popc path for M <= 32 (zero s_rep LDS round-trip, zero second barrier).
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
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
            const uint32_t rep_mask = strata::core::wave32_ballot_segment(
                static_cast<uint64_t>(__ballot(is_rep)), warpSize, 0u);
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
                a[k] = q4_router_ld_f4(wp + lane + 32 * (base + k));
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
        const float4 a = q4_router_ld_f4(wp + i), b = xp[i];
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
                a[k] = q4_router_ld_u2(wp + lane + 32 * (base + k));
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
        const float4 wf = unpack_bf16x4(q4_router_ld_u2(wp + i));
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
            const float4 a0 = q4_router_ld_f4(wp + i);
            const float4 a1 = q4_router_ld_f4(wp + i + 32);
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
        const float4 a = q4_router_ld_f4(wp + i);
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
    const int n8 = D >> 3;
    int i = lane;
    for (; i + 32 < n8; i += 64) {
        const uint4 a0 = q4_router_ld_u4(wp + i);
        const uint4 a1 = q4_router_ld_u4(wp + i + 32);
        const float4 w0_03 = unpack_bf16x4(make_uint2(a0.x, a0.y));
        const float4 w0_47 = unpack_bf16x4(make_uint2(a0.z, a0.w));
        const float4 w1_03 = unpack_bf16x4(make_uint2(a1.x, a1.y));
        const float4 w1_47 = unpack_bf16x4(make_uint2(a1.z, a1.w));
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float4* xbase = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * D);
            const float4* xp0 = xbase + (i * 2);
            const float4* xp1 = xbase + ((i + 32) * 2);
            const float4 b0 = xp0[0];
            const float4 b1 = xp0[1];
            const float4 b2 = xp1[0];
            const float4 b3 = xp1[1];
            float s = fmaf(w0_03.x, b0.x, acc[t]);
            s = fmaf(w0_03.y, b0.y, s);
            s = fmaf(w0_03.z, b0.z, s);
            s = fmaf(w0_03.w, b0.w, s);
            s = fmaf(w0_47.x, b1.x, s);
            s = fmaf(w0_47.y, b1.y, s);
            s = fmaf(w0_47.z, b1.z, s);
            s = fmaf(w0_47.w, b1.w, s);
            s = fmaf(w1_03.x, b2.x, s);
            s = fmaf(w1_03.y, b2.y, s);
            s = fmaf(w1_03.z, b2.z, s);
            s = fmaf(w1_03.w, b2.w, s);
            s = fmaf(w1_47.x, b3.x, s);
            s = fmaf(w1_47.y, b3.y, s);
            s = fmaf(w1_47.z, b3.z, s);
            acc[t] = fmaf(w1_47.w, b3.w, s);
        }
    }
    if (i < n8) {
        const uint4 a = q4_router_ld_u4(wp + i);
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
    const float4* xp[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        acc[t] = 0.0f;
        xp[t] = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * D);
    }
    if ((D & 7) == 0 && (reinterpret_cast<uintptr_t>(w) & 15u) == 0u) {
        const uint4* wp = reinterpret_cast<const uint4*>(w);
        const int n8 = D >> 3;
        for (int i = lane; i < n8; i += 32) {
            const uint4 a = q4_router_ld_u4(wp + i);
            const float4 w03 = unpack_bf16x4(make_uint2(a.x, a.y));
            const float4 w47 = unpack_bf16x4(make_uint2(a.z, a.w));
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const float4 b0 = xp[t][i * 2];
                const float4 b1 = xp[t][i * 2 + 1];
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
        return;
    }
    const uint2* wp = reinterpret_cast<const uint2*>(w);
    const int d4 = D >> 2;
    for (int i = lane; i < d4; i += 32) {
        const float4 wf = unpack_bf16x4(q4_router_ld_u2(wp + i));
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float4 b = xp[t][i];
            acc[t] += wf.x * b.x + wf.y * b.y + wf.z * b.z + wf.w * b.w;
        }
    }
}

// grid E / 8 + 1 blocks of 256 threads (8 warps): warp (b, w) computes row b * 8 + w; the extra last block computes the shared-expert gate dot in its warp 0.
// Zero LDS, zero second barrier: sgw block exits without touching ctr; warps 1..7 exit after __syncthreads(); warp 0 broadcasts ticket result in-register.
template <typename WType, int MAX_CHUNKS>
__global__ void __launch_bounds__(256, MAX_CHUNKS <= 8 ? 4 : 2) k_router(
    const WType* __restrict__ gate, const float* __restrict__ x, const WType* __restrict__ sgw,
    int E, int D, int top_k, int norm_topk,
    float* __restrict__ logits, float* __restrict__ sg, int* __restrict__ out_idx, float* __restrict__ out_w,
    unsigned int* __restrict__ ctr, bool fast) {
    const int tok = blockIdx.y;
    x += static_cast<size_t>(tok) * D;
    logits += static_cast<size_t>(tok) * E;
    sg += tok;
    out_idx += static_cast<size_t>(tok) * top_k;
    out_w += static_cast<size_t>(tok) * top_k;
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
    router_softmax_topk_warp<MAX_CHUNKS>(logits, E, top_k, norm_topk, lane, out_idx, out_w, nullptr, 0, ctr, reset_ctr);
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

template <typename WType, int NT, int MAX_CHUNKS>
__global__ void __launch_bounds__(256, 2) k_router_n(
    const WType* __restrict__ gate, const float* __restrict__ x, const WType* __restrict__ sgw,
    int E, int D, int top_k, int norm_topk,
    float* __restrict__ logits, float* __restrict__ sg, int* __restrict__ out_idx, float* __restrict__ out_w,
    unsigned int* __restrict__ ctr, void* __restrict__ dedup_plan) {
    __shared__ int is_last;
    alignas(16) __shared__ int32_t s_ids[64];
    alignas(16) __shared__ uint8_t s_rep[64];
    static_assert(sizeof(s_ids) + sizeof(s_rep) + sizeof(is_last) <= 65536u, "k_router_n exceeds RDNA3 64 KiB LDS");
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
        const size_t base = static_cast<size_t>(tok) * top_k;
        int32_t* s_dst = (dedup_plan != nullptr && base < static_cast<size_t>(kRouterDedupMaxSlots)) ? (s_ids + base) : nullptr;
        const int s_rem = (s_dst != nullptr) ? (kRouterDedupMaxSlots - static_cast<int>(base)) : 0;
        router_softmax_topk_warp<MAX_CHUNKS>(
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
    const int nt_valid = min(NT, N - t0);
    const uint16_t* w_row = W + static_cast<size_t>(row) * D;
    const float4* xp[NT];
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        acc[t] = 0.0f;
        xp[t] = reinterpret_cast<const float4*>(x + static_cast<size_t>(min(t0 + t, N - 1)) * D);
    }
    if ((D & 7) == 0 && (reinterpret_cast<uintptr_t>(w_row) & 15u) == 0u) {
        const uint4* wr4 = reinterpret_cast<const uint4*>(w_row);
        for (int i = lane; i < (D >> 3); i += 32) {
            const uint4 a = q4_router_ld_u4(wr4 + i);
            const float4 w03 = unpack_bf16x4(make_uint2(a.x, a.y));
            const float4 w47 = unpack_bf16x4(make_uint2(a.z, a.w));
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (t < nt_valid) {
                    const float4 b0 = xp[t][i * 2];
                    const float4 b1 = xp[t][i * 2 + 1];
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
    } else {
        const uint2* wr = reinterpret_cast<const uint2*>(w_row);
        for (int i = lane; i < (D >> 2); i += 32) {
            const float4 wf = unpack_bf16x4(q4_router_ld_u2(wr + i));
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (t < nt_valid) {
                    const float4 b = xp[t][i];
                    acc[t] += wf.x * b.x + wf.y * b.y + wf.z * b.z + wf.w * b.w;
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) {
        if (t < nt_valid) {
            acc[t] = warp_sum(acc[t]);
            if (lane == 0) out[static_cast<size_t>(t0 + t) * rows + row] = acc[t];
        }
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
    const int nt_valid = min(NT, N - t0);
    const float4* xp[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) xp[t] = reinterpret_cast<const float4*>(x + static_cast<size_t>(min(t0 + t, N - 1)) * D);
    if ((D & 7) == 0 && (reinterpret_cast<uintptr_t>(W) & 15u) == 0u) {
        const uint4* wr4[NR];
#pragma unroll
        for (int r = 0; r < NR; ++r) wr4[r] = reinterpret_cast<const uint4*>(W + static_cast<size_t>(min(row0 + r, rows - 1)) * D);
        for (int i = lane; i < (D >> 3); i += 32) {
            float4 w03[NR], w47[NR];
#pragma unroll
            for (int r = 0; r < NR; ++r) {
                const uint4 a = q4_router_ld_u4(wr4[r] + i);
                w03[r] = unpack_bf16x4(make_uint2(a.x, a.y));
                w47[r] = unpack_bf16x4(make_uint2(a.z, a.w));
            }
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (t >= nt_valid) break;
                const float4 b0 = xp[t][i * 2];
                const float4 b1 = xp[t][i * 2 + 1];
#pragma unroll
                for (int r = 0; r < NR; ++r) {
                    float s = fmaf(w03[r].x, b0.x, acc[r][t]);
                    s = fmaf(w03[r].y, b0.y, s);
                    s = fmaf(w03[r].z, b0.z, s);
                    s = fmaf(w03[r].w, b0.w, s);
                    s = fmaf(w47[r].x, b1.x, s);
                    s = fmaf(w47[r].y, b1.y, s);
                    s = fmaf(w47[r].z, b1.z, s);
                    acc[r][t] = fmaf(w47[r].w, b1.w, s);
                }
            }
        }
    } else {
        const uint2* wr[NR];
#pragma unroll
        for (int r = 0; r < NR; ++r) wr[r] = reinterpret_cast<const uint2*>(W + static_cast<size_t>(min(row0 + r, rows - 1)) * D);
        for (int i = lane; i < (D >> 2); i += 32) {
            float4 wf[NR];
#pragma unroll
            for (int r = 0; r < NR; ++r) wf[r] = unpack_bf16x4(q4_router_ld_u2(wr[r] + i));
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                if (t >= nt_valid) break;
                const float4 b = xp[t][i];
#pragma unroll
                for (int r = 0; r < NR; ++r) acc[r][t] += wf[r].x * b.x + wf[r].y * b.y + wf[r].z * b.z + wf[r].w * b.w;
            }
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

template <typename WType, int MAX_CHUNKS>
void launch_router_n_chunks(
    const WType* gate, const float* x, const WType* sgw, int E, int D, int top_k, int ntk, int N,
    float* logits, float* sg, int* idx, float* w, unsigned int* ctr, void* dp, int gx, cudaStream_t s) {
    switch (N) {
    case 2: k_router_n<WType, 2, MAX_CHUNKS><<<gx, 256, 0, s>>>(gate, x, sgw, E, D, top_k, ntk, logits, sg, idx, w, ctr, dp); return;
    case 3: k_router_n<WType, 3, MAX_CHUNKS><<<gx, 256, 0, s>>>(gate, x, sgw, E, D, top_k, ntk, logits, sg, idx, w, ctr, dp); return;
    case 4: k_router_n<WType, 4, MAX_CHUNKS><<<gx, 256, 0, s>>>(gate, x, sgw, E, D, top_k, ntk, logits, sg, idx, w, ctr, dp); return;
    case 5: k_router_n<WType, 5, MAX_CHUNKS><<<gx, 256, 0, s>>>(gate, x, sgw, E, D, top_k, ntk, logits, sg, idx, w, ctr, dp); return;
    case 6: k_router_n<WType, 6, MAX_CHUNKS><<<gx, 256, 0, s>>>(gate, x, sgw, E, D, top_k, ntk, logits, sg, idx, w, ctr, dp); return;
    case 7: k_router_n<WType, 7, MAX_CHUNKS><<<gx, 256, 0, s>>>(gate, x, sgw, E, D, top_k, ntk, logits, sg, idx, w, ctr, dp); return;
    case 8: k_router_n<WType, 8, MAX_CHUNKS><<<gx, 256, 0, s>>>(gate, x, sgw, E, D, top_k, ntk, logits, sg, idx, w, ctr, dp); return;
    default: return;
    }
}

template <typename WType>
void launch_router_fused(
    const WType* gate, const float* x, const WType* sgw, int E, int D, int top_k, bool norm_topk, int N,
    float* logits, float* sg, int* idx, float* w, unsigned int* ctr, cudaStream_t s, void* dedup_plan,
    int fast_router, int router_n) {
    if (!gate || !x || !sgw || !logits || !sg || !idx || !w || !ctr) return;
    if (!router_fused_shape_ok(E, D, top_k, N)) return;
    const bool fast = (fast_router >= 0) ? (fast_router != 0) : q4_router_env_d_router();
    const int ntk = norm_topk ? 1 : 0;
    const int gx = (E >> 3) + 1;
    void* dp = (dedup_plan != nullptr && N * top_k <= kRouterDedupMaxSlots) ? dedup_plan : nullptr;
    const int chunks = router_softmax_chunks(E);
#if defined(__HIP_PLATFORM_AMD__)
    namespace w7b = strata::kernels::swift_w7_moe_router_bridge;
    static_assert(w7b::kScratchBytes == 0 && w7b::kLdsBytes == 0, "q4_router W7 bridge requires SCR=0 and 0 B LDS");
    static_assert(w7b::kBf16WavesPerRow >= w7b::kBf16MinWavesPerRow, "q4_router must enforce multi-wave/row BF16");
    const bool w7_router_ok = w7b::can_wire_router_top8_w5(N, E, top_k);
    const bool w11_fused_router_on = strata::kernels::swift_w11_no_sh_fork_fused_router::env_enabled();
    const uint32_t w3_w4_mask = strata::swift_master::w3_w4_active_mask();
    (void) w7_router_ok;
    (void) w11_fused_router_on;
    (void) w3_w4_mask;
#endif
    if (fast && N >= 2 && N <= 8 && ((router_n >= 0) ? (router_n != 0) : q4_router_env_router_n())) {
        if (chunks <= 4) {
            launch_router_n_chunks<WType, 4>(gate, x, sgw, E, D, top_k, ntk, N, logits, sg, idx, w, ctr, dp, gx, s);
        } else if (chunks <= 8) {
            launch_router_n_chunks<WType, 8>(gate, x, sgw, E, D, top_k, ntk, N, logits, sg, idx, w, ctr, dp, gx, s);
        } else {
            launch_router_n_chunks<WType, 16>(gate, x, sgw, E, D, top_k, ntk, N, logits, sg, idx, w, ctr, dp, gx, s);
        }
        return;
    }
    if (chunks <= 2) {
        k_router<WType, 2><<<dim3(gx, N), 256, 0, s>>>(gate, x, sgw, E, D, top_k, ntk, logits, sg, idx, w, ctr, fast);
    } else if (chunks <= 4) {
        k_router<WType, 4><<<dim3(gx, N), 256, 0, s>>>(gate, x, sgw, E, D, top_k, ntk, logits, sg, idx, w, ctr, fast);
    } else if (chunks <= 8) {
        k_router<WType, 8><<<dim3(gx, N), 256, 0, s>>>(gate, x, sgw, E, D, top_k, ntk, logits, sg, idx, w, ctr, fast);
    } else {
        k_router<WType, 16><<<dim3(gx, N), 256, 0, s>>>(gate, x, sgw, E, D, top_k, ntk, logits, sg, idx, w, ctr, fast);
    }
}

template <typename WType>
void launch_gemv_pair(
    const WType* A, const WType* B, int rows_each, int D, const float* x, int N,
    float* out_a, float* out_b, cudaStream_t s, int fast_router, int router_n) {
    if (!A || !B || !x || !out_a || !out_b || rows_each <= 0 || D <= 0 || (D & 3) != 0 || N <= 0) return;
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

bool router_fused_ok(int E, int D, int top_k, int N) {
    return router_fused_shape_ok(E, D, top_k, N);
}

bool router_fused_builds_dedup_plan(int N, int top_k, int fast_router, int router_n) {
    if (N < 2 || N > 8 || top_k <= 0 || N * top_k > kRouterDedupMaxSlots) return false;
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

bool router_bf16_enabled() {
#if defined(__HIP_PLATFORM_AMD__)
    return q4_router_env_bf16() || strata::swift_master::w3_router::swift_bf16_router_w3_enabled();
#else
    return q4_router_env_bf16();
#endif
}

void router_fused_bf16(const uint16_t* gate, const float* x, const uint16_t* sgw, int E, int D, int top_k, bool norm_topk, int N, float* logits, float* sg, int* idx, float* w, unsigned int* ctr, cudaStream_t s, void* dedup_plan, int fast_router, int router_n) {
#if defined(__HIP_PLATFORM_AMD__)
    namespace w7b = strata::kernels::swift_w7_moe_router_bridge;
    // Enforce multi-wave/row BF16 MMVF eligibility (rejects 1-wave/row -2.94% regression trap).
    const bool w5_bf16_ok = w7b::can_wire_bf16_mmvf_w5(
        static_cast<int64_t>(D), static_cast<int64_t>(E), static_cast<int64_t>(N), w7b::kBf16WavesPerRow);
    (void) w5_bf16_ok;
#endif
    launch_router_fused(gate, x, sgw, E, D, top_k, norm_topk, N, logits, sg, idx, w, ctr, s, dedup_plan, fast_router, router_n);
}

void gemv_bf16_pair(const uint16_t* A, const uint16_t* B, int rows_each, int D, const float* x, int N, float* out_a, float* out_b, cudaStream_t s) {
    launch_gemv_pair(A, B, rows_each, D, x, N, out_a, out_b, s, -1, -1);
}

void gemv_bf16(const uint16_t* W, int rows, int D, const float* x, int N, float* out, cudaStream_t s) {
    if (!W || !x || !out || rows <= 0 || D <= 0 || (D & 3) != 0 || N <= 0) return;
#if defined(__HIP_PLATFORM_AMD__)
    namespace w7b = strata::kernels::swift_w7_moe_router_bridge;
    const bool w5_bf16_mmvf_ok = w7b::can_wire_bf16_mmvf_w5(
        static_cast<int64_t>(D), static_cast<int64_t>(rows), static_cast<int64_t>(N), w7b::kBf16WavesPerRow);
    (void) w5_bf16_mmvf_ok;
#endif
    if (N <= 1) k_gemv_bf16<1><<<dim3((rows + 3) >> 2, N), 128, 0, s>>>(W, rows, D, x, N, out);
    else if (N <= 4) k_gemv_bf16<4><<<dim3((rows + 3) >> 2, (N + 3) >> 2), 128, 0, s>>>(W, rows, D, x, N, out);
    else if (N >= 64 && (rows & 3) == 0 && (D & 3) == 0) k_gemv_bf16_rows<8, 4><<<dim3((rows + 15) >> 4, (N + 7) >> 3), 128, 0, s>>>(W, rows, D, x, N, out);
    else k_gemv_bf16<8><<<dim3((rows + 3) >> 2, (N + 7) >> 3), 128, 0, s>>>(W, rows, D, x, N, out);
}

}  // namespace strata::q4lite::gpu
