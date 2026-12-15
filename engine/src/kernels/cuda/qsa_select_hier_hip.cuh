// src/kernels/cuda/qsa_select_hier_hip.cuh - opt-in gfx1101 Wave32 QSA pooled-key
// min/max hierarchy and exact coarse-to-fine pruning scorer (Shelf RDNA3 port).
// Included by qsa_select.cu inside namespace strata::kernels before qsa_select_two_pass.cuh.
//
// Opt-in via STRATA_SHELF_QSA_HIER=1 (default OFF -> delta KLD = 0.0).
// Built on-the-fly per layer/chunk inside caller scratch (m.attn) from live pooled keys,
// so KV rollback and cache rebuild are automatically exact with zero persistent VRAM overhead.
// Pruning uses a strict conservative upper bound (including FP32 rounding margin, ReLU,
// NaN/Inf -> +INF guard, and strict `< tau` to preserve exact tie ordering); the tail block
// (b == n_bid, dead key + 1e9f bonus) is always scored directly by block_scores_tail_kernel.
#pragma once

#if defined(__HIPCC__)
namespace {

constexpr int HIER_G = 16;                                // pooled key blocks per super-block (64 tokens)
constexpr int HIER_Q = 8;                                 // queries shared per coarse CTA (8x fewer min/max reads)
constexpr int HIER_T = 256;                               // threads per CTA (8 Wave32 warps)
constexpr int HIER_W = HIER_T / 32;                       // 8 warps per CTA
constexpr int HIER_SEED_MAX = 48;                         // seeded super-blocks per query (768 blocks >= K=513)
constexpr int HIER_SEED_BLOCKS_MAX = HIER_SEED_MAX * HIER_G;

struct HierLayout {
    uint64_t k_min = 0;     // [n_super * IDX_DIM] float
    uint64_t k_max = 0;     // [n_super * IDX_DIM] float
    uint64_t ub = 0;        // [nq_cap * n_super] float
    uint64_t surv_sb = 0;   // [nq_cap * n_super] int32_t
    uint64_t surv_cnt = 0;  // [nq_cap] int32_t
    uint64_t total = 0;
};

inline HierLayout hier_layout(int64_t nq_cap, int64_t max_blocks) {
    auto up = [](uint64_t v) { return (v + 255u) & ~uint64_t(255u); };
    const uint64_t n_super = (uint64_t) ((max_blocks + HIER_G - 1) / HIER_G);
    HierLayout l;
    uint64_t o = 0;
    l.k_min    = o; o += up(n_super * (uint64_t) IDX_DIM * sizeof(float));
    l.k_max    = o; o += up(n_super * (uint64_t) IDX_DIM * sizeof(float));
    l.ub       = o; o += up((uint64_t) nq_cap * n_super * sizeof(float));
    l.surv_sb  = o; o += up((uint64_t) nq_cap * n_super * sizeof(int32_t));
    l.surv_cnt = o; o += up((uint64_t) nq_cap * sizeof(int32_t));
    l.total    = o;
    return l;
}

__device__ __forceinline__ float hier_pos_inf() { return __int_as_float(0x7f800000); }
__device__ __forceinline__ float hier_neg_inf() { return __int_as_float(0xff800000); }
__device__ __forceinline__ float hier_key_float(uint32_t k) {
    return __uint_as_float((k & 0x80000000u) ? (k & 0x7fffffffu) : ~k);
}

// Kernel 1: Build elementwise min/max bounds over HIER_G=16 pooled key blocks per super-block.
// 1 Wave32 warp per super-block (lane 0..31 owns float4 slice lane*4..lane*4+3).
// Non-finite inputs widen the bound to [-inf, +inf] so that super-block is never pruned.
__global__ void __launch_bounds__(HIER_T, 4) hier_build_minmax_kernel(const float* __restrict__ pooled,
                                                                      int64_t n_blocks,
                                                                      float* __restrict__ k_min,
                                                                      float* __restrict__ k_max) {
    const int64_t s = (int64_t) blockIdx.x * HIER_W + (threadIdx.x >> 5);
    const int64_t b0 = s * HIER_G;
    if (b0 >= n_blocks) return;
    const int lane = threadIdx.x & 31;
    const int64_t b1 = (b0 + HIER_G < n_blocks) ? (b0 + HIER_G) : n_blocks;
    float4 mn = *reinterpret_cast<const float4*>(pooled + b0 * IDX_DIM + lane * 4);
    float4 mx = mn;
    auto check_nf = [&](float v, float& lo, float& hi) {
        if (!isfinite(v)) { lo = hier_neg_inf(); hi = hier_pos_inf(); }
    };
    check_nf(mn.x, mn.x, mx.x);
    check_nf(mn.y, mn.y, mx.y);
    check_nf(mn.z, mn.z, mx.z);
    check_nf(mn.w, mn.w, mx.w);
    for (int64_t b = b0 + 1; b < b1; ++b) {
        const float4 v = *reinterpret_cast<const float4*>(pooled + b * IDX_DIM + lane * 4);
        if (isfinite(v.x)) { mn.x = fminf(mn.x, v.x); mx.x = fmaxf(mx.x, v.x); } else { mn.x = hier_neg_inf(); mx.x = hier_pos_inf(); }
        if (isfinite(v.y)) { mn.y = fminf(mn.y, v.y); mx.y = fmaxf(mx.y, v.y); } else { mn.y = hier_neg_inf(); mx.y = hier_pos_inf(); }
        if (isfinite(v.z)) { mn.z = fminf(mn.z, v.z); mx.z = fmaxf(mx.z, v.z); } else { mn.z = hier_neg_inf(); mx.z = hier_pos_inf(); }
        if (isfinite(v.w)) { mn.w = fminf(mn.w, v.w); mx.w = fmaxf(mx.w, v.w); } else { mn.w = hier_neg_inf(); mx.w = hier_pos_inf(); }
    }
    *reinterpret_cast<float4*>(k_min + s * IDX_DIM + lane * 4) = mn;
    *reinterpret_cast<float4*>(k_max + s * IDX_DIM + lane * 4) = mx;
}

// Kernel 2: Coarse conservative FP32 upper bound ub[qi][s] across HIER_Q=8 queries per CTA.
// Reads k_min/k_max once per super-block for 8 queries (16x less key bandwidth than fine scoring).
__global__ void __launch_bounds__(HIER_T, 2) hier_coarse_ub_kernel(const float* __restrict__ k_min,
                                                                   const float* __restrict__ k_max,
                                                                   const float* __restrict__ q_idx,
                                                                   const int32_t* __restrict__ steps,
                                                                   int64_t nq, int64_t n_super,
                                                                   int64_t n_super_stride,
                                                                   float* __restrict__ ub) {
    __shared__ __align__(16) float qs[HIER_Q * IDX_HEADS * IDX_DIM];
    __shared__ int64_t s_nbid[HIER_Q];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int64_t q0 = (int64_t) blockIdx.y * HIER_Q;
    const int nq_loc = (int) ((nq - q0 < HIER_Q) ? (nq - q0) : HIER_Q);
    if (t < nq_loc) s_nbid[t] = __ldg(steps + (q0 + t) * kStepCount + kStepNBid);
    for (int i = t; i < nq_loc * IDX_HEADS * IDX_DIM; i += HIER_T) {
        qs[i] = q_idx[q0 * IDX_HEADS * IDX_DIM + i];
    }
    STRATA_HIP_LDS_BARRIER();
    const int64_t s = (int64_t) blockIdx.x * HIER_W + warp;
    if (s >= n_super) return;
    const float4 mn = *reinterpret_cast<const float4*>(k_min + s * IDX_DIM + lane * 4);
    const float4 mx = *reinterpret_cast<const float4*>(k_max + s * IDX_DIM + lane * 4);
    const float4 kabs = make_float4(fmaxf(fabsf(mn.x), fabsf(mx.x)), fmaxf(fabsf(mn.y), fabsf(mx.y)),
                                    fmaxf(fabsf(mn.z), fabsf(mx.z)), fmaxf(fabsf(mn.w), fabsf(mx.w)));
    const int64_t sb_first = s * HIER_G;
    for (int ql = 0; ql < nq_loc; ++ql) {
        if (sb_first >= s_nbid[ql]) continue;
        const float* q = qs + ql * IDX_HEADS * IDX_DIM + lane * 4;
        float score_ub = 0.0f;
        bool bad = false;
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h) {
            const float4 q4 = *reinterpret_cast<const float4*>(q + h * IDX_DIM);
            float p = (q4.x >= 0.0f ? q4.x * mx.x : q4.x * mn.x) +
                      (q4.y >= 0.0f ? q4.y * mx.y : q4.y * mn.y) +
                      (q4.z >= 0.0f ? q4.z * mx.z : q4.z * mn.z) +
                      (q4.w >= 0.0f ? q4.w * mx.w : q4.w * mn.w);
            float a = fabsf(q4.x) * kabs.x + fabsf(q4.y) * kabs.y +
                      fabsf(q4.z) * kabs.z + fabsf(q4.w) * kabs.w;
            p = qsa_warp_sum_f32(p);
            a = qsa_warp_sum_f32(a);
            // Conservative Higham FP32 rounding bound: 1e-5f > 16 * gamma_12, plus subnormal margin 1e-6f.
            const float d_ub = p + 1e-5f * a + 1e-6f;
            if (!isfinite(d_ub)) bad = true;
            score_ub += (d_ub > 0.0f) ? d_ub : 0.0f;
        }
        if (lane == 0) {
            // Extra 2 ppm margin covers the 3 head-sum additions cleanly.
            ub[(q0 + ql) * n_super_stride + s] = bad ? hier_pos_inf() : (score_ub * 1.000002f);
        }
    }
}

// 4-pass 8-bit parallel descending radix select for the k-th largest order_key (1-indexed) over vals[0..n-1].
__device__ __forceinline__ uint32_t hier_radix_kth(const float* vals, int n, int k,
                                                   int* s_hist, int* s_w, int* s_digit, int* s_above) {
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    uint32_t prefix = 0;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        s_hist[t] = 0;
        STRATA_HIP_LDS_BARRIER();
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        for (int i = t; i < n; i += HIER_T) {
            const uint32_t key = order_key(vals[i]);
            if ((key & hi_mask) == (prefix & hi_mask)) atomicAdd(&s_hist[(key >> shift) & 255u], 1);
        }
        STRATA_HIP_LDS_BARRIER();
        const int v = s_hist[255 - t];
        const int x = qsa_warp_incl_scan_i32(v, lane);
        if (lane == 31) s_w[warp] = x;
        STRATA_HIP_LDS_BARRIER();
        int off = 0;
        for (int w = 0; w < warp; ++w) off += s_w[w];
        const int incl = x + off;
        const int before = above + incl - v;
        if (before < k && (above + incl >= k || t == 255)) {
            *s_digit = 255 - t;
            *s_above = before;
        } else if (t == 0 && above >= k) {
            *s_digit = 255;
            *s_above = above;
        }
        STRATA_HIP_LDS_BARRIER();
        prefix |= (uint32_t) (*s_digit) << shift;
        above = *s_above;
    }
    return prefix;
}

// Exact block_scores_kernel FP32 dot product + Wave32 DPP warp sum + ReLU across IDX_HEADS=4 heads.
__device__ __forceinline__ float hier_exact_block_score(const float* __restrict__ pooled,
                                                        const float* __restrict__ s_q,
                                                        int64_t b, int lane) {
    const float4 k4 = *reinterpret_cast<const float4*>(pooled + b * IDX_DIM + lane * 4);
    const float* q = s_q + lane * 4;
    float score = 0.0f;
#pragma unroll
    for (int h = 0; h < IDX_HEADS; ++h) {
        const float4 q4 = *reinterpret_cast<const float4*>(q + h * IDX_DIM);
        float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
        d = qsa_warp_sum_f32(d);
        score += d > 0.0f ? d : 0.0f;
    }
    return score;
}

// Kernel 3: Per-query seed scoring + guaranteed exact cutoff tau + super-block pruning.
// Grid: (nq), Block: HIER_T=256 (8 Wave32 warps). Total LDS: ~6.4 KiB.
__global__ void __launch_bounds__(HIER_T, 4) hier_seed_and_prune_kernel(const float* __restrict__ pooled,
                                                                        const float* __restrict__ q_idx,
                                                                        const int32_t* __restrict__ steps,
                                                                        int64_t max_blocks, int64_t n_super_stride,
                                                                        float* __restrict__ ub,
                                                                        float* __restrict__ scores,
                                                                        int32_t* __restrict__ surv_sb,
                                                                        int32_t* __restrict__ surv_cnt) {
    __shared__ __align__(16) float s_q[IDX_HEADS * IDX_DIM];
    __shared__ __align__(16) float s_seed_scores[HIER_SEED_BLOCKS_MAX];
    __shared__ __align__(16) int32_t s_seed_sb[HIER_SEED_MAX];
    __shared__ __align__(16) int s_hist[256];
    __shared__ int s_w[HIER_W], s_digit, s_above, s_seed_n, s_surv_n;

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = __ldg(st + kStepNKv);
    const int64_t n_bid = __ldg(st + kStepNBid);
    const int64_t width = __ldg(st + kStepWidth);
    if (n_kv <= width || n_bid <= 0) {
        if (t == 0) surv_cnt[qi] = 0;
        return;
    }
    const int q_super = (int) ((n_bid + HIER_G - 1) / HIER_G);
    const int K = (int) ((width + R - 1) / R);
    int32_t* surv_row = surv_sb + qi * n_super_stride;
    // Fallback for short queries or non-standard large widths: pass all super-blocks to exact rescore.
    if (q_super <= HIER_SEED_MAX || K > (HIER_SEED_MAX - 1) * HIER_G || K <= 0) {
        for (int s = t; s < q_super; s += HIER_T) surv_row[s] = s;
        if (t == 0) surv_cnt[qi] = q_super;
        return;
    }

    float* ub_row = ub + qi * n_super_stride;
    float* sc_row = scores + qi * max_blocks;
    if (t == 0) { s_seed_n = 0; s_surv_n = 0; }
    for (int i = t; i < IDX_HEADS * IDX_DIM; i += HIER_T) s_q[i] = q_idx[qi * IDX_HEADS * IDX_DIM + i];

    // Step A: Find HIER_SEED_MAX-th largest coarse upper bound across q_super super-blocks.
    const uint32_t ub_thr = hier_radix_kth(ub_row, q_super, HIER_SEED_MAX, s_hist, s_w, &s_digit, &s_above);

    // Step B: Collect up to HIER_SEED_MAX top super-blocks (strictly above first, then ties).
    // Mark collected super-blocks with sentinel -2.0f in ub_row so Step E skips them cleanly.
    for (int s = t; s < q_super; s += HIER_T) {
        if (order_key(ub_row[s]) > ub_thr) {
            const int p = atomicAdd(&s_seed_n, 1);
            if (p < HIER_SEED_MAX) { s_seed_sb[p] = s; ub_row[s] = -2.0f; }
        }
    }
    STRATA_HIP_LDS_BARRIER();
    for (int s = t; s < q_super; s += HIER_T) {
        if (order_key(ub_row[s]) == ub_thr) {
            const int p = atomicAdd(&s_seed_n, 1);
            if (p < HIER_SEED_MAX) { s_seed_sb[p] = s; ub_row[s] = -2.0f; }
        }
    }
    STRATA_HIP_LDS_BARRIER();
    const int seed_n = (s_seed_n < HIER_SEED_MAX) ? s_seed_n : HIER_SEED_MAX;
    const int seed_slots = seed_n * HIER_G;

    // Step C: Score all fine blocks in the seeded super-blocks with exact block_scores_kernel FP32 arithmetic.
    for (int idx = warp; idx < seed_slots; idx += HIER_W) {
        const int32_t sb = s_seed_sb[idx / HIER_G];
        const int64_t b = (int64_t) sb * HIER_G + (idx % HIER_G);
        if (b < n_bid) {
            const float score = hier_exact_block_score(pooled, s_q, b, lane);
            if (lane == 0) {
                sc_row[b] = score;
                s_seed_scores[idx] = score;
            }
        } else if (lane == 0) {
            s_seed_scores[idx] = -1.0f;
        }
    }
    STRATA_HIP_LDS_BARRIER();

    // Step D: Compute exact cutoff tau = K-th largest exact block score among seeded blocks.
    // Because K * R >= width cells achieve >= tau, true top-k threshold T is guaranteed >= tau.
    const uint32_t tau_key = hier_radix_kth(s_seed_scores, seed_slots, K, s_hist, s_w, &s_digit, &s_above);
    const float tau = (tau_key > 0x80000000u) ? hier_key_float(tau_key) : 0.0f;

    // Step E: Prune super-blocks with strict ub < tau (preserving ties and +INF), list survivors.
    for (int s = t; s < q_super; s += HIER_T) {
        const float u = ub_row[s];
        if (u == -2.0f) continue;   // already scored in Step C
        if (u < tau) {
            const int64_t b0 = (int64_t) s * HIER_G;
            const int64_t b1 = (b0 + HIER_G < n_bid) ? (b0 + HIER_G) : n_bid;
            for (int64_t b = b0; b < b1; ++b) sc_row[b] = -1.0f;
        } else {
            const int pos = atomicAdd(&s_surv_n, 1);
            surv_row[pos] = s;
        }
    }
    STRATA_HIP_LDS_BARRIER();
    if (t == 0) surv_cnt[qi] = s_surv_n;
}

// Kernel 4: Exact FP32 rescore of surviving unseeded super-blocks only.
// Grid: (4, nq), Block: HIER_T=256 (8 Wave32 warps).
__global__ void __launch_bounds__(HIER_T, 4) hier_fine_rescore_kernel(const float* __restrict__ pooled,
                                                                      const float* __restrict__ q_idx,
                                                                      const int32_t* __restrict__ steps,
                                                                      int64_t max_blocks, int64_t n_super_stride,
                                                                      const int32_t* __restrict__ surv_sb,
                                                                      const int32_t* __restrict__ surv_cnt,
                                                                      float* __restrict__ scores) {
    const int64_t qi = blockIdx.y;
    const int32_t n_surv = __ldg(surv_cnt + qi);
    if (n_surv <= 0) return;
    __shared__ __align__(16) float s_q[IDX_HEADS * IDX_DIM];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    for (int i = t; i < IDX_HEADS * IDX_DIM; i += HIER_T) s_q[i] = q_idx[qi * IDX_HEADS * IDX_DIM + i];
    STRATA_HIP_LDS_BARRIER();
    const int64_t n_bid = __ldg(steps + qi * kStepCount + kStepNBid);
    const int32_t* surv_row = surv_sb + qi * n_super_stride;
    float* sc_row = scores + qi * max_blocks;
    const int64_t total_blocks = (int64_t) n_surv * HIER_G;
    const int64_t stride = (int64_t) gridDim.x * HIER_W;
    for (int64_t idx = (int64_t) blockIdx.x * HIER_W + warp; idx < total_blocks; idx += stride) {
        const int32_t sb = surv_row[idx / HIER_G];
        const int64_t b = (int64_t) sb * HIER_G + (idx % HIER_G);
        if (b >= n_bid) continue;
        const float score = hier_exact_block_score(pooled, s_q, b, lane);
        if (lane == 0) sc_row[b] = score;
    }
}

static bool qsa_hier_hip_device_ok() {
    const auto* p = qsa_current_device_props();
    return p != nullptr && p->warp_size == 32 && gfx_arch_is(p->gcn_arch_name, "gfx1101");
}

}  // namespace
#endif  // defined(__HIPCC__)
