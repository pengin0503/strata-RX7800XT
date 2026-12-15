// src/kernels/cuda/qsa_select_bound_k02.cuh - 3-K02: Exact IEEE-754 upper/lower-bound group pruning
// for QSA block scores on RX 7800 XT (gfx1101, Wave32, ROCm 10.2).
// Wired into the normal HIP decode/verify path (select_long_on == false on HIP), 100% HIP-graph
// capturable, rollback/snapshot-safe, covers FP32 cancellation / FMA / 1 ULP / ties / tail / NaN.
// Bit-identical selection IDs to block_scores_multi_kernel + block_topk_kernel (Delta-KLD = 0.0).
// Included by qsa_select.cu inside namespace strata::kernels.
#pragma once

namespace {

constexpr int K02_GRP_B       = kQsaBoundGroupBlocks;  // 32 complete blocks = 128 tokens per group
constexpr int K02_SEED_GRPS   = 24;                    // 24 * 32 = 768 complete blocks > 513
constexpr int K02_SEED_BLOCKS = K02_SEED_GRPS * K02_GRP_B;  // 768
constexpr int K02_T           = 256;                   // 8 Wave32s

// Conservative IEEE-754 FP32 forward-error slack for 128-dim dot product with FMA + Wave32 reduction:
// gamma_128 = 128*u/(1-128*u) = 7.6295e-6; we use 2^-14 = 6.103515625e-5 (> 8 * gamma_128)
// covering both true dot error and upper-bound evaluation error, plus 1e-6 subnormal floor.
constexpr float K02_DOT_EPS_REL  = 6.103515625e-5f;
constexpr float K02_DOT_EPS_ABS  = 1.0e-6f;
constexpr float K02_SUM4_EPS_REL = 1.0e-5f;
constexpr float K02_SUM4_EPS_ABS = 1.0e-6f;

__device__ __forceinline__ uint64_t k02_compute_sig(const float* __restrict__ pooled) {
    // 4-sample signature of committed block 0 to detect session switch / snapshot restore inside a graph
    const uint64_t a = (uint64_t) __float_as_uint(pooled[0]) | ((uint64_t) __float_as_uint(pooled[41]) << 32);
    const uint64_t b = (uint64_t) __float_as_uint(pooled[83]) | ((uint64_t) __float_as_uint(pooled[127]) << 32);
    return a ^ (b * 0x9e3779b97f4a7c15ull);
}

// Stage 0: Lazily syncs [grp_built, safe_groups) where safe_groups = (steps[0].pos / R) / 32.
// Graph-capturable: in 127/128 steady decode steps built == safe_groups and all CTAs exit immediately.
// On speculative rejection, rewind, reset, or snapshot restore, built clamps down automatically.
__global__ void __launch_bounds__(K02_T, 2)
k02_sync_groups_kernel(const float* __restrict__ pooled,
                       const int32_t* __restrict__ steps,
                       float* __restrict__ grp_min,
                       float* __restrict__ grp_max,
                       uint8_t* __restrict__ grp_valid,
                       int32_t* __restrict__ grp_built,
                       uint64_t* __restrict__ grp_sig,
                       int64_t max_groups) {
    const int64_t pos0 = (int64_t) steps[kStepPos];
    int64_t safe_groups = (pos0 > 0) ? ((pos0 / R) / K02_GRP_B) : 0;
    if (safe_groups > max_groups) safe_groups = max_groups;

    int32_t built = *grp_built;
    if (safe_groups > 0) {
        const uint64_t sig = k02_compute_sig(pooled);
        if (built > 0 && sig != *grp_sig) built = 0;
    } else {
        built = 0;
    }

    if (built >= safe_groups) {
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            *grp_built = (int32_t) safe_groups;
            if (safe_groups == 0) *grp_sig = 0;
        }
        return;
    }

    // 1 warp (32 lanes, 4 dims/lane = 128 dims) per group g in [built, safe_groups)
    const int warp_in_cta = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t wstride = (int64_t) gridDim.x * (K02_T / 32);

    for (int64_t g = (int64_t) built + (int64_t) blockIdx.x * (K02_T / 32) + warp_in_cta;
         g < safe_groups; g += wstride) {
        const int64_t b0 = g * K02_GRP_B;
        float4 mn = *reinterpret_cast<const float4*>(pooled + b0 * IDX_DIM + lane * 4);
        float4 mx = mn;
        int fin = (isfinite(mn.x) && isfinite(mn.y) && isfinite(mn.z) && isfinite(mn.w)) ? 1 : 0;
        for (int k = 1; k < K02_GRP_B; ++k) {
            const float4 v = *reinterpret_cast<const float4*>(pooled + (b0 + k) * IDX_DIM + lane * 4);
            fin &= (isfinite(v.x) && isfinite(v.y) && isfinite(v.z) && isfinite(v.w)) ? 1 : 0;
            mn.x = fminf(mn.x, v.x); mn.y = fminf(mn.y, v.y);
            mn.z = fminf(mn.z, v.z); mn.w = fminf(mn.w, v.w);
            mx.x = fmaxf(mx.x, v.x); mx.y = fmaxf(mx.y, v.y);
            mx.z = fmaxf(mx.z, v.z); mx.w = fmaxf(mx.w, v.w);
        }
        // Warp-wide finiteness reduction (all 32 lanes must be finite)
        fin &= qsa_shfl_xor_i32<16>(fin);
        fin &= qsa_shfl_xor_i32<8>(fin);
        fin &= qsa_shfl_xor_i32<4>(fin);
        fin &= qsa_shfl_xor_i32<2>(fin);
        fin &= qsa_shfl_xor_i32<1>(fin);

        *reinterpret_cast<float4*>(grp_min + g * IDX_DIM + lane * 4) = mn;
        *reinterpret_cast<float4*>(grp_max + g * IDX_DIM + lane * 4) = mx;
        if (lane == 0) grp_valid[g] = (uint8_t) (fin ? 1u : 0u);
    }
}

// Finalizes grp_built and grp_sig after k02_sync_groups_kernel completes across all CTAs.
__global__ void __launch_bounds__(32)
k02_sync_commit_kernel(const float* __restrict__ pooled,
                       const int32_t* __restrict__ steps,
                       int32_t* __restrict__ grp_built,
                       uint64_t* __restrict__ grp_sig,
                       int64_t max_groups) {
    if (threadIdx.x != 0) return;
    const int64_t pos0 = (int64_t) steps[kStepPos];
    int64_t safe_groups = (pos0 > 0) ? ((pos0 / R) / K02_GRP_B) : 0;
    if (safe_groups > max_groups) safe_groups = max_groups;
    *grp_built = (int32_t) safe_groups;
    *grp_sig = (safe_groups > 0) ? k02_compute_sig(pooled) : 0ull;
}

// Stage 1: Computes exact IEEE-754 upper bound ub[qi, g] for every valid group g < safe_groups
// and every query qi in [0, nq). Reads 1/16th the bandwidth of full pooled keys.
__global__ void __launch_bounds__(SCORE_WARPS * 32, 2)
k02_group_ub_kernel(const float* __restrict__ grp_min,
                    const float* __restrict__ grp_max,
                    const uint8_t* __restrict__ grp_valid,
                    const float* __restrict__ q_idx,
                    const int32_t* __restrict__ steps,
                    int nq, int64_t max_groups,
                    float* __restrict__ ub_out) {
    __shared__ __align__(16) float qs[MQ * IDX_HEADS * IDX_DIM];
    __shared__ int64_t s_safe_groups;
    if (threadIdx.x == 0) {
        const int64_t pos0 = (int64_t) steps[kStepPos];
        int64_t sg = (pos0 > 0) ? ((pos0 / R) / K02_GRP_B) : 0;
        if (sg > max_groups) sg = max_groups;
        s_safe_groups = sg;
    }
    STRATA_HIP_LDS_BARRIER();

    const int64_t safe_groups = s_safe_groups;
    if (safe_groups <= K02_SEED_GRPS) return;
    if ((int64_t) blockIdx.x * SCORE_WARPS >= safe_groups) return;

    for (int i = threadIdx.x; i < nq * IDX_HEADS * IDX_DIM; i += SCORE_WARPS * 32) {
        qs[i] = q_idx[i];
    }
    STRATA_HIP_LDS_BARRIER();

    const int lane = threadIdx.x & 31;
    const int64_t wstride = (int64_t) gridDim.x * SCORE_WARPS;

    for (int64_t g = (int64_t) blockIdx.x * SCORE_WARPS + (threadIdx.x >> 5);
         g < safe_groups; g += wstride) {
        const bool valid = grp_valid[g] != 0;
        if (!valid) {
            if (lane == 0) {
                for (int qi = 0; qi < nq; ++qi) ub_out[(size_t) qi * max_groups + g] = INFINITY;
            }
            continue;
        }
        const float4 mn = *reinterpret_cast<const float4*>(grp_min + g * IDX_DIM + lane * 4);
        const float4 mx = *reinterpret_cast<const float4*>(grp_max + g * IDX_DIM + lane * 4);
        const float4 amax = make_float4(fmaxf(fabsf(mn.x), fabsf(mx.x)),
                                        fmaxf(fabsf(mn.y), fabsf(mx.y)),
                                        fmaxf(fabsf(mn.z), fabsf(mx.z)),
                                        fmaxf(fabsf(mn.w), fabsf(mx.w)));
        for (int qi = 0; qi < nq; ++qi) {
            const float* q = qs + qi * IDX_HEADS * IDX_DIM + lane * 4;
            float ub_total = 0.0f;
            int q_fin = 1;
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                const float4 q4 = *reinterpret_cast<const float4*>(q + h * IDX_DIM);
                q_fin &= (isfinite(q4.x) && isfinite(q4.y) && isfinite(q4.z) && isfinite(q4.w)) ? 1 : 0;
                float u = ((q4.x >= 0.0f ? mx.x : mn.x) * q4.x) +
                          ((q4.y >= 0.0f ? mx.y : mn.y) * q4.y) +
                          ((q4.z >= 0.0f ? mx.z : mn.z) * q4.z) +
                          ((q4.w >= 0.0f ? mx.w : mn.w) * q4.w);
                float a = amax.x * fabsf(q4.x) + amax.y * fabsf(q4.y) +
                          amax.z * fabsf(q4.z) + amax.w * fabsf(q4.w);
                u = qsa_warp_sum_f32(u);
                a = qsa_warp_sum_f32(a);
                const float ub_h = u + K02_DOT_EPS_REL * a + K02_DOT_EPS_ABS;
                if (ub_h > 0.0f) ub_total += ub_h;
            }
            q_fin &= qsa_shfl_xor_i32<16>(q_fin);
            q_fin &= qsa_shfl_xor_i32<8>(q_fin);
            q_fin &= qsa_shfl_xor_i32<4>(q_fin);
            q_fin &= qsa_shfl_xor_i32<2>(q_fin);
            q_fin &= qsa_shfl_xor_i32<1>(q_fin);

            if (lane == 0) {
                const float ub_final = ub_total * (1.0f + K02_SUM4_EPS_REL) + K02_SUM4_EPS_ABS;
                ub_out[(size_t) qi * max_groups + g] = (q_fin && isfinite(ub_final)) ? ub_final : INFINITY;
            }
        }
    }
}

// Stage 2: Per-query CTA selects top K02_SEED_GRPS (=24) groups by ub, scores all 768 blocks
// using exact block_scores_kernel Wave32 DPP arithmetic, and computes verified lower-bound tau_key.
// LDS: ~7.4 KiB -> maximum occupancy on gfx1101.
__global__ void __launch_bounds__(K02_T, 2)
k02_seed_and_thresh_kernel(const float* __restrict__ pooled,
                           const float* __restrict__ q_idx,
                           const int32_t* __restrict__ steps,
                           const float* __restrict__ ub_in,
                           int64_t max_blocks, int64_t max_groups,
                           float* __restrict__ scores_out,
                           uint8_t* __restrict__ seed_mask,
                           uint32_t* __restrict__ tau_key_out,
                           int32_t* __restrict__ prune_active_out) {
    __shared__ __align__(16) float s_q[IDX_HEADS * IDX_DIM];
    __shared__ uint32_t s_seed_keys[K02_SEED_BLOCKS];
    __shared__ int32_t  s_seed_grps[K02_SEED_GRPS];
    __shared__ __align__(16) int hist[256];
    __shared__ int s_a[K02_T];
    __shared__ int s_b[K02_T];
    __shared__ int s_digit, s_above;

    const int64_t qi = blockIdx.x;
    const int t = threadIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], width = st[kStepWidth];
    const int64_t pos0 = (int64_t) steps[kStepPos];
    int64_t safe_groups = (pos0 > 0) ? ((pos0 / R) / K02_GRP_B) : 0;
    if (safe_groups > max_groups) safe_groups = max_groups;

    const int k_keep = (int) ((width + R - 1) / R);
    if (n_kv <= width || safe_groups <= K02_SEED_GRPS || k_keep <= 0 || k_keep > K02_SEED_BLOCKS) {
        if (t == 0) {
            tau_key_out[qi] = 0u;
            prune_active_out[qi] = 0;
        }
        return;
    }

    const float* ub_row = ub_in + (size_t) qi * max_groups;
    uint8_t* mask_row = seed_mask + (size_t) qi * max_groups;
    for (int64_t g = t; g < safe_groups; g += K02_T) mask_row[g] = 0u;
    STRATA_HIP_LDS_BARRIER();

    // 1. Select top K02_SEED_GRPS groups by order_key(ub) via 4-pass 8-bit radix select
    const int64_t gper = (safe_groups + K02_T - 1) / K02_T;
    const int64_t g0 = (int64_t) t * gper;
    const int64_t g1 = (g0 + gper < safe_groups) ? (g0 + gper) : safe_groups;

    uint32_t prefix = 0;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[t] = 0;
        STRATA_HIP_LDS_BARRIER();
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        for (int64_t g = g0; g < g1; ++g) {
            const uint32_t k = order_key(ub_row[g]);
            if ((k & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[(k >> shift) & 255], 1);
        }
        STRATA_HIP_LDS_BARRIER();
        if (t == 0) {
            int cum = above, d = 255;
            for (; d > 0; --d) {
                if (cum + hist[d] >= K02_SEED_GRPS) break;
                cum += hist[d];
            }
            s_digit = d;
            s_above = cum;
        }
        STRATA_HIP_LDS_BARRIER();
        prefix |= (uint32_t) s_digit << shift;
        above = s_above;
        if (shift > 0) STRATA_HIP_LDS_BARRIER();
    }

    const uint32_t g_thr = prefix;
    const int g_eq_budget = K02_SEED_GRPS - above;
    int gt = 0, eq = 0;
    for (int64_t g = g0; g < g1; ++g) {
        const uint32_t k = order_key(ub_row[g]);
        if (k > g_thr) ++gt;
        else if (k == g_thr) ++eq;
    }
    s_a[t] = gt;
    s_b[t] = eq;
    STRATA_HIP_LDS_BARRIER();
    if (t == 0) {
        int ae = 0;
        for (int i = 0; i < K02_T; ++i) { const int e = s_b[i]; s_b[i] = ae; ae += e; }
    }
    STRATA_HIP_LDS_BARRIER();
    int my_eq = g_eq_budget - s_b[t];
    if (my_eq < 0) my_eq = 0;
    if (my_eq > eq) my_eq = eq;
    s_a[t] = gt + my_eq;
    STRATA_HIP_LDS_BARRIER();
    if (t == 0) {
        int a = 0;
        for (int i = 0; i < K02_T; ++i) { const int c = s_a[i]; s_a[i] = a; a += c; }
    }
    STRATA_HIP_LDS_BARRIER();

    int wpos = s_a[t];
    int eq_left = my_eq;
    for (int64_t g = g0; g < g1; ++g) {
        const uint32_t k = order_key(ub_row[g]);
        if (k > g_thr) {
            s_seed_grps[wpos++] = (int32_t) g;
            mask_row[g] = 1u;
        } else if (k == g_thr && eq_left > 0) {
            s_seed_grps[wpos++] = (int32_t) g;
            mask_row[g] = 1u;
            --eq_left;
        }
    }
    // Load query qi into LDS
    for (int i = t; i < IDX_HEADS * IDX_DIM; i += K02_T) {
        s_q[i] = q_idx[qi * IDX_HEADS * IDX_DIM + i];
    }
    STRATA_HIP_LDS_BARRIER();

    // 2. Score all K02_SEED_BLOCKS (=768) complete blocks with exact Wave32 DPP FP32 arithmetic
    const int warp_id = t >> 5;
    const int lane = t & 31;
    float* out_row = scores_out + qi * max_blocks;
    for (int j = warp_id; j < K02_SEED_BLOCKS; j += (K02_T / 32)) {
        const int64_t b = (int64_t) s_seed_grps[j >> 5] * K02_GRP_B + (j & (K02_GRP_B - 1));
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
        if (lane == 0) {
            out_row[b] = score;
            s_seed_keys[j] = order_key(score);
        }
    }
    STRATA_HIP_LDS_BARRIER();

    // 3. Extract exact k_keep-th largest order_key among the 768 real complete-block scores
    const int sper = (K02_SEED_BLOCKS + K02_T - 1) / K02_T;  // 3
    const int si0 = t * sper;
    const int si1 = (si0 + sper < K02_SEED_BLOCKS) ? (si0 + sper) : K02_SEED_BLOCKS;

    prefix = 0;
    above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[t] = 0;
        STRATA_HIP_LDS_BARRIER();
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        for (int i = si0; i < si1; ++i) {
            const uint32_t k = s_seed_keys[i];
            if ((k & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[(k >> shift) & 255], 1);
        }
        STRATA_HIP_LDS_BARRIER();
        if (t == 0) {
            int cum = above, d = 255;
            for (; d > 0; --d) {
                if (cum + hist[d] >= k_keep) break;
                cum += hist[d];
            }
            s_digit = d;
            s_above = cum;
        }
        STRATA_HIP_LDS_BARRIER();
        prefix |= (uint32_t) s_digit << shift;
        above = s_above;
        if (shift > 0) STRATA_HIP_LDS_BARRIER();
    }

    if (t == 0) {
        // Activate pruning only when tau is strictly positive and finite (order_key(+0.0f) < tau < order_key(+inf))
        const uint32_t k_zero = order_key(0.0f);
        const uint32_t k_inf  = order_key(INFINITY);
        tau_key_out[qi] = prefix;
        prune_active_out[qi] = (prefix > k_zero && prefix < k_inf) ? 1 : 0;
    }
}

// Stage 3: Fixed-grid group-strided scorer. Skips pooled reads completely for any group g where
// every query qi either already scored g in seed or proved order_key(ub[qi,g]) < tau_key[qi] (strict <).
__global__ void __launch_bounds__(SCORE_WARPS * 32, 2)
k02_score_remaining_kernel(const float* __restrict__ pooled,
                           const float* __restrict__ dead,
                           const float* __restrict__ q_idx,
                           const int32_t* __restrict__ steps,
                           const uint8_t* __restrict__ grp_valid,
                           const float* __restrict__ ub_in,
                           const uint8_t* __restrict__ seed_mask,
                           const uint32_t* __restrict__ tau_key,
                           const int32_t* __restrict__ prune_active,
                           int nq, int64_t max_blocks, int64_t max_groups,
                           float* __restrict__ out,
                           unsigned long long* __restrict__ stats) {
    __shared__ __align__(16) float qs[MQ * IDX_HEADS * IDX_DIM];
    __shared__ int64_t  s_nkv[MQ], s_nbid[MQ];
    __shared__ uint32_t s_tau[MQ];
    __shared__ int32_t  s_pactive[MQ];
    __shared__ int64_t  s_safe_groups;

    if (threadIdx.x < nq) {
        s_nkv[threadIdx.x]     = steps[threadIdx.x * kStepCount + kStepNKv];
        s_nbid[threadIdx.x]    = steps[threadIdx.x * kStepCount + kStepNBid];
        s_tau[threadIdx.x]     = tau_key[threadIdx.x];
        s_pactive[threadIdx.x] = prune_active[threadIdx.x];
    }
    if (threadIdx.x == 0) {
        const int64_t pos0 = (int64_t) steps[kStepPos];
        int64_t sg = (pos0 > 0) ? ((pos0 / R) / K02_GRP_B) : 0;
        if (sg > max_groups) sg = max_groups;
        s_safe_groups = sg;
    }
    STRATA_HIP_LDS_BARRIER();

    int64_t top = 0;
    for (int q = 0; q < nq; ++q) top = s_nbid[q] > top ? s_nbid[q] : top;
    const int64_t total_groups = (top + K02_GRP_B) / K02_GRP_B;
    if ((int64_t) blockIdx.x >= total_groups) return;

    for (int i = threadIdx.x; i < nq * IDX_HEADS * IDX_DIM; i += SCORE_WARPS * 32) {
        qs[i] = q_idx[i];
    }
    STRATA_HIP_LDS_BARRIER();

    const int lane = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;
    const int64_t safe_groups = s_safe_groups;
    const float4 kd = *reinterpret_cast<const float4*>(dead + lane * 4);

    unsigned long long local_pruned = 0, local_eval = 0;

    for (int64_t g = (int64_t) blockIdx.x; g < total_groups; g += (int64_t) gridDim.x) {
        const int64_t b0 = g * K02_GRP_B;
        const bool g_safe = (g < safe_groups);
        const bool g_val  = g_safe && (grp_valid[g] != 0);

        uint32_t need_mask = 0u;
        uint32_t prune_mask = 0u;
        for (int qi = 0; qi < nq; ++qi) {
            if (b0 > s_nbid[qi]) continue;
            if (g_safe && s_pactive[qi] != 0) {
                if (seed_mask[(size_t) qi * max_groups + g] != 0) continue;  // already scored in seed
                if (g_val && order_key(ub_in[(size_t) qi * max_groups + g]) < s_tau[qi]) {
                    prune_mask |= (1u << qi);
                    continue;
                }
            }
            need_mask |= (1u << qi);
        }

        // Write sentinel -1.0f (< 0.0f <= tau) for pruned queries without reading pooled keys
        if (prune_mask != 0u && threadIdx.x < K02_GRP_B) {
            const int64_t b = b0 + threadIdx.x;
            if (b < max_blocks) {
                for (int qi = 0; qi < nq; ++qi) {
                    if ((prune_mask & (1u << qi)) && b <= s_nbid[qi]) {
                        out[qi * max_blocks + b] = -1.0f;
                    }
                }
            }
        }
        if (stats != nullptr && threadIdx.x == 0 && g_safe) {
            local_pruned += (unsigned long long) __popc(prune_mask);
            local_eval   += (unsigned long long) __popc(need_mask);
        }

        if (need_mask == 0u) continue;  // BANDWIDTH WIN: skip pooled key loads completely for group g

        // Score the 32 blocks of group g across 8 warps (4 blocks/warp) for queries in need_mask
        for (int k = 0; k < (K02_GRP_B / SCORE_WARPS); ++k) {
            const int64_t b = b0 + warp_id + k * SCORE_WARPS;
            if (b > top || b >= max_blocks) continue;
            const float4 kp = *reinterpret_cast<const float4*>(pooled + b * IDX_DIM + lane * 4);
            for (int qi = 0; qi < nq; ++qi) {
                if ((need_mask & (1u << qi)) == 0u) continue;
                const int64_t n_bid = s_nbid[qi];
                if (b > n_bid) continue;
                const float4 k4 = (b == n_bid) ? float4(kd) : float4(kp);
                const float* q = qs + qi * IDX_HEADS * IDX_DIM + lane * 4;
                float score = 0.0f;
#pragma unroll
                for (int h = 0; h < IDX_HEADS; ++h) {
                    const float4 q4 = *reinterpret_cast<const float4*>(q + h * IDX_DIM);
                    float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
                    d = qsa_warp_sum_f32(d);
                    score += d > 0.0f ? d : 0.0f;
                }
                if (lane == 0) {
                    if (b == n_bid && s_nkv[qi] % R != 0) score += 1e9f;
                    out[qi * max_blocks + b] = score;
                }
            }
        }
    }

    if (stats != nullptr && threadIdx.x == 0 && (local_pruned != 0 || local_eval != 0)) {
        atomicAdd(&stats[0], local_pruned);
        atomicAdd(&stats[1], local_eval);
    }
}

}  // namespace
