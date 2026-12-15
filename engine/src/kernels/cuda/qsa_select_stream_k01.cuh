// src/kernels/cuda/qsa_select_stream_k01.cuh - 3-K01: Chunked QSA score-and-merge selection
// (StreamIndex adaptation for RX 7800 XT / gfx1101 Wave32).
// Eliminates O(sel_batch * max_blocks) full score materialization by streaming 512-block chunks
// and maintaining an ascending-block-idx top-513 complete-block list + independent tail block.
// Bit-identical selection IDs to block_scores_kernel + block_topk_kernel (Delta-KLD = 0.0).
// Included by qsa_select.cu inside namespace strata::kernels.
#pragma once

namespace {

constexpr int K01_CHUNK_BLOCKS = 512;
constexpr int K01_MAX_KEEP     = 513;  // ceil(2051 / 4) = 513 complete blocks (2052 > 2051 cells)
constexpr int K01_MERGE_CAP    = K01_MAX_KEEP + K01_CHUNK_BLOCKS;  // 1025
constexpr int K01_SCORE_Q      = 8;    // queries per CTA in chunk scorer (shared pooled key read)
constexpr int K01_T            = 256;  // 8 Wave32s on gfx1101

struct alignas(8) K01Cand {
    uint32_t key;
    int32_t idx;
};

struct K01ScratchLayout {
    float* tile_scores;   // [nq_cap, K01_CHUNK_BLOCKS]
    K01Cand* list_a;      // [nq_cap, K01_MAX_KEEP]
    K01Cand* list_b;      // [nq_cap, K01_MAX_KEEP]
    float* tail_scores;   // [nq_cap] (padded to 8B stride for alignment)
};

inline uint64_t k01_align256(uint64_t v) { return (v + 255u) & ~uint64_t(255u); }

inline uint64_t k01_scratch_bytes_impl(int64_t nq_cap) {
    if (nq_cap <= 0) return 0;
    uint64_t off = 0;
    off = k01_align256(off + (uint64_t) nq_cap * K01_CHUNK_BLOCKS * sizeof(float));
    off = k01_align256(off + (uint64_t) nq_cap * K01_MAX_KEEP * sizeof(K01Cand));
    off = k01_align256(off + (uint64_t) nq_cap * K01_MAX_KEEP * sizeof(K01Cand));
    off = k01_align256(off + (uint64_t) nq_cap * 8u);
    return off;
}

inline K01ScratchLayout k01_bind_scratch(void* base, int64_t nq_cap) {
    uint8_t* p = static_cast<uint8_t*>(base);
    uint64_t off = 0;
    K01ScratchLayout lay{};
    lay.tile_scores = reinterpret_cast<float*>(p + off);
    off = k01_align256(off + (uint64_t) nq_cap * K01_CHUNK_BLOCKS * sizeof(float));
    lay.list_a = reinterpret_cast<K01Cand*>(p + off);
    off = k01_align256(off + (uint64_t) nq_cap * K01_MAX_KEEP * sizeof(K01Cand));
    lay.list_b = reinterpret_cast<K01Cand*>(p + off);
    off = k01_align256(off + (uint64_t) nq_cap * K01_MAX_KEEP * sizeof(K01Cand));
    lay.tail_scores = reinterpret_cast<float*>(p + off);
    return lay;
}

// Scores complete blocks b in [c0, c1) for queries [q0, min(q0+K01_SCORE_Q, nq)).
// Exact same Wave32 DPP FP32 dot+ReLU order as block_scores_kernel.
// LDS: 8 * 512 * 4 = 16 KiB + metadata -> high occupancy on gfx1101 (64 KiB LDS/CU).
__global__ void __launch_bounds__(SCORE_WARPS * 32, 2)
k01_score_chunk_kernel(const float* __restrict__ pooled,
                       const float* __restrict__ q_idx,
                       const int32_t* __restrict__ steps,
                       int64_t nq, int64_t c0, int64_t c1,
                       float* __restrict__ tile_scores) {
    __shared__ __align__(16) float qs[K01_SCORE_Q * IDX_HEADS * IDX_DIM];
    __shared__ int64_t s_nbid[K01_SCORE_Q];
    __shared__ int64_t s_nkv[K01_SCORE_Q];
    __shared__ int64_t s_width[K01_SCORE_Q];

    const int64_t q0 = (int64_t) blockIdx.y * K01_SCORE_Q;
    const int nql = (int) ((nq - q0) < K01_SCORE_Q ? (nq - q0) : K01_SCORE_Q);
    if (nql <= 0) return;

    const int tid = threadIdx.x;
    if (tid < nql) {
        const int32_t* st = steps + (q0 + tid) * kStepCount;
        s_nkv[tid]   = st[kStepNKv];
        s_nbid[tid]  = st[kStepNBid];
        s_width[tid] = st[kStepWidth];
    }
    STRATA_HIP_LDS_BARRIER();

    int64_t max_nbid = 0;
    bool any_sparse = false;
    for (int i = 0; i < nql; ++i) {
        if (s_nkv[i] > s_width[i]) {
            any_sparse = true;
            if (s_nbid[i] > max_nbid) max_nbid = s_nbid[i];
        }
    }
    const int64_t b = c0 + (int64_t) blockIdx.x * SCORE_WARPS + (tid >> 5);
    if (!any_sparse || c0 >= max_nbid) return;

    for (int i = tid; i < nql * IDX_HEADS * IDX_DIM; i += SCORE_WARPS * 32) {
        qs[i] = q_idx[(q0 * IDX_HEADS * IDX_DIM) + i];
    }
    STRATA_HIP_LDS_BARRIER();

    if (b >= c1 || b >= max_nbid) return;

    const int lane = tid & 31;
    const float4 k4 = *reinterpret_cast<const float4*>(pooled + b * IDX_DIM + lane * 4);
    const int64_t local_b = b - c0;

    for (int i = 0; i < nql; ++i) {
        if (s_nkv[i] <= s_width[i] || b >= s_nbid[i]) continue;
        const float* q = qs + i * IDX_HEADS * IDX_DIM + lane * 4;
        float score = 0.0f;
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h) {
            const float4 q4 = *reinterpret_cast<const float4*>(q + h * IDX_DIM);
            float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
            d = qsa_warp_sum_f32(d);
            score += d > 0.0f ? d : 0.0f;
        }
        if (lane == 0) {
            tile_scores[(q0 + i) * K01_CHUNK_BLOCKS + local_b] = score;
        }
    }
}

// Merges running top-k_keep complete blocks (strictly ascending idx < c0) with chunk [c0, min(c1, n_bid))
// (strictly ascending idx >= c0), outputting top-k_keep complete blocks in strictly ascending idx order.
// LDS: 1025*8 + 256*12 = ~11.3 KiB -> high occupancy on gfx1101.
__global__ void __launch_bounds__(K01_T, 2)
k01_merge_chunk_kernel(const float* __restrict__ tile_scores,
                       const K01Cand* __restrict__ list_in,
                       K01Cand* __restrict__ list_out,
                       const int32_t* __restrict__ steps,
                       int64_t c0, int64_t c1, int k_keep) {
    __shared__ uint32_t s_key[K01_MERGE_CAP];
    __shared__ int32_t  s_idx[K01_MERGE_CAP];
    __shared__ __align__(16) int hist[256];
    __shared__ int s_a[K01_T];
    __shared__ int s_b[K01_T];
    __shared__ int s_digit, s_above;

    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    if (n_kv <= width || c0 >= n_bid) return;

    const int t = threadIdx.x;
    const int prev_n = (c0 < (int64_t) k_keep) ? (int) c0 : k_keep;
    const int64_t c_end = c1 < n_bid ? c1 : n_bid;
    const int chunk_n = (int) (c_end - c0);
    const int total = prev_n + chunk_n;

    const K01Cand* in_row  = list_in  + qi * K01_MAX_KEEP;
    K01Cand*       out_row = list_out + qi * K01_MAX_KEEP;
    const float*   sc_row  = tile_scores + qi * K01_CHUNK_BLOCKS;

    // Fast path: all blocks so far fit within k_keep (preserve ascending idx order)
    if (total <= k_keep) {
        for (int i = t; i < prev_n; i += K01_T) out_row[i] = in_row[i];
        for (int j = t; j < chunk_n; j += K01_T) {
            out_row[prev_n + j] = K01Cand{order_key(sc_row[j]), (int32_t) (c0 + j)};
        }
        return;
    }

    // Stage concatenated ascending-idx candidate array into LDS
    for (int i = t; i < prev_n; i += K01_T) {
        const K01Cand c = in_row[i];
        s_key[i] = c.key;
        s_idx[i] = c.idx;
    }
    for (int j = t; j < chunk_n; j += K01_T) {
        s_key[prev_n + j] = order_key(sc_row[j]);
        s_idx[prev_n + j] = (int32_t) (c0 + j);
    }
    STRATA_HIP_LDS_BARRIER();

    // Contiguous per-thread slice [i0, i1) preserves strict ascending idx across threads
    const int per = (total + K01_T - 1) / K01_T;
    const int i0 = t * per;
    const int i1 = (i0 + per < total) ? (i0 + per) : total;

    // 4-pass 8-bit radix select for the k_keep-th largest key
    uint32_t prefix = 0;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[t] = 0;
        STRATA_HIP_LDS_BARRIER();
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        for (int i = i0; i < i1; ++i) {
            const uint32_t k = s_key[i];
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

    const uint32_t thr = prefix;
    const int eq_budget = k_keep - above;

    int gt = 0, eq = 0;
    for (int i = i0; i < i1; ++i) {
        const uint32_t k = s_key[i];
        if (k > thr) ++gt;
        else if (k == thr) ++eq;
    }
    s_a[t] = gt;
    s_b[t] = eq;
    STRATA_HIP_LDS_BARRIER();
    if (t == 0) {
        int ae = 0;
        for (int i = 0; i < K01_T; ++i) {
            const int e = s_b[i];
            s_b[i] = ae;
            ae += e;
        }
    }
    STRATA_HIP_LDS_BARRIER();

    int my_eq = eq_budget - s_b[t];
    if (my_eq < 0) my_eq = 0;
    if (my_eq > eq) my_eq = eq;
    s_a[t] = gt + my_eq;
    STRATA_HIP_LDS_BARRIER();
    if (t == 0) {
        int a = 0;
        for (int i = 0; i < K01_T; ++i) {
            const int c = s_a[i];
            s_a[i] = a;
            a += c;
        }
    }
    STRATA_HIP_LDS_BARRIER();

    int wpos = s_a[t];
    int eq_left = my_eq;
    for (int i = i0; i < i1; ++i) {
        const uint32_t k = s_key[i];
        if (k > thr) {
            out_row[wpos++] = K01Cand{k, s_idx[i]};
        } else if (k == thr && eq_left > 0) {
            out_row[wpos++] = K01Cand{k, s_idx[i]};
            --eq_left;
        }
    }
}

// Scores the single tail block b == n_bid using `dead` key + 1e9f (if n_kv % R != 0),
// matching block_scores_kernel bit-for-bit.
__global__ void __launch_bounds__(32)
k01_score_tail_kernel(const float* __restrict__ dead,
                      const float* __restrict__ q_idx,
                      const int32_t* __restrict__ steps,
                      float* __restrict__ tail_scores) {
    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], width = st[kStepWidth];
    if (n_kv <= width) return;
    const int lane = threadIdx.x & 31;
    const float4 k4 = *reinterpret_cast<const float4*>(dead + lane * 4);
    const float* q = q_idx + qi * IDX_HEADS * IDX_DIM + lane * 4;
    float score = 0.0f;
#pragma unroll
    for (int h = 0; h < IDX_HEADS; ++h) {
        const float4 q4 = *reinterpret_cast<const float4*>(q + h * IDX_DIM);
        float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
        d = qsa_warp_sum_f32(d);
        score += d > 0.0f ? d : 0.0f;
    }
    if (lane == 0) {
        if (n_kv % R != 0) score += 1e9f;
        tail_scores[qi] = score;
    }
}

// Final weighted radix select over <= 513 complete blocks (w = R) + independent tail block (w = n_kv % R).
// Emits selected cells in strictly ascending cell order with ties to lowest index.
__global__ void __launch_bounds__(K01_T, 2)
k01_finalize_topk_kernel(const K01Cand* __restrict__ list_a,
                         const K01Cand* __restrict__ list_b,
                         const float* __restrict__ tail_scores,
                         const int32_t* __restrict__ steps,
                         int64_t cap, int k_keep,
                         int32_t* __restrict__ ids) {
    __shared__ uint32_t s_key[K01_MAX_KEEP + 1];
    __shared__ int32_t  s_idx[K01_MAX_KEEP + 1];
    __shared__ int      s_w[K01_MAX_KEEP + 1];
    __shared__ __align__(16) int hist[256];
    __shared__ int s_a[K01_T];
    __shared__ int s_b[K01_T];
    __shared__ int s_digit, s_above;

    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    int32_t* out = ids + qi * cap;
    const int t = threadIdx.x;

    if (n_kv <= width) {
        for (int64_t j = t; j < n_kv; j += K01_T) out[j] = (int32_t) j;
        return;
    }

    // Per-query chunk count determines which ping-pong buffer holds this query's surviving list
    const int64_t n_chunks_q = (n_bid + K01_CHUNK_BLOCKS - 1) / K01_CHUNK_BLOCKS;
    const K01Cand* src = (n_chunks_q & 1) ? (list_b + qi * K01_MAX_KEEP)
                                          : (list_a + qi * K01_MAX_KEEP);
    const int m = (n_bid < (int64_t) k_keep) ? (int) n_bid : k_keep;
    const int tail_w = (int) (n_kv - n_bid * R);
    const int total = m + (tail_w > 0 ? 1 : 0);

    for (int i = t; i < m; i += K01_T) {
        const K01Cand c = src[i];
        s_key[i] = c.key;
        s_idx[i] = c.idx;
        s_w[i]   = R;
    }
    if (t == 0 && tail_w > 0) {
        s_key[m] = order_key(tail_scores[qi]);
        s_idx[m] = (int32_t) n_bid;
        s_w[m]   = tail_w;
    }
    STRATA_HIP_LDS_BARRIER();

    const int per = (total + K01_T - 1) / K01_T;
    const int i0 = t * per;
    const int i1 = (i0 + per < total) ? (i0 + per) : total;

    uint32_t prefix = 0;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[t] = 0;
        STRATA_HIP_LDS_BARRIER();
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        for (int i = i0; i < i1; ++i) {
            const uint32_t k = s_key[i];
            if ((k & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[(k >> shift) & 255], s_w[i]);
        }
        STRATA_HIP_LDS_BARRIER();
        if (t == 0) {
            int cum = above, d = 255;
            for (; d > 0; --d) {
                if (cum + hist[d] >= width) break;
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

    const uint32_t thr = prefix;
    const int64_t eq_budget = width - above;

    int gt = 0, eq = 0;
    for (int i = i0; i < i1; ++i) {
        const uint32_t k = s_key[i];
        const int w = s_w[i];
        if (k > thr) gt += w;
        else if (k == thr) eq += w;
    }
    s_a[t] = gt;
    s_b[t] = eq;
    STRATA_HIP_LDS_BARRIER();
    if (t == 0) {
        int ae = 0;
        for (int i = 0; i < K01_T; ++i) {
            const int e = s_b[i];
            s_b[i] = ae;
            ae += e;
        }
    }
    STRATA_HIP_LDS_BARRIER();

    int64_t my_eq = eq_budget - s_b[t];
    if (my_eq < 0) my_eq = 0;
    if (my_eq > eq) my_eq = eq;
    s_a[t] = gt + (int) my_eq;
    STRATA_HIP_LDS_BARRIER();
    if (t == 0) {
        int a = 0;
        for (int i = 0; i < K01_T; ++i) {
            const int c = s_a[i];
            s_a[i] = a;
            a += c;
        }
    }
    STRATA_HIP_LDS_BARRIER();

    int64_t wpos = s_a[t];
    int64_t eq_left = my_eq;
    for (int i = i0; i < i1; ++i) {
        const uint32_t k = s_key[i];
        const int w = s_w[i];
        const int64_t b = (int64_t) s_idx[i];
        if (k > thr) {
            for (int c = 0; c < w; ++c) out[wpos++] = (int32_t) (b * R + c);
        } else if (k == thr) {
            for (int c = 0; c < w && eq_left > 0; ++c, --eq_left) out[wpos++] = (int32_t) (b * R + c);
        }
    }
}

}  // namespace
