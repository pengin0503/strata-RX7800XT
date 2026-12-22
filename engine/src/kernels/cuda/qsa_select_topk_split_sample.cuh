// src/kernels/cuda/qsa_select_topk_split_sample.cuh - CUDA split-CTA decode top-k and
// single-read sampled prompt top-k kernels.
// Included by qsa_select.cu inside namespace strata::kernels.
#pragma once

#if !defined(__HIPCC__)
// ---- the decode top-k split over many CTAs, for cards without thread-block clusters (Turing: a decode window's 1-6
// queries ran block_topk_wide_kernel on 1-6 SMs, ~230 us a call at 420K cells, RTX 2080 Ti).  A query's blocks are
// cut into chunks of SP_CH; six launches: four radix passes (each chunk adds its 8-bit histogram to the query's global
// one), a count of each chunk's cells above / at the threshold, and the emit.  Each pass's CTAs take the previous
// digit from the complete histogram with block_topk_kernel's rule (the largest digit whose cells at or above it reach
// the width; 0 when none) - pure functions of integer counts, so every CTA finds the same digit, and the threshold,
// `above` and the emitted cells are block_topk_kernel's: identical ids.  STRATA_TOPK_SPLIT=0 keeps the wide kernel.
constexpr int SP_T = 256, SP_W = SP_T / 32, SP_CH = 2048, SP_MAXQ = 16, SP_MAXCH = 512;
__device__ int g_sp_hist[SP_MAXQ][4][256];
__device__ int g_sp_state[5][SP_MAXQ][2];          // after p digits: prefix, above
__device__ int g_sp_cnt[SP_MAXQ][SP_MAXCH][2];     // per chunk: cells above the threshold, cells at it

// the digit of pass `p` from its complete histogram: block_topk_kernel's scan as a parallel suffix sum
__device__ void sp_digit(const int* __restrict__ h, int width, int above, int& digit, int& above_out, int* s_buf) {
    const int t = threadIdx.x;
    // s_buf[d] = sum of h[d'] for d' > d (exclusive suffix), d in 0..255
    const int v = h[t];
    int x = v;                                     // inclusive suffix scan over t = 255..0: reverse index r = 255 - t
    const int lane = t & 31, w = t >> 5;
    __shared__ __align__(16) int s_w[SP_W];
    // scan in reverse order: thread t holds element r = 255 - t
    int e = h[255 - t];
    for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffffu, e, o); if (lane >= o) e += y; }
    if (lane == 31) s_w[w] = e;
    STRATA_HIP_LDS_BARRIER();
    int add = 0;
    for (int i = 0; i < w; ++i) add += s_w[i];
    e += add;                                      // inclusive suffix sum of h from 255 down to r = 255 - t
    (void) x; (void) v;
    s_buf[255 - t] = e;                            // s_buf[r] = sum_{d >= r} h[d]
    STRATA_HIP_LDS_BARRIER();
    // the scan picks the largest d in 1..255 with above + sum_{d' >= d} h >= width, else 0
    __shared__ int s_best;
    if (t == 0) s_best = 0;
    STRATA_HIP_LDS_BARRIER();
    if (t >= 1 && above + s_buf[t] >= width) atomicMax(&s_best, t);
    STRATA_HIP_LDS_BARRIER();
    const int d = s_best;
    digit = d;
    above_out = above + (d == 255 ? 0 : s_buf[d + 1]);   // cells strictly above digit d (the scan's cum)
    if (d == 0) above_out = above + s_buf[1];
    STRATA_HIP_LDS_BARRIER();
}

template <int P>
__global__ void __launch_bounds__(SP_T) topk_split_hist_kernel(const float* __restrict__ scores,
                                                               const int32_t* __restrict__ steps, int64_t max_blocks) {
    __shared__ __align__(16) int hist[SP_W][256];
    __shared__ __align__(16) int s_buf[256];
    const int q = blockIdx.y, t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int32_t* st = steps + (int64_t) q * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    if (width <= 0 || n_kv <= width) return;
    const int64_t nb = n_bid + 1, b0 = (int64_t) blockIdx.x * SP_CH;
    uint32_t prefix = 0;
    int above = 0;
    if (P > 0) {
        const int pa = g_sp_state[P - 1][q][0], ab = g_sp_state[P - 1][q][1];
        int d, ab2;
        sp_digit(g_sp_hist[q][P - 1], (int) width, ab, d, ab2, s_buf);
        prefix = (uint32_t) pa | ((uint32_t) d << (24 - 8 * (P - 1)));
        above = ab2;
        if (blockIdx.x == 0 && t == 0) { g_sp_state[P][q][0] = (int) prefix; g_sp_state[P][q][1] = above; }
    } else if (blockIdx.x == 0 && t == 0) {
        g_sp_state[0][q][0] = 0; g_sp_state[0][q][1] = 0;
    }
    if (P == 4 || b0 >= nb) return;
    constexpr int shift = 24 - 8 * (P < 4 ? P : 0);
    const uint32_t hi_mask = P == 0 ? 0u : (0xffffffffu << (shift + 8));
    for (int i = lane; i < 256; i += 32) hist[warp][i] = 0;
    __syncwarp();
    const float* sc = scores + (int64_t) q * max_blocks;
    const int64_t b1 = b0 + SP_CH < nb ? b0 + SP_CH : nb;
    for (int64_t b = b0 + t; b < b1; b += SP_T) {
        const int w = b < n_bid ? R : (int) (n_kv - n_bid * R);
        if (w == 0) continue;
        const uint32_t k = order_key(sc[b]);
        if ((k & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[warp][(k >> shift) & 255], w);
    }
    STRATA_HIP_LDS_BARRIER();
    int s = 0;
    for (int w2 = 0; w2 < SP_W; ++w2) s += hist[w2][t];
    if (s) atomicAdd(&g_sp_hist[q][P][t], s);
}

// the threshold from pass 3's histogram, then each chunk's cells above / at it
__global__ void __launch_bounds__(SP_T) topk_split_count_kernel(const float* __restrict__ scores,
                                                                const int32_t* __restrict__ steps, int64_t max_blocks) {
    __shared__ __align__(16) int s_buf[256];
    __shared__ __align__(16) int s_r[2][SP_W];
    const int q = blockIdx.y, t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int32_t* st = steps + (int64_t) q * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    if (width <= 0 || n_kv <= width) return;
    const int pa = g_sp_state[3][q][0], ab = g_sp_state[3][q][1];
    int d, ab2;
    sp_digit(g_sp_hist[q][3], (int) width, ab, d, ab2, s_buf);
    const uint32_t thr = (uint32_t) pa | (uint32_t) d;
    if (blockIdx.x == 0 && t == 0) { g_sp_state[4][q][0] = (int) thr; g_sp_state[4][q][1] = ab2; }
    const int64_t nb = n_bid + 1, b0 = (int64_t) blockIdx.x * SP_CH;
    const int64_t b1 = b0 + SP_CH < nb ? b0 + SP_CH : nb;
    const float* sc = scores + (int64_t) q * max_blocks;
    int gt = 0, eq = 0;
    for (int64_t b = b0 + t; b < b1; b += SP_T) {
        const int w = b < n_bid ? R : (int) (n_kv - n_bid * R);
        if (w == 0) continue;
        const uint32_t k = order_key(sc[b]);
        if (k > thr) gt += w;
        else if (k == thr) eq += w;
    }
    gt = qsa_warp_sum_i32(gt);
    eq = qsa_warp_sum_i32(eq);
    if (lane == 0) { s_r[0][warp] = gt; s_r[1][warp] = eq; }
    STRATA_HIP_LDS_BARRIER();
    if (t == 0) {
        int g2 = 0, e2 = 0;
        for (int w2 = 0; w2 < SP_W; ++w2) { g2 += s_r[0][w2]; e2 += s_r[1][w2]; }
        g_sp_cnt[q][blockIdx.x][0] = g2;
        g_sp_cnt[q][blockIdx.x][1] = e2;
    }
}

// the emit: block_topk_wide_kernel's within a chunk, offset by the chunks before it
__global__ void __launch_bounds__(SP_T) topk_split_emit_kernel(const float* __restrict__ scores,
                                                               const int32_t* __restrict__ steps, int64_t max_blocks,
                                                               int64_t cap, int32_t* __restrict__ ids) {
    __shared__ int s_gt[SP_W], s_eq[SP_W];
    __shared__ int s_sel0, s_eqb0;
    const int q = blockIdx.y, t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int32_t* st = steps + (int64_t) q * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    if (width <= 0) return;
    int32_t* out = ids + (int64_t) q * cap;
    const int64_t nb = n_bid + 1, b0 = (int64_t) blockIdx.x * SP_CH;
    if (n_kv <= width) {                               // everything is selected: the identity, ascending
        const int64_t c0 = b0 * R, c1 = (b0 + SP_CH) * R < n_kv ? (b0 + SP_CH) * R : n_kv;
        for (int64_t j = c0 + t; j < c1; j += SP_T) out[j] = (int32_t) j;
        return;
    }
    if (b0 >= nb) return;
    const uint32_t thr = (uint32_t) g_sp_state[4][q][0];
    const int eq_budget = (int) (width - g_sp_state[4][q][1]);
    if (t == 0) {                                      // the cells the chunks before this one select / hold at thr
        int sel = 0, eqb = 0;
        for (int c = 0; c < (int) blockIdx.x; ++c) {
            const int g2 = g_sp_cnt[q][c][0], e2 = g_sp_cnt[q][c][1];
            const int take = eq_budget - eqb < 0 ? 0 : (eq_budget - eqb > e2 ? e2 : eq_budget - eqb);
            sel += g2 + take;
            eqb += e2;
        }
        s_sel0 = sel;
        s_eqb0 = eqb;
    }
    const int64_t b1 = b0 + SP_CH < nb ? b0 + SP_CH : nb;
    const int64_t per = (SP_CH / 32) / SP_W;           // rows of 32 blocks per warp
    const int64_t w0 = b0 + (int64_t) warp * 32 * per, w1 = w0 + 32 * per < b1 ? w0 + 32 * per : b1;
    const float* sc = scores + (int64_t) q * max_blocks;
    auto weight = [&](int64_t b) -> int { return b < n_bid ? R : (int) (n_kv - n_bid * R); };
    int gt = 0, eq = 0;
    for (int64_t b = w0 + lane; b < w1; b += 32) {
        const int w = weight(b);
        if (w == 0) continue;
        const uint32_t k = order_key(sc[b]);
        if (k > thr) gt += w;
        else if (k == thr) eq += w;
    }
    gt = qsa_warp_sum_i32(gt);
    eq = qsa_warp_sum_i32(eq);
    if (lane == 0) { s_gt[warp] = gt; s_eq[warp] = eq; }
    STRATA_HIP_LDS_BARRIER();
    if (t == 0) {
        int eb = s_eqb0, sb = s_sel0;
        for (int w2 = 0; w2 < SP_W; ++w2) {
            const int g2 = s_gt[w2], e2 = s_eq[w2];
            const int take = eq_budget - eb < 0 ? 0 : (eq_budget - eb > e2 ? e2 : eq_budget - eb);
            s_gt[w2] = sb;
            s_eq[w2] = eb;
            sb += g2 + take;
            eb += e2;
        }
    }
    STRATA_HIP_LDS_BARRIER();
    int run_sel = s_gt[warp], run_eq = s_eq[warp];
    for (int64_t r0 = w0; r0 < w1; r0 += 32) {
        const int64_t b = r0 + lane;
        const int w = b < w1 ? weight(b) : 0;
        const uint32_t k = w ? order_key(sc[b]) : 0u;
        const int my_gt = (w && k > thr) ? w : 0, my_eq = (w && k == thr) ? w : 0;
        if ((unsigned) __ballot_sync(0xffffffffu, (my_gt | my_eq) != 0) == 0u) continue;
        int pe = my_eq;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, pe, o);
            if (lane >= o) pe += y;
        }
        const int left = eq_budget - (run_eq + pe - my_eq);
        const int take = left < 0 ? 0 : (left > my_eq ? my_eq : left);
        const int my_sel = my_gt + take;
        int ps = my_sel;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, ps, o);
            if (lane >= o) ps += y;
        }
        int32_t* dst = out + run_sel + ps - my_sel;
        for (int c = 0; c < my_sel; ++c) dst[c] = (int32_t) (b * R + c);
        run_eq += __shfl_sync(0xffffffffu, pe, 31);
        run_sel += __shfl_sync(0xffffffffu, ps, 31);
    }
}

bool topk_split_device() {
    static int ok[64] = {};   // 0 unknown, 1 yes, 2 no
    static const int env = env_tristate("STRATA_TOPK_SPLIT");
    if (env == 0) return false;
    (void) ok;
    const QsaDeviceProps* p = qsa_current_device_props();
    return p != nullptr && (env == 1 || strata::sm75_default(p->major, p->minor));
}

bool qsa_block_topk_split(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                          int32_t* ids, cudaStream_t s) {
    if (max_blocks <= 0) return false;
    const int64_t nch = (max_blocks + SP_CH - 1) / SP_CH;
    if (nq < 1 || nq > SP_MAXQ || nch < 1 || nch > SP_MAXCH) return false;
    static std::atomic<void*> hist_ptr[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
    void* hp = hist_ptr[dev].load(std::memory_order_acquire);
    if (hp == nullptr) {
        if (cudaGetSymbolAddress(&hp, g_sp_hist) != cudaSuccess || hp == nullptr) {
            (void) cudaGetLastError();
            return false;
        }
        hist_ptr[dev].store(hp, std::memory_order_release);
    }
    if (cudaMemsetAsync(hp, 0, (size_t) nq * 4 * 256 * sizeof(int), s) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    const dim3 grid((unsigned) nch, (unsigned) nq);
    topk_split_hist_kernel<0><<<grid, SP_T, 0, s>>>(scores, steps, max_blocks);
    topk_split_hist_kernel<1><<<grid, SP_T, 0, s>>>(scores, steps, max_blocks);
    topk_split_hist_kernel<2><<<grid, SP_T, 0, s>>>(scores, steps, max_blocks);
    topk_split_hist_kernel<3><<<grid, SP_T, 0, s>>>(scores, steps, max_blocks);
    topk_split_count_kernel<<<grid, SP_T, 0, s>>>(scores, steps, max_blocks);
    topk_split_emit_kernel<<<grid, SP_T, 0, s>>>(scores, steps, max_blocks, cap, ids);
    if (cudaGetLastError() != cudaSuccess) return false;
    return true;
}
#endif

#if !defined(__HIPCC__)
// ---- the prompt path's top-k with one full read of the scores (Turing).  block_topk_wide_kernel reads a query's scores
// six times (four radix passes, a count, the emit); past ~90K cells that is DRAM traffic (256 queries at 400K: 0.6 GB a
// layer, ~1.5 ms on an RTX 2080 Ti).  Here a CTA first reads every 32nd block and takes the KS-th largest of those keys
// as a bound LB, then reads all blocks once and keeps the ones with key >= LB in shared memory.  When those hold at
// least `width` cells, the width-th largest cell key (block_topk_kernel's threshold) is >= LB, so every block at or
// above the threshold is a candidate: the threshold, `above` and the tie budget computed over the candidates with
// block_topk_kernel's rule are the reference's, and the candidates sorted by block emit the reference's cells in its
// order.  Otherwise (too few cells above LB, or more than SM_CAP candidates) the query is flagged and
// block_topk_wide_kernel<true> runs it.  STRATA_TOPK_SAMPLE=0 keeps the wide kernel alone.
constexpr int TS_STRIDE = 32, TS_CAP = 4096;
// Past TS_CAP * TS_STRIDE blocks (524,288 cells) the sampling stride doubles (64 up to 1M cells, 128 up to 2M) instead of
// failing every query at `ns > TS_CAP`, which handed the whole second half of a 1M prompt to the six-read wide kernel.
// The candidate budget, the threshold and the emit are unchanged, so the ids stay the reference's.
constexpr int TS_STRIDE_MAX = 128;

__device__ __forceinline__ int ts_block_scan(int v, int* s_w) {   // exclusive scan over the CTA's TK_T threads
    const int t = threadIdx.x, lane = t & 31, w = t >> 5;
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffffu, x, o); if (lane >= o) x += y; }
    if (lane == 31) s_w[w] = x;
    STRATA_HIP_LDS_BARRIER();
    if (w == 0) {
        int y = lane < TK_T / 32 ? s_w[lane] : 0;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) { const int z = __shfl_up_sync(0xffffffffu, y, o); if (lane >= o) y += z; }
        if (lane < TK_T / 32) s_w[lane] = y;   // inclusive warp totals
    }
    STRATA_HIP_LDS_BARRIER();
    const int base = w > 0 ? s_w[w - 1] : 0;
    const int r = base + x - v;
    STRATA_HIP_LDS_BARRIER();
    return r;
}

__global__ void __launch_bounds__(TK_T) block_topk_sample_kernel(const float* __restrict__ scores,
                                                                 const int32_t* __restrict__ steps, int64_t max_blocks,
                                                                 int64_t cap, int32_t* __restrict__ ids) {
    __shared__ __align__(16) uint32_t s_key[TS_CAP];
    __shared__ __align__(16) int32_t s_idx[TS_CAP];
    __shared__ __align__(16) int hist[256];
    __shared__ __align__(16) int s_w[TK_T / 32];
    __shared__ int s_cnt, s_cells, s_digit, s_above;
    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    int32_t* out = ids + qi * cap;
    const int t = threadIdx.x;
    if (n_kv <= width) {
        if (t == 0 && qi < TS_MAXQ) g_tk_fail[qi] = 0;
        for (int64_t j = t; j < n_kv; j += TK_T) out[j] = (int32_t) j;
        return;
    }
    const float* sc = scores + qi * max_blocks;
    const int64_t nb = n_bid + 1;
    auto weight = [&](int64_t b) -> int { return b < n_bid ? R : (int) (n_kv - n_bid * R); };
    int ts = TS_STRIDE;                           // the sampling stride: a function of nb, so uniform over the CTA
    while (ts < TS_STRIDE_MAX && nb > (int64_t) TS_CAP * ts) ts <<= 1;
    const int ns = (int) ((nb + ts - 1) / ts);
    if (ns > TS_CAP) { if (t == 0 && qi < TS_MAXQ) g_tk_fail[qi] = 1; return; }
    // 1. the bound: the KS-th largest of every ts-th block's key (a block without cells counts as the smallest key)
    for (int i = t; i < ns; i += TK_T) {
        const int64_t b = (int64_t) i * ts;
        s_key[i] = weight(b) ? order_key(sc[b]) : 0u;
    }
    const int ks_want = (int) (2 * ((width + R * ts - 1) / (R * ts)) + 16);
    int need = ks_want < ns ? ks_want : ns;
    uint32_t prefix = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = t; i < 256; i += TK_T) hist[i] = 0;
        STRATA_HIP_LDS_BARRIER();
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        for (int i = t; i < ns; i += TK_T) {
            const uint32_t k = s_key[i];
            if ((k & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[(k >> shift) & 255], 1);
        }
        STRATA_HIP_LDS_BARRIER();
        if (t == 0) {
            int cum = 0, d = 255;
            for (; d > 0; --d) {
                if (cum + hist[d] >= need) break;
                cum += hist[d];
            }
            s_digit = d;
            s_above = need - cum;
        }
        STRATA_HIP_LDS_BARRIER();
        prefix |= (uint32_t) s_digit << shift;
        need = s_above;
        STRATA_HIP_LDS_BARRIER();
    }
    const uint32_t lb = prefix;
    // 2. one read of every block: the candidates (key >= LB) and their cells
    if (t == 0) { s_cnt = 0; s_cells = 0; }
    STRATA_HIP_LDS_BARRIER();
    for (int64_t b = t; b < nb; b += TK_T) {
        const int w = weight(b);
        if (w == 0) continue;
        const uint32_t k = order_key(sc[b]);
        if (k >= lb) {
            const int pos = atomicAdd(&s_cnt, 1);
            if (pos < TS_CAP) { s_key[pos] = k; s_idx[pos] = (int32_t) b; }
            atomicAdd(&s_cells, w);
        }
    }
    STRATA_HIP_LDS_BARRIER();
    const int n = s_cnt;
    if (n > TS_CAP || s_cells < width) {   // the bound was too low or too high: the wide kernel takes this query
        if (t == 0 && qi < TS_MAXQ) g_tk_fail[qi] = 1;
        return;
    }
    if (t == 0 && qi < TS_MAXQ) g_tk_fail[qi] = 0;
    // 3. block_topk_kernel's threshold over the candidates (weighted)
    prefix = 0;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = t; i < 256; i += TK_T) hist[i] = 0;
        STRATA_HIP_LDS_BARRIER();
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        for (int i = t; i < n; i += TK_T) {
            const uint32_t k = s_key[i];
            if ((k & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[(k >> shift) & 255], weight(s_idx[i]));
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
        STRATA_HIP_LDS_BARRIER();
    }
    const uint32_t thr = prefix;
    const int eq_budget = (int) (width - above);
    // 4. the candidates in block order (bitonic sort; padding sorts last)
    int n2 = 1;
    while (n2 < n) n2 <<= 1;
    for (int i = n + t; i < n2; i += TK_T) { s_idx[i] = 0x7fffffff; s_key[i] = 0u; }
    STRATA_HIP_LDS_BARRIER();
    for (int kk = 2; kk <= n2; kk <<= 1) {
        for (int j = kk >> 1; j > 0; j >>= 1) {
            for (int i = t; i < n2; i += TK_T) {
                const int p = i ^ j;
                if (p > i) {
                    const bool up = (i & kk) == 0;
                    const int a = s_idx[i], b = s_idx[p];
                    if ((a > b) == up) {
                        s_idx[i] = b; s_idx[p] = a;
                        const uint32_t ka = s_key[i]; s_key[i] = s_key[p]; s_key[p] = ka;
                    }
                }
            }
            STRATA_HIP_LDS_BARRIER();
        }
    }
    // 5. the emit: cells above thr, and the first eq_budget cells at thr, in block order
    constexpr int PER = TS_CAP / TK_T;              // candidates per thread, consecutive
    int eqc[PER], gtc[PER];
    int my_eq = 0;
#pragma unroll
    for (int r = 0; r < PER; ++r) {
        const int i = t * PER + r;
        const int w = i < n ? weight(s_idx[i]) : 0;
        const uint32_t k = s_key[i < n ? i : 0];
        gtc[r] = (i < n && k > thr) ? w : 0;
        eqc[r] = (i < n && k == thr) ? w : 0;
        my_eq += eqc[r];
    }
    int eq_before = ts_block_scan(my_eq, s_w);
    int sel[PER], my_sel = 0;
#pragma unroll
    for (int r = 0; r < PER; ++r) {
        const int left = eq_budget - eq_before;
        const int take = left < 0 ? 0 : (left > eqc[r] ? eqc[r] : left);
        sel[r] = gtc[r] + take;
        my_sel += sel[r];
        eq_before += eqc[r];
    }
    int pos = ts_block_scan(my_sel, s_w);
#pragma unroll
    for (int r = 0; r < PER; ++r) {
        const int i = t * PER + r;
        if (sel[r] > 0) {
            const int64_t b = s_idx[i];
            for (int c = 0; c < sel[r]; ++c) out[pos + c] = (int32_t) (b * R + c);
        }
        pos += sel[r];
    }
}

// The prompt path's one-read top-k: STRATA_TOPK_SAMPLE=0 / 1 forces it off / on for any card; unset it is a Turing kernel
// of the series (STRATA_SM75_PERF=1).  (As submitted in #2093 it was on for every CUDA card; same ids, but only measured
// on an RTX 2080 Ti, so the other cards keep the wide kernel.)
bool topk_sample_on() {
    static const int env = env_tristate("STRATA_TOPK_SAMPLE");
    if (env >= 0) return env != 0;
    const QsaDeviceProps* p = qsa_current_device_props();
    return p != nullptr && (strata::sm75_default(p->major, p->minor) || sm70_default_on(p->major, p->minor));
}
#endif

#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)

// ---- Track 7 (gfx1101 Wave32): zero-sort order-preserving top-k sample kernel ----
// Ported from MistVVK/XeStrata commits b5d84746 and d60b1ce3.
// - 8-bank BF16 histogram (kHistBanks = Bf16Sc ? 8 : 4) halves LDS atomic contention
//   on tied/zero ReLU scores (BF16 total LDS ~32.1 KiB, FP32 total LDS ~36.1 KiB).
// - Zero-sort ascending filter: exclusive scan over CTA writes strictly ascending
//   s_idx[0..n-1] with NO atomicAdd(&s_cnt), skipping the 55-66 barrier bitonic sort
//   whenever tot_gt >= width. Falls back to hybrid wave32-bitonic sort only when
//   tot_gt < width (rare tie-overflow path).
// - Constant-weight hoist (b1_full = min(nb, n_bid)) drops per-block weight() checks
//   inside the full-block loop.
// - SCR = 0 B: all state lives in static __shared__ LDS (HIP-Graph capture safe).
// - Toggle: STRATA_HIP_TOPK_SAMPLE=1 (default 0 for Delta-KLD = 0.0 parity).

constexpr int TS_HIP_STRIDE = 32;
constexpr int TS_HIP_STRIDE_MAX = 128;
constexpr int TS_HIP_CAP = 4096;

__device__ __forceinline__ uint32_t order_key_bf16_hip(uint16_t raw_bf16) {
    // Convert BF16 bits to FP32 bits in upper half; NaN -> 0u; canonicalize -0 -> +0.
    const uint32_t f_bits = static_cast<uint32_t>(raw_bf16) << 16;
    const float v = __uint_as_float(f_bits) + 0.0f;
    if (!(v == v)) return 0u;
    const uint32_t b = __float_as_uint(v) >> 16;
    return (b & 0x8000u) ? ((~b) & 0xFFFFu) : (b | 0x8000u);
}

// Exclusive scan across TK_T (1024) threads using ROCm 10.2 64-bit warp mask (kQsaWarpFullMask).
__device__ __forceinline__ int ts_wave32_scan_inc_i32(int v, int lane) {
#if defined(__HIP_PLATFORM_AMD__) && defined(__gfx1101__)
    v += __builtin_amdgcn_update_dpp(0, v, 0x111, 0xf, 0xf, true);  // row_shr:1
    v += __builtin_amdgcn_update_dpp(0, v, 0x112, 0xf, 0xf, true);  // row_shr:2
    v += __builtin_amdgcn_update_dpp(0, v, 0x114, 0xf, 0xf, true);  // row_shr:4
    v += __builtin_amdgcn_update_dpp(0, v, 0x118, 0xf, 0xf, true);  // row_shr:8
    const int carry = __builtin_amdgcn_readlane(v, 15);
    if (lane >= 16) v += carry;
    return v;
#else
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(kQsaWarpFullMask, v, o);
        if (lane >= o) v += y;
    }
    return v;
#endif
}

__device__ __forceinline__ int ts_block_scan_hip(int v, int* s_w, int& out_total) {
    const int t = threadIdx.x, lane = t & 31, w = t >> 5;
    const int x = ts_wave32_scan_inc_i32(v, lane);
    if (lane == 31) s_w[w] = x;
    STRATA_HIP_LDS_BARRIER();
    if (w == 0) {
        int y = (lane < TK_T / 32) ? s_w[lane] : 0;
        y = ts_wave32_scan_inc_i32(y, lane);
        if (lane < TK_T / 32) s_w[lane] = y;
    }
    STRATA_HIP_LDS_BARRIER();
    out_total = s_w[TK_T / 32 - 1];
    const int base = (w > 0) ? s_w[w - 1] : 0;
    const int r = base + x - v;
    STRATA_HIP_LDS_BARRIER();
    return r;
}

__device__ __forceinline__ int ts_block_reduce_sum_hip(int v, int* s_w) {
    const int t = threadIdx.x, lane = t & 31, w = t >> 5;
    int x = v;
    x += qsa_shfl_xor_i32<16>(x);
    x += qsa_shfl_xor_i32<8>(x);
    x += qsa_shfl_xor_i32<4>(x);
    x += qsa_shfl_xor_i32<2>(x);
    x += qsa_shfl_xor_i32<1>(x);
    if (lane == 0) s_w[w] = x;
    STRATA_HIP_LDS_BARRIER();
    int tot = 0;
    if (w == 0) {
        tot = (lane < TK_T / 32) ? s_w[lane] : 0;
        tot += qsa_shfl_xor_i32<16>(tot);
        tot += qsa_shfl_xor_i32<8>(tot);
        tot += qsa_shfl_xor_i32<4>(tot);
        tot += qsa_shfl_xor_i32<2>(tot);
        tot += qsa_shfl_xor_i32<1>(tot);
        if (lane == 0) s_w[0] = tot;
    }
    STRATA_HIP_LDS_BARRIER();
    tot = s_w[0];
    STRATA_HIP_LDS_BARRIER();
    return tot;
}

template <bool Bf16Sc = false>
__global__ void __launch_bounds__(TK_T) block_topk_sample_hip_kernel(
    const typename std::conditional<Bf16Sc, uint16_t, float>::type* __restrict__ scores,
    const int32_t* __restrict__ steps, int64_t max_blocks, int64_t cap,
    int32_t* __restrict__ ids) {
    using ScoreT = typename std::conditional<Bf16Sc, uint16_t, float>::type;
    using KeyT = typename std::conditional<Bf16Sc, uint16_t, uint32_t>::type;
    constexpr int kHistBanks = Bf16Sc ? 8 : 4;
    constexpr int kShiftStart = Bf16Sc ? 8 : 24;
    constexpr int kSampleShiftEnd = Bf16Sc ? 0 : 16;

    __shared__ __align__(16) KeyT s_key[TS_HIP_CAP];
    __shared__ __align__(16) int32_t s_idx[TS_HIP_CAP];
    __shared__ __align__(16) int hist[kHistBanks][256];
    __shared__ __align__(16) int s_w[TK_T / 32];
    __shared__ int s_digit, s_above;

    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    int32_t* out = ids + qi * cap;
    const int t = threadIdx.x;
    const int bank = t & (kHistBanks - 1);

    if (n_kv <= width) {
        if (t == 0 && qi < TS_MAXQ) g_tk_fail[qi] = 0;
        for (int64_t j = t; j < n_kv; j += TK_T) out[j] = (int32_t) j;
        return;
    }

    const ScoreT* sc = scores + qi * max_blocks;
    const int64_t nb = n_bid + 1;
    const int64_t b1_full = (nb < n_bid) ? nb : n_bid; // constant weight == R for b < b1_full
    auto weight = [&](int64_t b) -> int { return b < n_bid ? R : (int) (n_kv - n_bid * R); };
    auto load_key = [&](int64_t b) -> uint32_t {
        if constexpr (Bf16Sc) return order_key_bf16_hip(sc[b]);
        else return order_key(sc[b]);
    };

    int ts = TS_HIP_STRIDE;
    while (ts < TS_HIP_STRIDE_MAX && nb > (int64_t) TS_HIP_CAP * ts) ts <<= 1;
    const int ns = (int) ((nb + ts - 1) / ts);
    if (ns > TS_HIP_CAP) {
        if (t == 0 && qi < TS_MAXQ) g_tk_fail[qi] = 1;
        return;
    }

    // 1. Sampled bound LB via multi-bank LDS histogram (8 banks for BF16, 4 for FP32).
    if constexpr (Bf16Sc) {
        if (((reinterpret_cast<uintptr_t>(sc) & 15u) == 0u) && ns >= 8) {
            const int64_t n_chunks = (ns + 7) >> 3;
            const int64_t chunk_stride = (int64_t) ts * 8;
            for (int64_t c = t; c < n_chunks; c += TK_T) {
                const int64_t b0 = c * chunk_stride;
                if (b0 + 8 <= n_bid) {
                    const uint4 raw = *reinterpret_cast<const uint4*>(sc + b0);
                    s_key[c * 8 + 0] = (KeyT) order_key_bf16_hip((uint16_t)(raw.x & 0xFFFFu));
                    s_key[c * 8 + 1] = (KeyT) order_key_bf16_hip((uint16_t)(raw.x >> 16));
                    s_key[c * 8 + 2] = (KeyT) order_key_bf16_hip((uint16_t)(raw.y & 0xFFFFu));
                    s_key[c * 8 + 3] = (KeyT) order_key_bf16_hip((uint16_t)(raw.y >> 16));
                    s_key[c * 8 + 4] = (KeyT) order_key_bf16_hip((uint16_t)(raw.z & 0xFFFFu));
                    s_key[c * 8 + 5] = (KeyT) order_key_bf16_hip((uint16_t)(raw.z >> 16));
                    s_key[c * 8 + 6] = (KeyT) order_key_bf16_hip((uint16_t)(raw.w & 0xFFFFu));
                    s_key[c * 8 + 7] = (KeyT) order_key_bf16_hip((uint16_t)(raw.w >> 16));
                } else {
                    for (int j = 0; j < 8; ++j) {
                        const int i = (int)(c * 8 + j);
                        if (i >= ns) break;
                        const int64_t b = (int64_t) i * ts;
                        s_key[i] = (KeyT) ((b < nb && weight(b)) ? load_key(b) : 0u);
                    }
                }
            }
        } else {
            for (int i = t; i < ns; i += TK_T) {
                const int64_t b = (int64_t) i * ts;
                s_key[i] = (KeyT) (weight(b) ? load_key(b) : 0u);
            }
        }
    } else {
        for (int i = t; i < ns; i += TK_T) {
            const int64_t b = (int64_t) i * ts;
            s_key[i] = (KeyT) (weight(b) ? load_key(b) : 0u);
        }
    }

    const int ks_want = (int) (2 * ((width + (int64_t) R * ts - 1) / ((int64_t) R * ts)) + 16);
    int need = (ks_want < ns) ? ks_want : ns;
    uint32_t prefix = 0u;
    for (int shift = kShiftStart; shift >= kSampleShiftEnd; shift -= 8) {
        for (int i = t; i < kHistBanks * 256; i += TK_T) hist[i >> 8][i & 255] = 0;
        STRATA_HIP_LDS_BARRIER();
        const uint32_t hi_mask = (shift == kShiftStart) ? 0u : (0xffffffffu << (shift + 8));
        for (int i = t; i < ns; i += TK_T) {
            const uint32_t k = (uint32_t) s_key[i];
            if ((k & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[bank][(k >> shift) & 255], 1);
        }
        STRATA_HIP_LDS_BARRIER();
        {
            const int lane = t & 31, warp = t >> 5;
            int v = 0, x = 0;
            if (t < 256) {
                const int bin = 255 - t;
#pragma unroll
                for (int bk = 0; bk < kHistBanks; ++bk) v += hist[bk][bin];
                x = ts_wave32_scan_inc_i32(v, lane);
                if (lane == 31) s_w[warp] = x;
            }
            STRATA_HIP_LDS_BARRIER();
            if (t < 256) {
                int inc = x;
                for (int w2 = 0; w2 < warp; ++w2) inc += s_w[w2];
                const int before = inc - v;
                if (before < need && (inc >= need || t == 255)) {
                    s_digit = 255 - t;
                    s_above = need - before;
                }
            }
        }
        STRATA_HIP_LDS_BARRIER();
        prefix |= (uint32_t) s_digit << shift;
        need = s_above;
        if (shift > kSampleShiftEnd) STRATA_HIP_LDS_BARRIER();
    }
    const uint32_t lb = prefix;

    // 2. Zero-sort ascending single-pass filter (strictly k > lb written directly in ascending order).
    int my_gt_cells = 0, my_eq_cells = 0;
    int base = 0;
    int64_t tail_start = 0;
    if constexpr (Bf16Sc) {
        if (((reinterpret_cast<uintptr_t>(sc) & 15u) == 0u) && b1_full >= 8) {
            const int64_t nb_v8 = b1_full >> 3;
            constexpr int kUnroll = 2;
            constexpr int64_t kStep = (int64_t) TK_T * kUnroll;
            for (int64_t v0 = 0; v0 < nb_v8; v0 += kStep) {
                uint32_t gt_mask[kUnroll];
                uint32_t k8[kUnroll][8];
                int my_cnt = 0;
#pragma unroll
                for (int u = 0; u < kUnroll; ++u) {
                    const int64_t v = v0 + (int64_t) t * kUnroll + u;
                    uint32_t gm = 0u;
                    if (v < nb_v8) {
                        const uint4 raw = *reinterpret_cast<const uint4*>(sc + v * 8);
                        const uint16_t h8[8] = {
                            (uint16_t)(raw.x & 0xFFFFu), (uint16_t)(raw.x >> 16),
                            (uint16_t)(raw.y & 0xFFFFu), (uint16_t)(raw.y >> 16),
                            (uint16_t)(raw.z & 0xFFFFu), (uint16_t)(raw.z >> 16),
                            (uint16_t)(raw.w & 0xFFFFu), (uint16_t)(raw.w >> 16),
                        };
                        int eq_c = 0;
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            const uint32_t kj = order_key_bf16_hip(h8[j]);
                            k8[u][j] = kj;
                            if (kj > lb) gm |= (1u << j);
                            else if (kj == lb) ++eq_c;
                        }
                        my_eq_cells += eq_c * R;
                    }
                    gt_mask[u] = gm;
                    my_cnt += __popc(gm);
                }
                int step_tot = 0;
                const int off = ts_block_scan_hip(my_cnt, s_w, step_tot);
                if (my_cnt > 0) {
                    int pos = base + off;
                    my_gt_cells += my_cnt * R;
#pragma unroll
                    for (int u = 0; u < kUnroll; ++u) {
                        const uint32_t gm = gt_mask[u];
                        if (gm != 0u) {
                            const int64_t b0 = (v0 + (int64_t) t * kUnroll + u) * 8;
#pragma unroll
                            for (int j = 0; j < 8; ++j) {
                                if (gm & (1u << j)) {
                                    if (pos < TS_HIP_CAP) {
                                        s_key[pos] = (KeyT) k8[u][j];
                                        s_idx[pos] = (int32_t) (b0 + j);
                                    }
                                    ++pos;
                                }
                            }
                        }
                    }
                }
                base += step_tot;
            }
            tail_start = nb_v8 * 8;
        }
    }
    // Scalar full-block + partial tail loop (order-preserving, zero atomics).
    for (int64_t b0 = tail_start; b0 < nb; b0 += TK_T) {
        const int64_t b = b0 + t;
        int w = 0;
        uint32_t k = 0u;
        bool gt = false;
        if (b < nb) {
            w = (b < b1_full) ? R : weight(b); // constant-weight hoist for b < n_bid
            if (w > 0) {
                k = load_key(b);
                if (k > lb) gt = true;
                else if (k == lb) my_eq_cells += w;
            }
        }
        int step_tot = 0;
        const int off = ts_block_scan_hip(gt ? 1 : 0, s_w, step_tot);
        if (gt) {
            const int pos = base + off;
            if (pos < TS_HIP_CAP) { s_key[pos] = (KeyT) k; s_idx[pos] = (int32_t) b; }
            my_gt_cells += w;
        }
        base += step_tot;
    }

    const int tot_gt = ts_block_reduce_sum_hip(my_gt_cells, s_w);
    const int tot_eq = ts_block_reduce_sum_hip(my_eq_cells, s_w);
    int n = base;
    if (n > TS_HIP_CAP || tot_gt + tot_eq < width) {
        if (t == 0 && qi < TS_MAXQ) g_tk_fail[qi] = 1;
        return;
    }
    if (t == 0 && qi < TS_MAXQ) g_tk_fail[qi] = 0;

    uint32_t thr = 0u;
    int eq_budget = 0;
    const bool need_sort = (tot_gt < width);
    if (need_sort) {
        // Rare tie-overflow path (e.g. lb == 0.0f ReLU ties): append lowest-index k == lb blocks.
        thr = lb;
        eq_budget = (int) (width - tot_gt);
        int need_cells = eq_budget;
        for (int64_t b0 = 0; b0 < nb && need_cells > 0; b0 += TK_T) {
            const int64_t b = b0 + t;
            int w = 0;
            bool is_eq = false;
            if (b < nb) {
                w = (b < b1_full) ? R : weight(b);
                if (w > 0 && load_key(b) == lb) is_eq = true;
            }
            int step_tot = 0;
            const int off = ts_block_scan_hip(is_eq ? 1 : 0, s_w, step_tot);
            if (is_eq) {
                const int pos = n + off;
                if (pos < TS_HIP_CAP) { s_key[pos] = (KeyT) lb; s_idx[pos] = (int32_t) b; }
            }
            n += step_tot;
            need_cells -= ts_block_reduce_sum_hip(is_eq ? w : 0, s_w);
        }
        if (n > TS_HIP_CAP) {
            if (t == 0 && qi < TS_MAXQ) g_tk_fail[qi] = 1;
            return;
        }
    } else {
        // Common path (tot_gt >= width): s_idx[0..n-1] is ALREADY strictly ascending!
        prefix = 0u;
        int above = 0;
        for (int shift = kShiftStart; shift >= 0; shift -= 8) {
            for (int i = t; i < kHistBanks * 256; i += TK_T) hist[i >> 8][i & 255] = 0;
            STRATA_HIP_LDS_BARRIER();
            const uint32_t hi_mask = (shift == kShiftStart) ? 0u : (0xffffffffu << (shift + 8));
            for (int i = t; i < n; i += TK_T) {
                const uint32_t k = (uint32_t) s_key[i];
                if ((k & hi_mask) == (prefix & hi_mask))
                    atomicAdd(&hist[bank][(k >> shift) & 255], weight(s_idx[i]));
            }
            STRATA_HIP_LDS_BARRIER();
            {
                const int lane = t & 31, warp = t >> 5;
                int v = 0, x = 0;
                if (t < 256) {
                    const int bin = 255 - t;
#pragma unroll
                    for (int bk = 0; bk < kHistBanks; ++bk) v += hist[bk][bin];
                    x = ts_wave32_scan_inc_i32(v, lane);
                    if (lane == 31) s_w[warp] = x;
                }
                STRATA_HIP_LDS_BARRIER();
                if (t < 256) {
                    int inc = x;
                    for (int w2 = 0; w2 < warp; ++w2) inc += s_w[w2];
                    const int before = above + inc - v;
                    if (before < width && (above + inc >= width || t == 255)) {
                        s_digit = 255 - t;
                        s_above = before;
                    } else if (t == 0 && above >= width) {
                        s_digit = 255;
                        s_above = above;
                    }
                }
            }
            STRATA_HIP_LDS_BARRIER();
            prefix |= (uint32_t) s_digit << shift;
            above = s_above;
            if (shift > 0) STRATA_HIP_LDS_BARRIER();
        }
        thr = prefix;
        eq_budget = (int) (width - above);
    }

    // 3. Only sort in the rare need_sort == true (tot_gt < width) tie-overflow path.
    if (need_sort) {
        int n2 = 1;
        while (n2 < n) n2 <<= 1;
        for (int i = n + t; i < n2; i += TK_T) { s_idx[i] = 0x7fffffff; s_key[i] = (KeyT) 0u; }
        STRATA_HIP_LDS_BARRIER();
        const int lane = t & 31;
        // Phase A: in-register Wave32 bitonic sort for kk <= 32
        for (int b0 = 0; b0 < n2; b0 += TK_T) {
            const int idx = b0 + t;
            int my_idx = s_idx[idx];
            uint32_t my_key = (uint32_t) s_key[idx];
            for (int kk = 2; kk <= 32; kk <<= 1) {
                for (int j = kk >> 1; j > 0; j >>= 1) {
                    const int p_idx = (j == 16) ? qsa_shfl_xor_i32<16>(my_idx)
                                    : (j == 8)  ? qsa_shfl_xor_i32<8>(my_idx)
                                    : (j == 4)  ? qsa_shfl_xor_i32<4>(my_idx)
                                    : (j == 2)  ? qsa_shfl_xor_i32<2>(my_idx)
                                                : qsa_shfl_xor_i32<1>(my_idx);
                    const uint32_t p_key = (j == 16) ? qsa_shfl_xor_u32<16>(my_key)
                                         : (j == 8)  ? qsa_shfl_xor_u32<8>(my_key)
                                         : (j == 4)  ? qsa_shfl_xor_u32<4>(my_key)
                                         : (j == 2)  ? qsa_shfl_xor_u32<2>(my_key)
                                                     : qsa_shfl_xor_u32<1>(my_key);
                    const bool hi = (lane & j) != 0;
                    const bool up = (idx & kk) == 0;
                    if (my_idx != p_idx && ((my_idx > p_idx) == (up ^ hi))) {
                        my_idx = p_idx;
                        my_key = p_key;
                    }
                }
            }
            s_idx[idx] = my_idx;
            s_key[idx] = (KeyT) my_key;
        }
        STRATA_HIP_LDS_BARRIER();
        // Phase B: hybrid LDS (j >= 32) + in-register Wave32 (j < 32)
        for (int kk = 64; kk <= n2; kk <<= 1) {
            for (int j = kk >> 1; j >= 32; j >>= 1) {
                for (int i = t; i < n2; i += TK_T) {
                    const int p = i ^ j;
                    if (p > i) {
                        const bool up = (i & kk) == 0;
                        const int a = s_idx[i], b = s_idx[p];
                        if ((a > b) == up) {
                            s_idx[i] = b; s_idx[p] = a;
                            const KeyT ka = s_key[i]; s_key[i] = s_key[p]; s_key[p] = ka;
                        }
                    }
                }
                STRATA_HIP_LDS_BARRIER();
            }
            for (int b0 = 0; b0 < n2; b0 += TK_T) {
                const int idx = b0 + t;
                int my_idx = s_idx[idx];
                uint32_t my_key = (uint32_t) s_key[idx];
                for (int j = 16; j > 0; j >>= 1) {
                    const int p_idx = (j == 16) ? qsa_shfl_xor_i32<16>(my_idx)
                                    : (j == 8)  ? qsa_shfl_xor_i32<8>(my_idx)
                                    : (j == 4)  ? qsa_shfl_xor_i32<4>(my_idx)
                                    : (j == 2)  ? qsa_shfl_xor_i32<2>(my_idx)
                                                : qsa_shfl_xor_i32<1>(my_idx);
                    const uint32_t p_key = (j == 16) ? qsa_shfl_xor_u32<16>(my_key)
                                         : (j == 8)  ? qsa_shfl_xor_u32<8>(my_key)
                                         : (j == 4)  ? qsa_shfl_xor_u32<4>(my_key)
                                         : (j == 2)  ? qsa_shfl_xor_u32<2>(my_key)
                                                     : qsa_shfl_xor_u32<1>(my_key);
                    const bool hi = (lane & j) != 0;
                    const bool up = (idx & kk) == 0;
                    if (my_idx != p_idx && ((my_idx > p_idx) == (up ^ hi))) {
                        my_idx = p_idx;
                        my_key = p_key;
                    }
                }
                s_idx[idx] = my_idx;
                s_key[idx] = (KeyT) my_key;
            }
            STRATA_HIP_LDS_BARRIER();
        }
    }

    // 4. Emit selected cell IDs in strict ascending block order.
    constexpr int PER = TS_HIP_CAP / TK_T;
    const int per_n = (n + TK_T - 1) / TK_T;
    const int i0 = t * per_n;
    int eqc[PER], gtc[PER];
    int my_eq = 0;
    for (int r = 0; r < per_n; ++r) {
        const int i = i0 + r;
        const int w = (i < n) ? weight(s_idx[i]) : 0;
        const uint32_t k = (uint32_t) s_key[(i < n) ? i : 0];
        gtc[r] = (i < n && k > thr) ? w : 0;
        eqc[r] = (i < n && k == thr) ? w : 0;
        my_eq += eqc[r];
    }
    int dummy_tot = 0;
    int eq_before = ts_block_scan_hip(my_eq, s_w, dummy_tot);
    int sel[PER], my_sel = 0;
    for (int r = 0; r < per_n; ++r) {
        const int left = eq_budget - eq_before;
        const int take = (left < 0) ? 0 : ((left > eqc[r]) ? eqc[r] : left);
        sel[r] = gtc[r] + take;
        my_sel += sel[r];
        eq_before += eqc[r];
    }
    int pos = ts_block_scan_hip(my_sel, s_w, dummy_tot);
    for (int r = 0; r < per_n; ++r) {
        const int i = i0 + r;
        if (sel[r] > 0) {
            const int64_t b = s_idx[i];
            for (int c = 0; c < sel[r]; ++c) out[pos + c] = (int32_t) (b * R + c);
        }
        pos += sel[r];
    }
}

inline bool hip_topk_sample_on() {
    static const int env = env_tristate("STRATA_HIP_TOPK_SAMPLE");
    if (env >= 0) return env != 0;
    const QsaDevicePropsCacheEntry* p = qsa_current_device_props();
    return p != nullptr && p->warp_size == 32 && gfx_arch_is(p->gcn_arch_name, "gfx1101");
}

#endif // defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
