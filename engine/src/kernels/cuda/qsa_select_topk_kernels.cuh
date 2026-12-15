// src/kernels/cuda/qsa_select_topk_kernels.cuh - register, wide, and multi-CTA
// radix top-k QSA block selection kernels for RX 7800 XT (gfx1101 / Wave32 / ROCm 10.2 / HIP).
// Included by qsa_select.cu inside namespace strata::kernels.
#pragma once

namespace {

// ---- top-k with each query's keys read once: 1,024 threads hold up to TK_PER / TK_PER_MAX consecutive blocks' keys in
// registers (contexts up to 4 * 1024 * 66 = 270,336 cells on gfx1101 Wave32), per-warp histograms, block-wide scans.
// The selection rule is block_topk_kernel's (radix threshold, ties to the lowest index, cells ascending): identical ids.
constexpr int TK_T = 1024;
constexpr int TK_PER = 33;
#if defined(__HIPCC__)
constexpr int TK_PER_MAX = 66;
#else
constexpr int TK_PER_MAX = TK_PER;
#endif

// Wave32 DPP inclusive prefix sum on HIP (zero LDS ds_bpermute); __shfl_up_sync on CUDA.
__device__ __forceinline__ int qsa_warp_incl_scan_i32(int v, int lane) {
#if defined(__HIP_PLATFORM_AMD__) && defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE == 32)
    v += __builtin_amdgcn_update_dpp(0, v, 0x111, 0xf, 0xf, true);  // row_shr:1
    v += __builtin_amdgcn_update_dpp(0, v, 0x112, 0xf, 0xf, true);  // row_shr:2
    v += __builtin_amdgcn_update_dpp(0, v, 0x114, 0xf, 0xf, true);  // row_shr:4
    v += __builtin_amdgcn_update_dpp(0, v, 0x118, 0xf, 0xf, true);  // row_shr:8
    const int carry = __builtin_amdgcn_readlane(v, 15);
    if (lane >= 16) v += carry;
    return v;
#elif defined(__HIP_PLATFORM_AMD__)
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up(x, o, 32);
        if (lane >= o) x += y;
    }
    return x;
#else
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    return x;
#endif
}

__device__ __forceinline__ void qsa_wave_barrier() {
#if defined(__HIP_PLATFORM_AMD__)
    __builtin_amdgcn_wave_barrier();              // single-wave lockstep: zero s_barrier cost
#else
    __syncwarp();
#endif
}

__device__ __forceinline__ unsigned qsa_ballot(int pred) {
#if defined(__HIP_PLATFORM_AMD__) && defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE == 32)
    return static_cast<unsigned>(__ballot(pred));
#elif defined(__HIP_PLATFORM_AMD__)
    const unsigned long long mask64 = static_cast<unsigned long long>(__ballot(pred));
    return static_cast<unsigned>(((threadIdx.x >> 5) & 1) ? (mask64 >> 32) : (mask64 & 0xffffffffull));
#else
    return __ballot_sync(0xffffffffu, pred);
#endif
}

__device__ __forceinline__ int qsa_readlane(int v, int src) {
#if defined(__HIP_PLATFORM_AMD__) && defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE == 32)
    return __builtin_amdgcn_readlane(v, src);
#elif defined(__HIP_PLATFORM_AMD__)
    return __shfl(v, src, 32);
#else
    return __shfl_sync(0xffffffffu, v, src);
#endif
}

__device__ __forceinline__ int block_excl_scan(int v, int* s_warp, int& total) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int x = qsa_warp_incl_scan_i32(v, lane);
    if (lane == 31) s_warp[warp] = x;
    STRATA_HIP_LDS_BARRIER();
    if (warp == 0) {
        const int w = s_warp[lane];
        const int z = qsa_warp_incl_scan_i32(w, lane);
        s_warp[lane] = z - w;               // exclusive per warp
        if (lane == 31) s_warp[32] = z;     // total
    }
    STRATA_HIP_LDS_BARRIER();
    const int r = s_warp[warp] + x - v;
    total = s_warp[32];
    STRATA_HIP_LDS_BARRIER();
    return r;
}

template <int PER, bool Early, bool Wave>
__device__ __forceinline__ void block_topk_reg_body(const float* __restrict__ scores,
                                                    const int32_t* __restrict__ steps, int64_t max_blocks,
                                                    int64_t cap, int32_t* __restrict__ ids) {
    __shared__ __align__(16) int hist[TK_T / 32][256];
    __shared__ __align__(16) int s_warp[33];
    __shared__ int s_digit, s_above;
    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    // The opt-in stride is <=11264 blocks: use 32-bit row-local indices
    // (including cell offsets); keep all inter-row products and strides 64-bit.
    using Local = std::conditional_t<Early, int, int64_t>;
    const Local n_kv = __ldg(st + kStepNKv), n_bid = __ldg(st + kStepNBid), width = __ldg(st + kStepWidth);
    int32_t* out = ids + qi * cap;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    if (width <= 0) return;
    if (n_kv <= width) {
        for (Local j = t; j < n_kv; j += TK_T) out[j] = (int32_t) j;
        return;
    }
    const float* sc = scores + qi * max_blocks;
    const Local nb = n_bid + 1;
    const Local per = (nb + TK_T - 1) / TK_T;       // <= PER (the caller checks)
    const Local b0 = Local(t) * per, b1 = (b0 + per < nb) ? b0 + per : nb;
    uint32_t key[PER];
#pragma unroll
    for (int j = 0; j < PER; ++j) key[j] = (b0 + j < b1) ? order_key(__ldg(sc + b0 + j)) : 0u;
    auto weight = [&](Local b) -> int { return b < n_bid ? R : (int) (n_kv - n_bid * R); };
    static_assert(R == 4, "only the final block can be shorter than four");
    QsaPrefix rank;
    int above = 0;
    if constexpr (Wave) {
        // Adapt Shelf's identical-bin wave aggregation. Unlike a per-key
        // unanimous ballot, combine partial matches across all PER keys too.
        // Both reads are from initialized registers, even in a wholly idle wave.
        static_assert(Early && 32 * PER < 1024);
        const unsigned base = qsa_readlane((int) QsaWave::base(key[0], key[1]), 0);
        for (int i = lane; i < 256; i += 32) hist[warp][i] = 0;
        qsa_wave_barrier();
        int packed = 0;
#pragma unroll
        for (int j = 0; j < PER; ++j) {
            const int b = b0 + j;
            const unsigned bin = key[j] >> 24;
            const unsigned slot = bin - base;
            const bool hot = b < n_bid && slot < 3;
            if (b < b1 && hot) packed += QsaWave::hit(slot);
            if (b < b1 && !hot && weight(b)) atomicAdd(&hist[warp][bin], weight(b));
        }
        // Every lane participates, including zero contributions. A partial
        // tail can share a hot bin, hence this flush is atomic as well.
        const int sum = qsa_warp_sum_i32(packed);
        if (lane < 3) {
            const int cells = QsaWave::cells(sum, lane);
            if (cells) atomicAdd(&hist[warp][base + lane], cells);
        }
    }
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (!Wave || shift != 24) {
            for (int i = lane; i < 256; i += 32) hist[warp][i] = 0;
            qsa_wave_barrier();
            const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
#pragma unroll
            for (int j = 0; j < PER; ++j) {
                const Local b = b0 + j;
                if (b >= b1) break;
                const int w = weight(b);
                if (w == 0) continue;
                if ((key[j] & hi_mask) == (rank.low & hi_mask)) atomicAdd(&hist[warp][(key[j] >> shift) & 255], w);
            }
        }
        STRATA_HIP_LDS_BARRIER();
        // FoldRelay: threads 0-255 fold the 32 per-warp histograms in descending bin order directly into `v`
        // and immediately run the Wave32 DPP inclusive scan, eliminating the intermediate hist[0] write + barrier.
        int v = 0, x = 0;
        if (t < 256) {
            const int bin = 255 - t;
            for (int w2 = 0; w2 < TK_T / 32; ++w2) v += hist[w2][bin];
            x = qsa_warp_incl_scan_i32(v, lane);
            if (lane == 31) s_warp[warp] = x;
        }
        STRATA_HIP_LDS_BARRIER();
        if (t < 256) {
            int inc = x;
            for (int w2 = 0; w2 < warp; ++w2) inc += s_warp[w2];
            const int before = above + inc - v;
            if (before < width && (above + inc >= width || t == 255)) {
                s_digit = Early ? QsaPrefix::encode(255 - t, v, (int) width - before) : 255 - t;
                s_above = before;
            } else if (t == 0 && above >= width) {
                s_digit = 255;
                s_above = above;
            }
        }
        STRATA_HIP_LDS_BARRIER();
        bool done = false;
        if constexpr (Early) done = rank.append(s_digit, shift);
        else rank.low |= (uint32_t) s_digit << shift;
        above = s_above;
        if (done) break;  // same winning word for the entire CTA
        // Next iteration clears its own warp-local hist[warp][*] (already read before the barrier above) and
        // does not overwrite s_digit/s_above until after two CTA barriers, so no trailing barrier is needed.
    }
    // Chronological emit needs a class, not the precise key. Use the same
    // inclusive interval for counting and emission, including key 0xffffffff.
    const uint32_t thr = rank.high();
    const Local eq_budget = width - above;
    int gt = 0, eq = 0;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const Local b = b0 + j;
        if (b >= b1) break;
        const int w = weight(b);
        if (w == 0) continue;
        if (key[j] > thr) gt += w;
        else if (Early ? key[j] >= rank.low : key[j] == thr) eq += w;
    }
    int tot;
    Local wpos = 0;
    Local eq_left = 0;
    // Single-pass packed scan when total gt < width <= 4095 (always true for QSA topk=2048) and total eq <= 270336 < 2^19:
    // low 12 bits hold gt_before (no carry into bit 12), high 20 bits hold eq_before (fits in signed int32).
    if (Early || width <= 4095) {  // Early requires cap == 2051
        const int packed = block_excl_scan(gt + (eq << 12), s_warp, tot);
        const int gt_before = packed & 4095;
        const int eq_before = packed >> 12;
        const int eq_b = (int) eq_budget;
        const int eq_prior = eq_before < eq_b ? eq_before : eq_b;
        int my_eq = eq_b - eq_before;
        if (my_eq < 0) my_eq = 0;
        if (my_eq > eq) my_eq = eq;
        wpos = Local(gt_before + eq_prior);
        eq_left = my_eq;
    } else {
        const int eq_before = block_excl_scan(eq, s_warp, tot);
        int64_t my_eq = eq_budget - eq_before;
        if (my_eq < 0) my_eq = 0;
        if (my_eq > eq) my_eq = eq;
        const int sel = gt + (int) my_eq;
        wpos = block_excl_scan(sel, s_warp, tot);
        eq_left = my_eq;
    }
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const Local b = b0 + j;
        if (b >= b1) break;
        const int w = weight(b);
        if (w == 0) continue;
        if (key[j] > thr) {
            for (int c = 0; c < w; ++c) out[wpos++] = (int32_t) (b * R + c);
        } else if (Early ? key[j] >= rank.low : key[j] == thr) {
            for (int c = 0; c < w && eq_left > 0; ++c, --eq_left) out[wpos++] = (int32_t) (b * R + c);
        }
    }
}

template <int PER, bool Early = false>
__global__ void __launch_bounds__(TK_T, 1) block_topk_reg_kernel(const float* __restrict__ scores,
                                                                 const int32_t* __restrict__ steps, int64_t max_blocks,
                                                                 int64_t cap, int32_t* __restrict__ ids) {
    block_topk_reg_body<PER, Early, false>(scores, steps, max_blocks, cap, ids);
}

#if defined(__HIPCC__) && defined(STRATA_USE_HIP)
__global__ void __launch_bounds__(TK_T, 1) block_topk_shelf_wave_kernel(const float* __restrict__ scores,
                                                                       const int32_t* __restrict__ steps, int64_t max_blocks,
                                                                       int64_t cap, int32_t* __restrict__ ids) {
    block_topk_reg_body<11, true, true>(scores, steps, max_blocks, cap, ids);
}
__global__ void __launch_bounds__(TK_T, 1) block_topk_shelf_wave19_kernel(const float* __restrict__ scores,
                                                                         const int32_t* __restrict__ steps, int64_t max_blocks,
                                                                         int64_t cap, int32_t* __restrict__ ids) {
    block_topk_reg_body<19, true, true>(scores, steps, max_blocks, cap, ids);
}
#endif

#if defined(__HIPCC__) && defined(STRATA_USE_HIP)
// Shelf RDNA3 port (STRATA_SHELF_QSA_RADIX11=1): 11/11/10-bit register radix selection
// with Wave32 identical-bin aggregation and 8.2 KiB shared 2048-bin histogram (vs 32.9 KiB
// hist[32][256]). Eliminates the 32-warp histogram fold loop and cuts 4 passes -> 2 passes
// typical (exact QsaPrefix11 early stop at 22 bits = sign + 8 exp + 13 mantissa), 3 worst case.
// Produces bit-exact identical IDs to block_topk_kernel on all inputs.
template <int PER>
__device__ __forceinline__ void block_topk_radix11_body(const float* __restrict__ scores,
                                                        const int32_t* __restrict__ steps, int64_t max_blocks,
                                                        int64_t cap, int32_t* __restrict__ ids) {
    __shared__ __align__(16) int hist[2048];
    __shared__ __align__(16) int s_warp[33];
    __shared__ int s_digit, s_above;
    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = __ldg(st + kStepNKv), n_bid = __ldg(st + kStepNBid), width = __ldg(st + kStepWidth);
    int32_t* out = ids + qi * cap;
    const int t = threadIdx.x, lane = t & 31;
    if (width <= 0) return;
    if (n_kv <= width) {
        for (int64_t j = t; j < n_kv; j += TK_T) out[j] = (int32_t) j;
        return;
    }
    const float* sc = scores + qi * max_blocks;
    const int64_t nb = n_bid + 1;
    const int64_t per = (nb + TK_T - 1) / TK_T;   // <= PER (verified by host dispatch)
    const int64_t b0 = (int64_t) t * per, b1 = (b0 + per < nb) ? (b0 + per) : nb;
    uint32_t key[PER];
#pragma unroll
    for (int j = 0; j < PER; ++j) key[j] = (b0 + j < b1) ? order_key(__ldg(sc + b0 + j)) : 0u;
    auto weight = [&](int64_t b) -> int { return b < n_bid ? R : (int) (n_kv - n_bid * R); };
    static_assert(R == 4, "only the final block can be shorter than four");

    constexpr int kShifts[3] = {21, 10, 0};
    constexpr uint32_t kMasks[3] = {2047u, 2047u, 1023u};
    constexpr uint32_t kHiMasks[3] = {0u, 0xffe00000u, 0xfffffc00u};

    QsaPrefix11 rank;
    int above = 0;
#pragma unroll 1
    for (int pass = 0; pass < 3; ++pass) {
        const int shift = kShifts[pass];
        const uint32_t bin_mask = kMasks[pass];
        const uint32_t hi_mask = kHiMasks[pass];
        hist[t] = 0;
        if (pass < 2) hist[t + TK_T] = 0;
        STRATA_HIP_LDS_BARRIER();

        // Uniform trip count across all 32 lanes so Wave32 ballot/readlane sees every lane.
#pragma unroll
        for (int j = 0; j < PER; ++j) {
            const int64_t b = b0 + j;
            const int w = (b < b1) ? weight(b) : 0;
            const bool active = (w > 0) && ((key[j] & hi_mask) == (rank.low & hi_mask));
            const int bin = active ? (int) ((key[j] >> shift) & bin_mask) : -1;
            bool pending = active && (w == R);
            if (active && w != R) atomicAdd(&hist[bin], w);   // partial tail block
            unsigned m_pend = qsa_ballot(pending);
            if (m_pend) {
                const int l0 = __ffs((int) m_pend) - 1;
                const int b_l0 = qsa_readlane(bin, l0);
                const unsigned m0 = qsa_ballot(pending && bin == b_l0);
                if (lane == l0) atomicAdd(&hist[b_l0], __popc(m0) * R);
                if (pending && bin == b_l0) pending = false;
                m_pend &= ~m0;
                if (m_pend) {
                    const int l1 = __ffs((int) m_pend) - 1;
                    const int b_l1 = qsa_readlane(bin, l1);
                    const unsigned m1 = qsa_ballot(pending && bin == b_l1);
                    if (lane == l1) atomicAdd(&hist[b_l1], __popc(m1) * R);
                    if (pending && bin == b_l1) pending = false;
                    if (pending) atomicAdd(&hist[bin], R);   // dispersed bins: direct parallel LDS atomics
                }
            }
        }
        STRATA_HIP_LDS_BARRIER();

        if (pass < 2) {
            // 2048-bin descending scan across 1024 threads (2 bins/thread, zero 32-warp fold).
            const int d0 = 2047 - 2 * t;
            const int d1 = 2046 - 2 * t;
            const int c0 = hist[d0];
            const int c1 = hist[d1];
            const int pair = c0 + c1;
            int tot_pass = 0;
            const int excl = block_excl_scan(pair, s_warp, tot_pass);
            const int before0 = above + excl;
            if (before0 < width && (before0 + pair >= width || t == 1023)) {
                if (before0 + c0 >= width) {
                    s_digit = QsaPrefix11::encode(d0, c0, (int) width - before0);
                    s_above = before0;
                } else {
                    const int before1 = before0 + c0;
                    s_digit = QsaPrefix11::encode(d1, c1, (int) width - before1);
                    s_above = before1;
                }
            } else if (t == 0 && above >= width) {
                s_digit = 2047;
                s_above = above;
            }
        } else {
            // 1024-bin descending scan across 1024 threads (1 bin/thread).
            const int d0 = 1023 - t;
            const int c0 = hist[d0];
            int tot_pass = 0;
            const int excl = block_excl_scan(c0, s_warp, tot_pass);
            const int before0 = above + excl;
            if (before0 < width && (before0 + c0 >= width || t == 1023)) {
                s_digit = QsaPrefix11::encode(d0, c0, (int) width - before0);
                s_above = before0;
            } else if (t == 0 && above >= width) {
                s_digit = 1023;
                s_above = above;
            }
        }
        STRATA_HIP_LDS_BARRIER();
        const bool done = rank.append(s_digit, shift);
        above = s_above;
        if (done) break;
    }

    const uint32_t thr = rank.high();
    const int64_t eq_budget = width - above;
    int gt = 0, eq = 0;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int64_t b = b0 + j;
        if (b >= b1) break;
        const int w = weight(b);
        if (w == 0) continue;
        if (key[j] > thr) gt += w;
        else if (key[j] >= rank.low) eq += w;
    }
    int tot;
    int64_t wpos = 0;
    int64_t eq_left = 0;
    if (width <= 4095) {
        const int packed = block_excl_scan(gt + (eq << 12), s_warp, tot);
        const int gt_before = packed & 4095;
        const int eq_before = packed >> 12;
        const int eq_b = (int) eq_budget;
        const int eq_prior = eq_before < eq_b ? eq_before : eq_b;
        int my_eq = eq_b - eq_before;
        if (my_eq < 0) my_eq = 0;
        if (my_eq > eq) my_eq = eq;
        wpos = (int64_t) (gt_before + eq_prior);
        eq_left = my_eq;
    } else {
        const int eq_before = block_excl_scan(eq, s_warp, tot);
        int64_t my_eq = eq_budget - eq_before;
        if (my_eq < 0) my_eq = 0;
        if (my_eq > eq) my_eq = eq;
        const int sel = gt + (int) my_eq;
        wpos = block_excl_scan(sel, s_warp, tot);
        eq_left = my_eq;
    }
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int64_t b = b0 + j;
        if (b >= b1) break;
        const int w = weight(b);
        if (w == 0) continue;
        if (key[j] > thr) {
            for (int c = 0; c < w; ++c) out[wpos++] = (int32_t) (b * R + c);
        } else if (key[j] >= rank.low) {
            for (int c = 0; c < w && eq_left > 0; ++c, --eq_left) out[wpos++] = (int32_t) (b * R + c);
        }
    }
}

template <int PER>
__global__ void __launch_bounds__(TK_T, 1) block_topk_radix11_kernel(const float* __restrict__ scores,
                                                                     const int32_t* __restrict__ steps,
                                                                     int64_t max_blocks, int64_t cap,
                                                                     int32_t* __restrict__ ids) {
    block_topk_radix11_body<PER>(scores, steps, max_blocks, cap, ids);
}
#endif

// ---- a query with more blocks than the register kernel holds (or deep contexts): the register kernel's threads,
// per-warp histograms and Wave32 DPP scans, with each key read coalesced from memory on every pass.
// block_topk_kernel's selection rule (radix threshold, ties to the lowest index): identical ids.
constexpr int TS_MAXQ = 4096;
__device__ int g_tk_fail[TS_MAXQ];   // block_topk_sample_kernel: 1 = the query is block_topk_wide_kernel<true>'s
template <bool ONLY_FAILED = false, bool Early = false>
__global__ void __launch_bounds__(TK_T, 1) block_topk_wide_kernel(const float* __restrict__ scores,
                                                                  const int32_t* __restrict__ steps, int64_t max_blocks,
                                                                  int64_t cap, int32_t* __restrict__ ids) {
    if (ONLY_FAILED && !g_tk_fail[blockIdx.x]) return;
    __shared__ __align__(16) int hist[TK_T / 32][256];
    __shared__ int s_gt[TK_T / 32], s_eq[TK_T / 32], s_warp[8];
    __shared__ int s_digit, s_above;
    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = __ldg(st + kStepNKv), n_bid = __ldg(st + kStepNBid), width = __ldg(st + kStepWidth);
    int32_t* out = ids + qi * cap;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    if (width <= 0) return;
    if (n_kv <= width) {
        for (int64_t j = t; j < n_kv; j += TK_T) out[j] = (int32_t) j;
        return;
    }
    const float* sc = scores + qi * max_blocks;
    const int64_t nb = n_bid + 1;
    const int64_t per = (nb + TK_T - 1) / TK_T;       // rows of 32 blocks per warp
    auto weight = [&](int64_t b) -> int { return b < n_bid ? R : (int) (n_kv - n_bid * R); };
    QsaPrefix rank;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = lane; i < 256; i += 32) hist[warp][i] = 0;
        qsa_wave_barrier();
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        // Non-divergent chunk loop enables Wave32 leader-bin warp aggregation (eliminates 32-way pass-0 LDS conflicts).
        for (int64_t b0 = 0; b0 < nb; b0 += TK_T) {
            const int64_t b = b0 + t;
            const bool valid = (b < nb);
            const int w = valid ? weight(b) : 0;
            bool full_match = false;
            int bin = 0;
            if (w > 0) {
                const uint32_t k = order_key(__ldg(sc + b));
                if ((k & hi_mask) == (rank.low & hi_mask)) {
                    bin = (int) ((k >> shift) & 255u);
                    if (w == R) {
                        full_match = true;
                    } else {
                        atomicAdd(&hist[warp][bin], w);
                    }
                }
            }
            const unsigned m_act = qsa_ballot(full_match);
            if (m_act) {
                const int leader = __ffs((int) m_act) - 1;
                const int lbin = qsa_readlane(bin, leader);
                const unsigned m_same = qsa_ballot(full_match && bin == lbin);
                if (lane == leader) {
                    atomicAdd(&hist[warp][lbin], __popc(m_same) * R);
                } else if (full_match && bin != lbin) {
                    atomicAdd(&hist[warp][bin], R);
                }
            }
        }
        STRATA_HIP_LDS_BARRIER();
        // FoldRelay: threads 0-255 fold the 32 per-warp histograms in descending bin order directly into `v`
        // and immediately run the Wave32 DPP inclusive scan, eliminating the intermediate hist[0] write + 2 barriers/pass.
        int v = 0, x = 0;
        if (t < 256) {
            const int bin = 255 - t;
            for (int w2 = 0; w2 < TK_T / 32; ++w2) v += hist[w2][bin];
            x = qsa_warp_incl_scan_i32(v, lane);
            if (lane == 31) s_warp[warp] = x;
        }
        STRATA_HIP_LDS_BARRIER();
        if (t < 256) {
            int inc = x;
            for (int w2 = 0; w2 < warp; ++w2) inc += s_warp[w2];
            const int before = above + inc - v;
            if (before < width && (above + inc >= width || t == 255)) {
                s_digit = Early ? QsaPrefix::encode(255 - t, v, (int) (width - before)) : (255 - t);
                s_above = before;
            } else if (t == 0 && above >= width) {
                s_digit = 255;
                s_above = above;
            }
        }
        STRATA_HIP_LDS_BARRIER();
        bool done = false;
        if constexpr (Early) done = rank.append(s_digit, shift);
        else rank.low |= (uint32_t) s_digit << shift;
        above = s_above;
        if (done) break;
    }
    const uint32_t thr = rank.high();
    const int eq_budget = (int) (width - above);      // cells equal to thr that fit, lowest index first
    const int64_t w0 = (int64_t) warp * 32 * per;
    int gt = 0, eq = 0;
    for (int64_t b = w0 + lane; b < nb && b < w0 + 32 * per; b += 32) {
        const int w = weight(b);
        if (w == 0) continue;
        const uint32_t k = order_key(__ldg(sc + b));
        if (k > thr) gt += w;
        else if (Early ? (k >= rank.low) : (k == thr)) eq += w;
    }
    gt = qsa_warp_sum_i32(gt);
    eq = qsa_warp_sum_i32(eq);
    if (lane == 0) { s_gt[warp] = gt; s_eq[warp] = eq; }
    STRATA_HIP_LDS_BARRIER();
    if (warp == 0) {                                  // parallel Wave32 DPP prefix over all 32 warps (telescoped eq_prior)
        const int g2 = s_gt[lane], e2 = s_eq[lane];
        const int gt_before = qsa_warp_incl_scan_i32(g2, lane) - g2;
        const int eb = qsa_warp_incl_scan_i32(e2, lane) - e2;
        const int eq_prior = (eq_budget <= 0) ? 0 : (eb < eq_budget ? eb : eq_budget);
        s_gt[lane] = gt_before + eq_prior;
        s_eq[lane] = eb;
    }
    STRATA_HIP_LDS_BARRIER();
    int run_sel = s_gt[warp], run_eq = s_eq[warp];
    for (int64_t r0 = w0; r0 < nb && r0 < w0 + 32 * per; r0 += 32) {
        const int64_t b = r0 + lane;
        const int w = b < nb ? weight(b) : 0;
        const uint32_t k = w ? order_key(__ldg(sc + b)) : 0u;
        const int my_gt = (w && k > thr) ? w : 0;
        const int my_eq = (w && (Early ? (k <= thr && k >= rank.low) : (k == thr))) ? w : 0;
        if (qsa_ballot((my_gt | my_eq) != 0) == 0u) continue;   // a row without a selected block
        const int pe = qsa_warp_incl_scan_i32(my_eq, lane);                          // tied cells up to and with this lane
        const int left = eq_budget - (run_eq + pe - my_eq);
        const int take = left < 0 ? 0 : (left > my_eq ? my_eq : left);
        const int my_sel = my_gt + take;
        const int ps = qsa_warp_incl_scan_i32(my_sel, lane);
        int32_t* dst = out + run_sel + ps - my_sel;
        for (int c = 0; c < my_sel; ++c) dst[c] = (int32_t) (b * R + c);
        run_eq += qsa_readlane(pe, 31);
        run_sel += qsa_readlane(ps, 31);
    }
}

#if !defined(__HIPCC__)
// ---- the decode top-k on a thread-block cluster (sm_90+; S19).  One CTA per query (block_topk_reg_kernel, or
// block_topk_kernel above 33,792 blocks: a --max-context over ~135K) makes four radix passes and two scans over up to
// 65,538 blocks on ONE SM while the rest of the GPU idles - a decode window has 1-5 queries.  Here a cluster of CL_N
// CTAs shares a query: CTA r holds the keys of blocks [r * per, (r + 1) * per) in shared memory, builds the digit
// histogram of its keys, and PUSHES it into slot r of every CTA's `hin` (distributed shared memory); after one cluster
// barrier each CTA sums the CL_N slots itself, so all of them take the same digit.  The emit pass needs each CTA's
// cells above / at the threshold: pushed the same way, then each CTA offsets its own by the ranks before it.
// RTX 5070, per call at capacity = context (decode_cluster_parity --bench): 21.9 -> 15.6 us at 32K, 58 -> 18 at 128K,
// 200 -> 22 at 262K (the one-CTA kernels' digit search was serial, too: one thread over 256 bins per pass).
//
// IDENTICAL IDS, by construction rather than by luck: the threshold thr (the width-th largest key, cells counted with
// their weights) and `above` (cells with a larger key) are pure functions of the multiset of (key, weight) - integer
// histograms, summed in any order - and the digit rule is block_topk_kernel's, written as a scan (the largest digit d
// whose cells at or above it reach `need`; 0 when none). The cells emitted are then fixed: every cell of a block with
// key > thr, and the first eq_budget = width - above cells at thr in ascending order (a block at thr may be cut),
// written in ascending cell order. Position of a thread's first cell = (cells above thr before it) + min(cells at thr
// before it, eq_budget): the telescoped sum of the reference's per-thread clamp. NaN keys are 0 (order_key) as there.
//
// Barriers: barrier.cluster arrive / wait (each CTA's threads all take part; it also orders the CTA's own shared
// memory, so it doubles as __syncthreads). Phase 0 is a relaxed arrive at entry, waited before the first remote store
// (a CTA's shared memory exists once it runs). Pushes go out before the arrive that releases them, and nothing reads
// another CTA's memory after the last wait - so a CTA may exit without a closing barrier (a wait counts the threads
// that have not exited). `hin` alternates by pass parity: CTA x reads slot buffer p&1 in pass p before arriving at
// pass p+1's barrier, and nobody writes buffer p&1 again (pass p+2) before waiting on that barrier.
constexpr int CL_N = 8;        // CTAs per query (the portable cluster size)
constexpr int CL_T = 1024;     // threads per CTA
constexpr int CL_MAXQ = 16;    // larger calls (prefill sub-batches) fill the GPU with one CTA per query already
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define STRATA_SEL_CLUSTER 1
#else
#define STRATA_SEL_CLUSTER 0   // an older target's code is a trap; qsa_block_topk_cluster never launches it there
#endif

#if STRATA_SEL_CLUSTER
__device__ __forceinline__ void cl_arrive_relaxed() {
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void cl_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void cl_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory"); }
__device__ __forceinline__ unsigned cl_rank() {
    unsigned r;
    asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(r));
    return r;
}
template <typename T> __device__ __forceinline__ T* cl_map(T* p, unsigned rank) {   // p in CTA `rank`'s shared memory
    uint64_t o;
    asm volatile("mapa.u64 %0, %1, %2;\n" : "=l"(o) : "l"((uint64_t) p), "r"(rank));
    return reinterpret_cast<T*>(o);
}
// exclusive block scan of a 64-bit value over CL_T threads; `total` = the CTA's sum
__device__ __forceinline__ unsigned long long cl_excl_scan64(unsigned long long v, unsigned long long* s_warp,
                                                             unsigned long long& total) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    unsigned long long x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const unsigned long long y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) s_warp[warp] = x;
    STRATA_HIP_LDS_BARRIER();
    if (warp == 0) {
        const unsigned long long w = s_warp[lane];
        unsigned long long z = w;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const unsigned long long y = __shfl_up_sync(0xffffffffu, z, o);
            if (lane >= o) z += y;
        }
        s_warp[lane] = z - w;
        if (lane == 31) s_warp[32] = z;
    }
    STRATA_HIP_LDS_BARRIER();
    total = s_warp[32];
    return s_warp[warp] + x - v;
}
#endif

// grid (CL_N, nq), cluster (CL_N, 1, 1), CL_T threads, dynamic shared memory: ceil(max_blocks / CL_N) keys
__global__ void __launch_bounds__(CL_T) block_topk_cluster_kernel(const float* __restrict__ scores,
                                                                  const int32_t* __restrict__ steps, int64_t max_blocks,
                                                                  int64_t cap, int32_t* __restrict__ ids) {
#if STRATA_SEL_CLUSTER
    extern __shared__ __align__(16) uint32_t keys[];                  // this CTA's blocks' keys
    __shared__ __align__(16) int hin[2][CL_N][256];     // the cluster's histograms, slot = the pushing rank
    __shared__ __align__(16) int hloc[2][256];          // this CTA's histogram
    __shared__ __align__(16) unsigned long long cnt[CL_N];            // per rank: its cells above thr (low 32 bits) and at it (high)
    __shared__ __align__(16) unsigned long long s_warp[33];
    __shared__ uint32_t s_prefix;
    __shared__ int s_above;
    const unsigned rank = cl_rank();
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    cl_arrive_relaxed();                                // phase 0: this CTA runs
    const int64_t qi = blockIdx.y;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = __ldg(st + kStepNKv), n_bid = __ldg(st + kStepNBid), width = __ldg(st + kStepWidth);
    int32_t* out = ids + qi * cap;
    if (n_kv <= width) {                                // the identity, split over the cluster; no remote access
        for (int64_t j = (int64_t) rank * CL_T + t; j < n_kv; j += (int64_t) CL_N * CL_T) out[j] = (int32_t) j;
        return;
    }
    // the tail block n_bid weighs its cells (0..3); with none it is not a candidate (the reference skips w == 0)
    const int wtail = (int) (n_kv - n_bid * R);
    const int64_t nbe = n_bid + (wtail > 0 ? 1 : 0);
    const int64_t per = (nbe + CL_N - 1) / CL_N;       // <= ceil(max_blocks / CL_N), the keys the host sized
    const int64_t lo = (int64_t) rank * per < nbe ? (int64_t) rank * per : nbe;
    const int64_t hi = lo + per < nbe ? lo + per : nbe;
    const int n = (int) (hi - lo);
    const int tail_i = (wtail > 0 && n_bid >= lo && n_bid < hi) ? (int) (n_bid - lo) : -1;
    const float* sc = scores + qi * max_blocks + lo;
    for (int i = t; i < n; i += CL_T) keys[i] = order_key(sc[i]);
    for (int i = t; i < 2 * 256; i += CL_T) (&hloc[0][0])[i] = 0;
    STRATA_HIP_LDS_BARRIER();
    uint32_t prefix = 0;
    int above = 0;                                      // cells strictly above the digits fixed so far
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        const uint32_t hmask = pass == 0 ? 0u : (0xffffffffu << (shift + 8));
        int* hl = hloc[pass & 1];
        // warp-aggregated: the scores share their top bits, so plain atomics would queue on a few bins
        for (int i0 = 0; i0 < n; i0 += CL_T) {
            const int i = i0 + t;
            int bin = -1;
            if (i < n) {
                const uint32_t k = keys[i];
                if ((k & hmask) == prefix) bin = (int) ((k >> shift) & 255);
            }
            const unsigned same = __match_any_sync(0xffffffffu, bin);
            if (bin >= 0 && lane == __ffs(same) - 1) atomicAdd(&hl[bin], __popc(same) * R);
            if (bin >= 0 && i == tail_i) atomicAdd(&hl[bin], wtail - R);
        }
        STRATA_HIP_LDS_BARRIER();
        if (pass == 0) cl_wait();                       // phase 0 done: every CTA's shared memory is there
        for (int i = t; i < CL_N * 64; i += CL_T) {     // the histogram into slot `rank` of every CTA, as int4
            const int dst = i >> 6, c = i & 63;
            *cl_map(reinterpret_cast<int4*>(&hin[pass & 1][rank][0]) + c, (unsigned) dst) =
                reinterpret_cast<const int4*>(hl)[c];
        }
        for (int i = t; i < 256; i += CL_T) hloc[(pass + 1) & 1][i] = 0;
        cl_arrive();
        cl_wait();
        if (warp == 0) {
            // lane L owns digits 255 - 8L down to 248 - 8L; the digit holding the need-th cell from the top
            const int need = (int) width - above;
            int tot[8], part = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int d = 255 - 8 * lane - k;
                int v = 0;
#pragma unroll
                for (int r = 0; r < CL_N; ++r) v += hin[pass & 1][r][d];
                tot[k] = v;
                part += v;
            }
            int incl = part;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int y = __shfl_up_sync(0xffffffffu, incl, o);
                if (lane >= o) incl += y;
            }
            const int excl = incl - part;
            const unsigned hit = __ballot_sync(0xffffffffu, excl < need && incl >= need);
            // no hit cannot happen (the cells total n_kv > width); the reference would then take digit 0
            const int who = hit ? __ffs(hit) - 1 : 31;
            if (lane == who) {
                int acc = excl, k = 0;
                for (; k < 7; ++k) {
                    if (acc + tot[k] >= need) break;
                    acc += tot[k];
                }
                s_prefix = prefix | ((uint32_t) (255 - 8 * lane - k) << shift);
                s_above = above + acc;
            }
        }
        STRATA_HIP_LDS_BARRIER();
        prefix = s_prefix;
        above = s_above;
    }
    const uint32_t thr = prefix;
    const int64_t eq_budget = width - above;           // cells at thr that fit, lowest index first
    // each thread a contiguous run of the CTA's keys; an odd run length keeps the shared reads conflict-free
    int seg = (n + CL_T - 1) / CL_T;
    if ((seg & 1) == 0 && seg > 0) ++seg;
    const int s0 = t * seg < n ? t * seg : n, s1 = s0 + seg < n ? s0 + seg : n;
    uint32_t gt = 0, eq = 0;
    for (int i = s0; i < s1; ++i) {
        const uint32_t k = keys[i], w = i == tail_i ? (uint32_t) wtail : (uint32_t) R;
        if (k > thr) gt += w;
        else if (k == thr) eq += w;
    }
    unsigned long long cta;
    const unsigned long long before =
        cl_excl_scan64((unsigned long long) gt | ((unsigned long long) eq << 32), s_warp, cta);
    if (t < CL_N) *cl_map(&cnt[rank], (unsigned) t) = cta;
    cl_arrive();
    cl_wait();
    int64_t gt_off = 0, eq_off = 0;
    for (unsigned r = 0; r < rank; ++r) {
        gt_off += (int64_t) (cnt[r] & 0xffffffffu);
        eq_off += (int64_t) (cnt[r] >> 32);
    }
    const int64_t eq_before = eq_off + (int64_t) (before >> 32);
    int64_t wpos = gt_off + (int64_t) (before & 0xffffffffu) + (eq_before < eq_budget ? eq_before : eq_budget);
    int64_t eq_left = eq_budget - eq_before;
    if (eq_left < 0) eq_left = 0;
    for (int i = s0; i < s1; ++i) {
        const uint32_t k = keys[i];
        const int w = i == tail_i ? wtail : R;
        const int64_t b = lo + i;
        if (k > thr) {
            for (int c = 0; c < w; ++c) out[wpos++] = (int32_t) (b * R + c);
        } else if (k == thr) {
            for (int c = 0; c < w && eq_left > 0; ++c, --eq_left) out[wpos++] = (int32_t) (b * R + c);
        }
    }
#else
    (void) scores; (void) steps; (void) max_blocks; (void) cap; (void) ids;
    __trap();
#endif
}
#endif  // !__HIPCC__

// ---- multi-CTA decode top-k (STRATA_TOPK_MULTI=1 under STRATA_SELECT_LONG).
// Each query gets n CTAs (grid n x nq), CTA r taking blocks [r * per, (r + 1) * per), across six capturable kernels:
// 4 radix histogram passes, count, and emit. Identical ids to block_topk_kernel.
constexpr int MT_T = 256;                   // threads per CTA
constexpr int MT_W = MT_T / 32;             // warps per CTA
constexpr int MT_U = 4;                     // rows of loads in flight per warp
constexpr int MT_NMAX = 32;                 // CTAs per query, at most
constexpr int MT_MAXQ = 16;                 // more queries per call fill the GPU with one CTA each already
// scratch per query (int32): pass 0's rows [MT_NMAX][256], passes 1-3 [3][256], state [5][2], counts [MT_NMAX][MT_W][2]
constexpr int MT_ACC = MT_NMAX * 256, MT_STATE = MT_ACC + 3 * 256, MT_CNT = MT_STATE + 16;
constexpr int MT_Q_INTS = MT_CNT + 2 * MT_NMAX * MT_W + 64;
static_assert(MT_NMAX * MT_W <= MT_T, "the emit sums the earlier CTAs' warp counts one per thread");

struct MtQuery {
    int64_t n_kv, n_bid, width, lo, hi, row0;   // row0: the first block of this warp's first row
    int rpw, wtail;
    bool all;                                    // n_kv <= width: every cell, nothing to select
};

__device__ __forceinline__ MtQuery mt_query(const int32_t* __restrict__ steps) {
    const int32_t* st = steps + (int64_t) blockIdx.y * kStepCount;
    MtQuery m;
    m.n_kv = __ldg(st + kStepNKv);
    m.n_bid = __ldg(st + kStepNBid);
    m.width = __ldg(st + kStepWidth);
    m.all = m.n_kv <= m.width;
    // the tail block n_bid weighs its cells (0..3); with none it is not a candidate (the reference skips w == 0)
    m.wtail = (int) (m.n_kv - m.n_bid * R);
    const int64_t nbe = m.n_bid + (m.wtail > 0 ? 1 : 0);
    const int64_t per = (nbe + gridDim.x - 1) / gridDim.x;
    m.lo = (int64_t) blockIdx.x * per < nbe ? (int64_t) blockIdx.x * per : nbe;
    m.hi = m.lo + per < nbe ? m.lo + per : nbe;
    m.rpw = (int) (((m.hi - m.lo + 31) / 32 + MT_W - 1) / MT_W);
    m.row0 = m.lo + (int64_t) (threadIdx.x >> 5) * m.rpw * 32;
    return m;
}

// rows j0 .. j0 + MT_U - 1 of this warp: key[u] for block row0 + 32 (j0 + u) + lane (0 past hi or the warp's rows)
__device__ __forceinline__ void mt_load(const MtQuery& m, const float* __restrict__ sc, int j0, uint32_t (&key)[MT_U]) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int u = 0; u < MT_U; ++u) {
        const int64_t b = m.row0 + 32 * (j0 + u) + lane;
        key[u] = (j0 + u < m.rpw && b < m.hi) ? order_key(__ldg(sc + b)) : 0u;
    }
}

// inclusive scan of one int value per thread over the MT_T threads (Wave32 DPP).
// Called once per kernel launch (s_w is never overwritten afterward), so no trailing barrier is needed.
__device__ __forceinline__ int mt_incl_scan(int v, int* s_w) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int x = qsa_warp_incl_scan_i32(v, lane);
    if (lane == 31) s_w[warp] = x;
    STRATA_HIP_LDS_BARRIER();
    int off = 0;
    for (int w = 0; w < warp; ++w) off += s_w[w];
    return x + off;
}

// The digit at `shift` from the 256 counts (thread t holds digit 255 - t's): block_topk_kernel's rule.
// Called at most once per kernel launch (s_ex / s_i are never overwritten afterward), so no trailing barrier is needed.
__device__ __forceinline__ void mt_choose(int v, int64_t width, int shift, uint32_t& prefix, int& above, int* s_w,
                                          int* s_ex, int* s_i) {
    const int t = threadIdx.x;
    if (t == 0) *s_i = 255;                              // no digit >= 1 reaches it: 0, all of 1..255 above
    const int incl = mt_incl_scan(v, s_w);
    s_ex[t] = incl - v;
    const int64_t need = width - above;
    if (t < 255 && incl >= need && incl - v < need) *s_i = t;   // the one t where the running count crosses `need`
    STRATA_HIP_LDS_BARRIER();
    const int i = *s_i;
    prefix |= (uint32_t) (255 - i) << shift;
    above += s_ex[i];
}

// pass PASS's histogram of the CTA's keys under the prefix so far (PASS >= 1 first takes digit PASS - 1)
template <int PASS>
__global__ void __launch_bounds__(MT_T, 4) block_topk_multi_hist_kernel(const float* __restrict__ scores,
                                                                        const int32_t* __restrict__ steps,
                                                                        int64_t max_blocks, int32_t* __restrict__ scratch) {
    __shared__ __align__(16) int h[MT_W][256];
    __shared__ int s_w[MT_W], s_ex[256], s_i;
    const MtQuery m = mt_query(steps);
    if (m.all) return;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const float* sc = scores + (int64_t) blockIdx.y * max_blocks;
    uint32_t key[MT_U];
    mt_load(m, sc, 0, key);                              // in flight while the digit is taken
    for (int i = t; i < MT_W * 256; i += MT_T) (&h[0][0])[i] = 0;
    int32_t* qs = scratch + (int64_t) blockIdx.y * MT_Q_INTS;
    uint32_t prefix = 0;
    int above = 0;
    if (PASS == 0) {
        if (blockIdx.x == 0)                            // passes 1-3 sum into these: zero them for this call
            for (int i = t; i < 3 * 256; i += MT_T) qs[MT_ACC + i] = 0;
    } else {
        int v = 0;
        if (PASS == 1) {                                 // pass 0: one row per CTA
#pragma unroll 8
            for (unsigned r = 0; r < gridDim.x; ++r) v += qs[r * 256 + 255 - t];
        } else {
            prefix = (uint32_t) qs[MT_STATE + 2 * (PASS - 1)];
            above = qs[MT_STATE + 2 * (PASS - 1) + 1];
            v = qs[MT_ACC + (PASS - 2) * 256 + 255 - t];
        }
        mt_choose(v, m.width, 32 - 8 * PASS, prefix, above, s_w, s_ex, &s_i);
        if (blockIdx.x == 0 && t == 0) {
            qs[MT_STATE + 2 * PASS] = (int) prefix;
            qs[MT_STATE + 2 * PASS + 1] = above;
        }
    }
    STRATA_HIP_LDS_BARRIER();
    const int shift = 24 - 8 * PASS;
    const uint32_t hmask = PASS == 0 ? 0u : (0xffffffffu << (shift + 8));
#pragma unroll 1
    for (int j0 = 0; j0 < m.rpw; j0 += MT_U) {           // uniform over the warp: the ballots see all its lanes
      if (j0 > 0) mt_load(m, sc, j0, key);
#pragma unroll
      for (int u = 0; u < MT_U; ++u) {
        if (j0 + u >= m.rpw) break;
        const int64_t b = m.row0 + 32 * (j0 + u) + lane;
        const int bin = (b < m.hi && (key[u] & hmask) == prefix) ? (int) ((key[u] >> shift) & 255) : -1;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        // PR #8527: warp-aggregated histogram via __match_any_sync on sm_70+ (one atomicAdd per distinct bin per warp)
        const unsigned same = __match_any_sync(0xffffffffu, bin);
        if (bin >= 0 && lane == __ffs(same) - 1) atomicAdd(&h[warp][bin], __popc(same) * R);
#elif defined(__HIP_PLATFORM_AMD__) && defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE == 32)
        // Wave32 warp-aggregated leader bin via __ballot + v_readlane_b32 (zero ds_bpermute)
        const unsigned pend = static_cast<unsigned>(__ballot(bin >= 0));
        if (pend) {
            const int leader = __ffs(pend) - 1;
            const int lb = __builtin_amdgcn_readlane(bin, leader);
            const unsigned same = static_cast<unsigned>(__ballot(bin == lb));
            if (lane == leader) atomicAdd(&h[warp][lb], __popc(same) * R);
            else if (bin >= 0 && bin != lb) atomicAdd(&h[warp][bin], R);
        }
#elif defined(__HIP_PLATFORM_AMD__)
        // Wave64 half-wave warp-aggregated leader bin via qsa_ballot + qsa_readlane (avoids 64-bit mask truncation & double-counting)
        const unsigned pend = qsa_ballot(bin >= 0);
        if (pend) {
            const int leader = __ffs(pend) - 1;
            const int lb = qsa_readlane(bin, leader);
            const unsigned same = qsa_ballot(bin == lb);
            if (lane == leader) atomicAdd(&h[warp][lb], __popc(same) * R);
            else if (bin >= 0 && bin != lb) atomicAdd(&h[warp][bin], R);
        }
#else
        // the scores share their top bits: the lanes on the first lane's bin in one atomic (no __match_any_sync on 6.x)
        const unsigned pend = __ballot_sync(0xffffffffu, bin >= 0);
        if (pend) {
            const int leader = __ffs(pend) - 1;
            const int lb = __shfl_sync(0xffffffffu, bin, leader);
            const unsigned same = __ballot_sync(0xffffffffu, bin == lb);
            if (lane == leader) atomicAdd(&h[warp][lb], __popc(same) * R);
            else if (bin >= 0 && bin != lb) atomicAdd(&h[warp][bin], R);
        }
#endif
        if (bin >= 0 && b == m.n_bid) atomicAdd(&h[warp][bin], m.wtail - R);
      }
    }
    STRATA_HIP_LDS_BARRIER();
    int sum = 0;
#pragma unroll
    for (int w = 0; w < MT_W; ++w) sum += h[w][t];
    if (PASS == 0) qs[blockIdx.x * 256 + t] = sum;
    else if (sum != 0) atomicAdd(&qs[MT_ACC + (PASS - 1) * 256 + t], sum);
}

// digit 3 (the threshold), then each warp's cells above it and at it
__global__ void __launch_bounds__(MT_T, 4) block_topk_multi_count_kernel(const float* __restrict__ scores,
                                                                         const int32_t* __restrict__ steps,
                                                                         int64_t max_blocks, int32_t* __restrict__ scratch) {
    __shared__ int s_w[MT_W], s_ex[256], s_i;
    const MtQuery m = mt_query(steps);
    if (m.all) return;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const float* sc = scores + (int64_t) blockIdx.y * max_blocks;
    uint32_t key[MT_U];
    mt_load(m, sc, 0, key);
    int32_t* qs = scratch + (int64_t) blockIdx.y * MT_Q_INTS;
    uint32_t prefix = (uint32_t) qs[MT_STATE + 6];
    int above = qs[MT_STATE + 7];
    mt_choose(qs[MT_ACC + 2 * 256 + 255 - t], m.width, 0, prefix, above, s_w, s_ex, &s_i);
    if (blockIdx.x == 0 && t == 0) {
        qs[MT_STATE + 8] = (int) prefix;
        qs[MT_STATE + 9] = above;
    }
    const uint32_t thr = prefix;
    int gt = 0, eq = 0;
#pragma unroll 1
    for (int j0 = 0; j0 < m.rpw; j0 += MT_U) {
        if (j0 > 0) mt_load(m, sc, j0, key);
#pragma unroll
        for (int u = 0; u < MT_U; ++u) {
            const int64_t b = m.row0 + 32 * (j0 + u) + lane;
            if (j0 + u >= m.rpw || b >= m.hi) continue;
            const int w = b == m.n_bid ? m.wtail : R;
            if (key[u] > thr) gt += w;
            else if (key[u] == thr) eq += w;
        }
    }
    gt = qsa_warp_sum_i32(gt);
    eq = qsa_warp_sum_i32(eq);
    if (lane == 0) {
        qs[MT_CNT + 2 * (blockIdx.x * MT_W + warp)] = gt;
        qs[MT_CNT + 2 * (blockIdx.x * MT_W + warp) + 1] = eq;
    }
}

// the cells, ascending: a warp's first cell goes after the cells the CTAs and warps before it selected
__global__ void __launch_bounds__(MT_T, 4) block_topk_multi_emit_kernel(const float* __restrict__ scores,
                                                                        const int32_t* __restrict__ steps,
                                                                        int64_t max_blocks, int64_t cap,
                                                                        int32_t* __restrict__ ids,
                                                                        const int32_t* __restrict__ scratch) {
    __shared__ __align__(16) unsigned long long s_w[MT_W];
    const MtQuery m = mt_query(steps);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    int32_t* out = ids + (int64_t) blockIdx.y * cap;
    if (m.all) {                                         // the identity, split over the CTAs
        for (int64_t j = (int64_t) blockIdx.x * MT_T + t; j < m.n_kv; j += (int64_t) gridDim.x * MT_T) out[j] = (int32_t) j;
        return;
    }
    const float* sc = scores + (int64_t) blockIdx.y * max_blocks;
    uint32_t key[MT_U];
    mt_load(m, sc, 0, key);
    const int32_t* qs = scratch + (int64_t) blockIdx.y * MT_Q_INTS;
    const uint32_t thr = (uint32_t) qs[MT_STATE + 8];
    const int eq_budget = (int) (m.width - qs[MT_STATE + 9]);   // cells at thr that fit, lowest index first
    // the cells of the warps before this one: the earlier CTAs' (one warp count per thread), then this CTA's
    unsigned c_gt = 0, c_eq = 0;
    if (t < (int) blockIdx.x * MT_W) {
        c_gt = (unsigned) qs[MT_CNT + 2 * t];
        c_eq = (unsigned) qs[MT_CNT + 2 * t + 1];
    }
    c_gt = qsa_warp_sum_u32(c_gt);
    c_eq = qsa_warp_sum_u32(c_eq);
    if (lane == 0) s_w[warp] = (unsigned long long) c_gt | ((unsigned long long) c_eq << 32);
    STRATA_HIP_LDS_BARRIER();
    unsigned long long before = 0;
    for (int w = 0; w < MT_W; ++w) before += s_w[w];
    for (int w = 0; w < warp; ++w) {
        const int i = (int) blockIdx.x * MT_W + w;
        before += (unsigned long long) (unsigned) qs[MT_CNT + 2 * i] |
                  ((unsigned long long) (unsigned) qs[MT_CNT + 2 * i + 1] << 32);
    }
    const int gt_before = (int) (before & 0xffffffffu), eq_before = (int) (before >> 32);
    int run_sel = gt_before + (eq_before < eq_budget ? eq_before : eq_budget), run_eq = eq_before;
#pragma unroll 1
    for (int j0 = 0; j0 < m.rpw; j0 += MT_U) {
      if (j0 > 0) mt_load(m, sc, j0, key);
#pragma unroll
      for (int u = 0; u < MT_U; ++u) {
        if (j0 + u >= m.rpw) break;
        const int64_t b = m.row0 + 32 * (j0 + u) + lane;
        const int w = b < m.hi ? (b == m.n_bid ? m.wtail : R) : 0;
        const uint32_t k = key[u];
        const int my_gt = (w && k > thr) ? w : 0, my_eq = (w && k == thr) ? w : 0;
        if (qsa_ballot((my_gt | my_eq) != 0) == 0u) continue;   // a row without a selected block
        const int pe = qsa_warp_incl_scan_i32(my_eq, lane);                          // tied cells up to and with this lane
        const int left = eq_budget - (run_eq + pe - my_eq);
        const int take = left < 0 ? 0 : (left > my_eq ? my_eq : left);
        const int my_sel = my_gt + take;
        const int ps = qsa_warp_incl_scan_i32(my_sel, lane);
        int32_t* dst = out + run_sel + ps - my_sel;
        for (int cc = 0; cc < my_sel; ++cc) dst[cc] = (int32_t) (b * R + cc);
        run_eq += qsa_readlane(pe, 31);
        run_sel += qsa_readlane(ps, 31);
      }
    }
}
}  // namespace
