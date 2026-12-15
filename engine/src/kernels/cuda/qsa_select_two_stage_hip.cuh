// src/kernels/cuda/qsa_select_two_stage_hip.cuh - RDNA3 (gfx1101, Wave32) port of
// Shelf's Two-Stage Coarse-to-Fine QSA Indexer (64-token coarse superblock lambda-weighted
// upper bound + top-M=256 fine-block exact FP32 scoring).
// Included by qsa_select.cu inside namespace strata::kernels immediately after
// qsa_select_hier_hip.cuh and before qsa_select_two_pass.cuh.
//
// Gated by STRATA_SHELF_QSA_TWO_STAGE (default ON on gfx1101 Wave32 for reach >= 8192 blocks;
// set STRATA_SHELF_QSA_TWO_STAGE=0 to opt out). Companion knobs mirror Shelf:
//   STRATA_SHELF_QSA_TWO_STAGE_MIN_BLOCKS  (default 8192, min 512)
//   STRATA_SHELF_QSA_COARSE_TOPM           (default 256, range [32, 512])
//   STRATA_SHELF_QSA_COARSE_LAMBDA_ROPE    (default 0.5, range [0.0, 1.0], dims 0..63)
//   STRATA_SHELF_QSA_COARSE_LAMBDA_NOPE    (default 1.0, range [0.0, 1.0], dims 64..127)
//
// Preserves Lane 3 (STRATA_QSA_STREAM_SELECT / STRATA_QSA_BOUND_PRUNE),
// Lane 5 (STRATA_QSA_PREFIX / STRATA_SHELF_QSA_WAVE), Lane 6 (STRATA_SHELF_QSA_RADIX11 /
// STRATA_SHELF_QSA_HIER), and STRATA_QSA_INDEXER_INT8.
#pragma once

#if defined(__HIPCC__)
namespace {

constexpr int kTwoStageMaxTopM = 512;
constexpr int kTwoStageDefaultTopM = 256;
constexpr int64_t kTwoStageDefaultMinBlocks = 8192;
constexpr int kTwoStageSelStride = kTwoStageMaxTopM + 1;  // +1 for trailing partial superblock

struct QsaTwoStageHipConfig {
    bool enabled = true;
    bool explicit_on = false;
    int coarse_top_m = kTwoStageDefaultTopM;
    int64_t min_blocks = kTwoStageDefaultMinBlocks;
    float lambda_rope = 0.5f;
    float lambda_nope = 1.0f;
};

inline QsaTwoStageHipConfig qsa_two_stage_hip_config() noexcept {
    QsaTwoStageHipConfig c{};
    const char* en = std::getenv("STRATA_SHELF_QSA_TWO_STAGE");
    if (en != nullptr && en[0] != '\0') {
        if (std::strcmp(en, "0") == 0) {
            c.enabled = false;
        } else if (std::strcmp(en, "auto") != 0) {
            c.enabled = true;
            c.explicit_on = true;
        }
    }
    if (const char* tm = std::getenv("STRATA_SHELF_QSA_COARSE_TOPM"); tm != nullptr && tm[0] != '\0') {
        const unsigned long v = std::strtoul(tm, nullptr, 10);
        if (v >= 32ul && v <= (unsigned long) kTwoStageMaxTopM) c.coarse_top_m = (int) v;
    }
    if (const char* mb = std::getenv("STRATA_SHELF_QSA_TWO_STAGE_MIN_BLOCKS"); mb != nullptr && mb[0] != '\0') {
        const unsigned long v = std::strtoul(mb, nullptr, 10);
        if (v >= 512ul) c.min_blocks = (int64_t) v;
    } else if (const char* tp_mb = std::getenv("STRATA_SELECT_TWO_PASS_MIN"); tp_mb != nullptr && tp_mb[0] != '\0') {
        const long long v = std::atoll(tp_mb);
        if (v >= 512ll) c.min_blocks = (int64_t) v;
    }
    if (const char* lr = std::getenv("STRATA_SHELF_QSA_COARSE_LAMBDA_ROPE"); lr != nullptr && lr[0] != '\0') {
        const float v = std::strtof(lr, nullptr);
        if (std::isfinite(v) && v >= 0.0f && v <= 1.0f) c.lambda_rope = v;
    }
    if (const char* ln = std::getenv("STRATA_SHELF_QSA_COARSE_LAMBDA_NOPE"); ln != nullptr && ln[0] != '\0') {
        const float v = std::strtof(ln, nullptr);
        if (std::isfinite(v) && v >= 0.0f && v <= 1.0f) c.lambda_nope = v;
    }
    return c;
}

inline bool qsa_two_stage_hip_active(QsaTwoStageHipConfig* out_cfg = nullptr) noexcept {
    const QsaTwoStageHipConfig cfg = qsa_two_stage_hip_config();
    if (out_cfg != nullptr) *out_cfg = cfg;
    if (!cfg.enabled || !qsa_hier_hip_device_ok()) return false;
    // Unless explicitly forced (=1), yield to explicit opt-in Lane 3/6/INT8 scorers.
    if (!cfg.explicit_on) {
        if (env_is_1("STRATA_SHELF_QSA_HIER")) return false;
        if (env_is_1("STRATA_QSA_STREAM_SELECT")) return false;
#if defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP)
        if (qsa_idx8_hip_config().enabled) return false;
#endif
    }
    return true;
}

struct TwoStageLayout {
    uint64_t k_min = 0;          // [n_super * IDX_DIM] float
    uint64_t k_max = 0;          // [n_super * IDX_DIM] float
    uint64_t coarse_scores = 0;  // [nq_cap * n_super] float
    uint64_t coarse_sel = 0;     // [nq_cap * kTwoStageSelStride] int32_t
    uint64_t coarse_cnt = 0;     // [nq_cap] int32_t
    uint64_t total = 0;
};

inline TwoStageLayout two_stage_layout(int64_t nq_cap, int64_t max_blocks) {
    auto up = [](uint64_t v) { return (v + 255u) & ~uint64_t(255u); };
    const uint64_t n_super = (uint64_t) ((max_blocks + HIER_G - 1) / HIER_G);
    TwoStageLayout l;
    uint64_t o = 0;
    l.k_min         = o; o += up(n_super * (uint64_t) IDX_DIM * sizeof(float));
    l.k_max         = o; o += up(n_super * (uint64_t) IDX_DIM * sizeof(float));
    l.coarse_scores = o; o += up((uint64_t) nq_cap * n_super * sizeof(float));
    l.coarse_sel    = o; o += up((uint64_t) nq_cap * (uint64_t) kTwoStageSelStride * sizeof(int32_t));
    l.coarse_cnt    = o; o += up((uint64_t) nq_cap * sizeof(int32_t));
    l.total         = o;
    return l;
}

// Stage 1A: Coarse superblock scoring across HIER_Q=8 queries per CTA (Wave32).
// Computes Shelf's lambda-weighted box bound:
//   q_hi * k_max + q_lo * k_min == q * mid + |q| * (0.5 * lambda * (k_max - k_min))
// where lanes 0..15 own RoPE dims 0..63 (lambda_rope) and lanes 16..31 own NoPE dims 64..127 (lambda_nope).
// Non-finite k_min/k_max/q values produce +INF so the superblock is never pruned.
__global__ void __launch_bounds__(HIER_T, 2) two_stage_coarse_score_kernel(
    const float* __restrict__ k_min,
    const float* __restrict__ k_max,
    const float* __restrict__ q_idx,
    const int32_t* __restrict__ steps,
    int64_t nq, int64_t n_super, int64_t n_super_stride,
    float lambda_rope, float lambda_nope,
    float* __restrict__ coarse_scores) {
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
    const float half_lam = 0.5f * ((lane < 16) ? lambda_rope : lambda_nope);
    const float4 mid = make_float4(0.5f * (mx.x + mn.x), 0.5f * (mx.y + mn.y),
                                   0.5f * (mx.z + mn.z), 0.5f * (mx.w + mn.w));
    const float4 rad = make_float4(half_lam * (mx.x - mn.x), half_lam * (mx.y - mn.y),
                                   half_lam * (mx.z - mn.z), half_lam * (mx.w - mn.w));
    const int64_t sb_first = s * HIER_G;

    for (int ql = 0; ql < nq_loc; ++ql) {
        if (sb_first >= s_nbid[ql]) continue;
        const float* q = qs + ql * IDX_HEADS * IDX_DIM + lane * 4;
        float score = 0.0f;
        bool bad = false;
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h) {
            const float4 q4 = *reinterpret_cast<const float4*>(q + h * IDX_DIM);
            float d = __fmaf_rn(q4.x, mid.x, fabsf(q4.x) * rad.x) +
                      __fmaf_rn(q4.y, mid.y, fabsf(q4.y) * rad.y) +
                      __fmaf_rn(q4.z, mid.z, fabsf(q4.z) * rad.z) +
                      __fmaf_rn(q4.w, mid.w, fabsf(q4.w) * rad.w);
            d = qsa_warp_sum_f32(d);
            if (!isfinite(d)) bad = true;
            score += (d > 0.0f) ? d : 0.0f;
        }
        if (lane == 0) {
            coarse_scores[(q0 + ql) * n_super_stride + s] = bad ? hier_pos_inf() : score;
        }
    }
}

// Stage 1B: Per-query top-M coarse superblock selection + coalesced -1.0f fill of pruned score rows.
// Grid: (nq), Block: HIER_T=256 (8 Wave32 warps). Total LDS: ~1.1 KiB.
__global__ void __launch_bounds__(HIER_T, 4) two_stage_coarse_topk_kernel(
    const float* __restrict__ coarse_scores,
    const int32_t* __restrict__ steps,
    int64_t max_blocks, int64_t n_super_stride, int top_m,
    float* __restrict__ scores,
    int32_t* __restrict__ coarse_sel,
    int32_t* __restrict__ coarse_cnt) {
    __shared__ __align__(16) int s_hist[256];
    __shared__ int s_w[HIER_W], s_digit, s_above, s_sel_n;

    const int t = threadIdx.x;
    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = __ldg(st + kStepNKv);
    const int64_t n_bid = __ldg(st + kStepNBid);
    const int64_t width = __ldg(st + kStepWidth);
    if (n_kv <= width || n_bid <= 0) {
        if (t == 0) coarse_cnt[qi] = 0;
        return;
    }

    const int complete_coarse = (int) (n_bid / HIER_G);
    const bool has_partial = (n_bid % HIER_G) != 0;
    const int q_super = complete_coarse + (has_partial ? 1 : 0);
    const int K = (int) ((width + R - 1) / R);
    const int min_m = (K + HIER_G - 1) / HIER_G;
    int eff_top_m = (top_m > min_m) ? top_m : min_m;
    if (eff_top_m > kTwoStageMaxTopM) eff_top_m = kTwoStageMaxTopM;

    int32_t* sel_row = coarse_sel + qi * kTwoStageSelStride;
    if (complete_coarse <= eff_top_m) {
        for (int s = t; s < q_super; s += HIER_T) sel_row[s] = s;
        if (t == 0) coarse_cnt[qi] = q_super;
        return;
    }

    // Pruned blocks must hold -1.0f (< 0.0f ReLU floor) for downstream qsa_block_topk.
    float* sc_row = scores + qi * max_blocks;
    if ((reinterpret_cast<uintptr_t>(sc_row) & 15u) == 0u) {
        const int64_t n4 = n_bid >> 2;
        const float4 neg1 = make_float4(-1.0f, -1.0f, -1.0f, -1.0f);
        float4* sc4 = reinterpret_cast<float4*>(sc_row);
        for (int64_t i = t; i < n4; i += HIER_T) sc4[i] = neg1;
        for (int64_t b = (n4 << 2) + t; b < n_bid; b += HIER_T) sc_row[b] = -1.0f;
    } else {
        for (int64_t b = t; b < n_bid; b += HIER_T) sc_row[b] = -1.0f;
    }

    const float* c_row = coarse_scores + qi * n_super_stride;
    if (t == 0) s_sel_n = 0;

    // 4-pass 8-bit parallel descending radix select for the eff_top_m-th largest coarse score.
    const uint32_t thr = hier_radix_kth(c_row, complete_coarse, eff_top_m, s_hist, s_w, &s_digit, &s_above);

    for (int s = t; s < complete_coarse; s += HIER_T) {
        if (order_key(c_row[s]) > thr) {
            const int p = atomicAdd(&s_sel_n, 1);
            if (p < eff_top_m) sel_row[p] = s;
        }
    }
    STRATA_HIP_LDS_BARRIER();
    for (int s = t; s < complete_coarse; s += HIER_T) {
        if (order_key(c_row[s]) == thr) {
            const int p = atomicAdd(&s_sel_n, 1);
            if (p < eff_top_m) sel_row[p] = s;
        }
    }
    STRATA_HIP_LDS_BARRIER();

    if (t == 0) {
        int cnt = (s_sel_n < eff_top_m) ? s_sel_n : eff_top_m;
        if (has_partial) sel_row[cnt++] = complete_coarse;
        coarse_cnt[qi] = cnt;
    }
}

// Stage 2: Exact FP32 fine-block scoring for selected top-M (+ partial) superblocks only.
// Grid: (4, nq), Block: HIER_T=256 (8 Wave32 warps). Total LDS: 2 KiB.
__global__ void __launch_bounds__(HIER_T, 4) two_stage_fine_score_kernel(
    const float* __restrict__ pooled,
    const float* __restrict__ q_idx,
    const int32_t* __restrict__ steps,
    int64_t max_blocks,
    const int32_t* __restrict__ coarse_sel,
    const int32_t* __restrict__ coarse_cnt,
    float* __restrict__ scores) {
    const int64_t qi = blockIdx.y;
    const int32_t c_cnt = __ldg(coarse_cnt + qi);
    if (c_cnt <= 0) return;

    __shared__ __align__(16) float s_q[IDX_HEADS * IDX_DIM];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    for (int i = t; i < IDX_HEADS * IDX_DIM; i += HIER_T) {
        s_q[i] = q_idx[qi * IDX_HEADS * IDX_DIM + i];
    }
    STRATA_HIP_LDS_BARRIER();

    const int64_t n_bid = __ldg(steps + qi * kStepCount + kStepNBid);
    const int32_t* sel_row = coarse_sel + qi * kTwoStageSelStride;
    float* sc_row = scores + qi * max_blocks;
    const int64_t total_blocks = (int64_t) c_cnt * HIER_G;
    const int64_t stride = (int64_t) gridDim.x * HIER_W;

    for (int64_t idx = (int64_t) blockIdx.x * HIER_W + warp; idx < total_blocks; idx += stride) {
        const int32_t sb = sel_row[idx >> 4];
        const int64_t b = ((int64_t) sb << 4) + (idx & 15);
        if (b >= n_bid) continue;
        const float score = hier_exact_block_score(pooled, s_q, b, lane);
        if (lane == 0) sc_row[b] = score;
    }
}

static bool qsa_two_stage_keys_hip(const float* pooled, int64_t n_blocks, int64_t nq_cap, int64_t max_blocks,
                                   void* scratch, uint64_t scratch_bytes, void* stream) {
    if (n_blocks > max_blocks || nq_cap <= 0 || nq_cap > 4096) return false;
    const TwoStageLayout L = two_stage_layout(nq_cap, max_blocks);
    if (scratch == nullptr || scratch_bytes < L.total || (reinterpret_cast<uintptr_t>(scratch) & 15u) != 0)
        return false;
    if (n_blocks <= 0) return true;
    uint8_t* base = static_cast<uint8_t*>(scratch);
    float* k_min = reinterpret_cast<float*>(base + L.k_min);
    float* k_max = reinterpret_cast<float*>(base + L.k_max);
    const int64_t n_super = (n_blocks + HIER_G - 1) / HIER_G;
    hier_build_minmax_kernel<<<(unsigned) ((n_super + HIER_W - 1) / HIER_W), HIER_T, 0, (cudaStream_t) stream>>>(
        pooled, n_blocks, k_min, k_max);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa shelf-two-stage keys: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

static bool qsa_block_scores_two_stage_hip(const float* pooled, const float* dead, const float* q_idx,
                                           const int32_t* steps, int64_t nq, int64_t nq_cap, int64_t max_blocks,
                                           const QsaShapes& s, float* scores, void* scratch, uint64_t scratch_bytes,
                                           void* stream, int64_t active_blocks, const QsaTwoStageHipConfig& cfg) {
    if (nq <= 0) return true;
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R || nq > nq_cap || nq_cap > 4096)
        return false;
    const TwoStageLayout L = two_stage_layout(nq_cap, max_blocks);
    if (scratch == nullptr || scratch_bytes < L.total || (reinterpret_cast<uintptr_t>(scratch) & 15u) != 0)
        return false;

    const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
    if (reach < cfg.min_blocks) return false;

    uint8_t* base = static_cast<uint8_t*>(scratch);
    const float* k_min = reinterpret_cast<const float*>(base + L.k_min);
    const float* k_max = reinterpret_cast<const float*>(base + L.k_max);
    float* coarse_scores = reinterpret_cast<float*>(base + L.coarse_scores);
    int32_t* coarse_sel = reinterpret_cast<int32_t*>(base + L.coarse_sel);
    int32_t* coarse_cnt = reinterpret_cast<int32_t*>(base + L.coarse_cnt);

    const cudaStream_t st = (cudaStream_t) stream;
    const int64_t n_super_stride = (max_blocks + HIER_G - 1) / HIER_G;
    const int64_t n_super = (reach + HIER_G - 1) / HIER_G;

    static std::atomic<bool> said{false};
    if (!said.exchange(true)) {
        std::fprintf(stderr,
                     "qsa select: gfx1101 shelf-two-stage coarse-to-fine on "
                     "(STRATA_SHELF_QSA_TWO_STAGE, G=%d, topM=%d, lambda_rope=%.2f, lambda_nope=%.2f, "
                     "min=%lld blocks; =0 disables)\n",
                     HIER_G, cfg.coarse_top_m, cfg.lambda_rope, cfg.lambda_nope, (long long) cfg.min_blocks);
    }

    const dim3 cgrid((unsigned) ((n_super + HIER_W - 1) / HIER_W), (unsigned) ((nq + HIER_Q - 1) / HIER_Q));
    two_stage_coarse_score_kernel<<<cgrid, HIER_T, 0, st>>>(
        k_min, k_max, q_idx, steps, nq, n_super, n_super_stride, cfg.lambda_rope, cfg.lambda_nope, coarse_scores);
    two_stage_coarse_topk_kernel<<<(unsigned) nq, HIER_T, 0, st>>>(
        coarse_scores, steps, max_blocks, n_super_stride, cfg.coarse_top_m, scores, coarse_sel, coarse_cnt);
    two_stage_fine_score_kernel<<<dim3(4u, (unsigned) nq), HIER_T, 0, st>>>(
        pooled, q_idx, steps, max_blocks, coarse_sel, coarse_cnt, scores);
    block_scores_tail_kernel<<<(unsigned) nq, 32, 0, st>>>(dead, q_idx, steps, max_blocks, scores);

    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa shelf-two-stage scores: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

}  // namespace
#endif  // defined(__HIPCC__)
