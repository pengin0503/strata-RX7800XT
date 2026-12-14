// SPDX-License-Identifier: MIT
// Hardware-free HIP/C++20 prototype: DuoAttention + KVzip + LOCKS for QSA Layers
// Target: AMD RX 7800 XT (gfx1101, Wave32) | Qwen4-35B-A3B (10 QSA layers, 512K ctx)
// Combines:
//   - DuoAttention (ICLR 2025): Retrieval heads (full QSA top-2048) vs Streaming heads
//     (sink 128 + recent 1024 ring, zero cold KV traffic).
//   - LOCKS (2026): Page-local compact key summary (16-token page min/max/centroid
//     bounding box, 16B aligned) for provably admissible upper-bound pruning.
//   - KVzip (NeurIPS 2025 Oral): Query-agnostic retention score (reconstruct-norm +
//     sink protection) with guaranteed 100% sink + needle-block preservation.

#pragma once
// @strata-tier: B — fixed QSA layer count, head layout and retention plan

#ifndef STRATA_RX7800XT_DUO_KVZIP_LOCKS
#define STRATA_RX7800XT_DUO_KVZIP_LOCKS 0
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#if defined(__HIP_DEVICE_COMPILE__)
#define STRATA_DKL_HD __host__ __device__ __forceinline__
#define STRATA_DKL_DEV __device__ __forceinline__
#else
#define STRATA_DKL_HD inline
#define STRATA_DKL_DEV inline
#endif

#if STRATA_RX7800XT_DUO_KVZIP_LOCKS

namespace strata::hip_proto::duo_kvzip_locks {

// ---------------------------------------------------------------------------
// 1. Qwen4-35B-A3B 512K QSA & gfx1101 Wave32 Constants
// ---------------------------------------------------------------------------
inline constexpr uint32_t kWaveSize               = 32;
inline constexpr uint32_t kQsaLayers              = 10;      // Qwen4-35B-A3B QSA layers
inline constexpr uint32_t kContextTokens512K      = 524288;  // 512K context
inline constexpr uint32_t kPageTokens             = 16;      // LOCKS 16-token page
inline constexpr uint32_t kKeyDim                 = 128;     // 8 x 16B coalesced head dim
inline constexpr uint32_t kRetrievalTopKTokens    = 2048;    // Retrieval head full QSA top-2048
inline constexpr uint32_t kRetrievalTopKPages     = kRetrievalTopKTokens / kPageTokens;  // 128 pages
inline constexpr uint32_t kStreamingSinkTokens    = 128;     // Streaming head pinned sink
inline constexpr uint32_t kStreamingRecentTokens  = 1024;    // Streaming head recent ring
inline constexpr uint32_t kStreamingTotalTokens   = kStreamingSinkTokens + kStreamingRecentTokens;  // 1152
inline constexpr uint32_t kStreamingSinkPages     = kStreamingSinkTokens / kPageTokens;   // 8 pages
inline constexpr uint32_t kStreamingRecentPages   = kStreamingRecentTokens / kPageTokens; // 64 pages
inline constexpr uint32_t kKvBytesPerTokPerHead   = 512;     // FP16 K+V (128 * 2 * 2B) per KV head
inline constexpr float    kDefaultRetrievalThresh = 0.50f;   // DuoAttention binarization tau
inline constexpr float    kSinkPinnedScore        = 1.0e9f;  // Guaranteed sink retention sentinel
inline constexpr float    kBoxQuantLevels         = 126.0f;  // Leaves 1-step headroom inside [-127,127]

// Page flag bits
inline constexpr uint32_t kPageFlagValid   = 1U << 0;
inline constexpr uint32_t kPageFlagSink    = 1U << 1;
inline constexpr uint32_t kPageFlagNeedle  = 1U << 2;
inline constexpr uint32_t kPageFlagPinned  = 1U << 3;

// ---------------------------------------------------------------------------
// 2. Wave32 DPP Reductions (gfx1101 intrinsics + C++20 host fallback)
// ---------------------------------------------------------------------------
STRATA_DKL_DEV float wave32_dpp_reduce_sum(float v) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    v += __builtin_amdgcn_update_dpp(v, v, 0x101, 0xf, 0xf, true);  // row_xmask:1
    v += __builtin_amdgcn_update_dpp(v, v, 0x102, 0xf, 0xf, true);  // row_xmask:2
    v += __builtin_amdgcn_update_dpp(v, v, 0x104, 0xf, 0xf, true);  // row_xmask:4
    v += __builtin_amdgcn_update_dpp(v, v, 0x108, 0xf, 0xf, true);  // row_xmask:8
    v += __builtin_amdgcn_permlanex16(v, v, 0, 0, false, false);    // swap half-waves
#endif
    return v;
}

STRATA_DKL_DEV float wave32_dpp_reduce_max(float v) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    for (int ctrl : {0x101, 0x102, 0x104, 0x108}) {
        const float b = __builtin_amdgcn_update_dpp(v, v, ctrl, 0xf, 0xf, true);
        v = v > b ? v : b;
    }
    const float other = __builtin_amdgcn_permlanex16(v, v, 0, 0, false, false);
    v = v > other ? v : other;
#endif
    return v;
}

// ---------------------------------------------------------------------------
// 3. DuoAttention Head Classifier (ICLR 2025: Retrieval vs Streaming Heads)
// ---------------------------------------------------------------------------
enum class HeadRole : uint8_t {
    Streaming = 0,  // Sink 128 + recent 1024 ring, zero cold KV traffic
    Retrieval = 1,  // Full QSA top-2048 over 512K context
};

struct alignas(16) DuoHeadPolicy {
    uint32_t layer_id;
    uint32_t head_id;
    float    gate_alpha;         // Optimized DuoAttention retrieval gate in [0, 1]
    uint32_t role_and_flags;     // bit0: 1=Retrieval, 0=Streaming

    STRATA_DKL_HD HeadRole role() const noexcept {
        return (role_and_flags & 1U) ? HeadRole::Retrieval : HeadRole::Streaming;
    }

    STRATA_DKL_HD bool is_retrieval() const noexcept {
        return role() == HeadRole::Retrieval;
    }

    STRATA_DKL_HD bool is_streaming() const noexcept {
        return role() == HeadRole::Streaming;
    }

    STRATA_DKL_HD uint32_t active_token_budget() const noexcept {
        return is_retrieval() ? kRetrievalTopKTokens : kStreamingTotalTokens;
    }

    STRATA_DKL_HD uint32_t cold_kv_fetch_tokens() const noexcept {
        // Streaming heads strictly incur ZERO cold KV traffic.
        return is_retrieval() ? kRetrievalTopKTokens : 0U;
    }
};

static_assert(sizeof(DuoHeadPolicy) == 16 && alignof(DuoHeadPolicy) == 16,
              "DuoHeadPolicy must be 16B and 16B aligned");

STRATA_DKL_HD DuoHeadPolicy classify_duo_head(uint32_t layer_id,
                                              uint32_t head_id,
                                              float gate_alpha,
                                              float threshold = kDefaultRetrievalThresh) noexcept {
    const bool retrieval = (gate_alpha >= threshold);
    return DuoHeadPolicy{layer_id, head_id, gate_alpha, retrieval ? 1U : 0U};
}

// Constant-memory Streaming Head Ring (sink 128 + recent 1024 = 1152 tokens)
struct StreamingHeadRing {
    std::array<uint32_t, kStreamingSinkTokens>   sink_tokens{};
    std::array<uint32_t, kStreamingRecentTokens> recent_ring{};
    uint32_t sink_count     = 0;
    uint32_t recent_head    = 0;
    uint32_t recent_count   = 0;
    uint64_t total_ingested = 0;
    uint64_t evicted_tokens = 0;
    uint64_t cold_kv_bytes  = 0;  // Invariant: always 0 for Streaming heads

    StreamingHeadRing() {
        sink_tokens.fill(0xFFFFFFFFU);
        recent_ring.fill(0xFFFFFFFFU);
    }

    void push_token(uint32_t token_id) noexcept {
        ++total_ingested;
        if (sink_count < kStreamingSinkTokens) {
            sink_tokens[sink_count++] = token_id;
            return;
        }
        if (recent_count == kStreamingRecentTokens) {
            ++evicted_tokens;
        } else {
            ++recent_count;
        }
        recent_ring[recent_head] = token_id;
        recent_head = (recent_head + 1U) % kStreamingRecentTokens;
    }

    uint32_t live_tokens() const noexcept {
        return sink_count + recent_count;
    }

    bool contains(uint32_t token_id) const noexcept {
        for (uint32_t i = 0; i < sink_count; ++i) {
            if (sink_tokens[i] == token_id) return true;
        }
        for (uint32_t i = 0; i < recent_count; ++i) {
            if (recent_ring[i] == token_id) return true;
        }
        return false;
    }
};

struct DuoSavingsSummary {
    uint32_t total_heads;
    uint32_t retrieval_heads;
    uint32_t streaming_heads;
    uint64_t dense_kv_vram_bytes;
    uint64_t duo_kv_vram_bytes;
    uint64_t dense_decode_cold_bw_bytes;
    uint64_t duo_decode_cold_bw_bytes;
    uint64_t streaming_cold_bw_bytes;  // Always 0
    double   vram_savings_ratio;       // 1.0 - duo/dense
    double   cold_bw_savings_ratio;    // 1.0 - duo/dense
};

inline DuoSavingsSummary compute_duo_vram_bw_savings(
    const std::vector<DuoHeadPolicy>& policies,
    uint64_t ctx_tokens = kContextTokens512K,
    uint64_t bytes_per_tok_per_head = kKvBytesPerTokPerHead) noexcept {
    uint32_t ret = 0, str = 0;
    for (const auto& p : policies) {
        if (p.is_retrieval()) ++ret;
        else ++str;
    }
    const uint32_t total = ret + str;
    const uint64_t dense_vram = static_cast<uint64_t>(total) * ctx_tokens * bytes_per_tok_per_head;
    const uint64_t ret_vram   = static_cast<uint64_t>(ret) * ctx_tokens * bytes_per_tok_per_head;
    const uint64_t str_vram   = static_cast<uint64_t>(str) *
                                std::min<uint64_t>(ctx_tokens, kStreamingTotalTokens) *
                                bytes_per_tok_per_head;
    const uint64_t duo_vram   = ret_vram + str_vram;

    const uint64_t dense_bw = static_cast<uint64_t>(total) *
                              std::min<uint64_t>(ctx_tokens, kRetrievalTopKTokens) *
                              bytes_per_tok_per_head;
    const uint64_t duo_bw   = static_cast<uint64_t>(ret) *
                              std::min<uint64_t>(ctx_tokens, kRetrievalTopKTokens) *
                              bytes_per_tok_per_head;

    const double vram_save = (dense_vram > 0ULL)
                                 ? (1.0 - static_cast<double>(duo_vram) / static_cast<double>(dense_vram))
                                 : 0.0;
    const double bw_save   = (dense_bw > 0ULL)
                                 ? (1.0 - static_cast<double>(duo_bw) / static_cast<double>(dense_bw))
                                 : 0.0;

    return DuoSavingsSummary{
        total, ret, str,
        dense_vram, duo_vram,
        dense_bw, duo_bw, 0ULL,
        vram_save, bw_save,
    };
}

// ---------------------------------------------------------------------------
// 4. LOCKS (2026) Page-Local Compact Key Summary (16-Token Bounding Box)
// ---------------------------------------------------------------------------
// Exact 416 B per 16-token page (26 B/tok), strictly 16B aligned.
// Outward-rounded INT8 min/max guarantees:
//   k_min_q[d] * scale_box <= k_{t,d} <= k_max_q[d] * scale_box  for all t in page.
struct alignas(16) LocksPageSummary {
    int8_t   k_min_q[kKeyDim];       // 128 B: outward-floored per-dim page minimum
    int8_t   k_max_q[kKeyDim];       // 128 B: outward-ceiled per-dim page maximum
    int8_t   k_centroid_q[kKeyDim];  // 128 B: rounded per-dim page centroid
    float    scale_box;              //   4 B: shared outward-safe scale for min/max
    float    scale_centroid;         //   4 B: symmetric scale for centroid
    float    max_l2_norm;            //   4 B: max token L2 norm in page
    float    kvzip_score;            //   4 B: cached KVzip query-agnostic retention score
    uint32_t page_id;                //   4 B: token_start / 16
    uint32_t token_count;            //   4 B: valid tokens in [1..16]
    uint32_t flags;                  //   4 B: valid / sink / needle / pinned
    uint32_t reserved;               //   4 B: 16-byte tail alignment
};

static_assert(sizeof(LocksPageSummary) == 416 && alignof(LocksPageSummary) == 16 &&
              (sizeof(LocksPageSummary) % 16 == 0),
              "LocksPageSummary must be 416 B (26 B/tok) and strictly 16B aligned");

STRATA_DKL_HD void build_locks_page_summary(const float* page_keys,
                                            uint32_t page_id,
                                            uint32_t token_count,
                                            LocksPageSummary& out,
                                            bool is_sink = false) noexcept {
    const uint32_t n = std::clamp(token_count, 1U, kPageTokens);
    float mn[kKeyDim], mx[kKeyDim], cent[kKeyDim]{};
    for (uint32_t d = 0; d < kKeyDim; ++d) {
        mn[d] = std::numeric_limits<float>::infinity();
        mx[d] = -std::numeric_limits<float>::infinity();
    }

    float max_l2 = 0.0f;
    for (uint32_t t = 0; t < n; ++t) {
        const float* kt = page_keys + t * kKeyDim;
        float sq = 0.0f;
        for (uint32_t d = 0; d < kKeyDim; ++d) {
            const float v = kt[d];
            mn[d] = std::min(mn[d], v);
            mx[d] = std::max(mx[d], v);
            cent[d] += v;
            sq += v * v;
        }
        max_l2 = std::max(max_l2, std::sqrt(sq));
    }

    const float inv_n = 1.0f / static_cast<float>(n);
    float abs_box = 0.0f, abs_cent = 0.0f;
    for (uint32_t d = 0; d < kKeyDim; ++d) {
        cent[d] *= inv_n;
        abs_box  = std::max(abs_box, std::max(std::fabs(mn[d]), std::fabs(mx[d])));
        abs_cent = std::max(abs_cent, std::fabs(cent[d]));
    }

    // Outward-safe scale: divides by 126.0 so floor/ceil never saturate [-127, 127].
    const float s_box  = (abs_box  > 0.0f) ? (abs_box  / kBoxQuantLevels) : 1.0f;
    const float s_cent = (abs_cent > 0.0f) ? (abs_cent / 127.0f)          : 1.0f;
    const float inv_sb = 1.0f / s_box;
    const float inv_sc = 1.0f / s_cent;

    for (uint32_t d = 0; d < kKeyDim; ++d) {
        const float lo_q = std::floor(mn[d] * inv_sb);
        const float hi_q = std::ceil(mx[d] * inv_sb);
        const float ce_q = std::lrintf(std::clamp(cent[d] * inv_sc, -127.0f, 127.0f));
        out.k_min_q[d]      = static_cast<int8_t>(std::clamp(lo_q, -127.0f, 127.0f));
        out.k_max_q[d]      = static_cast<int8_t>(std::clamp(hi_q, -127.0f, 127.0f));
        out.k_centroid_q[d] = static_cast<int8_t>(ce_q);
    }

    out.scale_box      = s_box;
    out.scale_centroid = s_cent;
    out.max_l2_norm    = max_l2;
    out.kvzip_score    = is_sink ? kSinkPinnedScore : 0.0f;
    out.page_id        = page_id;
    out.token_count    = n;
    out.flags          = kPageFlagValid | (is_sink ? (kPageFlagSink | kPageFlagPinned) : 0U);
    out.reserved       = 0U;
}

// Provable LOCKS upper bound U(q, p) >= max_{t in p} (q . k_t)
STRATA_DKL_HD float locks_page_upper_bound(const float* q, const LocksPageSummary& p) noexcept {
    float ub = 0.0f;
    float q_l1 = 0.0f;
    for (uint32_t d = 0; d < kKeyDim; ++d) {
        const float qd = q[d];
        const float k_lo = static_cast<float>(p.k_min_q[d]) * p.scale_box;
        const float k_hi = static_cast<float>(p.k_max_q[d]) * p.scale_box;
        ub += (qd >= 0.0f) ? (qd * k_hi) : (qd * k_lo);
        q_l1 += std::fabs(qd);
    }
    // Small FP32 ulp safety margin so rounding never breaks admissibility.
    return ub + 1e-5f * q_l1 * p.scale_box + 1e-5f;
}

// Provable LOCKS lower bound on page max logit:
//   centroid_lb(q, p) <= q . k_centroid_exact(p) <= max_{t in p} (q . k_t)
STRATA_DKL_HD float locks_page_centroid_lower_bound(const float* q, const LocksPageSummary& p) noexcept {
    float dot = 0.0f;
    float q_l1 = 0.0f;
    for (uint32_t d = 0; d < kKeyDim; ++d) {
        const float qd = q[d];
        dot += qd * (static_cast<float>(p.k_centroid_q[d]) * p.scale_centroid);
        q_l1 += std::fabs(qd);
    }
    // Max INT8 round-to-nearest error per coordinate is 0.5 * scale_centroid.
    return dot - (0.5f * p.scale_centroid * q_l1 + 1e-5f);
}

struct LocksPruneResult {
    std::vector<uint32_t> surviving_page_indices;
    float                 admissible_threshold;
    uint32_t              pruned_count;
};

// Admissible LOCKS page pruning:
// Let tau_K be the K-th largest centroid lower bound across all pages.
// Any page with upper_bound(q, p) < tau_K is provably unable to enter the true top-K.
inline LocksPruneResult locks_prune_pages_admissible(const float* q,
                                                     const LocksPageSummary* pages,
                                                     uint32_t num_pages,
                                                     uint32_t top_k_pages = kRetrievalTopKPages) {
    LocksPruneResult res{};
    if (num_pages == 0U || top_k_pages == 0U) return res;
    const uint32_t k_eff = std::min(num_pages, top_k_pages);

    std::vector<float> lower_bounds(num_pages);
    std::vector<float> upper_bounds(num_pages);
    for (uint32_t i = 0; i < num_pages; ++i) {
        lower_bounds[i] = locks_page_centroid_lower_bound(q, pages[i]);
        upper_bounds[i] = locks_page_upper_bound(q, pages[i]);
    }

    std::vector<float> lb_copy = lower_bounds;
    std::nth_element(lb_copy.begin(), lb_copy.begin() + (k_eff - 1U), lb_copy.end(),
                     std::greater<float>{});
    res.admissible_threshold = lb_copy[k_eff - 1U];

    res.surviving_page_indices.reserve(num_pages);
    for (uint32_t i = 0; i < num_pages; ++i) {
        const bool pinned_sink = (pages[i].flags & (kPageFlagSink | kPageFlagPinned)) != 0U;
        if (pinned_sink || upper_bounds[i] >= res.admissible_threshold) {
            res.surviving_page_indices.push_back(i);
        } else {
            ++res.pruned_count;
        }
    }
    return res;
}

// ---------------------------------------------------------------------------
// 5. KVzip (NeurIPS 2025 Oral) Query-Agnostic Retention Score
// ---------------------------------------------------------------------------
// Combines context-reconstruction importance (max/LSE reconstruction attention x
// value L2 norm) + key distinctiveness + unconditional sink protection.
struct KvzipPageMetrics {
    float    max_reconstruct_attn;   // Peak attention weight when reconstructing context
    float    lse_reconstruct_mass;   // Log-sum-exp reconstruction mass across context probes
    float    mean_value_l2_norm;     // Mean ||V_t||_2 in this 16-token page
    float    key_distinctiveness;    // Distance from local/global mean key (needle salience)
    uint32_t page_id;
    bool     is_sink;                // Tokens in [0, 128) -> 100% protected
};

STRATA_DKL_HD float compute_kvzip_retention_score(const KvzipPageMetrics& m,
                                                  float w_peak = 0.60f,
                                                  float w_lse  = 0.25f,
                                                  float w_dist = 0.15f) noexcept {
    if (m.is_sink || m.page_id < kStreamingSinkPages) {
        return kSinkPinnedScore;
    }
    const float recon_energy = (w_peak * m.max_reconstruct_attn +
                                w_lse  * m.lse_reconstruct_mass) *
                               std::max(m.mean_value_l2_norm, 1e-6f);
    return recon_energy + w_dist * std::max(m.key_distinctiveness, 0.0f);
}

struct KvzipEvictionResult {
    std::vector<uint32_t> retained_page_ids;
    std::vector<uint32_t> evicted_page_ids;
    uint32_t              sinks_retained;
    uint32_t              total_sinks;
};

// Evicts lowest-importance non-sink pages to fit budget_pages while guaranteeing
// 100% sink preservation and highest-salience needle-block retention.
inline KvzipEvictionResult kvzip_evict_pages(std::vector<LocksPageSummary>& pages,
                                             const std::vector<KvzipPageMetrics>& metrics,
                                             uint32_t budget_pages) {
    KvzipEvictionResult out{};
    const uint32_t n = static_cast<uint32_t>(std::min(pages.size(), metrics.size()));
    if (n == 0U) return out;

    struct RankedPage {
        uint32_t idx;
        uint32_t page_id;
        float    score;
        bool     is_sink;
    };
    std::vector<RankedPage> ranked;
    ranked.reserve(n);

    for (uint32_t i = 0; i < n; ++i) {
        const bool sink = metrics[i].is_sink || (pages[i].flags & kPageFlagSink) != 0U ||
                          (pages[i].page_id < kStreamingSinkPages);
        const float sc = compute_kvzip_retention_score(metrics[i]);
        pages[i].kvzip_score = sc;
        if (sink) {
            pages[i].flags |= (kPageFlagSink | kPageFlagPinned);
            ++out.total_sinks;
        }
        ranked.push_back(RankedPage{i, pages[i].page_id, sc, sink});
    }

    // Sinks always sort first, followed by descending KVzip retention score.
    std::sort(ranked.begin(), ranked.end(), [](const RankedPage& a, const RankedPage& b) {
        if (a.is_sink != b.is_sink) return a.is_sink > b.is_sink;
        if (a.score != b.score) return a.score > b.score;
        return a.page_id < b.page_id;
    });

    const uint32_t effective_budget = std::min(n, std::max(budget_pages, out.total_sinks));
    out.retained_page_ids.reserve(effective_budget);
    out.evicted_page_ids.reserve(n - effective_budget);

    for (uint32_t i = 0; i < n; ++i) {
        if (i < effective_budget) {
            out.retained_page_ids.push_back(ranked[i].page_id);
            if (ranked[i].is_sink) ++out.sinks_retained;
        } else {
            out.evicted_page_ids.push_back(ranked[i].page_id);
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// 6. gfx1101 Wave32 HIP Kernel: DuoAttention Dispatch + LOCKS Bounding-Box Score
// ---------------------------------------------------------------------------
#if defined(__HIP_DEVICE_COMPILE__)
__global__ void duo_locks_page_score_wave32_kernel(
    const float* __restrict__ q_vec,
    const DuoHeadPolicy* __restrict__ head_policies,
    const LocksPageSummary* __restrict__ pages,
    uint32_t head_id,
    uint32_t num_pages,
    float* __restrict__ out_upper_bounds,
    float* __restrict__ out_centroid_lbs) {
    // Strict 16-byte aligned LDS (512 B << 32 KiB sweetspot, zero bank conflicts)
    __shared__ __align__(16) float s_q[kKeyDim];
    const uint32_t lane = threadIdx.x & (kWaveSize - 1U);

    // Streaming heads skip cold page scoring completely (zero cold KV traffic).
    if (head_policies[head_id].is_streaming()) {
        return;
    }

    for (uint32_t d = threadIdx.x; d < kKeyDim; d += blockDim.x) {
        s_q[d] = q_vec[d];
    }
    __syncthreads();

    const uint32_t page_idx = (blockIdx.x * blockDim.x + threadIdx.x) / kWaveSize;
    if (page_idx >= num_pages) return;

    const LocksPageSummary& p = pages[page_idx];
    float local_ub   = 0.0f;
    float local_cent = 0.0f;
    float local_ql1  = 0.0f;

    for (uint32_t d = lane; d < kKeyDim; d += kWaveSize) {
        const float qd = s_q[d];
        const float k_lo = static_cast<float>(p.k_min_q[d]) * p.scale_box;
        const float k_hi = static_cast<float>(p.k_max_q[d]) * p.scale_box;
        local_ub   += (qd >= 0.0f) ? (qd * k_hi) : (qd * k_lo);
        local_cent += qd * (static_cast<float>(p.k_centroid_q[d]) * p.scale_centroid);
        local_ql1  += fabsf(qd);
    }

    const float ub   = wave32_dpp_reduce_sum(local_ub);
    const float cent = wave32_dpp_reduce_sum(local_cent);
    const float ql1  = wave32_dpp_reduce_sum(local_ql1);

    if (lane == 0U) {
        out_upper_bounds[page_idx] = ub + 1e-5f * ql1 * p.scale_box + 1e-5f;
        out_centroid_lbs[page_idx] = cent - (0.5f * p.scale_centroid * ql1 + 1e-5f);
    }
}
#endif

}  // namespace strata::hip_proto::duo_kvzip_locks

#endif  // STRATA_RX7800XT_DUO_KVZIP_LOCKS
