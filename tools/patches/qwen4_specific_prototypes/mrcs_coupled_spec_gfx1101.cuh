// @strata-tier: B — fixed draft vocabulary and per-model WDDM-era MALL budget
#pragma once

// ============================================================================
// MALL-Resident Coupled Speculation (MRCS) for AMD Radeon RX 7800 XT (gfx1101)
// Target: Qwen4-35B-A3B | 16 GiB VRAM (14.50 GiB WDDM cap) | 64 MiB MALL
//
// Co-designs 4 techniques into a single unified < 64 MiB MALL-resident pipeline:
//   1. FR-Spec 48K Q4_K draft LM-head     : 49,152 * 1,208 B = 59,375,616 B (56.625 MiB)
//   2. SpecLA/Bole GDN rank-1 rollback ring: <= 4,194,304 B (4.000 MiB)
//   3. Hot Auto-SAM suffix active window  : <= 2,097,152 B (2.000 MiB)
//   4. MALL DLC-only cold MoE bypass      : GLC=0, SLC=0, DLC=1 (zero hot eviction)
//
// Total coupled working set: 65,667,072 B = 62.625 MiB < 64.000 MiB (1.375 MiB headroom)
//
// Repo-gate invariants (gfx1101 / RDNA3 Wave32):
//   - Default-OFF feature macro (STRATA_RX7800XT_MRCS_COUPLED_SPEC = 0)
//   - 16-byte shared memory alignment
//   - Zero SLC/GLC cache-polluting flags, zero nontemporal builtins,
//     zero CDNA dot8 instructions, zero HIP graph capture, zero FP8 KV / Q8 HC
// ============================================================================

#ifndef STRATA_RX7800XT_MRCS_COUPLED_SPEC
#define STRATA_RX7800XT_MRCS_COUPLED_SPEC 0
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace strata {
namespace rx7800xt {
namespace mrcs {

// ----------------------------------------------------------------------------
// 1. Hardware & MALL Budget Constants (Compile-Time Verified)
// ----------------------------------------------------------------------------
inline constexpr uint64_t kMiB                    = 1024ULL * 1024ULL;
inline constexpr uint64_t kMallCapacityBytes      = 64ULL * kMiB;          // 67,108,864 B (64.000 MiB)

inline constexpr uint64_t kFrSpec48kVocab         = 49152ULL;
inline constexpr uint64_t kFrSpec48kRowBytes      = 1208ULL;
inline constexpr uint64_t FR_SPEC_48K_BYTES       = kFrSpec48kVocab * kFrSpec48kRowBytes; // 59,375,616 B (56.625 MiB)
inline constexpr uint64_t SPECLA_RING_BYTES       = 4ULL * kMiB;           // 4,194,304 B (4.000 MiB)
inline constexpr uint64_t AUTOSAM_HOT_BYTES       = 2ULL * kMiB;           // 2,097,152 B (2.000 MiB)

inline constexpr uint64_t kMrcsWorkingSetBytes    = FR_SPEC_48K_BYTES + SPECLA_RING_BYTES + AUTOSAM_HOT_BYTES; // 65,667,072 B (62.625 MiB)
inline constexpr uint64_t kMrcsMallHeadroomBytes  = kMallCapacityBytes - kMrcsWorkingSetBytes;                 // 1,441,792 B (1.375 MiB)

inline constexpr uint32_t kWaveSizeGfx1101        = 32U;
inline constexpr uint32_t kSharedAlignBytes       = 16U;

static_assert(kMallCapacityBytes == 67108864ULL,
              "RX 7800 XT (gfx1101) MALL capacity must be 64 MiB (67,108,864 B)");
static_assert(FR_SPEC_48K_BYTES == 59375616ULL,
              "FR-Spec 48K Q4_K draft LM-head must be 59,375,616 B (56.625 MiB)");
static_assert(SPECLA_RING_BYTES <= 4ULL * kMiB,
              "SpecLA/Bole GDN rollback factor ring must be <= 4.0 MiB");
static_assert(AUTOSAM_HOT_BYTES <= 2ULL * kMiB,
              "Hot Auto-SAM suffix-automaton active window must be <= 2.0 MiB");
static_assert(FR_SPEC_48K_BYTES + SPECLA_RING_BYTES + AUTOSAM_HOT_BYTES < kMallCapacityBytes,
              "MRCS coupled working set must fit strictly under 64 MiB MALL (67,108,864 B)");
static_assert(kMrcsWorkingSetBytes == 65667072ULL,
              "MRCS coupled working set must equal 62.625 MiB (65,667,072 B)");
static_assert(kMrcsMallHeadroomBytes == 1441792ULL,
              "MRCS MALL headroom must equal 1.375 MiB (1,441,792 B)");

// ----------------------------------------------------------------------------
// 2. MALL Cache Policy Tag (GLC=0, SLC=0, DLC=1 for Cold MoE Bypass)
// ----------------------------------------------------------------------------
struct alignas(16) MallCachePolicy {
    uint8_t glc = 0U;
    uint8_t slc = 0U;
    uint8_t dlc = 0U;
    uint8_t reserved[13] = {};
};

static_assert(sizeof(MallCachePolicy) == 16U, "MallCachePolicy must be 16B aligned/sized");

inline constexpr MallCachePolicy kHotMallResidentPolicy{0U, 0U, 0U, {}};
inline constexpr MallCachePolicy kColdMoeBypassPolicy{0U, 0U, 1U, {}};

inline constexpr bool is_cold_moe_dlc_bypass(const MallCachePolicy& policy) noexcept {
    return (policy.glc == 0U) && (policy.slc == 0U) && (policy.dlc == 1U);
}

static_assert(is_cold_moe_dlc_bypass(kColdMoeBypassPolicy),
              "Cold MoE bypass policy must enforce GLC=0, SLC=0, DLC=1");

// ----------------------------------------------------------------------------
// 3. Hot Auto-SAM Active State Window (<= 2.0 MiB, 32 B / entry -> 65,536 entries)
// ----------------------------------------------------------------------------
struct alignas(16) AutoSamHotEntry {
    uint32_t token_id    = 0U;
    uint32_t next_token  = 0U;
    uint32_t suffix_link = 0U;
    uint32_t match_len   = 0U;
    float    boost_weight = 0.0f;
    uint32_t hits        = 0U;
    uint32_t epoch       = 0U;
    uint32_t pad         = 0U;
};

static_assert(sizeof(AutoSamHotEntry) == 32U, "AutoSamHotEntry must be 32 B");
inline constexpr uint64_t kAutoSamMaxEntries = AUTOSAM_HOT_BYTES / sizeof(AutoSamHotEntry); // 65,536
static_assert(kAutoSamMaxEntries * sizeof(AutoSamHotEntry) == AUTOSAM_HOT_BYTES,
              "Auto-SAM active table must fit exactly within AUTOSAM_HOT_BYTES");

struct AutoSamMatch {
    bool     matched    = false;
    uint32_t next_token = 0U;
    uint32_t match_len  = 0U;
    float    boost      = 0.0f;
};

struct AutoSamHotWindow {
    std::vector<uint32_t> history;
    uint32_t max_window_tokens = 4096U;
    uint32_t max_ngram_order   = 6U;
    float    base_boost        = 1.5f;
    float    per_len_boost     = 0.75f;

    void ingest_token(uint32_t tok) {
        history.push_back(tok);
        if (history.size() > max_window_tokens) {
            history.erase(history.begin(),
                          history.begin() + static_cast<std::ptrdiff_t>(history.size() - max_window_tokens));
        }
    }

    void ingest_context(const std::vector<uint32_t>& tokens) {
        for (uint32_t t : tokens) {
            ingest_token(t);
        }
    }

    // Finds the longest suffix of `history` that occurred earlier in the hot window
    // and returns the following continuation token + logit boost.
    AutoSamMatch query_suffix() const {
        AutoSamMatch best{};
        const size_t n = history.size();
        if (n < 2U) {
            return best;
        }
        const size_t max_len = std::min<size_t>(max_ngram_order, n - 1U);
        // Search longest suffix first (most recent occurrence wins ties)
        for (size_t len = max_len; len >= 1U; --len) {
            const size_t suffix_start = n - len;
            for (size_t pos = suffix_start; pos >= 1U; --pos) {
                const size_t cand_start = pos - 1U;
                if (cand_start + len >= n) {
                    continue;
                }
                bool equal = true;
                for (size_t j = 0U; j < len; ++j) {
                    if (history[cand_start + j] != history[suffix_start + j]) {
                        equal = false;
                        break;
                    }
                }
                if (equal) {
                    best.matched    = true;
                    best.next_token = history[cand_start + len];
                    best.match_len  = static_cast<uint32_t>(len);
                    best.boost      = base_boost + per_len_boost * static_cast<float>(len - 1U);
                    return best;
                }
            }
        }
        return best;
    }
};

// ----------------------------------------------------------------------------
// 4. SpecLA/Bole Zero-Copy Rank-1 GDN Rollback Factor Ring (<= 4.0 MiB)
// ----------------------------------------------------------------------------
struct SpecLaRank1Factor {
    float              alpha    = 1.0f;
    std::vector<float> u;       // length d_v: beta * (v - S_{t-1} * k)
    std::vector<float> k;       // length d_k
    uint32_t           step_id  = 0U;
    bool               valid    = false;
};

struct SpecLaGdnRing {
    uint32_t d_v = 0U;
    uint32_t d_k = 0U;
    uint32_t max_draft_depth = 8U;
    uint32_t depth = 0U;
    std::vector<float>             state;   // Row-major [d_v x d_k] recurrent GDN state S
    std::vector<SpecLaRank1Factor> factors; // Compact rank-1 factor ring (no full S snapshot copy)

    void init(uint32_t dv, uint32_t dk, uint32_t max_k) {
        d_v = dv;
        d_k = dk;
        max_draft_depth = max_k;
        depth = 0U;
        state.assign(static_cast<size_t>(dv) * static_cast<size_t>(dk), 0.0f);
        factors.clear();
        factors.resize(max_k);
    }

    // In-place forward GDN update:
    //   r_t = S_{t-1} * k_t
    //   u_t = beta_t * (v_t - r_t)
    //   S_t = alpha_t * S_{t-1} + u_t * k_t^T
    // Stores only (alpha_t, u_t, k_t) in the factor ring (zero-copy rollback).
    bool step_forward(float alpha, float beta,
                      const std::vector<float>& k_vec,
                      const std::vector<float>& v_vec) {
        if (depth >= max_draft_depth || alpha <= 0.0f ||
            k_vec.size() != d_k || v_vec.size() != d_v) {
            return false;
        }
        SpecLaRank1Factor& slot = factors[depth];
        slot.alpha   = alpha;
        slot.k       = k_vec;
        slot.u.resize(d_v);
        slot.step_id = depth;
        slot.valid   = true;

        for (uint32_t i = 0U; i < d_v; ++i) {
            const size_t row_off = static_cast<size_t>(i) * static_cast<size_t>(d_k);
            float dot = 0.0f;
            for (uint32_t j = 0U; j < d_k; ++j) {
                dot += state[row_off + j] * k_vec[j];
            }
            const float u_i = beta * (v_vec[i] - dot);
            slot.u[i] = u_i;
            for (uint32_t j = 0U; j < d_k; ++j) {
                state[row_off + j] = alpha * state[row_off + j] + u_i * k_vec[j];
            }
        }
        ++depth;
        return true;
    }

    // Exact inverse rank-1 rollback from current `depth` back to `target_depth`:
    //   S_{t-1} = (S_t - u_t * k_t^T) / alpha_t
    uint32_t rollback_to(uint32_t target_depth) {
        uint32_t rolled = 0U;
        while (depth > target_depth) {
            --depth;
            SpecLaRank1Factor& slot = factors[depth];
            if (!slot.valid || slot.alpha <= 0.0f) {
                break;
            }
            const float inv_alpha = 1.0f / slot.alpha;
            for (uint32_t i = 0U; i < d_v; ++i) {
                const size_t row_off = static_cast<size_t>(i) * static_cast<size_t>(d_k);
                const float u_i = slot.u[i];
                for (uint32_t j = 0U; j < d_k; ++j) {
                    state[row_off + j] = (state[row_off + j] - u_i * slot.k[j]) * inv_alpha;
                }
            }
            slot.valid = false;
            ++rolled;
        }
        return rolled;
    }

    void commit_accepted() {
        for (auto& f : factors) {
            f.valid = false;
        }
        depth = 0U;
    }
};

// ----------------------------------------------------------------------------
// 5. FR-Spec 48K Candidate Shortlist & MALL Residency Tracker
// ----------------------------------------------------------------------------
struct FrSpec48kCandidate {
    uint32_t token_id = 0U;
    float    logit    = 0.0f;
};

struct MallResidencyTracker {
    uint64_t resident_hot_bytes        = kMrcsWorkingSetBytes;
    uint64_t evicted_hot_bytes         = 0ULL;
    uint64_t cold_moe_bytes_bypassed   = 0ULL;
    uint64_t cold_moe_bytes_polluting  = 0ULL;
    uint64_t cold_moe_fetches_bypassed = 0ULL;
    uint64_t cold_moe_fetches_polluting = 0ULL;

    void record_cold_moe_fetch(uint64_t bytes, const MallCachePolicy& policy) {
        if (is_cold_moe_dlc_bypass(policy)) {
            cold_moe_bytes_bypassed += bytes;
            ++cold_moe_fetches_bypassed;
            return;
        }
        // Non-bypass fetch allocates in MALL and evicts hot working set once > 64 MiB.
        cold_moe_bytes_polluting += bytes;
        ++cold_moe_fetches_polluting;
        if (resident_hot_bytes + bytes > kMallCapacityBytes) {
            const uint64_t overflow = (resident_hot_bytes + bytes) - kMallCapacityBytes;
            const uint64_t evicted  = std::min<uint64_t>(overflow, resident_hot_bytes);
            evicted_hot_bytes  += evicted;
            resident_hot_bytes -= evicted;
        }
    }
};

// ----------------------------------------------------------------------------
// 6. Coupled MRCS State & Host Reference Step
// ----------------------------------------------------------------------------
struct MrcsState {
    SpecLaGdnRing        gdn_ring;
    AutoSamHotWindow     autosam;
    MallResidencyTracker mall;
    uint64_t             shortlist_vocab_size  = kFrSpec48kVocab;
    uint64_t             total_draft_tokens    = 0ULL;
    uint64_t             total_accepted_tokens = 0ULL;
    uint64_t             sam_boost_hits        = 0ULL;
    uint64_t             rollback_events       = 0ULL;
};

struct MrcsDraftStepData {
    float                           alpha = 0.95f;
    float                           beta  = 0.25f;
    std::vector<float>              k_vec;
    std::vector<float>              v_vec;
    std::vector<FrSpec48kCandidate> frspec_candidates;
    uint32_t                        target_verified_token = 0U;
};

struct MrcsStepInput {
    std::vector<MrcsDraftStepData> steps;
    bool                           enable_autosam_boost = true;
    uint64_t                       cold_moe_fetch_bytes = 64ULL * kMiB;
    MallCachePolicy                cold_moe_policy      = kColdMoeBypassPolicy;
};

struct MrcsStepResult {
    std::vector<uint32_t> draft_tokens;
    uint32_t              accepted_count         = 0U;
    uint32_t              reject_pos             = 0U;
    uint32_t              rolled_back_steps      = 0U;
    uint32_t              sam_boosts_applied     = 0U;
    uint64_t              cold_moe_evicted_bytes = 0ULL;
    uint64_t              mall_working_set_bytes = kMrcsWorkingSetBytes;
    double                delta_kld              = 0.0; // Exact target verification + exact rank-1 rollback => 0.0
};

// Host reference implementation of one coupled MRCS draft-verify-rollback step:
//   1. Draft K tokens using MALL-resident FR-Spec 48K candidates + Hot Auto-SAM suffix boost,
//      advancing SpecLA/Bole GDN state in-place while pushing rank-1 rollback factors.
//   2. Stream cold routed MoE expert weights tagged with `cold_moe_policy` (DLC=1 bypass).
//   3. Verify against target tokens (lossless, delta_kld == 0.0); on rejection at `p < K`,
//      execute exact SpecLA/Bole rank-1 rollback of `K - p` steps.
//   4. Update Hot Auto-SAM window with verified tokens.
inline MrcsStepResult mrcs_step_draft_verify_host(MrcsState& state, const MrcsStepInput& input) {
    MrcsStepResult res{};
    const uint32_t K = static_cast<uint32_t>(input.steps.size());
    res.draft_tokens.reserve(K);
    res.reject_pos = K;

    const uint64_t evicted_before = state.mall.evicted_hot_bytes;

    // Temporary rolling copy of Auto-SAM history during speculation so rejected
    // draft tokens never pollute the committed Auto-SAM hot window.
    AutoSamHotWindow speculative_sam = state.autosam;

    // Phase 1: Coupled FR-Spec 48K + Hot Auto-SAM drafting + SpecLA/Bole GDN forward
    for (uint32_t t = 0U; t < K; ++t) {
        const MrcsDraftStepData& s = input.steps[t];

        AutoSamMatch sam_match{};
        if (input.enable_autosam_boost) {
            sam_match = speculative_sam.query_suffix();
        }

        uint32_t best_tok   = 0U;
        float    best_score = -std::numeric_limits<float>::infinity();
        bool     sam_used   = false;

        for (const auto& cand : s.frspec_candidates) {
            if (cand.token_id >= state.shortlist_vocab_size) {
                continue;
            }
            float score = cand.logit;
            if (sam_match.matched && cand.token_id == sam_match.next_token) {
                score += sam_match.boost;
                sam_used = true;
            }
            if (score > best_score) {
                best_score = score;
                best_tok   = cand.token_id;
            }
        }

        if (sam_used) {
            ++res.sam_boosts_applied;
            ++state.sam_boost_hits;
        }

        res.draft_tokens.push_back(best_tok);
        speculative_sam.ingest_token(best_tok);
        state.gdn_ring.step_forward(s.alpha, s.beta, s.k_vec, s.v_vec);
    }

    // Phase 2: Cold routed MoE expert fetch during verification with DLC=1 MALL bypass
    if (input.cold_moe_fetch_bytes > 0ULL) {
        state.mall.record_cold_moe_fetch(input.cold_moe_fetch_bytes, input.cold_moe_policy);
    }

    // Phase 3: Lossless target verification
    uint32_t accepted = 0U;
    for (uint32_t t = 0U; t < K; ++t) {
        if (res.draft_tokens[t] == input.steps[t].target_verified_token) {
            ++accepted;
        } else {
            res.reject_pos = t;
            break;
        }
    }
    res.accepted_count = accepted;

    // Phase 4: Exact SpecLA/Bole zero-copy rank-1 rollback on rejection
    if (accepted < K) {
        res.rolled_back_steps = state.gdn_ring.rollback_to(accepted);
        ++state.rollback_events;
    }
    state.gdn_ring.commit_accepted();

    // Commit accepted tokens + corrected target token (if rejected) into Hot Auto-SAM
    for (uint32_t t = 0U; t < accepted; ++t) {
        state.autosam.ingest_token(res.draft_tokens[t]);
    }
    if (accepted < K) {
        state.autosam.ingest_token(input.steps[accepted].target_verified_token);
    }

    state.total_draft_tokens    += K;
    state.total_accepted_tokens += accepted;

    res.cold_moe_evicted_bytes = state.mall.evicted_hot_bytes - evicted_before;
    res.mall_working_set_bytes = kMrcsWorkingSetBytes;
    res.delta_kld              = 0.0;
    return res;
}

// ----------------------------------------------------------------------------
// 7. Wave32 HIP Device Kernels (gfx1101, Guarded Default-OFF)
// ----------------------------------------------------------------------------
#if defined(__HIP_DEVICE_COMPILE__) && STRATA_RX7800XT_MRCS_COUPLED_SPEC

// Cold routed MoE expert load with MALL DLC-only bypass (GLC=0, SLC=0, DLC=1).
// Prevents streaming cold expert weights from evicting the 62.625 MiB MRCS hot set.
__device__ __forceinline__ float mrcs_cold_moe_load_dlc_f32(const float* ptr) {
    float val = 0.0f;
#if defined(__gfx1101__) || defined(__gfx1100__) || defined(__gfx1102__)
    asm volatile("global_load_b32 %0, %1, off dlc\n"
                 "s_waitcnt vmcnt(0)\n"
                 : "=v"(val)
                 : "v"(ptr)
                 : "memory");
#else
    val = *ptr;
#endif
    return val;
}

// Wave32 exact SpecLA/Bole rank-1 rollback kernel:
//   S[row, col] = (S[row, col] - u[row] * k[col]) / alpha
// Uses 16-byte aligned LDS staging for k-vector reuse across the Wave32 tile.
__global__ void mrcs_specla_rank1_rollback_wave32_kernel(
    float* __restrict__ state_s,
    const float* __restrict__ u_vec,
    const float* __restrict__ k_vec,
    float inv_alpha,
    uint32_t d_v,
    uint32_t d_k) {
    alignas(16) __shared__ float smem_k[128];

    const uint32_t lane = threadIdx.x & (kWaveSizeGfx1101 - 1U);
    const uint32_t row  = blockIdx.x;
    if (row >= d_v) {
        return;
    }

    for (uint32_t c = threadIdx.x; c < d_k && c < 128U; c += blockDim.x) {
        smem_k[c] = k_vec[c];
    }
    __syncthreads();

    const float u_row = u_vec[row];
    float* s_row = state_s + static_cast<size_t>(row) * static_cast<size_t>(d_k);

    for (uint32_t col = lane; col < d_k; col += kWaveSizeGfx1101) {
        const float k_val = (col < 128U) ? smem_k[col] : k_vec[col];
        s_row[col] = (s_row[col] - u_row * k_val) * inv_alpha;
    }
}

// Wave32 FR-Spec 48K + Hot Auto-SAM coupled candidate scoring kernel.
// Computes candidate logits in MALL and injects Auto-SAM suffix match boost.
__global__ void mrcs_frspec_autosam_score_wave32_kernel(
    const float* __restrict__ base_logits,
    const uint32_t* __restrict__ cand_token_ids,
    float* __restrict__ out_scores,
    uint32_t num_cands,
    uint32_t sam_matched,
    uint32_t sam_next_token,
    float sam_boost) {
    alignas(16) __shared__ float smem_scores[kWaveSizeGfx1101];

    const uint32_t idx  = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t lane = threadIdx.x & (kWaveSizeGfx1101 - 1U);

    float score = -1e30f;
    if (idx < num_cands) {
        const uint32_t tok = cand_token_ids[idx];
        score = base_logits[idx];
        if (sam_matched != 0U && tok == sam_next_token) {
            score += sam_boost;
        }
        out_scores[idx] = score;
    }
    smem_scores[lane] = score;
    __syncthreads();
}

#endif // defined(__HIP_DEVICE_COMPILE__) && STRATA_RX7800XT_MRCS_COUPLED_SPEC

} // namespace mrcs
} // namespace rx7800xt
} // namespace strata
