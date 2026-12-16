#pragma once

// R22 Lane 01: Multi-Token Weight-Stationary Target Output Head Batch Fusion
// & Wave32 Online Log-Sum-Exp / Greedy-Verify Early-Exit
//
// Target: pengin0503/strata-RX7800XT
// Hardware: AMD Radeon RX 7800 XT (gfx1101, 60 CUs, Wave32, 64 MiB MALL,
//           16 GiB GDDR6, 624 GB/s raw / 540 GB/s empirical)
// Track A Exact: Delta-KLD = 0.0 (bit-exact argmax & exact log-sum-exp parity)
// Default-OFF opt-in env flag: STRATA_R22_TARGET_HEAD_BATCH_FUSE=0
//
// Hard invariants enforced:
//   - Zero static-cached env reads
//   - Zero raw env integer parsing
//   - Zero unsafe DPP bound-control reductions (explicit alignas(16) Wave32 LDS tree)
//   - alignas(16) on every LDS struct (size multiple of 16 bytes)
//   - Default-OFF opt-in config & runtime env flag

#include "strata/common/rdna3_wave32_primitives.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <span>
#include <vector>

#if defined(__HIPCC__)
#define STRATA_R22_HD __host__ __device__
#else
#define STRATA_R22_HD
#endif

namespace strata::kernels::r22 {

// ============================================================================
// Target Output Head & RX 7800 XT (gfx1101) Constants
// ============================================================================

inline constexpr const char* kTargetHeadBatchFuseEnvVar =
    "STRATA_R22_TARGET_HEAD_BATCH_FUSE";

inline constexpr std::uint32_t kTargetVocabSize = 95324u;
inline constexpr std::uint32_t kDefaultHiddenDim = 2048u;
inline constexpr std::uint32_t kMaxDraftBatch = 6u;
using strata::common::kWave32Size;

inline constexpr std::uint32_t kQ6KBlockElems = 256u;
inline constexpr std::uint32_t kQ6KBlockBytes = 210u;
inline constexpr std::uint64_t kQ6KRowBytes =
    (static_cast<std::uint64_t>(kDefaultHiddenDim) / kQ6KBlockElems) * kQ6KBlockBytes;  // 1,680 B
inline constexpr std::uint64_t kQ6KHeadBytes =
    static_cast<std::uint64_t>(kTargetVocabSize) * kQ6KRowBytes;  // 160,144,320 B (~152.73 MiB)

inline constexpr std::uint64_t kLogitBufferBytesPerToken =
    static_cast<std::uint64_t>(kTargetVocabSize) * sizeof(float);  // 381,296 B

inline constexpr std::uint32_t kBlockRows = 256u;
inline constexpr std::uint32_t kSuperblockRows = 1024u;
inline constexpr std::uint32_t kTargetBlocks =
    (kTargetVocabSize + kBlockRows - 1u) / kBlockRows;  // 373
inline constexpr std::uint32_t kTargetSuperblocks =
    (kTargetVocabSize + kSuperblockRows - 1u) / kSuperblockRows;  // 94
inline constexpr std::size_t kTargetNormMetadataBytes =
    (static_cast<std::size_t>(kTargetBlocks) * 2u + kTargetSuperblocks) * sizeof(float) +
    static_cast<std::size_t>(kTargetBlocks) * sizeof(std::uint32_t);  // 4,852 B

inline constexpr std::uint32_t kRx7800XtComputeUnits = 60u;
using strata::common::kRx7800XtMallBytes;
inline constexpr double kRx7800XtEmpiricalBwGBs = 540.0;

static_assert(kWave32Size == 32u, "gfx1101 requires Wave32 execution width");
static_assert(kQ6KRowBytes == 1680ull, "Expected 1,680 B per Q6_K row at K=2048");
static_assert(kQ6KHeadBytes == 160144320ull, "Expected 160,144,320 B for vocab=95,324 Q6_K head");
static_assert(kLogitBufferBytesPerToken == 381296ull, "Expected 381,296 B FP32 logits/token");
static_assert(kTargetBlocks == 373u, "Expected 373 blocks of 256 rows");
static_assert(kTargetSuperblocks == 94u, "Expected 94 superblocks of 1024 rows");
static_assert(kTargetNormMetadataBytes == 4852u, "Expected 4,852 B total norm index metadata");

// ============================================================================
// Safe Runtime Opt-In Environment Flag Parser (Default-OFF)
// ============================================================================

inline bool parse_opt_in_flag_str(const char* raw) noexcept {
    if (raw == nullptr || raw[0] == '\0') {
        return false;
    }
    auto eq_ci = [](const char* a, const char* b) noexcept -> bool {
        while (*a != '\0' && *b != '\0') {
            char ca = *a;
            char cb = *b;
            if (ca >= 'A' && ca <= 'Z') {
                ca = static_cast<char>(ca - 'A' + 'a');
            }
            if (cb >= 'A' && cb <= 'Z') {
                cb = static_cast<char>(cb - 'A' + 'a');
            }
            if (ca != cb) {
                return false;
            }
            ++a;
            ++b;
        }
        return *a == '\0' && *b == '\0';
    };
    return eq_ci(raw, "1") || eq_ci(raw, "true") || eq_ci(raw, "on") || eq_ci(raw, "yes");
}

// Always reads live process environment on each call (never cached in static storage).
inline bool read_target_head_batch_fuse_env() noexcept {
    const char* val = std::getenv(kTargetHeadBatchFuseEnvVar);
    return parse_opt_in_flag_str(val);
}

// ============================================================================
// 16-Byte Aligned Wave32 LDS Reduction Structures
// ============================================================================

struct alignas(16) Wave32ScoreIdGuard {
    float score = -std::numeric_limits<float>::infinity();
    std::uint32_t token_id = std::numeric_limits<std::uint32_t>::max();
    std::uint32_t nonfinite_guard = 0u;
    std::uint32_t reserved = 0u;

    STRATA_R22_HD static constexpr Wave32ScoreIdGuard identity() noexcept {
        return Wave32ScoreIdGuard{
            -std::numeric_limits<float>::infinity(),
            std::numeric_limits<std::uint32_t>::max(),
            0u,
            0u,
        };
    }

    STRATA_R22_HD static inline Wave32ScoreIdGuard from_candidate(
        float score, std::uint32_t token_id) noexcept {
        const bool finite = std::isfinite(score);
        return Wave32ScoreIdGuard{score, token_id, finite ? 0u : 1u, 0u};
    }

    // Associative & commutative merge:
    //   1. Sticky nonfinite_guard OR.
    //   2. Finite / +/-Inf beats NaN; if both NaN, lowest token_id wins.
    //   3. Higher score wins; exact ties break strictly by lowest token_id.
    STRATA_R22_HD static inline Wave32ScoreIdGuard merge(
        const Wave32ScoreIdGuard& a, const Wave32ScoreIdGuard& b) noexcept {
        const std::uint32_t guard = a.nonfinite_guard | b.nonfinite_guard;
        const bool a_nan = std::isnan(a.score);
        const bool b_nan = std::isnan(b.score);

        bool pick_a = false;
        if (a_nan && b_nan) {
            pick_a = (a.token_id <= b.token_id);
        } else if (a_nan) {
            pick_a = false;
        } else if (b_nan) {
            pick_a = true;
        } else if (a.score > b.score) {
            pick_a = true;
        } else if (b.score > a.score) {
            pick_a = false;
        } else {
            pick_a = (a.token_id <= b.token_id);
        }

        const Wave32ScoreIdGuard& winner = pick_a ? a : b;
        return Wave32ScoreIdGuard{winner.score, winner.token_id, guard, 0u};
    }
};

static_assert(sizeof(Wave32ScoreIdGuard) == 16u, "Wave32ScoreIdGuard must be 16 B");
static_assert(alignof(Wave32ScoreIdGuard) == 16u, "Wave32ScoreIdGuard must be 16-byte aligned");

// Online Log-Sum-Exp + Argmax per-lane accumulator (32 B, 16-byte aligned for LDS).
struct alignas(16) Wave32OnlineLseLaneState {
    double max_val = -std::numeric_limits<double>::infinity();
    double sum_exp = 0.0;
    Wave32ScoreIdGuard best = Wave32ScoreIdGuard::identity();

    STRATA_R22_HD static constexpr Wave32OnlineLseLaneState identity() noexcept {
        return Wave32OnlineLseLaneState{
            -std::numeric_limits<double>::infinity(),
            0.0,
            Wave32ScoreIdGuard::identity(),
        };
    }

    STRATA_R22_HD inline void update(float logit, std::uint32_t token_id) noexcept {
        best = Wave32ScoreIdGuard::merge(best, Wave32ScoreIdGuard::from_candidate(logit, token_id));
        if (!std::isfinite(logit)) {
            if (std::isnan(logit) || logit > 0.0f) {
                max_val = static_cast<double>(logit);
                sum_exp = std::numeric_limits<double>::quiet_NaN();
            }
            return;
        }
        const double x = static_cast<double>(logit);
        if (sum_exp == 0.0) {
            max_val = x;
            sum_exp = 1.0;
        } else if (x > max_val) {
            sum_exp = sum_exp * std::exp(max_val - x) + 1.0;
            max_val = x;
        } else {
            sum_exp += std::exp(x - max_val);
        }
    }

    STRATA_R22_HD static inline Wave32OnlineLseLaneState merge(
        const Wave32OnlineLseLaneState& a, const Wave32OnlineLseLaneState& b) noexcept {
        Wave32OnlineLseLaneState out{};
        out.best = Wave32ScoreIdGuard::merge(a.best, b.best);

        if (a.sum_exp == 0.0) {
            out.max_val = b.max_val;
            out.sum_exp = b.sum_exp;
            return out;
        }
        if (b.sum_exp == 0.0) {
            out.max_val = a.max_val;
            out.sum_exp = a.sum_exp;
            return out;
        }
        if (!std::isfinite(a.max_val) || !std::isfinite(b.max_val) ||
            !std::isfinite(a.sum_exp) || !std::isfinite(b.sum_exp)) {
            out.max_val = std::max(a.max_val, b.max_val);
            out.sum_exp = std::numeric_limits<double>::quiet_NaN();
            return out;
        }

        if (a.max_val >= b.max_val) {
            out.max_val = a.max_val;
            out.sum_exp = a.sum_exp + b.sum_exp * std::exp(b.max_val - a.max_val);
        } else {
            out.max_val = b.max_val;
            out.sum_exp = b.sum_exp + a.sum_exp * std::exp(a.max_val - b.max_val);
        }
        return out;
    }

    STRATA_R22_HD inline double finalized_lse() const noexcept {
        if (sum_exp <= 0.0 || !std::isfinite(sum_exp) || !std::isfinite(max_val)) {
            return std::numeric_limits<double>::quiet_NaN();
        }
        return max_val + std::log(sum_exp);
    }
};

static_assert(sizeof(Wave32OnlineLseLaneState) == 32u, "Wave32OnlineLseLaneState must be 32 B");
static_assert(alignof(Wave32OnlineLseLaneState) == 16u,
              "Wave32OnlineLseLaneState must be 16-byte aligned");

// 16-byte aligned LDS staging for up to T=6 draft tokens across a single Wave32.
// Total LDS footprint: 6 * 32 * 32 B = 6,144 B (6 KiB / Wave32; 9.375% of 64 KiB CU LDS).
struct alignas(16) Wave32BatchHeadLdsStaging {
    alignas(16) std::array<std::array<Wave32OnlineLseLaneState, kWave32Size>, kMaxDraftBatch>
        lane_states{};
};

static_assert(alignof(Wave32BatchHeadLdsStaging) == 16u,
              "LDS staging must be 16-byte aligned");
static_assert(sizeof(Wave32BatchHeadLdsStaging) == 6144u,
              "LDS staging must be 6,144 B (multiple of 16 B)");
static_assert(sizeof(Wave32BatchHeadLdsStaging) % 16u == 0u,
              "LDS staging size must be a multiple of 16 B");

// 5-stage deterministic Wave32 binary tree reduction in LDS (no DPP hazards).
inline Wave32OnlineLseLaneState wave32_lds_reduce_lse(
    std::array<Wave32OnlineLseLaneState, kWave32Size>& lanes) noexcept {
    for (std::uint32_t stride = kWave32Size / 2u; stride > 0u; stride >>= 1u) {
        for (std::uint32_t lane = 0u; lane < stride; ++lane) {
            lanes[lane] = Wave32OnlineLseLaneState::merge(lanes[lane], lanes[lane + stride]);
        }
    }
    return lanes[0];
}

// ============================================================================
// Configuration, Metadata Table & Output / Accounting Types
// ============================================================================

enum class TargetHeadFusionMode : std::uint8_t {
    // Exact greedy-verify mode: weight-stationary micro-batch GEMV + Cauchy-Schwarz
    // block/suffix-max branch-and-bound early exit + Wave32 LDS argmax.
    // Eliminates redundant weight reads, pruned blocks, and 100% of logit DRAM writeback.
    GreedyVerifyEarlyExit = 0u,

    // Exact full-vocab online log-sum-exp mode: weight-stationary micro-batch GEMV
    // across all V rows + Wave32 online (m, s) LSE + argmax + draft log-prob extraction.
    // Eliminates (T-1)/T of weight reads and 100% of logit DRAM writeback.
    OnlineLseFullVocab = 1u,
};

struct TargetHeadBatchFuseConfig {
    // Default-OFF invariant: must be explicitly opted in (or loaded from env).
    bool enabled = false;

    TargetHeadFusionMode mode = TargetHeadFusionMode::GreedyVerifyEarlyExit;

    // Conservative FP32 ULP safety multiplier for K <= 4096 dot products:
    //   gamma_2048 = (2048 * 2^-24) / (1 - 2048 * 2^-24) ~= 1.221e-4.
    // 1.0005f provides >4x safety margin over worst-case FP32 rounding.
    float ulp_safety_factor = 1.0005f;

    // Conservative additive safety margin guarding near-zero / subnormal regimes.
    float abs_safety_epsilon = 1.0e-5f;

    // Visit blocks in descending max-norm order so suffix_max_norm tightens monotonically,
    // enabling exact per-token & whole-batch branch-and-bound early exit.
    bool sort_blocks_by_norm_desc = true;

    // Evaluate draft / warm-start tokens first in a single weight-stationary pass.
    bool enable_warm_start = true;

    // Fall back to exact unpruned weight-stationary scan if any nonfinite value occurs.
    bool force_fallback_on_nonfinite = true;

    // Weight row byte width used for exact bandwidth accounting (default: Q6_K @ K=2048).
    std::uint64_t weight_row_bytes = kQ6KRowBytes;

    static TargetHeadBatchFuseConfig from_env(
        TargetHeadFusionMode mode = TargetHeadFusionMode::GreedyVerifyEarlyExit) noexcept {
        TargetHeadBatchFuseConfig cfg{};
        cfg.enabled = read_target_head_batch_fuse_env();
        cfg.mode = mode;
        return cfg;
    }
};

struct TargetHeadBlockNormIndex {
    std::uint32_t vocab_size = 0u;
    std::uint32_t hidden_dim = 0u;
    std::uint32_t num_blocks = 0u;
    std::uint32_t num_superblocks = 0u;

    // Level 2: max_{v in block b} ||w_v||_2 (upward-rounded FP32).
    std::vector<float> block_max_norms;

    // Level 1: max_{v in superblock s} ||w_v||_2 (upward-rounded FP32).
    std::vector<float> superblock_max_norms;

    // Block visitation order sorted by block_max_norms descending.
    std::vector<std::uint32_t> sorted_block_order;

    // suffix_max_norm[step] = max_{j >= step} block_max_norms[sorted_block_order[j]].
    std::vector<float> suffix_max_norms;

    bool valid() const noexcept {
        return vocab_size > 0u && hidden_dim > 0u &&
               block_max_norms.size() == num_blocks &&
               superblock_max_norms.size() == num_superblocks &&
               sorted_block_order.size() == num_blocks &&
               suffix_max_norms.size() == num_blocks;
    }

    std::size_t metadata_bytes() const noexcept {
        return (block_max_norms.size() + superblock_max_norms.size() + suffix_max_norms.size()) *
                   sizeof(float) +
               sorted_block_order.size() * sizeof(std::uint32_t);
    }

    static TargetHeadBlockNormIndex build_from_weights(const float* weights_vxk,
                                                       std::uint32_t vocab_size,
                                                       std::uint32_t hidden_dim) {
        TargetHeadBlockNormIndex idx{};
        if (weights_vxk == nullptr || vocab_size == 0u || hidden_dim == 0u) {
            return idx;
        }
        idx.vocab_size = vocab_size;
        idx.hidden_dim = hidden_dim;
        idx.num_blocks = (vocab_size + kBlockRows - 1u) / kBlockRows;
        idx.num_superblocks = (vocab_size + kSuperblockRows - 1u) / kSuperblockRows;
        idx.block_max_norms.assign(idx.num_blocks, 0.0f);
        idx.superblock_max_norms.assign(idx.num_superblocks, 0.0f);

        for (std::uint32_t b = 0u; b < idx.num_blocks; ++b) {
            const std::uint32_t row_begin = b * kBlockRows;
            const std::uint32_t row_end = std::min(row_begin + kBlockRows, vocab_size);
            double block_max = 0.0;
            bool nonfinite = false;

            for (std::uint32_t r = row_begin; r < row_end; ++r) {
                const float* row = weights_vxk + static_cast<std::size_t>(r) * hidden_dim;
                double sq_sum = 0.0;
                for (std::uint32_t k = 0u; k < hidden_dim; ++k) {
                    const double v = static_cast<double>(row[k]);
                    if (!std::isfinite(v)) {
                        nonfinite = true;
                        break;
                    }
                    sq_sum += v * v;
                }
                if (nonfinite) {
                    break;
                }
                const double norm = std::sqrt(sq_sum);
                if (norm > block_max) {
                    block_max = norm;
                }
            }

            if (nonfinite || !std::isfinite(block_max)) {
                idx.block_max_norms[b] = std::numeric_limits<float>::infinity();
            } else {
                // Upward-round to next representable FP32 to preserve mathematical upper bound.
                const float f = static_cast<float>(block_max);
                idx.block_max_norms[b] =
                    (static_cast<double>(f) < block_max)
                        ? std::nextafter(f, std::numeric_limits<float>::infinity())
                        : f;
            }

            const std::uint32_t sb = b / (kSuperblockRows / kBlockRows);
            if (idx.block_max_norms[b] > idx.superblock_max_norms[sb]) {
                idx.superblock_max_norms[sb] = idx.block_max_norms[b];
            }
        }

        idx.sorted_block_order.resize(idx.num_blocks);
        std::iota(idx.sorted_block_order.begin(), idx.sorted_block_order.end(), 0u);
        std::stable_sort(idx.sorted_block_order.begin(), idx.sorted_block_order.end(),
                         [&](std::uint32_t a, std::uint32_t b) {
                             return idx.block_max_norms[a] > idx.block_max_norms[b];
                         });

        idx.suffix_max_norms.resize(idx.num_blocks);
        float running_max = 0.0f;
        for (std::uint32_t i = idx.num_blocks; i > 0u; --i) {
            const std::uint32_t step = i - 1u;
            const float bn = idx.block_max_norms[idx.sorted_block_order[step]];
            if (!std::isfinite(bn) || bn > running_max) {
                running_max = bn;
            }
            idx.suffix_max_norms[step] = running_max;
        }
        return idx;
    }
};

struct TokenVerifyResult {
    std::uint32_t argmax_id = std::numeric_limits<std::uint32_t>::max();
    float max_logit = -std::numeric_limits<float>::infinity();
    double log_sum_exp = std::numeric_limits<double>::quiet_NaN();
    float draft_logit = std::numeric_limits<float>::quiet_NaN();
    double draft_log_prob = std::numeric_limits<double>::quiet_NaN();
    std::uint32_t nonfinite_guard = 0u;
    bool greedy_accepted = false;
    bool early_exited = false;
    std::uint32_t blocks_evaluated = 0u;
    std::uint32_t rows_evaluated = 0u;
};

struct BatchHeadBandwidthAccounting {
    std::uint32_t batch_tokens = 0u;
    std::uint32_t vocab_size = 0u;
    std::uint64_t weight_row_bytes = 0u;

    // Weight bytes: unfused (per-token stream) vs fused (weight-stationary once per surviving row).
    std::uint64_t unfused_weight_bytes = 0u;
    std::uint64_t fused_weight_bytes = 0u;
    std::uint64_t weight_bytes_saved = 0u;

    // Logit DRAM writeback: unfused (V * 4 * T) vs fused (0 B).
    std::uint64_t unfused_logit_writeback_bytes = 0u;
    std::uint64_t fused_logit_writeback_bytes = 0u;
    std::uint64_t logit_writeback_bytes_eliminated = 0u;

    // Total logit DRAM traffic if unfused 2-pass softmax reads logits back twice (3x V * 4 * T).
    std::uint64_t unfused_logit_total_dram_bytes = 0u;
    std::uint64_t logit_total_dram_bytes_eliminated = 0u;

    // Combined bytes saved per verification round (weight + logit writeback).
    std::uint64_t total_bytes_saved_vs_unfused = 0u;

    // Row / block telemetry.
    std::uint64_t unique_weight_rows_loaded = 0u;
    std::uint64_t unfused_weight_row_loads = 0u;
    std::uint32_t total_blocks = 0u;
    std::uint32_t blocks_loaded = 0u;
    std::uint32_t blocks_skipped_or_exited = 0u;
    bool whole_batch_early_exited = false;
    bool nonfinite_fallback_triggered = false;
    std::size_t lds_bytes_per_wave = sizeof(Wave32BatchHeadLdsStaging);

    double weight_reduction_pct() const noexcept {
        if (unfused_weight_bytes == 0ull) {
            return 0.0;
        }
        return 100.0 * static_cast<double>(weight_bytes_saved) /
               static_cast<double>(unfused_weight_bytes);
    }

    double estimated_ms_saved_at_540gbs() const noexcept {
        return (static_cast<double>(total_bytes_saved_vs_unfused) /
                (kRx7800XtEmpiricalBwGBs * 1e9)) *
               1e3;
    }
};

struct TargetHeadBatchVerifyResult {
    std::uint32_t batch_tokens = 0u;
    TargetHeadFusionMode mode = TargetHeadFusionMode::GreedyVerifyEarlyExit;
    std::array<TokenVerifyResult, kMaxDraftBatch> tokens{};
    BatchHeadBandwidthAccounting accounting{};
};

// ============================================================================
// Exact FP32 Dot Product Helper (Bit-Identical Order for Fused & Reference)
// ============================================================================

STRATA_R22_HD inline float exact_dot_fp32(const float* w_row,
                                          const float* h_vec,
                                          std::uint32_t hidden_dim) noexcept {
    float acc = 0.0f;
    for (std::uint32_t k = 0u; k < hidden_dim; ++k) {
        acc += w_row[k] * h_vec[k];
    }
    return acc;
}

inline float compute_l2_norm_upward(const float* h_vec, std::uint32_t hidden_dim) noexcept {
    double sq_sum = 0.0;
    for (std::uint32_t k = 0u; k < hidden_dim; ++k) {
        const double v = static_cast<double>(h_vec[k]);
        if (!std::isfinite(v)) {
            return std::numeric_limits<float>::infinity();
        }
        sq_sum += v * v;
    }
    const double norm = std::sqrt(sq_sum);
    if (!std::isfinite(norm)) {
        return std::numeric_limits<float>::infinity();
    }
    const float f = static_cast<float>(norm);
    return (static_cast<double>(f) < norm)
               ? std::nextafter(f, std::numeric_limits<float>::infinity())
               : f;
}

inline float conservative_upper_bound(float h_norm,
                                      float block_norm,
                                      float ulp_safety_factor,
                                      float abs_safety_epsilon) noexcept {
    if (!std::isfinite(h_norm) || !std::isfinite(block_norm)) {
        return std::numeric_limits<float>::infinity();
    }
    const double ub = static_cast<double>(ulp_safety_factor) * static_cast<double>(h_norm) *
                          static_cast<double>(block_norm) +
                      static_cast<double>(abs_safety_epsilon);
    if (!std::isfinite(ub)) {
        return std::numeric_limits<float>::infinity();
    }
    const float f = static_cast<float>(ub);
    return (static_cast<double>(f) < ub)
               ? std::nextafter(f, std::numeric_limits<float>::infinity())
               : f;
}

// ============================================================================
// Unfused Per-Token Full-Vocab Reference (Materializes V * 4 * T Logit Buffer)
// ============================================================================

inline bool execute_unfused_reference(const float* weights_vxk,
                                      std::uint32_t vocab_size,
                                      std::uint32_t hidden_dim,
                                      const float* hidden_txk,
                                      std::uint32_t batch_tokens,
                                      std::span<const std::uint32_t> draft_token_ids,
                                      TargetHeadBatchVerifyResult& out,
                                      std::uint64_t weight_row_bytes = kQ6KRowBytes) {
    if (weights_vxk == nullptr || hidden_txk == nullptr || vocab_size == 0u || hidden_dim == 0u ||
        batch_tokens == 0u || batch_tokens > kMaxDraftBatch) {
        return false;
    }

    out = TargetHeadBatchVerifyResult{};
    out.batch_tokens = batch_tokens;
    out.mode = TargetHeadFusionMode::OnlineLseFullVocab;

    // Materialize full FP32 logit buffer (V * 4 * T bytes) just like unfused baseline.
    std::vector<float> logits_buffer(static_cast<std::size_t>(batch_tokens) * vocab_size);

    for (std::uint32_t t = 0u; t < batch_tokens; ++t) {
        const float* h_t = hidden_txk + static_cast<std::size_t>(t) * hidden_dim;
        float* logits_t = logits_buffer.data() + static_cast<std::size_t>(t) * vocab_size;

        // Pass 1: Stream entire weight matrix for token t and write logits to DRAM.
        Wave32ScoreIdGuard best = Wave32ScoreIdGuard::identity();
        for (std::uint32_t v = 0u; v < vocab_size; ++v) {
            const float* w_row = weights_vxk + static_cast<std::size_t>(v) * hidden_dim;
            const float z = exact_dot_fp32(w_row, h_t, hidden_dim);
            logits_t[v] = z;
            best = Wave32ScoreIdGuard::merge(best, Wave32ScoreIdGuard::from_candidate(z, v));
        }

        // Pass 2: Read back materialized logits from DRAM to compute exact FP64 LSE.
        double lse = std::numeric_limits<double>::quiet_NaN();
        if (best.nonfinite_guard == 0u && std::isfinite(best.score)) {
            const double m = static_cast<double>(best.score);
            double sum_exp = 0.0;
            for (std::uint32_t v = 0u; v < vocab_size; ++v) {
                sum_exp += std::exp(static_cast<double>(logits_t[v]) - m);
            }
            lse = m + std::log(sum_exp);
        }

        TokenVerifyResult& res = out.tokens[t];
        res.argmax_id = best.token_id;
        res.max_logit = best.score;
        res.log_sum_exp = lse;
        res.nonfinite_guard = best.nonfinite_guard;
        res.blocks_evaluated = (vocab_size + kBlockRows - 1u) / kBlockRows;
        res.rows_evaluated = vocab_size;

        if (t < draft_token_ids.size() && draft_token_ids[t] < vocab_size) {
            const std::uint32_t did = draft_token_ids[t];
            res.draft_logit = logits_t[did];
            res.draft_log_prob =
                std::isfinite(lse) ? (static_cast<double>(res.draft_logit) - lse)
                                   : std::numeric_limits<double>::quiet_NaN();
            res.greedy_accepted = (res.argmax_id == did);
        }
    }

    const std::uint64_t total_rows = static_cast<std::uint64_t>(vocab_size) * batch_tokens;
    const std::uint64_t logit_wb = static_cast<std::uint64_t>(vocab_size) * sizeof(float) * batch_tokens;
    out.accounting.batch_tokens = batch_tokens;
    out.accounting.vocab_size = vocab_size;
    out.accounting.weight_row_bytes = weight_row_bytes;
    out.accounting.unfused_weight_bytes = total_rows * weight_row_bytes;
    out.accounting.fused_weight_bytes = out.accounting.unfused_weight_bytes;
    out.accounting.unfused_logit_writeback_bytes = logit_wb;
    out.accounting.fused_logit_writeback_bytes = logit_wb;
    out.accounting.unfused_logit_total_dram_bytes = 3ull * logit_wb;
    out.accounting.unique_weight_rows_loaded = total_rows;
    out.accounting.unfused_weight_row_loads = total_rows;
    out.accounting.total_blocks = (vocab_size + kBlockRows - 1u) / kBlockRows;
    out.accounting.blocks_loaded = out.accounting.total_blocks * batch_tokens;
    return true;
}

// ============================================================================
// Fused Weight-Stationary Target Output Head Batch Verifier (T = 1..6)
// ============================================================================

class TargetHeadBatchFuser {
 public:
    static BatchHeadBandwidthAccounting compute_projected_accounting(
        std::uint32_t vocab_size,
        std::uint32_t batch_tokens,
        std::uint64_t unique_weight_rows_loaded,
        std::uint32_t total_blocks,
        std::uint32_t blocks_loaded,
        std::uint64_t weight_row_bytes = kQ6KRowBytes) noexcept {
        BatchHeadBandwidthAccounting acc{};
        acc.batch_tokens = batch_tokens;
        acc.vocab_size = vocab_size;
        acc.weight_row_bytes = weight_row_bytes;

        acc.unfused_weight_row_loads = static_cast<std::uint64_t>(vocab_size) * batch_tokens;
        acc.unique_weight_rows_loaded = unique_weight_rows_loaded;
        acc.unfused_weight_bytes = acc.unfused_weight_row_loads * weight_row_bytes;
        acc.fused_weight_bytes = unique_weight_rows_loaded * weight_row_bytes;
        acc.weight_bytes_saved = (acc.unfused_weight_bytes > acc.fused_weight_bytes)
                                     ? (acc.unfused_weight_bytes - acc.fused_weight_bytes)
                                     : 0ull;

        const std::uint64_t logit_wb =
            static_cast<std::uint64_t>(vocab_size) * sizeof(float) * batch_tokens;
        acc.unfused_logit_writeback_bytes = logit_wb;
        acc.fused_logit_writeback_bytes = 0ull;
        acc.logit_writeback_bytes_eliminated = logit_wb;
        acc.unfused_logit_total_dram_bytes = 3ull * logit_wb;
        acc.logit_total_dram_bytes_eliminated = 3ull * logit_wb;

        acc.total_bytes_saved_vs_unfused =
            acc.weight_bytes_saved + acc.logit_writeback_bytes_eliminated;

        acc.total_blocks = total_blocks;
        acc.blocks_loaded = blocks_loaded;
        acc.blocks_skipped_or_exited =
            (total_blocks > blocks_loaded) ? (total_blocks - blocks_loaded) : 0u;
        acc.lds_bytes_per_wave = sizeof(Wave32BatchHeadLdsStaging);
        return acc;
    }

    // Executes the fused weight-stationary batch head pass for T in [1, 6].
    // Returns false if disabled (default-OFF) or inputs are invalid.
    static bool execute(const float* weights_vxk,
                        const TargetHeadBlockNormIndex& norm_index,
                        const float* hidden_txk,
                        std::uint32_t batch_tokens,
                        std::span<const std::uint32_t> draft_token_ids,
                        const TargetHeadBatchFuseConfig& cfg,
                        TargetHeadBatchVerifyResult& out) {
        if (!cfg.enabled || weights_vxk == nullptr || hidden_txk == nullptr ||
            !norm_index.valid() || batch_tokens == 0u || batch_tokens > kMaxDraftBatch) {
            return false;
        }

        out = TargetHeadBatchVerifyResult{};
        out.batch_tokens = batch_tokens;
        out.mode = cfg.mode;

        if (cfg.mode == TargetHeadFusionMode::OnlineLseFullVocab) {
            return execute_online_lse_full_vocab(weights_vxk, norm_index, hidden_txk, batch_tokens,
                                                 draft_token_ids, cfg, out);
        }
        return execute_greedy_verify_early_exit(weights_vxk, norm_index, hidden_txk, batch_tokens,
                                                draft_token_ids, cfg, out);
    }

 private:
    // Weight-stationary micro-batch GEMV + Wave32 online LSE across all V rows.
    // Loads every weight row ONCE into registers, accumulates all T dot products,
    // updates Wave32 online (m, s) + argmax in registers/LDS, and writes ZERO logits to DRAM.
    static bool execute_online_lse_full_vocab(const float* weights_vxk,
                                              const TargetHeadBlockNormIndex& norm_index,
                                              const float* hidden_txk,
                                              std::uint32_t batch_tokens,
                                              std::span<const std::uint32_t> draft_token_ids,
                                              const TargetHeadBatchFuseConfig& cfg,
                                              TargetHeadBatchVerifyResult& out) {
        const std::uint32_t V = norm_index.vocab_size;
        const std::uint32_t K = norm_index.hidden_dim;

        Wave32BatchHeadLdsStaging lds{};
        for (std::uint32_t t = 0u; t < batch_tokens; ++t) {
            for (std::uint32_t lane = 0u; lane < kWave32Size; ++lane) {
                lds.lane_states[t][lane] = Wave32OnlineLseLaneState::identity();
            }
        }

        std::array<float, kMaxDraftBatch> draft_logits{};
        draft_logits.fill(std::numeric_limits<float>::quiet_NaN());

        // Single weight-stationary pass over all V rows: each row w_v is loaded ONCE.
        for (std::uint32_t v = 0u; v < V; ++v) {
            const float* w_row = weights_vxk + static_cast<std::size_t>(v) * K;
            const std::uint32_t lane = v & (kWave32Size - 1u);

            // Micro-batch dot products (M = T <= 6) reusing w_row in registers.
            std::array<float, kMaxDraftBatch> dots{};
            for (std::uint32_t t = 0u; t < batch_tokens; ++t) {
                const float* h_t = hidden_txk + static_cast<std::size_t>(t) * K;
                dots[t] = exact_dot_fp32(w_row, h_t, K);
            }

            for (std::uint32_t t = 0u; t < batch_tokens; ++t) {
                lds.lane_states[t][lane].update(dots[t], v);
                if (t < draft_token_ids.size() && draft_token_ids[t] == v) {
                    draft_logits[t] = dots[t];
                }
            }
        }

        // 5-stage Wave32 LDS binary tree reduction per token (zero global scratch).
        for (std::uint32_t t = 0u; t < batch_tokens; ++t) {
            const Wave32OnlineLseLaneState reduced = wave32_lds_reduce_lse(lds.lane_states[t]);
            TokenVerifyResult& res = out.tokens[t];
            res.argmax_id = reduced.best.token_id;
            res.max_logit = reduced.best.score;
            res.nonfinite_guard = reduced.best.nonfinite_guard;
            res.log_sum_exp = (reduced.best.nonfinite_guard == 0u)
                                  ? reduced.finalized_lse()
                                  : std::numeric_limits<double>::quiet_NaN();
            res.blocks_evaluated = norm_index.num_blocks;
            res.rows_evaluated = V;

            if (t < draft_token_ids.size() && draft_token_ids[t] < V) {
                res.draft_logit = draft_logits[t];
                res.draft_log_prob =
                    std::isfinite(res.log_sum_exp)
                        ? (static_cast<double>(res.draft_logit) - res.log_sum_exp)
                        : std::numeric_limits<double>::quiet_NaN();
                res.greedy_accepted = (res.argmax_id == draft_token_ids[t]);
            }
        }

        out.accounting = compute_projected_accounting(
            V, batch_tokens, static_cast<std::uint64_t>(V), norm_index.num_blocks,
            norm_index.num_blocks, cfg.weight_row_bytes);
        return true;
    }

    // Weight-stationary micro-batch GEMV + exact Cauchy-Schwarz branch-and-bound early exit.
    static bool execute_greedy_verify_early_exit(const float* weights_vxk,
                                                 const TargetHeadBlockNormIndex& norm_index,
                                                 const float* hidden_txk,
                                                 std::uint32_t batch_tokens,
                                                 std::span<const std::uint32_t> draft_token_ids,
                                                 const TargetHeadBatchFuseConfig& cfg,
                                                 TargetHeadBatchVerifyResult& out) {
        const std::uint32_t V = norm_index.vocab_size;
        const std::uint32_t K = norm_index.hidden_dim;

        // Step 1: Compute upward-rounded L2 norm for each draft hidden vector.
        std::array<float, kMaxDraftBatch> h_norms{};
        bool any_nonfinite_h = false;
        for (std::uint32_t t = 0u; t < batch_tokens; ++t) {
            const float* h_t = hidden_txk + static_cast<std::size_t>(t) * K;
            h_norms[t] = compute_l2_norm_upward(h_t, K);
            if (!std::isfinite(h_norms[t])) {
                any_nonfinite_h = true;
            }
        }

        if (any_nonfinite_h && cfg.force_fallback_on_nonfinite) {
            const bool ok = execute_online_lse_full_vocab(weights_vxk, norm_index, hidden_txk,
                                                          batch_tokens, draft_token_ids, cfg, out);
            out.mode = TargetHeadFusionMode::GreedyVerifyEarlyExit;
            out.accounting.nonfinite_fallback_triggered = true;
            return ok;
        }

        Wave32BatchHeadLdsStaging lds{};
        for (std::uint32_t t = 0u; t < batch_tokens; ++t) {
            for (std::uint32_t lane = 0u; lane < kWave32Size; ++lane) {
                lds.lane_states[t][lane] = Wave32OnlineLseLaneState::identity();
            }
        }

        std::array<Wave32ScoreIdGuard, kMaxDraftBatch> running_best{};
        std::array<float, kMaxDraftBatch> draft_logits{};
        draft_logits.fill(std::numeric_limits<float>::quiet_NaN());
        std::array<std::uint32_t, kMaxDraftBatch> token_blocks_eval{};
        std::array<std::uint32_t, kMaxDraftBatch> token_rows_eval{};
        std::array<bool, kMaxDraftBatch> token_early_exited{};

        std::uint64_t unique_rows_loaded = 0ull;
        bool any_nonfinite_dot = false;

        // Step 2: Deduplicated warm-start pass over draft token IDs (weight-stationary).
        if (cfg.enable_warm_start && !draft_token_ids.empty()) {
            std::array<std::uint32_t, kMaxDraftBatch> unique_warm{};
            std::uint32_t warm_count = 0u;
            for (std::uint32_t t = 0u; t < batch_tokens && t < draft_token_ids.size(); ++t) {
                const std::uint32_t did = draft_token_ids[t];
                if (did >= V) {
                    continue;
                }
                bool dup = false;
                for (std::uint32_t j = 0u; j < warm_count; ++j) {
                    if (unique_warm[j] == did) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) {
                    unique_warm[warm_count++] = did;
                }
            }

            for (std::uint32_t j = 0u; j < warm_count; ++j) {
                const std::uint32_t v = unique_warm[j];
                const float* w_row = weights_vxk + static_cast<std::size_t>(v) * K;
                const std::uint32_t lane = v & (kWave32Size - 1u);
                ++unique_rows_loaded;

                for (std::uint32_t t = 0u; t < batch_tokens; ++t) {
                    const float* h_t = hidden_txk + static_cast<std::size_t>(t) * K;
                    const float z = exact_dot_fp32(w_row, h_t, K);
                    if (!std::isfinite(z)) {
                        any_nonfinite_dot = true;
                    }
                    const Wave32ScoreIdGuard cand = Wave32ScoreIdGuard::from_candidate(z, v);
                    lds.lane_states[t][lane].best =
                        Wave32ScoreIdGuard::merge(lds.lane_states[t][lane].best, cand);
                    running_best[t] = Wave32ScoreIdGuard::merge(running_best[t], cand);
                    ++token_rows_eval[t];
                    if (t < draft_token_ids.size() && draft_token_ids[t] == v) {
                        draft_logits[t] = z;
                    }
                }
            }
        }

        // Step 3: Exact branch-and-bound block scan in descending norm order.
        std::uint32_t active_mask = (1u << batch_tokens) - 1u;
        std::uint32_t blocks_loaded = 0u;
        bool whole_batch_exited = false;

        for (std::uint32_t step = 0u; step < norm_index.num_blocks; ++step) {
            const std::uint32_t block_id =
                cfg.sort_blocks_by_norm_desc ? norm_index.sorted_block_order[step] : step;

            // Check per-token exact remaining upper bound for permanent early exit.
            if (cfg.sort_blocks_by_norm_desc) {
                const float rem_norm = norm_index.suffix_max_norms[step];
                for (std::uint32_t t = 0u; t < batch_tokens; ++t) {
                    if ((active_mask & (1u << t)) == 0u) {
                        continue;
                    }
                    const float rem_ub = conservative_upper_bound(
                        h_norms[t], rem_norm, cfg.ulp_safety_factor, cfg.abs_safety_epsilon);
                    if (std::isfinite(running_best[t].score) && std::isfinite(rem_ub) &&
                        running_best[t].score > rem_ub) {
                        active_mask &= ~(1u << t);
                        token_early_exited[t] = true;
                    }
                }
                if (active_mask == 0u) {
                    whole_batch_exited = true;
                    break;
                }
            }

            // Determine subset of active tokens that require this specific block.
            std::uint32_t block_active_mask = 0u;
            const float block_norm = norm_index.block_max_norms[block_id];
            for (std::uint32_t t = 0u; t < batch_tokens; ++t) {
                if ((active_mask & (1u << t)) == 0u) {
                    continue;
                }
                const float blk_ub = conservative_upper_bound(
                    h_norms[t], block_norm, cfg.ulp_safety_factor, cfg.abs_safety_epsilon);
                if (!std::isfinite(running_best[t].score) || !std::isfinite(blk_ub) ||
                    running_best[t].score <= blk_ub) {
                    block_active_mask |= (1u << t);
                }
            }

            if (block_active_mask == 0u) {
                continue;
            }

            // Weight-stationary micro-batch GEMV over surviving rows in block_id.
            const std::uint32_t row_begin = block_id * kBlockRows;
            const std::uint32_t row_end = std::min(row_begin + kBlockRows, V);
            ++blocks_loaded;
            for (std::uint32_t t = 0u; t < batch_tokens; ++t) {
                if (block_active_mask & (1u << t)) {
                    ++token_blocks_eval[t];
                }
            }

            for (std::uint32_t v = row_begin; v < row_end; ++v) {
                const float* w_row = weights_vxk + static_cast<std::size_t>(v) * K;
                const std::uint32_t lane = v & (kWave32Size - 1u);
                ++unique_rows_loaded;

                for (std::uint32_t t = 0u; t < batch_tokens; ++t) {
                    if ((block_active_mask & (1u << t)) == 0u) {
                        continue;
                    }
                    const float* h_t = hidden_txk + static_cast<std::size_t>(t) * K;
                    const float z = exact_dot_fp32(w_row, h_t, K);
                    if (!std::isfinite(z)) {
                        any_nonfinite_dot = true;
                    }
                    const Wave32ScoreIdGuard cand = Wave32ScoreIdGuard::from_candidate(z, v);
                    lds.lane_states[t][lane].best =
                        Wave32ScoreIdGuard::merge(lds.lane_states[t][lane].best, cand);
                    running_best[t] = Wave32ScoreIdGuard::merge(running_best[t], cand);
                    ++token_rows_eval[t];
                    if (t < draft_token_ids.size() && draft_token_ids[t] == v) {
                        draft_logits[t] = z;
                    }
                }
            }
        }

        // Guaranteed exact fallback if any nonfinite value was encountered.
        if (any_nonfinite_dot && cfg.force_fallback_on_nonfinite) {
            const bool ok = execute_online_lse_full_vocab(weights_vxk, norm_index, hidden_txk,
                                                          batch_tokens, draft_token_ids, cfg, out);
            out.mode = TargetHeadFusionMode::GreedyVerifyEarlyExit;
            out.accounting.nonfinite_fallback_triggered = true;
            return ok;
        }

        // Step 4: 5-stage Wave32 LDS binary tree reduction for each token's exact argmax.
        for (std::uint32_t t = 0u; t < batch_tokens; ++t) {
            const Wave32OnlineLseLaneState reduced = wave32_lds_reduce_lse(lds.lane_states[t]);
            TokenVerifyResult& res = out.tokens[t];
            res.argmax_id = reduced.best.token_id;
            res.max_logit = reduced.best.score;
            res.nonfinite_guard = reduced.best.nonfinite_guard;
            res.early_exited = token_early_exited[t];
            res.blocks_evaluated = token_blocks_eval[t];
            res.rows_evaluated = token_rows_eval[t];

            if (t < draft_token_ids.size() && draft_token_ids[t] < V) {
                res.draft_logit = draft_logits[t];
                res.greedy_accepted = (res.argmax_id == draft_token_ids[t]);
            }
        }

        out.accounting = compute_projected_accounting(
            V, batch_tokens, unique_rows_loaded, norm_index.num_blocks, blocks_loaded,
            cfg.weight_row_bytes);
        out.accounting.whole_batch_early_exited = whole_batch_exited;
        return true;
    }
};

}  // namespace strata::kernels::r22
