#pragma once

// R20 Lane 02: Two-Level Hierarchical Cauchy-Schwarz Upper-Bound Pruner
// Target: Output Head Q6_K (248,320 x 2,048 = 417,177,600 B; + final HC = 425,566,208 B/token)
// Hardware: AMD Radeon RX 7800 XT (gfx1101, Wave32, 64 MiB MALL, 624 GB/s GDDR6, ROCm 10.2)
// Track A Exact: Delta-KLD = 0.0 (mathematically exact greedy argmax with conservative FP32 ULP margin)
//
// Hard invariants enforced:
//   - ZERO `static-const env reads`
//   - ZERO raw `raw env integer parsing`
//   - ZERO DPP `unchecked DPP bound_ctrl` hazards
//   - Default-OFF explicit config struct until physical RX 7800 XT A/B passes

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

namespace strata::kernels::r20 {

// ============================================================================
// Target Q6_K Output Head & Hierarchy Constants
// ============================================================================

inline constexpr std::uint32_t kTargetVocabSize = 248320u;
inline constexpr std::uint32_t kTargetHiddenDim = 2048u;
inline constexpr std::uint32_t kQ6KBlockElems = 256u;
inline constexpr std::uint32_t kQ6KBlockBytes = 210u;
inline constexpr std::uint64_t kQ6KRowBytes =
    (static_cast<std::uint64_t>(kTargetHiddenDim) / kQ6KBlockElems) * kQ6KBlockBytes;  // 1,680 B
inline constexpr std::uint64_t kQ6KHeadBytes =
    static_cast<std::uint64_t>(kTargetVocabSize) * kQ6KRowBytes;  // 417,177,600 B

inline constexpr std::uint32_t kSuperblockRows = 1024u;  // Level 1: ceil(248320 / 1024) = 243 norms (972 B)
inline constexpr std::uint32_t kBlockRows = 256u;        // Level 2: ceil(248320 / 256)  = 970 norms (3,880 B)
inline constexpr std::uint32_t kBlocksPerSuperblock = kSuperblockRows / kBlockRows;  // 4

inline constexpr std::uint32_t kWaveSize = 32u;
inline constexpr std::uint32_t kNonfiniteStripes = 16u;
inline constexpr std::uint32_t kMaxWarmStartCandidates = 32u;

inline constexpr std::uint32_t kTargetSuperblocks =
    (kTargetVocabSize + kSuperblockRows - 1u) / kSuperblockRows;  // 243
inline constexpr std::uint32_t kTargetBlocks =
    (kTargetVocabSize + kBlockRows - 1u) / kBlockRows;            // 970
inline constexpr std::size_t kTargetSuperblockNormBytes =
    static_cast<std::size_t>(kTargetSuperblocks) * sizeof(float);  // 972 B
inline constexpr std::size_t kTargetBlockNormBytes =
    static_cast<std::size_t>(kTargetBlocks) * sizeof(float);       // 3,880 B
inline constexpr std::size_t kTargetTotalMetadataBytes =
    kTargetSuperblockNormBytes + kTargetBlockNormBytes;            // 4,852 B

static_assert(kQ6KHeadBytes == 417177600ull, "Expected 417,177,600 B for Q6_K output head");
static_assert(kTargetSuperblocks == 243u, "Expected 243 superblocks");
static_assert(kTargetBlocks == 970u, "Expected 970 blocks");
static_assert(kTargetSuperblockNormBytes == 972u, "Expected 972 B superblock norms");
static_assert(kTargetBlockNormBytes == 3880u, "Expected 3,880 B block norms");
static_assert(kTargetTotalMetadataBytes == 4852u, "Expected 4,852 B total metadata");

// ============================================================================
// Wave32 LDS-Aligned Reduction Record (16-Stripe Nonfinite Guard Contract)
// ============================================================================

struct alignas(16) ScoreIdGuard {
    float score = -std::numeric_limits<float>::infinity();
    std::uint32_t token_id = std::numeric_limits<std::uint32_t>::max();
    std::uint32_t nonfinite_guard = 0u;  // Sticky OR across Wave32 lanes & 16 stripes
    std::uint32_t stripe_mask = 0u;      // Participating stripe bitmask (lower 16 bits)

    static constexpr ScoreIdGuard identity() noexcept {
        return ScoreIdGuard{
            -std::numeric_limits<float>::infinity(),
            std::numeric_limits<std::uint32_t>::max(),
            0u,
            0u,
        };
    }

    static inline ScoreIdGuard from_candidate(float score,
                                              std::uint32_t token_id,
                                              std::uint32_t stripe_idx = 0u) noexcept {
        const bool finite = std::isfinite(score);
        const std::uint32_t mask = 1u << (stripe_idx & (kNonfiniteStripes - 1u));
        return ScoreIdGuard{
            score,
            token_id,
            finite ? 0u : 1u,
            mask,
        };
    }

    // Deterministic associative & commutative merge matching Strata's exact greedy
    // argmax contract:
    //   1. Sticky nonfinite_guard OR across all lanes and 16 stripes.
    //   2. Finite / +/-Inf score beats NaN; if both NaN, lowest token_id wins.
    //   3. Higher score wins; exact ties break strictly by lowest token_id.
    static inline ScoreIdGuard merge(const ScoreIdGuard& a, const ScoreIdGuard& b) noexcept {
        const std::uint32_t guard = a.nonfinite_guard | b.nonfinite_guard;
        const std::uint32_t mask = a.stripe_mask | b.stripe_mask;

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
            // Exact tie: strictly lowest token_id wins.
            pick_a = (a.token_id <= b.token_id);
        }

        const ScoreIdGuard& winner = pick_a ? a : b;
        return ScoreIdGuard{winner.score, winner.token_id, guard, mask};
    }
};

static_assert(sizeof(ScoreIdGuard) == 16u, "ScoreIdGuard must be 16 bytes");
static_assert(alignof(ScoreIdGuard) == 16u, "ScoreIdGuard must be 16-byte LDS aligned");

// Host-verifiable Wave32 tree reduction (models LDS/ds_bpermute tree without DPP unchecked DPP bound_ctrl).
inline ScoreIdGuard wave32_reduce_argmax(const std::array<ScoreIdGuard, kWaveSize>& lanes) noexcept {
    std::array<ScoreIdGuard, kWaveSize> buf = lanes;
    for (std::uint32_t stride = kWaveSize / 2u; stride > 0u; stride >>= 1u) {
        for (std::uint32_t i = 0u; i < stride; ++i) {
            buf[i] = ScoreIdGuard::merge(buf[i], buf[i + stride]);
        }
    }
    return buf[0];
}

// 16-stripe final reduction matching Strata's 16-stripe nonfinite guard contract.
inline ScoreIdGuard reduce_16_stripes(
    const std::array<ScoreIdGuard, kNonfiniteStripes>& stripes) noexcept {
    ScoreIdGuard acc = ScoreIdGuard::identity();
    for (std::uint32_t s = 0u; s < kNonfiniteStripes; ++s) {
        acc = ScoreIdGuard::merge(acc, stripes[s]);
    }
    return acc;
}

// ============================================================================
// Explicit Default-OFF Configuration & Telemetry
// ============================================================================

struct HeadNormPruneConfig {
    // Default-OFF invariant: must be explicitly enabled by caller / A/B switch.
    bool enabled = false;

    // Conservative FP32 ULP safety multiplier for K=2048 dot products:
    //   gamma_2048 = (2048 * 2^-24) / (1 - 2048 * 2^-24) ~= 1.221e-4.
    // Default 1.0005f provides >4x margin over worst-case FP32 accumulation rounding.
    float ulp_safety_factor = 1.0005f;

    // Conservative additive safety margin to guard subnormal/near-zero regimes.
    float abs_safety_epsilon = 1.0e-5f;

    // Hierarchical pruning controls.
    bool enable_superblock_prune = true;
    bool enable_block_prune = true;

    // Inject MTP draft / prior top candidates before scanning blocks to raise lower bound.
    bool enable_mtp_warm_start = true;

    // Guaranteed fallback to full unpruned scan if any nonfinite value is encountered.
    bool force_fallback_on_nonfinite = true;
};

struct HeadNormPruneStats {
    ScoreIdGuard best = ScoreIdGuard::identity();
    std::uint32_t total_superblocks = 0u;
    std::uint32_t skipped_superblocks = 0u;
    std::uint32_t total_blocks = 0u;
    std::uint32_t skipped_blocks = 0u;
    std::uint32_t evaluated_rows = 0u;
    std::uint32_t warm_start_evaluated = 0u;
    bool nonfinite_fallback = false;
    bool pruning_active = false;

    double block_skip_rate() const noexcept {
        if (total_blocks == 0u) {
            return 0.0;
        }
        return static_cast<double>(skipped_blocks) / static_cast<double>(total_blocks);
    }

    double superblock_skip_rate() const noexcept {
        if (total_superblocks == 0u) {
            return 0.0;
        }
        return static_cast<double>(skipped_superblocks) / static_cast<double>(total_superblocks);
    }
};

// ============================================================================
// Two-Level Hierarchical Norm Metadata Table
// ============================================================================

struct HeadNormTable {
    std::uint32_t vocab_size = 0u;
    std::uint32_t hidden_dim = 0u;
    std::uint32_t num_superblocks = 0u;
    std::uint32_t num_blocks = 0u;

    // Level 1: max_{v in superblock s} ||w_v||_2 (upward-rounded FP32)
    std::vector<float> superblock_max_norms;

    // Level 2: max_{v in block b} ||w_v||_2 (upward-rounded FP32)
    std::vector<float> block_max_norms;

    std::size_t metadata_bytes() const noexcept {
        return (superblock_max_norms.size() + block_max_norms.size()) * sizeof(float);
    }

    bool valid() const noexcept {
        return vocab_size > 0u && hidden_dim > 0u &&
               superblock_max_norms.size() == num_superblocks &&
               block_max_norms.size() == num_blocks;
    }

    // Build table from precomputed per-row L2 norms (e.g., extracted once at Q6_K load time).
    static HeadNormTable build_from_row_norms(std::span<const float> row_norms,
                                              std::uint32_t hidden_dim) {
        HeadNormTable table;
        table.vocab_size = static_cast<std::uint32_t>(row_norms.size());
        table.hidden_dim = hidden_dim;
        table.num_blocks = (table.vocab_size + kBlockRows - 1u) / kBlockRows;
        table.num_superblocks = (table.vocab_size + kSuperblockRows - 1u) / kSuperblockRows;
        table.block_max_norms.assign(table.num_blocks, 0.0f);
        table.superblock_max_norms.assign(table.num_superblocks, 0.0f);

        for (std::uint32_t b = 0u; b < table.num_blocks; ++b) {
            const std::uint32_t row_begin = b * kBlockRows;
            const std::uint32_t row_end = std::min(row_begin + kBlockRows, table.vocab_size);
            float max_norm = 0.0f;
            bool nonfinite = false;
            for (std::uint32_t r = row_begin; r < row_end; ++r) {
                const float n = row_norms[r];
                if (!std::isfinite(n) || n < 0.0f) {
                    nonfinite = true;
                    break;
                }
                if (n > max_norm) {
                    max_norm = n;
                }
            }
            table.block_max_norms[b] =
                nonfinite ? std::numeric_limits<float>::infinity()
                          : std::nextafter(max_norm, std::numeric_limits<float>::infinity());
        }

        for (std::uint32_t s = 0u; s < table.num_superblocks; ++s) {
            const std::uint32_t blk_begin = s * kBlocksPerSuperblock;
            const std::uint32_t blk_end = std::min(blk_begin + kBlocksPerSuperblock, table.num_blocks);
            float max_norm = 0.0f;
            bool nonfinite = false;
            for (std::uint32_t b = blk_begin; b < blk_end; ++b) {
                const float n = table.block_max_norms[b];
                if (!std::isfinite(n) || n < 0.0f) {
                    nonfinite = true;
                    break;
                }
                if (n > max_norm) {
                    max_norm = n;
                }
            }
            table.superblock_max_norms[s] =
                nonfinite ? std::numeric_limits<float>::infinity() : max_norm;
        }

        return table;
    }

    // Build table directly from a row-major FP32 weight matrix [vocab_size x hidden_dim].
    // Uses FP64 accumulation and upward rounding so stored FP32 bounds never underestimate ||w_v||_2.
    static HeadNormTable build_from_dense_f32(const float* weights,
                                              std::uint32_t vocab_size,
                                              std::uint32_t hidden_dim) {
        std::vector<float> row_norms(vocab_size, 0.0f);
        for (std::uint32_t r = 0u; r < vocab_size; ++r) {
            const float* row = weights + static_cast<std::size_t>(r) * hidden_dim;
            double sum_sq = 0.0;
            bool nonfinite = false;
            for (std::uint32_t k = 0u; k < hidden_dim; ++k) {
                const float v = row[k];
                if (!std::isfinite(v)) {
                    nonfinite = true;
                    break;
                }
                const double dv = static_cast<double>(v);
                sum_sq += dv * dv;
            }
            if (nonfinite || !std::isfinite(sum_sq)) {
                row_norms[r] = std::numeric_limits<float>::infinity();
            } else {
                const double norm_d = std::sqrt(sum_sq);
                row_norms[r] = std::isfinite(norm_d)
                                   ? std::nextafter(static_cast<float>(norm_d),
                                                    std::numeric_limits<float>::infinity())
                                   : std::numeric_limits<float>::infinity();
            }
        }
        return build_from_row_norms(row_norms, hidden_dim);
    }
};

// ============================================================================
// Internal Helpers
// ============================================================================

namespace detail {

// Compute upward-rounded L2 norm of hidden state vector x; sets out_nonfinite if any element is NaN/Inf.
inline float compute_input_l2_norm(std::span<const float> x, bool& out_nonfinite) noexcept {
    double sum_sq = 0.0;
    out_nonfinite = false;
    for (float v : x) {
        if (!std::isfinite(v)) {
            out_nonfinite = true;
            return std::numeric_limits<float>::infinity();
        }
        const double dv = static_cast<double>(v);
        sum_sq += dv * dv;
    }
    if (!std::isfinite(sum_sq)) {
        out_nonfinite = true;
        return std::numeric_limits<float>::infinity();
    }
    const double norm_d = std::sqrt(sum_sq);
    if (!std::isfinite(norm_d)) {
        out_nonfinite = true;
        return std::numeric_limits<float>::infinity();
    }
    return std::nextafter(static_cast<float>(norm_d), std::numeric_limits<float>::infinity());
}

// Conservative Cauchy-Schwarz upper bound check.
// Returns true ONLY when every row in the group is strictly guaranteed to score < best_score
// (strict `<` preserves lowest-ID tie-breaking and exact parity).
inline bool can_prune_by_upper_bound(float group_max_norm,
                                     float x_norm,
                                     float best_score,
                                     double safety_factor,
                                     double abs_eps) noexcept {
    if (!std::isfinite(group_max_norm) || group_max_norm < 0.0f) {
        return false;
    }
    if (!std::isfinite(x_norm) || x_norm < 0.0f) {
        return false;
    }
    if (!std::isfinite(best_score)) {
        return false;
    }
    // Since group_max_norm >= 0 and x_norm >= 0, upper_bound >= 0.
    // When best_score <= 0 (e.g., all-negative logits), upper_bound < best_score is always false.
    if (best_score <= 0.0f) {
        return false;
    }
    const double upper_bound =
        static_cast<double>(group_max_norm) * static_cast<double>(x_norm) * safety_factor + abs_eps;
    if (!std::isfinite(upper_bound)) {
        return false;
    }
    return upper_bound < static_cast<double>(best_score);
}

inline float dot_f32(const float* row, const float* x, std::uint32_t hidden_dim) noexcept {
    float acc = 0.0f;
    for (std::uint32_t k = 0u; k < hidden_dim; ++k) {
        acc += row[k] * x[k];
    }
    return acc;
}

}  // namespace detail

// ============================================================================
// Exact Greedy Argmax: Brute-Force Reference & Hierarchical Norm-Pruned Scan
// ============================================================================

// Exact unpruned brute-force scan using 16-stripe + Wave32 ScoreIdGuard reduction.
template <typename RowDotFn>
inline ScoreIdGuard brute_force_greedy_argmax(std::uint32_t vocab_size, RowDotFn&& row_dot) {
    std::array<ScoreIdGuard, kNonfiniteStripes> stripes;
    stripes.fill(ScoreIdGuard::identity());

    for (std::uint32_t blk_start = 0u; blk_start < vocab_size; blk_start += kWaveSize) {
        std::array<ScoreIdGuard, kWaveSize> wave_lanes;
        wave_lanes.fill(ScoreIdGuard::identity());

        const std::uint32_t count = std::min(kWaveSize, vocab_size - blk_start);
        for (std::uint32_t lane = 0u; lane < count; ++lane) {
            const std::uint32_t row = blk_start + lane;
            const std::uint32_t stripe = row & (kNonfiniteStripes - 1u);
            wave_lanes[lane] = ScoreIdGuard::from_candidate(row_dot(row), row, stripe);
        }

        const ScoreIdGuard wave_best = wave32_reduce_argmax(wave_lanes);
        const std::uint32_t stripe = (blk_start / kWaveSize) & (kNonfiniteStripes - 1u);
        stripes[stripe] = ScoreIdGuard::merge(stripes[stripe], wave_best);
    }

    return reduce_16_stripes(stripes);
}

// Two-level hierarchical Cauchy-Schwarz upper-bound pruned greedy argmax.
// Guarantees mathematically exact greedy argmax (Delta-KLD = 0.0) relative to
// `brute_force_greedy_argmax` across finite, tied, all-negative, and NaN/Inf inputs.
template <typename RowDotFn>
inline HeadNormPruneStats pruned_greedy_argmax(
    const HeadNormTable& table,
    std::span<const float> hidden_state,
    RowDotFn&& row_dot,
    const HeadNormPruneConfig& config = HeadNormPruneConfig{},
    std::span<const std::uint32_t> mtp_warm_start_ids = {}) {
    HeadNormPruneStats stats{};
    stats.total_superblocks = table.num_superblocks;
    stats.total_blocks = table.num_blocks;

    const std::uint32_t vocab_size = table.vocab_size;
    if (vocab_size == 0u || !table.valid() || hidden_state.size() != table.hidden_dim) {
        return stats;
    }

    // Default-OFF gate: when disabled, execute exact unpruned scan.
    if (!config.enabled) {
        stats.best = brute_force_greedy_argmax(vocab_size, row_dot);
        stats.evaluated_rows = vocab_size;
        stats.pruning_active = false;
        return stats;
    }

    // Clamp safety parameters so misconfiguration can never violate Delta-KLD = 0.0.
    const double safety_factor = std::max(static_cast<double>(config.ulp_safety_factor), 1.0);
    const double abs_eps = std::max(static_cast<double>(config.abs_safety_epsilon), 0.0);

    bool input_nonfinite = false;
    const float x_norm = detail::compute_input_l2_norm(hidden_state, input_nonfinite);

    if (input_nonfinite && config.force_fallback_on_nonfinite) {
        stats.nonfinite_fallback = true;
        stats.pruning_active = false;
        stats.best = brute_force_greedy_argmax(vocab_size, row_dot);
        stats.evaluated_rows = vocab_size;
        return stats;
    }

    stats.pruning_active = true;
    std::array<ScoreIdGuard, kNonfiniteStripes> stripes;
    stripes.fill(ScoreIdGuard::identity());
    ScoreIdGuard running_best = ScoreIdGuard::identity();

    // Phase 0: MTP draft warm-start candidate injection to raise the lower bound
    // before scanning superblocks/blocks.
    if (config.enable_mtp_warm_start && !mtp_warm_start_ids.empty()) {
        const std::size_t limit =
            std::min<std::size_t>(mtp_warm_start_ids.size(), kMaxWarmStartCandidates);
        for (std::size_t i = 0u; i < limit; ++i) {
            const std::uint32_t cand_id = mtp_warm_start_ids[i];
            if (cand_id >= vocab_size) {
                continue;
            }
            const float score = row_dot(cand_id);
            const std::uint32_t stripe = cand_id & (kNonfiniteStripes - 1u);
            const ScoreIdGuard rec = ScoreIdGuard::from_candidate(score, cand_id, stripe);
            stripes[stripe] = ScoreIdGuard::merge(stripes[stripe], rec);
            running_best = ScoreIdGuard::merge(running_best, rec);
            ++stats.warm_start_evaluated;
            ++stats.evaluated_rows;
        }
    }

    // If warm-start encountered any nonfinite value, immediately fall back to full unpruned scan.
    if (running_best.nonfinite_guard != 0u && config.force_fallback_on_nonfinite) {
        stats.nonfinite_fallback = true;
        stats.pruning_active = false;
        stats.skipped_superblocks = 0u;
        stats.skipped_blocks = 0u;
        stats.best = brute_force_greedy_argmax(vocab_size, row_dot);
        stats.evaluated_rows = vocab_size;
        return stats;
    }

    // Phase 1 & 2: Two-level hierarchical superblock (1024) -> block (256) scan.
    for (std::uint32_t s = 0u; s < table.num_superblocks; ++s) {
        const std::uint32_t blk_begin = s * kBlocksPerSuperblock;
        const std::uint32_t blk_end = std::min(blk_begin + kBlocksPerSuperblock, table.num_blocks);

        if (config.enable_superblock_prune &&
            detail::can_prune_by_upper_bound(table.superblock_max_norms[s],
                                             x_norm,
                                             running_best.score,
                                             safety_factor,
                                             abs_eps)) {
            ++stats.skipped_superblocks;
            stats.skipped_blocks += (blk_end - blk_begin);
            continue;
        }

        for (std::uint32_t b = blk_begin; b < blk_end; ++b) {
            if (config.enable_block_prune &&
                detail::can_prune_by_upper_bound(table.block_max_norms[b],
                                                 x_norm,
                                                 running_best.score,
                                                 safety_factor,
                                                 abs_eps)) {
                ++stats.skipped_blocks;
                continue;
            }

            // Evaluate all rows in this 256-row block via Wave32 LDS-aligned reductions.
            const std::uint32_t row_begin = b * kBlockRows;
            const std::uint32_t row_end = std::min(row_begin + kBlockRows, vocab_size);

            for (std::uint32_t w_start = row_begin; w_start < row_end; w_start += kWaveSize) {
                std::array<ScoreIdGuard, kWaveSize> wave_lanes;
                wave_lanes.fill(ScoreIdGuard::identity());

                const std::uint32_t count = std::min(kWaveSize, row_end - w_start);
                for (std::uint32_t lane = 0u; lane < count; ++lane) {
                    const std::uint32_t row = w_start + lane;
                    const std::uint32_t stripe = row & (kNonfiniteStripes - 1u);
                    wave_lanes[lane] = ScoreIdGuard::from_candidate(row_dot(row), row, stripe);
                }

                const ScoreIdGuard wave_best = wave32_reduce_argmax(wave_lanes);
                const std::uint32_t stripe = (w_start / kWaveSize) & (kNonfiniteStripes - 1u);
                stripes[stripe] = ScoreIdGuard::merge(stripes[stripe], wave_best);
                running_best = ScoreIdGuard::merge(running_best, wave_best);
                stats.evaluated_rows += count;
            }

            // Nonfinite guard tripped mid-scan: fall back to full unpruned reference scan.
            if (running_best.nonfinite_guard != 0u && config.force_fallback_on_nonfinite) {
                stats.nonfinite_fallback = true;
                stats.pruning_active = false;
                stats.skipped_superblocks = 0u;
                stats.skipped_blocks = 0u;
                stats.best = brute_force_greedy_argmax(vocab_size, row_dot);
                stats.evaluated_rows = vocab_size;
                return stats;
            }
        }
    }

    stats.best = reduce_16_stripes(stripes);
    return stats;
}

// Convenience dense FP32 overload for host verification and unit tests.
inline HeadNormPruneStats pruned_greedy_argmax_dense_f32(
    const HeadNormTable& table,
    const float* weights,
    std::span<const float> hidden_state,
    const HeadNormPruneConfig& config = HeadNormPruneConfig{},
    std::span<const std::uint32_t> mtp_warm_start_ids = {}) {
    const std::uint32_t hidden_dim = table.hidden_dim;
    const float* x_ptr = hidden_state.data();
    return pruned_greedy_argmax(
        table,
        hidden_state,
        [weights, x_ptr, hidden_dim](std::uint32_t row) noexcept {
            return detail::dot_f32(
                weights + static_cast<std::size_t>(row) * hidden_dim, x_ptr, hidden_dim);
        },
        config,
        mtp_warm_start_ids);
}

inline ScoreIdGuard brute_force_greedy_argmax_dense_f32(const float* weights,
                                                        std::uint32_t vocab_size,
                                                        std::uint32_t hidden_dim,
                                                        std::span<const float> hidden_state) {
    const float* x_ptr = hidden_state.data();
    return brute_force_greedy_argmax(vocab_size, [weights, x_ptr, hidden_dim](std::uint32_t row) noexcept {
        return detail::dot_f32(
            weights + static_cast<std::size_t>(row) * hidden_dim, x_ptr, hidden_dim);
    });
}

}  // namespace strata::kernels::r20
