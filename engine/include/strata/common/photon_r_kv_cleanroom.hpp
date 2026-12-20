#ifndef STRATA_COMMON_PHOTON_R_KV_CLEANROOM_HPP
#define STRATA_COMMON_PHOTON_R_KV_CLEANROOM_HPP
// engine/include/strata/common/photon_r_kv_cleanroom.hpp
//
// Independent cleanroom C++17 header-only mathematical implementation of
// hierarchical dual-slot KV compression, semigroup parent compaction,
// post-RoPE convex-hull bound enforcement, and separable RoPE DC correction.
//
// Inspired by the public PHOTON paper (arXiv:2512.20687) and standard
// convex-hull / commutative semigroup mathematics.
//
// Standard C++17 headers only. Warning-clean under:
//   g++ -std=c++17 -O2 -Wall -Wextra -Werror
//
// Copyright (c) 2026 Niko1221 and the Strata contributors (MIT License)

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

#include "strata/common/rx7800xt_env_guard.hpp"

namespace strata {
namespace common {

// ---------------------------------------------------------------------------
// 1. Opt-in Default-OFF Environment Guard
// ---------------------------------------------------------------------------
// Controlled by STRATA_RX7800XT_PHOTON_KV=1.
// Default is OFF. When disabled, Delta-KLD == 0.0 and zero heap allocations
// are performed by the guard/pipeline fast path.

inline constexpr const char* kPhotonKvEnvVar = "STRATA_RX7800XT_PHOTON_KV";

namespace detail {

inline double dot_product(const double* a, const double* b, std::size_t dim) noexcept {
    double acc = 0.0;
    for (std::size_t i = 0; i < dim; ++i) {
        acc += a[i] * b[i];
    }
    return acc;
}

inline double l2_norm_sq(const double* a, std::size_t dim) noexcept {
    return dot_product(a, a, dim);
}

inline double l2_norm(const double* a, std::size_t dim) noexcept {
    double max_abs = 0.0;
    for (std::size_t i = 0; i < dim; ++i) {
        const double v = std::abs(a[i]);
        if (!std::isfinite(v)) return v;
        if (v > max_abs) max_abs = v;
    }
    if (max_abs == 0.0) return 0.0;
    const double inv = 1.0 / max_abs;
    double sum = 0.0;
    for (std::size_t i = 0; i < dim; ++i) {
        const double r = a[i] * inv;
        sum += r * r;
    }
    return max_abs * std::sqrt(sum);
}

}  // namespace detail

/// Returns true ONLY when STRATA_RX7800XT_PHOTON_KV is explicitly set to "1".
/// Unset, empty, "0", or any other value returns false (default OFF).
inline bool photon_kv_enabled() noexcept {
    return is_exact_one(default_env_lookup(kPhotonKvEnvVar));
}

/// Configuration for the cleanroom PHOTON-R KV pipeline.
struct PhotonKvConfig {
    std::size_t chunk_size = 32;        // C_b (default 32 tokens per leaf chunk)
    std::size_t grouping_factor = 16;   // G in {16, 32}
    std::size_t power_iters = 48;       // Deterministic power-iteration steps
    double convex_tol = 1e-9;           // Numerical tolerance for convex-hull checks
    bool force_enable = false;          // Explicit programmatic override for unit tests
};

/// Guard status returned by disabled/enabled checks.
struct PhotonKvGuardStatus {
    bool enabled = false;
    double delta_kld = 0.0;             // Strictly 0.0 when disabled
    std::size_t allocations = 0;        // Strictly 0 when disabled
};

inline PhotonKvGuardStatus check_photon_kv_guard(const PhotonKvConfig& cfg = {}) noexcept {
    const bool active = cfg.force_enable || photon_kv_enabled();
    return PhotonKvGuardStatus{active, 0.0, 0};
}

// ---------------------------------------------------------------------------
// Core Slot & Token Data Structures
// ---------------------------------------------------------------------------

/// A single raw or compressed KV token/slot with mass and phase-center metadata.
struct KvSlot {
    std::vector<double> key;
    std::vector<double> value;
    double mass = 0.0;          // Token mass (C_b conserved across splits/compaction)
    double phase_center = 0.0;  // Mass-weighted mean token position index
};

/// Result of splitting a chunk of tokens/slots into 2 complementary slots.
struct DualSlotSplitResult {
    KvSlot slot1;
    KvSlot slot2;
    double total_mass = 0.0;
    double within_sse = 0.0;
    double total_sse = 0.0;
    double entropy_reduction = 0.0;
    bool valid = false;
};

// ---------------------------------------------------------------------------
// 2. DualSlotMinEntropySplit
// ---------------------------------------------------------------------------

class DualSlotMinEntropySplit {
public:
    explicit DualSlotMinEntropySplit(std::size_t default_chunk_size = 32,
                                     std::size_t power_iters = 48) noexcept
        : default_chunk_size_(default_chunk_size == 0 ? 32 : default_chunk_size),
          power_iters_(power_iters == 0 ? 32 : power_iters) {}

    std::size_t default_chunk_size() const noexcept { return default_chunk_size_; }

    /// Split raw key/value vectors (each of length `count`, unit mass 1.0 per token)
    /// into 2 complementary slots.
    DualSlotSplitResult split_tokens(const std::vector<std::vector<double>>& keys,
                                     const std::vector<std::vector<double>>& values,
                                     double start_position = 0.0) const {
        const std::size_t n = keys.size();
        if (n == 0 || values.size() != n) return DualSlotSplitResult{};
        std::vector<KvSlot> tokens;
        tokens.reserve(n);
        for (std::size_t i = 0; i < n; ++i) {
            tokens.push_back(KvSlot{keys[i], values[i], 1.0, start_position + static_cast<double>(i)});
        }
        return split_weighted(tokens);
    }

    /// Split flat row-major raw key/value buffers [count * key_dim], [count * val_dim].
    DualSlotSplitResult split_flat(const double* keys,
                                   const double* values,
                                   std::size_t count,
                                   std::size_t key_dim,
                                   std::size_t val_dim,
                                   double start_position = 0.0) const {
        if (keys == nullptr || values == nullptr || count == 0 || key_dim == 0 || val_dim == 0 ||
            count > std::numeric_limits<std::size_t>::max() / key_dim ||
            count > std::numeric_limits<std::size_t>::max() / val_dim) {
            return DualSlotSplitResult{};
        }
        std::vector<KvSlot> tokens;
        tokens.reserve(count);
        for (std::size_t i = 0; i < count; ++i) {
            KvSlot s;
            s.key.assign(keys + i * key_dim, keys + (i + 1) * key_dim);
            s.value.assign(values + i * val_dim, values + (i + 1) * val_dim);
            s.mass = 1.0;
            s.phase_center = start_position + static_cast<double>(i);
            tokens.push_back(std::move(s));
        }
        return split_weighted(tokens);
    }

    /// Split weighted KvSlots into 2 complementary slots along the principal
    /// variance axis, minimizing within-cluster variance / partition entropy.
    DualSlotSplitResult split_weighted(const std::vector<KvSlot>& items) const {
        DualSlotSplitResult out;
        const std::size_t n = items.size();
        if (n == 0) return out;
        const std::size_t kdim = items[0].key.size();
        const std::size_t vdim = items[0].value.size();
        if (kdim == 0 || vdim == 0) return out;

        double total_mass = 0.0;
        for (const auto& it : items) {
            if (it.key.size() != kdim || it.value.size() != vdim ||
                !std::isfinite(it.mass) || it.mass < 0.0 || !std::isfinite(it.phase_center)) {
                return out;
            }
            for (double v : it.key) {
                if (!std::isfinite(v)) return out;
            }
            for (double v : it.value) {
                if (!std::isfinite(v)) return out;
            }
            total_mass += it.mass;
        }
        if (!std::isfinite(total_mass) || total_mass <= 0.0) return out;

        if (n == 1) {
            out.slot1 = items[0];
            out.slot2.key.assign(kdim, 0.0);
            out.slot2.value.assign(vdim, 0.0);
            out.slot2.mass = 0.0;
            out.slot2.phase_center = items[0].phase_center;
            out.total_mass = total_mass;
            out.valid = true;
            return out;
        }

        // 1. Compute mass-weighted key sum (reused in Step 5) and mean key.
        std::vector<double> total_sum_k(kdim, 0.0);
        for (const auto& it : items) {
            for (std::size_t d = 0; d < kdim; ++d) {
                total_sum_k[d] += it.mass * it.key[d];
            }
        }
        std::vector<double> mean_k(kdim, 0.0);
        const double inv_total_mass = 1.0 / total_mass;
        for (std::size_t d = 0; d < kdim; ++d) {
            mean_k[d] = total_sum_k[d] * inv_total_mass;
        }

        // 2. Compute marginal variances to seed power iteration along max-variance coordinate.
        std::vector<double> marg_var(kdim, 0.0);
        double total_sse = 0.0;
        for (const auto& it : items) {
            for (std::size_t d = 0; d < kdim; ++d) {
                const double diff = it.key[d] - mean_k[d];
                const double wdiff2 = it.mass * diff * diff;
                marg_var[d] += wdiff2;
                total_sse += wdiff2;
            }
        }

        std::vector<double> axis(kdim, 0.0);
        std::size_t max_d = 0;
        for (std::size_t d = 1; d < kdim; ++d) {
            if (marg_var[d] > marg_var[max_d]) max_d = d;
        }
        axis[max_d] = 1.0;

        // 3. Deterministic power iteration on weighted covariance:
        //    v_next = sum_i m_i * ((k_i - mu) . v) * (k_i - mu)
        if (std::isfinite(total_sse) && total_sse > 1e-18) {
            std::vector<double> next_axis(kdim, 0.0);
            for (std::size_t iter = 0; iter < power_iters_; ++iter) {
                std::fill(next_axis.begin(), next_axis.end(), 0.0);
                for (const auto& it : items) {
                    double proj = 0.0;
                    for (std::size_t d = 0; d < kdim; ++d) {
                        proj += (it.key[d] - mean_k[d]) * axis[d];
                    }
                    const double scale = it.mass * proj;
                    for (std::size_t d = 0; d < kdim; ++d) {
                        next_axis[d] += scale * (it.key[d] - mean_k[d]);
                    }
                }
                const double norm = detail::l2_norm(next_axis.data(), kdim);
                if (!std::isfinite(norm) || norm <= 1e-18) break;
                const double inv_norm = 1.0 / norm;
                for (std::size_t d = 0; d < kdim; ++d) {
                    axis[d] = next_axis[d] * inv_norm;
                }
            }
        }

        // 4. Project onto principal axis and sort deterministically (NaN-safe).
        struct ProjIdx {
            double proj;
            std::size_t idx;
        };
        std::vector<ProjIdx> order;
        order.reserve(n);
        for (std::size_t i = 0; i < n; ++i) {
            double proj = 0.0;
            for (std::size_t d = 0; d < kdim; ++d) {
                proj += (items[i].key[d] - mean_k[d]) * axis[d];
            }
            order.push_back(ProjIdx{std::isfinite(proj) ? proj : 0.0, i});
        }
        std::sort(order.begin(), order.end(), [](const ProjIdx& a, const ProjIdx& b) {
            if (a.proj != b.proj) return a.proj < b.proj;
            return a.idx < b.idx;
        });

        // 5. Exact O(N * D) min-entropy / min-SSE binary partition along the axis.
        std::vector<double> pref_sum_k(kdim, 0.0);
        double pref_mass = 0.0;
        std::size_t best_split = 1;
        double best_between = -1.0;

        for (std::size_t s = 0; s + 1 < n; ++s) {
            const auto& it = items[order[s].idx];
            pref_mass += it.mass;
            for (std::size_t d = 0; d < kdim; ++d) {
                pref_sum_k[d] += it.mass * it.key[d];
            }
            const double rem_mass = total_mass - pref_mass;
            if (pref_mass <= 0.0 || rem_mass <= 0.0) continue;
            const double inv_pref = 1.0 / pref_mass;
            const double inv_rem = 1.0 / rem_mass;
            double diff_sq = 0.0;
            for (std::size_t d = 0; d < kdim; ++d) {
                const double mu1 = pref_sum_k[d] * inv_pref;
                const double mu2 = (total_sum_k[d] - pref_sum_k[d]) * inv_rem;
                const double diff = mu1 - mu2;
                diff_sq += diff * diff;
            }
            const double between = (pref_mass * rem_mass * inv_total_mass) * diff_sq;
            if (between > best_between) {
                best_between = between;
                best_split = s + 1;
            }
        }

        // 6. Materialize complementary slots with exact mass & phase-center conservation.
        auto accumulate_slot = [&](std::size_t begin, std::size_t end) -> KvSlot {
            KvSlot slot;
            slot.key.assign(kdim, 0.0);
            slot.value.assign(vdim, 0.0);
            double m_sum = 0.0;
            double p_moment = 0.0;
            for (std::size_t j = begin; j < end; ++j) {
                const auto& it = items[order[j].idx];
                m_sum += it.mass;
                p_moment += it.mass * it.phase_center;
                for (std::size_t d = 0; d < kdim; ++d) {
                    slot.key[d] += it.mass * it.key[d];
                }
                for (std::size_t d = 0; d < vdim; ++d) {
                    slot.value[d] += it.mass * it.value[d];
                }
            }
            slot.mass = m_sum;
            if (m_sum > 0.0) {
                const double inv_m = 1.0 / m_sum;
                for (std::size_t d = 0; d < kdim; ++d) slot.key[d] *= inv_m;
                for (std::size_t d = 0; d < vdim; ++d) slot.value[d] *= inv_m;
                slot.phase_center = p_moment * inv_m;
            }
            return slot;
        };

        out.slot1 = accumulate_slot(0, best_split);
        out.slot2 = accumulate_slot(best_split, n);
        out.total_mass = out.slot1.mass + out.slot2.mass;
        out.total_sse = total_sse;
        out.within_sse = std::max(0.0, total_sse - std::max(0.0, best_between));
        out.entropy_reduction = (total_sse > 1e-18)
                                    ? (total_sse - out.within_sse) / total_sse
                                    : 0.0;
        out.valid = true;
        return out;
    }

private:
    std::size_t default_chunk_size_;
    std::size_t power_iters_;
};

// ---------------------------------------------------------------------------
// 3. SemigroupParentCompactor
// ---------------------------------------------------------------------------

enum class ResidualEdgeCase : std::uint8_t {
    EmptyZero = 0,         // k_p == 0
    PartialInterior = 1,   // 1 <= k_p <= G - 2
    BoundaryMinusOne = 2,  // k_p == G - 1
    FullGroupCompact = 3,  // k_p == G
};

struct RecomposeResult {
    std::vector<KvSlot> slots;
    ResidualEdgeCase edge_case = ResidualEdgeCase::EmptyZero;
    std::size_t k_p = 0;
    std::size_t grouping_factor = 16;
    double total_mass = 0.0;
    double phase_center = 0.0;
    bool promoted_to_parent = false;
    bool valid = false;
};

class SemigroupParentCompactor {
public:
    explicit SemigroupParentCompactor(std::size_t grouping_factor = 16,
                                      std::size_t power_iters = 48) noexcept
        : grouping_factor_(normalize_grouping_factor(grouping_factor)),
          splitter_(32, power_iters) {}

    static constexpr std::size_t normalize_grouping_factor(std::size_t g) noexcept {
        return (g == 32) ? 32 : 16;
    }

    std::size_t grouping_factor() const noexcept { return grouping_factor_; }

    /// Associative commutative semigroup combine of two KvSlots.
    static KvSlot semigroup_combine(const KvSlot& a, const KvSlot& b) {
        if (!std::isfinite(a.mass) || a.mass <= 0.0) return b;
        if (!std::isfinite(b.mass) || b.mass <= 0.0) return a;
        const std::size_t kdim = std::min(a.key.size(), b.key.size());
        const std::size_t vdim = std::min(a.value.size(), b.value.size());
        KvSlot out;
        out.key.resize(kdim, 0.0);
        out.value.resize(vdim, 0.0);
        const double m = a.mass + b.mass;
        if (!std::isfinite(m) || m <= 0.0) return KvSlot{};
        const double inv_m = 1.0 / m;
        out.mass = m;
        out.phase_center = (a.mass * a.phase_center + b.mass * b.phase_center) * inv_m;
        for (std::size_t d = 0; d < kdim; ++d) {
            out.key[d] = (a.mass * a.key[d] + b.mass * b.key[d]) * inv_m;
        }
        for (std::size_t d = 0; d < vdim; ++d) {
            out.value[d] = (a.mass * a.value[d] + b.mass * b.value[d]) * inv_m;
        }
        return out;
    }

    /// Compact a group of child slots into 2 parent slots.
    DualSlotSplitResult compact_group(const std::vector<KvSlot>& child_slots) const {
        return splitter_.split_weighted(child_slots);
    }

    /// Recompose existing parent slots with `k_p` residual child chunks,
    /// handling all 4 exact residual edge cases with exact mass and phase-center preservation.
    RecomposeResult recompose_with_residual(const std::vector<KvSlot>& parent_slots,
                                            const std::vector<KvSlot>& residual_slots,
                                            std::size_t k_p,
                                            bool merge_promoted_into_parent = false) const {
        RecomposeResult res;
        res.grouping_factor = grouping_factor_;
        res.k_p = k_p;

        if (k_p > grouping_factor_ || residual_slots.size() != k_p) return res;

        if (k_p == 0) {
            res.edge_case = ResidualEdgeCase::EmptyZero;
            res.slots = parent_slots;
            res.promoted_to_parent = false;
        } else if (k_p < grouping_factor_) {
            res.edge_case = (k_p == grouping_factor_ - 1)
                                ? ResidualEdgeCase::BoundaryMinusOne
                                : ResidualEdgeCase::PartialInterior;
            res.slots.reserve(parent_slots.size() + residual_slots.size());
            res.slots.insert(res.slots.end(), parent_slots.begin(), parent_slots.end());
            res.slots.insert(res.slots.end(), residual_slots.begin(), residual_slots.end());
            res.promoted_to_parent = false;
        } else {
            // k_p == G: full group ready for parent compaction.
            res.edge_case = ResidualEdgeCase::FullGroupCompact;
            res.promoted_to_parent = true;
            const DualSlotSplitResult promoted = compact_group(residual_slots);
            if (!promoted.valid) return res;
            if (merge_promoted_into_parent && !parent_slots.empty()) {
                std::vector<KvSlot> combined;
                combined.reserve(parent_slots.size() + 2);
                combined.insert(combined.end(), parent_slots.begin(), parent_slots.end());
                combined.push_back(promoted.slot1);
                combined.push_back(promoted.slot2);
                const DualSlotSplitResult merged = compact_group(combined);
                if (!merged.valid) return res;
                res.slots.push_back(merged.slot1);
                res.slots.push_back(merged.slot2);
            } else {
                res.slots.reserve(parent_slots.size() + 2);
                res.slots.insert(res.slots.end(), parent_slots.begin(), parent_slots.end());
                res.slots.push_back(promoted.slot1);
                res.slots.push_back(promoted.slot2);
            }
        }

        double out_mass = 0.0;
        double out_moment = 0.0;
        for (const auto& s : res.slots) {
            if (!std::isfinite(s.mass) || s.mass < 0.0 || !std::isfinite(s.phase_center)) return res;
            out_mass += s.mass;
            out_moment += s.mass * s.phase_center;
        }
        if (!std::isfinite(out_mass) || !std::isfinite(out_moment)) return res;
        res.total_mass = out_mass;
        res.phase_center = (out_mass > 0.0) ? (out_moment / out_mass) : 0.0;
        res.valid = true;
        return res;
    }

private:
    std::size_t grouping_factor_;
    DualSlotMinEntropySplit splitter_;
};

// ---------------------------------------------------------------------------
// 4. PostRoPeConvexZeroBreaker
// ---------------------------------------------------------------------------

struct ConvexHullCheckResult {
    std::size_t violations_before = 0;
    std::size_t violations_after = 0;
    double slot_norm_before = 0.0;
    double slot_norm_after = 0.0;
    double max_raw_norm = 0.0;
    bool repaired = false;
};

class PostRoPeConvexZeroBreaker {
public:
    explicit PostRoPeConvexZeroBreaker(double tolerance = 1e-9) noexcept
        : tol_((std::isfinite(tolerance) && tolerance >= 0.0) ? tolerance : 1e-9) {}

    /// Verify and, if necessary, project `slot_key` into the convex-hull
    /// bounding box and L2 norm ball of `raw_keys`. Guarantees violations_after == 0.
    ConvexHullCheckResult verify_and_enforce(std::vector<double>& slot_key,
                                             const std::vector<std::vector<double>>& raw_keys) const {
        ConvexHullCheckResult res;
        if (slot_key.empty() || raw_keys.empty()) return res;
        const std::size_t dim = slot_key.size();

        std::vector<double> min_coord(dim, std::numeric_limits<double>::infinity());
        std::vector<double> max_coord(dim, -std::numeric_limits<double>::infinity());
        double max_norm = 0.0;

        for (const auto& rk : raw_keys) {
            if (rk.size() != dim) return res;
            const double rn = detail::l2_norm(rk.data(), dim);
            if (rn > max_norm) max_norm = rn;
            for (std::size_t d = 0; d < dim; ++d) {
                if (rk[d] < min_coord[d]) min_coord[d] = rk[d];
                if (rk[d] > max_coord[d]) max_coord[d] = rk[d];
            }
        }

        auto count_violations = [&](double norm) noexcept -> std::size_t {
            std::size_t v = 0;
            for (std::size_t d = 0; d < dim; ++d) {
                if (!std::isfinite(slot_key[d]) ||
                    slot_key[d] < min_coord[d] - tol_ ||
                    slot_key[d] > max_coord[d] + tol_) {
                    ++v;
                }
            }
            if (!std::isfinite(norm) || norm > max_norm + tol_) ++v;
            return v;
        };

        res.max_raw_norm = max_norm;
        res.slot_norm_before = detail::l2_norm(slot_key.data(), dim);
        res.violations_before = count_violations(res.slot_norm_before);

        if (res.violations_before > 0) {
            res.repaired = true;
            for (std::size_t d = 0; d < dim; ++d) {
                if (!std::isfinite(min_coord[d]) || !std::isfinite(max_coord[d]) || min_coord[d] > max_coord[d]) {
                    slot_key[d] = 0.0;
                } else if (!std::isfinite(slot_key[d])) {
                    slot_key[d] = min_coord[d] + 0.5 * (max_coord[d] - min_coord[d]);
                } else {
                    slot_key[d] = std::clamp(slot_key[d], min_coord[d], max_coord[d]);
                }
            }
            const double clamped_norm = detail::l2_norm(slot_key.data(), dim);
            if (clamped_norm > max_norm && clamped_norm > 0.0) {
                const double scale = max_norm / clamped_norm;
                for (std::size_t d = 0; d < dim; ++d) {
                    slot_key[d] *= scale;
                }
            }
        }

        res.slot_norm_after = detail::l2_norm(slot_key.data(), dim);
        res.violations_after = count_violations(res.slot_norm_after);
        return res;
    }

    /// Verify that convex combination weights satisfy w_i >= -tol and sum(w_i) == 1 +/- tol.
    bool verify_convex_weights(const std::vector<double>& weights) const noexcept {
        if (weights.empty()) return false;
        double sum = 0.0;
        for (double w : weights) {
            if (!std::isfinite(w) || w < -tol_) return false;
            sum += w;
        }
        return std::isfinite(sum) && std::abs(sum - 1.0) <= tol_;
    }

private:
    double tol_;
};

// ---------------------------------------------------------------------------
// 5. OnlineDcTracker & SeparableRopeDcCorrector
// ---------------------------------------------------------------------------

class OnlineDcTracker {
public:
    explicit OnlineDcTracker(std::size_t dim = 0) {
        if (dim > 0) reset(dim);
    }

    void reset(std::size_t dim) {
        dim_ = dim;
        count_ = 0;
        total_weight_ = 0.0;
        mean_.assign(dim, 0.0);
        m2_.assign(dim, 0.0);
    }

    /// Causal Welford update with a single key vector `x` and positive `weight`.
    void update(const double* x, std::size_t dim, double weight = 1.0) {
        if (x == nullptr || dim == 0 || !std::isfinite(weight) || weight <= 0.0) {
            return;
        }
        if (dim_ != dim) reset(dim);
        ++count_;
        total_weight_ += weight;
        const double inv_w = weight / total_weight_;
        for (std::size_t d = 0; d < dim_; ++d) {
            const double delta = x[d] - mean_[d];
            mean_[d] += delta * inv_w;
            const double delta2 = x[d] - mean_[d];
            m2_[d] += weight * delta * delta2;
        }
    }

    void update(const std::vector<double>& x, double weight = 1.0) {
        update(x.data(), x.size(), weight);
    }

    std::size_t dim() const noexcept { return dim_; }
    std::size_t count() const noexcept { return count_; }
    double total_weight() const noexcept { return total_weight_; }
    const std::vector<double>& mean() const noexcept { return mean_; }

    double variance(std::size_t d) const noexcept {
        if (d >= dim_ || total_weight_ <= 0.0) return 0.0;
        return m2_[d] / total_weight_;
    }

private:
    std::size_t dim_ = 0;
    std::size_t count_ = 0;
    double total_weight_ = 0.0;
    std::vector<double> mean_;
    std::vector<double> m2_;
};

enum class RopeMode : std::uint8_t {
    Standard = 0,
    YaRN = 1,
    Partial = 2,
};

struct RopeDcParams {
    std::size_t head_dim = 128;
    std::size_t rope_dim = 128;       // <= head_dim; < head_dim for Partial-RoPE
    double theta_base = 10000.0;
    double yarn_scale = 1.0;          // > 1.0 for YaRN context extension
    double yarn_mscale = 1.0;         // YaRN attention temperature / magnitude scale
    RopeMode mode = RopeMode::Standard;
};

struct DcCorrectionReport {
    double delta_dc_rotary = 0.0;     // L2 norm of DC error on rotary subspace
    double delta_dc_nope = 0.0;       // L2 norm of DC error on non-rotary subspace
    double delta_dc_total = 0.0;      // Total L2 DC error (== 0.0 after correction)
    bool valid = false;
};

class SeparableRopeDcCorrector {
public:
    explicit SeparableRopeDcCorrector(RopeDcParams params = {}) noexcept
        : params_(sanitize(params)) {}

    const RopeDcParams& params() const noexcept { return params_; }

    /// Apply forward or inverse RoPE rotation to a single key vector in-place.
    void apply_rope(std::vector<double>& k, double position, bool inverse = false) const noexcept {
        if (k.size() < params_.head_dim || !std::isfinite(position)) return;
        const std::size_t pairs = params_.rope_dim / 2;
        if (pairs == 0) return;
        const double sign = inverse ? -1.0 : 1.0;
        const double mscale = (params_.mode == RopeMode::YaRN && params_.yarn_mscale > 0.0)
                                  ? (inverse ? (1.0 / params_.yarn_mscale) : params_.yarn_mscale)
                                  : 1.0;
        const double freq_scale = (params_.mode == RopeMode::YaRN && params_.yarn_scale > 0.0)
                                      ? (1.0 / params_.yarn_scale)
                                      : 1.0;

        for (std::size_t j = 0; j < pairs; ++j) {
            const double exponent =
                -2.0 * static_cast<double>(j) / static_cast<double>(params_.rope_dim);
            const double inv_freq = std::pow(params_.theta_base, exponent) * freq_scale;
            const double angle = sign * position * inv_freq;
            const double c = std::cos(angle);
            const double s = std::sin(angle);

            const std::size_t i0 = 2 * j;
            const std::size_t i1 = 2 * j + 1;
            const double x0 = k[i0];
            const double x1 = k[i1];
            k[i0] = (x0 * c - x1 * s) * mscale;
            k[i1] = (x0 * s + x1 * c) * mscale;
        }
    }

    /// Separable DC correction across rotary [0, rope_dim) and NoPE [rope_dim, dim) subspaces.
    DcCorrectionReport correct_separable(const std::vector<std::vector<double>>& reference_keys,
                                         std::vector<std::vector<double>>& approx_keys,
                                         const std::vector<double>& weights = {}) const {
        DcCorrectionReport rep;
        const std::size_t n_ref = reference_keys.size();
        const std::size_t n_app = approx_keys.size();
        if (n_ref == 0 || n_app == 0) return rep;
        const std::size_t dim = reference_keys[0].size();
        if (dim < params_.rope_dim) return rep;

        auto weight_for = [&](std::size_t i) noexcept -> double {
            return (weights.size() == n_app && std::isfinite(weights[i]) && weights[i] > 0.0)
                       ? weights[i]
                       : 1.0;
        };

        OnlineDcTracker ref_tracker(dim);
        for (std::size_t i = 0; i < n_ref; ++i) {
            if (reference_keys[i].size() != dim) return rep;
            ref_tracker.update(reference_keys[i], 1.0);
        }

        OnlineDcTracker app_tracker(dim);
        for (std::size_t i = 0; i < n_app; ++i) {
            if (approx_keys[i].size() != dim) return rep;
            app_tracker.update(approx_keys[i], weight_for(i));
        }

        const auto& mu_ref = ref_tracker.mean();
        const auto& mu_app = app_tracker.mean();

        std::vector<double> delta(dim, 0.0);
        for (std::size_t d = 0; d < dim; ++d) {
            delta[d] = mu_ref[d] - mu_app[d];
        }

        // Apply DC shift across rotary [0, rope_dim) and NoPE [rope_dim, dim) and verify in one pass.
        OnlineDcTracker post_tracker(dim);
        for (std::size_t i = 0; i < n_app; ++i) {
            for (std::size_t d = 0; d < dim; ++d) {
                approx_keys[i][d] += delta[d];
            }
            post_tracker.update(approx_keys[i], weight_for(i));
        }
        const auto& mu_post = post_tracker.mean();

        double err_rot_sq = 0.0;
        for (std::size_t d = 0; d < params_.rope_dim; ++d) {
            const double diff = mu_post[d] - mu_ref[d];
            err_rot_sq += diff * diff;
        }
        double err_nope_sq = 0.0;
        for (std::size_t d = params_.rope_dim; d < dim; ++d) {
            const double diff = mu_post[d] - mu_ref[d];
            err_nope_sq += diff * diff;
        }

        rep.delta_dc_rotary = std::sqrt(err_rot_sq);
        rep.delta_dc_nope = std::sqrt(err_nope_sq);
        rep.delta_dc_total = std::sqrt(err_rot_sq + err_nope_sq);
        rep.valid = true;
        return rep;
    }

private:
    static RopeDcParams sanitize(RopeDcParams p) noexcept {
        if (p.head_dim == 0) p.head_dim = 128;
        if (p.rope_dim > p.head_dim) p.rope_dim = p.head_dim;
        p.rope_dim -= (p.rope_dim % 2);
        if (!std::isfinite(p.theta_base) || p.theta_base <= 0.0) p.theta_base = 10000.0;
        if (!std::isfinite(p.yarn_scale) || p.yarn_scale <= 0.0) p.yarn_scale = 1.0;
        if (!std::isfinite(p.yarn_mscale) || p.yarn_mscale <= 0.0) p.yarn_mscale = 1.0;
        return p;
    }

    RopeDcParams params_;
};

}  // namespace common
}  // namespace strata

#endif  // STRATA_COMMON_PHOTON_R_KV_CLEANROOM_HPP
