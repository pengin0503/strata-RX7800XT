#pragma once
// ============================================================================
// Strata 0.2.36 / 0.2.36.1 Port — Deterministic 11+11+10 Radix Top-K &
//                                 Safe Non-Finite Logit Guard (Track D)
//
// Ported from upstream Niko1221/Strata:
//   - Commit 04fead52f0d02db8fd803fd8061823343f2bc03d (0.2.36.1 hotfix):
//       safe non-finite logit guarding in ncx_sample (finite fallback -1e30f,
//       sum/tot > 0 && isfinite guards).
//   - Commit ab713866af7a2bbdc56b9a0d013acdfd663c89a7 (0.2.36):
//       deterministic 11+11+10-bit MSB-first radix top-k (2048/2048/1024 bins,
//       verified through 512K-1M context, deterministic lowest-index tie-break).
//
// Target: pengin0503/strata-RX7800XT (RDNA3 gfx1101, 64 KiB LDS, 0 spill).
// Histogram memory: (2048 + 1024) * 4 B = 12 KiB <= 16 KiB (single reused
// buffer needs only 2048 * 4 B = 8 KiB).
// ============================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace strata::glimmer {

// ============================================================================
// Constants
// ============================================================================
inline constexpr uint32_t kRadixPass0Bits = 11U;
inline constexpr uint32_t kRadixPass1Bits = 11U;
inline constexpr uint32_t kRadixPass2Bits = 10U;

inline constexpr uint32_t kRadixPass0Shift = 21U;
inline constexpr uint32_t kRadixPass1Shift = 10U;
inline constexpr uint32_t kRadixPass2Shift = 0U;

inline constexpr uint32_t kRadixPass0Bins = 1U << kRadixPass0Bits;  // 2048
inline constexpr uint32_t kRadixPass1Bins = 1U << kRadixPass1Bits;  // 2048
inline constexpr uint32_t kRadixPass2Bins = 1U << kRadixPass2Bits;  // 1024

inline constexpr uint32_t kRadixHistBytesTotal =
    (kRadixPass0Bins + kRadixPass2Bins) * sizeof(uint32_t);  // 12,288 B <= 16 KiB
inline constexpr uint32_t kRadixHistBytesReused =
    kRadixPass0Bins * sizeof(uint32_t);  // 8,192 B

static_assert(kRadixPass0Bits + kRadixPass1Bits + kRadixPass2Bits == 32U,
              "Radix passes must partition all 32 bits");
static_assert(kRadixPass0Shift == kRadixPass1Bits + kRadixPass2Bits,
              "Pass 0 shift mismatch");
static_assert(kRadixPass1Shift == kRadixPass2Bits,
              "Pass 1 shift mismatch");
static_assert(kRadixPass2Shift == 0U,
              "Pass 2 shift mismatch");
static_assert(kRadixHistBytesTotal <= 16384U,
              "Combined histogram memory must fit in <= 16 KiB LDS");

// Strata 0.2.36.1 safe non-finite logit replacement floor (matches ncx_sample).
inline constexpr float kSafeNonFiniteLogitFloor = -1e30f;

// ============================================================================
// IEEE-754 Order-Preserving Bijection with Non-Finite Sanitization
// ============================================================================

/// Maps a 32-bit float to a monotonically ordered uint32_t key:
///   for all finite a, b: a < b  <=>  float_to_ordered_u32(a) < float_to_ordered_u32(b)
///   and -0.0f / +0.0f both canonicalize to 0x80000000u (+0.0f).
/// Any non-finite value (NaN, +Inf, -Inf) is sanitized to -FLT_MAX so top-k
/// selection and top-p/min-p normalization never propagate NaN or Inf.
inline uint32_t float_to_ordered_u32(float x) noexcept {
    // Wave s11p38: single-memcpy bit-level finiteness + -0.0f canonicalization.
    uint32_t u = 0U;
    std::memcpy(&u, &x, sizeof(u));
    if ((u & 0x7F800000U) == 0x7F800000U) {
        constexpr uint32_t kNegFltMaxBits = 0xFF7FFFFFU;  // -FLT_MAX
        u = kNegFltMaxBits;
    } else if ((u & 0x7FFFFFFFU) == 0U) {
        u = 0U;  // Canonicalize -0.0f to +0.0f for strict tie-breaking.
    }
    return (u & 0x80000000U) ? ~u : (u ^ 0x80000000U);
}

/// Inverse of float_to_ordered_u32: maps an ordered uint32_t key back to a
/// finite IEEE-754 float (non-finite bit patterns decode to -FLT_MAX).
inline float ordered_u32_to_float(uint32_t k) noexcept {
    const uint32_t u = (k & 0x80000000U) ? (k ^ 0x80000000U) : ~k;
    float x = 0.0f;
    std::memcpy(&x, &u, sizeof(x));
    if (!std::isfinite(x)) {
        return -std::numeric_limits<float>::max();
    }
    return x;
}

// ============================================================================
// Non-Finite Logit Sanitizer (Strata 0.2.36.1 Hotfix)
// ============================================================================

/// Replaces all non-finite entries (NaN, +Inf, -Inf) in logits[0..vocab_size)
/// with kSafeNonFiniteLogitFloor (-1e30f). If *every* logit is non-finite,
/// resets the entire array to 0.0f (uniform safe fallback) so sampling always
/// produces a valid finite probability distribution.
/// Returns the number of non-finite logits sanitized.
inline size_t sanitize_logits_inplace(float* logits, size_t vocab_size) noexcept {
    if (logits == nullptr || vocab_size == 0U) {
        return 0U;
    }
    size_t sanitized = 0U;
    for (size_t i = 0U; i < vocab_size; ++i) {
        if (!std::isfinite(logits[i])) {
            logits[i] = kSafeNonFiniteLogitFloor;
            ++sanitized;
        }
    }
    if (sanitized == vocab_size) {
        std::fill_n(logits, vocab_size, 0.0f);
    }
    return sanitized;
}

// ============================================================================
// Deterministic 11+11+10 Radix Top-K Selection (Strata 0.2.36)
// ============================================================================

/// Selects the top-k elements from scores[0..n) using an exact 3-pass
/// MSB-first 11+11+10-bit radix descent (histogram bins: 2048, 2048, 1024).
///
/// Properties:
///   - Non-finite inputs (NaN, +Inf, -Inf) are sanitized via float_to_ordered_u32
///     to -FLT_MAX and cannot hijack top-k.
///   - Tie-breaking is strictly deterministic: higher ordered_key wins; on equal
///     key, lowest index wins.
///   - Output arrays out_indices[0..out_k) and (if non-null) out_values[0..out_k)
///     are emitted in canonical (ordered_key desc, index asc) order, matching
///     std::stable_sort over the entire input bit-for-bit.
///   - Handles large vocabularies and long contexts (e.g. V=202035, V=248320,
///     n=524288, n=1048576) with O(n) selection work and 8 KiB histogram.
///
/// Returns the number of elements written: out_k = min(k, n).
inline uint32_t deterministic_radix_topk_11_11_10(const float* scores,
                                                  uint32_t n,
                                                  uint32_t k,
                                                  uint32_t* out_indices,
                                                  float* out_values,
                                                  size_t* out_sanitized_count = nullptr) {
    if (scores == nullptr || out_indices == nullptr || n == 0U || k == 0U) {
        return 0U;
    }
    const uint32_t out_k = (k < n) ? k : n;

    struct RadixPass {
        uint32_t bits;
        uint32_t shift;
        uint32_t bins;
        uint32_t mask;
    };
    constexpr std::array<RadixPass, 3> kPasses = {{
        {kRadixPass0Bits, kRadixPass0Shift, kRadixPass0Bins, kRadixPass0Bins - 1U},
        {kRadixPass1Bits, kRadixPass1Shift, kRadixPass1Bins, kRadixPass1Bins - 1U},
        {kRadixPass2Bits, kRadixPass2Shift, kRadixPass2Bins, kRadixPass2Bins - 1U},
    }};

    std::array<uint32_t, kRadixPass0Bins> hist{};
    uint32_t prefix = 0U;
    uint32_t prefix_mask = 0U;
    uint32_t remaining = out_k;

    size_t nonfinite_count = 0U;
    for (size_t pass_idx = 0U; pass_idx < kPasses.size(); ++pass_idx) {
        const RadixPass& pass = kPasses[pass_idx];
        std::fill_n(hist.data(), pass.bins, 0U);
        if (pass_idx == 0U && out_sanitized_count != nullptr) {
            for (uint32_t i = 0U; i < n; ++i) {
                uint32_t raw_u = 0U;
                std::memcpy(&raw_u, &scores[i], sizeof(raw_u));
                const bool is_nonfin = (raw_u & 0x7F800000U) == 0x7F800000U;
                nonfinite_count += static_cast<size_t>(is_nonfin);
                const uint32_t key = float_to_ordered_u32(scores[i]);
                const uint32_t bin = (key >> pass.shift) & pass.mask;
                ++hist[bin];
            }
            *out_sanitized_count = nonfinite_count;
            if (nonfinite_count == static_cast<size_t>(n)) {
                for (uint32_t i = 0U; i < out_k; ++i) {
                    out_indices[i] = i;
                    if (out_values != nullptr) out_values[i] = 0.0f;
                }
                return out_k;
            }
        } else {
            for (uint32_t i = 0U; i < n; ++i) {
                const uint32_t key = float_to_ordered_u32(scores[i]);
                if ((key & prefix_mask) == prefix) {
                    const uint32_t bin = (key >> pass.shift) & pass.mask;
                    ++hist[bin];
                }
            }
        }

        uint32_t chosen_bin = 0U;
        for (int32_t b = static_cast<int32_t>(pass.bins) - 1; b >= 0; --b) {
            const uint32_t c = hist[static_cast<size_t>(b)];
            if (remaining > c) {
                remaining -= c;
            } else {
                chosen_bin = static_cast<uint32_t>(b);
                break;
            }
        }

        prefix |= (chosen_bin << pass.shift);
        prefix_mask |= (pass.mask << pass.shift);
    }

    const uint32_t thr_key = prefix;
    const uint32_t n_eq_need = remaining;

    struct Candidate {
        uint32_t key;
        uint32_t idx;
        float val;
    };
    std::vector<Candidate> selected;
    selected.reserve(out_k);

    uint32_t eq_taken = 0U;
    for (uint32_t i = 0U; i < n; ++i) {
        const uint32_t key = float_to_ordered_u32(scores[i]);
        if (key > thr_key) {
            selected.push_back(Candidate{key, i, ordered_u32_to_float(key)});
        } else if (key == thr_key && eq_taken < n_eq_need) {
            selected.push_back(Candidate{key, i, ordered_u32_to_float(key)});
            ++eq_taken;
        }
    }

    // Strict total order: (ordered_key desc, index asc).
    std::sort(selected.begin(), selected.end(), [](const Candidate& a, const Candidate& b) {
        if (a.key != b.key) {
            return a.key > b.key;
        }
        return a.idx < b.idx;
    });

    const uint32_t emitted = static_cast<uint32_t>(selected.size());
    for (uint32_t i = 0U; i < emitted; ++i) {
        out_indices[i] = selected[i].idx;
        if (out_values != nullptr) {
            out_values[i] = selected[i].val;
        }
    }
    return emitted;
}

// ============================================================================
// Safe Top-K / Min-P / Top-P Normalization (Strata 0.2.36 / 0.2.36.1)
// ============================================================================

struct SafeSampleDistribution {
    std::vector<uint32_t> indices;
    std::vector<float> probs;
    size_t sanitized_count = 0U;
    bool all_nonfinite_fallback = false;
};

/// Builds a guaranteed-finite, normalized probability distribution over the
/// top-k candidates of logits[0..n).
///
/// Key guarantees:
///   - Non-finite logits (NaN, +Inf, -Inf) are sanitized without mutating input.
///     If all logits are non-finite, falls back to uniform 0.0f logits.
///   - Uses deterministic_radix_topk_11_11_10 for candidate selection with
///     strict (ordered_key desc, index asc) tie-breaking.
///   - Explicitly honors min_p == 0.0f (no candidate pruning, Strata 0.2.35/0.2.36 fix).
///   - If temperature <= 0.0f or non-finite, returns deterministic argmax (1.0f on top-1).
///   - If softmax sum or final total is non-finite or <= 0, falls back to top-1 (1.0f).
///   - Guarantees every returned probability is finite and non-negative, and the
///     probabilities sum to 1.0f (within single-precision rounding).
inline SafeSampleDistribution safe_topk_topp_normalize(const float* logits,
                                                       size_t n,
                                                       uint32_t top_k,
                                                       float top_p,
                                                       float min_p,
                                                       float temperature) {
    SafeSampleDistribution out;
    if (logits == nullptr || n == 0U ||
        n > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
        return out;
    }

    // Wave s11p34: O(n) single-pass greedy fast-path before copying/3-pass radix top-k.
    if (!std::isfinite(temperature) || temperature <= 0.0f || top_k == 1U) {
        size_t sanitized = 0U;
        uint32_t best_idx = 0U;
        constexpr float kNonFiniteFloor = -std::numeric_limits<float>::max();
        float best_val = kNonFiniteFloor;
        bool has_best = false;
        for (size_t i = 0U; i < n; ++i) {
            float v = logits[i];
            if (!std::isfinite(v)) {
                ++sanitized;
                v = kNonFiniteFloor;
            }
            if (!has_best || v > best_val) {
                best_val = v;
                best_idx = static_cast<uint32_t>(i);
                has_best = true;
            }
        }
        out.sanitized_count = sanitized;
        out.all_nonfinite_fallback = (sanitized == n);
        out.indices.assign(1U, best_idx);
        out.probs.assign(1U, 1.0f);
        return out;
    }

    // Wave 6: fuse non-finite count into radix pass 0 (eliminates extra full-vocab O(V) pass).
    const uint32_t n32 = static_cast<uint32_t>(n);
    const uint32_t k = (top_k == 0U || top_k > n32) ? n32 : top_k;
    out.indices.resize(k);
    std::vector<float> cand_vals(k);
    size_t sanitized = 0U;
    const uint32_t m = deterministic_radix_topk_11_11_10(
        logits, n32, k, out.indices.data(), cand_vals.data(), &sanitized);
    out.sanitized_count = sanitized;
    out.all_nonfinite_fallback = (sanitized == n);
    if (!out.all_nonfinite_fallback && sanitized > 0U) {
        for (uint32_t i = 0U; i < m; ++i) {
            if (!std::isfinite(logits[out.indices[i]])) {
                cand_vals[i] = -std::numeric_limits<float>::max();
            }
        }
    }
    out.indices.resize(m);
    cand_vals.resize(m);

    if (m == 0U) {
        return out;
    }

    if (m == 1U) {
        out.indices.resize(1U);
        out.probs.assign(1U, 1.0f);
        return out;
    }

    const double inv_temp = 1.0 / static_cast<double>(temperature);
    const double mx = static_cast<double>(cand_vals[0]);
    std::vector<double> p(m, 0.0);
    double sum = 0.0;
    for (uint32_t i = 0U; i < m; ++i) {
        const double w = std::exp((static_cast<double>(cand_vals[i]) - mx) * inv_temp);
        p[i] = std::isfinite(w) && w >= 0.0 ? w : 0.0;
        sum += p[i];
    }
    if (!(sum > 0.0) || !std::isfinite(sum)) {
        out.indices.resize(1U);
        out.probs.assign(1U, 1.0f);
        return out;
    }
    for (double& v : p) {
        v /= sum;
    }

    // Explicitly honor min_p == 0.0f: only prune when min_p is finite and strictly > 0.
    uint32_t keep = m;
    if (std::isfinite(min_p) && min_p > 0.0f) {
        const double thresh = static_cast<double>(min_p) * p[0];
        for (uint32_t i = 0U; i < m; ++i) {
            if (p[i] < thresh) {
                keep = (i == 0U) ? 1U : i;
                break;
            }
        }
    }

    // Nucleus top-p truncation (always retain at least 1 candidate).
    if (std::isfinite(top_p) && top_p > 0.0f && top_p < 1.0f) {
        double cum = 0.0;
        for (uint32_t i = 0U; i < keep; ++i) {
            cum += p[i];
            if (cum >= static_cast<double>(top_p)) {
                keep = i + 1U;
                break;
            }
        }
    }

    double tot = 0.0;
    for (uint32_t i = 0U; i < keep; ++i) {
        tot += p[i];
    }
    if (!(tot > 0.0) || !std::isfinite(tot)) {
        out.indices.resize(1U);
        out.probs.assign(1U, 1.0f);
        return out;
    }

    out.indices.resize(keep);
    out.probs.resize(keep);
    float fsum = 0.0f;
    for (uint32_t i = 0U; i < keep; ++i) {
        const float pf = static_cast<float>(p[i] / tot);
        out.probs[i] = (std::isfinite(pf) && pf >= 0.0f) ? pf : 0.0f;
        fsum += out.probs[i];
    }
    if (keep > 0U && std::isfinite(fsum) && fsum > 0.0f) {
        const float diff = 1.0f - fsum;
        if (out.probs[0] + diff >= 0.0f && std::isfinite(out.probs[0] + diff)) {
            out.probs[0] += diff;
        }
    } else {
        out.indices.resize(1U);
        out.probs.assign(1U, 1.0f);
    }
    return out;
}

}  // namespace strata::glimmer
