#pragma once
// DeepSeek NSA (arXiv:2502.11089) 3-Branch Hardware-Aligned Sparse Attention Router.
// Targets RDNA 3 (gfx1101) Wave32 tiles (l=32, l'=64, w=512) and 64 MiB MALL.
// Dynamic env toggle STRATA_DEEPSEEK_NSA (default OFF; exact "1" enables).

#include "sota_common_primitives.hpp"
#include "strata/core/strata_opt_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

namespace strata::core {

inline constexpr const char* kEnvDeepSeekNsa = "STRATA_DEEPSEEK_NSA";

inline constexpr std::size_t kDeepSeekNsaDefaultCompressLen = 32u;     // l
inline constexpr std::size_t kDeepSeekNsaDefaultCompressStride = 16u;  // d
inline constexpr std::size_t kDeepSeekNsaDefaultSelectLen = 64u;       // l'
inline constexpr std::size_t kDeepSeekNsaDefaultTopN = 16u;            // n
inline constexpr std::size_t kDeepSeekNsaDefaultWindow = 512u;         // w
inline constexpr std::size_t kDeepSeekNsaDefaultPinInitial = 1u;
inline constexpr std::size_t kDeepSeekNsaDefaultPinLocal = 2u;

inline constexpr std::size_t kDeepSeekNsaRdna3WaveSize = sota_common::kRx7800XtWaveSize;
inline constexpr std::size_t kDeepSeekNsaRdna3CacheLineBytes = 128u;
inline constexpr std::uint64_t kDeepSeekNsaRdna3MallBytes = sota_common::kRx7800XtMallBytes;

// Dynamic env toggle: reads STRATA_DEEPSEEK_NSA on every call; exact "1" enables.
inline bool deepseek_nsa_enabled() noexcept {
    return env_flag_enabled(kEnvDeepSeekNsa);
}

struct DeepSeekNsaConfig {
    std::size_t compress_block_len = kDeepSeekNsaDefaultCompressLen;
    std::size_t compress_stride = kDeepSeekNsaDefaultCompressStride;
    std::size_t select_block_len = kDeepSeekNsaDefaultSelectLen;
    std::size_t top_n = kDeepSeekNsaDefaultTopN;
    std::size_t window = kDeepSeekNsaDefaultWindow;
    std::size_t pin_initial = kDeepSeekNsaDefaultPinInitial;
    std::size_t pin_local = kDeepSeekNsaDefaultPinLocal;

    bool is_valid() const noexcept {
        return compress_block_len > 0u && compress_stride > 0u &&
               compress_stride <= compress_block_len && select_block_len > 0u && top_n > 0u;
    }

    bool is_rdna3_wave32_aligned() const noexcept {
        return is_valid() &&
               (compress_block_len % kDeepSeekNsaRdna3WaveSize == 0u) &&
               (select_block_len % kDeepSeekNsaRdna3WaveSize == 0u) &&
               (window % kDeepSeekNsaRdna3WaveSize == 0u);
    }

    DeepSeekNsaConfig sanitized() const noexcept {
        DeepSeekNsaConfig out = *this;
        if (out.compress_block_len == 0u) out.compress_block_len = kDeepSeekNsaDefaultCompressLen;
        if (out.compress_stride == 0u) {
            out.compress_stride = std::min(kDeepSeekNsaDefaultCompressStride, out.compress_block_len);
        } else if (out.compress_stride > out.compress_block_len) {
            out.compress_stride = out.compress_block_len;
        }
        if (out.select_block_len == 0u) out.select_block_len = kDeepSeekNsaDefaultSelectLen;
        if (out.top_n == 0u) out.top_n = kDeepSeekNsaDefaultTopN;
        return out;
    }
};

struct DeepSeekNsaBlockRange {
    std::size_t block_id = 0u;
    std::size_t start_token = 0u;
    std::size_t end_token = 0u;

    std::size_t length() const noexcept {
        return (end_token > start_token) ? (end_token - start_token) : 0u;
    }
};

struct DeepSeekNsaGateWeights {
    float g_cmp = 0.0f;
    float g_slc = 0.0f;
    float g_win = 0.0f;
};

struct DeepSeekNsaSpeedupMetrics {
    std::size_t seq_len = 0u;
    std::size_t compressed_tokens = 0u;
    std::size_t selected_tokens = 0u;
    std::size_t window_tokens = 0u;
    std::size_t total_sparse_tokens = 0u;
    double token_access_reduction = 1.0;
    double decode_bandwidth_speedup = 1.0;
    std::uint64_t full_kv_bytes = 0u;
    std::uint64_t sparse_kv_bytes = 0u;
    bool fits_in_rdna3_mall = true;
};

struct DeepSeekNsaRoutePlan {
    std::size_t seq_len = 0u;
    std::size_t num_compressed_blocks = 0u;
    std::size_t num_selection_blocks = 0u;
    std::vector<std::size_t> selected_block_ids;
    std::vector<float> selection_scores;
    std::size_t window_start = 0u;
    std::size_t window_end = 0u;
    std::size_t pinned_initial_count = 0u;
    std::size_t pinned_local_count = 0u;
    bool used_sparse_routing = true;
    DeepSeekNsaSpeedupMetrics metrics{};
};

namespace nsa_detail {

inline float clamp_f64_to_f32(double v) noexcept {
    const double s = sota_common::sanitize_finite_f64(v, 0.0);
    const double max_f = static_cast<double>(std::numeric_limits<float>::max());
    return static_cast<float>(std::clamp(s, -max_f, max_f));
}

inline std::size_t sat_add_size(std::size_t a, std::size_t b) noexcept {
    const std::uint64_t sum = sota_common::saturating_add_u64(a, b);
    const std::uint64_t cap = static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max());
    return static_cast<std::size_t>(std::min(sum, cap));
}

inline std::size_t ceil_div(std::size_t num, std::size_t den) noexcept {
    return (num == 0u || den == 0u) ? 0u : (((num - 1u) / den) + 1u);
}

inline float sanitize_gate(float g) noexcept {
    if (std::isnan(g) || g <= 0.0f) return 0.0f;
    return (g >= 1.0f) ? 1.0f : g;
}

}  // namespace nsa_detail

class DeepSeekNsaRouter {
public:
    explicit DeepSeekNsaRouter(DeepSeekNsaConfig cfg = {}) noexcept
        : config_(cfg.sanitized()) {}

    const DeepSeekNsaConfig& config() const noexcept { return config_; }

    std::size_t num_compressed_blocks(std::size_t seq_len) const noexcept {
        if (seq_len == 0u) return 0u;
        if (seq_len < config_.compress_block_len) return 1u;
        return ((seq_len - config_.compress_block_len) / config_.compress_stride) + 1u;
    }

    std::size_t num_selection_blocks(std::size_t seq_len) const noexcept {
        return nsa_detail::ceil_div(seq_len, config_.select_block_len);
    }

    DeepSeekNsaBlockRange compressed_block_range(std::size_t block_id,
                                                 std::size_t seq_len) const noexcept {
        if (block_id >= num_compressed_blocks(seq_len)) return {block_id, seq_len, seq_len};
        if (seq_len < config_.compress_block_len) return {0u, 0u, seq_len};
        const std::size_t start = block_id * config_.compress_stride;
        return {block_id, start, std::min(nsa_detail::sat_add_size(start, config_.compress_block_len), seq_len)};
    }

    DeepSeekNsaBlockRange selection_block_range(std::size_t block_id,
                                                std::size_t seq_len) const noexcept {
        if (block_id >= num_selection_blocks(seq_len)) return {block_id, seq_len, seq_len};
        const std::size_t start = block_id * config_.select_block_len;
        return {block_id, start, std::min(nsa_detail::sat_add_size(start, config_.select_block_len), seq_len)};
    }

    std::pair<std::size_t, std::size_t> sliding_window_range(std::size_t seq_len) const noexcept {
        if (seq_len == 0u || config_.window == 0u) return {seq_len, seq_len};
        return {(seq_len > config_.window) ? (seq_len - config_.window) : 0u, seq_len};
    }

    // Projects Branch 1 compressed scores onto Branch 2 selection blocks via exact token-overlap.
    std::vector<float> project_compressed_scores(std::size_t seq_len,
                                                 const float* cmp_scores,
                                                 std::size_t cmp_count) const {
        const std::size_t n_slc = num_selection_blocks(seq_len);
        if (n_slc == 0u) return {};
        if (cmp_scores == nullptr || cmp_count == 0u) return std::vector<float>(n_slc, 0.0f);

        std::vector<double> accum(n_slc, 0.0);
        const std::size_t n_cmp = std::min(cmp_count, num_compressed_blocks(seq_len));
        const std::size_t l_prime = config_.select_block_len;

        for (std::size_t m = 0u; m < n_cmp; ++m) {
            const float raw = cmp_scores[m];
            if (!std::isfinite(raw) || raw <= 0.0f) continue;
            const DeepSeekNsaBlockRange cmp_r = compressed_block_range(m, seq_len);
            const std::size_t cmp_len = cmp_r.length();
            if (cmp_len == 0u) continue;

            const std::size_t j_begin = cmp_r.start_token / l_prime;
            const std::size_t j_end = std::min((cmp_r.end_token - 1u) / l_prime, n_slc - 1u);
            const double scale = static_cast<double>(raw) / static_cast<double>(cmp_len);

            for (std::size_t j = j_begin; j <= j_end; ++j) {
                const std::size_t sel_start = j * l_prime;
                const std::size_t sel_end = std::min(nsa_detail::sat_add_size(sel_start, l_prime), seq_len);
                const std::size_t ov_start = std::max(cmp_r.start_token, sel_start);
                const std::size_t ov_end = std::min(cmp_r.end_token, sel_end);
                if (ov_end > ov_start) {
                    accum[j] += static_cast<double>(ov_end - ov_start) * scale;
                }
            }
        }

        std::vector<float> projected(n_slc, 0.0f);
        for (std::size_t j = 0u; j < n_slc; ++j) {
            projected[j] = nsa_detail::clamp_f64_to_f32(accum[j]);
        }
        return projected;
    }

    std::vector<float> project_compressed_scores(std::size_t seq_len,
                                                 const std::vector<float>& cmp_scores) const {
        return project_compressed_scores(seq_len, cmp_scores.data(), cmp_scores.size());
    }

    std::vector<float> project_compressed_scores_gqa(
        std::size_t seq_len,
        const std::vector<std::vector<float>>& head_cmp_scores) const {
        const std::size_t n_slc = num_selection_blocks(seq_len);
        if (n_slc == 0u) return {};
        std::vector<double> total(n_slc, 0.0);
        for (const auto& h_scores : head_cmp_scores) {
            const std::vector<float> proj = project_compressed_scores(seq_len, h_scores);
            for (std::size_t j = 0u; j < n_slc; ++j) {
                if (std::isfinite(proj[j])) total[j] += static_cast<double>(proj[j]);
            }
        }
        std::vector<float> out(n_slc, 0.0f);
        for (std::size_t j = 0u; j < n_slc; ++j) out[j] = nsa_detail::clamp_f64_to_f32(total[j]);
        return out;
    }

    std::vector<std::size_t> select_top_blocks(std::size_t seq_len,
                                               const std::vector<float>& selection_scores) const {
        const std::size_t n_slc = num_selection_blocks(seq_len);
        if (n_slc == 0u) return {};
        const std::size_t target_n = std::min(config_.top_n, n_slc);
        if (target_n == n_slc) {
            std::vector<std::size_t> all(n_slc);
            std::iota(all.begin(), all.end(), std::size_t{0u});
            return all;
        }

        std::vector<std::uint8_t> is_pinned(n_slc, 0u);
        std::vector<std::size_t> selected;
        selected.reserve(target_n);

        const std::size_t init_cnt = std::min(config_.pin_initial, target_n);
        for (std::size_t j = 0u; j < init_cnt; ++j) {
            is_pinned[j] = 1u;
            selected.push_back(j);
        }

        const std::size_t local_cnt = std::min(config_.pin_local, target_n - selected.size());
        for (std::size_t offset = 0u; offset < local_cnt; ++offset) {
            const std::size_t j = (n_slc - 1u) - offset;
            if (!is_pinned[j]) {
                is_pinned[j] = 1u;
                selected.push_back(j);
            }
        }

        const std::size_t dynamic_slots = target_n - selected.size();
        if (dynamic_slots > 0u) {
            struct Candidate { std::size_t id; float score; };
            std::vector<Candidate> candidates;
            candidates.reserve(n_slc - selected.size());
            const float neg_inf = -std::numeric_limits<float>::infinity();

            for (std::size_t j = 0u; j < n_slc; ++j) {
                if (is_pinned[j]) continue;
                const float s = (j < selection_scores.size() && std::isfinite(selection_scores[j]))
                                    ? selection_scores[j]
                                    : neg_inf;
                candidates.push_back({j, s});
            }

            auto cmp = [](const Candidate& a, const Candidate& b) noexcept {
                return (a.score != b.score) ? (a.score > b.score) : (a.id < b.id);
            };
            if (dynamic_slots < candidates.size()) {
                std::nth_element(candidates.begin(),
                                 candidates.begin() + static_cast<std::ptrdiff_t>(dynamic_slots),
                                 candidates.end(), cmp);
                candidates.resize(dynamic_slots);
            }
            for (const auto& c : candidates) selected.push_back(c.id);
        }

        std::sort(selected.begin(), selected.end());
        selected.erase(std::unique(selected.begin(), selected.end()), selected.end());
        return selected;
    }

    DeepSeekNsaSpeedupMetrics estimate_speedup(std::size_t seq_len,
                                               std::size_t bytes_per_kv_token = 256u) const noexcept {
        DeepSeekNsaSpeedupMetrics m{};
        m.seq_len = seq_len;
        if (seq_len == 0u) return m;

        const std::size_t n_cmp = num_compressed_blocks(seq_len);
        const std::size_t n_slc = num_selection_blocks(seq_len);
        const std::size_t active_slc = std::min(config_.top_n, n_slc);

        std::size_t slc_tokens = 0u;
        if (active_slc >= n_slc) {
            slc_tokens = seq_len;
        } else if (active_slc > 0u) {
            const std::size_t last_len = seq_len - (n_slc - 1u) * config_.select_block_len;
            slc_tokens = (config_.pin_local >= 1u && config_.pin_initial < active_slc)
                             ? ((active_slc - 1u) * config_.select_block_len + last_len)
                             : std::min(seq_len, active_slc * config_.select_block_len);
        }

        const std::size_t win_tokens = std::min(seq_len, config_.window);
        const std::size_t total_sparse =
            nsa_detail::sat_add_size(nsa_detail::sat_add_size(n_cmp, slc_tokens), win_tokens);

        m.compressed_tokens = n_cmp;
        m.selected_tokens = slc_tokens;
        m.window_tokens = win_tokens;
        m.total_sparse_tokens = total_sparse;
        m.token_access_reduction = (total_sparse > 0u)
                                       ? (static_cast<double>(seq_len) / static_cast<double>(total_sparse))
                                       : 1.0;

        const std::uint64_t bpt = static_cast<std::uint64_t>(bytes_per_kv_token);
        m.full_kv_bytes = sota_common::saturating_mul_u64(static_cast<std::uint64_t>(seq_len), bpt);
        m.sparse_kv_bytes = sota_common::saturating_mul_u64(static_cast<std::uint64_t>(total_sparse), bpt);
        const bool kv_saturated = (m.full_kv_bytes == UINT64_MAX || m.sparse_kv_bytes == UINT64_MAX);
        m.decode_bandwidth_speedup = (m.sparse_kv_bytes > 0u && !kv_saturated)
                                         ? (static_cast<double>(m.full_kv_bytes) /
                                            static_cast<double>(m.sparse_kv_bytes))
                                         : m.token_access_reduction;
        m.fits_in_rdna3_mall = (m.sparse_kv_bytes <= kDeepSeekNsaRdna3MallBytes);
        return m;
    }

    DeepSeekNsaRoutePlan route(std::size_t seq_len,
                               const std::vector<float>& cmp_scores,
                               std::size_t bytes_per_kv_token = 256u) const {
        DeepSeekNsaRoutePlan plan{};
        plan.seq_len = seq_len;
        plan.num_compressed_blocks = num_compressed_blocks(seq_len);
        plan.num_selection_blocks = num_selection_blocks(seq_len);
        const auto [win_s, win_e] = sliding_window_range(seq_len);
        plan.window_start = win_s;
        plan.window_end = win_e;
        plan.used_sparse_routing = true;

        if (seq_len == 0u) {
            plan.metrics = estimate_speedup(0u, bytes_per_kv_token);
            return plan;
        }

        plan.selection_scores = project_compressed_scores(seq_len, cmp_scores);
        plan.selected_block_ids = select_top_blocks(seq_len, plan.selection_scores);

        const std::size_t target_n = std::min(config_.top_n, plan.num_selection_blocks);
        plan.pinned_initial_count = std::min(config_.pin_initial, target_n);
        plan.pinned_local_count = std::min(config_.pin_local, target_n - plan.pinned_initial_count);
        plan.metrics = estimate_speedup(seq_len, bytes_per_kv_token);
        return plan;
    }

    DeepSeekNsaRoutePlan route_if_enabled(std::size_t seq_len,
                                          const std::vector<float>& cmp_scores,
                                          std::size_t bytes_per_kv_token = 256u) const {
        if (deepseek_nsa_enabled()) return route(seq_len, cmp_scores, bytes_per_kv_token);

        DeepSeekNsaRoutePlan dense{};
        dense.seq_len = seq_len;
        dense.num_compressed_blocks = num_compressed_blocks(seq_len);
        dense.num_selection_blocks = num_selection_blocks(seq_len);
        dense.selected_block_ids.resize(dense.num_selection_blocks);
        std::iota(dense.selected_block_ids.begin(), dense.selected_block_ids.end(), std::size_t{0u});
        dense.window_end = seq_len;
        dense.used_sparse_routing = false;
        dense.metrics.seq_len = seq_len;
        dense.metrics.selected_tokens = seq_len;
        dense.metrics.window_tokens = seq_len;
        dense.metrics.total_sparse_tokens = seq_len;
        dense.metrics.full_kv_bytes = sota_common::saturating_mul_u64(
            static_cast<std::uint64_t>(seq_len), static_cast<std::uint64_t>(bytes_per_kv_token));
        dense.metrics.sparse_kv_bytes = dense.metrics.full_kv_bytes;
        dense.metrics.fits_in_rdna3_mall = (dense.metrics.full_kv_bytes <= kDeepSeekNsaRdna3MallBytes);
        return dense;
    }

    static float stable_sigmoid(float x) noexcept {
        if (std::isnan(x)) return 0.5f;
        if (x >= 0.0f) {
            if (x > 80.0f) return 1.0f;
            return static_cast<float>(1.0 / (1.0 + std::exp(-static_cast<double>(x))));
        }
        if (x < -80.0f) return 0.0f;
        const double e = std::exp(static_cast<double>(x));
        return static_cast<float>(e / (1.0 + e));
    }

    static DeepSeekNsaGateWeights sigmoid_gates(float logit_cmp,
                                                float logit_slc,
                                                float logit_win) noexcept {
        return {stable_sigmoid(logit_cmp), stable_sigmoid(logit_slc), stable_sigmoid(logit_win)};
    }

    static bool fuse_three_branch_outputs(const float* o_cmp,
                                          const float* o_slc,
                                          const float* o_win,
                                          std::size_t dim,
                                          float g_cmp,
                                          float g_slc,
                                          float g_win,
                                          float* out) noexcept {
        if (dim == 0u) return true;
        if (out == nullptr) return false;
        const double gc = static_cast<double>(nsa_detail::sanitize_gate(g_cmp));
        const double gs = static_cast<double>(nsa_detail::sanitize_gate(g_slc));
        const double gw = static_cast<double>(nsa_detail::sanitize_gate(g_win));
        for (std::size_t i = 0u; i < dim; ++i) {
            const double vc = (o_cmp != nullptr) ? static_cast<double>(sota_common::sanitize_finite_f32(o_cmp[i], 0.0f)) : 0.0;
            const double vs = (o_slc != nullptr) ? static_cast<double>(sota_common::sanitize_finite_f32(o_slc[i], 0.0f)) : 0.0;
            const double vw = (o_win != nullptr) ? static_cast<double>(sota_common::sanitize_finite_f32(o_win[i], 0.0f)) : 0.0;
            out[i] = nsa_detail::clamp_f64_to_f32(gc * vc + gs * vs + gw * vw);
        }
        return true;
    }

    static std::vector<float> fuse_three_branch_outputs(const std::vector<float>& o_cmp,
                                                        const std::vector<float>& o_slc,
                                                        const std::vector<float>& o_win,
                                                        float g_cmp,
                                                        float g_slc,
                                                        float g_win) {
        const std::size_t dim = std::max({o_cmp.size(), o_slc.size(), o_win.size()});
        if (dim == 0u) return {};
        const double gc = static_cast<double>(nsa_detail::sanitize_gate(g_cmp));
        const double gs = static_cast<double>(nsa_detail::sanitize_gate(g_slc));
        const double gw = static_cast<double>(nsa_detail::sanitize_gate(g_win));
        std::vector<float> out(dim, 0.0f);
        for (std::size_t i = 0u; i < dim; ++i) {
            const double vc = (i < o_cmp.size()) ? static_cast<double>(sota_common::sanitize_finite_f32(o_cmp[i], 0.0f)) : 0.0;
            const double vs = (i < o_slc.size()) ? static_cast<double>(sota_common::sanitize_finite_f32(o_slc[i], 0.0f)) : 0.0;
            const double vw = (i < o_win.size()) ? static_cast<double>(sota_common::sanitize_finite_f32(o_win[i], 0.0f)) : 0.0;
            out[i] = nsa_detail::clamp_f64_to_f32(gc * vc + gs * vs + gw * vw);
        }
        return out;
    }

    static std::vector<float> fuse_three_branch_outputs_from_logits(
        const std::vector<float>& o_cmp,
        const std::vector<float>& o_slc,
        const std::vector<float>& o_win,
        float logit_cmp,
        float logit_slc,
        float logit_win) {
        const DeepSeekNsaGateWeights g = sigmoid_gates(logit_cmp, logit_slc, logit_win);
        return fuse_three_branch_outputs(o_cmp, o_slc, o_win, g.g_cmp, g.g_slc, g.g_win);
    }

private:
    DeepSeekNsaConfig config_{};
};

}  // namespace strata::core
