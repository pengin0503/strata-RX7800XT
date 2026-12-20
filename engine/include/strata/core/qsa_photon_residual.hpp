// include/strata/core/qsa_photon_residual.hpp - Opt-in PHOTON-Hopfield Zero-Drop QSA residual
// contract, RX 7800 XT 256K VRAM budget estimator, and runtime gate (Niko1221/Strata PR #8511,
// STRATA_QSA_PHOTON=1, default OFF, Delta-KLD=0.0 when off, HIP-safe).
//
// Pure C++17 header-only implementation (no CUDA/HIP/OS headers required).
#pragma once
#ifndef STRATA_CORE_QSA_PHOTON_RESIDUAL_HPP
#define STRATA_CORE_QSA_PHOTON_RESIDUAL_HPP

#include "strata/common/photon_r_kv_cleanroom.hpp"
#include "strata/common/rx7800xt_env_guard.hpp"

#include <algorithm>
#include <array>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::core {

/// PR #8511 (`q4_photon.cuh`) structural constants for q4_lite (Qwen4-35B-A3B).
inline constexpr int kQsaPhotonBlockTokens      = 64;    ///< Q4P_BLK: 64 tokens per PHOTON page (= 16 QSA 4-tok blocks)
inline constexpr int kQsaPhotonAtomsPerBlock    = 2;     ///< Q4P_M: 2 Modern Hopfield atoms per 64-token block
inline constexpr int kQsaPhotonMaxBlocks256k    = 4096;  ///< Q4P_MAX_BLKS: supports up to 262,144 tokens per layer
inline constexpr int kQsaPhotonSplits           = 32;    ///< Q4P_SPLITS: GQA-shared residual scan splits
inline constexpr int kQsaPhotonMaxNq            = 16;    ///< Q4P_MAX_NQ: max queries in a single decode/verify batch
inline constexpr float kQsaPhotonDefaultAlpha   = 1.0f;  ///< --qsa-photon-alpha default
inline constexpr int kQsaPhotonDefaultTopK      = 0;     ///< --qsa-photon-topk default (0 = model default 2048)
inline constexpr float kQsaPhotonEmptyLogWeight = -1e20f;
inline constexpr float kQsaPhotonDeadLogWeight  = -1e10f;

/// q4_lite (Qwen4-35B-A3B) QSA geometry & RX 7800 XT VRAM reference constants.
inline constexpr int kQsaPhotonQ4LiteQsaLayers  = 10;
inline constexpr int kQsaPhotonQ4LiteKvHeads    = 2;
inline constexpr int kQsaPhotonQ4LiteHeadDim    = 256;
inline constexpr int kQsaPhotonQ4LiteGqaGroup   = 8;
inline constexpr int kQsaPhotonQ4LiteDefaultTopK = 2048;
inline constexpr uint64_t kRx7800XtVramBytes    = 16ULL * 1024ULL * 1024ULL * 1024ULL;

/// Compile-time HIP build indicator (PR #8511 guards CUDA kernels behind `#if !defined(__HIPCC__)`).
inline constexpr bool qsa_photon_is_hip_build() noexcept {
#if defined(__HIPCC__)
    return true;
#else
    return false;
#endif
}

/// Strictly opt-in runtime gate (default OFF, Delta-KLD = 0.0 when off).
/// Pass an explicit env string in unit tests, or nullptr to read `STRATA_QSA_PHOTON`.
/// Delegates env lookup and exact `"1"` parsing to `strata::common`.
inline bool qsa_photon_env_enabled(const char* env_override = nullptr) noexcept {
    if (env_override != nullptr) {
        return strata::common::is_exact_one(env_override);
    }
    return strata::common::is_exact_one(
        strata::common::default_env_lookup("STRATA_QSA_PHOTON"));
}

/// Runtime configuration for PHOTON-Hopfield Zero-Drop QSA residual.
struct QsaPhotonConfig {
    bool enabled = false;                   ///< Default OFF: zero extra VRAM, stock QSA untouched (Delta-KLD = 0.0)
    float alpha = kQsaPhotonDefaultAlpha;   ///< Residual log-weight scale (> 0, default 1.0)
    int topk_override = kQsaPhotonDefaultTopK;  ///< Optional raw QSA selection clamp (0 = stock 2048)
    bool allow_hip_fallback = false;        ///< HIP-safe: keep disabled on __HIPCC__ unless explicitly opted in
    bool include_pure_buffers = false;      ///< Allocate optional PURE-mode blk_scores/top_blks buffers
};

/// Resolve effective runtime configuration from CLI flag, env gate, and HIP safety rule.
inline QsaPhotonConfig qsa_photon_resolve_config(
        bool cli_flag = false,
        float alpha = kQsaPhotonDefaultAlpha,
        int topk_override = kQsaPhotonDefaultTopK,
        const char* env_override = nullptr,
        bool is_hip_backend = qsa_photon_is_hip_build(),
        bool allow_hip_fallback = false) noexcept {
    QsaPhotonConfig cfg;
    const bool env_on = qsa_photon_env_enabled(env_override);
    cfg.enabled = (cli_flag || env_on);
    cfg.alpha = (std::isfinite(alpha) && alpha > 0.0f) ? alpha : kQsaPhotonDefaultAlpha;
    cfg.topk_override = topk_override > 0 ? topk_override : 0;
    cfg.allow_hip_fallback = allow_hip_fallback;

    // HIP-safe gate: PR #8511 compiles inline no-op stubs under __HIPCC__ so ROCm builds stay unaffected.
    if (is_hip_backend && !allow_hip_fallback) {
        cfg.enabled = false;
        cfg.topk_override = 0;
    }
    return cfg;
}

/// Compute effective QSA selection width matching `qsa.cu` (`q4_photon_topk_override()`).
/// Returns `stock_width` unchanged when PHOTON is disabled or `topk_override == 0`.
inline int64_t qsa_photon_effective_selection_width(int64_t stock_width, int64_t idx_block,
                                                    const QsaPhotonConfig& cfg) noexcept {
    if (!cfg.enabled || cfg.topk_override <= 0) {
        return stock_width;
    }
    const int64_t topk = static_cast<int64_t>(cfg.topk_override);
    const int64_t extra = (idx_block > 0) ? (idx_block - 1) : 0;
    constexpr int64_t kMaxI64 = (std::numeric_limits<int64_t>::max)();
    const int64_t w_ov = (extra > kMaxI64 - topk) ? kMaxI64 : (topk + extra);
    return (w_ov < stock_width) ? w_ov : stock_width;
}

/// Geometry specification for exact PHOTON VRAM estimation.
struct QsaPhotonVramSpec {
    int n_qsa_layers = kQsaPhotonQ4LiteQsaLayers;
    int max_context_tokens = kQsaPhotonMaxBlocks256k * kQsaPhotonBlockTokens;  // 262,144 (256K)
    int n_kv_heads = kQsaPhotonQ4LiteKvHeads;
    int head_dim = kQsaPhotonQ4LiteHeadDim;
    int gqa_group = kQsaPhotonQ4LiteGqaGroup;
    int block_tokens = kQsaPhotonBlockTokens;
    int m_atoms = kQsaPhotonAtomsPerBlock;
    int splits = kQsaPhotonSplits;
    int max_nq = kQsaPhotonMaxNq;
    bool include_pure_buffers = false;  ///< false: residual-only (~241.25 MiB); true: PR #8511 full alloc (~246.25 MiB)
};

/// Exact byte-level VRAM breakdown for PHOTON Hopfield banks across all QSA layers.
struct QsaPhotonVramEstimate {
    uint64_t max_blocks = 0;
    uint64_t ak_bytes = 0;            ///< fp16 atom keys per layer
    uint64_t av_bytes = 0;            ///< fp16 atom values per layer
    uint64_t alw_bytes = 0;           ///< fp32 atom log-weights per layer
    uint64_t d_built_bytes = 0;       ///< int32 built-block counter per layer
    uint64_t atom_acc_bytes = 0;      ///< fp32 split accumulators per layer
    uint64_t atom_m_bytes = 0;        ///< fp32 split running maxima per layer
    uint64_t atom_l_bytes = 0;        ///< fp32 split running normalizers per layer
    uint64_t pure_routing_bytes = 0;  ///< optional blk_scores + top_blks per layer
    uint64_t per_layer_bytes = 0;
    uint64_t total_bytes = 0;
    double total_mib = 0.0;
};

/// Preset specification for RX 7800 XT (16 GiB) running q4_lite (Qwen4-35B-A3B) at 256K context.
inline QsaPhotonVramSpec rx7800xt_256k_q4_lite_vram_spec(bool include_pure_buffers = false) noexcept {
    QsaPhotonVramSpec spec;
    spec.include_pure_buffers = include_pure_buffers;
    return spec;
}

/// Exact VRAM budget estimator matching PR #8511 `Q4PhotonRegistry::get_or_create`.
/// When `enabled == false`, returns an all-zero estimate (zero extra VRAM allocated when off).
inline QsaPhotonVramEstimate estimate_qsa_photon_vram(const QsaPhotonVramSpec& spec,
                                                      bool enabled = true) noexcept {
    QsaPhotonVramEstimate est;
    if (!enabled) return est;
    if (spec.n_qsa_layers <= 0 || spec.max_context_tokens <= 0 || spec.n_kv_heads <= 0 ||
        spec.head_dim <= 0 || spec.gqa_group <= 0 || spec.block_tokens <= 0 ||
        spec.m_atoms <= 0 || spec.splits <= 0 || spec.max_nq <= 0) {
        return est;
    }

    const uint64_t blk_tok = static_cast<uint64_t>(spec.block_tokens);
    const uint64_t max_blks = (static_cast<uint64_t>(spec.max_context_tokens) + blk_tok - 1ULL) / blk_tok;
    const uint64_t hkv = static_cast<uint64_t>(spec.n_kv_heads);
    const uint64_t hd = static_cast<uint64_t>(spec.head_dim);
    const uint64_t m = static_cast<uint64_t>(spec.m_atoms);
    const uint64_t nq = static_cast<uint64_t>(spec.max_nq);
    const uint64_t splits = static_cast<uint64_t>(spec.splits);
    const uint64_t g = static_cast<uint64_t>(spec.gqa_group);

    auto sat_mul = [](uint64_t a, uint64_t b) noexcept -> uint64_t {
        constexpr uint64_t kMax = (std::numeric_limits<uint64_t>::max)();
        return (a == 0ULL || b == 0ULL) ? 0ULL : (a > kMax / b ? kMax : a * b);
    };
    auto sat_add = [](uint64_t a, uint64_t b) noexcept -> uint64_t {
        constexpr uint64_t kMax = (std::numeric_limits<uint64_t>::max)();
        return (a > kMax - b) ? kMax : (a + b);
    };
    const uint64_t lw_elems = sat_mul(sat_mul(max_blks, hkv), m);
    const uint64_t atom_elems = sat_mul(lw_elems, hd);
    const uint64_t ml_elems = sat_mul(sat_mul(sat_mul(nq, hkv), splits), g);
    const uint64_t acc_elems = sat_mul(ml_elems, hd);

    est.max_blocks = max_blks;
    est.ak_bytes = sat_mul(atom_elems, sizeof(uint16_t));
    est.av_bytes = sat_mul(atom_elems, sizeof(uint16_t));
    est.alw_bytes = sat_mul(lw_elems, sizeof(float));
    est.d_built_bytes = sizeof(int32_t);
    est.atom_acc_bytes = sat_mul(acc_elems, sizeof(float));
    est.atom_m_bytes = sat_mul(ml_elems, sizeof(float));
    est.atom_l_bytes = sat_mul(ml_elems, sizeof(float));
    est.pure_routing_bytes = spec.include_pure_buffers
                                 ? sat_mul(sat_mul(nq, max_blks), (sizeof(float) + sizeof(int32_t)))
                                 : 0ULL;

    uint64_t pl = sat_add(est.ak_bytes, est.av_bytes);
    pl = sat_add(pl, est.alw_bytes);
    pl = sat_add(pl, est.d_built_bytes);
    pl = sat_add(pl, est.atom_acc_bytes);
    pl = sat_add(pl, est.atom_m_bytes);
    pl = sat_add(pl, est.atom_l_bytes);
    pl = sat_add(pl, est.pure_routing_bytes);
    est.per_layer_bytes = pl;
    est.total_bytes = sat_mul(est.per_layer_bytes, static_cast<uint64_t>(spec.n_qsa_layers));
    est.total_mib = static_cast<double>(est.total_bytes) / (1024.0 * 1024.0);
    return est;
}

/// Check whether the estimated PHOTON allocation fits within available VRAM after reserve.
inline bool qsa_photon_fits_vram(const QsaPhotonVramEstimate& est, uint64_t free_vram_bytes,
                                 uint64_t reserve_bytes = 0) noexcept {
    if (est.total_bytes == 0) return true;
    if (free_vram_bytes <= reserve_bytes) return false;
    return est.total_bytes <= (free_vram_bytes - reserve_bytes);
}

/// Single Modern Hopfield atom (centroid key, centroid value, log-multiplicity weight).
struct HopfieldAtom {
    std::vector<float> k;
    std::vector<float> v;
    float log_weight = kQsaPhotonEmptyLogWeight;
    int count = 0;
};

/// Pair of m=2 Modern Hopfield atoms representing one 64-token KV block.
struct HopfieldBlockAtoms {
    std::array<HopfieldAtom, kQsaPhotonAtomsPerBlock> atoms;
    int valid_tokens = 0;
};

/// Online log-sum-exp partial accumulator for either raw QSA chunks or PHOTON atom splits.
struct QsaLsePartial {
    std::vector<float> acc;
    float m = -FLT_MAX;
    float l = 0.0f;

    static QsaLsePartial empty(int head_dim) {
        QsaLsePartial p;
        p.acc.assign(static_cast<size_t>(head_dim > 0 ? head_dim : 0), 0.0f);
        p.m = -FLT_MAX;
        p.l = 0.0f;
        return p;
    }

    bool is_empty() const noexcept {
        return !std::isfinite(m) || !std::isfinite(l) || m == -FLT_MAX || l <= 0.0f;
    }
};

/// Deterministic 1-pass 2-means Modern Hopfield atom builder matching `q4_photon_sync_atoms_kernel`.
/// `k_block` and `v_block` are row-major `[n_tokens, head_dim]` (up to `kQsaPhotonBlockTokens`).
inline HopfieldBlockAtoms build_hopfield_block_atoms(
        const float* k_block, const float* v_block, int n_tokens, int head_dim,
        const uint8_t* valid_mask = nullptr) {
    HopfieldBlockAtoms out;
    for (int a = 0; a < kQsaPhotonAtomsPerBlock; ++a) {
        out.atoms[a].k.assign(static_cast<size_t>(head_dim > 0 ? head_dim : 0), 0.0f);
        out.atoms[a].v.assign(static_cast<size_t>(head_dim > 0 ? head_dim : 0), 0.0f);
        out.atoms[a].log_weight = kQsaPhotonEmptyLogWeight;
        out.atoms[a].count = 0;
    }
    if (!k_block || !v_block || n_tokens <= 0 || head_dim <= 0) {
        return out;
    }
    const int n = std::min(n_tokens, kQsaPhotonBlockTokens);
    const size_t hd = static_cast<size_t>(head_dim);

    // 1. Compute mean key over valid tokens
    std::vector<float> mu(hd, 0.0f);
    int valid_cnt = 0;
    for (int i = 0; i < n; ++i) {
        if (valid_mask && valid_mask[i] == 0) continue;
        const float* ki = k_block + static_cast<size_t>(i) * hd;
        for (size_t d = 0; d < hd; ++d) mu[d] += ki[d];
        ++valid_cnt;
    }
    out.valid_tokens = valid_cnt;
    if (valid_cnt == 0) {
        return out;
    }
    const float inv_n = 1.0f / static_cast<float>(valid_cnt);
    for (size_t d = 0; d < hd; ++d) mu[d] *= inv_n;

    // 2. Pick furthest token from mean as split axis (matches q4_photon_sync_atoms_kernel)
    float best_d2 = -1.0f;
    int far_idx = 0;
    for (int i = 0; i < n; ++i) {
        if (valid_mask && valid_mask[i] == 0) continue;
        const float* ki = k_block + static_cast<size_t>(i) * hd;
        float d2 = 0.0f;
        for (size_t d = 0; d < hd; ++d) {
            const float diff = ki[d] - mu[d];
            d2 += diff * diff;
        }
        if (d2 > best_d2) {
            best_d2 = d2;
            far_idx = i;
        }
    }

    std::vector<float> axis(hd, 0.0f);
    const bool far_valid = (!valid_mask || valid_mask[far_idx] != 0);
    const float* k_far = k_block + static_cast<size_t>(far_idx) * hd;
    for (size_t d = 0; d < hd; ++d) {
        axis[d] = (far_valid ? k_far[d] : 0.0f) - mu[d];
    }

    // 3. Partition tokens into cluster 0 (dot < 0) and cluster 1 (dot >= 0)
    int cnt0 = 0;
    int cnt1 = 0;
    for (int i = 0; i < n; ++i) {
        if (valid_mask && valid_mask[i] == 0) continue;
        const bool is_valid = true;
        const float* ki = k_block + static_cast<size_t>(i) * hd;
        const float* vi = v_block + static_cast<size_t>(i) * hd;
        float dot = 0.0f;
        for (size_t d = 0; d < hd; ++d) {
            dot += (ki[d] - mu[d]) * axis[d];
        }
        const int cluster = (dot >= 0.0f) ? 1 : 0;
        if (cluster == 1) {
            ++cnt1;
        } else {
            ++cnt0;
        }
        auto& atom = out.atoms[static_cast<size_t>(cluster)];
        for (size_t d = 0; d < hd; ++d) {
            atom.k[d] += is_valid ? ki[d] : 0.0f;
            atom.v[d] += is_valid ? vi[d] : 0.0f;
        }
    }

    // 4. Finalize centroids and log-weights
    const int counts[2] = {cnt0, cnt1};
    for (int a = 0; a < kQsaPhotonAtomsPerBlock; ++a) {
        auto& atom = out.atoms[static_cast<size_t>(a)];
        atom.count = counts[a];
        if (counts[a] > 0) {
            const float inv_c = 1.0f / static_cast<float>(counts[a]);
            for (size_t d = 0; d < hd; ++d) {
                atom.k[d] *= inv_c;
                atom.v[d] *= inv_c;
            }
            atom.log_weight = std::log(static_cast<float>(counts[a]));
        } else {
            atom.log_weight = kQsaPhotonEmptyLogWeight;
        }
    }
    return out;
}

/// Host-side Hopfield residual bank and query accumulator contract matching PR #8511.
class QsaPhotonResidualBank {
public:
    QsaPhotonResidualBank(int n_kv_heads, int head_dim, int max_blocks = kQsaPhotonMaxBlocks256k)
        : n_kv_heads_(n_kv_heads), head_dim_(head_dim), max_blocks_(max_blocks > 0 ? max_blocks : 0) {}

    int n_kv_heads() const noexcept { return n_kv_heads_; }
    int head_dim() const noexcept { return head_dim_; }
    int max_blocks() const noexcept { return max_blocks_; }
    int built_blocks() const noexcept { return built_blocks_; }

    /// Invalidate cached Hopfield atoms (called on prefill/reset, matching `q4_photon_invalidate_pool`).
    void invalidate() noexcept {
        built_blocks_ = 0;
        blocks_.clear();
    }

    /// Lazy incremental sync of full 64-token blocks from contiguous `[n_kv, n_kv_heads, head_dim]` K/V.
    /// Returns number of blocks newly built (0 on 63/64 decode steps).
    int sync_blocks(const float* k_seq, const float* v_seq, int n_kv) {
        if (!k_seq || !v_seq || n_kv <= 0 || n_kv_heads_ <= 0 || head_dim_ <= 0 || max_blocks_ <= 0) {
            return 0;
        }
        int target = n_kv / kQsaPhotonBlockTokens;
        if (target > max_blocks_) target = max_blocks_;
        if (target < built_blocks_) {
            built_blocks_ = (std::max)(0, target - 1);
            blocks_.resize(static_cast<size_t>(built_blocks_) * static_cast<size_t>(n_kv_heads_));
        }
        if (target <= built_blocks_) {
            return 0;
        }

        const size_t hd = static_cast<size_t>(head_dim_);
        const size_t hkv = static_cast<size_t>(n_kv_heads_);
        blocks_.resize(static_cast<size_t>(target) * hkv);

        std::vector<float> k_buf(static_cast<size_t>(kQsaPhotonBlockTokens) * hd);
        std::vector<float> v_buf(static_cast<size_t>(kQsaPhotonBlockTokens) * hd);

        int newly_built = 0;
        for (int blk = built_blocks_; blk < target; ++blk) {
            const int c0 = blk * kQsaPhotonBlockTokens;
            for (int kh = 0; kh < n_kv_heads_; ++kh) {
                for (int i = 0; i < kQsaPhotonBlockTokens; ++i) {
                    const size_t src_off = (static_cast<size_t>(c0 + i) * hkv + static_cast<size_t>(kh)) * hd;
                    const size_t dst_off = static_cast<size_t>(i) * hd;
                    std::copy_n(k_seq + src_off, hd, k_buf.data() + dst_off);
                    std::copy_n(v_seq + src_off, hd, v_buf.data() + dst_off);
                }
                blocks_[static_cast<size_t>(blk) * hkv + static_cast<size_t>(kh)] =
                    build_hopfield_block_atoms(k_buf.data(), v_buf.data(), kQsaPhotonBlockTokens, head_dim_);
            }
            ++newly_built;
        }
        built_blocks_ = target;
        return newly_built;
    }

    /// Accumulate Hopfield residual partial `(acc, m, l)` over all unselected 64-token blocks
    /// with exact per-cell coverage subtraction (`rem = 64 - covered`) matching `q4_photon_atom_chunks_kernel`.
    /// When `!cfg.enabled`, returns an empty partial so merged output has `Delta-KLD = 0.0`.
    QsaLsePartial accumulate_residual(
            const float* q, int kv_head, int n_kv, const int32_t* selected_ids, int width,
            float scale, const QsaPhotonConfig& cfg) const {
        QsaLsePartial out = QsaLsePartial::empty(head_dim_);
        if (!cfg.enabled || !q || kv_head < 0 || kv_head >= n_kv_heads_ || head_dim_ <= 0) {
            return out;
        }
        int n_pblks = std::min(n_kv / kQsaPhotonBlockTokens, built_blocks_);
        if (n_pblks <= 0 || n_kv <= width) {
            return out;
        }

        // Exact per-cell count of tokens in each 64-tok block already covered by QSA ids[0..width-1]
        std::vector<uint32_t> covered(static_cast<size_t>(n_pblks), 0u);
        if (selected_ids && width > 0) {
            for (int i = 0; i < width; ++i) {
                const int32_t cell = selected_ids[i];
                if (cell >= 0) {
                    const int blk = cell / kQsaPhotonBlockTokens;
                    if (blk < n_pblks) {
                        ++covered[static_cast<size_t>(blk)];
                    }
                }
            }
        }

        const float safe_alpha = (std::isfinite(cfg.alpha) && cfg.alpha > 0.0f) ? cfg.alpha : kQsaPhotonDefaultAlpha;
        const float log_alpha = std::log(safe_alpha);
        const size_t hd = static_cast<size_t>(head_dim_);
        const size_t hkv = static_cast<size_t>(n_kv_heads_);

        for (int blk = 0; blk < n_pblks; ++blk) {
            const int cov = static_cast<int>(covered[static_cast<size_t>(blk)]);
            const int rem = kQsaPhotonBlockTokens - cov;
            if (rem <= 0) continue;

            const float log_adj = log_alpha +
                                  (rem < kQsaPhotonBlockTokens
                                       ? std::log(static_cast<float>(rem) / static_cast<float>(kQsaPhotonBlockTokens))
                                       : 0.0f);
            const auto& blk_atoms = blocks_[static_cast<size_t>(blk) * hkv + static_cast<size_t>(kv_head)];

            for (int a = 0; a < kQsaPhotonAtomsPerBlock; ++a) {
                const auto& atom = blk_atoms.atoms[static_cast<size_t>(a)];
                const float lw = atom.log_weight + log_adj;
                if (lw <= kQsaPhotonDeadLogWeight) continue;

                float dot = 0.0f;
                for (size_t d = 0; d < hd; ++d) {
                    dot += q[d] * atom.k[d];
                }
                const float score = dot * scale + lw;
                if (!std::isfinite(score)) continue;
                const float m_new = (std::max)(out.m, score);
                const float e_old = (out.m == -FLT_MAX) ? 0.0f : std::exp(out.m - m_new);
                const float e_new = std::exp(score - m_new);
                out.l = out.l * e_old + e_new;
                for (size_t d = 0; d < hd; ++d) {
                    out.acc[d] = out.acc[d] * e_old + e_new * atom.v[d];
                }
                out.m = m_new;
            }
        }
        return out;
    }

private:
    int n_kv_heads_ = 0;
    int head_dim_ = 0;
    int max_blocks_ = kQsaPhotonMaxBlocks256k;
    int built_blocks_ = 0;
    std::vector<HopfieldBlockAtoms> blocks_;
};

/// Unified exact log-sum-exp merge of QSA raw chunks and PHOTON Hopfield residual partial
/// (matching `q4_photon_merge_kernel`). When `photon_partial.is_empty()` (e.g. gate OFF),
/// the result is bit-for-bit identical to stock QSA chunk merge (`Delta-KLD = 0.0`).
inline std::vector<float> merge_qsa_and_photon_lse(
        const std::vector<QsaLsePartial>& qsa_chunks,
        const QsaLsePartial& photon_partial,
        int head_dim) {
    const size_t hd = static_cast<size_t>(head_dim > 0 ? head_dim : 0);
    std::vector<float> out(hd, 0.0f);
    if (hd == 0) return out;

    float M = -FLT_MAX;
    for (const auto& c : qsa_chunks) {
        if (!c.is_empty()) M = std::max(M, c.m);
    }
    if (!photon_partial.is_empty()) {
        M = std::max(M, photon_partial.m);
    }
    if (M == -FLT_MAX) {
        return out;
    }

    float L = 0.0f;
    for (const auto& c : qsa_chunks) {
        if (c.is_empty() || c.acc.size() < hd) continue;
        const float w = std::exp(c.m - M);
        L += c.l * w;
        for (size_t d = 0; d < hd; ++d) {
            out[d] += c.acc[d] * w;
        }
    }
    if (!photon_partial.is_empty() && photon_partial.acc.size() >= hd) {
        const float w = std::exp(photon_partial.m - M);
        L += photon_partial.l * w;
        for (size_t d = 0; d < hd; ++d) {
            out[d] += photon_partial.acc[d] * w;
        }
    }

    if (L > 0.0f) {
        const float inv_l = 1.0f / L;
        for (size_t d = 0; d < hd; ++d) {
            out[d] *= inv_l;
        }
    }
    return out;
}

}  // namespace strata::core

#endif  // STRATA_CORE_QSA_PHOTON_RESIDUAL_HPP
