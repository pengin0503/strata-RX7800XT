// SPDX-License-Identifier: MIT
// engine/src/plamo3/plamo3_config.hpp
// PLaMo 3 / PLaMo 3 Translate (0.8B / 2B / 8B / 31B) geometry, SWA pattern,
// dual-theta YaRN RoPE parameters, and RX 7800 XT (gfx1101) hardware bounds.
#pragma once

#include "strata/core/geometry.hpp"
#include "strata/common/model_recipe.hpp"

#include <cmath>
#include <cstdint>

namespace strata::plamo3 {

inline constexpr int64_t kVocabSize = 107520;
inline constexpr int64_t kHeadDim = 128;
inline constexpr int64_t kDefaultSwaWindow = 2048;
inline constexpr int64_t kDefaultSwaPeriod = 8;
inline constexpr int64_t kTrainedContext = 32768;
inline constexpr int64_t kMaxPosEmbeddings = 262144;
inline constexpr int64_t kOrigContext = 4096;

inline constexpr double kDefaultRmsEps = 1e-6;
inline constexpr double kRopeThetaLocal = 10000.0;
inline constexpr double kRopeThetaGlobal = 1000000.0;
inline constexpr double kYarnFactor = 256.0;
inline constexpr double kYarnBetaFast = 32.0;
inline constexpr double kYarnBetaSlow = 1.0;

// RX 7800 XT (gfx1101) hardware invariants
inline constexpr uint32_t kGfx1101WaveSize = 32u;
inline constexpr uint32_t kGfx1101CuCount = 60u;
inline constexpr uint32_t kGfx1101LdsCapBytes = 32768u;
inline constexpr uint32_t kGfx1101ScratchBytes = 0u;
inline constexpr uint64_t kRx7800XtHeadlessCapMiB = 15872ull;
inline constexpr uint64_t kRx7800XtDisplayCapMiB = 15360ull;

// Zero-tail Wave32 / WMMA tile divisibility for 107,520 vocab
static_assert(kVocabSize % 256 == 0, "PLaMo 3 vocab must be divisible by 256");
static_assert(kVocabSize % 128 == 0, "PLaMo 3 vocab must be divisible by 128");
static_assert(kVocabSize % 64 == 0, "PLaMo 3 vocab must be divisible by 64");
static_assert(kVocabSize % 32 == 0, "PLaMo 3 vocab must be divisible by 32");

// Raw HuggingFace RMSNorm additive offsets (GGUF converter pre-folds these into weights;
// runtime uses 0.0f for pre-folded GGUFs and these constants for raw HF checkpoints).
struct NormOffsets {
    float pre_mixer = 0.0f;
    float post_mixer = 0.0f;
    float pre_mlp = 0.0f;
    float post_mlp = 0.0f;
    float qk_norm = 0.0f;
    float output_norm = 0.0f;

    static constexpr NormOffsets prefolded_gguf() noexcept {
        return {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }
    static constexpr NormOffsets raw_hf() noexcept {
        // post_mlp = 1 / 5^1.5 = 0.08944271909999159
        return {1.0f, 0.2f, 1.0f, 0.0894427191f, 1.0f, 1.0f};
    }
};

struct Plamo3Config {
    int64_t n_layers = 32;
    int64_t hidden_size = 4096;
    int64_t intermediate_size = 16384;
    int64_t n_head = 32;
    int64_t n_head_kv = 4;
    int64_t head_dim = kHeadDim;
    int64_t n_rot = kHeadDim;
    int64_t vocab_size = kVocabSize;
    int64_t swa_window = kDefaultSwaWindow;
    int64_t swa_period = kDefaultSwaPeriod;
    int64_t max_context = kTrainedContext;
    double rms_eps = kDefaultRmsEps;
    double rope_theta_local = kRopeThetaLocal;
    double rope_theta_global = kRopeThetaGlobal;
    double yarn_factor = kYarnFactor;
    double yarn_orig_ctx = static_cast<double>(kOrigContext);
    double yarn_beta_fast = kYarnBetaFast;
    double yarn_beta_slow = kYarnBetaSlow;
    bool tie_word_embeddings = false;
    NormOffsets norm_offsets = NormOffsets::prefolded_gguf();

    constexpr bool is_full_attn(int64_t layer_idx) const noexcept {
        return layer_idx >= 0 && layer_idx < n_layers && (swa_window == 0 || (swa_period > 0 && layer_idx % swa_period == swa_period - 1));
    }

    constexpr int64_t count_full_layers() const noexcept {
        if (swa_window == 0) return n_layers;
        if (swa_period <= 0) return 0;
        return n_layers / swa_period;
    }

    constexpr int64_t count_swa_layers() const noexcept {
        return n_layers - count_full_layers();
    }

    constexpr int64_t gqa_ratio() const noexcept {
        return n_head_kv > 0 ? (n_head / n_head_kv) : 1;
    }

    constexpr int64_t q_dim() const noexcept { return n_head * head_dim; }
    constexpr int64_t kv_dim() const noexcept { return n_head_kv * head_dim; }
    constexpr int64_t qkv_dim() const noexcept { return q_dim() + 2 * kv_dim(); }

    double yarn_concentration() const noexcept {
        if (yarn_factor <= 1.0) return 1.0;
        return 0.1 * std::log(yarn_factor) + 1.0;
    }

    static constexpr Plamo3Config translate_0p8b() noexcept {
        Plamo3Config c;
        c.n_layers = 16;
        c.hidden_size = 1536;
        c.intermediate_size = 6144;
        c.n_head = 16;
        c.n_head_kv = 1;
        c.tie_word_embeddings = false;
        return c;
    }

    static constexpr Plamo3Config translate_2b() noexcept {
        Plamo3Config c;
        c.n_layers = 24;
        c.hidden_size = 2560;
        c.intermediate_size = 10240;
        c.n_head = 24;
        c.n_head_kv = 4;
        c.tie_word_embeddings = false;
        return c;
    }

    static constexpr Plamo3Config translate_8b() noexcept {
        Plamo3Config c;
        c.n_layers = 32;
        c.hidden_size = 4096;
        c.intermediate_size = 16384;
        c.n_head = 32;
        c.n_head_kv = 4;
        c.tie_word_embeddings = false;
        return c;
    }

    static constexpr Plamo3Config translate_31b() noexcept {
        Plamo3Config c;
        c.n_layers = 64;
        c.hidden_size = 5120;
        c.intermediate_size = 25600;
        c.n_head = 64;
        c.n_head_kv = 8;
        c.tie_word_embeddings = true;
        return c;
    }

    static Plamo3Config from_geometry(const strata::core::ModelGeometry& g) noexcept {
        Plamo3Config c;
        c.n_layers = g.n_layers;
        c.hidden_size = g.n_embd;
        c.intermediate_size = g.n_ff_dense > 0 ? g.n_ff_dense : g.n_ff;
        c.n_head = g.n_head;
        c.n_head_kv = g.n_head_kv;
        c.head_dim = g.head_dim > 0 ? g.head_dim : kHeadDim;
        c.n_rot = g.n_rot > 0 ? g.n_rot : c.head_dim;
        c.vocab_size = g.n_vocab > 0 ? g.n_vocab : kVocabSize;
        c.swa_window = g.sliding_window;
        c.swa_period = g.swa_pattern;
        c.rms_eps = g.rms_eps > 0.0 ? g.rms_eps : kDefaultRmsEps;
        c.rope_theta_global = g.rope_freq_base > 0.0 ? g.rope_freq_base : kRopeThetaGlobal;
        c.rope_theta_local = g.rope_freq_base_swa > 0.0 ? g.rope_freq_base_swa : kRopeThetaLocal;
        c.tie_word_embeddings = g.tied_embeddings;
        return c;
    }
};

// YaRN inverse frequency + concentration for global full-attention layers (FP64 precision).
inline double yarn_inv_freq(int64_t pair_idx, int64_t head_dim, const Plamo3Config& cfg) noexcept {
    constexpr double kTwoPi = 6.283185307179586476925286766559;
    const double d = static_cast<double>(head_dim);
    const double exp_arg = static_cast<double>(2 * pair_idx) / d;
    const double base_inv = 1.0 / std::pow(cfg.rope_theta_global, exp_arg);
    if (cfg.yarn_factor <= 1.0) return base_inv;

    auto find_correction_dim = [&](double num_rotations) -> double {
        return (d * std::log(cfg.yarn_orig_ctx / (num_rotations * kTwoPi))) /
               (2.0 * std::log(cfg.rope_theta_global));
    };
    double low = std::floor(find_correction_dim(cfg.yarn_beta_fast));
    double high = std::ceil(find_correction_dim(cfg.yarn_beta_slow));
    if (low < 0.0) low = 0.0;
    if (high > d - 1.0) high = d - 1.0;
    const double denom = (high - low) == 0.0 ? 0.001 : (high - low);
    double ramp = (static_cast<double>(pair_idx) - low) / denom;
    if (ramp < 0.0) ramp = 0.0;
    if (ramp > 1.0) ramp = 1.0;
    const double mask = 1.0 - ramp;  // 1 = extrapolate (high freq), 0 = interpolate (low freq)
    const double interp = base_inv / cfg.yarn_factor;
    return interp * (1.0 - mask) + base_inv * mask;
}

inline double local_inv_freq(int64_t pair_idx, int64_t head_dim, const Plamo3Config& cfg) noexcept {
    const double exp_arg = static_cast<double>(2 * pair_idx) / static_cast<double>(head_dim);
    return 1.0 / std::pow(cfg.rope_theta_local, exp_arg);
}

}  // namespace strata::plamo3
