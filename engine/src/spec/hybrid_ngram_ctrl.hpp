// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-FileCopyrightText: 2026 kusuriya-labs
// SPDX-FileCopyrightText: 2026 pengin0503 and the strata-RX7800XT contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
//
// Online N-gram + Speculative hybrid control state machine adapted from
// MistVVK/XeStrata (commit c0be40e7935b87077a2c4b077fa91486e5dd1669,
// src/spec/draft_policy.cpp) and kusuriya-labs/shelf
// (commit 0a70273cc1c2a86bfe54079f9fde51d755da6916, docs/developer/online_ngram.md, MIT).
//
// Destination: engine/src/spec/hybrid_ngram_ctrl.hpp
// Locked constraints: zero edits to engine/include/strata/; zero CUDA edits;
// opt-in via STRATA_NGRAM_HYBRID_CTRL=1 (default OFF for delta-KLD = 0.0 parity).
#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>

namespace strata::spec {

/// Decoupled hybrid N-gram pause/resume, strong-match preemption, and candidate-length
/// discretization controller for RX 7800 XT (gfx1101 / ROCm 10.2).
class HybridNgramControl {
public:
    static constexpr int kPauseRounds = 16;
    static constexpr int kMissStreakToPause = 2;
    static constexpr int kStrongMatchGreedy = 8;
    static constexpr int kStrongMatchStochastic = 10;
    static constexpr int kShadowMaxLen = 2;
    static constexpr int kMaxStandardBase = 16;

    struct Stats {
        int64_t copy_rounds = 0;
        int64_t neural_rounds = 0;
        int64_t cooldown_skips = 0;
        int64_t shadow_resumes = 0;
    };

    /// Opt-in runtime guard: STRATA_NGRAM_HYBRID_CTRL=1 enables hybrid arbitration (default: OFF).
    static bool enabled() noexcept {
        const bool on = [] {
            const char* v = std::getenv("STRATA_NGRAM_HYBRID_CTRL");
            return v != nullptr && v[0] == '1' && v[1] == '\0';
        }();
        return on;
    }

    /// Minimum suffix match length for Copy (N-gram) to preempt neural drafting.
    static constexpr int strong_match_threshold(bool is_greedy) noexcept {
        return is_greedy ? kStrongMatchGreedy : kStrongMatchStochastic;
    }

    /// Quantize candidate verify rows to keep HIP graph shapes bounded.
    /// - wmma_mode == false (XeStrata mode): buckets {base, 4, 8, 16} for <=16, {16, 32, 48, 64} for >16.
    /// - wmma_mode == true (RX 7800 XT DFlash-2 WMMA ladder): buckets {0, 4, 7, 11, 15}.
    static int discretize_copy_rows(int raw_rows, int base_rows, int max_cap, bool wmma_mode = false) noexcept {
        if (wmma_mode) {
            if (max_cap <= 0 || raw_rows <= 0) return 0;
            const int raw = std::min(raw_rows, max_cap);
            static constexpr std::array<int, 5> kWmmaBuckets = {0, 4, 7, 11, 15};
            int picked = 0;
            for (int b : kWmmaBuckets) {
                if (b <= raw && b > picked) picked = b;
            }
            return std::min(picked, max_cap);
        }

        if (max_cap <= 1) return 1;
        const int raw = std::min(raw_rows, max_cap);
        if (raw <= 2) return std::max(1, raw);
        const int base = std::clamp(base_rows, 2, std::min(kMaxStandardBase, max_cap));
        if (raw <= base) return raw;
        if (raw <= kMaxStandardBase) {
            static constexpr std::array<int, 4> kNarrowBuckets = {0, 4, 8, 16};
            int picked = base;
            for (int b : kNarrowBuckets) {
                const int cand = (b == 0) ? base : b;
                if (cand <= raw && cand > picked) picked = cand;
            }
            return std::min(picked, max_cap);
        }
        static constexpr std::array<int, 4> kWideBuckets = {16, 32, 48, 64};
        int picked = 16;
        for (int b : kWideBuckets) {
            if (b <= raw && b > picked) picked = b;
        }
        return std::min(picked, max_cap);
    }

    /// Reset all per-request state.
    void reset_request() noexcept {
        copy_streak_ = 0;
        miss_streak_ = 0;
        cooldown_ = 0;
        shadow_cand_[0] = -1;
        shadow_cand_[1] = -1;
        shadow_len_ = 0;
        shadow_hit_streak_ = 0;
    }

    /// True while Copy (N-gram) is paused after 2 consecutive 0-accept rounds.
    bool paused() const noexcept { return cooldown_ > 0; }

    /// Strict O(1) gate: returns false while paused (no bypass for contiguous/strong matches).
    bool should_probe_copy(int copy_match, bool /*copy_contiguous*/) const noexcept {
        if (copy_match <= 0) return false;
        return cooldown_ <= 0;
    }

    /// Returns true if Copy should preempt the neural drafter for the upcoming round.
    bool should_preempt_neural(int copy_k, int copy_match, bool copy_contiguous, bool is_greedy) const noexcept {
        if (cooldown_ > 0 || copy_k < 3) return false;
        const int thr = strong_match_threshold(is_greedy);
        return copy_streak_ >= 1 || copy_contiguous || copy_match >= thr;
    }

    // External speculation controllers may initiate bypass from measured cost
    // rather than a copy-miss streak. Synchronize the shadow evidence window
    // on that transition; do not synthesize two copy-miss observations.
    void begin_shadow_pause(uint32_t rounds) noexcept {
        cooldown_=static_cast<int>(std::min<uint32_t>(rounds,INT32_MAX));
        shadow_len_=shadow_hit_streak_=0;
    }

    /// Record up to 2 shadow candidate tokens while paused for CPU-side early-resume matching.
    void record_shadow(const int32_t* cand, int n) noexcept {
        if (cooldown_ <= 0 || cand == nullptr || n <= 0) {
            shadow_len_ = shadow_hit_streak_ = 0;
            return;
        }
        shadow_len_ = std::min(n, kShadowMaxLen);
        for (int i = 0; i < shadow_len_; ++i) shadow_cand_[i] = cand[i];
    }

    /// Early-resume check after a neural round while paused:
    /// resumes on 2-token exact match OR 2 consecutive 1-token matches.
    bool check_shadow_resume(const int32_t* emitted, int n_emitted) noexcept {
        if (cooldown_ <= 0 || shadow_len_ <= 0 || emitted == nullptr || n_emitted <= 0) {
            shadow_len_ = shadow_hit_streak_ = 0;
            return false;
        }
        bool resume = false;
        if (shadow_len_ >= 2 && n_emitted >= 2) {
            resume = emitted[0] == shadow_cand_[0] && emitted[1] == shadow_cand_[1];
            if (!resume) shadow_hit_streak_ = 0;
        } else if (emitted[0] == shadow_cand_[0]) {
            ++shadow_hit_streak_;
            if (shadow_hit_streak_ >= 2) resume = true;
        } else {
            shadow_hit_streak_ = 0;
        }
        shadow_len_ = 0;
        if (!resume) return false;
        cooldown_ = 0;
        miss_streak_ = 0;
        shadow_hit_streak_ = 0;
        ++stats_.shadow_resumes;
        return true;
    }

    /// Update state after a Copy round.
    void observe_copy(int accepted, bool strong_hit = false) noexcept {
        ++stats_.copy_rounds;
        if (strong_hit && accepted > 0) {
            ++copy_streak_;
            miss_streak_ = 0;
            cooldown_ = 0;
            shadow_len_ = 0;
            shadow_hit_streak_ = 0;
        } else if (accepted <= 0) {
            copy_streak_ = 0;
            ++miss_streak_;
            if (miss_streak_ >= kMissStreakToPause) {
                cooldown_ = kPauseRounds;
                shadow_len_ = 0;
                shadow_hit_streak_ = 0;
            }
        } else {
            copy_streak_ = std::max(0, copy_streak_ - 1);
            miss_streak_ = 0;
            cooldown_ = 0;
            shadow_hit_streak_ = 0;
        }
    }

    /// Update state after a neural round.
    void observe_neural() noexcept {
        ++stats_.neural_rounds;
        if (cooldown_ > 0) {
            --cooldown_;
            ++stats_.cooldown_skips;
            if (cooldown_ == 0) {
                miss_streak_ = 0;
                shadow_len_ = 0;
                shadow_hit_streak_ = 0;
            }
        }
        copy_streak_ = 0;
    }

    int cooldown() const noexcept { return cooldown_; }
    int miss_streak() const noexcept { return miss_streak_; }
    int copy_streak() const noexcept { return copy_streak_; }
    int shadow_len() const noexcept { return shadow_len_; }
    int shadow_hit_streak() const noexcept { return shadow_hit_streak_; }
    const Stats& stats() const noexcept { return stats_; }

private:
    int copy_streak_ = 0;
    int miss_streak_ = 0;
    int cooldown_ = 0;
    std::array<int32_t, kShadowMaxLen> shadow_cand_{{-1, -1}};
    int shadow_len_ = 0;
    int shadow_hit_streak_ = 0;
    Stats stats_{};
};

}  // namespace strata::spec
