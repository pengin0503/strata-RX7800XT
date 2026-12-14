// T1-5, Swift (256 x 8) only: resident alternatives for ranks 7 and 8
// (one-based). Never apply a global residency bonus to the other six.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdlib>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRATA_RES_HD __host__ __device__
#else
#define STRATA_RES_HD
#endif

namespace strata::core {
struct SwiftResident {
    static float parse(const char* text) {
        if (!text || !*text || static_cast<unsigned char>(text[0]) <= 0x20u) return 0.f;
        char* end = nullptr;
        const float val = std::strtof(text, &end);
        return end != text && *end == '\0' && std::isfinite(val) && val > 0.f ? val : 0.f;
    }
    static float from_env() { return parse(std::getenv("STRATA_SWIFT_RESIDENT_MARGIN")); }

    struct Serial {
        STRATA_RES_HD void operator()(float&, int&) const {}
    };

    // One token. On HIP a 32-lane wave cooperates on the 256-way scan; the
    // host oracle uses one lane. Every lane must observe the same winner.
    template <int Width = 1, typename Reduce = Serial>
    STRATA_RES_HD static int route(const float* logits, int32_t* ids, float* weights, const int32_t* res,
                                   float margin, int lane = 0, Reduce reduce = {}) {
        static_assert(Width > 0, "SwiftResident::route Width must be positive");
        if (!logits || !ids || !weights || !res || lane < 0 || lane >= Width) return 0;
        if (!(margin > 0.f) || !std::isfinite(margin)) return 0;
        int picked[8];
        float total = 0.f;
        for (int r = 0; r < 8; ++r) {
            const int e = ids[r];
            if (e < 0 || e >= 256 || !std::isfinite(logits[e]) ||
                !(weights[r] >= 0.f && weights[r] <= 1.f) ||
                (r && (weights[r] > weights[r-1] || logits[e] > logits[picked[r-1]]))) return 0;
            for (int q = 0; q < r; ++q) if (picked[q] == e) return 0;
            picked[r] = e;
            total += weights[r];
        }
        if (!(total > 0.f)) return 0;
        const bool need6 = (res[picked[6]] < 0) && (weights[6] != 0.f);
        const bool need7 = (res[picked[7]] < 0) && (weights[7] != 0.f);
        if (!need6 && !need7) return 0;
        int changes = 0;
        if (need6 && need7) {
            // Single-pass top-2 resident scan across 256 experts (halves global logit traffic & reductions).
            const float cap6 = logits[picked[6]];
            const float cap7 = logits[picked[7]];
            const float max_cap = (cap6 > cap7) ? cap6 : cap7;
            float best1 = -INFINITY, best2 = -INFINITY;
            int ch1 = -1, ch2 = -1;
            for (int e = lane; e < 256; e += Width) {
                if (res[e] < 0) continue;
                const float score = logits[e];
                if (!std::isfinite(score) || score > max_cap) continue;
                bool used = false;
                for (int q = 0; q < 8; ++q) used |= (picked[q] == e);
                if (used) continue;
                if (score > best1) {
                    best2 = best1; ch2 = ch1;
                    best1 = score; ch1 = e;
                } else if (score > best2) {
                    best2 = score; ch2 = e;
                }
            }
            // Reduce top-1 across the wave, then mask out ch1 and reduce top-2.
            float r1 = best1; int c1 = ch1;
            reduce(r1, c1);
            float r2 = (ch1 == c1) ? best2 : best1;
            int   c2 = (ch1 == c1) ? ch2   : ch1;
            reduce(r2, c2);
            // Match sequential r=6 then r=7 greedy semantics: rank 6 takes highest resident <= cap6.
            if (c1 >= 0 && c1 < 256 && std::isfinite(r1) && r1 <= cap6 && (cap6 - r1 <= margin)) {
                picked[6] = c1;
                ++changes;
                if (c2 >= 0 && c2 < 256 && std::isfinite(r2) && r2 <= cap7 && (cap7 - r2 <= margin)) {
                    picked[7] = c2;
                    ++changes;
                }
            } else if (c1 >= 0 && c1 < 256 && std::isfinite(r1) && r1 <= cap7 && (cap7 - r1 <= margin)) {
                picked[7] = c1;
                ++changes;
            }
        } else {
            const int r = need6 ? 6 : 7;
            const int old = picked[r];
            float best = -INFINITY;
            int choice = -1;
            for (int e = lane; e < 256; e += Width) {
                if (res[e] < 0) continue;
                const float score = logits[e];
                if (!std::isfinite(score) || score <= best || score > logits[old]) continue;
                bool used = false;
                for (int q = 0; q < 8; ++q) used |= picked[q] == e;
                if (!used) { best = score; choice = e; }
            }
            reduce(best, choice);
            if (choice >= 0 && choice < 256 && std::isfinite(best) && logits[old] - best <= margin) {
                picked[r] = choice;
                ++changes;
            }
        }
        if (changes && lane == 0) {
            // Softmax replacement via a ratio. Only the changed entries need
            // an exponential. Preserve the selected mass, not a hardcoded 1.
            float updated[8], sum = 0.f;
            for (int r = 0; r < 8; ++r) {
                float w = weights[r];
                if (picked[r] != ids[r]) w *= expf(logits[picked[r]] - logits[ids[r]]);
                updated[r] = w;
                sum += w;
            }
            const float scale = total / sum;
            if (sum > 0.f && std::isfinite(scale)) {
                // Keep ranks 6 and 7 monotonically ordered by weight when a swap inverts them.
                if (updated[7] > updated[6]) {
                    const int tmp_id = picked[6]; picked[6] = picked[7]; picked[7] = tmp_id;
                    const float tmp_w = updated[6]; updated[6] = updated[7]; updated[7] = tmp_w;
                }
                for (int r = 0; r < 8; ++r) {
                    ids[r] = picked[r];
                    weights[r] = updated[r] * scale;
                }
            } else {
                return 0;
            }
        }
        return changes;
    }
};
}  // namespace strata::core

#undef STRATA_RES_HD
