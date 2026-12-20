// T2-4: approximate Swift verification only; never selected by default.
#pragma once

#include <cstdlib>
#include <cstring>
#include <string>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRATA_SWIFT_HD __host__ __device__
#else
#define STRATA_SWIFT_HD
#endif

namespace strata::core {

struct SwiftMidTopK {
    // -1: disabled, 0: fixed six, [0.92,1): retain this fraction of top-eight mass.
    float mass = -1.f;

    static SwiftMidTopK parse(const char* mid, const char* fraction) {
        if (mid && *mid) return (!fraction || !*fraction) && std::strcmp(mid, "6") == 0 ? SwiftMidTopK{0.f} : SwiftMidTopK{};
        if (!fraction || !*fraction || static_cast<unsigned char>(fraction[0]) <= 0x20u) return {};
        char* end = nullptr;
        const float m = std::strtof(fraction, &end);
        return end != fraction && *end == '\0' && m >= .92f && m < 1.f ? SwiftMidTopK{m} : SwiftMidTopK{};
    }
    static SwiftMidTopK from_env() {
        const char* mid_raw = std::getenv("STRATA_SWIFT_TOPK_MID");
        std::string mid_copy = mid_raw ? std::string(mid_raw) : std::string();
        const char* mass_raw = std::getenv("STRATA_SWIFT_TOPK_MASS");
        return parse(mid_raw ? mid_copy.c_str() : nullptr, mass_raw);
    }
    static bool geometry(int layers, int experts, int k, int embd, int ff) {
        return layers == 40 && experts == 256 && k == 8 && embd == 2048 && ff == 512;
    }
    static bool middle(int layer) { return layer >= 6 && layer <= 33; }
    STRATA_SWIFT_HD bool enabled() const { return mass == 0.f || (mass >= .92f && mass < 1.f); }
    STRATA_SWIFT_HD static bool skip(const float* w, int i) {
        return w && i >= 0 && (i & 7) >= 5 && w[i] == 0.f;
    }

    // One lane owns all 8 values of a token. Never rearrange ranks or IDs: the
    // hit plan, miss pool, staged rows and combine all use the original stride.
    STRATA_SWIFT_HD int prune(float* w) const {
        if (!w || !enabled()) return 8;
        float total = 0.f;
        for (int r = 0; r < 8; ++r) {
            if (!(w[r] >= 0.f && w[r] <= 1.f) || (r && w[r] > w[r - 1])) return 8;
            total += w[r];
        }
        if (!(total > 0.f)) return 8;
        const float goal = mass * total;
        float kept = 0.f;
        for (int k = 1; k < 8; ++k) {
            kept += w[k - 1];
            if (mass == 0.f ? k < 6 : (k < 5 || kept < goal)) continue;
            if (kept == total) {
                for (int r = k; r < 8; ++r) w[r] = 0.f;
                return k;
            }
            const float scale = total / kept;
            for (int r = 0; r < 8; ++r) w[r] = r < k ? w[r] * scale : 0.f;
            return k;
        }
        return 8;  // no rank dropped: do not round-trip the original weights
    }
};

}  // namespace strata::core

#undef STRATA_SWIFT_HD
