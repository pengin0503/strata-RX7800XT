// Keep the two exact HC Up views only for the current layer in layer-major prefill.
#pragma once

#include <cstdint>

namespace strata::prefill {

inline int lm_hc_up_view_mode(const char* env) {
    return env && (env[0] == '0' || env[0] == '1') && env[1] == '\0' ? env[0] - '0' : -1;
}

// Do not change the already-chosen super-chunk size or residual placement to get a second view.
inline uint64_t lm_hc_up_view_bytes(int mode, bool supported, int64_t super, int64_t chunk,
                                    uint64_t view, uint64_t stock, uint64_t room) {
    return mode == 1 && supported && chunk > 0 && super > chunk && room >= stock && view <= room - stock ? view : 0;
}

enum class LmHcUpView { Failed, Restored, Reused };

// Create one cache for each visit to a layer. Ref keys are immutable weight-table entries.
// The caller uses a distinct scratch slot per half and enqueues all writes and consumers
// on the same stream, including across layer visits. Nothing is retained across layers.
template<class Ref>
class LmHcUpViews {
    const Ref* source_[2]{};
    Ref views_[2]{};
public:
    void invalidate(unsigned half) {
        if (half < 2) source_[half] = nullptr;
    }

    template<class Restore>
    LmHcUpView use(unsigned half, const Ref*& up, Restore&& restore) {
        if (half >= 2 || !up) return LmHcUpView::Failed;
        if (source_[half] == up) {
            up = &views_[half];
            return LmHcUpView::Reused;
        }
        // A failed materialization can still have overwritten the old view.
        source_[half] = nullptr;
        if (!restore(*up, views_[half])) return LmHcUpView::Failed;
        source_[half] = up;
        up = &views_[half];
        return LmHcUpView::Restored;
    }
};

}  // namespace strata::prefill
