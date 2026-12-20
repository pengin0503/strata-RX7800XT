// include/strata/core/gdn_thought_surgery.hpp
// GDN 60 MiB Snapshot Ring Buffer & Beta-Independent TF-Rewind (github.com/ashhart/tf-rewind).
// Refactored in PR #19 Wave 3 (W3-07) to reuse strata_opt_common.hpp invariants.
#pragma once

#include "strata/core/strata_opt_common.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace strata::core {

/// Qwen4-35B-A3B exact 30-layer GDN FP32 state size: 30 * 32 * 128 * 128 * 4 B = 60.0 MiB (fits 64 MiB MALL).
constexpr size_t kQwen4GdnSnapshotBytes = 30ull * 32ull * 128ull * 128ull * sizeof(float);
static_assert(kQwen4GdnSnapshotBytes <= kRdna3MallBytes, "GDN snapshot must fit within 64 MiB RDNA3 MALL");

struct GdnSnapshotSlot {
    int32_t token_pos = -1;
    std::vector<uint8_t> state_bytes;
};

/// Bounded ring buffer of GDN recurrent state snapshots for zero-contamination Thought Surgery rollback.
class GdnSnapshotRing {
public:
    explicit GdnSnapshotRing(size_t capacity = 4)
        : cap_(capacity > 0 ? capacity : 1), slots_(cap_) {}

    void save(int32_t token_pos, const void* gdn_state, size_t bytes) {
        if (token_pos < 0 || (bytes > 0 && gdn_state == nullptr)) return;
        std::vector<uint8_t> buf(bytes);
        if (bytes > 0) std::memcpy(buf.data(), gdn_state, bytes);
        GdnSnapshotSlot& s = slots_[head_];
        s.state_bytes.swap(buf);
        s.token_pos = token_pos;
        head_ = (head_ + 1) % cap_;
    }

    bool restore(int32_t token_pos, void* gdn_state_out, size_t bytes) const {
        if (token_pos < 0 || (bytes > 0 && gdn_state_out == nullptr)) return false;
        for (size_t offset = 1; offset <= cap_; ++offset) {
            const GdnSnapshotSlot& s = slots_[(head_ + cap_ - offset) % cap_];
            if (s.token_pos == token_pos && s.state_bytes.size() == bytes) {
                if (bytes > 0) std::memcpy(gdn_state_out, s.state_bytes.data(), bytes);
                return true;
            }
        }
        return false;
    }

private:
    size_t cap_ = 4;
    size_t head_ = 0;
    std::vector<GdnSnapshotSlot> slots_;
};

/// Exact beta-independent TF-Rewind inverse step on one head state S[dv x dk]:
///   S_{t-1} = (S_t - c_t * k_t^T) / alpha_t
inline void gdn_tf_rewind_head_f32(float* S, const float* k, const float* c_t,
                                   size_t dv, size_t dk, float alpha_t) noexcept {
    if (!S || !k || !c_t || dv == 0 || dk == 0 || dv > (SIZE_MAX / dk) ||
        !std::isfinite(alpha_t) || std::fabs(alpha_t) < 1e-12f) return;
    const float inv_alpha = 1.0f / alpha_t;
    if (!std::isfinite(inv_alpha)) return;
    for (size_t i = 0; i < dv; ++i) {
        const float ci = c_t[i];
        float* row = S + i * dk;
        for (size_t j = 0; j < dk; ++j) row[j] = (row[j] - ci * k[j]) * inv_alpha;
    }
}

}  // namespace strata::core
