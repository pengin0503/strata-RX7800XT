#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace strata::core {

// All successful submissions are ordered on the verifier's stream.
// A partial in-place move may destroy a source row, so do not retry
// this replay or expose its logits after a failed enqueue/fence.
class VerifyLogitReplay {
public:
    struct Result { bool ok, complete; int submitted; };
    void reset() noexcept { chunks_ = 0; t_ = 0; chunk_ = 0; split_ready_ = poisoned_ = false; }
    void poison() noexcept { poisoned_ = true; }
    bool poisoned() const noexcept { return poisoned_; }
    bool split_ready() const noexcept { return split_ready_; }

    template<class Submit>
    Result ensure_chunks(int T, int first, int count, int chunk, bool selective, Submit&& submit) {
        if (poisoned_ || T <= 0 || T > 32 || first < 0 || first >= T ||
            count <= 0 || count > T - first || chunk <= 0)
            return {false, false, 0};
        if (t_ == 0) { t_ = T; chunk_ = chunk; }
        else if (T != t_ || chunk != chunk_) return {false, false, 0};
        const int groups = (T - 1) / chunk + 1;
        const int lo = selective ? first / chunk : 0;
        const int hi = selective ? (first + count - 1) / chunk + 1 : groups;
        int submitted = 0;
        for (int group = lo; group < hi; ++group) {
            const uint32_t bit = uint32_t{1} << group;
            if (chunks_ & bit) continue;
            const int base = group * chunk;
            if (!submit(base, (std::min)(T - base, chunk))) {
                poison();
                return {false, false, submitted};
            }
            chunks_ |= bit;
            ++submitted;
        }
        return {true, chunks_ == (UINT32_MAX >> (32 - groups)), submitted};
    }

    template<class Submit>
    bool ensure_split(Submit&& submit) {
        if (poisoned_) return false;
        if (!split_ready_) {
            if (!submit()) { poison(); return false; }
            split_ready_ = true;
        }
        return true;
    }
private:
    uint32_t chunks_ = 0;
    int t_ = 0;
    int chunk_ = 0;
    bool split_ready_ = false;
    bool poisoned_ = false;
};

// The native head computes the left half in a compact prefix of the
// allocated T*V buffer, and the peer right half in its own T*V1 buffer.
struct VerifySplitLogitsLayout {
    size_t left, right;
    bool valid(int T) const noexcept {
        return T > 0 && left > 0 && right > 0 &&
            left <= (std::numeric_limits<size_t>::max)() - right &&
            left + right <= (std::numeric_limits<size_t>::max)() / size_t(T);
    }

    template<class Copy>
    bool merge(int T, Copy&& copy) const {
        if (!valid(T)) return false;
        const size_t width = left + right;
        // Go backwards so an expanded row cannot overwrite its successors.
        // Never pass CUDA an overlapping copy. The balanced path needs one
        // copy per row; a wider primary on an asymmetric split uses backwards
        // disjoint segments sized to the actual displacement (no third buffer).
        for (int t = T - 1; t >= 1; --t) {
            const size_t shift = size_t(t)*right;
            for (size_t end = left; end;) {
                const size_t count = std::min(shift,end);
                end -= count;
                if (!copy(false,size_t(t)*width+end,size_t(t)*left+end,count)) return false;
            }
        }
        for (int t = 0; t < T; ++t)
            if (!copy(true, size_t(t) * width + left, size_t(t) * right, right)) return false;
        return true;
    }

};

}  // namespace strata::core
