#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <vector>

namespace strata::spec {

// Experiments on one fixed, greedy, two-draft CLI workload. Never let a
// cached graph that omits confidence serve a consumer of probabilities.
enum class FixedT3 { off, ids, relay };

inline FixedT3 fixed_t3_mode(const char* ids, const char* relay, const char* joined,
                             bool eligible, int rows, int64_t vocab) {
    const auto on = [](const char* s) { return s && std::strcmp(s, "1") == 0; };
    if (!eligible || rows != 3 || vocab != 95324 || on(joined) || on(ids) == on(relay))
        return FixedT3::off;
    return on(ids) ? FixedT3::ids : FixedT3::relay;
}

// A suffix index over the prompt and committed IDs only. Do not speculate
// on the *first* token: the real MTP proposal must confirm the witness.
// A conflict revokes the short vote. A hash collision can evict a witness
// but can never manufacture one: compare the full anchor in both cases.
class MtpTailRelay {
public:
    struct Offer {
        int32_t first = -1, second = -1;
        explicit operator bool() const { return first >= 0 && second >= 0; }
        int32_t tail_for(int32_t neural) const { return *this && neural == first ? second : -1; }
    };

    void start() {
        index_.assign(8192, Entry{});
        history_.fill(-1);
        size_ = cooldown_ = 0;
    }

    void append(int32_t id) {
        if (index_.empty() || id < 0) return;
        if (cooldown_) --cooldown_;
        if (size_ >= 4) {
            // Before shifting, the last word is the old first proposal.
            auto& e = index_[bucket(history_.data() + 4)];
            const bool agrees = e.span && std::equal(history_.begin() + 4, history_.end(), e.prefix.begin() + 4)
                                 && e.second == id;
            e = {history_, id, size_ - 1, agrees};
        }
        std::move(history_.begin() + 1, history_.end(), history_.begin());
        history_.back() = id;
        if (size_ < 8) ++size_;
    }

    Offer offer() const {
        if (size_ < 3 || cooldown_) return {};
        const auto& e = index_[bucket(history_.data() + 5)];
        if (!e.span) return {};
        const int need = e.repeated ? 3 : 7;
        if (size_ < need || e.span < need ||
            !std::equal(history_.end() - need, history_.end(), e.prefix.begin() + (7 - need))) return {};
        return {e.prefix[7], e.second};
    }

    // A first-proposal mismatch reveals nothing about the offered tail.
    void verdict(int accepted) { if (accepted == 1) cooldown_ = 64; }

private:
    struct Entry {
        std::array<int32_t, 8> prefix;  // up to 7 committed anchor IDs, then first proposal
        int32_t second;
        int span;
        bool repeated;
    };
    static uint32_t bucket(const int32_t* p) {
        return (uint32_t(p[0]) * 0x9e3779b1u + uint32_t(p[1]) * 0x85ebca77u +
                uint32_t(p[2]) * 0xc2b2ae3du) >> 19;
    }
    std::vector<Entry> index_;
    std::array<int32_t, 8> history_{};
    int size_ = 0, cooldown_ = 0;
};

}  // namespace strata::spec
