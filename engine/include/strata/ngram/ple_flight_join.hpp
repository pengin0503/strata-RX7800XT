#pragma once

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::ngram {

// Optional, bounded fan-out for already submitted disk reads. All accesses
// are serialized by PleReader's submission/completion lock. The direct-map
// index may miss under collision, never join a different read's bytes.
class PleFlightJoin {
    static constexpr uint32_t absent = UINT32_MAX;
    static constexpr uint64_t page = 4096;

    struct Entry { uint64_t page_no = 0; uint32_t slot = absent; };
    struct Extent {
        uint64_t offset = 0;
        uint32_t length = 0, first = absent, end = absent, required = 0;
    };

public:
    struct Use {
        uint8_t* dst = nullptr;
        uint32_t offset = 0, row = 0, ticket = 0, next = absent;
    };

    // Issue owns this unpublished list until all possibly throwing plan
    // work finishes. No read completion can observe a borrowed destination
    // from an issue() that failed before returning its ticket.
    struct Stage { uint32_t first = absent, end = absent; };

    explicit PleFlightJoin(uint32_t depth) : extents_(depth) {
        size_t count = 128;
        while (count < size_t{4} * depth) count <<= 1;
        index_.resize(count);
        uses_.resize((std::min)(size_t{4096}, size_t{8} * depth));
        if (!uses_.empty()) free_ = 0;
        for (uint32_t i = 1; i < uses_.size(); ++i) uses_[i - 1].next = i;
    }

    bool active() const noexcept { return active_ != 0; }

    // Only accepted demand reads publish here. Keepalive and unsubmitted
    // jobs can't manufacture a completion for a dependent ticket.
    void publish(uint32_t slot, uint64_t offset, uint32_t length) noexcept {
        auto& x = extents_[slot];
        assert(!x.length && length && x.first == absent);
        x.offset = offset;
        x.length = length;
        ++active_;
        for_pages(x, [&](uint64_t p) { index_[bucket(p)] = {p, slot}; });
    }

    bool stage(Stage& pending, uint64_t at, uint32_t row_bytes,
               uint8_t* dst, uint32_t row) noexcept {
        if (free_ == absent) return false;
        const uint64_t p = at / page;
        const auto& e = index_[bucket(p)];
        if (e.slot == absent || e.page_no != p) return false;
        const auto& x = extents_[e.slot];
        if (at < x.offset) return false;
        const uint64_t delta = at - x.offset;
        if (delta > x.length || row_bytes > x.length - delta) return false;
        const uint32_t i = free_;
        free_ = uses_[i].next;
        // While staged, ticket stores the target slot, not a ticket ID.
        uses_[i] = {dst, (uint32_t)delta, row, e.slot, absent};
        if (pending.end != absent) uses_[pending.end].next = i;
        else pending.first = i;
        pending.end = i;
        return true;
    }

    void rollback(Stage& pending) noexcept {
        if (pending.first != absent) {
            uses_[pending.end].next = free_;
            free_ = pending.first;
            pending = {};
        }
    }

    void commit(Stage& pending, uint32_t ticket, uint32_t row_bytes) noexcept {
        for (uint32_t i = pending.first; i != absent;) {
            auto& u = uses_[i];
            const uint32_t next = u.next;
            auto& x = extents_[u.ticket];
            assert(x.length);  // still under the same reader lock, no slot was reaped
            u.ticket = ticket;
            u.next = absent;
            if (x.end != absent) uses_[x.end].next = i;
            else x.first = i;
            x.end = i;
            x.required = (std::max)(x.required, u.offset + row_bytes);
            i = next;
        }
        pending = {};
    }

    bool short_read(uint32_t slot, uint32_t bytes) const noexcept {
        return extents_[slot].required > bytes;
    }

    // Unpublish before releasing the slot. If a later read mapped the
    // same page, its index entry belongs to that slot and is untouched.
    template <class Fn>
    void retire(uint32_t slot, Fn fn) noexcept {
        auto& x = extents_[slot];
        if (!x.length) return;
        for_pages(x, [&](uint64_t p) {
            auto& e = index_[bucket(p)];
            if (e.page_no == p && e.slot == slot) e.slot = absent;
        });
        for (uint32_t i = x.first; i != absent;) {
            fn(uses_[i]);
            const uint32_t next = uses_[i].next;
            uses_[i].next = free_;
            free_ = i;
            i = next;
        }
        x = {};
        --active_;
    }

private:
    size_t bucket(uint64_t p) const noexcept {
        const uint64_t h = p * 0x9E3779B97F4A7C15ull;
        return (size_t)(h ^ (h >> 32)) & (index_.size() - 1);
    }

    template <class Fn>
    static void for_pages(const Extent& x, Fn fn) noexcept {
        // Accepted DirectFile requests are inside signed off_t.
        const uint64_t first = x.offset / page, last = (x.offset + x.length - 1) / page;
        for (uint64_t p = first; p <= last; ++p) fn(p);
    }

    std::vector<Entry> index_;
    std::vector<Extent> extents_;
    std::vector<Use> uses_;
    uint32_t free_ = absent, active_ = 0;
};

}  // namespace strata::ngram
