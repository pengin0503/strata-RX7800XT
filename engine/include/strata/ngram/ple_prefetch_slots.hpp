#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>

namespace strata::ngram {

// Caller serializes access and collects every issued ticket before clear().
// Keys and raw buffers stay at fixed addresses; a group uses contiguous
// row-major storage at the active row width, not the maximum format width.
template <size_t Heads, size_t Capacity, size_t MaxRowBytes, class Ticket>
class PlePrefetchSlots {
public:
    PlePrefetchSlots() = default;
    PlePrefetchSlots(const PlePrefetchSlots&) = delete;
    PlePrefetchSlots& operator=(const PlePrefetchSlots&) = delete;
    size_t size() const noexcept { return count_; }
    const uint32_t* key(size_t slot) const noexcept { return keys_.data() + slot * Heads; }
    const uint8_t* raw(size_t slot, size_t rb) const noexcept { return raw_.data() + slot * Heads * rb; }
    const Ticket& ticket(size_t slot) const noexcept { return tickets_[root_[slot]]; }
    void clear() noexcept { count_ = 0; active_rb_ = 0; }

    // Append only missing exact token keys, without touching existing slots.
    // Return false without submitting anything if the bounded store is full.
    template <class Reader>
    bool append(Reader& reader, const uint32_t* rows, size_t tokens, size_t rb) {
        if (!rows || tokens > Capacity || rb == 0 || rb > MaxRowBytes ||
            (count_ > 0 && rb != active_rb_)) return false;
        std::array<size_t, Capacity> missing;
        size_t n = 0;
        for (size_t t = 0; t < tokens; ++t) {
            const uint32_t* p = rows + t * Heads;
            if (find(p) != count_) continue;
            size_t j = 0;
            while (j < n && !same(rows + missing[j] * Heads, p)) ++j;
            if (j != n) continue;
            if (n == Capacity - count_) return false;
            missing[n++] = t;
        }
        return !n || issue_missing(reader, rows, missing.data(), n, rb);
    }

    // Match a bounded window against existing immutable slots. With extend
    // enabled, issue all missing exact keys before collecting any old ticket,
    // but only for a partial hit and only when they fit in the same store.
    // Caller provides tokens <= Capacity, matched[tokens], used[Capacity].
    template <class Reader>
    size_t match_window(Reader& reader, const uint32_t* rows, size_t tokens, size_t rb,
                        bool extend, size_t* matched, bool* used) {
        const size_t old_count = count_;
        for (size_t i = 0; i < old_count; ++i) used[i] = false;
        if (!rows || !matched || tokens > Capacity) return tokens;
        size_t misses = 0;
        for (size_t t = 0; t < tokens; ++t) {
            const size_t i = find(rows + t * Heads);
            matched[t] = i;
            if (i < old_count) used[i] = true;
            else ++misses;
        }
        if (!extend || !misses || misses == tokens || old_count == Capacity ||
            rb == 0 || rb > MaxRowBytes || (old_count > 0 && rb != active_rb_)) return misses;

        std::array<size_t, Capacity> missing, new_slots;
        size_t n = 0;
        for (size_t t = 0; t < tokens; ++t) {
            if (matched[t] != old_count) continue;
            // Retain exact hits. Compare misses only against the staged new
            // keys, in first occurrence order; no second scan of old slots.
            size_t i = 0;
            while (i < n && !same(rows + missing[i] * Heads, rows + t * Heads)) ++i;
            if (i == n) {
                if (n == Capacity - old_count) return misses;
                missing[n++] = t;
            }
            new_slots[t] = old_count + i;
        }
        if (!issue_missing(reader, rows, missing.data(), n, rb)) return misses;
        for (size_t t = 0; t < tokens; ++t)
            if (matched[t] == old_count) matched[t] = new_slots[t];
        for (size_t i = old_count; i < count_; ++i) used[i] = true;
        return 0;
    }

    // Every group is collected exactly once, even if the caller asks for
    // its slots out of order. Failed groups never expose a successful hit.
    template <class Reader>
    bool collect(Reader& reader, size_t slot, std::string& err) {
        const size_t root = root_[slot];
        if (!status_[root]) status_[root] = reader.collect(tickets_[root], err) ? 1 : 2;
        return status_[root] == 1;
    }

private:
    static bool same(const uint32_t* a, const uint32_t* b) noexcept {
        return std::memcmp(a, b, Heads * sizeof(uint32_t)) == 0;
    }
    size_t find(const uint32_t* p) const noexcept {
        size_t i = 0;
        while (i < count_ && !same(key(i), p)) ++i;
        return i;
    }

    template <class Reader>
    bool issue_missing(Reader& reader, const uint32_t* rows, const size_t* missing,
                       size_t n, size_t rb) {
        if (n > Capacity - count_) return false;
        const size_t first = count_;
        for (size_t i = 0; i < n; ++i) {
            const size_t slot = first + i;
            std::memcpy(keys_.data() + slot * Heads, rows + missing[i] * Heads, Heads * sizeof(uint32_t));
            root_[slot] = first;
        }
        status_[first] = 0;
        if (count_ == 0) active_rb_ = rb;
        tickets_[first] = reader.issue(key(first), n * Heads, raw_.data() + first * Heads * rb);
        count_ += n;
        return true;
    }

    size_t count_ = 0;
    size_t active_rb_ = 0;
    std::array<uint32_t, Capacity * Heads> keys_{};
    std::array<uint8_t, Capacity * Heads * MaxRowBytes> raw_{};
    std::array<Ticket, Capacity> tickets_{};
    std::array<size_t, Capacity> root_{};
    std::array<uint8_t, Capacity> status_{};
};

} // namespace strata::ngram
