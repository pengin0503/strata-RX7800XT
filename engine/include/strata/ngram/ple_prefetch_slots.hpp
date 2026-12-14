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
    void clear() noexcept { count_ = 0; }

    // Append only missing exact token keys, without touching existing slots.
    // Return false without submitting anything if the bounded store is full.
    template <class Reader>
    bool append(Reader& reader, const uint32_t* rows, size_t tokens, size_t rb) {
        if (!rows || tokens > Capacity || rb == 0 || rb > MaxRowBytes) return false;
        std::array<size_t, Capacity> missing;
        size_t n = 0;
        constexpr size_t bytes = Heads * sizeof(uint32_t);
        for (size_t t = 0; t < tokens; ++t) {
            const uint32_t* p = rows + t * Heads;
            size_t i = 0;
            while (i < count_ && std::memcmp(key(i), p, bytes) != 0) ++i;
            if (i != count_) continue;
            size_t j = 0;
            while (j < n && std::memcmp(rows + missing[j] * Heads, p, bytes) != 0) ++j;
            if (j != n) continue;
            if (n == Capacity - count_) return false;
            missing[n++] = t;
        }
        if (!n) return true;
        if (count_ >= Capacity || n > Capacity - count_) return false;
        const size_t first = count_;
        for (size_t i = 0; i < n; ++i) {
            const size_t slot = first + i;
            std::memcpy(keys_.data() + slot * Heads, rows + missing[i] * Heads, bytes);
            root_[slot] = first;
        }
        status_[first] = 0;
        tickets_[first] = reader.issue(key(first), n * Heads, raw_.data() + first * Heads * rb);
        count_ += n;
        return true;
    }

    // Match a bounded window against existing immutable slots. With extend
    // enabled, issue all missing exact keys before collecting any old ticket,
    // but only for a partial hit and only when they fit in the same store.
    // Caller provides tokens <= Capacity, matched[tokens], used[Capacity].
    template <class Reader>
    size_t match_window(Reader& reader, const uint32_t* rows, size_t tokens, size_t rb,
                        bool extend, size_t* matched, bool* used) {
        const auto match = [&] {
            for (size_t i = 0; i < count_; ++i) used[i] = false;
            size_t misses = 0;
            for (size_t t = 0; t < tokens; ++t) {
                size_t i = 0;
                while (i < count_ && std::memcmp(key(i), rows + t * Heads,
                                                  Heads * sizeof(uint32_t)) != 0) ++i;
                matched[t] = i;
                if (i < count_) used[i] = true;
                else ++misses;
            }
            return misses;
        };
        size_t misses = match();
        if (extend && misses && misses < tokens && append(reader, rows, tokens, rb))
            misses = match();
        return misses;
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
    size_t count_ = 0;
    std::array<uint32_t, Capacity * Heads> keys_{};
    std::array<uint8_t, Capacity * Heads * MaxRowBytes> raw_{};
    std::array<Ticket, Capacity> tickets_{};
    std::array<size_t, Capacity> root_{};
    std::array<uint8_t, Capacity> status_{};
};

} // namespace strata::ngram
