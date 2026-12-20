#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

namespace strata::ngram {
// Index only, no page payload ownership. All calls must be serialized with
// the reader's submission/completion lock. Forget a slot BEFORE submitting
// any new I/O to it, even if the submit subsequently fails.
class PleRetiredPages {
public:
    static constexpr size_t page = 4096;
    static constexpr size_t capacity = 256;
    void clear() noexcept { entries_.fill({}); }
    void forget(uint64_t offset, const uint8_t* slot) noexcept {
        full_pages(offset, slot, 3 * page, [&](uint64_t off, const uint8_t* data) { erase(off, data); });
    }
    void publish(uint64_t offset, const uint8_t* slot, size_t bytes) noexcept {
        full_pages(offset, slot, bytes, [&](uint64_t off, const uint8_t* data) { put(off, data); });
    }
    bool copy_row(uint64_t at, size_t n, uint8_t* dst) const noexcept {
        if (!n || n > page || at > (std::numeric_limits<uint64_t>::max)() - (n - 1)) return false;
        const uint64_t first = at / page * page;
        const size_t in_page = static_cast<size_t>(at - first);
        const size_t head = n < page - in_page ? n : page - in_page;
        const uint8_t* a = find(first);
        if (!a) return false;
        const uint8_t* b = head < n ? find(first + page) : nullptr;
        if (head < n && !b) return false;
        std::memcpy(dst, a + in_page, head);
        if (b) std::memcpy(dst + head, b, n - head);
        return true;
    }
private:
    // Disk position, not slot alignment, determines the indexable page.
    // A narrow read can begin inside page 0 yet include all of page 1.
    template <class Fn>
    static void full_pages(uint64_t offset, const uint8_t* slot, size_t bytes, Fn fn) noexcept {
        const size_t skip = (page - offset % page) % page;
        const uint64_t limit = (std::numeric_limits<uint64_t>::max)();
        if (!slot || bytes < skip + page || offset > limit - skip) return;
        const uint64_t first = offset + skip;
        fn(first, slot + skip);
        if (bytes >= skip + 2 * page && first <= limit - page)
            fn(first + page, slot + skip + page);
    }

    struct Entry { uint64_t offset = 0; const uint8_t* data = nullptr; };
    std::array<Entry, capacity> entries_{};
    static size_t index(uint64_t offset) noexcept {
        const uint64_t h = (offset / page) * 0x9E3779B97F4A7C15ull;
        return static_cast<size_t>(h ^ (h >> 32)) & (capacity - 1);
    }
    const uint8_t* find(uint64_t offset) const noexcept {
        const auto& e = entries_[index(offset)];
        return e.offset == offset ? e.data : nullptr;
    }
    void put(uint64_t offset, const uint8_t* data) noexcept { entries_[index(offset)] = {offset, data}; }
    void erase(uint64_t offset, const uint8_t* data) noexcept {
        auto& e = entries_[index(offset)];
        if (e.offset == offset && e.data == data) e = {};
    }
};
} // namespace strata::ngram
