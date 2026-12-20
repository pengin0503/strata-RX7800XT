#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace strata::ngram {

// Both compact gathers and page jobs order by a 32-bit row. Its file
// position is monotone even for offsets above 4 GiB.
struct PleRowRadix {
    uint32_t counts[4][256]{};

    void add(uint32_t row) noexcept {
        for (unsigned p = 0; p < 4; ++p) ++counts[p][(row >> (8 * p)) & 255u];
    }

    // Use a representative row to recognize a constant digit in O(1).
    // Otherwise consume this histogram once as the stable scatter cursor.
    uint32_t* positions(unsigned p, uint32_t row, size_t n) noexcept {
        auto* count = counts[p];
        if (count[(row >> (8 * p)) & 255u] == n) return nullptr;
        uint32_t pos = 0;
        for (unsigned b = 0; b < 256; ++b) {
            const uint32_t size = count[b];
            count[b] = pos;
            pos += size;
        }
        return count;
    }
};

// Page offsets are distinct after deduplication; the first row of each
// page suffices. Reuse the retired hash slots as two index arrays.
// Return nullptr for identity order (including an in-place fallback).
template<class Job>
uint32_t* order_ple_jobs(std::vector<Job>& jobs, std::vector<uint32_t>& slots, bool indexed) {
    const size_t n = jobs.size();
    const auto less = [](const Job& a, const Job& b) { return a.offset < b.offset; };
    if (!indexed || n < 256 || n > slots.size() / 2) {
        std::sort(jobs.begin(), jobs.end(), less);
        return nullptr;
    }
    if (std::is_sorted(jobs.begin(), jobs.end(), less)) return nullptr;
    uint32_t* source = slots.data();
    uint32_t* target = source + n;
    PleRowRadix digits;
    for (size_t i = 0; i < n; ++i) {
        source[i] = static_cast<uint32_t>(i);
        digits.add(jobs[i].inline_use.row);
    }
    for (unsigned p = 0; p < 4; ++p) {
        auto* count = digits.positions(p, jobs.front().inline_use.row, n);
        if (!count) continue;
        for (size_t i = 0; i < n; ++i) {
            const uint32_t index = source[i];
            const uint32_t row = jobs[index].inline_use.row;
            target[count[(row >> (8 * p)) & 255u]++] = index;
        }
        std::swap(source, target);
    }
    return source;
}

// Only the queue-swap path needs the jobs themselves in sorted order.
// source[dst] = original index. Mark each completed cycle in the same array.
template<class Job>
void permute_ple_jobs(std::vector<Job>& jobs, uint32_t* source) {
    for (size_t at = 0; at < jobs.size(); ++at) {
        if (source[at] == at) continue;
        Job first = std::move(jobs[at]);
        size_t dst = at;
        while (source[dst] != at) {
            const size_t src = source[dst];
            jobs[dst] = std::move(jobs[src]);
            source[dst] = static_cast<uint32_t>(dst);
            dst = src;
        }
        jobs[dst] = std::move(first);
        source[dst] = static_cast<uint32_t>(dst);
    }
}
} // namespace strata::ngram
