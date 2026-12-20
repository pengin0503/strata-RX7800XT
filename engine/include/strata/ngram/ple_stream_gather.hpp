#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>

namespace strata::ngram {

// Only coalesce hints; never permute the actual gather. Sort row numbers
// (4 B) rather than two machine addresses per row. Merge overlapping and
// immediately adjacent pages, but never bridge a single unrequested page.
// Keep the last byte within the mapping even for a partial final page.
template<class Hint>
bool ple_page_hints(uintptr_t base, size_t rb, uint64_t count, const uint32_t* rows,
                    size_t n, size_t page, Hint&& hint) {
    if (!base || !rb || !page || !rows || count > (UINTPTR_MAX - base) / rb) return false;
    constexpr size_t window = 4096;
    uint32_t order[window];
    bool ok = true;
    while (n) {
        const size_t batch = (std::min)(n, window);
        const uint32_t* ids = rows;
        if (!std::is_sorted(rows, rows + batch)) {
            std::copy_n(rows, batch, order);
            std::sort(order, order + batch);
            ids = order;
        }
        uintptr_t start = 0, end = 0;  // inclusive, unrounded last byte
        for (size_t i = 0; i < batch && ids[i] < count; ++i) {
            if (i && ids[i] == ids[i-1]) continue;
            const uintptr_t at = base + size_t(ids[i]) * rb;
            const uintptr_t first = at - at % page;
            if (!end || (first > end && first - end > page)) {
                if (end) ok &= hint(start, size_t(end - start + 1));
                start = first;
            }
            end = at + rb - 1;
        }
        if (end) ok &= hint(start, size_t(end - start + 1));
        n -= batch; rows += batch;
    }
    return ok;
}

// One-shot record of successful hints. Ownership is per open table, under
// its existing mutex. A hit suppresses only madvise, not the actual load.
template<size_t Capacity>
struct PleHintReceipt {
    uint32_t keys[Capacity];
    size_t n = 0;
    void record(const uint32_t* rows, size_t count) {
        if (count > Capacity - n) n = 0;
        if (count > Capacity) return;
        std::copy_n(rows, count, keys + n);
        n += count;
    }
    bool consume(const uint32_t* rows, size_t count) {
        const bool hit = n && n == count && std::equal(keys, keys + n, rows);
        n = 0;
        return hit;
    }
};

// At most two bounded raw chunks; issue the next before decoding the current.
// Reader::collect must retire the ticket even on I/O failure. Decode is called
// only with collected data; the other chunk must remain alive through collect.
// Caller serializes Reader access and keeps the output private until success.
template<class Reader, class Decode>
bool stream_ple_gather(Reader& reader, const uint32_t* rows, size_t n, size_t rb,
                       size_t chunk, Decode&& decode, std::string& err) {
    if (!n) return true;
    if (!rows || !rb || !chunk || n > (std::numeric_limits<size_t>::max)() / rb) {
        err = "stream_ple_gather: invalid geometry";
        return false;
    }
    const size_t first = (std::min)(n, chunk);
    const size_t second = (std::min)(n - first, chunk);
    // Both buffers are fully written by the reader before decode.
    std::unique_ptr<uint8_t[]> storage(new uint8_t[(first + second) * rb]);
    uint8_t* current = storage.get();
    uint8_t* spare = current + first * rb;
    size_t at = 0, count = first;
    auto ticket = reader.issue(rows, count, current);
    for (;;) {
        if (!reader.collect(ticket, err)) return false;
        const size_t next_at = at + count;
        const size_t next_count = (std::min)(n - next_at, chunk);
        if (next_count) ticket = reader.issue(rows + next_at, next_count, spare);
        try {
            decode(at, count, current);
        } catch (...) {
            if (next_count) {
                std::string ignored;
                (void) reader.collect(ticket, ignored);
            }
            throw;
        }
        if (!next_count) return true;
        std::swap(current, spare);
        at = next_at;
        count = next_count;
    }
}

// Decode disjoint contiguous row ranges with the existing persistent team.
// At least 256 rows per participating worker; partition by the actual team
// size, without multiplying n by the worker index (overflow-safe).
template<class Pool, class Decode>
void parallel_ple_decode(Pool& pool, size_t n, Decode&& decode) {
    const unsigned threads = static_cast<unsigned>((std::min<size_t>)(pool.size(), n / 256));
    if (threads <= 1) { decode(0, n); return; }
    const size_t q = n / threads, rem = n % threads;
    pool.run(threads, [&](unsigned tid) {
        const size_t lo = q * tid + (std::min<size_t>)(tid, rem);
        decode(lo, lo + q + (tid < rem));
    });
}

}  // namespace strata::ngram
