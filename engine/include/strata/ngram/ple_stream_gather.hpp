#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>

namespace strata::ngram {

// At most two bounded raw chunks; issue the next before decoding the current.
// Reader::collect must retire the ticket even on I/O failure. Decode is called
// only with collected data; the other chunk must remain alive through collect.
// Caller serializes Reader access and keeps the output private until success.
template<class Reader, class Decode>
bool stream_ple_gather(Reader& reader, const uint32_t* rows, size_t n, size_t rb,
                       size_t chunk, Decode&& decode, std::string& err) {
    if (!n) return true;
    if (!rows || !rb || !chunk || n > std::numeric_limits<size_t>::max() / rb) {
        err = "stream_ple_gather: invalid geometry";
        return false;
    }
    const size_t first = std::min(n, chunk);
    const size_t second = std::min(n - first, chunk);
    // Both buffers are fully written by the reader before decode.
    std::unique_ptr<uint8_t[]> storage(new uint8_t[(first + second) * rb]);
    uint8_t* current = storage.get();
    uint8_t* spare = current + first * rb;
    size_t at = 0, count = first;
    auto ticket = reader.issue(rows, count, current);
    for (;;) {
        if (!reader.collect(ticket, err)) return false;
        const size_t next_at = at + count;
        const size_t next_count = std::min(n - next_at, chunk);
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
    const unsigned threads = static_cast<unsigned>(std::min<size_t>(pool.size(), n / 256));
    if (threads <= 1) { decode(0, n); return; }
    const size_t q = n / threads, rem = n % threads;
    pool.run(threads, [&](unsigned tid) {
        const size_t lo = q * tid + std::min<size_t>(tid, rem);
        decode(lo, lo + q + (tid < rem));
    });
}

}  // namespace strata::ngram
