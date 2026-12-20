#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

namespace strata::core {

// In-memory only. One lineage never mixes different hidden widths. The live
// log and its parked branches share chunks until a writer changes their bytes.
struct Df2HostLog {
    static constexpr size_t chunk_rows = 256;
    struct Chunk {
        // The old Swift vectors zero-filled 576 KiB per 256-row chunk
        // before the first store. Only ok[] is readable before publication.
        // Keep the Flash-Next payload's existing value initialization.
        struct SwiftRows {
            int8_t codes[chunk_rows * 2048];
            float scales[chunk_rows * 64];
        };
        std::unique_ptr<SwiftRows> swift;
        std::vector<int8_t> q;
        std::vector<float> d;
        std::array<uint8_t, chunk_rows> ok{};
        explicit Chunk(size_t width) {
            if (width == 2048) swift.reset(new SwiftRows); // intentionally not value-initialized
            else {
                q.resize(chunk_rows * width);
                d.resize(chunk_rows * (width / 32));
            }
        }
        size_t width() const { return swift ? 2048 : q.size()/chunk_rows; }
        size_t bytes() const { return chunk_rows * (width() + width()/8 + 1); }
        int8_t* codes() { return swift ? swift->codes : q.data(); }
        float* scales() { return swift ? swift->scales : d.data(); }
        const int8_t* codes() const { return swift ? swift->codes : q.data(); }
        const float* scales() const { return swift ? swift->scales : d.data(); }

        // Detach a parked page without reading holes, the truncated tail,
        // or the span a store is about to overwrite. Neither owner can
        // subsequently observe stale bytes via gather().
        std::shared_ptr<Chunk> without(size_t first, size_t end) const {
            if (first > end) first = end;
            if (end > chunk_rows) end = chunk_rows;
            if (first > end) first = end;
            auto next = std::make_shared<Chunk>(swift ? 2048 : 0);
            if (!swift) {
                next->q = q;
                next->d = d;
                next->ok = ok;
                std::fill(next->ok.begin()+first, next->ok.begin()+end, uint8_t{0});
                return next;
            }
            const auto retain = [&](size_t lo, size_t hi) {
                while (lo < hi) {
                    if (!ok[lo]) { ++lo; continue; }
                    size_t stop = lo + 1;
                    while (stop < hi && ok[stop]) ++stop;
                    std::memcpy(next->codes()+lo*2048, codes()+lo*2048, (stop-lo)*2048);
                    std::memcpy(next->scales()+lo*64, scales()+lo*64, (stop-lo)*64*sizeof(float));
                    std::fill(next->ok.begin()+lo, next->ok.begin()+stop, uint8_t{1});
                    lo = stop;
                }
            };
            retain(0, first);
            retain(end, chunk_rows);
            return next;
        }
    };
    std::vector<int32_t> hist;
    std::vector<std::shared_ptr<Chunk>> chunks;

    bool covers(const int32_t* ids, int64_t n) const {
        return n == 0 || (ids && n > 0 && (uint64_t)n <= hist.size() &&
                          std::memcmp(hist.data(), ids, (size_t)n * sizeof(int32_t)) == 0);
    }

    bool logged(int64_t pos) const {
        if (pos < 0) return false;
        const uint64_t c = static_cast<uint64_t>(pos) / chunk_rows;
        if (c >= chunks.size()) return false;
        return chunks[static_cast<size_t>(c)] && chunks[static_cast<size_t>(c)]->ok[static_cast<size_t>(static_cast<uint64_t>(pos) % chunk_rows)];
    }

    uint64_t bytes() const {
        uint64_t b = hist.capacity() * sizeof(int32_t);
        for (const auto& ch : chunks)
            if (ch) b += ch->bytes();
        return b;
    }

    // Keep the old stash admission charge even when the physical Qwen4
    // payload shrinks. Otherwise an extra hit could change later proposals.
    uint64_t charge() const {
        uint64_t b = hist.capacity() * sizeof(int32_t);
        for (const auto& ch : chunks)
            if (ch) b += chunk_rows * (2560 + 80 * sizeof(float) + 1);
        return b;
    }

    bool store(int64_t pos, int rows, size_t width, const int8_t* q, const float* d) {
        if (pos < 0 || rows <= 0 || !q || !d || (width != 2048 && width != 2560)) return false;
        const uint64_t p0 = static_cast<uint64_t>(pos);
        const uint64_t row_cnt = static_cast<uint64_t>(rows);
        if (row_cnt > std::numeric_limits<uint64_t>::max() - p0) return false;
        const uint64_t end64 = p0 + row_cnt;
        if (end64 > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) return false;
        const size_t scales = width / 32;
        const uint64_t first_c = p0 / chunk_rows;
        const uint64_t last_c = (end64 - 1) / chunk_rows;
        for (uint64_t c = first_c; c <= last_c && c < chunks.size(); ++c) {
            if (chunks[static_cast<size_t>(c)] && chunks[static_cast<size_t>(c)]->width() != width) return false;
        }
        for (size_t p = static_cast<size_t>(p0), end = static_cast<size_t>(end64); p < end;) {
            const size_t c = p / chunk_rows, r = p % chunk_rows;
            const size_t count = std::min(end - p, chunk_rows - r);
            if (chunks.size() <= c) chunks.resize(c + 1);
            auto& ch = chunks[c];
            if (!ch) ch = std::make_shared<Chunk>(width);
            else if (ch.use_count() > 1) ch = ch->without(r, r+count);
            std::memcpy(ch->codes() + r * width, q, count * width);
            std::memcpy(ch->scales() + r * scales, d, count * scales * sizeof(float));
            std::fill_n(ch->ok.data() + r, count, uint8_t{1});
            p += count;
            q += count * width;
            d += count * scales;
        }
        return true;
    }

    // Sparse rebuilds can have holes (already-live or never-logged rows).
    // Coalesce only consecutive positions inside a single owned chunk.
    bool gather(const std::vector<int32_t>& pos, size_t width, int8_t* q, float* d) const {
        if (!q || !d || (width != 2048 && width != 2560)) return false;
        const size_t scales = width / 32;
        for (size_t i = 0; i < pos.size();) {
            if (pos[i] < 0) return false;
            const size_t p = (size_t)pos[i], c = p / chunk_rows, r = p % chunk_rows;
            if (c >= chunks.size() || !chunks[c] || chunks[c]->width() != width) return false;
            const auto& ch = *chunks[c];
            size_t count = 0;
            const size_t limit = std::min(pos.size() - i, chunk_rows - r);
            while (count < limit && pos[i + count] >= 0 && (size_t)pos[i + count] == p + count) {
                if (!ch.ok[r + count]) return false;
                ++count;
            }
            std::memcpy(q + i * width, ch.codes() + r * width, count * width);
            std::memcpy(d + i * scales, ch.scales() + r * scales, count * scales * sizeof(float));
            i += count;
        }
        return true;
    }

    void truncate(int64_t keep) {
        if (keep <= 0) { chunks.clear(); return; }
        const uint64_t n64 = static_cast<uint64_t>(keep);
        const uint64_t c64 = n64 / chunk_rows;
        if (c64 >= chunks.size()) return;
        const size_t c = static_cast<size_t>(c64), r = static_cast<size_t>(n64 % chunk_rows);
        chunks.resize(c + 1);
        auto& ch = chunks[c];
        if (r == 0) { ch.reset(); return; }
        if (!ch || std::find(ch->ok.begin() + r, ch->ok.end(), uint8_t{1}) == ch->ok.end()) return;
        if (ch.use_count() > 1) ch = ch->without(r, chunk_rows);
        else std::fill(ch->ok.begin() + r, ch->ok.end(), uint8_t{0});
    }
};

// Parked entries are immutable until taken. Charge once per insertion
// (legacy admission budget); the reported physical width remains separate.
class Df2HostStash {
    struct Entry { Df2HostLog log; uint64_t charge; };
    std::deque<Entry> entries_;
    uint64_t charged_ = 0;
public:
    size_t size() const noexcept { return entries_.size(); }
    const Df2HostLog& operator[](size_t i) const { return entries_[i].log; }
    size_t push(Df2HostLog&& log, uint64_t budget) {
        const uint64_t charge = log.charge();
        entries_.push_back({std::move(log), charge});
        charged_ += charge;
        size_t evicted = 0;
        while (charged_ > budget) {
            charged_ -= entries_.front().charge;
            entries_.pop_front();
            ++evicted;
        }
        return evicted;
    }
    Df2HostLog take(size_t i) {
        auto it = entries_.begin() + static_cast<std::ptrdiff_t>(i);
        Df2HostLog got = std::move(it->log);
        charged_ -= it->charge;
        entries_.erase(it);
        return got;
    }
    uint64_t bytes() const {
        uint64_t total = 0;
        for (const Entry& e : entries_) total += e.log.bytes();
        return total;
    }
    void clear() { entries_.clear(); charged_ = 0; }
};

// With no log, only tiles intersecting the retained ring matter. Keep the
// first partial tile intact; the optional tail plan can reduce it further.
inline constexpr int64_t df2_first_context_batch(bool logging, int64_t n, int slots, int batch) {
    return logging || batch <= 0 || slots < 0 || n <= slots ? 0 : ((n - slots) / batch) * batch;
}

// A deferred-tap batch crosses the pinned ring at most once. Callers
// supply a nonnegative absolute position and 1..ring live rows.
struct Df2DeferredReplaySpan { int slot, first, second; };
inline constexpr Df2DeferredReplaySpan df2_deferred_replay_span(int64_t pos, int rows, int ring) {
    if (ring <= 0 || rows <= 0 || pos < 0) return {0, 0, 0};
    const int slot = (int)(pos % ring);
    const int first = std::min(rows, ring - slot);
    return {slot, first, rows - first};
}

// Only a staging slot that is about to be reused needs its own fence:
// the terminal stream synchronization already covers both final slots.
inline constexpr bool df2_log_needs_fence(int64_t remaining, int batch) {
    return remaining > 2LL*batch;
}

// Pre-warm common committed widths only. Wider context updates remain
// legal: the regular per-width graph miss path captures them on demand.
inline constexpr int df2_warm_graphs(bool compact, int drafts) {
    return compact && drafts >= 1 && drafts < 7 ? drafts + 1 : 8;
}

// On HIP df2_gemm dispatches each consecutive 8-column tile independently.
// Only complete tiles overwritten by later positions before the next draft
// can be dropped. With logging, fc and hidden_norm still feed every log row.
struct Df2ContextTail { int drop_fc, drop_kv; };
inline constexpr Df2ContextTail df2_context_tail(bool enabled, bool logging, int64_t remaining, int rows, int slots) {
    if (!enabled || slots < 0 || rows <= 0 || remaining <= slots) return {0, 0};
    const int dead = (int)std::min<int64_t>(remaining - slots, rows) / 8 * 8;
    return {logging ? 0 : dead, dead};
}

}  // namespace strata::core
