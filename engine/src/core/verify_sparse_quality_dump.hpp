// Host-only Swift diagnostic framing. It never changes verification/sampling.
#pragma once

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <limits>
#include <cstdio>
#include <cstring>
#include <utility>
#include <vector>

namespace strata::core::sparse_quality_dump {

constexpr int kSwiftVocab = 248320;
constexpr int kMaxRows = 8;
constexpr std::int64_t kMaxPosition = 1048576;

struct Range {
    std::int64_t first = -1;
    std::int64_t stop = -1;

    bool valid() const noexcept {
        return first >= 0 && first < stop && stop <= kMaxPosition && stop - first <= kMaxRows;
    }
    static Range parse(const char* s) noexcept {
        if (!s) return {};
        const char* sep = std::strchr(s, ':');
        if (!sep) return {};
        const char* end = sep + std::strlen(sep);
        Range r;
        const auto a = std::from_chars(s, sep, r.first);
        const auto b = std::from_chars(sep + 1, end, r.stop);
        return a.ec == std::errc{} && a.ptr == sep && b.ec == std::errc{} && b.ptr == end && r.valid()
            ? r : Range{};
    }
    std::pair<int, int> rows(std::int64_t anchor, int count) const noexcept {
        if (count <= 0) return {0, 0};
        const auto end = anchor > (std::numeric_limits<std::int64_t>::max)() - count
            ? (std::numeric_limits<std::int64_t>::max)()
            : anchor + count;
        const auto lo = (std::max)(first, anchor), hi = (std::min)(stop, end);
        return hi > lo ? std::make_pair(int(lo - anchor), int(hi - lo)) : std::make_pair(0, 0);
    }
};

class Writer {
public:
    explicit Writer(Range range) : range_(range) {}
    // One fresh serial decode per file. Distinct anchors put a hard bound
    // of 8 references per selected position, even for all-rejected drafts.
    template <class Read>
    bool append(std::FILE* f, std::int64_t anchor, int width, std::int64_t vocab, Read&& read) {
        if (failed_ || !f || !range_.valid() || vocab != kSwiftVocab ||
            seq_ == (std::numeric_limits<std::int32_t>::max)() ||
            width < 1 || width > kMaxRows || anchor < 0 || anchor > kMaxPosition - width ||
            (seq_ == 0 ? width != 1 : (anchor <= prev_ || anchor > prev_ + prev_width_))) {
            failed_ = true;
            return false;
        }
        const auto [first, count] = range_.rows(anchor, width);
        if (count > 0) {
            values_.resize(std::size_t(count) * kSwiftVocab);
            if (!read(values_.data(), first, count)) {
                failed_ = true;
                return false;
            }
        }
        // Same native little-endian layout as LOGS, with a distinct prelude
        // so a full-dump reader never confuses missing payload with a row.
        const std::uint32_t version = 1;
        const std::int64_t interval[] = {range_.first, range_.stop};
        const std::int32_t header[] = {0x53474f4c, width, kSwiftVocab, seq_};
        const bool prefix = seq_ != 0 || (std::fwrite("SLOG", 4, 1, f) == 1 &&
            std::fwrite(&version, sizeof version, 1, f) == 1 &&
            std::fwrite(interval, sizeof interval, 1, f) == 1);
        if (!prefix || std::fwrite(header, sizeof header, 1, f) != 1 ||
            std::fwrite(&anchor, sizeof anchor, 1, f) != 1 ||
            (count && std::fwrite(values_.data(), sizeof(float), values_.size(), f) != values_.size()) ||
            ((count || seq_ == 0) && std::fflush(f) != 0)) {
            failed_ = true;
            return false;
        }
        prev_ = anchor;
        prev_width_ = width;
        ++seq_;
        return true;
    }

private:
    Range range_;
    std::vector<float> values_;
    std::int64_t prev_ = -1;
    int prev_width_ = 0;
    std::int32_t seq_ = 0;
    bool failed_ = false;
};

}  // namespace strata::core::sparse_quality_dump
