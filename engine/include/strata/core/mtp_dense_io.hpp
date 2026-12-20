// Bounded host staging for the drafter's dense runtime pack.
#pragma once

#include "strata/core/mtp_dense_plan.hpp"
#include <algorithm>
#include <limits>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

namespace strata::core::mtp_dense_io {
inline constexpr size_t kWindowBytes = 16u << 20;

// Parse the text sidecars before trusting any size or allocating device memory.
// Keep optional geometry optional; a present, malformed field is not "absent".
struct ExpertIndex {
    std::string format;
    int gu = -1, down = -1;
    int64_t experts = 0, width = 0, ff = 0;
    uint64_t blob = 0;
};

inline bool read_expert_index(std::istream& in, ExpertIndex& out, std::string& err) {
    ExpertIndex next;
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream row(line);
        std::string key, extra;
        if (!(row >> key) || key[0] == '#') continue;
        // Each known field is single-assignment. Unknown keys are extensions.
        auto read = [&](auto& value, auto min) {
            return value < min && (row >> std::ws).peek() != '-' &&
                   (row >> value) && value >= min;
        };
        bool ok = false;
        if (key == "format") ok = next.format.empty() && (row >> next.format) &&
                                  (next.format == "native" || next.format == "s2");
        else if (key == "gu_type") ok = read(next.gu, 0);
        else if (key == "d_type") ok = read(next.down, 0);
        else if (key == "n_expert") ok = read(next.experts, 1);
        else if (key == "n_embd") ok = read(next.width, 1);
        else if (key == "n_ff") ok = read(next.ff, 1);
        else if (key == "blob_bytes") ok = read(next.blob, uint64_t{1});
        else continue;
        if (!ok || ((row >> extra) && extra[0] != '#')) {
            err = "mtp: malformed or duplicate experts.txt field: " + key;
            return false;
        }
    }
    if (in.bad() || !in.eof()) { err = "mtp: reading experts.txt failed"; return false; }
    if ((next.format == "native" && (next.gu < 0 || next.down < 0)) ||
        ((next.format.empty() || next.format == "s2") && (next.gu >= 0 || next.down >= 0))) {
        err = "mtp: incomplete native format/gu_type/d_type in experts.txt";
        return false;
    }
    out = std::move(next);
    return true;
}

template<class Tensor>
bool read_dense_index(std::istream& in, std::vector<Tensor>& out, std::string& err) {
    std::vector<Tensor> next;
    next.reserve(64);
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream row(line);
        Tensor t{};
        std::string extra;
        if (!(row >> t.name) || t.name[0] == '#') continue;
        if (!(row >> t.kind >> t.rows >> t.cols) || (row >> std::ws).peek() == '-' ||
            !(row >> t.off) || (row >> std::ws).peek() == '-' || !(row >> t.bytes) ||
            ((row >> extra) && extra[0] != '#')) {
            err = "mtp: malformed dense.txt line: " + line;
            return false;
        }
        next.push_back(std::move(t));
    }
    if (in.bad() || !in.eof()) { err = "mtp: reading dense.txt failed"; return false; }
    out = std::move(next);
    return true;
}

template<class Tensor>
bool validate(const std::vector<Tensor>& tensors, uint64_t file_bytes, std::string& err) {
    if (file_bytes == 0 || file_bytes > SIZE_MAX || tensors.empty()) {
        err = "mtp: empty or unaddressable dense.bin/index";
        return false;
    }
    std::vector<const Tensor*> ordered;
    ordered.reserve(tensors.size());
    std::unordered_set<std::string> names;
    names.reserve(tensors.size());
    for (const auto& t : tensors) {
        if (t.off > file_bytes || t.bytes > file_bytes - t.off) {
            err = "mtp: " + t.name + " lies outside dense.bin";
            return false;
        }
        if (!names.insert(t.name).second) {
            err = "mtp: duplicate dense.txt tensor " + t.name;
            return false;
        }
        const uint64_t stride = t.kind == "q8_0" ? 34 : t.kind == "f32" ? 4 : t.kind == "bf16" ? 2 : 0;
        const uint64_t mul = t.kind == "q8_0" ? 32 : 1;
        const uint64_t align = stride == 4 ? 4 : 2;
        const int64_t rows = t.rows, cols = t.cols;
        if (!stride || rows < 1 || cols < 1 || t.off % align || cols % mul ||
            (uint64_t) cols / mul > UINT64_MAX / stride) {
            err = "mtp: invalid dense.txt geometry for " + t.name;
            return false;
        }
        const uint64_t row_bytes = (uint64_t) cols / mul * stride;
        if ((uint64_t) rows > UINT64_MAX / row_bytes || (uint64_t) rows * row_bytes != t.bytes) {
            err = "mtp: dense.txt size does not match shape for " + t.name;
            return false;
        }
        ordered.push_back(&t);
    }
    std::sort(ordered.begin(), ordered.end(), [](const Tensor* a, const Tensor* b) { return a->off < b->off; });
    for (size_t i = 1; i < ordered.size(); ++i) {
        const auto& left = *ordered[i-1];
        const auto& right = *ordered[i];
        if (right.off - left.off < left.bytes) {
            err = "mtp: dense.txt tensors overlap (" + left.name + ", " + right.name + ")";
            return false;
        }
    }
    return true;
}

// A dense drafter addresses only the resolved roster, including when slots
// share an owner's plan or convert its projections to Q4. Drop whole 256 B
// holes (e.g. a historical sparse indexer), retaining the same alignment.
// The range list is in file order, NOT the order of MtpDenseId.
struct DenseRanges {
    struct Span { size_t source, bytes; };
    std::array<Span, kMtpDenseCount> spans{};
    size_t count = 0, bytes = 0;

    bool compact(MtpDensePlan& plan, uint64_t size) {
        if (!size || size > SIZE_MAX) return false;
        auto next = plan;
        std::array<MtpDensePlan::Entry*, kMtpDenseCount> order;
        for (size_t i = 0; i < order.size(); ++i) order[i] = &next.slots[i];
        std::sort(order.begin(), order.end(), [](auto a, auto b) { return a->off < b->off; });
        DenseRanges out;
        size_t end = 0;
        for (auto* t : order) {
            if (!t->bytes || t->off < end || t->off > size || t->bytes > size - t->off) return false;
            const size_t gap = size_t(t->off) - end;
            const size_t skip = gap & ~size_t{255};
            if (!out.count || skip) out.spans[out.count++] = {end + skip, 0};
            end = size_t(t->off + t->bytes);
            out.spans[out.count-1].bytes += gap - skip + size_t(t->bytes);
            t->off = out.bytes + gap - skip;
            out.bytes = size_t(t->off + t->bytes);
        }
        plan = next;
        *this = out;
        return true;
    }
};

// Single open file. Only reposition for a genuine hole; join partial ranges
// directly in their final output buffer, including spans crossing a slot.
class Reader {
    FILE* in_;
    const DenseRanges* ranges_;
    size_t span_ = 0, used_ = 0;
public:
    Reader(FILE* in, const DenseRanges* ranges) : in_(in), ranges_(ranges) {}
    bool read(uint8_t* dst, size_t left) {
        while (left) {
            size_t n = left;
            if (ranges_) {
                if (span_ >= ranges_->count) return false;
                const auto& range = ranges_->spans[span_];
                if (!used_ && range.source) {
#if defined(_WIN32)
                    if (range.source > INT64_MAX || _fseeki64(in_, (int64_t) range.source, SEEK_SET)) return false;
#else
                    if (range.source > uint64_t((std::numeric_limits<off_t>::max)()) ||
                        ::fseeko(in_, (off_t) range.source, SEEK_SET)) return false;
#endif
                }
                n = (std::min)(n, range.bytes - used_);
                if (!n) return false;
            }
            const size_t chunk_n = n;
            left -= chunk_n;
            while (n) {
                errno = 0;
                const size_t got = std::fread(dst, 1, n, in_);
                dst += got; n -= got;
                if (!n) break;
                if (std::ferror(in_) && errno == EINTR) { std::clearerr(in_); continue; }
                return false;
            }
            if (ranges_) {
                const auto& range = ranges_->spans[span_];
                used_ += chunk_n;
                if (used_ == range.bytes) { ++span_; used_ = 0; }
            }
        }
        return true;
    }
};

// Two existing pinned slots. Wait only for reuse; the final two submissions
// never need events. Drain the stream even on a partial submit/read failure,
// before either the slots or the destination can be destroyed.
template<class Wait, class Push, class Drain>
bool upload_pair(FILE* in, size_t bytes, uint8_t* stage, size_t cap,
                 Wait&& wait, Push&& push, Drain&& drain, std::string& err,
                 const char* label, const DenseRanges* ranges = nullptr) {
    if (!in || !bytes || !stage || !cap || cap > SIZE_MAX / 2 || (ranges && bytes != ranges->bytes)) {
        err = "mtp: invalid paired upload"; return false;
    }
    Reader reader(in, ranges);
    const char* failure = nullptr;
    int slot = 0;
    bool drained = false;
    try {
        for (size_t off = 0; off < bytes; slot ^= 1) {
            const size_t left = bytes - off, n = (std::min)(cap, left);
            if (off >= cap * 2 && !wait(slot)) { failure = " upload sync failed"; break; }
            auto* buf = stage + slot * cap;
            if (!reader.read(buf, n)) { failure = " is truncated or unreadable"; break; }
            if (!push(slot, buf, off, n, left > 2 * cap)) { failure = " upload failed"; break; }
            off += n;
        }
    } catch (...) {
        if (!drained) { drained = true; (void) drain(); }
        throw;
    }
    drained = true;
    if (!drain() && !failure) failure = " upload sync failed";
    if (!failure) return true;
    err = std::string("mtp: ") + (label ? label : "dense.bin") + failure;
    return false;
}

/// upload must finish reading src before it returns, even on a failure.
/// "kept" is the whole caller-owned source for the Q4 conversion, otherwise one
/// bounded pageable window is reused. Neither form allocates pinned memory.
template<class Upload>
bool read_chunks(FILE* in, size_t bytes, void* kept, Upload&& upload, std::string& err,
                 size_t window_bytes = kWindowBytes, const DenseRanges* ranges = nullptr) {
    if (!in || !bytes || !window_bytes || (ranges && bytes != ranges->bytes)) {
        err = "mtp: invalid dense.bin read";
        return false;
    }
    const size_t cap = kept ? bytes : (std::min)(bytes, window_bytes);
    std::unique_ptr<uint8_t[]> stage(kept ? nullptr : new uint8_t[cap]);  // fread overwrites every uploaded byte
    auto* buf = kept ? static_cast<uint8_t*>(kept) : stage.get();
    Reader reader(in, ranges);
    for (size_t off = 0; off < bytes;) {
        const size_t n = (std::min)(cap, bytes - off);
        if (!reader.read(buf, n)) {
            err = "mtp: dense.bin is truncated or unreadable";
            return false;
        }
        if (!upload(buf, off, n)) {
            err = "mtp: dense weights upload failed";
            return false;
        }
        off += n;
    }
    return true;
}
}  // namespace strata::core::mtp_dense_io
