#pragma once

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace strata::program {

// Advance only over key=value fields. The first other field (GENI path or
// potentially multi-MiB token CSV) must stay in the input buffer, uncopied.
inline bool read_prompt_key(char*& p, std::string& tok, size_t& eq) {
    while (*p == ' ') ++p;
    const size_t n = std::strcspn(p, " ");
    const auto sep = static_cast<const char*>(std::memchr(p, '=', n));
    if (!sep) return false;
    eq = static_cast<size_t>(sep - p);
    tok.assign(p, n);
    p += n;
    return true;
}

inline bool parse_i64_range(const char* s, size_t slen, std::vector<int64_t>& out, std::string& err,
                            size_t limit = SIZE_MAX) {
    out.clear();
    if (s == nullptr) { err = "token list was empty"; return false; }
    // Scan in place with identical comma/whitespace delimiters and [0, INT32_MAX] validation
    // as istringstream, without duplicating a multi-megabyte prompt line on the heap.
    if (slen >= 64) out.reserve(std::min(slen / 5, limit));
    const char* p = s;
    const char* const end = s + slen;
    auto is_delim = [](unsigned char c) {
        return c == ',' || c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
    };
    while (p < end) {
        while (p < end && is_delim((unsigned char) *p)) ++p;
        if (p >= end) break;
        int32_t id = 0;
        const auto parsed = std::from_chars(p, end, id);
        if (out.size() >= limit || parsed.ec != std::errc{} || id < 0 || (parsed.ptr != end && !is_delim((unsigned char) *parsed.ptr))) {
            err = "invalid token id: expected an integer in [0, 2147483647]";
            out.clear();
            return false;
        }
        out.push_back(id);
        p = parsed.ptr;
    }
    if (out.empty()) { err = "token list was empty"; return false; }
    return true;
}

inline bool parse_i64_list(const char* s, std::vector<int64_t>& out, std::string& err) {
    return parse_i64_range(s, s ? std::strlen(s) : 0, out, err);
}

// After validation the verifier callbacks and the request can share one
// immutable prompt owner. Avoid retaining excess parser reserve (a padded
// CSV can be much larger than its ID count) beyond the old copy high water.
inline void adopt_prompt_ids(std::vector<int64_t>& current, std::vector<int64_t>& parsed) {
    if (parsed.capacity() <= std::max(current.capacity(), parsed.size()))
        current.swap(parsed);
    else
        current = parsed;
    std::vector<int64_t>().swap(parsed);  // release old owner or oversized parse buffer now
}

// idsuffix1 on an ordered, single-writer pipe. @serial:base:total:csv
// either installs a full text prompt (base=0), or appends to the exact
// preceding prompt. Never a KV handle: generation still sees every ID.
// Keep at most 2 MiB of token data, independent of context or KV capacity.
class PromptWire {
public:
    enum class Result { ok, miss, bad };
    uint64_t serial() const { return serial_; }
    void clear() { previous_.clear(); }  // never reuse a serial on this pipe

    // A separate leading marker keeps idprefix2 unambiguous: its base
    // must be the exact previous serial and only its first keep IDs survive.
    Result parse(const char* p, std::vector<int64_t>& ids, std::string& err, bool allow_branch = false) {
        ids.clear();
        const bool branch = allow_branch && p && *p == '^';
        auto bad = [&] {
            clear();
            ids.clear();
            err = branch ? "invalid idprefix2 payload" : "invalid idsuffix1 payload";
            return Result::bad;
        };
        if (!p || (!branch && *p != '@')) return bad();
        ++p;
        const char* end = p + std::strlen(p);
        auto field = [&](uint64_t& value) {
            const auto r = std::from_chars(p, end, value);
            if (r.ec != std::errc{} || r.ptr == end || *r.ptr != ':') return false;
            p = r.ptr + 1;
            return true;
        };
        uint64_t next, base, total;
        if (!field(next) || !field(base) || !field(total) || next <= serial_ || base >= next ||
            total == 0 || total > 524288) return bad();
        uint64_t keep = base ? previous_.size() : 0;
        if (branch && (!base || !field(keep) || !keep || keep > total)) return bad();
        const bool miss = base && (base != serial_ || previous_.empty());
        serial_ = next;
        if (miss) {
            clear();
            return Result::miss;  // explicit, pre-generation legacy retry only
        }
        if (keep > previous_.size() || keep > total) return bad();
        const size_t count = static_cast<size_t>(total - keep);
        const size_t bytes = static_cast<size_t>(end - p);
        // Canonical v2 CSV has 1..10 digits per ID and one comma per gap.
        // Reject impossible sizes before parsing/allocating a large suffix.
        if (branch && (count ? bytes < 2 * count - 1 || bytes > 11 * count - 1 : bytes != 0)) return bad();
        if (*p && !parse_i64_range(p, bytes, ids, err, count)) return bad();
        if (ids.size() != count) return bad();
        if (base) {
            ids.insert(ids.begin(), previous_.begin(), previous_.begin() + keep);
            previous_.resize(keep);
            // The validated prefix is already in previous_. Only narrow
            // the new IDs; cap geometric vector growth at the protocol limit.
            if (previous_.capacity() < total)
                previous_.reserve(std::max<size_t>(total, std::min<size_t>(524288, previous_.capacity() * 2)));
            previous_.insert(previous_.end(), ids.begin() + previous_.size(), ids.end());
        } else {
            previous_.assign(ids.begin(), ids.end());
        }
        return Result::ok;
    }

private:
    uint64_t serial_ = 0;
    std::vector<int32_t> previous_;
};

}  // namespace strata::program
