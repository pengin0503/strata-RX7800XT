#pragma once

#include <algorithm>
#include <charconv>
#include <cerrno>
#include <cstdlib>
#include <limits>
#include <type_traits>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <istream>
#include <string>
#include <string_view>
#include <vector>

namespace strata::program {

// stdout is unbuffered for live tokens. Batch only the post-decode summary
// so long prompts do not pay for one stdout write per ID. No prompt-sized copy.
inline bool write_summary_ids(std::FILE* file, const std::vector<int64_t>& ids) {
    char buf[4096];
    char* p = buf;
    const auto flush = [&]() {
        const size_t n = static_cast<size_t>(p - buf);
        p = buf;
        return !n || std::fwrite(buf, 1, n, file) == n;
    };
    for (int64_t id : ids) {
        // One space, sign and up to 19 decimal digits.
        if (buf + sizeof(buf) - p < 21 && !flush()) return false;
        *p++ = ' ';
        p = std::to_chars(p, buf + sizeof(buf), id).ptr;
    }
    return flush();
}

// Advance only over key=value fields. The first other field (GENI path or
// potentially multi-MiB token CSV) must stay in the input buffer, uncopied.
inline bool read_prompt_key(char*& p, std::string& tok, size_t& eq) {
    if (!p) return false;
    while (*p == ' ') ++p;
    const size_t key_len = std::strcspn(p, "= ");
    if (p[key_len] != '=') return false;
    eq = key_len;
    const size_t n = eq + 1 + std::strcspn(p + eq + 1, " ");
    tok.assign(p, n);
    p += n;
    return true;
}

// Header fields precede a potentially multi-MiB prompt. Do not scan to the
// end of the line for each field. Leave the cursor intact on malformed input.
template<class Int>
inline bool read_command_int(char*& p, Int& result) {
    if (!p) return false;
    errno = 0;
    char* end = nullptr;
    const auto value = std::strtoll(p, &end, 10);
    if (end == p || errno == ERANGE || (*end && *end != ' ' && *end != '\t')) return false;
    if constexpr (std::is_signed_v<Int>) {
        if (value < (std::numeric_limits<Int>::min)() || value > (std::numeric_limits<Int>::max)()) return false;
    } else {
        if (value < 0 || static_cast<unsigned long long>(value) > (std::numeric_limits<Int>::max)()) return false;
    }
    while (*end == ' ' || *end == '\t') ++end;
    p = end;
    result = static_cast<Int>(value);
    return true;
}

inline int command_slot(std::string_view field, size_t count) {
    const auto start = field.find_first_not_of(" \t");
    if (start == std::string_view::npos) return -1;
    field.remove_prefix(start);
    int slot = -1;
    const char* end = field.data() + field.size();
    auto r = std::from_chars(field.data(), end, slot);
    if (r.ec != std::errc{} || slot < 0 || static_cast<size_t>(slot) >= count) return -1;
    while (r.ptr < end && (*r.ptr == ' ' || *r.ptr == '\t')) ++r.ptr;
    return r.ptr == end ? slot : -1;
}

// VRAM [reserve_mib] [device]. Device -1 is reserved for an omitted
// selector; neither a narrowed integer nor a byte shift may wrap to it.
inline bool vram_fields(std::string_view line, long long& reserve, int& device) {
    if (line.substr(0, 4) != "VRAM") return false;
    line.remove_prefix(4);
    if (!line.empty() && line.front() != ' ' && line.front() != '\t') return false;
    auto skip = [&] { while (!line.empty() && (line.front() == ' ' || line.front() == '\t')) line.remove_prefix(1); };
    auto take = [&](auto& value) {
        if (line.front() < '0' || line.front() > '9') return false;
        auto r = std::from_chars(line.data(), line.data() + line.size(), value);
        if (r.ec != std::errc{}) return false;
        line.remove_prefix(static_cast<size_t>(r.ptr - line.data()));
        skip();
        return true;
    };
    auto mib = reserve;
    int dev = -1;
    skip();
    if ((!line.empty() && !take(mib)) || (!line.empty() && !take(dev)) || !line.empty() ||
        mib < 0 || mib > (INT64_MAX >> 20)) return false;
    reserve = mib;
    device = dev;
    return true;
}

// Native GENI SVE1. fread(sizeof(int32_t), 5) returns zero for a
// 1..3 byte trailing header as well as for a clean EOF.
enum class ImageHeader { ok, end, bad };
inline ImageHeader read_image_header(std::FILE* f, int32_t (&hdr)[5], int64_t width, int64_t rows_left) {
    const size_t got = std::fread(hdr, 1, sizeof(hdr), f);
    if (std::ferror(f)) return ImageHeader::bad;
    if (got == 0 && std::feof(f)) return ImageHeader::end;
    if (got != sizeof(hdr) || hdr[0] != 0x31455653 || hdr[1] < 1 || hdr[1] > rows_left ||
        hdr[2] < 1 || hdr[3] < 1 || int64_t(hdr[2]) * hdr[3] != hdr[1] ||
        hdr[4] <= 0 || hdr[4] != width) return ImageHeader::bad;
    return ImageHeader::ok;
}

// Invalid image keys fall back to hashing the embeddings, never to a
// saturated or partially parsed key shared by unrelated pictures.
inline bool parse_image_keys(std::string_view csv, std::vector<uint64_t>& out) {
    out.clear();
    while (!csv.empty()) {
        uint64_t key = 0;
        const auto r = std::from_chars(csv.data(), csv.data() + csv.size(), key, 16);
        if (r.ec != std::errc{}) break;
        out.push_back(key);
        csv.remove_prefix(static_cast<size_t>(r.ptr - csv.data()));
        if (csv.empty()) return true;
        if (csv.front() != ',') break;
        csv.remove_prefix(1);
    }
    out.clear();
    return false;
}

// Parse the entire hold=N:ID field before replacing any prior budget.
inline bool parse_thinking_hold(std::string_view value, long long& budget, long long& token) {
    if (value.empty()) return false;
    const char* end = value.data() + value.size();
    long long n = 0, id = 0;
    auto a = std::from_chars(value.data(), end, n);
    if (a.ec != std::errc{} || n <= 0 || a.ptr == end || *a.ptr != ':') return false;
    auto b = std::from_chars(a.ptr + 1, end, id);
    if (b.ec != std::errc{} || b.ptr != end || id < 0) return false;
    budget = n;
    token = id;
    return true;
}

// allowed= runs on the logprobs path. Avoid allocating a string per ID;
// malformed IDs must not silently select ID zero or partially change a list.
inline bool append_allowed_ids(std::string_view csv, std::vector<int32_t>& out) {
    if (csv.empty()) return false;
    const size_t start = out.size();
    const char* p = csv.data();
    const char* end = p + csv.size();
    for (;;) {
        int32_t id = 0;
        auto r = std::from_chars(p, end, id);
        if (r.ec != std::errc{} || id < 0 || (r.ptr != end && *r.ptr != ',')) {
            out.resize(start);
            return false;
        }
        out.push_back(id);
        if (r.ptr == end) return true;
        p = r.ptr + 1;
    }
}

inline constexpr bool prompt_id_delimiter(unsigned char c) {
    return c == ',' || c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
}

// The caller owns allocation and clears the output if this append fails.
inline bool append_i64_range(const char* s, size_t slen, std::vector<int64_t>& out, std::string& err,
                             size_t limit = SIZE_MAX) {
    const size_t start = out.size();
    // Scan in place without duplicating a multi-MiB CSV on the heap.
    const char* p = s;
    const char* const end = s + slen;
    while (p < end) {
        while (p < end && prompt_id_delimiter((unsigned char) *p)) ++p;
        if (p >= end) break;
        int32_t id = 0;
        const auto parsed = std::from_chars(p, end, id);
        if (out.size() - start >= limit || parsed.ec != std::errc{} || id < 0 ||
            (parsed.ptr != end && !prompt_id_delimiter((unsigned char) *parsed.ptr))) {
            err = "invalid token id: expected an integer in [0, 2147483647]";
            return false;
        }
        out.push_back(id);
        p = parsed.ptr;
    }
    if (out.size() == start) { err = "token list was empty"; return false; }
    return true;
}

inline bool parse_i64_list(const char* s, std::vector<int64_t>& out, std::string& err) {
    out.clear();
    if (!s) { err = "token list was empty"; return false; }
    const size_t bytes = std::strlen(s);
    if (bytes >= 64) out.reserve(bytes / 5);
    if (append_i64_range(s, bytes, out, err)) return true;
    out.clear();
    return false;
}

// Native text files can have a million IDs. Keep the original grammar without
// staging the entire source (or an unbounded partially read numeral) in RAM.
inline bool parse_i64_stream(std::istream& in, std::vector<int64_t>& out, std::string& err) {
    out.clear();
    const auto fail = [&](const char* message) {
        err = message;
        out.clear();
        return false;
    };
    constexpr const char* invalid = "invalid token id: expected an integer in [0, 2147483647]";
    char block[64 * 1024];
    in.read(block, sizeof(block));
    if (in.bad() || (in.fail() && !in.eof())) return fail("cannot read token file");
    if (in.eof()) {
        const size_t n = static_cast<size_t>(in.gcount());
        if (n >= 64) out.reserve(n / 5);
        if (append_i64_range(block, n, out, err)) return true;
        out.clear();
        return false;
    }
    uint32_t value = 0;
    bool negative = false, have_digit = false;
    for (;;) {
        const auto* p = block;
        const auto* end = block + in.gcount();
        for (; p != end; ++p) {
            const unsigned char c = static_cast<unsigned char>(*p);
            const unsigned digit = static_cast<unsigned>(c) - static_cast<unsigned>('0');
            if (digit < 10) {
                if (value > static_cast<uint32_t>(INT32_MAX) / 10 ||
                    (value == static_cast<uint32_t>(INT32_MAX) / 10 &&
                     digit > static_cast<uint32_t>(INT32_MAX) % 10) ||
                    (negative && digit != 0)) return fail(invalid);
                value = value * 10 + digit;
                have_digit = true;
            } else if (prompt_id_delimiter(c)) {
                if (have_digit) {
                    out.push_back(value);
                    value = 0;
                    have_digit = negative = false;
                } else if (negative) {
                    return fail(invalid);
                }
            } else if (c == '-' && !negative && !have_digit) {
                negative = true;
            } else {
                return fail(invalid);
            }
        }
        if (in.eof()) break;
        in.read(block, sizeof(block));
        if (in.bad() || (in.fail() && !in.eof())) return fail("cannot read token file");
    }
    if (have_digit) out.push_back(value);
    else if (negative) return fail(invalid);
    if (out.empty()) return fail("token list was empty");
    return true;
}

// After validation the verifier callbacks and the request can share one
// immutable prompt owner. Avoid retaining excess parser reserve (a padded
// CSV can be much larger than its ID count) beyond the old copy high water.
inline void adopt_prompt_ids(std::vector<int64_t>& current, std::vector<int64_t>& parsed) {
    if (parsed.capacity() <= (std::max)(current.capacity(), parsed.size()))
        current.swap(parsed);
    else
        current = parsed;
    std::vector<int64_t>().swap(parsed);  // release old owner or oversized parse buffer now
}

// idsuffix1 on an ordered, single-writer pipe. @serial:base:total:csv
// either installs a full text prompt (base=0), or appends to the exact
// preceding prompt. Never a KV handle: generation still sees every ID.
// The original 2 MiB bound is the default. The server may advertise a
// context-bounded mirror up to 4 MiB with idwirecap1, without changing frames.
class PromptWire {
public:
    static constexpr size_t legacy_capacity = 524288;
    static constexpr size_t maximum_capacity = 1048576;
    static constexpr size_t capacity_for_context(int64_t context) noexcept {
        if (context <= static_cast<int64_t>(legacy_capacity)) return legacy_capacity;
        return context >= static_cast<int64_t>(maximum_capacity) ? maximum_capacity : static_cast<size_t>(context);
    }

    explicit PromptWire(size_t capacity = legacy_capacity)
        : capacity_(std::clamp(capacity, legacy_capacity, maximum_capacity)) {}
    size_t capacity() const noexcept { return capacity_; }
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
            total == 0 || total > capacity_) return bad();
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
        if (count > bytes) return bad();
        // The frame already gives the exact output size. Copy the retained
        // prefix once and parse directly after it; inserting it in front of
        // a parsed suffix would move the suffix and could grow geometrically.
        ids.reserve(static_cast<size_t>(total));
        if (base) ids.insert(ids.end(), previous_.begin(), previous_.begin() + keep);
        if (*p && !append_i64_range(p, bytes, ids, err, count)) return bad();
        if (ids.size() != total) return bad();
        if (base) {
            previous_.resize(keep);
            // The validated prefix is already in previous_. Only narrow
            // the new IDs; cap geometric vector growth at the protocol limit.
            if (previous_.capacity() < total)
                previous_.reserve((std::max<size_t>)(total, (std::min)(capacity_, previous_.capacity() * 2)));
            previous_.insert(previous_.end(), ids.begin() + previous_.size(), ids.end());
        } else {
            previous_.assign(ids.begin(), ids.end());
        }
        return Result::ok;
    }

private:
    const size_t capacity_;
    uint64_t serial_ = 0;
    std::vector<int32_t> previous_;
};

}  // namespace strata::program
