#pragma once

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

inline bool parse_i64_list(const char* s, std::vector<int64_t>& out, std::string& err) {
    out.clear();
    if (s == nullptr) { err = "token list was empty"; return false; }
    // Scan in place with identical comma/whitespace delimiters and [0, INT32_MAX] validation
    // as istringstream, without duplicating a multi-megabyte prompt line on the heap.
    const size_t slen = std::strlen(s);
    if (slen >= 64) out.reserve(slen / 5);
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
        if (parsed.ec != std::errc{} || id < 0 || (parsed.ptr != end && !is_delim((unsigned char) *parsed.ptr))) {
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

}  // namespace strata::program
