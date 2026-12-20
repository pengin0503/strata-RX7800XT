#pragma once
#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace strata::core {

struct LogitBiasEntry {
    int32_t token_id = 0;
    float bias = 0.0f;
};

struct LogitBiasMap {
    int vocab = 0;
    // Compact sorted flat array (strictly ascending token_id, 0 <= token_id < vocab).
    // Hard exclusions (-100) are stored as -inf.
    std::vector<LogitBiasEntry> entries;

    bool empty() const noexcept { return entries.empty(); }
    size_t size() const noexcept { return entries.size(); }
    void clear() noexcept {
        vocab = 0;
        entries.clear();
    }

    static LogitBiasMap from_dense(const float* dense, int vocab_size) {
        LogitBiasMap map;
        if (!dense || vocab_size <= 0) return map;
        map.vocab = vocab_size;
        for (int i = 0; i < vocab_size; ++i) {
            const float v = dense[i];
            if (v != 0.0f) {
                map.entries.push_back(LogitBiasEntry{static_cast<int32_t>(i), v});
            }
        }
        return map;
    }

    void to_dense(std::vector<float>& out) const {
        if (vocab <= 0) {
            out.clear();
            return;
        }
        out.assign(static_cast<size_t>(vocab), 0.0f);
        for (const auto& e : entries) {
            if (e.token_id >= 0 && e.token_id < vocab) {
                out[static_cast<size_t>(e.token_id)] = e.bias;
            }
        }
    }
};

namespace detail {

inline bool parse_logit_bias_token_id(const char* p, const char* end, int vocab,
                                      int32_t& id_out, const char*& next_p) noexcept {
    if (p >= end || *p < '0' || *p > '9') return false;
    const uint64_t limit = static_cast<uint64_t>(vocab);
    uint64_t id = 0;
    bool overflow = false;
    while (p < end && *p >= '0' && *p <= '9') {
        if (!overflow) {
            id = id * 10u + static_cast<uint64_t>(*p - '0');
            if (id >= limit) overflow = true;
        }
        ++p;
    }
    if (overflow || p >= end || *p != ':') return false;
    id_out = static_cast<int32_t>(id);
    next_p = p + 1;
    return true;
}

inline bool parse_logit_bias_value(const char* p, const char* end,
                                   float& val_out, const char*& next_p) noexcept {
    if (p >= end) return false;
    // Ultra-fast path for hard exclusion "-100" (dominant in large script-ban lists).
    if (end - p >= 4 && p[0] == '-' && p[1] == '1' && p[2] == '0' && p[3] == '0' &&
        (end - p == 4 || p[4] == ',')) {
        val_out = -100.0f;
        next_p = p + 4;
        return true;
    }
    // Locale-independent path via std::from_chars (handles leading whitespace, '+', leading '.', and underflow).
    const char* comma = p;
    while (comma < end && *comma != ',') ++comma;
    const char* cur = p;
    while (cur < comma && (*cur == ' ' || *cur == '\t' || *cur == '\r' || *cur == '\n')) ++cur;
    if (cur == comma) return false;
    bool neg = false;
    if (*cur == '+') {
        ++cur;
    } else if (*cur == '-') {
        neg = true;
        ++cur;
    }
    if (cur == comma) return false;
    // std::from_chars rejects leading '+' and may reject bare ".5"; normalize to a locale-independent form.
    const char* parse_begin = cur;
    const char* parse_end = comma;
    char norm_buf[96];
    std::string norm_heap;
    if (neg || *cur == '.') {
        const size_t rem = static_cast<size_t>(comma - cur);
        const size_t prefix_len = (neg ? 1u : 0u) + (*cur == '.' ? 1u : 0u);
        if (rem + prefix_len <= sizeof(norm_buf)) {
            size_t pos = 0;
            if (neg) norm_buf[pos++] = '-';
            if (*cur == '.') norm_buf[pos++] = '0';
            std::memcpy(norm_buf + pos, cur, rem);
            parse_begin = norm_buf;
            parse_end = norm_buf + pos + rem;
        } else {
            norm_heap.reserve(prefix_len + rem);
            if (neg) norm_heap.push_back('-');
            if (*cur == '.') norm_heap.push_back('0');
            norm_heap.append(cur, rem);
            parse_begin = norm_heap.data();
            parse_end = norm_heap.data() + norm_heap.size();
        }
    }
    float v = 0.0f;
    const auto res = std::from_chars(parse_begin, parse_end, v);
    if (res.ptr != parse_end) return false;
    if (res.ec == std::errc::result_out_of_range) {
        // Distinguish subnormal underflow (magnitude < 1, clamps to +-0.0f) from overflow (> 100, rejected).
        double vd = 0.0;
        const auto res_d = std::from_chars(parse_begin, parse_end, vd);
        if (res_d.ptr != parse_end) return false;
        if (res_d.ec == std::errc{} && std::isfinite(vd) && std::fabs(vd) <= 1.0) {
            v = neg ? -0.0f : 0.0f;
        } else if (res_d.ec == std::errc::result_out_of_range) {
            // Check exponent sign to distinguish extreme underflow (e-999) from extreme overflow (e+999).
            bool underflow = false;
            for (const char* q = parse_begin; q < parse_end; ++q) {
                if ((*q == 'e' || *q == 'E') && (q + 1 < parse_end) && q[1] == '-') {
                    underflow = true;
                    break;
                }
            }
            if (!underflow) return false;
            v = neg ? -0.0f : 0.0f;
        } else {
            return false;
        }
    } else if (res.ec != std::errc{}) {
        return false;
    }
    if (!std::isfinite(v) || v < -100.0f || v > 100.0f) return false;
    val_out = v;
    next_p = comma;
    return true;
}

inline int logit_bias_simd_level() noexcept {
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
    static const int level = []() noexcept -> int {
        __builtin_cpu_init();
        if (__builtin_cpu_supports("avx512f")) return 2;
        if (__builtin_cpu_supports("avx2")) return 1;
        return 0;
    }();
    return level;
#else
    return 0;
#endif
}

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx512f")))
inline void apply_logit_bias_dense_avx512(float* logits, const float* bias, size_t n) noexcept {
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        __m512 l0 = _mm512_loadu_ps(logits + i);
        __m512 b0 = _mm512_loadu_ps(bias + i);
        __m512 l1 = _mm512_loadu_ps(logits + i + 16);
        __m512 b1 = _mm512_loadu_ps(bias + i + 16);
        _mm512_storeu_ps(logits + i, _mm512_add_ps(l0, b0));
        _mm512_storeu_ps(logits + i + 16, _mm512_add_ps(l1, b1));
    }
    for (; i + 16 <= n; i += 16) {
        __m512 l0 = _mm512_loadu_ps(logits + i);
        __m512 b0 = _mm512_loadu_ps(bias + i);
        _mm512_storeu_ps(logits + i, _mm512_add_ps(l0, b0));
    }
    for (; i < n; ++i) logits[i] += bias[i];
}

__attribute__((target("avx2")))
inline void apply_logit_bias_dense_avx2(float* logits, const float* bias, size_t n) noexcept {
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m256 l0 = _mm256_loadu_ps(logits + i);
        __m256 b0 = _mm256_loadu_ps(bias + i);
        __m256 l1 = _mm256_loadu_ps(logits + i + 8);
        __m256 b1 = _mm256_loadu_ps(bias + i + 8);
        _mm256_storeu_ps(logits + i, _mm256_add_ps(l0, b0));
        _mm256_storeu_ps(logits + i + 8, _mm256_add_ps(l1, b1));
    }
    for (; i + 8 <= n; i += 8) {
        __m256 l0 = _mm256_loadu_ps(logits + i);
        __m256 b0 = _mm256_loadu_ps(bias + i);
        _mm256_storeu_ps(logits + i, _mm256_add_ps(l0, b0));
    }
    for (; i < n; ++i) logits[i] += bias[i];
}
#endif

inline void apply_logit_bias_dense_scalar(float* logits, const float* bias, size_t n) noexcept {
    size_t i = 0;
    const size_t n4 = n & ~size_t{3};
    for (; i < n4; i += 4) {
        logits[i]     += bias[i];
        logits[i + 1] += bias[i + 1];
        logits[i + 2] += bias[i + 2];
        logits[i + 3] += bias[i + 3];
    }
    for (; i < n; ++i) logits[i] += bias[i];
}

} // namespace detail

// Native protocol: logit_bias=id:value,id:value. -100 is a hard exclusion, not a finite penalty.
// Compact sparse parser: builds a sorted flat array without allocating a vocab-sized dense buffer.
inline bool parse_logit_bias_sparse(std::string_view text, int vocab, LogitBiasMap& out, std::string& error) {
    out.clear();
    if (text.empty() || vocab <= 0) {
        error = "empty logit_bias or invalid vocabulary";
        return false;
    }
    std::vector<LogitBiasEntry> entries;
    // Heuristic reserve: each "id:val," is at least 4 bytes.
    entries.reserve(std::min<size_t>(text.size() / 4u + 1u, static_cast<size_t>(vocab)));
    const char* p = text.data();
    const char* const end = p + text.size();
    int banned = 0;
    int32_t prev_id = -1;
    bool strictly_sorted = true;
    for (;;) {
        if (p >= end || *p < '0' || *p > '9') {
            error = "invalid logit_bias token ID";
            return false;
        }
        int32_t id = 0;
        const char* after_id = nullptr;
        if (!detail::parse_logit_bias_token_id(p, end, vocab, id, after_id)) {
            error = "logit_bias ID outside vocabulary, duplicated, or missing ':'";
            return false;
        }
        float value = 0.0f;
        const char* after_val = nullptr;
        if (!detail::parse_logit_bias_value(after_id, end, value, after_val)) {
            error = "invalid logit_bias value (expected -100..100)";
            return false;
        }
        if (id <= prev_id) strictly_sorted = false;
        prev_id = id;
        const float stored = (value == -100.0f) ? -std::numeric_limits<float>::infinity() : value;
        entries.push_back(LogitBiasEntry{id, stored});
        banned += (value == -100.0f) ? 1 : 0;
        if (after_val == end) break;
        p = after_val + 1; // skip ','
    }
    if (!strictly_sorted) {
        std::sort(entries.begin(), entries.end(),
                  [](const LogitBiasEntry& a, const LogitBiasEntry& b) noexcept {
                      return a.token_id < b.token_id;
                  });
        for (size_t i = 1; i < entries.size(); ++i) {
            if (entries[i].token_id == entries[i - 1].token_id) {
                error = "logit_bias ID outside vocabulary, duplicated, or missing ':'";
                return false;
            }
        }
    }
    if (banned == vocab) {
        error = "logit_bias bans the entire vocabulary";
        return false;
    }
    out.vocab = vocab;
    out.entries = std::move(entries);
    return true;
}

// Native protocol: logit_bias=id:value,id:value. -100 is a hard exclusion, not a finite penalty.
inline bool parse_logit_bias(const std::string& text, int vocab, std::vector<float>& out, std::string& error) {
    out.clear();
    if (text.empty() || vocab <= 0) {
        error = "empty logit_bias or invalid vocabulary";
        return false;
    }
    std::vector<float> bias(static_cast<size_t>(vocab), 0.0f);
    std::vector<uint64_t> seen((static_cast<size_t>(vocab) + 63u) >> 6, 0u);
    const char* p = text.c_str();
    const char* const end = p + text.size();
    int banned = 0;
    for (;;) {
        if (p >= end || *p < '0' || *p > '9') {
            error = "invalid logit_bias token ID";
            return false;
        }
        int32_t id = 0;
        const char* after_id = nullptr;
        if (!detail::parse_logit_bias_token_id(p, end, vocab, id, after_id)) {
            error = "logit_bias ID outside vocabulary, duplicated, or missing ':'";
            return false;
        }
        const size_t uid = static_cast<size_t>(id);
        const uint64_t bit = uint64_t{1} << (uid & 63u);
        if (seen[uid >> 6] & bit) {
            error = "logit_bias ID outside vocabulary, duplicated, or missing ':'";
            return false;
        }
        float value = 0.0f;
        const char* after_val = nullptr;
        if (!detail::parse_logit_bias_value(after_id, end, value, after_val)) {
            error = "invalid logit_bias value (expected -100..100)";
            return false;
        }
        seen[uid >> 6] |= bit;
        bias[uid] = (value == -100.0f) ? -std::numeric_limits<float>::infinity() : value;
        banned += (value == -100.0f) ? 1 : 0;
        if (after_val == end) break;
        p = after_val + 1;
    }
    if (banned == vocab) {
        error = "logit_bias bans the entire vocabulary";
        return false;
    }
    out = std::move(bias);
    return true;
}

// Direct sparse application across a logits buffer [0..vocab).
// Eliminates full-vocabulary scans, redundant per-entry bounds checks, and heap allocations
// while preserving 100% bit-exact IEEE-754 NaN/+Inf/-Inf addition semantics.
inline void apply_logit_bias(float* logits, int vocab, const LogitBiasMap& map) noexcept {
    if (!logits || vocab <= 0 || map.entries.empty()) return;
    const LogitBiasEntry* const e = map.entries.data();
    size_t m = map.entries.size();
    size_t i = 0;
    for (; i + 12 <= m; i += 4) {
#if defined(__GNUC__) || defined(__clang__)
        for (size_t p = 8; p < 12; ++p) {
            const int32_t ptid = e[i + p].token_id;
            if (ptid >= 0 && ptid < vocab) __builtin_prefetch(logits + ptid, 1, 1);
        }
#endif
        for (size_t k = 0; k < 4; ++k) {
            const int32_t tid = e[i + k].token_id;
            if (tid >= 0 && tid < vocab) logits[tid] += e[i + k].bias;
        }
    }
    for (; i < m; ++i) {
        const int32_t tid = e[i].token_id;
        if (tid >= 0 && tid < vocab) logits[tid] += e[i].bias;
    }
}

// Sparse batch application across multiple rows (e.g., speculative verify / batched decode).
inline void apply_logit_bias_batch(float* logits_batch, size_t n_rows, size_t row_stride,
                                   int vocab, const LogitBiasMap& map) noexcept {
    if (!logits_batch || n_rows == 0 || row_stride < static_cast<size_t>(vocab) ||
        vocab <= 0 || map.entries.empty()) {
        return;
    }
    for (size_t r = 0; r < n_rows; ++r) {
        apply_logit_bias(logits_batch + r * row_stride, vocab, map);
    }
}

// SIMD-accelerated dense logit bias application (AVX-512F / AVX2 / scalar via runtime CPUID).
// Bit-exact with scalar `logits[i] += bias[i]` for all finite, NaN, +Inf, -Inf, and -0.0f values.
inline void apply_logit_bias_dense(float* logits, const float* bias, int vocab) noexcept {
    if (!logits || !bias || vocab <= 0) return;
    const size_t n = static_cast<size_t>(vocab);
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
    const int lvl = detail::logit_bias_simd_level();
    if (lvl >= 2) {
        detail::apply_logit_bias_dense_avx512(logits, bias, n);
        return;
    }
    if (lvl >= 1) {
        detail::apply_logit_bias_dense_avx2(logits, bias, n);
        return;
    }
#endif
    detail::apply_logit_bias_dense_scalar(logits, bias, n);
}

// Apply sorted sparse logit bias map to an arbitrary (unsorted) candidate list (e.g., top-k).
// O(n_candidates * log(|map|)) branchless binary search with O(1) range reject and zero allocations.
// Out-of-range candidate IDs (< 0 or >= map.vocab) are safely ignored.
inline void apply_logit_bias_candidates(const int32_t* candidate_ids, float* candidate_logits,
                                        size_t n_candidates, const LogitBiasMap& map) noexcept {
    if (!candidate_ids || !candidate_logits || n_candidates == 0 || map.entries.empty()) return;
    const LogitBiasEntry* const e = map.entries.data();
    const size_t m = map.entries.size();
    const int32_t min_id = e[0].token_id;
    const int32_t max_id = e[m - 1].token_id;
    for (size_t c = 0; c < n_candidates; ++c) {
        const int32_t id = candidate_ids[c];
        if (id < min_id || id > max_id) continue;
        size_t lo = 0;
        size_t len = m;
        while (len > 1) {
            const size_t half = len >> 1;
            lo += (e[lo + half].token_id <= id) ? half : 0;
            len -= half;
        }
        if (e[lo].token_id == id) {
            candidate_logits[c] += e[lo].bias;
        }
    }
}

// Apply sorted sparse logit bias map to a sorted ascending candidate list.
// Uses O(n_candidates + |map|) two-pointer merge when sizes are comparable, or bounded
// monotone binary search when |map| >> n_candidates. Zero heap allocations.
inline void apply_logit_bias_sorted_candidates(const int32_t* candidate_ids, float* candidate_logits,
                                               size_t n_candidates, const LogitBiasMap& map) noexcept {
    if (!candidate_ids || !candidate_logits || n_candidates == 0 || map.entries.empty()) return;
    const LogitBiasEntry* const e = map.entries.data();
    const size_t m = map.entries.size();
    const int32_t min_id = e[0].token_id;
    const int32_t max_id = e[m - 1].token_id;
    if (m <= n_candidates * 8u) {
        size_t ci = 0, ei = 0;
        while (ci < n_candidates && ei < m) {
            const int32_t cid = candidate_ids[ci];
            const int32_t eid = e[ei].token_id;
            if (cid < eid) {
                ++ci;
            } else if (cid > eid) {
                ++ei;
            } else {
                candidate_logits[ci] += e[ei].bias;
                ++ci;
                // Do not advance ei yet in case candidate_ids contains duplicates.
            }
        }
    } else {
        size_t ei = 0;
        for (size_t ci = 0; ci < n_candidates; ++ci) {
            const int32_t id = candidate_ids[ci];
            if (id < min_id) continue;
            if (id > max_id) break;
            if (e[ei].token_id < id) {
                size_t lo = ei;
                size_t len = m - ei;
                while (len > 1) {
                    const size_t half = len >> 1;
                    lo += (e[lo + half].token_id <= id) ? half : 0;
                    len -= half;
                }
                ei = lo;
            }
            if (e[ei].token_id == id) {
                candidate_logits[ci] += e[ei].bias;
            }
        }
    }
}

} // namespace strata::core
