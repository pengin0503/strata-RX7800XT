// src/spec/suffix_drafter.cpp - see include/strata/spec/suffix_drafter.hpp.
#include "strata/spec/suffix_drafter.hpp"
#include "strata/spec/sam_drafter.hpp"
#include "swift_spec_unified_dispatch.hpp"
#include "position_index.hpp"

#include <algorithm>
#include <charconv>
#include <bit>
#include <functional>
#include <climits>
#include <cstring>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <limits>
#include <vector>
#include <type_traits>
#include <stdexcept>
#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif

namespace strata::spec {

struct SuffixDrafter::SamHolder {
    SamDrafter sam;
    SamHolder() : sam(4096, SamDrafter::env_max_tokens()) {}
};

namespace {
constexpr int kNumWindow = 400;
constexpr int kStackToksCap = 64;
constexpr int kCandidateCap = 2 * SuffixDrafter::WAYS;
constexpr int kPeriodicMinMatch = 8;

inline uint64_t mix(uint64_t x) noexcept {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    return x ^ (x >> 33);
}

struct Seg {
    int s, e;
};

// A column of numbers that is a polynomial (degree 0..3) of the row: the backward difference table
// at the last known sample, advanced one sample at a time. Guards signed 64-bit overflow cleanly.
struct ColFit {
    bool ok = false;
    int deg = 0;
    int at = -1;   // number index of the sample the table is at
    long long tab[4] = {0, 0, 0, 0};

    bool advance(long long& out_val) noexcept {
        for (int k = deg - 1; k >= 0; --k) {
            const long long a = tab[k];
            const long long b = tab[k + 1];
            if ((b > 0 && a > std::numeric_limits<long long>::max() - b) ||
                (b < 0 && a < std::numeric_limits<long long>::min() - b)) {
                return false;
            }
            tab[k] = a + b;
        }
        out_val = tab[0];
        return out_val >= 0;
    }
};

bool fit_column(const long long* v, int t, ColFit& f) noexcept {
    if (v == nullptr || t < 3 || t > 8) return false;
    long long lvl[4][8];
    std::copy_n(v, t, lvl[0]);
    for (int deg = 0; deg < 4; ++deg) {
        const int n = t - deg;
        const int need = deg == 0 ? 3 : deg + 2;
        if (t < need || n < 2) break;
        bool constant = true;
        for (int i = 1; i < n; ++i) {
            if (lvl[deg][i] != lvl[deg][0]) { constant = false; break; }
        }
        if (constant) {
            // All higher differences would be zero, including for extreme
            // signed values, so the old higher-level overflow checks agree.
            f.ok = true;
            f.deg = deg;
            for (int k = 0; k <= deg; ++k) f.tab[k] = lvl[k][t - k - 1];
            return true;
        }
        if (deg == 3) break;
        for (int i = 0; i + 1 < n; ++i) {
            const long long a = lvl[deg][i + 1];
            const long long b = lvl[deg][i];
            if ((b < 0 && a > std::numeric_limits<long long>::max() + b) ||
                (b > 0 && a < std::numeric_limits<long long>::min() + b)) return false;
            lvl[deg + 1][i] = a - b;
        }
    }
    return false;
}

// Zero-allocation decimal formatter for non-negative long long values (at most 19 digits).
// Uses std::to_chars (2-digit lookup table in libstdc++, half the divisions, zero heap).
inline int format_nonneg_ll(long long x, char out[24]) noexcept {
    if (x < 0) return 0;
    const auto res = std::to_chars(out, out + 24, x);
    return res.ec == std::errc{} ? static_cast<int>(res.ptr - out) : 0;
}

inline uint64_t trigram_key(int32_t a, int32_t b, int32_t c) noexcept {
    const uint64_t ua = static_cast<uint32_t>(a);
    const uint64_t ub = static_cast<uint32_t>(b);
    const uint64_t uc = static_cast<uint32_t>(c);
    return mix(ua * 0x9E3779B97F4A7C15ull ^ mix(ub + 0x632BE59BD9B4E019ull) ^ (uc << 1)) | 1ull;   // never 0
}

// Auto-SAM is named after mix's two-way context cache, not a second
// SamDrafter. Keep all hash bits (positions have their own empty sentinel).
inline uint64_t quad_key(int32_t a, int32_t b, int32_t c, int32_t d) noexcept {
    const uint64_t ab = (uint64_t{static_cast<uint32_t>(a)} << 32) | static_cast<uint32_t>(b);
    const uint64_t cd = (uint64_t{static_cast<uint32_t>(c)} << 32) | static_cast<uint32_t>(d);
    return mix(ab * 0x9E3779B97F4A7C15ull + cd);
}

// Fast-path open-addressing lookup: compare the 3 actual token IDs first to avoid
// recomputing two 64-bit mix() hashes on every repeated trigram hit, falling back
// to full trigram_key() equality so 63-bit hash collisions still share one chain.
inline uint32_t* find_head_trigram(uint32_t* tab, const int32_t* h, size_t mask,
                                   uint64_t key, int32_t a, int32_t b, int32_t c) noexcept {
    return probe_position(tab, mask, key >> 1, [&](size_t hp) {
        return (h[hp] == c && h[hp - 1] == b && h[hp - 2] == a) ||
               trigram_key(h[hp - 2], h[hp - 1], h[hp]) == key;
    });
}

// Integer-only comparison primitives. A mismatch mask gives the exact
// first differing lane; no scalar reread of the failed SIMD group.
int reverse_match(const int32_t* a,const int32_t* b,int limit) noexcept {
    if(limit>=16&&std::memcmp(a-(limit-1),b-(limit-1),size_t(limit)*sizeof(*a))==0)return limit;
    int n=0;
#if defined(__AVX512F__)
    for(;limit-n>=16;n+=16) {
        const auto va=_mm512_loadu_si512(a-n-15),vb=_mm512_loadu_si512(b-n-15);
        const auto diff=static_cast<uint16_t>(~_mm512_cmpeq_epi32_mask(va,vb));
        if(diff)return n+std::countl_zero(diff);
    }
#endif
#if defined(__AVX2__)
    for(;limit-n>=8;n+=8) {
        const auto va=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a-n-7));
        const auto vb=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b-n-7));
        const auto diff=static_cast<uint8_t>(~_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(va,vb))));
        if(diff)return n+std::countl_zero(diff);
    }
#endif
    for(;limit-n>=2;n+=2) {
        uint64_t x,y;std::memcpy(&x,a-n-1,sizeof(x));std::memcpy(&y,b-n-1,sizeof(y));
        if(x!=y)return n+(a[-n]==b[-n]);
    }
    return n+int(n<limit&&a[-n]==b[-n]);
}
int forward_match(const int32_t* a,const int32_t* b,int limit) noexcept {
    int n=0;
#if defined(__AVX512F__)
    for(;limit-n>=16;n+=16) {
        const auto va=_mm512_loadu_si512(a+n),vb=_mm512_loadu_si512(b+n);
        const auto diff=static_cast<uint16_t>(~_mm512_cmpeq_epi32_mask(va,vb));
        if(diff)return n+std::countr_zero(diff);
    }
#endif
#if defined(__AVX2__)
    for(;limit-n>=8;n+=8) {
        const auto va=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a+n));
        const auto vb=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b+n));
        const auto diff=static_cast<uint8_t>(~_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(va,vb))));
        if(diff)return n+std::countr_zero(diff);
    }
#endif
    for(;limit-n>=2;n+=2) {
        uint64_t x,y;std::memcpy(&x,a+n,sizeof(x));std::memcpy(&y,b+n,sizeof(y));
        if(x!=y)return n+(a[n]==b[n]);
    }
    return n+int(n<limit&&a[n]==b[n]);
}
// A committed history and an immutable pending draft are two spans. Match
// whole contiguous runs on either side of their seam. Pending proposals
// never mutate the committed index, and no combined token vector is made.
struct TokenView {
    const int32_t* history;
    size_t committed;
    const int32_t* pending=nullptr;
    size_t extra=0;
    [[nodiscard]] const int32_t* ptr(size_t p) const noexcept {
        return p<committed?history+p:pending+(p-committed);
    }
    [[nodiscard]] int32_t at(size_t p) const noexcept {return *ptr(p);}
    [[nodiscard]] int back(size_t a,size_t b,int limit) const noexcept {
        int n=0;
        while(n<limit) {
            const size_t x=a-size_t(n),y=b-size_t(n);
            const size_t xrun=x<committed?x+1:x-committed+1;
            const size_t yrun=y<committed?y+1:y-committed+1;
            const int chunk=static_cast<int>(std::min({size_t(limit-n),xrun,yrun}));
            const int got=reverse_match(ptr(x),ptr(y),chunk);
            n+=got;if(got!=chunk)break;
        }
        return n;
    }
    [[nodiscard]] int forward(size_t a,size_t b,int limit) const noexcept {
        int n=0;
        const size_t total=committed+extra;
        while(n<limit) {
            const size_t x=a+size_t(n),y=b+size_t(n);
            const size_t xrun=(x<committed?committed:total)-x;
            const size_t yrun=(y<committed?committed:total)-y;
            const int chunk=static_cast<int>(std::min({size_t(limit-n),xrun,yrun}));
            const int got=forward_match(ptr(x),ptr(y),chunk);
            n+=got;if(got!=chunk)break;
        }
        return n;
    }
    void copy(size_t first,int count,int32_t* out) const noexcept {
        const size_t n=static_cast<size_t>(count);
        const size_t from_history=first<committed?std::min(n,committed-first):0;
        const size_t from_pending=n-from_history;
        if(from_pending)std::memmove(out+from_history,pending+(first+from_history-committed),from_pending*sizeof(*out));
        if(from_history)std::memmove(out,history+first,from_history*sizeof(*out));
    }
};

int match_plain(const uint32_t* pos,int n_pos,const TokenView& tokens,size_t cur,
    int min_match,int max_match,int max_k,int32_t* out,int& last_match,
    bool repeat_committed=false,bool* repeated=nullptr) noexcept {
    last_match=0;
    if(!pos||!out||max_k<=0||max_match<=0||min_match>max_match)return 0;
    const int ways=std::clamp(n_pos,0,kCandidateCap),eff_min=std::max(min_match,1);
    size_t best_end=0;int best_len=0;
    const int32_t cur_tok=tokens.at(cur);
    for(int w=0;w<ways;++w) {
        const size_t p=pos[w];
        if(p>=cur)continue;
        const int need=std::max(best_len+1,eff_min);
        if(p+1<size_t(need))break;
        const size_t off=size_t(need-1);
        if(tokens.at(p)!=cur_tok||tokens.at(p-off)!=tokens.at(cur-off))continue;
        const int limit=static_cast<int>(std::min(size_t(max_match),p+1));
        const int len=tokens.back(p,cur,limit);
        if(len>best_len){best_len=len;best_end=p;}
        if(best_len==max_match)break;
    }
    if(best_len<eff_min)return 0;
    last_match=best_len;
    int k=static_cast<int>(std::min(size_t(max_k),cur-best_end));
    tokens.copy(best_end+1,k,out);
    // Repeat only a fully observed committed period.
    if(repeat_committed&&k<max_k&&best_len>=kPeriodicMinMatch&&k>=2&&cur-best_end<=size_t(best_len)) {
        if(repeated)*repeated=true;
        if(max_k-k<32) {
            const int period=k;
            for(;k<max_k;++k)out[k]=out[k-period];
        }else while(k<max_k) {
            const int count=(std::min)(k,max_k-k);
            std::memcpy(out+k,out,size_t(count)*sizeof(*out));k+=count;
        }
    }
    return k;
}

int match_consensus(const uint32_t* pos,int n_pos,const TokenView& tokens,size_t cur,
    int min_match,int max_match,int cons_single,int max_k,int32_t* out,int& last_match) noexcept {
    last_match=0;
    if(!pos||!out||max_k<=0||max_match<=0||min_match>max_match)return 0;
    const int eff_min=std::max(min_match,0),ways=std::clamp(n_pos,0,kCandidateCap);
    size_t ends[kCandidateCap];int lens[kCandidateCap],m=0;
    const int32_t cur_tok=tokens.at(cur);
    const size_t off=eff_min>1?size_t(eff_min-1):0;
    for(int w=0;w<ways;++w) {
        const size_t p=pos[w];if(p>=cur)continue;
        if(p+1<size_t(eff_min))break;
        if(eff_min>0&&(tokens.at(p)!=cur_tok||(off>0&&tokens.at(p-off)!=tokens.at(cur-off))))continue;
        const int lim=static_cast<int>(std::min(size_t(max_match),p+1));
        const int len=tokens.back(p,cur,lim);
        if(len>=eff_min){ends[m]=p;lens[m]=len;++m;}
    }
    if(!m)return 0;
    if(m>=2) {
        // Newest end bounds every other candidate's continuation. Reduce
        // common length over full contiguous spans, publish exactly once.
        int common=static_cast<int>(std::min(size_t(max_k),cur-ends[0]));
        for(int j=1;j<m&&common;++j)common=tokens.forward(ends[0]+1,ends[j]+1,common);
        if(common>0){tokens.copy(ends[0]+1,common,out);last_match=std::min(lens[0],lens[1]);return common;}
    }
    int best=0;
    for(int j=1;j<m;++j)if(lens[j]>lens[best])best=j;
    if(lens[best]<cons_single)return 0;
    const int k=static_cast<int>(std::min(size_t(max_k),cur-ends[best]));
    tokens.copy(ends[best]+1,k,out);last_match=lens[best];return k;
}

// Stack-only numeric progression drafter over a contiguous token span (zero heap allocations for max_k <= 64).
int numeric_progression_draft_span(const int32_t* h, int n, int d0, int max_k, int32_t* out) {
    if (h == nullptr || out == nullptr || d0 < 0 || d0 > INT32_MAX - 9 || n < 8 || max_k <= 0) return 0;
    auto isd = [d0](int32_t t) noexcept { return t >= d0 && t <= d0 + 9; };
    const int W = std::min(n, kNumWindow);
    h += n - W;
    n = W;
    int32_t pinned[kNumWindow];
    const auto before=std::less<const int32_t*>{};
    if(before(out,h+n)&&before(h,out+max_k)) {
        std::memcpy(pinned,h,size_t(n)*sizeof(*h));h=pinned;
    }

    // Only the last six samples per column and the last three periods
    // of separators are observable. Keep 48 complete numbers plus a
    // possible partial last number. Renumbering rotates all column
    // indices together and leaves each separator/sample pairing intact.
    constexpr int kSamples = 6, kColumns = 8, kKeep = kSamples * kColumns + 1;
    Seg segs[kKeep];
    int m = 0;
    const int lo = n - W;
    for (int end = n; end > lo && m < kKeep;) {
        while (end > lo && !isd(h[end - 1])) --end;
        int start = end;
        while (start > lo && isd(h[start - 1])) --start;
        if (start == lo) break;  // same treatment of a left-edge partial number
        segs[m++] = {start, end};
        end = start;
    }
    if (m < 4) return 0;
    std::reverse(segs, segs + m);
    const bool ends_num = segs[m - 1].e == n;
    const int kn = ends_num ? m - 1 : m;
    long long val[kColumns * kSamples];
    const int first = std::max(0, kn - kColumns * kSamples);
    for (int i = first; i < kn; ++i) {
        const Seg& g = segs[i];
        if (g.e - g.s > 12) {
            val[i - first] = -1;
            continue;
        }
        long long x = 0;
        for (int j = g.s; j < g.e; ++j) x = x * 10 + (h[j] - d0);
        val[i - first] = x;
    }

    // Separator after number i (a full one for i <= m-2): the segment that follows it.
    auto sep_len = [&](int i) noexcept { return (i + 1 < m ? segs[i + 1].s : n) - segs[i].e; };
    auto sep_tok = [&](int i, int j) noexcept { return h[segs[i].e + j]; };
    auto sep_eq = [&](int a, int b) noexcept {
        const int la = sep_len(a);
        if (la != sep_len(b)) return false;
        return la == 0 || std::memcmp(h + segs[a].e, h + segs[b].e, static_cast<size_t>(la) * sizeof(int32_t)) == 0;
    };

    for (int p = 1; p <= kColumns; ++p) {
        if (m < 3 * p + 1) break;
        bool same = true;
        for (int i = m - 1 - 2 * p; i <= m - 2 && same; ++i) same = sep_eq(i, i - p);
        if (!same) continue;

        // Precompute per-column template separator indices and lengths once per period p <= 8
        // to eliminate redundant integer modulo (% p) divisions inside the token-emission loop.
        int tsep_col[kColumns];
        int seplen_col[kColumns];
        ColFit fits[kColumns];
        bool fitted[kColumns] = {false, false, false, false, false, false, false, false};
        for (int c = 0; c < p; ++c) {
            const int ts = m - 2 - (m - 2 - c) % p;
            tsep_col[c] = ts;
            seplen_col[c] = ts >= 0 ? sep_len(ts) : 0;
            const int last = kn - 1 - (kn - 1 - c) % p;
            const int count = std::min(kSamples, last / p + 1);
            if (count < 3) continue;
            long long v[kSamples];
            int j = 0;
            for (int i = last - (count - 1) * p; i <= last; i += p) {
                if (val[i - first] < 0) break;
                v[j++] = val[i - first];
            }
            if (j == count && fit_column(v, count, fits[c])) {
                fits[c].at = last;
                fitted[c] = true;
            }
        }

        auto number_at = [&](int idx, int c, long long& x) noexcept {   // predicted value of number idx (idx >= kn)
            if (!fitted[c]) return false;
            ColFit& f = fits[c];
            while (f.at < idx) {
                if (!f.advance(x)) return false;
                f.at += p;
            }
            return x >= 0;
        };

        int n_toks = 0;
        auto emit_tok = [&](int32_t tok) noexcept {
            if (n_toks < max_k) out[n_toks++] = tok;
        };

        int idx = m - 1;
        int col = idx % p;
        char dbuf[24];
        if (ends_num) {
            long long x = 0;
            if (!number_at(idx, col, x)) continue;
            const int dlen = format_nonneg_ll(x, dbuf);
            const Seg& g = segs[m - 1];
            const int lp = g.e - g.s;
            if (dlen < lp) continue;
            bool pre = true;
            for (int j = 0; j < lp && pre; ++j) pre = (dbuf[j] - '0') == (h[g.s + j] - d0);
            if (!pre) continue;
            const int t = tsep_col[col];
            if (t < 0) continue;
            for (int j = lp; j < dlen && n_toks < max_k; ++j) emit_tok(d0 + (dbuf[j] - '0'));
            const int sl = seplen_col[col];
            for (int j = 0; j < sl && n_toks < max_k; ++j) emit_tok(sep_tok(t, j));
        } else {
            const int t = tsep_col[col];
            if (t < 0) continue;
            const Seg g{segs[m - 1].e, n};   // partial separator after number m-1
            const int lp = g.e - g.s;
            const int sl = seplen_col[col];
            if (lp > sl) continue;
            bool pre = true;
            for (int j = 0; j < lp && pre; ++j) pre = h[g.s + j] == sep_tok(t, j);
            if (!pre) continue;
            for (int j = lp; j < sl && n_toks < max_k; ++j) emit_tok(sep_tok(t, j));
        }

        while (n_toks < max_k) {
            ++idx;
            if (++col == p) col = 0;
            long long x = 0;
            if (!number_at(idx, col, x)) break;
            const int dlen = format_nonneg_ll(x, dbuf);
            for (int j = 0; j < dlen && n_toks < max_k; ++j) emit_tok(d0 + (dbuf[j] - '0'));
            const int t = tsep_col[col];
            if (t < 0) break;
            const int sl = seplen_col[col];
            for (int j = 0; j < sl && n_toks < max_k; ++j) emit_tok(sep_tok(t, j));
        }

        if (n_toks <= 0) continue;
        return n_toks;
    }
    return 0;
}

}  // namespace

int numeric_progression_draft(const std::vector<int32_t>& h, int d0, int max_k, int32_t* out) {
    if (h.empty()) return 0;
    const size_t w = std::min(h.size(), static_cast<size_t>(kNumWindow));
    return numeric_progression_draft_span(h.data() + (h.size()-w), static_cast<int>(w), d0, max_k, out);
}

int SuffixDrafter::auto_sam_min_from_env() {
    const char* on = std::getenv("STRATA_MTP_AUTOSAM");
    if (!on || std::strcmp(on, "1") != 0) return 0;
    const char* s = std::getenv("STRATA_MTP_AUTOSAM_MIN_MATCH");
    if (!s) return 4;
    int n = 0;
    const char* end = s + std::strlen(s);
    const auto result = std::from_chars(s, end, n);
    return result.ec == std::errc{} && result.ptr == end && n >= 4 && n <= 64 ? n : 4;
}

bool SuffixDrafter::shelf_index_from_env() noexcept {
    const char* s = std::getenv("STRATA_SHELF_NGRAM");
    return s && std::strcmp(s, "1") == 0;
}

bool SuffixDrafter::prefill_overlap_from_env() noexcept {
    const char* s = std::getenv("STRATA_SUFFIX_PREFILL_OVERLAP");
    return s && std::strcmp(s, "1") == 0;
}

SuffixDrafter::SuffixDrafter(int min_match, int max_match, size_t capacity_tokens, int auto_sam_min, bool shelf_index)
    : min_match_(std::max(min_match, auto_sam_min > 0 ? std::clamp(auto_sam_min, 4, 64) : 3)),
      max_match_(std::max(min_match_, max_match)) {
    constexpr size_t kMaxCapTokens = static_cast<size_t>(1) << 24;   // 16M tokens upper bound to guard shift overflow
    const size_t clamped_cap = std::min(capacity_tokens, kMaxCapTokens);
    const size_t min_cap = std::max<size_t>(clamped_cap, 16);
    size_t cap = 1;
    while (cap < min_cap * 2) cap <<= 1;                  // load factor <= 0.5 at the nominal capacity
    if (auto_sam_min > 0) {
        cap = std::clamp<size_t>(cap, 4096, 65536);   // 32..512 KiB; no probing, rehash or second token history
        auto_sam_.resize(cap);
    } else if (shelf_index) {
        shelf2_.resize(kShelfBuckets);
        shelf4_.resize(kShelfBuckets);
    } else {
        // Capacity hint is a ceiling for the same historical bounded
        // policy, not an eager allocation for every serving slot. Keep
        // the idle table tiny; growing before saturation is lossless.
        table_limit_ = cap;
        table_.resize(std::min<size_t>(cap,64));
        cap=table_.size();
    }
    mask_ = cap - 1;
    // Actual prompt ingestion reserves the live vectors. Auto-SAM and
    // Shelf retain their original fixed bucket geometry.
}

void SuffixDrafter::set_shadow_sam(bool on) {
    shadow_sam_on_ = on && auto_sam_.empty();
    if (!shadow_sam_on_) {
        sam_holder_.reset();
        sam_synced_ = 0;
    }
}

bool SuffixDrafter::swift_sam_hybrid_from_env() noexcept {
    return strata::spec::swift_sam_hybrid_enabled();
}

bool SuffixDrafter::should_bypass_mtp(int draft_len, bool is_dflash2) const noexcept {
    if (draft_len < 2 || last_match_ < std::max(1, min_match_)) return false;
    return evaluate_sam_hybrid(last_match_, draft_len, min_match_, is_dflash2).mode == HybridDraftMode::BypassMtp;
}

void SuffixDrafter::sync_shadow_sam() {
    if (!sam_holder_) sam_holder_ = std::make_shared<SamHolder>();
    // Snapshots share a read-only index only while their histories agree.
    // Retain the bounded SAM's sliding window and match cursor on divergence.
    if (sam_synced_ != hist_.size() && sam_holder_.use_count() > 1)
        sam_holder_ = std::make_shared<SamHolder>(*sam_holder_);
    if (sam_synced_ > hist_.size()) {
        if (sam_synced_ == sam_holder_->sam.size()) {
            sam_holder_->sam.rewind_to(hist_.size());
            sam_synced_ = hist_.size();
        } else {
            sam_holder_->sam.reset();
            sam_synced_ = 0;
        }
    }
    if (sam_synced_ < hist_.size()) {
        sam_holder_->sam.append(hist_.data() + sam_synced_, hist_.size() - sam_synced_);
        sam_synced_ = hist_.size();
    }
}

void SuffixDrafter::configure_from_env() {
    auto read_int = [](const char* key, int current, int disabled) {
        const char* s = std::getenv(key);
        if (!s || !*s) return current;
        const char* end = s + std::strlen(s);
        int value = 0;
        const auto r = std::from_chars(s, end, value);
        return r.ec == std::errc{} && r.ptr == end ? value : disabled;
    };
    const char* repeat = std::getenv("STRATA_SHELF_PERIODIC");
    periodic_ = repeat && std::strcmp(repeat, "1") == 0;
    const char* probe = std::getenv("STRATA_SHELF_NGRAM_PROBE");
    shelf_probe_ = probe && std::strcmp(probe, "1") == 0;
    if (shelf_probe_) {
        const std::string dispatch_info = unified_dispatch::dispatch_summary();
        std::fprintf(stderr, "strata Shelf ngram: index=%d periodic=%d [%s]\n",
                     !shelf2_.empty(), periodic_, dispatch_info.c_str());
    }
    cons_single_ = std::max(0, read_int("STRATA_SUFFIX_CONS", cons_single_, 0));
    digit0_ = read_int("STRATA_SUFFIX_DIGIT0", digit0_, -1);
    bool want_sam = false;
    bool sam_specified = false;
    if (const char* s = std::getenv("STRATA_SHADOW_SAM"); s != nullptr && s[0] != '\0') {
        sam_specified = true;
        want_sam = want_sam || (s[0] == '1' && s[1] == '\0');
    }
    if (const char* h = std::getenv("STRATA_SWIFT_SAM_HYBRID"); h != nullptr && h[0] != '\0') {
        sam_specified = true;
        want_sam = want_sam || swift_sam_hybrid_from_env();
    }
    if (sam_specified) set_shadow_sam(want_sam);
}

void SuffixDrafter::reset() {
    if (!hist_.empty()) {
        // A short unrelated request should not dirty the entire index
        // sized for --max-context. Recompute homes rather than storing a
        // second list of touched entries. Every displaced slot lies in the
        // occupied run starting at its home. Stopping at an earlier cleared
        // slot is safe: that visit already cleared the rest of the run.
        const size_t n = hist_.size();
        if (!table_.empty() && n <= table_.size() / 8) {
            for (size_t end = 2; end < n; ++end) {
                size_t i = (key_at(end) >> 1) & mask_;
                while (table_[i]) { table_[i] = 0; i = (i + 1) & mask_; }
            }
        } else if (!table_.empty()) {
            std::fill(table_.begin(), table_.end(), 0u);
        }
        if (!auto_sam_.empty() && n <= auto_sam_.size() / 8) {
            for (size_t end = 4; end < n; ++end)
                auto_sam_[quad_key(hist_[end - 4], hist_[end - 3], hist_[end - 2], hist_[end - 1]) & mask_] = {};
        } else if (!auto_sam_.empty()) {
            std::fill(auto_sam_.begin(), auto_sam_.end(), AutoPair{});
        }
        if (!shelf2_.empty() && n <= kShelfBuckets / 8) {
            constexpr size_t mask = kShelfBuckets - 1;
            for (size_t end = 3; end < n; ++end) {
                shelf2_[quad_key(0, 0, hist_[end - 2], hist_[end - 1]) & mask] = {};
                if (end >= 4) shelf4_[quad_key(hist_[end - 4], hist_[end - 3], hist_[end - 2], hist_[end - 1]) & mask] = {};
            }
        } else if (!shelf2_.empty() || !shelf4_.empty()) {
            std::fill(shelf2_.begin(), shelf2_.end(), ShelfBucket{});
            std::fill(shelf4_.begin(), shelf4_.end(), ShelfBucket{});
        }
        previous_.clear();
        hist_.clear();
    }
    last_match_ = 0;
    last_source_ = 0;
    shelf_repeat_noted_ = false;
    prompt_prefix_active_ = false;
    prompt_prefix_source_ = 0;
    sam_synced_ = 0;
    if (sam_holder_.use_count() > 1) sam_holder_.reset();
    else if (sam_holder_) sam_holder_->sam.reset();
}

uint64_t SuffixDrafter::key_at(size_t end) const {
    return trigram_key(hist_[end - 2], hist_[end - 1], hist_[end]);
}

// Grow before the live upper bound exceeds 1/4 capacity; allocate
// an eighth-full next table for low probe cost and never
// exceed the old nominal table limit. Rebinding chronological occurrences
// preserves both the exact hash-collision chains and inverse insertion
// order required by prompt-tail rollback.
size_t SuffixDrafter::desired_table_size(size_t tokens) const noexcept {
    if(!table_limit_)return 0;
    size_t cap=std::min<size_t>(table_limit_,64);
    // Avoid overflow of 2*tokens for unusually large histories.
    while(cap<table_limit_&&tokens>cap/8)cap*=2;
    return cap;
}
void SuffixDrafter::ensure_trigram_capacity(size_t tokens) {
    if(!table_limit_||table_.size()==table_limit_||
       tokens<=table_.size()/4)return;
    const size_t cap=desired_table_size(tokens);
    if(cap<=table_.size())return;
    std::vector<uint32_t> fresh(cap);
    const size_t mask=cap-1;
    const auto* h=hist_.data();
    for(size_t end=2;end<hist_.size()&&end<=UINT32_MAX;++end) {
        const int32_t a=h[end-2],b=h[end-1],c=h[end];
        auto* head=find_head_trigram(fresh.data(),h,mask,trigram_key(a,b,c),a,b,c);
        // Old table could not saturate before growing, so predecessor
        // positions are already exact; no second occurrence array.
        if(head)*head=static_cast<uint32_t>(end);
    }
    table_.swap(fresh);
    mask_=mask;
}
void SuffixDrafter::release_excess_index(size_t incoming) {
    const size_t want=desired_table_size(incoming);
    // Only reclaim a large, empty default table when the replacement
    // is substantially smaller; normal reset/replay keeps warm memory.
    if(!hist_.empty())return;
    if(want&&table_.size()/4>want) {
        std::vector<uint32_t> small(want);
        table_.swap(small);mask_=want-1;
    }
    if(previous_.capacity()/4>incoming)std::vector<uint32_t>().swap(previous_);
    if(hist_.capacity()/4>incoming)std::vector<int32_t>().swap(hist_);
}
void SuffixDrafter::replace_prompt_prefix(size_t common,size_t incoming) {
    if(common>=hist_.size())return;
    if(!table_.empty()&&!sam_holder_&&hist_.size()<=table_.size()&&
       hist_.size()<=previous_.size()&&common>=hist_.size()-common) {
        auto* tab=table_.data();const auto* h=hist_.data();
        for(size_t end=hist_.size();end>std::max<size_t>(2,common);) {
            --end;
            const int32_t a=h[end-2],b=h[end-1],c=h[end];
            if(auto* head=find_head_trigram(tab,h,mask_,trigram_key(a,b,c),a,b,c))
                *head=previous_[end];
        }
        previous_.resize(common);hist_.resize(common);
        shelf_repeat_noted_=false;
    }else {
        reset();
        release_excess_index(incoming);
    }
}

SuffixDrafter::CandidateView SuffixDrafter::recent(uint32_t end, int limit, uint32_t* pos) const {
    int count = 0;
    while (end) {
        pos[count++] = end;
        if (count == limit) break;
        end = previous_[end];
    }
    return {pos, count};
}

SuffixDrafter::CandidateView SuffixDrafter::candidates(int32_t a, int32_t b, int32_t c, int32_t d, uint32_t* pos) {
    if (!shelf2_.empty()) {
        constexpr size_t mask = kShelfBuckets - 1;
        const auto& x = shelf2_[quad_key(0, 0, c, d) & mask];
        const auto& y = shelf4_[quad_key(a, b, c, d) & mask];
        // Merge newest-first, de-duplicating shared occurrences. Hash hits
        // are only candidates: matching always checks real token IDs.
        int i = 0, j = 0, n = 0;
        while (i < WAYS || j < WAYS) {
            const uint32_t p = i < WAYS ? x.pos[i] : 0;
            const uint32_t q = j < WAYS ? y.pos[j] : 0;
            if (!p && !q) break;
            if (p >= q) ++i;
            if (q >= p) ++j;
            pos[n++] = std::max(p, q);
        }
        return {pos, n};
    }
    if (auto_sam_.empty()) {
        const auto* head = find_head_trigram(table_.data(), hist_.data(), mask_, trigram_key(b, c, d), b, c, d);
        return recent(head ? *head : 0, WAYS, pos);
    }
    const AutoPair& pair = auto_sam_[quad_key(a, b, c, d) & mask_];
    return {pair.pos, pair.pos[1] ? 2 : pair.pos[0] ? 1 : 0};
}

size_t SuffixDrafter::ingest_prompt_prefix(const int64_t* ids, size_t prefix_len, size_t budget,size_t planned_total) {
    if (ids == nullptr || prefix_len == 0 || budget == 0) return 0;
    if(prompt_prefix_active_) {
        // Fast path applies only to the same immutable input allocation.
        // A different prompt can share both endpoints while changing the
        // entire interior. Revalidate such a replacement immediately.
        if(prompt_prefix_source_!=reinterpret_cast<uintptr_t>(ids)||hist_.size()>prefix_len||
           (!hist_.empty()&&(static_cast<int64_t>(hist_.front())!=ids[0]||
            static_cast<int64_t>(hist_.back())!=ids[hist_.size()-1])))
            prompt_prefix_active_=false;
    }
    if(!prompt_prefix_active_) {
        const size_t common=prefix_len<hist_.size()-hist_.size()/2?0:static_cast<size_t>(
            std::mismatch(hist_.begin(),hist_.end(),ids,ids+prefix_len).first-hist_.begin());
        replace_prompt_prefix(common,std::max(prefix_len,planned_total));
        last_match_=last_source_=0;
        prompt_prefix_active_=true;prompt_prefix_source_=reinterpret_cast<uintptr_t>(ids);
    }
    const size_t keep = hist_.size();
    if (keep >= prefix_len) return 0;
    const size_t take = std::min(prefix_len - keep, budget);
    // The serving caller already knows the immutable full prompt extent.
    // Reserve the physical table once before chunked prefill; the hint
    // affects memory allocation only, never indexing or model input.
    if(planned_total) {
        const size_t planned=std::max(prefix_len,planned_total);
        if(!table_.empty()) {
            const size_t indexed=std::min<size_t>(planned,static_cast<size_t>(UINT32_MAX)+1);
            if(indexed>previous_.capacity())previous_.reserve(indexed);
            ensure_trigram_capacity(planned);
        }
        if(planned>hist_.capacity())hist_.reserve(planned);
    }
    append_ids(ids + keep, take);
    return take;
}

void SuffixDrafter::set_prompt(const std::vector<int64_t>& ids) {
    prompt_prefix_active_=false;prompt_prefix_source_=0;
    const size_t common=ids.size()<hist_.size()-hist_.size()/2?0:static_cast<size_t>(
        std::mismatch(hist_.begin(),hist_.end(),ids.begin(),ids.end()).first-hist_.begin());
    replace_prompt_prefix(common,ids.size());
    last_match_ = last_source_ = 0;
    const size_t keep = hist_.size();
    if (ids.size() > keep) append_ids(ids.data() + keep, ids.size() - keep);
}

void SuffixDrafter::append(const int32_t* tokens, size_t n) {
    prompt_prefix_active_=false;prompt_prefix_source_=0;
    append_ids(tokens, n);
}

template <class T>
void SuffixDrafter::append_ids(const T* tokens, size_t n) {
    if (tokens == nullptr || n == 0) return;
    const size_t first=hist_.size();
    if(n>hist_.max_size()-first)throw std::length_error("suffix history extent");
    const size_t total=first+n;
    // A caller may append a span exposed by history(). Track its offset
    // before allocations rather than passing an invalidated self-range
    // to vector::insert. Never allocate a separate history copy.
    size_t alias_offset=0;
    bool alias=false;
    if constexpr(std::is_same_v<T,int32_t>) {
        const auto before=std::less<const int32_t*>{};
        if(first&&!before(tokens,hist_.data())&&before(tokens,hist_.data()+first)) {
            alias_offset=static_cast<size_t>(tokens-hist_.data());
            if(n>first-alias_offset)throw std::length_error("suffix aliased input extent");
            alias=true;
        }
    }
    if(!table_.empty()) {
        const size_t prev_target=std::min<size_t>(total,static_cast<size_t>(UINT32_MAX)+1);
        if(prev_target>previous_.capacity()) {
            const size_t cap=previous_.capacity(),lim=previous_.max_size();
            const size_t doubled=cap>lim/2?lim:cap*2;
            previous_.reserve(std::max(prev_target,doubled));
        }
        ensure_trigram_capacity(total);
    }
    if(alias) {
        hist_.resize(total);
        std::memmove(hist_.data()+first,hist_.data()+alias_offset,n*sizeof(int32_t));
    }else if(n==1)hist_.push_back(static_cast<int32_t>(*tokens));
    else hist_.insert(hist_.end(),tokens,tokens+n);
    if (!table_.empty()) {
        uint32_t* const tab = table_.data();
        const int32_t* const h = hist_.data();
        const size_t mask = mask_;
        const size_t hist_sz = hist_.size();
        // Common decode hot path: single accepted token appended past the 2-token preamble.
        if (n == 1 && first >= 2 && first <= UINT32_MAX) {
            const int32_t a = h[first - 2], b = h[first - 1], c = h[first];
            auto* head = find_head_trigram(tab, h, mask, trigram_key(a, b, c), a, b, c);
            previous_.push_back(head ? *head : 0u);
            if (head) *head = static_cast<uint32_t>(first);
            return;
        }
        const size_t prev_target = std::min<size_t>(hist_sz, static_cast<size_t>(UINT32_MAX) + 1);
        if (previous_.size() < prev_target) previous_.resize(prev_target, 0u);
        uint32_t* const prev_data = previous_.data();
        // Resolve keys in small ordered batches. The table can be much
        // larger than L2: warm home buckets while hashing later trigrams,
        // but never publish a link until its predecessors are committed.
        const auto publish = [&](size_t end, uint64_t key) noexcept {
            auto* head = find_head_trigram(tab, h, mask, key, h[end - 2], h[end - 1], h[end]);
            prev_data[end] = head ? *head : 0u;
            if (head) *head = static_cast<uint32_t>(end);
        };
        size_t end = std::max<size_t>(first, 2);
#if defined(__GNUC__) || defined(__clang__)
        constexpr size_t kGroup = 32;
        for (; end + kGroup <= hist_sz && end <= UINT32_MAX - (kGroup - 1); end += kGroup) {
            uint64_t keys[kGroup];
            for (size_t k = 0; k < kGroup; ++k) {
                const size_t e = end + k;
                keys[k] = trigram_key(h[e - 2], h[e - 1], h[e]);
                __builtin_prefetch(tab + ((keys[k] >> 1) & mask), 1, 2);
            }
            for (size_t k = 0; k < kGroup; ++k) publish(end + k, keys[k]);
        }
#endif
        for (; end < hist_sz && end <= UINT32_MAX; ++end) {
            publish(end, trigram_key(h[end - 2], h[end - 1], h[end]));
        }
        return;
    }
    if (!auto_sam_.empty()) {
        size_t end = std::max<size_t>(first, 4);
#if defined(__GNUC__) || defined(__clang__)
        constexpr size_t kGroup = 32;
        for (; end + kGroup <= hist_.size() && end <= UINT32_MAX - (kGroup - 1); end += kGroup) {
            size_t idxs[kGroup];
            for (size_t k = 0; k < kGroup; ++k) {
                const size_t e = end + k;
                idxs[k] = quad_key(hist_[e - 4], hist_[e - 3], hist_[e - 2], hist_[e - 1]) & mask_;
                __builtin_prefetch(auto_sam_.data() + idxs[k], 1, 2);
            }
            for (size_t k = 0; k < kGroup; ++k) {
                AutoPair& pair = auto_sam_[idxs[k]];
                pair.pos[1] = pair.pos[0];
                pair.pos[0] = static_cast<uint32_t>(end + k - 1);
            }
        }
#endif
        for (; end < hist_.size() && end <= UINT32_MAX; ++end) {
            // Publish an occurrence only once its successor is committed.
            // Both ways stay available for older hits; no speculative mutation
            // (including propose_after), hence no rollback on rejection.
            AutoPair& pair = auto_sam_[quad_key(hist_[end - 4], hist_[end - 3], hist_[end - 2], hist_[end - 1]) & mask_];
            pair.pos[1] = pair.pos[0];
            pair.pos[0] = static_cast<uint32_t>(end - 1);
        }
        return;
    }
    if (!shelf2_.empty()) {
        constexpr size_t mask = kShelfBuckets - 1;
        const auto publish = [](ShelfBucket& bucket, size_t p) {
            for (int w = WAYS - 1; w > 0; --w) bucket.pos[w] = bucket.pos[w - 1];
            bucket.pos[0] = static_cast<uint32_t>(p);
        };
        size_t end = std::max<size_t>(first, 3);
        if (end == 3 && end < hist_.size()) {
            publish(shelf2_[quad_key(0, 0, hist_[1], hist_[2]) & mask], 2);
            ++end;
        }
#if defined(__GNUC__) || defined(__clang__)
        constexpr size_t kGroup = 32;
        for (; end + kGroup <= hist_.size() && end <= UINT32_MAX - (kGroup - 1); end += kGroup) {
            size_t idx2[kGroup], idx4[kGroup];
            for (size_t k = 0; k < kGroup; ++k) {
                const size_t p = end + k - 1;
                idx2[k] = quad_key(0, 0, hist_[p - 1], hist_[p]) & mask;
                idx4[k] = quad_key(hist_[p - 3], hist_[p - 2], hist_[p - 1], hist_[p]) & mask;
                __builtin_prefetch(shelf2_.data() + idx2[k], 1, 2);
                __builtin_prefetch(shelf4_.data() + idx4[k], 1, 2);
            }
            for (size_t k = 0; k < kGroup; ++k) {
                const size_t p = end + k - 1;
                publish(shelf2_[idx2[k]], p);
                publish(shelf4_[idx4[k]], p);
            }
        }
#endif
        for (; end < hist_.size() && end <= UINT32_MAX; ++end) {
            // Only index completed ends; reserving a way for the live
            // suffix would evict an older candidate with a real successor.
            const size_t p = end - 1;
            publish(shelf2_[quad_key(0, 0, hist_[p - 1], hist_[p]) & mask], p);
            if (p >= 3) publish(shelf4_[quad_key(hist_[p - 3], hist_[p - 2], hist_[p - 1], hist_[p]) & mask], p);
        }
    }
}

int SuffixDrafter::propose_lookup(int max_k, int32_t* out, bool& repeated) {
    last_match_ = 0;
    const size_t n = hist_.size();
    if (out == nullptr || max_k <= 0 || n < 4) return 0;
    const size_t cur = n - 1;
    uint32_t scratch[kCandidateCap];
    CandidateView c;
    if (!table_.empty() && cur <= UINT32_MAX) {
        // The live end takes one way but cannot follow itself. Its link
        // is also zero for a failed insertion into a saturated table.
        c = recent(previous_[cur], WAYS - 1, scratch);
    } else {
        c = candidates(hist_[cur - 3], hist_[cur - 2], hist_[cur - 1], hist_[cur], scratch);
    }
    if (!c.count) return 0;
    const TokenView tokens{hist_.data(),n};
    return cons_single_ > 0
               ? match_consensus(c.pos,c.count,tokens,cur,min_match_,max_match_,cons_single_,max_k,out,last_match_)
               : match_plain(c.pos,c.count,tokens,cur,min_match_,max_match_,max_k,out,last_match_,periodic_,&repeated);
}

int SuffixDrafter::propose(int max_k, int32_t* out) {
    // No pending tokens or competing proposal source on the common path.
    // Keep periodic telemetry on the full path when explicitly requested.
    if (digit0_ < 0 && !shadow_sam_on_ && !shelf_probe_) {
        bool repeated = false;
        const int k = propose_lookup(max_k, out, repeated);
        last_source_ = k ? 1 : 0;
        return k;
    }
    return propose_after(nullptr, 0, max_k, out);
}

int SuffixDrafter::propose_after(const int32_t* extra, int n_extra, int max_k, int32_t* out) {
    last_source_ = 0;
    if (out == nullptr || max_k <= 0) { last_match_ = 0; return 0; }
    const int safe_extra = (extra != nullptr && n_extra > 0) ? n_extra : 0;
    int32_t pending_stack[kStackToksCap];
    std::vector<int32_t> pending_heap;
    if(safe_extra) {
        const auto before=std::less<const int32_t*>{};
        if(before(out,extra+safe_extra)&&before(extra,out+max_k)) {
            if(safe_extra<=kStackToksCap) {
                std::memcpy(pending_stack,extra,size_t(safe_extra)*sizeof(int32_t));
                extra=pending_stack;
            }else {
                pending_heap.assign(extra,extra+safe_extra);extra=pending_heap.data();
            }
        }
    }
    const size_t n0 = hist_.size();
    const size_t total = n0 + static_cast<size_t>(safe_extra);

    int nn = 0;
    int32_t nb[16];
    if (digit0_ >= 0 && total >= 8) {
        const size_t w = std::min<size_t>(total, static_cast<size_t>(kNumWindow));
        if (safe_extra == 0) {
            nn = numeric_progression_draft_span(hist_.data() + (n0 - w), static_cast<int>(w),
                                                digit0_, std::min(max_k, 16), nb);
        } else if (static_cast<size_t>(safe_extra) >= w) {
            // This tail is already contiguous: no stack staging when
            // all live numeric samples come from the pending span.
            nn = numeric_progression_draft_span(extra + (static_cast<size_t>(safe_extra) - w),
                                                static_cast<int>(w), digit0_, std::min(max_k, 16), nb);
        } else {
            int32_t tail[kNumWindow];
            const size_t start = total - w;
            const size_t from_hist = (start < n0) ? (n0 - start) : 0;
            const size_t from_extra = w - from_hist;
            if (from_hist > 0) std::memcpy(tail, hist_.data() + start, from_hist * sizeof(int32_t));
            if (from_extra > 0) std::memcpy(tail + from_hist, extra + (static_cast<size_t>(safe_extra) - from_extra),
                                            from_extra * sizeof(int32_t));
            nn = numeric_progression_draft_span(tail, static_cast<int>(w), digit0_, std::min(max_k, 16), nb);
        }
    }

    const auto use_number = [&] {
        std::memcpy(out, nb, static_cast<size_t>(nn) * sizeof(int32_t));
        last_match_ = max_match_;
        last_source_ = 2;
        return nn;
    };
    // Numeric proposals win ties, so a full budget cannot be beaten.
    if (nn == max_k) return use_number();
    int nl = 0;
    bool repeated = false;
    if (safe_extra == 0) {
        nl = propose_lookup(max_k, out, repeated);
    } else {
        last_match_ = 0;
        if (total >= 4) {
            const TokenView tokens{hist_.data(),n0,extra,static_cast<size_t>(safe_extra)};
            const size_t cur = total - 1;
            uint32_t scratch[kCandidateCap];
            const auto c = candidates(tokens.at(cur-3),tokens.at(cur-2),tokens.at(cur-1),tokens.at(cur),scratch);
            if (c.count) {
                nl = cons_single_ > 0
                         ? match_consensus(c.pos, c.count, tokens, cur, min_match_, max_match_, cons_single_, max_k, out, last_match_)
                         : match_plain(c.pos, c.count, tokens, cur, min_match_, max_match_, max_k, out, last_match_);
            }
        }
    }

    if (nn > 0 && nn >= nl) return use_number();
    if (nl > 0) last_source_ = 1;

    // Wave s11p37: sink dynamically-toggled swift_df2_overlap_w3_enabled() inside shadow_sam_on_ guard.
    if (shadow_sam_on_ && total > static_cast<size_t>(min_match_) &&
        !(nl >= max_k &&
          last_match_ >= ((SharedNgram8Cache::enabled() || swift_df2_overlap_w3_enabled())
                              ? static_cast<int>(DualOrderSuffixDrafter::kLongOrder)
                              : 12))) {
        sync_shadow_sam();
        int32_t sb[kStackToksCap];
        int sm = 0;
        const int ns = sam_holder_->sam.propose_after(safe_extra > 0 ? extra : nullptr, safe_extra,
                                                      std::min(max_k, kStackToksCap), sb, &sm);
        if (sm >= min_match_ && ns > 0 && (nl == 0 || sm > last_match_ || (sm == last_match_ && ns > nl))) {
            std::memcpy(out, sb, static_cast<size_t>(ns) * sizeof(int32_t));
            last_match_ = sm;
            last_source_ = 3;
            return ns;
        }
    }
    if (repeated && shelf_probe_ && !shelf_repeat_noted_) {
        shelf_repeat_noted_ = true;
        std::fprintf(stderr, "strata Shelf ngram: periodic proposal produced\n");
    }
    return nl;
}

}  // namespace strata::spec
