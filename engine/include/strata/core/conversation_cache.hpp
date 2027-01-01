#pragma once
#ifndef STRATA_CORE_CONVERSATION_CACHE_HPP
#define STRATA_CORE_CONVERSATION_CACHE_HPP
// CPU-only ownership and matching policy for parked conversations (token, image, and steering match required).

#include "strata/core/conversation_buffer.hpp"
#include "strata/core/conversation_token_match.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <cstring>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#include <deque>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <new>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(__GLIBC__)
#include <malloc.h>
#endif

namespace strata::core {

namespace detail {

inline int conversation_simd_level() noexcept {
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

inline uint64_t first_token_hash64(int64_t tok) noexcept {
    uint64_t x = static_cast<uint64_t>(tok) + 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx512f")))
inline size_t fast_lcp_i32_avx512(const int32_t* a, const int32_t* b, size_t n) noexcept {
    size_t i = 0;
    for (; i + 64 <= n; i += 64) {
        const __mmask16 m0 = _mm512_cmpneq_epi32_mask(
            _mm512_loadu_si512(reinterpret_cast<const void*>(a + i)),
            _mm512_loadu_si512(reinterpret_cast<const void*>(b + i)));
        const __mmask16 m1 = _mm512_cmpneq_epi32_mask(
            _mm512_loadu_si512(reinterpret_cast<const void*>(a + i + 16)),
            _mm512_loadu_si512(reinterpret_cast<const void*>(b + i + 16)));
        const __mmask16 m2 = _mm512_cmpneq_epi32_mask(
            _mm512_loadu_si512(reinterpret_cast<const void*>(a + i + 32)),
            _mm512_loadu_si512(reinterpret_cast<const void*>(b + i + 32)));
        const __mmask16 m3 = _mm512_cmpneq_epi32_mask(
            _mm512_loadu_si512(reinterpret_cast<const void*>(a + i + 48)),
            _mm512_loadu_si512(reinterpret_cast<const void*>(b + i + 48)));
        if ((m0 | m1 | m2 | m3) != 0) {
            if (m0) return i + static_cast<size_t>(__builtin_ctz(static_cast<unsigned>(m0)));
            if (m1) return i + 16u + static_cast<size_t>(__builtin_ctz(static_cast<unsigned>(m1)));
            if (m2) return i + 32u + static_cast<size_t>(__builtin_ctz(static_cast<unsigned>(m2)));
            return i + 48u + static_cast<size_t>(__builtin_ctz(static_cast<unsigned>(m3)));
        }
    }
    for (; i + 16 <= n; i += 16) {
        const __m512i va = _mm512_loadu_si512(reinterpret_cast<const void*>(a + i));
        const __m512i vb = _mm512_loadu_si512(reinterpret_cast<const void*>(b + i));
        const __mmask16 m = _mm512_cmpneq_epi32_mask(va, vb);
        if (m != 0) return i + static_cast<size_t>(__builtin_ctz(static_cast<unsigned>(m)));
    }
    while (i < n && a[i] == b[i]) ++i;
    return i;
}

__attribute__((target("avx2")))
inline size_t fast_lcp_i32_avx2(const int32_t* a, const int32_t* b, size_t n) noexcept {
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m256i va0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
        const __m256i vb0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
        const __m256i eq0 = _mm256_cmpeq_epi32(va0, vb0);
        const __m256i va1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i + 8));
        const __m256i vb1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i + 8));
        const __m256i eq1 = _mm256_cmpeq_epi32(va1, vb1);
        if (_mm256_movemask_epi8(_mm256_and_si256(eq0, eq1)) != -1) {
            const uint32_t m0 = ~static_cast<uint32_t>(_mm256_movemask_epi8(eq0));
            if (m0 != 0) return i + (static_cast<size_t>(__builtin_ctz(m0)) >> 2);
            const uint32_t m1 = ~static_cast<uint32_t>(_mm256_movemask_epi8(eq1));
            return i + 8u + (static_cast<size_t>(__builtin_ctz(m1)) >> 2);
        }
    }
    for (; i + 8 <= n; i += 8) {
        const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
        const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
        const uint32_t m = ~static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi32(va, vb)));
        if (m != 0) return i + (static_cast<size_t>(__builtin_ctz(m)) >> 2);
    }
    while (i < n && a[i] == b[i]) ++i;
    return i;
}

__attribute__((target("avx512f")))
inline size_t fast_lcp_i32_i64_avx512(const int32_t* a, const int64_t* b, size_t n) noexcept {
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        const __mmask8 m0 = _mm512_cmpneq_epi64_mask(
            _mm512_maskz_cvtepi32_epi64(static_cast<__mmask8>(0xFFu), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i))),
            _mm512_loadu_si512(reinterpret_cast<const void*>(b + i)));
        const __mmask8 m1 = _mm512_cmpneq_epi64_mask(
            _mm512_maskz_cvtepi32_epi64(static_cast<__mmask8>(0xFFu), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i + 8))),
            _mm512_loadu_si512(reinterpret_cast<const void*>(b + i + 8)));
        const __mmask8 m2 = _mm512_cmpneq_epi64_mask(
            _mm512_maskz_cvtepi32_epi64(static_cast<__mmask8>(0xFFu), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i + 16))),
            _mm512_loadu_si512(reinterpret_cast<const void*>(b + i + 16)));
        const __mmask8 m3 = _mm512_cmpneq_epi64_mask(
            _mm512_maskz_cvtepi32_epi64(static_cast<__mmask8>(0xFFu), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i + 24))),
            _mm512_loadu_si512(reinterpret_cast<const void*>(b + i + 24)));
        if ((m0 | m1 | m2 | m3) != 0) {
            if (m0) return i + static_cast<size_t>(__builtin_ctz(static_cast<unsigned>(m0)));
            if (m1) return i + 8u + static_cast<size_t>(__builtin_ctz(static_cast<unsigned>(m1)));
            if (m2) return i + 16u + static_cast<size_t>(__builtin_ctz(static_cast<unsigned>(m2)));
            return i + 24u + static_cast<size_t>(__builtin_ctz(static_cast<unsigned>(m3)));
        }
    }
    for (; i + 8 <= n; i += 8) {
        const __m512i va = _mm512_maskz_cvtepi32_epi64(static_cast<__mmask8>(0xFFu), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i)));
        const __m512i vb = _mm512_loadu_si512(reinterpret_cast<const void*>(b + i));
        const __mmask8 m = _mm512_cmpneq_epi64_mask(va, vb);
        if (m != 0) return i + static_cast<size_t>(__builtin_ctz(static_cast<unsigned>(m)));
    }
    while (i < n && static_cast<int64_t>(a[i]) == b[i]) ++i;
    return i;
}

__attribute__((target("avx2")))
inline size_t fast_lcp_i32_i64_avx2(const int32_t* a, const int64_t* b, size_t n) noexcept {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256i va0 = _mm256_cvtepi32_epi64(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i)));
        const __m256i vb0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
        const __m256i eq0 = _mm256_cmpeq_epi64(va0, vb0);
        const __m256i va1 = _mm256_cvtepi32_epi64(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i + 4)));
        const __m256i vb1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i + 4));
        const __m256i eq1 = _mm256_cmpeq_epi64(va1, vb1);
        if (_mm256_movemask_epi8(_mm256_and_si256(eq0, eq1)) != -1) {
            const uint32_t m0 = ~static_cast<uint32_t>(_mm256_movemask_epi8(eq0));
            if (m0 != 0) return i + (static_cast<size_t>(__builtin_ctz(m0)) >> 3);
            const uint32_t m1 = ~static_cast<uint32_t>(_mm256_movemask_epi8(eq1));
            return i + 4u + (static_cast<size_t>(__builtin_ctz(m1)) >> 3);
        }
    }
    for (; i + 4 <= n; i += 4) {
        const __m256i va = _mm256_cvtepi32_epi64(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i)));
        const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
        const uint32_t m = ~static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi64(va, vb)));
        if (m != 0) return i + (static_cast<size_t>(__builtin_ctz(m)) >> 3);
    }
    while (i < n && static_cast<int64_t>(a[i]) == b[i]) ++i;
    return i;
}
#endif

inline size_t fast_lcp_i32_scalar64(const int32_t* a, const int32_t* b, size_t n) noexcept {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t a0, b0, a1, b1, a2, b2, a3, b3;
        std::memcpy(&a0, a + i, 8);     std::memcpy(&b0, b + i, 8);
        std::memcpy(&a1, a + i + 2, 8); std::memcpy(&b1, b + i + 2, 8);
        std::memcpy(&a2, a + i + 4, 8); std::memcpy(&b2, b + i + 4, 8);
        std::memcpy(&a3, a + i + 6, 8); std::memcpy(&b3, b + i + 6, 8);
        if (((a0 ^ b0) | (a1 ^ b1) | (a2 ^ b2) | (a3 ^ b3)) != 0) break;
    }
    while (i < n && a[i] == b[i]) ++i;
    return i;
}

inline size_t fast_lcp_i32_i64_scalar64(const int32_t* a, const int64_t* b, size_t n) noexcept {
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const uint64_t d0 = static_cast<uint64_t>(static_cast<int64_t>(a[i])) ^ static_cast<uint64_t>(b[i]);
        const uint64_t d1 = static_cast<uint64_t>(static_cast<int64_t>(a[i + 1])) ^ static_cast<uint64_t>(b[i + 1]);
        const uint64_t d2 = static_cast<uint64_t>(static_cast<int64_t>(a[i + 2])) ^ static_cast<uint64_t>(b[i + 2]);
        const uint64_t d3 = static_cast<uint64_t>(static_cast<int64_t>(a[i + 3])) ^ static_cast<uint64_t>(b[i + 3]);
        if ((d0 | d1 | d2 | d3) != 0) break;
    }
    while (i < n && static_cast<int64_t>(a[i]) == b[i]) ++i;
    return i;
}

template<class Token>
inline size_t fast_token_prefix_length(const int32_t* a, const Token* b, size_t n) noexcept {
    if constexpr (std::is_same_v<Token, int32_t>) {
        const size_t head = std::min(n, size_t{4});
        size_t i = 0;
        while (i < head && a[i] == b[i]) ++i;
        if (i != head || i == n) return i;
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
        const int lvl = conversation_simd_level();
        if (lvl >= 2) return i + fast_lcp_i32_avx512(a + i, b + i, n - i);
        if (lvl >= 1) return i + fast_lcp_i32_avx2(a + i, b + i, n - i);
#endif
        return i + fast_lcp_i32_scalar64(a + i, b + i, n - i);
    } else if constexpr (std::is_same_v<Token, int64_t>) {
        const size_t head = std::min(n, size_t{4});
        size_t i = 0;
        while (i < head && static_cast<int64_t>(a[i]) == b[i]) ++i;
        if (i != head || i == n) return i;
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
        const int lvl = conversation_simd_level();
        if (lvl >= 2) return i + fast_lcp_i32_i64_avx512(a + i, b + i, n - i);
        if (lvl >= 1) return i + fast_lcp_i32_i64_avx2(a + i, b + i, n - i);
#endif
        return i + fast_lcp_i32_i64_scalar64(a + i, b + i, n - i);
    } else {
        return token_prefix_length(a, b, n);
    }
}

template<class Token>
inline size_t fast_token_prefix_length(const std::vector<int32_t>& a, const std::vector<Token>& b, size_t n) {
    if constexpr (std::is_same_v<Token, int32_t> || std::is_same_v<Token, int64_t>) {
        return fast_token_prefix_length(a.data(), b.data(), std::min({n, a.size(), b.size()}));
    } else {
        return token_prefix_length(a, b, n);
    }
}

template<class Token>
inline bool fast_token_prefix_equal(const std::vector<int32_t>& a, const std::vector<Token>& b, size_t n) {
    if (n > a.size() || n > b.size()) return false;
    if (n == 0) return true;
    if constexpr (std::is_same_v<Token, int32_t> || std::is_same_v<Token, int64_t>) {
        return fast_token_prefix_length(a.data(), b.data(), n) == n;
    } else {
        return token_prefix_equal(a, b, n);
    }
}

// O(1) multi-point pre-filter: rejects endpoint and interior divergences before full SIMD scan.
// Never truncates int64_t tokens and never produces false negatives.
template<class Token>
inline bool probe_points_match(const std::vector<int32_t>& a, const std::vector<Token>& b, size_t n) noexcept {
    if (n > a.size() || n > b.size()) return false;
    if (n == 0) return true;
    if constexpr (std::is_same_v<Token, int32_t> || std::is_same_v<Token, int64_t>) {
        if (static_cast<int64_t>(a[0]) != static_cast<int64_t>(b[0])) return false;
        if (static_cast<int64_t>(a[n - 1]) != static_cast<int64_t>(b[n - 1])) return false;
        if (n >= 4) {
            const size_t mid = n >> 1;
            const size_t q1 = n >> 2;
            if (static_cast<int64_t>(a[mid]) != static_cast<int64_t>(b[mid])) return false;
            if (static_cast<int64_t>(a[q1]) != static_cast<int64_t>(b[q1])) return false;
            if (n >= 8) {
                const size_t q3 = n - 1 - q1;
                if (static_cast<int64_t>(a[q3]) != static_cast<int64_t>(b[q3])) return false;
            }
        }
        return true;
    } else {
        return a.front() == b.front() && a[n - 1] == b[n - 1];
    }
}

} // namespace detail


/// Release free glibc heap pages back to the OS via malloc_trim(0); returns false on other allocators.
inline bool release_free_heap() {
#if defined(__GLIBC__)
    ::malloc_trim(0);
    return true;
#else
    return false;
#endif
}

struct ConversationImageKey {
    int64_t start = 0;
    uint64_t hash = 0;
    bool operator==(const ConversationImageKey& o) const noexcept {
        return start == o.start && hash == o.hash;
    }
};

// Capacity arithmetic is a budget contract, not truncated payload size.
inline size_t conv_sat_add(size_t a,size_t b) noexcept { return b>SIZE_MAX-a?SIZE_MAX:a+b; }
inline size_t conv_sat_mul(size_t a,size_t b) noexcept { return b&&a>SIZE_MAX/b?SIZE_MAX:a*b; }
template<class... N> inline size_t conv_sum(N... n) noexcept {
    size_t total=0;
    ((total=conv_sat_add(total,size_t(n))),...);
    return total;
}

struct ConversationCheckpoint {
    std::vector<int32_t> ids;
    std::vector<ConversationImageKey> imgs;
    std::vector<uint8_t> gdn, ple, tails, dead, block_pos;
    uint64_t used = 0; // upstream root-pinned/LRU checkpoint retention
    // STRATA_CKPT_VRAM_SLOTS: the tag of the device copy of `gdn` (0: none).  Set by conversation_checkpoint_save, the
    // only writer of a checkpoint's GDN bytes besides a whole copy (which keeps them equal, so it keeps the tag).
    uint64_t dev_tag = 0;
    // A shared-prefix pin (the request key pin=N): this checkpoint is the read-only prefix many suffix queries branch
    // from, so retention never evicts it (conv_cache.hpp) and a parked conversation holding it stays parked.  A run-time
    // mark only: it is not in the session file, a request that pins the same prefix again sets it.
    bool pinned = false;
    // --prefill-pipe on a layer split: the plan a prompt segment [from, to) is read in - its chunk (0: none), the loan
    // its buffers were laid out for (which experts the prompt reads in place and which it streams: that sets bits
    // too), the pipe value it was planned with, whether it is one chunk and whether the plan changed the buffers'
    // chunks.  A periodic checkpoint taken inside such a segment keeps it, so a read that goes on from there reads the
    // rest in the same chunks with the same loan.  Run-time only, like `pinned` (a layer split saves no session files).
    struct PromptPlan {
        int64_t chunk = 0, from = -1, to = -1, lend = 0;
        double pipe = 0.0;
        bool single = false, chunked = false;
    } plan;
    // Ordinary layer-split checkpoints retain each device's running state.
    // Whole-session parking is currently single-GPU and rejects these parts.
    std::vector<ConversationCheckpoint> stage_parts;

    // A staged recurrent checkpoint may itself be evicted/overwritten while
    // its background host write is still running. The selective join follows
    // the owning GDN vector through moves (including split-stage assembly).
    using GdnCompletion=void(*)(const void*);
    GdnCompletion gdn_completion=nullptr;
    void wait_gdn() const noexcept {if(gdn_completion && !gdn.empty())gdn_completion(gdn.data());}
    void move_gdn_from(ConversationCheckpoint& other) noexcept {
        if(this==&other)return;
        wait_gdn();
        gdn=std::move(other.gdn);
        gdn_completion=std::exchange(other.gdn_completion,nullptr);
    }
    ConversationCheckpoint()=default;
    ~ConversationCheckpoint(){wait_gdn();}
    ConversationCheckpoint(ConversationCheckpoint&& other) noexcept
        : ids(std::move(other.ids)),imgs(std::move(other.imgs)),gdn(std::move(other.gdn)),ple(std::move(other.ple)),
          tails(std::move(other.tails)),dead(std::move(other.dead)),block_pos(std::move(other.block_pos)),used(other.used),
          dev_tag(other.dev_tag),pinned(other.pinned),plan(other.plan),stage_parts(std::move(other.stage_parts)),
          gdn_completion(std::exchange(other.gdn_completion,nullptr)) {}
    ConversationCheckpoint& operator=(ConversationCheckpoint&& other) noexcept {
        if(this!=&other){ConversationCheckpoint next(std::move(other));this->~ConversationCheckpoint();
            ::new(static_cast<void*>(this)) ConversationCheckpoint(std::move(next));}
        return *this;
    }
    ConversationCheckpoint(const ConversationCheckpoint& other)
        : ids((other.wait_gdn(),other.ids)),imgs(other.imgs),gdn(other.gdn),ple(other.ple),tails(other.tails),
          dead(other.dead),block_pos(other.block_pos),used(other.used),dev_tag(other.dev_tag),pinned(other.pinned),
          plan(other.plan),stage_parts(other.stage_parts) {}
    ConversationCheckpoint& operator=(const ConversationCheckpoint& other) {
        if(this!=&other){ConversationCheckpoint next(other);*this=std::move(next);}
        return *this;
    }

    size_t bytes() const {
        size_t n=conv_sum(conv_sat_mul(ids.capacity(),sizeof(int32_t)),
            conv_sat_mul(imgs.capacity(),sizeof(ConversationImageKey)),gdn.capacity(),
            ple.capacity(),tails.capacity(),dead.capacity(),block_pos.capacity(),
            conv_sat_mul(stage_parts.capacity(),sizeof(ConversationCheckpoint)));
        for(const auto& part:stage_parts)n=conv_sat_add(n,part.bytes());
        return n;
    }
};

// Identity-layout K/V pages and completed indexer rows. For streamed layers the
// source is the authoritative host pool, NOT the replaceable VRAM slots.
struct ConversationKv {
    int format = 0;
    int64_t cells = 0, heads = 0, head_dim = 0, page_size = 0, pooled_rows = 0, idx_dim = 0;
    ConversationBuffer k, v, k_scale, v_scale, pooled;
    // STRATA_PARK_VRAM_MIB: the tag this layer's parts were recorded under in the park's VRAM slot (0: none).  Set by
    // conversation_kv_save; a restore that finds the slot copies from it instead of from the buffers above.
    uint64_t dev_tag = 0;
    // Host payload completion is part of this image's lifetime, not the
    // reusable global staging slot's. Zero means that every byte landed.
    std::shared_future<int> host_transfer;
    bool host_payload_ready() const noexcept {
        if (!host_transfer.valid()) return true;
        try { return host_transfer.get() == 0; }
        catch (...) { return false; }
    }
    // STRATA_PARK_VRAM_MIB: set while a background copy fills the buffers above from the slot; its deleter waits for
    // that copy and releases the slot. This token survives on individual layers when they
    // are retained for the next park (ConversationCache::retain), and go in any order.  Last member: it goes before
    // any buffer.
    std::shared_ptr<void> pending;

    // A pending token can be shared across every layer of an image. Its
    // LAST deleter is not sufficient to protect an earlier layer's storage.
    // Each individual payload owns its own positive completion receipt.
    void wait_host_transfer() const noexcept { (void)host_payload_ready(); }
    ConversationKv()=default;
    ~ConversationKv(){wait_host_transfer();}
    ConversationKv(ConversationKv&&) noexcept=default;
    ConversationKv& operator=(ConversationKv&& other) noexcept {
        if(this!=&other) {
            // Destroy/wait before replacing any of the DMA destinations.
            this->~ConversationKv();
            ::new (static_cast<void*>(this)) ConversationKv(std::move(other));
        }
        return *this;
    }
    ConversationKv(const ConversationKv& other)
        : format((other.wait_host_transfer(),other.format)), cells(other.cells), heads(other.heads),
          head_dim(other.head_dim), page_size(other.page_size), pooled_rows(other.pooled_rows), idx_dim(other.idx_dim),
          k(other.k), v(other.v), k_scale(other.k_scale), v_scale(other.v_scale), pooled(other.pooled),
          dev_tag(other.dev_tag), host_transfer(other.host_transfer), pending(other.pending) {}
    ConversationKv& operator=(const ConversationKv& other) {
        if(this!=&other) { ConversationKv copy(other); *this=std::move(copy); }
        return *this;
    }
    size_t bytes() const {
        return conv_sum(k.bytes(),v.bytes(),k_scale.bytes(),v_scale.bytes(),pooled.bytes());
    }
};

struct ConversationKvReuse {
    std::vector<ConversationKv> kv;
    // Original image extent for validation, and the earliest subsequent rewrite.
    int64_t captured_tokens = 0, unchanged_tokens = 0;
    // With a layer split: the later stages' own retained K/V, one per stage, same extents (empty: none)
    std::vector<ConversationKvReuse> stages;
    // The conversation the image was captured from (the first stage's only): a park reuses it only for the prefix it
    // shares with the conversation then in the main session (a batch slot may have replaced that session's K/V since).
    std::vector<int32_t> ids;
    std::vector<ConversationImageKey> images;
    bool cvec = true;
    size_t bytes() const {
        size_t n=conv_sum(conv_sat_mul(images.capacity(),sizeof(ConversationImageKey)),conv_sat_mul(kv.capacity(),sizeof(ConversationKv)),
            conv_sat_mul(stages.capacity(),sizeof(ConversationKvReuse)),conv_sat_mul(ids.capacity(),sizeof(int32_t)));
        for(const auto& layer:kv)n=conv_sat_add(n,layer.bytes());
        for(const auto& s:stages)n=conv_sat_add(n,s.bytes());
        return n;
    }
};

/// Layer-split parking: each running checkpoint holds the first stage's state and, in `stage_parts`, one part per
/// later stage; a parked conversation keeps them in one image per stage.  `split` MOVES the checkpoints apart (no
/// running state is copied): the complete ones (a part for each of `stages` stages) into `stage0` and `parts[k]`,
/// every part carrying the checkpoint's ids / images / LRU stamp, the others aside; `merge` puts them back in their
/// original order.  merge(split(x)) == x.
struct ConversationCheckpointSplit {
    std::vector<ConversationCheckpoint> stage0;
    std::vector<std::vector<ConversationCheckpoint>> parts;   ///< [stage][checkpoint]
    std::vector<ConversationCheckpoint> rest;                 ///< not split (no complete set of stage parts)
    std::vector<bool> complete;                               ///< per original position: in stage0/parts or in rest
};

inline ConversationCheckpointSplit conversation_checkpoints_split(std::vector<ConversationCheckpoint>&& checks,
                                                                  size_t stages) {
    ConversationCheckpointSplit out;
    out.parts.resize(stages);
    out.complete.reserve(checks.size());
    size_t whole = 0;
    for (const auto& c : checks) {
        const bool complete = c.stage_parts.size() == stages;
        out.complete.push_back(complete);
        whole += complete ? 1 : 0;
    }
    out.stage0.reserve(whole);
    out.rest.reserve(checks.size() - whole);
    for (auto& parts : out.parts) parts.reserve(whole);
    // Allocate and copy identity metadata before moving any running state.
    // If allocation fails, every input checkpoint remains usable by the caller.
    for (const auto& c : checks) {
        if (c.stage_parts.size() != stages) continue;
        for (size_t k = 0; k < stages; ++k) {
            ConversationCheckpoint part;
            const auto& src = c.stage_parts[k];
            // The running session normally already owns per-stage token IDs.
            // Only build replacements where the parent's identity differs.
            if (src.ids != c.ids) part.ids = c.ids;
            if (src.imgs != c.imgs) part.imgs = c.imgs;
            part.used = c.used; part.pinned = c.pinned;
            part.plan = src.plan;
            out.parts[k].push_back(std::move(part));
        }
    }
    size_t w = 0;
    for (auto& c : checks) {
        if (c.stage_parts.size() != stages) { out.rest.push_back(std::move(c)); continue; }
        for (size_t k = 0; k < stages; ++k) {
            auto& dst = out.parts[k][w];
            auto& src = c.stage_parts[k];
            if (dst.ids.empty() && !c.ids.empty()) dst.ids = std::move(src.ids);
            if (dst.imgs.empty() && !c.imgs.empty()) dst.imgs = std::move(src.imgs);
            dst.move_gdn_from(src); dst.dev_tag = src.dev_tag; dst.ple = std::move(src.ple);
            dst.tails = std::move(src.tails); dst.dead = std::move(src.dead);
            dst.block_pos = std::move(src.block_pos);
        }
        c.stage_parts.clear();
        out.stage0.push_back(std::move(c));
        ++w;
    }
    checks.clear();
    return out;
}

/// false (and `out` empty) when the parts do not line up: a stage with another number of checkpoints, or a part
/// whose ids differ from its checkpoint's.
inline bool conversation_checkpoints_merge(ConversationCheckpointSplit&& split, std::vector<ConversationCheckpoint>& out) {
    out.clear();
    for (const auto& p : split.parts)
        if (p.size() != split.stage0.size()) return false;
    size_t whole = 0, other = 0;
    for (bool c : split.complete) (c ? whole : other) += 1;
    if (!split.complete.empty() && (whole != split.stage0.size() || other != split.rest.size())) return false;
    if (split.complete.empty() && !split.rest.empty()) return false;
    const bool all_whole = split.complete.empty();   // a restored image: all whole
    for (size_t j = 0; j < split.stage0.size(); ++j)
        for (const auto& p : split.parts)
            if (p[j].ids != split.stage0[j].ids || p[j].imgs != split.stage0[j].imgs ||
                !p[j].stage_parts.empty()) return false;
    // Allocate the directories before moving any of the running-state payloads.
    // stage0 from split() already retains sufficient stage_parts capacity.
    out.reserve(all_whole ? split.stage0.size() : split.complete.size());
    for (auto& cp : split.stage0) {
        if (!cp.stage_parts.empty()) return false;
        cp.stage_parts.reserve(split.parts.size());
    }
    size_t w = 0, r = 0;
    const size_t count = all_whole ? split.stage0.size() : split.complete.size();
    for (size_t i = 0; i < count; ++i) {
        const bool c = all_whole || split.complete[i];
        if (!c) { out.push_back(std::move(split.rest[r++])); continue; }
        ConversationCheckpoint cp = std::move(split.stage0[w]);
        for (auto& p : split.parts) cp.stage_parts.push_back(std::move(p[w]));
        ++w;
        out.push_back(std::move(cp));
    }
    return true;
}

/// Returns every checkpoint whose tokens are a strict prefix of `live` (empty for image prompts).
inline std::vector<ConversationCheckpoint> conversation_checkpoints_prefixing(
        const std::vector<ConversationCheckpoint>& checks, const std::vector<int32_t>& live, bool image) {
    std::vector<ConversationCheckpoint> out;
    if (image) return out;
    for (const ConversationCheckpoint& c : checks)
        if (c.ids.size() < live.size() &&
            (c.ids.empty() || (detail::probe_points_match(c.ids, live, c.ids.size()) &&
                               detail::fast_token_prefix_equal(c.ids, live, c.ids.size()))))
            out.push_back(c);
    return out;
}

// Selective completion of a live checkpoint copy. Unlike a shared_ptr
// deleter alone, a copy or replacement can explicitly join BEFORE it reads
// or releases the DMA destination, even if another reference exists.
struct LiveSnapshotCompletion {
    using Join=void(*)(const void*);
    LiveSnapshotCompletion(const void* dst,Join join):dst_(dst),join_(join){}
    ~LiveSnapshotCompletion(){wait();}
    void wait() const noexcept {std::call_once(once_,[this]{join_(dst_);});}
private:
    const void* dst_;
    Join join_;
    mutable std::once_flag once_;
};

struct SavedConversation {
    // Runtime compatibility only; NOT a model/weights identity or disk schema.
    std::array<int64_t, 18> geometry{};
    // The session's layer carve the image was captured from ([0, n_layers) on one GPU); restore requires the same.
    int64_t layer_lo = 0, layer_hi = 0;
    ConversationCheckpoint live;
    std::vector<ConversationCheckpoint> checkpoints;
    std::vector<ConversationKv> kv; // main layers followed by the draft layer
    bool cvec = true;
    // with a layer split, the later stages' own images, one per stage, in stage order
    std::vector<SavedConversation> stage_images;
    // STRATA_PARK_ASYNC: set while a background copy fills this image's K/V; its deleter waits for that copy, and as
    // one of the last members it runs before any buffer is freed (whichever copy of the image goes last)
    std::shared_ptr<void> pending;
    // STRATA_CKPT_ASYNC: the same for the background copy that fills `live.gdn` (the park's running state)
    std::shared_ptr<LiveSnapshotCompletion> live_pending;

    void wait_live() const noexcept {if(live_pending)live_pending->wait();}
    SavedConversation()=default;
    ~SavedConversation(){wait_live();}
    SavedConversation(SavedConversation&&) noexcept=default;
    SavedConversation& operator=(SavedConversation&& other) noexcept {
        if(this!=&other) {
            // The old live/kv destinations must outlive their transfer
            // completion, including overwrites by deque erase/move.
            // `other` may even be a nested stage of this image. Move it out
            // before destroying the parent that owns the stage directory.
            SavedConversation next(std::move(other));
            this->~SavedConversation();
            ::new (static_cast<void*>(this)) SavedConversation(std::move(next));
        }
        return *this;
    }
    SavedConversation(const SavedConversation& other)
        : geometry(other.geometry), layer_lo(other.layer_lo), layer_hi(other.layer_hi),
          live((other.wait_live(),other.live)), checkpoints(other.checkpoints), kv(other.kv), cvec(other.cvec),
          stage_images(other.stage_images), pending(other.pending) {}
    SavedConversation& operator=(const SavedConversation& other) {
        if(this!=&other){SavedConversation copy(other);*this=std::move(copy);}
        return *this;
    }

    /// Holds a pinned shared prefix (see ConversationCheckpoint::pinned): the parked-conversation budget keeps it.
    bool pinned() const {
        for (const auto& c : checkpoints) if (c.pinned) return true;
        return false;
    }

    size_t bytes() const {
        size_t n=conv_sum(live.bytes(),conv_sat_mul(checkpoints.capacity(),sizeof(ConversationCheckpoint)),
            conv_sat_mul(kv.capacity(),sizeof(ConversationKv)),conv_sat_mul(stage_images.capacity(),sizeof(SavedConversation)));
        for(const auto& s:stage_images)n=conv_sat_add(n,s.bytes());
        for(const auto& c:checkpoints)n=conv_sat_add(n,c.bytes());
        for(const auto& k:kv)n=conv_sat_add(n,k.bytes());
        return n;
    }
};

/// `c` holds the state `ids` (with `images`) describes, or a continuation of it: its tokens start with `ids` and
/// its pictures below ids.size() are exactly `images`.  What an idle batch slot holds is then parked already (or
/// a longer continuation is), so the slot need not park it again before an admission overwrites it.
template<class Token>
bool conversation_covers(const ConversationCheckpoint& c, const std::vector<Token>& ids,
                         const std::vector<ConversationImageKey>& images) {
    const size_t n = ids.size();
    if (n == 0 || c.ids.size() < n) return false;
    if (!detail::probe_points_match(c.ids, ids, n)) return false;
    size_t j = 0;
    for (const auto& image : c.imgs) {
        if (image.start >= (int64_t) n) continue;
        if (j == images.size() || !(images[j++] == image)) return false;
    }
    // Image identities are also necessary. Reject a foreign image before
    // reading the full token prefix (which can be a million tokens).
    return j == images.size() && detail::fast_token_prefix_equal(c.ids, ids, n);
}

// Reject length and endpoint mismatches before walking a long shared
// prompt. Endpoints are never proof of a hit: compare all IDs and images.
template<class Token>
bool conversation_prefix_possible(const ConversationCheckpoint& c, const std::vector<Token>& prompt) {
    const size_t n = c.ids.size();
    return n && n < prompt.size() && detail::probe_points_match(c.ids, prompt, n);
}

template<class Token>
int64_t conversation_prefix(const ConversationCheckpoint& c, const std::vector<Token>& prompt,
                            const std::vector<ConversationImageKey>& images) {
    const size_t n = c.ids.size();
    // The last prompt token always starts the next verify window.
    if (!conversation_prefix_possible(c, prompt)) return 0;
    size_t j = 0;
    for (const auto& image : images) {
        if (image.start >= (int64_t) n) continue;
        if (j == c.imgs.size() || !(c.imgs[j++] == image)) return 0;
    }
    if (j != c.imgs.size()) return 0;
    return detail::fast_token_prefix_equal(c.ids, prompt, n) ? (int64_t) n : 0;
}

// Checkpoints can be unsorted, from different branches, or tied. Try the
// longest plausible one first: a match dominates every shorter candidate.
// A false lead can otherwise force O(sum of all prefix lengths) token reads
// while every shorter, already dominated candidate succeeds. Preserve strict
// first-on-tie and allocation-free lookup when trying the next longest.
template<class Token>
const ConversationCheckpoint* conversation_checkpoint_above(const std::vector<ConversationCheckpoint>& checks,
                                                            const std::vector<Token>& prompt,
                                                            const std::vector<ConversationImageKey>& images,
                                                            int64_t floor) {
    const ConversationCheckpoint* lead = nullptr;
    int64_t longest = floor;
    for (const auto& c : checks) {
        if ((int64_t) c.ids.size() <= longest || !conversation_prefix_possible(c, prompt)) continue;
        lead = &c;
        longest = (int64_t) c.ids.size();
        if (c.ids.size() == prompt.size() - 1) break;
    }
    if (!lead || conversation_prefix(*lead, prompt, images)) return lead;
    const auto shorter = [](const auto& a, const auto& b) { return a.ids.size() < b.ids.size(); };
    if (std::is_sorted(checks.begin(), checks.end(), shorter)) {
        // Real checkpoint chains normally arrive sorted by extent. Visit
        // equal-length groups from longest to shortest, but each group in
        // its original order. No allocation, including very long chains.
        for (size_t end = checks.size(); end > 0;) {
            const size_t n = checks[end - 1].ids.size();
            if ((int64_t)n <= floor) break;
            size_t begin = end - 1;
            while (begin > 0 && checks[begin - 1].ids.size() == n) --begin;
            for (size_t i = begin; i < end; ++i)
                if (&checks[i] != lead && conversation_prefix(checks[i], prompt, images)) return &checks[i];
            end = begin;
        }
        return nullptr;
    }
    // Small unsorted sibling chains get the same descending search using a
    // bounded stack directory (no shared state or allocation). For rare
    // larger unsorted directories preserve the existing linear fallback.
    std::array<const ConversationCheckpoint*, 64> plausible;
    size_t count = 0;
    bool overflow = false;
    for (const auto& c : checks) {
        if (&c == lead || (int64_t)c.ids.size() <= floor || !conversation_prefix_possible(c, prompt)) continue;
        if (count == plausible.size()) { overflow = true; break; }
        plausible[count++] = &c;
    }
    if (!overflow) {
        std::sort(plausible.begin(), plausible.begin() + count, [](const auto* a, const auto* b) {
            return a->ids.size() != b->ids.size() ? a->ids.size() > b->ids.size() : a < b;
        });
        for (size_t i = 0; i < count; ++i)
            if (conversation_prefix(*plausible[i], prompt, images)) return plausible[i];
        return nullptr;
    }
    const ConversationCheckpoint* best = nullptr;
    for (const auto& c : checks) {
        if (&c == lead || (int64_t) c.ids.size() <= floor) continue;
        if (conversation_prefix(c, prompt, images)) {
            best = &c;
            floor = (int64_t) c.ids.size();
            if (floor == longest) break;
        }
    }
    return best;
}

inline constexpr int conversation_cache_swap_default_block_mib = 0;
inline bool parse_conversation_cache_swap_block_mib(std::string_view text, int& mib) {
    if (text.empty()) return false;
    for (const char c : text) if (c < '0' || c > '9') return false;
    int64_t value = 0;
    const auto result = std::from_chars(text.data(), text.data() + text.size(), value);
    if (result.ec != std::errc{} || result.ptr != text.data() + text.size() || value < 0 || value > 256) return false;
    mib = (int) value;
    return true;
}

// The parser bounds this value; zero leaves the original switch/retain path alone.
inline constexpr size_t conversation_cache_swap_block_bytes(int mib) {
    return (mib > 0 && static_cast<size_t>(mib) <= (SIZE_MAX >> 20)) ? (static_cast<size_t>(mib) << 20) : 0;
}

namespace detail {
    struct ConversationCacheEntryRecord {
        uint64_t serial=0;
        size_t bytes=0, deepest=SIZE_MAX, max_tokens=0, first_pin=SIZE_MAX;
        bool pinned=false;
        static ConversationCacheEntryRecord from(uint64_t serial,size_t bytes,const SavedConversation& e) {
            ConversationCacheEntryRecord r;r.serial=serial;r.bytes=bytes;r.max_tokens=e.live.ids.size();
            for(size_t i=0;i<e.checkpoints.size();++i) {
                const auto& c=e.checkpoints[i];
                if(r.deepest==SIZE_MAX||c.ids.size()>e.checkpoints[r.deepest].ids.size())r.deepest=i;
                r.pinned|=c.pinned;
                if (c.pinned) r.first_pin=std::min(r.first_pin,c.ids.size());
                r.max_tokens=std::max(r.max_tokens,c.ids.size());
            }
            return r;
        }
    };
} // namespace detail
class ConversationCache {
    using EntryRecord=detail::ConversationCacheEntryRecord;
public:
    struct Match {
        size_t index = 0;
        int64_t tokens = 0;
        bool live = false;
        uint64_t serial = 0;   // the entry's identity; its index shifts when entries before it go
    };

    ConversationCache(size_t budget, size_t slots, int64_t min_tokens = 0)
        : budget_(budget), slots_(slots), min_tokens_(min_tokens) {}
    ConversationCache(const ConversationCache& other)
        : ConversationCache(other.budget_,other.slots_,other.min_tokens_) {
        entries_=other.entries_;
        records_=other.records_;
        // Container copies may compact spare capacity. Recompute the
        // owned image cost once for the clone rather than importing the
        // source's (different) physical allocation ledger.
        for(size_t i=0;i<entries_.size();++i) {
            auto& r=records_[i];
            r=EntryRecord::from(r.serial,entries_[i].bytes(),entries_[i]);
            bytes_=conv_sat_add(bytes_,r.bytes);
        }
        reuse_=other.reuse_;reuse_bytes_=reuse_.bytes();
        evictions_=other.evictions_;superseded_=other.superseded_;borrowed_=other.borrowed_;
        next_serial_=other.next_serial_;guarded_=other.guarded_;guard_blocked_=other.guard_blocked_;
        first_tok_bloom_=other.first_tok_bloom_;
        pool_=other.pool_;sink_=other.sink_;
#if defined(STRATA_MIXED_SPLIT)
        on_drop=other.on_drop;taking_=other.taking_;
#endif
    }
    ConversationCache& operator=(const ConversationCache& other) {
        if(this!=&other){ConversationCache next(other);*this=std::move(next);}
        return *this;
    }
    ConversationCache(ConversationCache&&)=default;
    ConversationCache& operator=(ConversationCache&&)=default;
    bool enabled() const { return budget_ != 0 && slots_ != 0; }
    /// `--conversation-cache-min-tokens`: whether a conversation of this length is worth one of `slots`.  Every
    /// parked conversation costs a whole slot whatever its length, so a client that interleaves short side requests
    /// with one long conversation spends the cache on the side requests and evicts the long one (oldest first) -
    /// exactly the reuse it wanted.  0 parks every conversation, whatever its size.
    bool wants(int64_t tokens) const { return min_tokens_ <= 0 || tokens >= min_tokens_; }
    size_t bytes() const { return conv_sat_add(bytes_,reuse_bytes_); }
    /// STRATA_PARK_SEGPOOL_MIB: the segment pool whose idle (resident, unused) bytes count against this cache's budget
    /// beside the images: make_room() gives them back BEFORE the budget could push an image out, so the pool never causes
    /// an eviction, a refused park or a failed RAM check that the cache would not have had without it.  Not owned; the
    /// pool outlives the cache.  bytes() stays the images' (what the logs and every caller have always meant).
    void set_pool(SegmentPoolBudget* pool) { pool_ = pool; }
    /// The SSD tier (P2 of the cache admission design): a conversation the budget or the RAM gate evicts is handed to `sink`
    /// instead of being destroyed (its RAM is freed when the sink returns).  Not for the copies drop_superseded() drops (the
    /// outgoing chain holds them) or for clear() (#879: after non-finite logits nothing is kept).  Empty: as before.
    void set_evict_sink(std::function<void(SavedConversation&&)> sink) { sink_ = std::move(sink); }
    size_t pool_idle_bytes() const { return pool_ != nullptr ? pool_->idle_bytes() : 0; }
    /// What the cache holds in RAM: its images, the retained K/V and the pool's idle bytes
    size_t resident_bytes() const { const size_t b=bytes();return b+std::min(pool_idle_bytes(),SIZE_MAX-b); }
    size_t size() const { return entries_.size(); }
    size_t evictions() const { return evictions_; }
    // the longest parked conversation, in tokens (--kv-grow keeps the K/V that long while it could be restored)
    int64_t longest_tokens() const {
        int64_t n = 0;
        for (const auto& e : entries_) n = std::max<int64_t>(n, (int64_t) e.live.ids.size());
        return n;
    }

    // Retain only the restored K/V buffers, not duplicate running checkpoints.
    // This optimization never evicts a parked conversation to make itself fit.
    // `stage_kv`: with a layer split, the later stages' restored K/V (one per stage), retained with the first's.
    // `ids`: the conversation the K/V belongs to (take_reuse_for refuses it for any other; none: never reused).
    void retain(std::vector<ConversationKv>&& kv, int64_t tokens,
                std::vector<std::vector<ConversationKv>>&& stage_kv = {}, const std::vector<int32_t>& ids = {},
                const std::vector<ConversationImageKey>& images = {}, bool cvec = true) {
        reset_reuse();
        if (!enabled() || tokens <= 0) return;
        ConversationKvReuse candidate{std::move(kv), tokens, tokens, {}, {}, {}, cvec};
        candidate.stages.reserve(stage_kv.size());
        for (auto& k : stage_kv) candidate.stages.push_back(ConversationKvReuse{std::move(k), tokens, tokens, {}, {}, {}, cvec});
        const size_t payload=candidate.bytes();
        const size_t identity=conv_sum(conv_sat_mul(ids.size(),sizeof(int32_t)),
                                       conv_sat_mul(images.size(),sizeof(ConversationImageKey)));
        // Unknown/insufficient room: do not allocate then discard a full copy
        // of 256K/1M token IDs. Optional retained data must also fit beside
        // charged idle segments; it never evicts a parked image.
        const size_t charged=resident_bytes();
        if (charged>budget_ || payload>budget_-charged || identity>budget_-charged-payload) return;
        candidate.ids=ids;
        candidate.images=images;
        size_t bytes=conv_sum(payload,conv_sat_mul(candidate.ids.capacity(),sizeof(int32_t)),
                              conv_sat_mul(candidate.images.capacity(),sizeof(ConversationImageKey)));
        if(bytes<=budget_-charged) {
            reuse_=std::move(candidate);reuse_bytes_=bytes;
        }
    }
    void limit_reuse(int64_t first_dirty) {
        reuse_.unchanged_tokens = std::min(reuse_.unchanged_tokens, first_dirty);
        for (auto& s : reuse_.stages) s.unchanged_tokens = std::min(s.unchanged_tokens, first_dirty);
        if (reuse_.unchanged_tokens <= 0) reset_reuse();
    }
    ConversationKvReuse take_reuse() { reuse_bytes_=0;return std::exchange(reuse_,{}); }
    // The retained K/V for parking `live`: limited to the prefix `live` shares with the conversation it was captured
    // from, and nothing when they share none.  Without this a park after a batch slot gave its conversation back to the
    // main session wrote the RESTORED conversation's K/V into the new one's image (#1503, a cross-conversation leak).
    template<class Token>
    ConversationKvReuse take_reuse_for(const std::vector<Token>& live,
                                       const std::vector<ConversationImageKey>& images = {},
                                       bool cvec = true) {
        ConversationKvReuse r=take_reuse();
        // The dirty frontier already makes every later token unusable. Do
        // not walk a potentially million-token continuation just to discard
        // that result. Include the latest stage frontier for generic callers.
        if (r.unchanged_tokens <= 0 || r.cvec != cvec) return {};
        int64_t frontier = r.unchanged_tokens;
        for (const auto& st : r.stages) frontier = std::max(frontier, st.unchanged_tokens);
        size_t n = std::min({r.ids.size(), live.size(), static_cast<size_t>(frontier)});
        // Equal vision placeholder IDs can encode different images. An image at
        // token j only affects state from j onwards. Malformed ordering cannot
        // establish any useful identity; ordinary captured image keys are sorted.
        n = image_frontier(r.images, images, n);
        const int64_t same = n ? (int64_t) detail::fast_token_prefix_length(r.ids, live, n) : 0;
        r.unchanged_tokens = std::min(r.unchanged_tokens, same);
        for (auto& st : r.stages) st.unchanged_tokens = std::min(st.unchanged_tokens, same);
        if (r.unchanged_tokens <= 0) return {};
        // The capture consumes only the verified extent and owned layer buffers.
        // Do not carry a second copy of long prompt IDs into snapshot allocation.
        std::vector<int32_t>().swap(r.ids);
        std::vector<ConversationImageKey>().swap(r.images);
        return r;
    }
    size_t retained_bytes() const { return reuse_bytes_; }
    int64_t retained_tokens() const { return reuse_.kv.empty() ? 0 : reuse_.unchanged_tokens; }
    // take_reuse_for can use a positive prefix exactly when the first tokens match.
    template<class Token>
    bool has_reuse_for(const std::vector<Token>& live,
                       const std::vector<ConversationImageKey>& images = {}, bool cvec = true) const {
        return retained_tokens() > 0 && reuse_.cvec == cvec && !reuse_.ids.empty() && !live.empty() &&
               token_equal(reuse_.ids.front(), live.front()) && image_frontier(reuse_.images, images, 1) != 0;
    }
    bool can_fit(size_t incoming, size_t held = 0) const {
        return enabled() && held <= budget_ && incoming <= budget_ - held &&
               entries_.size() < slots_ && bytes() <= budget_ - held - incoming;
    }

    template<class Token>
    Match best(const std::vector<Token>& prompt, const std::vector<ConversationImageKey>& images, bool cvec,
               int64_t floor_tokens = 0) const {
        Match best;
        // Ties prefer the most recently parked branch, then its live state.
        // An already active session/slot of equal length wins before either.
        int64_t floor = std::max<int64_t>(0, floor_tokens);
        if (prompt.empty() || (size_t) floor >= prompt.size() - 1) return best;
        if constexpr (std::is_same_v<Token, int32_t> || std::is_same_v<Token, int64_t>) {
            if (!may_have_first_token(static_cast<int64_t>(prompt.front()), cvec)) return best;
        }
        for (size_t i = entries_.size(); i-- > 0;) {
            const auto& e = entries_[i];
            if (e.cvec != cvec || records_[i].max_tokens<=size_t(floor)) continue;
            if ((int64_t) e.live.ids.size() > floor && conversation_prefix(e.live, prompt, images)) {
                floor = (int64_t) e.live.ids.size();
                best = {i, floor, true, records_[i].serial};
                if ((size_t) floor == prompt.size() - 1) break;
            }
            if (const auto* c = conversation_checkpoint_above(e.checkpoints, prompt, images, floor)) {
                floor = (int64_t) c->ids.size();
                best = {i, floor, false, records_[i].serial};
                if ((size_t) floor == prompt.size() - 1) break;
            }
        }
        return best;
    }

    /// A parked conversation holds this state already (its live tokens or one of its checkpoints start with `ids`,
    /// same pictures, same steering): see conversation_covers.  Read-only; no LRU effect.
    template<class Token>
    bool holds(const std::vector<Token>& ids, const std::vector<ConversationImageKey>& images, bool cvec) const {
        if (ids.empty()) return false;
        if constexpr (std::is_same_v<Token, int32_t> || std::is_same_v<Token, int64_t>) {
            if (!may_have_first_token(static_cast<int64_t>(ids.front()), cvec)) return false;
        }
        for(size_t i=0;i<entries_.size();++i) {
            const auto& e=entries_[i];
            if(e.cvec!=cvec||records_[i].max_tokens<ids.size())continue;
            if (conversation_covers(e.live, ids, images)) return true;
            for (const auto& c : e.checkpoints)
                if (conversation_covers(c, ids, images)) return true;
        }
        return false;
    }

    SavedConversation take(size_t index) {
        SavedConversation out = std::move(entries_.at(index));
        bytes_ -= records_[index].bytes;
#if defined(STRATA_MIXED_SPLIT)
        taking_ = true;   // (handed out to be restored: not a drop)
#endif
        erase(index);
#if defined(STRATA_MIXED_SPLIT)
        taking_ = false;
#endif
        return out;
    }

    // True when `m` matches an interior (non-deepest, non-pinned) checkpoint and should be borrowed rather than taken.
    bool borrows(const Match& m) const {
        if (m.tokens <= 0 || m.live || m.index >= entries_.size() || records_[m.index].serial != m.serial) return false;
        const auto& e=entries_[m.index];
        const auto& r=records_[m.index];
        if(r.deepest==SIZE_MAX||(size_t)m.tokens>=e.checkpoints[r.deepest].ids.size())return false;
        return size_t(m.tokens)<r.first_pin;
    }
    // The entry with this identity: its index (SIZE_MAX: gone), or the entry itself (nullptr: gone; the pointer is
    // valid until the cache changes).
    size_t index_of(uint64_t serial) const {
        // Serial numbers are monotone because insertion is append-only
        // and removal preserves order (including borrowed images).
        auto at=std::lower_bound(records_.begin(),records_.end(),serial,
            [](const EntryRecord& r,uint64_t s){return r.serial<s;});
        return at!=records_.end()&&at->serial==serial?size_t(at-records_.begin()):SIZE_MAX;
    }
    const SavedConversation* find(uint64_t serial) const {
        const size_t i = index_of(serial);
        return i == SIZE_MAX ? nullptr : &entries_[i];
    }
    // While a borrowed entry (the donor) is being restored, parking the outgoing conversation must not evict or drop
    // it: guard() it.  When the outgoing image fits only without it, make_room refuses before evicting anything and
    // guard_blocked() says so: the caller then takes the entry as before, so the conversation that was active a
    // moment ago keeps its place.
    void guard(uint64_t serial) { guarded_ = serial; guard_blocked_ = false; }
    void unguard() { guarded_ = 0; }
    bool guard_blocked() const { return guard_blocked_; }
    size_t borrowed() const { return borrowed_; }
    void count_borrow() { ++borrowed_; }

    // Reserve before allocating a snapshot. held is an incoming image removed
    // with take() but still alive during the exchange; count it against RAM too.
    bool make_room(size_t incoming, size_t held = 0) {
        if (!enabled() || held > budget_ || incoming > budget_ - held) return false;
        // #5697: decide before anything goes. When everything already
        // fits, there is no need to walk all protected checkpoints.
        if (!protected_room_available(incoming, held)) return false;
        // the pool's idle bytes go first (never an image for them); the decisions below read the images only, so they are
        // the ones the cache makes with no pool
        trim_pool(held + incoming);
        // If even the unreclaimable idle/reserved pool alone cannot fit,
        // do not evict images in a futile attempt to satisfy admission.
        const size_t idle=pool_idle_bytes();
        if(idle>budget_-held-incoming || (idle && !protected_room_available(incoming,held+idle)))return false;
        const size_t usable=budget_-held-incoming-idle;
        if (bytes() > usable) reset_reuse();
        while (!entries_.empty() && (entries_.size() >= slots_ || bytes_ > usable)) {
            // the oldest entry that does not hold a pinned shared prefix leaves; with only pinned ones left the new
            // image does not fit (the caller skips parking it - the pinned prefix is what the queries come back to)
            if (!drop_oldest()) return false;
        }
        trim_pool(held + incoming);   // (an evicted image that lived in the pool left its bytes idle)
        // A refused OS discard, in-flight population or granule rounding
        // can leave real charged RAM. Never promise room based only on
        // logical image bytes when shrink could not reclaim the remainder.
        return resident_bytes()<=budget_-held-incoming;
    }

    // Evicts the oldest unpinned/unguarded entry and trims the heap; returns false if none can be evicted.
    bool evict_oldest() {
        if (!drop_oldest()) return false;
        release_free_heap();
        return true;
    }
    /// The bytes the next evict_oldest() frees (0: nothing can go) - for the RAM gate's progress check (evict_for_ram)
    size_t oldest_evictable_bytes() const {
        for (size_t i = 0; i < entries_.size(); ++i)
            if (!is_protected(i)) return records_[i].bytes;
        return 0;
    }
    /// #2253 (PR by alanthinker, from Arthur031221's #1394): what evict_oldest() could give back in all - every parked entry
    /// that may go (the same rule as oldest_evictable_bytes: no pinned shared prefix, not the guarded donor).  The RAM gate
    /// evicts nothing when even all of it would leave the park short.
    size_t evictable_bytes() const {
        size_t n = 0;
        for (size_t i = 0; i < entries_.size(); ++i)
            if (!is_protected(i)) n += records_[i].bytes;
        return n;
    }

    // #879: every parked conversation (pinned ones too) and the retained K/V go - after non-finite logits any of them
    // may carry the poison.  Returns how many were parked.
    size_t clear() {
        const size_t n = entries_.size();
#if defined(STRATA_MIXED_SPLIT)
        if (on_drop) for (const auto& e : entries_) on_drop(e);
#endif
        entries_.clear();
        records_.clear();
        first_tok_bloom_[0].fill(0);
        first_tok_bloom_[1].fill(0);
        bytes_ = 0;
        reset_reuse();
        guarded_=0;guard_blocked_=false;
        return n;
    }

    // The slot count, so a caller that evicts in a loop has a bound it did not invent.
    size_t slots() const { return slots_; }

    // Drops parked entries superseded by an outgoing conversation's chain or live prefix; returns count dropped.
    bool live_extended_by(const SavedConversation& e, const std::vector<int32_t>& ids,
                          const std::vector<ConversationImageKey>& images) const {
        return live_extended_by(e,ids,images,e.pinned());
    }
private:
    bool live_extended_by(const SavedConversation& e,const std::vector<int32_t>& ids,
                          const std::vector<ConversationImageKey>& images,bool pinned) const {
        const size_t n = e.live.ids.size();
        if (n == 0 || n > ids.size() || pinned || !detail::probe_points_match(e.live.ids, ids, n) || !detail::fast_token_prefix_equal(e.live.ids, ids, n)) return false;
        size_t within = 0;
        bool sorted = true, exact = true;
        int64_t last = -1;
        for (const auto& m : images) {
            sorted &= m.start > last;
            last = m.start;
            if (m.start >= (int64_t) n) continue;
            exact &= within < e.live.imgs.size() && e.live.imgs[within] == m;
            ++within;
        }
        if (within != e.live.imgs.size()) return false;
        if (exact) return true;
        if (sorted) {
            // Both snapshots are normally strictly ordered. If the older
            // one is too, any order-preserving mismatch is definitive.
            last = -1;
            bool older_sorted = true;
            for (const auto& k : e.live.imgs) { older_sorted &= k.start > last; last = k.start; }
            if (older_sorted) return false;
        }
        // Order-independent fallback for legacy unsorted arrays. Compare
        // multiplicities: {A,A} must never authorize dropping {A,B}.
        for (const auto& k : e.live.imgs) {
            if (k.start < 0 || uint64_t(k.start) >= n ||
                std::count(images.begin(),images.end(),k) != std::count(e.live.imgs.begin(),e.live.imgs.end(),k))
                return false;
        }
        return true;
    }
    enum class Replacement { unrelated, covered, richer };
    struct Coverage { Replacement kind; size_t depth; };
    Coverage replacement_of(size_t i,const std::vector<int32_t>& ids,
                            const std::vector<ConversationImageKey>& imgs,
                            const std::vector<ConversationCheckpoint>& incoming,bool cvec,bool inspect_chain=true) const {
        const auto& e=entries_[i]; const auto& record=records_[i];
        if (e.cvec!=cvec || (guarded_ && record.serial==guarded_)) return {Replacement::unrelated,0};
        const auto* d=deepest_checkpoint(i);
        const bool deepest=d && !d->ids.empty() && checkpoint_held(*d,ids,imgs,incoming);
        if (!deepest && !live_extended_by(e,ids,imgs,record.pinned)) return {Replacement::unrelated,0};
        if (record.pinned && !preserves_pinned_checkpoints(e,incoming)) return {Replacement::unrelated,0};
        if (inspect_chain) for(const auto& cp:e.checkpoints)
            if (&cp!=d || !deepest)
                if (!checkpoint_held(cp,ids,imgs,incoming)) return {Replacement::richer,0};
        return {Replacement::covered,deepest ? d->ids.size() : e.live.ids.size()};
    }
public:
    size_t drop_superseded(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& images,
                           const std::vector<ConversationCheckpoint>& checkpoints, bool cvec,
                           std::vector<size_t>* dropped_tokens = nullptr) {
        size_t dropped = 0;
        // Erasing leaves only false-positive Bloom bits. Rebuild once after
        // the sweep instead of hashing all remaining tokens for each victim.
        struct RebuildOnExit {
            ConversationCache& cache;
            const size_t& dropped;
            ~RebuildOnExit() { if (dropped != 0) cache.rebuild_first_token_filter(); }
        } rebuild{*this, dropped};
        for (size_t i = 0; i < entries_.size();) {
            const auto& e = entries_[i];
            if (replacement_of(i,ids,images,checkpoints,cvec,false).kind==Replacement::covered) {
                const size_t eb=records_[i].bytes;
                if (dropped_tokens) dropped_tokens->push_back(e.live.ids.size());
                erase(i, false);
                bytes_ -= eb;
                ++dropped;
                continue;
            }
            ++i;
        }
        superseded_ += dropped;
        return dropped;
    }
    // True when drop_superseded would drop a parked entry carrying a checkpoint absent from `checkpoints`.
    bool supersedes_richer(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& images,
                           const std::vector<ConversationCheckpoint>& checkpoints, bool cvec) const {
        for (size_t i=0; i<entries_.size(); ++i)
            if (replacement_of(i,ids,images,checkpoints,cvec).kind==Replacement::richer) return true;
        return false;
    }
    size_t superseded() const { return superseded_; }
    /// --conversation-cache-park-gain N: the longest parked entry this conversation's outgoing state supersedes, in
    /// tokens, 0 when it has none.  It is the entry drop_superseded() would remove, so the caller can tell whether a
    /// park now would only rewrite what a turn from now drops: the prefix such an entry holds is this conversation's
    /// prefix, and the conversation only appends, so the copy stays usable for the reuse it was made for.
    size_t parked_prefix_tokens(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& images,
                                const std::vector<ConversationCheckpoint>& checkpoints, bool cvec) const {
        size_t longest = 0;
        for (size_t i=0; i<entries_.size(); ++i)
            longest=std::max(longest,replacement_of(i,ids,images,checkpoints,cvec,false).depth);
        return longest;
    }

    bool put(SavedConversation&& image, size_t held = 0) {
        const size_t n = image.bytes();
        if (!enabled() || held > budget_ || n > budget_ - held) return false;   // make_room's refusal, first
        // Refuse before dropping superseded entries if protected entries alone prevent admission.
        if (!protected_room_available(n, held)) return false;
        // A nonzero, non-discardable pool balance must fit *beside*
        // pinned/guarded payloads. Neither component alone is sufficient.
        if (pool_idle_bytes()) {
            trim_pool(held+n);
            const size_t idle=pool_idle_bytes();
            if (idle>budget_-held-n || (idle && !protected_room_available(n,held+idle))) return false;
        }
        drop_superseded(image.live.ids, image.live.imgs, image.checkpoints, image.cvec);
        if (!make_room(n, held)) return false;
        const auto rec=EntryRecord::from(next_serial_,n,image);
        records_.push_back(rec);
        try { entries_.push_back(std::move(image)); }
        catch (...) { records_.pop_back(); throw; }
        index_entry_first_tokens(entries_.back());
        ++next_serial_;
        bytes_ += n;
        return true;
    }
#if defined(STRATA_MIXED_SPLIT)

    // MIXED SPLIT: told of each parked conversation this cache lets go (evicted, superseded or cleared), not of one
    // take() hands out to be restored.  The front stage drops its copy of it.  (A put this cache refuses never held
    // the conversation: its caller reports that one.)
    std::function<void(const SavedConversation&)> on_drop;
#endif

    // Exchange publication must finish every fallible step before removing old entries.
    bool put_exchanged(SavedConversation&& image, size_t held = 0) {
        const size_t n = image.bytes();
        if (!can_fit(n, held)) return false;
        static_assert(std::is_nothrow_move_constructible_v<SavedConversation> &&
                      std::is_nothrow_move_assignable_v<SavedConversation>);
        const auto rec=EntryRecord::from(next_serial_,n,image);
        records_.push_back(rec);
        try { entries_.push_back(std::move(image)); }
        catch (...) { records_.pop_back(); throw; }
        // Keep the payload outside the deque: erasing an old entry can move its
        // remaining elements. An entry without checkpoints cannot supersede itself.
        SavedConversation staged = std::move(entries_.back());
        entries_.back().checkpoints.clear();
        records_.back()=EntryRecord{rec.serial};
        try {
            trim_pool(held+n);
            if(resident_bytes()>budget_-held-n) {
                entries_.pop_back();records_.pop_back();image=std::move(staged);return false;
            }
        }
        catch (...) {
            entries_.pop_back(); records_.pop_back();
            image = std::move(staged);
            throw;
        }
        drop_superseded(staged.live.ids, staged.live.imgs, staged.checkpoints, staged.cvec);
        entries_.back() = std::move(staged);
        records_.back()=rec;
        index_entry_first_tokens(entries_.back());
        ++next_serial_;
        bytes_ += n;
        return true;
    }

private:
    static size_t image_frontier(const std::vector<ConversationImageKey>& a,
                                 const std::vector<ConversationImageKey>& b, size_t n) noexcept {
        if (a.empty() && b.empty()) return n;
        auto ordered=[](const auto& v) {
            int64_t previous=-1;
            for (const auto& key:v) {
                if (key.start<=previous) return false;
                previous=key.start;
            }
            return true;
        };
        if (!ordered(a) || !ordered(b)) return 0;
        size_t i=0;
        while (i<a.size() && i<b.size() && a[i]==b[i]) ++i;
        if (i<a.size()) n=std::min(n,size_t(a[i].start));
        if (i<b.size()) n=std::min(n,size_t(b[i].start));
        return n;
    }
    bool protected_room_available(size_t incoming, size_t held) {
        if (can_fit(incoming, held)) return true;
        // The public callers checked incoming + held against budget already.
        size_t kept = 0, kept_bytes = 0;
        bool has_guarded = false;
        for (size_t i = 0; i < entries_.size(); ++i) {
            const bool is_guarded = guarded_ != 0 && records_[i].serial == guarded_;
            has_guarded |= is_guarded;
            if (is_guarded || records_[i].pinned) {
                ++kept;
                const size_t n = records_[i].bytes;
                kept_bytes += std::min(n, SIZE_MAX - kept_bytes);
            }
        }
        if (kept >= slots_ || kept_bytes > budget_ - held - incoming) {
            if (has_guarded) guard_blocked_ = true;
            return false;
        }
        return true;
    }
    static bool preserves_pinned_checkpoints(const SavedConversation& e,
                                              const std::vector<ConversationCheckpoint>& outgoing) {
        for (const auto& c : e.checkpoints) {
            if (!c.pinned) continue;
            bool transferred = false;
            for (const auto& k : outgoing)
                if (k.pinned && ids_equal_fast(c.ids, k.ids) && c.imgs == k.imgs) {
                    transferred = true;
                    break;
                }
            if (!transferred) return false;
        }
        return true;
    }
    bool is_protected(size_t i) const {
        return records_[i].pinned || (guarded_ != 0 && records_[i].serial == guarded_);
    }
    const ConversationCheckpoint* deepest_checkpoint(size_t i) const {
        const size_t d=records_[i].deepest;
        return d==SIZE_MAX?nullptr:&entries_[i].checkpoints[d];
    }
    void reset_reuse() {reuse_={};reuse_bytes_=0;}
    static bool ids_equal_fast(const std::vector<int32_t>& a, const std::vector<int32_t>& b) noexcept {
        const size_t n = a.size();
        if (n != b.size()) return false;
        if (n == 0) return true;
        return detail::probe_points_match(a, b, n) && detail::fast_token_prefix_equal(a, b, n);
    }
    static bool checkpoint_held(const ConversationCheckpoint& c, const std::vector<int32_t>& ids,
                                const std::vector<ConversationImageKey>& images,
                                const std::vector<ConversationCheckpoint>& checkpoints) {
        if (c.ids.size() == ids.size() && c.imgs == images && ids_equal_fast(c.ids, ids)) return true;
        for (const auto& k : checkpoints)
            if (k.ids.size() == c.ids.size() && k.imgs == c.imgs && ids_equal_fast(k.ids, c.ids)) return true;
        return false;
    }
    // gives the pool's idle bytes back as far as images + idle + `incoming` would pass the budget (images alone never
    // need more than the loop in make_room leaves them)
    void trim_pool(size_t incoming_and_held) {
        if (pool_ == nullptr) return;
        const size_t cur = bytes();
        const size_t idle = pool_->idle_bytes();
        const size_t total = (idle > SIZE_MAX - cur) ? SIZE_MAX : (cur + idle);
        if (incoming_and_held > budget_ || total > budget_ - incoming_and_held) pool_->shrink(total - (budget_ - std::min(budget_, incoming_and_held)));
    }
    // evict_oldest() without handing the memory back (make_room's loop)
    bool drop_oldest() {
        // the oldest entry that holds no pinned shared prefix and is not the guarded (borrowed) donor
        for (size_t i = 0; i < entries_.size(); ++i) {
            if (is_protected(i)) continue;
            bytes_ -= records_[i].bytes;
#if defined(STRATA_MIXED_SPLIT)
            if (sink_ && !taking_ && on_drop) on_drop(entries_[i]);
#endif
            SavedConversation victim = sink_ ? std::move(entries_[i]) : SavedConversation{};
            const bool suppress_drop = sink_ != nullptr;
            if (suppress_drop) {
                entries_.erase(entries_.begin() + (std::ptrdiff_t) i);
                records_.erase(records_.begin() + (std::ptrdiff_t) i);
                rebuild_first_token_filter();
            } else {
                erase(i);
            }
            ++evictions_;
            if (sink_) sink_(std::move(victim));   // (its RAM is freed when the sink is done with it)
            return true;
        }
        return false;
    }
    void add_first_token_bit(int64_t tok, bool cvec) noexcept {
        const uint64_t h = detail::first_token_hash64(tok);
        auto& bits = first_tok_bloom_[cvec ? 1u : 0u];
        bits[(h >> 6) & 7u] |= (uint64_t{1} << (h & 63u));
        const uint64_t h2 = h >> 16;
        bits[(h2 >> 6) & 7u] |= (uint64_t{1} << (h2 & 63u));
    }
    bool may_have_first_token(int64_t tok, bool cvec) const noexcept {
        const uint64_t h = detail::first_token_hash64(tok);
        const auto& bits = first_tok_bloom_[cvec ? 1u : 0u];
        if ((bits[(h >> 6) & 7u] & (uint64_t{1} << (h & 63u))) == 0) return false;
        const uint64_t h2 = h >> 16;
        return (bits[(h2 >> 6) & 7u] & (uint64_t{1} << (h2 & 63u))) != 0;
    }
    void index_entry_first_tokens(const SavedConversation& e) noexcept {
        if (!e.live.ids.empty()) add_first_token_bit(static_cast<int64_t>(e.live.ids.front()), e.cvec);
        for (const auto& c : e.checkpoints) {
            if (!c.ids.empty() && (e.live.ids.empty() || c.ids.front()!=e.live.ids.front()))
                add_first_token_bit(static_cast<int64_t>(c.ids.front()), e.cvec);
        }
    }
    void rebuild_first_token_filter() noexcept {
        first_tok_bloom_[0].fill(0);
        first_tok_bloom_[1].fill(0);
        for (const auto& e : entries_) index_entry_first_tokens(e);
    }
    void erase(size_t index, bool rebuild = true) {
#if defined(STRATA_MIXED_SPLIT)
        if (!taking_ && on_drop) on_drop(entries_[index]);
#endif
        entries_.erase(entries_.begin() + (std::ptrdiff_t) index);
        records_.erase(records_.begin() + (std::ptrdiff_t) index);
        if (rebuild) rebuild_first_token_filter();
    }
    size_t budget_ = 0, slots_ = 0, bytes_ = 0, evictions_ = 0, superseded_ = 0, borrowed_ = 0;
    int64_t min_tokens_ = 0;   // --conversation-cache-min-tokens: 0 parks every conversation, whatever its size
    std::deque<SavedConversation> entries_; // least recently active first
    std::deque<EntryRecord> records_;          // entries_[i]'s identity, never reused
    std::array<std::array<uint64_t, 8>, 2> first_tok_bloom_{}; // O(1) zero-alloc first-token pre-filter per cvec
#if defined(STRATA_MIXED_SPLIT)
    bool taking_ = false;                   // inside take(): its erase is not a drop
#endif
    uint64_t next_serial_ = 1, guarded_ = 0;
    bool guard_blocked_ = false;
    ConversationKvReuse reuse_;
    size_t reuse_bytes_=0;
    SegmentPoolBudget* pool_ = nullptr;   // STRATA_PARK_SEGPOOL_MIB (not owned)
    std::function<void(SavedConversation&&)> sink_;   // P2: where an evicted conversation goes (set_evict_sink)
};

} // namespace strata::core

#endif  // STRATA_CORE_CONVERSATION_CACHE_HPP
