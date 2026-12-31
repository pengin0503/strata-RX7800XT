#pragma once
// CUDA & ROCm 6+ HIP virtual memory (the elastic K/V & expert pool): an address range reserved once, whose physical memory
// is mapped and unmapped in chunks of the device's granularity (2 MiB).  The K/V pools grow with the context by taking chunks
// the expert cache gives up, and neither moves: every captured graph and stored pointer stays valid.  The driver calls are
// reached through the runtime's entry-point query on CUDA (and hipMemMap on ROCm 6+ HIP), so nothing links libcuda directly.

#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>
#include <new>
#include <stdexcept>
#include <algorithm>
#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace strata::core {

/// A physical chunk: the driver's allocation handle (CUmemGenericAllocationHandle); 0 = none.
using VmmChunk = unsigned long long;

namespace vmm_detail {

inline constexpr uint64_t kHugePageMinGranularityBytes = 2ull << 20;

/// Overflow-safe ceiling multiple of `reported_gran` that is at least `min_gran`.
/// Returns 0 if `reported_gran == 0` or the aligned value would overflow uint64_t.
inline constexpr uint64_t align_granularity_min(uint64_t reported_gran, uint64_t min_gran) noexcept {
    if (reported_gran == 0) return 0;
    if (reported_gran >= min_gran) return reported_gran;
    const uint64_t q = min_gran / reported_gran;
    const uint64_t r = min_gran % reported_gran;
    const uint64_t mult = q + (r != 0 ? 1ull : 0ull);
    if (mult > (std::numeric_limits<uint64_t>::max)() / reported_gran) return 0;
    return mult * reported_gran;
}

/// Overflow-safe ceiling chunk count for `bytes` at chunk size `gran`.
/// Returns 0 on zero input or if the chunk count or total byte size would overflow size_t / int64_t.
inline constexpr uint64_t chunk_count_for_bytes(uint64_t bytes, uint64_t gran) noexcept {
    if (bytes == 0 || gran == 0) return 0;
    const uint64_t n = bytes / gran + (bytes % gran != 0 ? 1ull : 0ull);
    if (n == 0 || n > (std::numeric_limits<std::size_t>::max)() / gran ||
        n > static_cast<uint64_t>((std::numeric_limits<int64_t>::max)())) {
        return 0;
    }
    return n;
}

/// Overflow-safe aligned reservation size in bytes (0 on invalid input or overflow).
inline constexpr uint64_t aligned_reserve_bytes(uint64_t bytes, uint64_t gran) noexcept {
    const uint64_t n = chunk_count_for_bytes(bytes, gran);
    return n * gran;
}

/// First and last chunk indices, or false for an overflow/outside span.
inline bool byte_chunk_span(size_t count,uint64_t gran,uint64_t begin,uint64_t size,
                            uint64_t& first,uint64_t& last) noexcept {
    if(!gran || !size || size-1>UINT64_MAX-begin)return false;
    first=begin/gran;last=(begin+size-1)/gran;
    return last<count;
}

inline unsigned trailing_zero64(uint64_t v) noexcept {
    if(!v)return 64;
#if defined(__GNUC__) || defined(__clang__)
    return static_cast<unsigned>(__builtin_ctzll(v));
#elif defined(_MSC_VER) && defined(_WIN64)
    unsigned long n=0;_BitScanForward64(&n,v);return (unsigned)n;
#else
    unsigned n=0;while((v&1u)==0){++n;v>>=1;}return n;
#endif
}

/// True only for a nonempty byte span whose first, last and intervening chunks exist.
inline bool covers_bytes(const std::vector<VmmChunk>& handles, uint64_t gran,
                         uint64_t begin, uint64_t size) noexcept {
    uint64_t first=0,last=0;
    if(!byte_chunk_span(handles.size(),gran,begin,size,first,last))return false;
    for (uint64_t i = first; i <= last; ++i)
        if (!handles[static_cast<std::size_t>(i)]) return false;
    return true;
}

struct ChunkRange {
    int64_t lo = 0;
    int64_t hi = 0;
    constexpr bool empty() const noexcept { return lo >= hi; }
    constexpr int64_t count() const noexcept { return lo < hi ? (hi - lo) : 0; }
};

/// Clamps [lo, hi) safely into [0, total_chunks].
inline constexpr ChunkRange clamp_chunk_range(int64_t lo, int64_t hi, int64_t total_chunks) noexcept {
    if (total_chunks <= 0) return {0, 0};
    if (lo < 0) lo = 0;
    if (hi > total_chunks) hi = total_chunks;
    if (lo >= hi) return {lo, lo};
    return {lo, hi};
}

/// Invokes `fn(run_lo, run_hi)` for each maximal contiguous run of mapped (`!= 0`) chunks in [lo, hi).
template <class Fn>
inline void for_each_mapped_run(const VmmChunk* chunks, int64_t lo, int64_t hi, Fn&& fn) {
    if (chunks == nullptr || lo >= hi) return;
    int64_t run = -1;
    for (int64_t i = lo; i < hi; ++i) {
        if (chunks[i] != 0) {
            if (run < 0) run = i;
        } else if (run >= 0) {
            fn(run, i);
            run = -1;
        }
    }
    if (run >= 0) fn(run, hi);
}

/// Compact 1-bit-per-chunk bitset tracking which chunks already have RW access enabled on a device.
/// Uses 64-bit word masks for O(N/64) range checks/updates with zero shift-by-64 UB.
class AccessBitset {
public:
    void reset(int64_t num_bits) {
        if (num_bits <= 0) {
            words_.clear();
            bits_ = 0;
            return;
        }
        const std::size_t nwords = static_cast<std::size_t>((static_cast<uint64_t>(num_bits) + 63ull) >> 6);
        words_.assign(nwords, 0ull);
        bits_ = num_bits;
    }

    void clear() noexcept {
        words_.clear();
        bits_ = 0;
    }

    int64_t size() const noexcept { return bits_; }

    bool test(int64_t i) const noexcept {
        if (i < 0 || i >= bits_) return false;
        return (words_[static_cast<std::size_t>(i >> 6)] & (uint64_t{1} << static_cast<unsigned>(i & 63))) != 0ull;
    }

    void set_bit(int64_t i) noexcept {
        if (i < 0 || i >= bits_) return;
        words_[static_cast<std::size_t>(i >> 6)] |= (uint64_t{1} << static_cast<unsigned>(i & 63));
    }

    void clear_bit(int64_t i) noexcept {
        if (i < 0 || i >= bits_) return;
        words_[static_cast<std::size_t>(i >> 6)] &= ~(uint64_t{1} << static_cast<unsigned>(i & 63));
    }

    void set_range(int64_t lo, int64_t hi) noexcept {
        const ChunkRange r = clamp_chunk_range(lo, hi, bits_);
        if (r.empty()) return;
        const int64_t first_word = r.lo >> 6;
        const int64_t last_word = (r.hi - 1) >> 6;
        const unsigned first_bit = static_cast<unsigned>(r.lo & 63);
        const unsigned last_bit = static_cast<unsigned>((r.hi - 1) & 63);
        const uint64_t first_mask = (~uint64_t{0}) << first_bit;
        const uint64_t last_mask = (~uint64_t{0}) >> (63u - last_bit);
        if (first_word == last_word) {
            words_[static_cast<std::size_t>(first_word)] |= (first_mask & last_mask);
            return;
        }
        words_[static_cast<std::size_t>(first_word)] |= first_mask;
        for (int64_t w = first_word + 1; w < last_word; ++w) {
            words_[static_cast<std::size_t>(w)] = ~uint64_t{0};
        }
        words_[static_cast<std::size_t>(last_word)] |= last_mask;
    }

    void clear_range(int64_t lo, int64_t hi) noexcept {
        const ChunkRange r = clamp_chunk_range(lo, hi, bits_);
        if (r.empty()) return;
        const int64_t first_word = r.lo >> 6;
        const int64_t last_word = (r.hi - 1) >> 6;
        const unsigned first_bit = static_cast<unsigned>(r.lo & 63);
        const unsigned last_bit = static_cast<unsigned>((r.hi - 1) & 63);
        const uint64_t first_mask = (~uint64_t{0}) << first_bit;
        const uint64_t last_mask = (~uint64_t{0}) >> (63u - last_bit);
        if (first_word == last_word) {
            words_[static_cast<std::size_t>(first_word)] &= ~(first_mask & last_mask);
            return;
        }
        words_[static_cast<std::size_t>(first_word)] &= ~first_mask;
        for (int64_t w = first_word + 1; w < last_word; ++w) {
            words_[static_cast<std::size_t>(w)] = 0ull;
        }
        words_[static_cast<std::size_t>(last_word)] &= ~last_mask;
    }

    bool all_set(int64_t lo, int64_t hi) const noexcept {
        const ChunkRange r = clamp_chunk_range(lo, hi, bits_);
        if (r.empty()) return true;
        const int64_t first_word = r.lo >> 6;
        const int64_t last_word = (r.hi - 1) >> 6;
        const unsigned first_bit = static_cast<unsigned>(r.lo & 63);
        const unsigned last_bit = static_cast<unsigned>((r.hi - 1) & 63);
        const uint64_t first_mask = (~uint64_t{0}) << first_bit;
        const uint64_t last_mask = (~uint64_t{0}) >> (63u - last_bit);
        if (first_word == last_word) {
            const uint64_t mask = first_mask & last_mask;
            return (words_[static_cast<std::size_t>(first_word)] & mask) == mask;
        }
        if ((words_[static_cast<std::size_t>(first_word)] & first_mask) != first_mask) return false;
        for (int64_t w = first_word + 1; w < last_word; ++w) {
            if (words_[static_cast<std::size_t>(w)] != ~uint64_t{0}) return false;
        }
        return (words_[static_cast<std::size_t>(last_word)] & last_mask) == last_mask;
    }

    /// Invokes `fn(run_lo, run_hi)` for each maximal contiguous sub-run of unset (0) bits in [lo, hi).
    /// Stops early and returns false if `fn` returns false; otherwise returns true.
    template <class Fn>
    bool for_each_unset_run(int64_t lo, int64_t hi, Fn&& fn) const {
        const ChunkRange r = clamp_chunk_range(lo, hi, bits_);
        if (r.empty()) return true;
        int64_t run=-1,i=r.lo;
        while(i<r.hi){
            const unsigned bit=static_cast<unsigned>(i&63);
            const uint64_t tail=words_[static_cast<size_t>(i>>6)]>>bit;
            const unsigned width=static_cast<unsigned>((std::min)(int64_t(64-bit),r.hi-i));
            const bool set=(tail&1u)!=0;
            // Jump directly to next bit transition (including a partial
            // word). Uniform words and sparse holes no longer scan bits.
            const unsigned length=(std::min)(width,trailing_zero64(set?~tail:tail));
            if(set){
                if(run>=0){if(!fn(run,i))return false;run=-1;}
            }else if(run<0)run=i;
            i+=length;
        }
        return run<0 || fn(run,r.hi);
    }

private:
    std::vector<uint64_t> words_;
    int64_t bits_ = 0;
};

}  // namespace vmm_detail

/// The current device supports it and the entry points resolved.
bool vmm_available();
/// The chunk size (0 when not available).
uint64_t vmm_granularity();
/// A new physical chunk on the current device (0: out of memory), and its release.
VmmChunk vmm_chunk_new();
void vmm_chunk_free(VmmChunk h);

class VmmRange {
public:
    VmmRange() = default;
    ~VmmRange() { release(); }
    VmmRange(const VmmRange&) = delete;
    VmmRange& operator=(const VmmRange&) = delete;

    /// Reserves `bytes` (rounded up to whole chunks) of addresses, nothing mapped.
    bool reserve(uint64_t bytes);
    /// Unmaps and frees every chunk, then the addresses.
    void release();
    uint8_t* base() const { return (uint8_t*) (std::uintptr_t) base_; }
    int64_t chunks() const { return (int64_t) h_.size(); }
    bool mapped(int64_t i) const { return i >= 0 && i < chunks() && h_[(std::size_t) i] != 0; }
    /// A borrowed chunk keeps its virtual address but has no physical backing.
    /// Use the granularity of this reservation, not the thread's current device.
    bool covers_bytes(uint64_t begin, uint64_t size) const noexcept {
        uint64_t first=0,last=0;
        if(!vmm_detail::byte_chunk_span(h_.size(),gran_,begin,size,first,last))return false;
        if(mapped_count_==chunks())return true;
        // An RW receipt proves physical backing, but its absence does not
        // prove a hole (another device may own the access). Verify those
        // exceptional ranges against handles.
        if(access_bits_.size()==chunks() && access_bits_.all_set((int64_t)first,(int64_t)last+1))return true;
        for(uint64_t i=first;i<=last;++i)if(!h_[(size_t)i])return false;
        return true;
    }
    int64_t mapped_count() const { return mapped_count_; }
    uint64_t mapped_bytes() const { return (uint64_t) mapped_count_ * gran_; }
    /// Maps chunks [lo, hi) that are not mapped yet, each to `take()` or, when that returns 0, to a new chunk.
    /// Readable and writable when it returns; false: out of memory (what was mapped stays mapped).
    template <class Take> bool map_range(int64_t lo, int64_t hi, Take take);
    /// Unmaps chunk i and hands back its physical chunk (0 when it was not mapped).
    VmmChunk unmap(int64_t i);
    /// Unmaps all mapped chunks in [lo, hi) using coalesced contiguous unmap calls when possible,
    /// invoking `give(VmmChunk)` for each unmapped physical chunk. Returns the number of chunks unmapped.
    template <class Give> int64_t unmap_range(int64_t lo, int64_t hi, Give give);

private:
    bool map_one(int64_t i, VmmChunk h);
    bool set_access(int64_t lo, int64_t hi);
    /// Readable and writable [lo, hi) (all newly mapped); when that fails they are unmapped and freed again, so no
    /// chunk counts as mapped without access.
    bool commit_run(int64_t lo, int64_t hi);
    /// Unmaps a contiguous VA run [lo, hi) in a single driver call (does not release physical handles).
    bool unmap_contiguous_va(int64_t lo, int64_t hi);
    /// Coalesced rollback helper: unmaps and frees every mapped chunk in [lo, hi).
    void unmap_and_free_run(int64_t lo, int64_t hi);
    unsigned long long base_ = 0;
    uint64_t gran_ = 0;
    int64_t mapped_count_ = 0;
    int access_dev_ = -1;
    std::vector<VmmChunk> h_;   // per chunk: its physical chunk, 0 = unmapped
    vmm_detail::AccessBitset access_bits_;
};

template <class Take> bool VmmRange::map_range(int64_t lo, int64_t hi, Take take) {
    const int64_t n = chunks();
    const vmm_detail::ChunkRange r = vmm_detail::clamp_chunk_range(lo, hi, n);
    if (r.empty() || mapped_count_ >= n) return true;
    if(access_bits_.size()==n && access_bits_.all_set(r.lo,r.hi))return true;
    auto map_unknown=[&](int64_t begin,int64_t end) {
        int64_t run=-1;
        for(int64_t i=begin;i<end;++i){
            if(h_[static_cast<size_t>(i)]){
                if(run>=0 && !commit_run(run,i))return false;
                run=-1;continue;
            }
            VmmChunk h=take();
            if(!h)h=vmm_chunk_new();
            if(!h || !map_one(i,h)){
                if(h)vmm_chunk_free(h);
                if(run>=0)(void)commit_run(run,i);
                return false;
            }
            if(run<0)run=i;
        }
        return run<0 || commit_run(run,end);
    };
    if(access_bits_.size()==n)
        return access_bits_.for_each_unset_run(r.lo,r.hi,map_unknown);
    return map_unknown(r.lo,r.hi);
}

template <class Give> int64_t VmmRange::unmap_range(int64_t lo, int64_t hi, Give give) {
    const vmm_detail::ChunkRange r = vmm_detail::clamp_chunk_range(lo, hi, chunks());
    if (r.empty() || base_ == 0 || mapped_count_ == 0) return 0;
    int64_t count = 0;
    vmm_detail::for_each_mapped_run(h_.data(), r.lo, r.hi, [&](int64_t run_lo, int64_t run_hi) {
        const int64_t run_len = run_hi - run_lo;
        std::vector<VmmChunk> released;
        bool batch=run_len>1;
        // No allocation after the driver has already removed the mapping.
        // Memory pressure falls back to the per-chunk safe path.
        if(batch)try {released.reserve(static_cast<size_t>(run_len));}
        catch(const std::bad_alloc&){batch=false;}
        catch(const std::length_error&){batch=false;}
        if (batch && unmap_contiguous_va(run_lo, run_hi)) {
            for (int64_t i = run_lo; i < run_hi; ++i) {
                released.push_back(h_[static_cast<std::size_t>(i)]);
                h_[static_cast<std::size_t>(i)] = 0;
            }
            access_bits_.clear_range(run_lo, run_hi);
            mapped_count_ = mapped_count_ >= run_len ? (mapped_count_ - run_len) : 0;
            count += run_len;
            for (VmmChunk h : released) {
                give(h);
            }
            return;
        }
        for (int64_t i = run_lo; i < run_hi; ++i) {
            const VmmChunk h = unmap(i);
            if (h != 0) {
                give(h);
                ++count;
            }
        }
    });
    return count;
}

}  // namespace strata::core
