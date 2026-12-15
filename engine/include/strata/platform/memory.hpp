// include/strata/platform/memory.hpp - plan v0.3 P0.1/P1: keep a large host region resident.
//
// `cudaHostRegister` refuses the 31.6 GiB expert arena on Windows, and an unlocked arena is trimmed under memory
// pressure (the CPU pool then swung 2x between runs). With the n-gram table out of RAM there is headroom to lock
// it instead: raise the process's minimum working set by the region's size, then VirtualLock it (Windows needs
// only SeIncreaseWorkingSetPrivilege, which ordinary accounts hold). Linux: mlock.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace strata::platform {

struct LockResult {
    bool ok = false;
    uint64_t locked_bytes = 0;   ///< may be less than requested; the rest stays pageable
    std::string note;            ///< what was done or why it failed, for the startup print
};

/// Lock [p, p + bytes) into physical memory. Partial success is reported, not hidden.
LockResult lock_resident(void* p, uint64_t bytes);

/// Pin-by-need: lock several disjoint regions (the holes between the registered ranges of an arena).  The Windows
/// working-set minimum is raised ONCE for the total (lock_resident per region would add its margin every time);
/// stops at the first refusal and reports the bytes locked so far.  Undo each region with unlock_resident.
LockResult lock_resident_ranges(const std::vector<std::pair<void*, uint64_t>>& regions);

/// Undo lock_resident for the same region (best effort).
void unlock_resident(void* p, uint64_t bytes);

/// #243, Windows: the GPU's shared (non-local) memory budget and this process's use of it, from DXGI
/// (IDXGIAdapter3::QueryVideoMemoryInfo, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL) for the adapter whose LUID is the
/// 8 bytes at `luid` (cudaDeviceProp::luid).  Page-locked host memory the GPU maps is charged there.  False (and
/// `why` says so) when the query is not possible - always elsewhere than Windows.
bool gpu_shared_memory_budget(const void* luid, uint64_t& budget, uint64_t& usage, std::string& why);

/// The machine's physical RAM in bytes (0 when unknown).
uint64_t total_physical_memory();

/// #357/#577: whether the OS file cache could keep the `read_bytes` the expert files are read for, beside
/// `arena_bytes` of RAM held by the engine's own copy of the experts and `margin` for everything else, with `avail`
/// bytes of RAM available.  The file tier passes only the expert bytes it really reads from the files (the experts
/// outside its resident RAM copy) and the RAM that copy really holds - not every shard's bytes and the requested
/// budget, which on a 96 GB PC (#577) made the file tier read unbuffered when the cache could keep its reads.
/// #1194: the file tier's reads are a skewed set (the GPU cache and the RAM copy took the hottest experts; the same
/// few of the rest come back token after token), so the cache does not have to hold all `read_bytes` to serve most of
/// them.  With `hot_fraction` < 1 it is enough that the room holds that share of them, but never less than
/// `floor_bytes` (below it the cache holds nothing worth having) and never more than every read.  The defaults ask for
/// every byte, as the Windows rule does.  Measured on Linux (#1194, a Tesla P100 box under 20 to 32 GB cgroups): through
/// the cache beat the unbuffered reads at every room tried, down to 7% of the read bytes (decode +7% to +118%, a third to
/// a sixth of the drive traffic).
inline bool file_cache_keeps(uint64_t avail, uint64_t arena_bytes, uint64_t read_bytes,
                             uint64_t margin = 4ull << 30, double hot_fraction = 1.0, uint64_t floor_bytes = 0) {
    const uint64_t room = avail > arena_bytes + margin ? avail - arena_bytes - margin : 0;
    uint64_t need = (uint64_t) ((double) read_bytes * hot_fraction);
    if (need < floor_bytes) need = floor_bytes;
    if (need > read_bytes) need = read_bytes;
    return room >= need;
}

/// #3237: with the room rule saying the file cache could keep the experts that come back, but holding only
/// `held_fraction` (< 0.5) of the read set: whether the unbuffered reads win, from a start-up timing of the drive both
/// ways (`direct_bps`: O_DIRECT preads on the I/O threads, `cached_bps`: first touches of a mapping's pages).
/// On a PCIe 5 NVMe (8.2 GB/s direct against 4.9 through the cache, the cache holding 13%) the cached path read prompts at
/// half the speed and decoded 3-4x slower than unbuffered reads (#3237).  On a 1.7-2.5 GB/s NVMe (ext4, notes-021-iD) the
/// cache decoded 1.1-1.6x faster at 10-60% held while direct reads read prompts 1.1-1.4x faster, so a timing ratio alone
/// (2.0x there, 1.66x on the reporter's) cannot separate the two: a miss costs 1/bandwidth, and only on a fast drive is
/// a miss cheap enough that the cache's faults and read-ahead cost more than the hits save.  Hence an absolute floor: the
/// direct path must run at 4 GB/s or more.  Then a cache that holds under 30% needs the direct path 1.3x faster; up to
/// half, 1.5x.
inline bool file_tier_prefers_direct(double held_fraction, double direct_bps, double cached_bps) {
    if (!(direct_bps > 0.0) || !(cached_bps > 0.0)) return false;
    if (held_fraction >= 0.5 || direct_bps < 4.0e9) return false;
    const double ratio = direct_bps / cached_bps;
    return held_fraction < 0.3 ? ratio >= 1.3 : ratio >= 1.5;
}

/// Whether `advise_willneed` asks the OS for anything: not on Windows, nor with STRATA_READ_AHEAD=0.
bool read_ahead_enabled();
/// Asks the OS to start reading [p, p + bytes) of a file mapping, without waiting.  Linux reads at most one
/// readahead window per request, so the range is asked for in 128 KiB steps.
void advise_willneed(const void* p, uint64_t bytes);
/// The same for [offset, offset + bytes) of an open file.
void advise_willneed(int fd, uint64_t offset, uint64_t bytes);

namespace willneed_detail {

inline double parse_psi_some_avg10(const char* text) {
    if (text == nullptr) return 0.0;
    const char* line = std::strstr(text, "some ");
    if (line == nullptr) return 0.0;
    const char* p = std::strstr(line, "avg10=");
    if (p == nullptr) return 0.0;
    char* end = nullptr;
    const double v = std::strtod(p + 6, &end);
    return (end != p + 6 && v >= 0.0) ? v : 0.0;
}

inline uint64_t scale_budget_for_psi(uint64_t base_bytes, double some_avg10) {
    if (base_bytes == 0) return 0;
    if (some_avg10 >= 50.0) return 0;
    if (some_avg10 >= 25.0) return std::max<uint64_t>(base_bytes / 4u, std::min<uint64_t>(base_bytes, 8ull << 20));
    if (some_avg10 >= 10.0) return std::max<uint64_t>(base_bytes / 2u, std::min<uint64_t>(base_bytes, 16ull << 20));
    return base_bytes;
}

struct BudgetState {
    static constexpr uint64_t kDefaultBudgetBytes = 128ull << 20;   // 128 MiB unified startup WILLNEED window
    std::atomic<uint64_t> unconsumed{0};
    std::atomic<int64_t> last_psi_ms{0};
    std::atomic<uint64_t> cached_effective{kDefaultBudgetBytes};
    uint64_t base_bytes = kDefaultBudgetBytes;

    BudgetState() {
        if (const char* e = std::getenv("STRATA_WILLNEED_BUDGET_MIB"); e != nullptr && *e != '\0') {
            char* end = nullptr;
            const unsigned long long mib = std::strtoull(e, &end, 10);
            if (end != e) base_bytes = static_cast<uint64_t>(mib) << 20;
        }
        cached_effective.store(base_bytes, std::memory_order_relaxed);
    }

    uint64_t effective_budget() {
        if (base_bytes == 0) return 0;
#if defined(__linux__)
        const int64_t now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
        int64_t prev = last_psi_ms.load(std::memory_order_relaxed);
        if (now_ms - prev >= 250 && last_psi_ms.compare_exchange_strong(prev, now_ms, std::memory_order_relaxed)) {
            double avg10 = 0.0;
            if (std::FILE* f = std::fopen("/proc/pressure/memory", "r")) {
                char buf[512] = {};
                const size_t n = std::fread(buf, 1, sizeof(buf) - 1, f);
                std::fclose(f);
                buf[n] = '\0';
                avg10 = parse_psi_some_avg10(buf);
            }
            const uint64_t scaled = scale_budget_for_psi(base_bytes, avg10);
            cached_effective.store(scaled, std::memory_order_relaxed);
            return scaled;
        }
        return cached_effective.load(std::memory_order_relaxed);
#else
        return base_bytes;
#endif
    }
};

inline BudgetState& state() {
    static BudgetState s;
    return s;
}

}  // namespace willneed_detail

/// R05: Effective unified startup WILLNEED moving-window budget (shrinks only optional read-ahead under PSI pressure).
inline uint64_t willneed_budget_bytes() {
    return willneed_detail::state().effective_budget();
}
inline uint64_t willneed_unconsumed_bytes() {
    return willneed_detail::state().unconsumed.load(std::memory_order_relaxed);
}
inline uint64_t willneed_budget_remaining() {
    const uint64_t cap = willneed_budget_bytes();
    const uint64_t used = willneed_unconsumed_bytes();
    return cap > used ? cap - used : 0;
}
/// Reserve up to `want_bytes` of unconsumed WILLNEED budget; returns granted bytes (0 when window is full).
inline uint64_t willneed_reserve(uint64_t want_bytes) {
    if (want_bytes == 0) return 0;
    auto& st = willneed_detail::state();
    const uint64_t cap = st.effective_budget();
    if (cap == 0) return 0;
    uint64_t cur = st.unconsumed.load(std::memory_order_relaxed);
    for (;;) {
        if (cur >= cap) return 0;
        const uint64_t grant = std::min<uint64_t>(want_bytes, cap - cur);
        if (st.unconsumed.compare_exchange_weak(cur, cur + grant, std::memory_order_acq_rel, std::memory_order_relaxed)) {
            return grant;
        }
    }
}
/// Release `bytes` back into the moving window once those pages have been consumed (uploaded/copied).
inline void willneed_consume(uint64_t bytes) {
    if (bytes == 0) return;
    auto& st = willneed_detail::state();
    uint64_t cur = st.unconsumed.load(std::memory_order_relaxed);
    for (;;) {
        const uint64_t next = cur > bytes ? cur - bytes : 0;
        if (st.unconsumed.compare_exchange_weak(cur, next, std::memory_order_acq_rel, std::memory_order_relaxed)) {
            return;
        }
    }
}
/// Budget-bounded WILLNEED advice for a mapped range; returns the number of bytes actually advised.
inline uint64_t advise_willneed_budgeted(const void* p, uint64_t bytes) {
    if (p == nullptr || bytes == 0 || !read_ahead_enabled()) return 0;
    const uint64_t grant = willneed_reserve(bytes);
    if (grant > 0) advise_willneed(p, grant);
    return grant;
}
/// Budget-bounded WILLNEED advice for a file descriptor range; returns the number of bytes actually advised.
inline uint64_t advise_willneed_budgeted(int fd, uint64_t offset, uint64_t bytes) {
    if (fd < 0 || bytes == 0 || !read_ahead_enabled()) return 0;
    const uint64_t grant = willneed_reserve(bytes);
    if (grant > 0) advise_willneed(fd, offset, grant);
    return grant;
}
/// RAII helper for one-shot WILLNEED advice (guarantees budget return on early exit/error).
class WillneedScope {
public:
    WillneedScope() = default;
    WillneedScope(const WillneedScope&) = delete;
    WillneedScope& operator=(const WillneedScope&) = delete;
    ~WillneedScope() { consume(); }
    uint64_t advise(const void* p, uint64_t bytes) {
        consume();
        advised_ = advise_willneed_budgeted(p, bytes);
        return advised_;
    }
    uint64_t advise(int fd, uint64_t offset, uint64_t bytes) {
        consume();
        advised_ = advise_willneed_budgeted(fd, offset, bytes);
        return advised_;
    }
    void consume() {
        if (advised_ > 0) {
            willneed_consume(advised_);
            advised_ = 0;
        }
    }
private:
    uint64_t advised_ = 0;
};

/// What the OS says this process read from storage: `read_bytes` (/proc/self/io: bytes fetched from the block layer on
/// its behalf, page faults on a mapping included, page-cache hits not) and `major_faults` (/proc/self/stat).  Linux
/// only; `valid` is false elsewhere.  Take one at the start of a request and one at its end.
struct ProcIo {
    bool valid = false;
    uint64_t read_bytes = 0, major_faults = 0;
};
ProcIo proc_io_sample();

}  // namespace strata::platform
