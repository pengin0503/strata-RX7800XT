#pragma once

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <list>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "strata/core/conversation_memory.hpp"

namespace strata::core {

/// The 0.2.7 residency policy for the PLE (n-gram) table: keep the whole table in RAM, or leave it on direct reads?
///
/// The table is not the only thing that wants RAM.  The engine copies every routed expert into a pinned host arena at
/// start (about 51 GiB for IQ3_S), after the table has been opened, and an unbuffered read into that arena needs the
/// pages locked.  A locked table takes its share of the lockable memory first, so on a 64 GB PC (Windows, RTX 5070,
/// 2026-10-26) the policy that only looked at "table + 8 GiB available" admitted the table and the expert load then
/// failed with ERROR_WORKING_SET_QUOTA (1453).  The table is therefore admitted only when RAM holds the table AND the
/// arena the engine will still fill AND the headroom, all measured against what is available BEFORE either is
/// allocated.  Unknown memory telemetry, an unknown table size or an unknown arena size admit nothing (the direct
/// reads of 0.2.6 stay).
///
/// `experts_ram_bytes`: the native expert layout's total (every layer's blob x experts), 0 when it is not known.
inline bool ple_resident_admit(std::optional<uint64_t> available, uint64_t table_bytes, uint64_t experts_ram_bytes,
                               uint64_t headroom_bytes) {
    if (!available || table_bytes == 0 || experts_ram_bytes == 0) return false;
    if (table_bytes > UINT64_MAX - experts_ram_bytes) return false;
    return conversation_memory_admit(available, table_bytes + experts_ram_bytes, headroom_bytes);
}

/// May the residency policy run at all?  STRATA_PLE_AUTO_RAM when it is set (0 off, anything else on: an explicit value wins), otherwise on
/// except under STRATA_DEFAULTS=026 (`v026`: v0.2.6 had no such policy, the direct reads stayed).
inline long ple_parse_env_long(const char* env_value, long fallback = 0L) noexcept {
    if (env_value == nullptr || env_value[0] == '\0') return fallback;
    errno = 0;
    char* end = nullptr;
    const long v = std::strtol(env_value, &end, 10);
    if (end == env_value || errno == ERANGE) return fallback;
    return v;
}

inline bool ple_auto_ram_allowed(const char* env_value, bool v026) {
    if (env_value != nullptr) return ple_parse_env_long(env_value, 0L) != 0L;
    return !v026;
}

/// #4518: the table was locked at start on the policy's word (table + arena + headroom fit), but what the rest of the engine takes after
/// that (the KV pools, the pinned staging, the GPUs' host buffers) is not known then.  On a 128 GB two-GPU Windows PC it left less than the
/// 5 GiB the automatic conversation cache needs, and the cache turned itself off.  The cache is worth more than the lock (parking a 100 K
/// conversation is 1.1 s against 30 s to read it again, the lock was measured at 2-3% of prompt speed), so once the cache is to be sized:
/// does giving the lock back make the automatic cache bigger?  `available` is the RAM the cache sees now (the table locked), the table's
/// pages count as available again once unlocked (clean file pages).  Unknown telemetry: no.
inline bool ple_lock_blocks_cache(std::optional<uint64_t> available, uint64_t table_bytes, int64_t min_free_mib) {
    if (!available || table_bytes == 0 || *available > UINT64_MAX - table_bytes) return false;
    return auto_conversation_cache_mib(*available + table_bytes, min_free_mib) > auto_conversation_cache_mib(available, min_free_mib);
}

/// #4846 (owner 11-01): what the expert arena does when the RAM is short.  The arena is loaded into anonymous memory; with less RAM
/// available than it needs (after the wait for an engine still exiting, and after the engine gave back the locks it took by itself) the
/// load pushes the host into reclaim, and a 60 GiB host was seen to stall until it was power-cycled (#4051, #4846).  The engine still
/// starts, never refuses: it reads the experts from the file like --mmap-experts for this run and says so.
///   Load      the RAM is there (or the arena is not priced: `need` 0)
///   FallBack  short, and the fallback is allowed: use the --mmap-experts expert source, register nothing
///   Warn      short, fallback not allowed (the user fixed the choice by hand): load as asked, with the warning
///   Refuse    a hard memory limit (a cgroup / container) below the arena, fallback not allowed: certain to be killed while loading
enum class ArenaRamVerdict { Load, FallBack, Warn, Refuse };

inline ArenaRamVerdict arena_ram_verdict(uint64_t need, uint64_t available, uint64_t hard_limit, bool fallback_allowed) {
    if (need == 0) return ArenaRamVerdict::Load;
    if (hard_limit < need) return fallback_allowed ? ArenaRamVerdict::FallBack : ArenaRamVerdict::Refuse;
    if (available < need) return fallback_allowed ? ArenaRamVerdict::FallBack : ArenaRamVerdict::Warn;
    return ArenaRamVerdict::Load;
}

/// May the engine swap the arena for the --mmap-experts source on its own?  Not when the user fixed the RAM by hand: `--ple-io ram`
/// asked for the PLE table locked (`ple_ram_by_hand`: the user's word, not the residency policy's), or a shared arena file
/// (--shared-expert-arena) was named.  STRATA_ARENA_RAM_FALLBACK=0 turns it off (testers: the old behaviour, to compare).
inline bool arena_ram_fallback_allowed(const char* env_value, bool ple_ram_by_hand, bool shared_arena) {
    if (ple_ram_by_hand || shared_arena) return false;
    if (env_value != nullptr && env_value[0] != '\0') return ple_parse_env_long(env_value, 0L) != 0L;
    return true;
}

/// #5327: may a short arena still load, as 0.1.55 did?  The false alarm `available < need` raises on a host that can
/// load is a reserved hugetlb pool: MemAvailable does not count free huge pages at all, and a launcher may reserve the
/// pool for exactly this arena, so the reserve itself takes MemAvailable below the need while every page the arena
/// maps sits free in the pool (the 0.1.54/0.1.55 "expert arena read through the file cache", decode at full speed for
/// hours).  The arena's mapping is MAP_HUGETLB or nothing (pinned.cu), so the free pool is credited only when it holds
/// the WHOLE arena; a smaller pool serves none of it.  Free pages plus the droppable file pages
/// (`meminfo_free_and_droppable`) are credited too, but that is within a small margin of what MemAvailable already
/// counts (it keeps back the zone low watermark and reserves; this does not), so it only bridges a small shortfall.
/// The shortfall that must NOT load is the one backed by memory the kernel cannot take without swapping another
/// program's anonymous RAM - #4051's host (an engine that was still exiting) wedged in reclaim until it was
/// power-cycled, which is what the #4846 refusal is for.  Subtraction form, so no overflow.
inline bool arena_shortfall_served_by_file_cache(uint64_t need, uint64_t free_bytes, uint64_t droppable_file_bytes,
                                                 uint64_t huge_free_bytes = 0) {
    if (need == 0) return false;
    if (huge_free_bytes >= need) return true;
    if (free_bytes >= need) return true;
    return droppable_file_bytes >= need - free_bytes;
}

/// #5327: MemFree and the file pages the kernel can drop for the arena without touching swap or any program's anonymous
/// memory, from a /proc/meminfo text: MemFree, and Cached + Buffers + SReclaimable - Shmem - Dirty - Mlocked, floored at 0
/// (Shmem is swap-backed and counted inside Cached; Dirty needs a writeback before its pages are reusable; Mlocked pages
/// are file pages too - the PLE table's mlock is a mapping of the model file, the same for a program that is still
/// exiting - but the kernel cannot drop them: MemAvailable leaves them out, so this must as well).
/// `huge_free_bytes` (optional) gets (HugePages_Free - HugePages_Rsvd) x Hugepagesize, the pool the arena's MAP_HUGETLB try
/// takes (pages another mapping has reserved are spoken for), and only where Hugepagesize is the 2 MiB the arena asks for.
/// False when MemFree or Cached is absent (no credit: the refusal stands).
inline bool meminfo_free_and_droppable(const std::string& meminfo_text, uint64_t& free_bytes, uint64_t& droppable_file_bytes,
                                       uint64_t* huge_free_bytes = nullptr) {
    free_bytes = droppable_file_bytes = 0;
    if (huge_free_bytes) *huge_free_bytes = 0;
    bool have_free = false, have_cached = false;
    uint64_t cached = 0, buffers = 0, sreclaimable = 0, shmem = 0, dirty = 0, mlocked = 0, huge_pages = 0, huge_rsvd = 0, huge_size = 0;
    std::istringstream in(meminfo_text);
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream fields(line);
        std::string key, unit;
        uint64_t value = 0;
        if (!(fields >> key >> value)) continue;
        fields >> unit;
        const uint64_t bytes = unit == "kB" ? value * 1024 : value;
        if (key == "MemFree:") { free_bytes = bytes; have_free = true; }
        else if (key == "Cached:") { cached = bytes; have_cached = true; }
        else if (key == "Buffers:") buffers = bytes;
        else if (key == "SReclaimable:") sreclaimable = bytes;
        else if (key == "Shmem:") shmem = bytes;
        else if (key == "Dirty:") dirty = bytes;
        else if (key == "Mlocked:") mlocked = bytes;
        else if (key == "HugePages_Free:") huge_pages = value;
        else if (key == "HugePages_Rsvd:") huge_rsvd = value;
        else if (key == "Hugepagesize:") huge_size = bytes;
    }
    if (!have_free || !have_cached) return false;
    const uint64_t held_a = shmem > UINT64_MAX - dirty ? UINT64_MAX : shmem + dirty;
    const uint64_t held = held_a > UINT64_MAX - mlocked ? UINT64_MAX : held_a + mlocked;
    const uint64_t file_a = cached > UINT64_MAX - buffers ? UINT64_MAX : cached + buffers;
    const uint64_t file_total = file_a > UINT64_MAX - sreclaimable ? UINT64_MAX : file_a + sreclaimable;
    droppable_file_bytes = file_total > held ? file_total - held : 0;
    if (huge_free_bytes && huge_size == (2ull << 20)) {   // the arena maps MAP_HUGE_2MB: another pool size is not its pool
        const uint64_t pages = huge_pages > huge_rsvd ? huge_pages - huge_rsvd : 0;
        *huge_free_bytes = pages > UINT64_MAX / huge_size ? UINT64_MAX : pages * huge_size;
    }
    return true;
}

/// --ram-keep-gib W (default 0; STRATA_RAM_KEEP_GIB is the same for a program that cannot pass the flag): the RAM the person wants left
/// free for their own work.  One setting for both RAM decisions at the start:
///   1. the expert arena is used only if W GiB are still available after it (`arena_need_with_keep`: its need plus W against the RAM available);
///   2. otherwise the RAM copy of the hottest experts (the budget form) leaves max(W, the platform's safety headroom) free, unless
///      STRATA_RESIDENT_HEADROOM_GIB is set: that value wins.
/// W = 0 is the behaviour before the setting existed: the arena whenever it fits, and the safety headroom.  The safety headroom is not
/// optional: on Windows the copy is read through a mapped view whose pages are counted in the process, and the page trim that gives them
/// back needs room (available RAM fell to 0.9 GiB during the copy of a 34.6 GiB budget with less).  8 GiB on Windows, 4 GiB elsewhere.
#ifndef STRATA_CORE_KGIB_DEFINED
#define STRATA_CORE_KGIB_DEFINED
inline constexpr uint64_t kGiB = 1073741824ull;
#endif
inline constexpr uint64_t kRamKeepMax = 1024ull * kGiB;   // a typo cannot ask for more than any PC has

inline uint64_t ram_keep_from_gib(double gib) {
    if (!(gib > 0.0)) return 0;
    if (gib >= (double) (kRamKeepMax / kGiB)) return kRamKeepMax;
    return (uint64_t) (gib * (double) kGiB);
}

inline uint64_t fallback_safety_headroom(bool windows) { return windows ? 8ull * kGiB : 4ull * kGiB; }

/// The RAM the arena (plus its spare blob) must find available: its need and the RAM to keep free, no overflow.
inline uint64_t arena_need_with_keep(uint64_t need, uint64_t keep) {
    return keep > UINT64_MAX - need ? UINT64_MAX : need + keep;
}

/// What the arena needs under a HARD memory limit (a cgroup, a container, a job object, --memory-limit-mib).  The arena is pinned: it is
/// never given back to make room, and the engine's own memory (about 3 GiB: buffers, the draft head, the PLE and PLE row cache, the CUDA
/// context) comes on top, so a limit just above the arena kills the engine at the start (cgroup OOM, found on l620: a 49 GiB limit and a
/// 46.84 GiB arena).  When the fallback is allowed the arena needs its headroom under the limit as well, max(keep, the fallback headroom);
/// when it is not allowed (a hand-set --ple-io ram, a shared arena file, STRATA_ARENA_RAM_FALLBACK=0) there is nothing to fall back to, so
/// the comparison stays as it was (the arena and the RAM to keep).
inline uint64_t arena_hard_limit_need(uint64_t base_need, uint64_t keep, uint64_t headroom, bool fallback_allowed) {
    return arena_need_with_keep(base_need, fallback_allowed ? (keep > headroom ? keep : headroom) : keep);
}

/// The headroom the RAM-copy fallback leaves free.  `env_headroom`: STRATA_RESIDENT_HEADROOM_GIB when it is set (wins, even below the safety headroom).
inline uint64_t fallback_headroom(std::optional<uint64_t> env_headroom, uint64_t keep, uint64_t safety) {
    if (env_headroom) return *env_headroom;
    return keep > safety ? keep : safety;
}

/// The RAM copy's budget: what is available less the headroom; 0 (no copy: the plain file source) when less than 1 GiB would be left to it.
inline uint64_t fallback_budget(uint64_t available, uint64_t headroom) {
    return (headroom <= UINT64_MAX - kGiB && available > headroom + kGiB) ? available - headroom : 0;
}

/// Both decisions at once, for the tests and the startup line.
struct RamKeepPlan { bool arena; uint64_t headroom; uint64_t budget; };
inline RamKeepPlan ram_keep_plan(uint64_t arena_need, uint64_t available, uint64_t keep, std::optional<uint64_t> env_headroom, uint64_t safety) {
    RamKeepPlan p{};
    p.arena = arena_ram_verdict(arena_need_with_keep(arena_need, keep), available, ~uint64_t{0}, true) == ArenaRamVerdict::Load;
    p.headroom = fallback_headroom(env_headroom, keep, safety);
    p.budget = p.arena ? 0 : fallback_budget(available, p.headroom);
    return p;
}

// ============================================================================
// Roadmap #13: PLE Predictive Prefetch & RAM-First Q8_0 Residency Cache
// ============================================================================

inline constexpr const char* kEnvPlePredictivePrefetch = "STRATA_PLE_PREDICTIVE_PREFETCH";
inline constexpr const char* kEnvPleQueueDepth = "STRATA_PLE_QUEUE_DEPTH";
inline constexpr const char* kEnvPleRamCacheMib = "STRATA_PLE_RAM_CACHE_MIB";

inline constexpr uint64_t kPleMiB = 1048576ull;
inline constexpr uint32_t kPleDefaultQueueDepth = 32u;
inline constexpr uint32_t kPleMaxQueueDepth = 256u;
inline constexpr uint64_t kPleDefaultRamCacheMib = 512ull;
inline constexpr uint64_t kPleMaxRamCacheMib = 8192ull;
inline constexpr size_t kPleQ8_0HeadRowBytes = 170u;                 // 5 blocks of 32 * 34 B (exact Q8_0)
inline constexpr size_t kPleQ8_0TokenBytes = 16u * kPleQ8_0HeadRowBytes;  // 2720 B per 16-head token

/// Dynamic env toggle (never static-const cached, never presence-only): exact "1" enables.
inline bool ple_predictive_prefetch_enabled() noexcept {
    const char* v = std::getenv(kEnvPlePredictivePrefetch);
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

/// Dynamic bounded direct-IO predictive prefetch queue depth (STRATA_PLE_QUEUE_DEPTH).
inline uint32_t ple_predictive_queue_depth(uint32_t default_depth = kPleDefaultQueueDepth,
                                           uint32_t max_depth = kPleMaxQueueDepth) noexcept {
    const uint32_t cap = max_depth == 0u ? 1u : max_depth;
    const uint32_t fallback = std::clamp(default_depth == 0u ? 1u : default_depth, 1u, cap);
    const char* v = std::getenv(kEnvPleQueueDepth);
    if (v == nullptr || v[0] == '\0' || std::isspace(static_cast<unsigned char>(v[0]))) return fallback;
    errno = 0;
    char* end = nullptr;
    const long long parsed = std::strtoll(v, &end, 10);
    if (end == v || *end != '\0') return fallback;
    if (errno == ERANGE) return parsed > 0 ? cap : fallback;
    if (parsed <= 0) return fallback;
    if (parsed > static_cast<long long>(cap)) return cap;
    return static_cast<uint32_t>(parsed);
}

/// Dynamic DDR5 RAM-first PLE Q8_0 cache budget in MiB (STRATA_PLE_RAM_CACHE_MIB).
/// "0" explicitly disables the cache; unset/malformed/negative returns default_mib.
inline uint64_t ple_ram_cache_mib(uint64_t default_mib = kPleDefaultRamCacheMib,
                                  uint64_t max_mib = kPleMaxRamCacheMib) noexcept {
    const uint64_t cap = max_mib;
    const uint64_t fallback = std::min(default_mib, cap);
    const char* v = std::getenv(kEnvPleRamCacheMib);
    if (v == nullptr || v[0] == '\0' || std::isspace(static_cast<unsigned char>(v[0]))) return fallback;
    errno = 0;
    char* end = nullptr;
    const long long parsed = std::strtoll(v, &end, 10);
    if (end == v || *end != '\0') return fallback;
    if (errno == ERANGE) return parsed > 0 ? cap : fallback;
    if (parsed < 0) return fallback;
    if (parsed == 0) return 0ull;
    const uint64_t u = static_cast<uint64_t>(parsed);
    return std::min(u, cap);
}

/// Effective RAM-first PLE cache byte budget, bounded by DDR5 headroom and expert arena reservation
/// so the cache never triggers host swap/spill (preserving 0-SSD PASS).
inline uint64_t ple_ram_cache_budget_bytes(std::optional<uint64_t> available_ram_bytes = std::nullopt,
                                           uint64_t expert_arena_bytes = 0ull,
                                           uint64_t headroom_bytes = 4ull * kGiB) noexcept {
    const uint64_t mib = ple_ram_cache_mib();
    if (mib == 0ull) return 0ull;
    const uint64_t requested = mib > UINT64_MAX / kPleMiB ? UINT64_MAX : mib * kPleMiB;
    if (!available_ram_bytes) return requested;
    const uint64_t reserved = arena_need_with_keep(expert_arena_bytes, headroom_bytes);
    if (*available_ram_bytes <= reserved) return 0ull;
    const uint64_t room = *available_ram_bytes - reserved;
    return std::min(requested, room);
}

/// Page-alignment plan for direct-IO / O_DIRECT reads to eliminate redundant bounce copies
/// when file offset, length, and destination pointer are already page-aligned.
struct DirectIoSpanPlan {
    uint64_t aligned_off = 0ull;
    uint64_t aligned_len = 0ull;
    uint64_t head_pad = 0ull;
    uint64_t tail_pad = 0ull;
    bool zero_bounce_eligible = false;
    bool valid = false;
};

inline DirectIoSpanPlan plan_direct_io_span(uint64_t file_off, uint64_t length, uintptr_t dst_addr,
                                            uint64_t align = 4096ull) noexcept {
    DirectIoSpanPlan p{};
    if (length == 0ull || align == 0ull || (align & (align - 1ull)) != 0ull) return p;
    const uint64_t mask = align - 1ull;
    if (file_off > UINT64_MAX - length) return p;
    const uint64_t raw_end = file_off + length;
    if (raw_end > UINT64_MAX - mask) return p;
    p.aligned_off = file_off & ~mask;
    const uint64_t aligned_end = (raw_end + mask) & ~mask;
    p.aligned_len = aligned_end - p.aligned_off;
    p.head_pad = file_off - p.aligned_off;
    p.tail_pad = aligned_end - raw_end;
    p.zero_bounce_eligible = (p.head_pad == 0ull) && (p.tail_pad == 0ull) &&
                             (dst_addr != 0u) && ((static_cast<uint64_t>(dst_addr) & mask) == 0ull);
    p.valid = true;
    return p;
}

/// Token priority class for frequency-weighted LRU-K admission (boosts frequent JA/code/punct tokens).
enum class PleTokenClass : uint8_t {
    Normal = 1,
    Punctuation = 2,
    Code = 3,
    Japanese = 4
};

struct PleHotCacheStats {
    uint64_t hits = 0ull;
    uint64_t misses = 0ull;
    uint64_t admissions = 0ull;
    uint64_t evictions = 0ull;
    uint64_t rejected_cold = 0ull;
    size_t resident_entries = 0u;
    size_t max_entries = 0u;
    uint64_t resident_bytes = 0ull;
    uint64_t budget_bytes = 0ull;
};

/// Bounded DDR5 RAM-first hot-token PLE Q8_0 cache with LRU-2 + frequency-weighted admission.
/// Stores exact raw Q8_0 bytes (or exact embedding bytes) in a contiguous slab for KLD = 0 parity.
class PleHotTokenCache {
public:
    explicit PleHotTokenCache(uint64_t budget_bytes, size_t entry_bytes = kPleQ8_0HeadRowBytes)
        : entry_bytes_(entry_bytes), budget_bytes_(budget_bytes) {
        if (entry_bytes_ > 0u && budget_bytes_ >= entry_bytes_) {
            const uint64_t cap = budget_bytes_ / entry_bytes_;
            max_entries_ = static_cast<size_t>(std::min<uint64_t>(cap, std::numeric_limits<size_t>::max() / entry_bytes_));
            if (max_entries_ > 0u) {
                slab_.resize(max_entries_ * entry_bytes_);
                free_slots_.reserve(max_entries_);
                for (size_t i = max_entries_; i > 0u; --i) free_slots_.push_back(i - 1u);
                entries_.reserve(max_entries_);
            }
        }
        history_cap_ = std::max<size_t>(64u, std::min<size_t>(max_entries_, 1u << 19) * 2u);
    }

    /// Thread-safe lookup copying exact raw Q8_0 bytes into `out_bytes` under lock (KLD = 0).
    bool lookup(uint64_t key, uint8_t* out_bytes) {
        std::lock_guard<std::mutex> lk(mu_);
        if (out_bytes == nullptr || entry_bytes_ == 0u) {
            ++misses_;
            return false;
        }
        const uint8_t* view = nullptr;
        if (!lookup_view_locked_(key, view)) return false;
        std::memcpy(out_bytes, view, entry_bytes_);
        return true;
    }

    /// Zero-copy view into internal slab (single-threaded fast path; pointer valid until next admit/clear).
    bool lookup_view(uint64_t key, const uint8_t*& out_ptr) {
        std::lock_guard<std::mutex> lk(mu_);
        return lookup_view_locked_(key, out_ptr);
    }

    bool admit(uint64_t key, const uint8_t* data, PleTokenClass token_class = PleTokenClass::Normal) {
        std::lock_guard<std::mutex> lk(mu_);
        if (max_entries_ == 0u || entry_bytes_ == 0u || data == nullptr) return false;
        const uint8_t weight = std::clamp<uint8_t>(static_cast<uint8_t>(token_class), 1u, 8u);
        const uint64_t now = ++tick_;
        const HistoryEntry& hist = record_history_locked_(key, now, weight);

        auto existing = entries_.find(key);
        if (existing != entries_.end()) {
            std::memcpy(slab_.data() + existing->second.slot * entry_bytes_, data, entry_bytes_);
            lru_.splice(lru_.begin(), lru_, existing->second.lru_it);
            return true;
        }

        if (!free_slots_.empty()) {
            const size_t slot = free_slots_.back();
            free_slots_.pop_back();
            std::memcpy(slab_.data() + slot * entry_bytes_, data, entry_bytes_);
            lru_.push_front(key);
            entries_.emplace(key, ResidentEntry{slot, lru_.begin()});
            ++admissions_;
            return true;
        }

        if (lru_.empty()) return false;

        // Cache full: inspect up to kEvictWindow oldest LRU entries and pick the weakest LRU-2 / frequency victim.
        constexpr size_t kEvictWindow = 8u;
        auto victim_lru_it = lru_.end();
        uint64_t victim_score = UINT64_MAX;
        uint64_t victim_lru2 = UINT64_MAX;
        uint64_t victim_last = UINT64_MAX;

        size_t scanned = 0u;
        for (auto rit = lru_.rbegin(); rit != lru_.rend() && scanned < kEvictWindow; ++rit, ++scanned) {
            const uint64_t k = *rit;
            const auto hit = history_.find(k);
            const uint64_t score = (hit != history_.end())
                                       ? sat_weighted_score_(hit->second.weight, hit->second.access_count)
                                       : 1ull;
            const uint64_t lru2 = (hit != history_.end()) ? hit->second.prev_tick : 0ull;
            const uint64_t last = (hit != history_.end()) ? hit->second.last_tick : 0ull;
            const bool weaker = (victim_lru_it == lru_.end()) ||
                                (score < victim_score) ||
                                (score == victim_score && lru2 < victim_lru2) ||
                                (score == victim_score && lru2 == victim_lru2 && last < victim_last);
            if (weaker) {
                victim_score = score;
                victim_lru2 = lru2;
                victim_last = last;
                victim_lru_it = std::next(rit).base();
            }
        }
        if (victim_lru_it == lru_.end()) return false;

        const uint64_t cand_score = sat_weighted_score_(hist.weight, hist.access_count);
        const uint64_t cand_lru2 = hist.prev_tick;
        // Cold one-hit-wonder guard: reject if strictly lower weighted frequency than the weakest victim
        // and not seen twice yet (prevents cold tokens from evicting hot JA/code/punct tokens).
        if (cand_score < victim_score && cand_lru2 == 0ull) {
            ++rejected_cold_;
            return false;
        }

        const uint64_t victim_key = *victim_lru_it;
        auto victim_entry_it = entries_.find(victim_key);
        if (victim_entry_it == entries_.end()) return false;
        const size_t reused_slot = victim_entry_it->second.slot;
        lru_.erase(victim_lru_it);
        entries_.erase(victim_entry_it);

        std::memcpy(slab_.data() + reused_slot * entry_bytes_, data, entry_bytes_);
        lru_.push_front(key);
        entries_.emplace(key, ResidentEntry{reused_slot, lru_.begin()});
        ++evictions_;
        ++admissions_;
        return true;
    }

    bool contains(uint64_t key) const {
        std::lock_guard<std::mutex> lk(mu_);
        return entries_.find(key) != entries_.end();
    }

    void clear() {
        std::lock_guard<std::mutex> lk(mu_);
        lru_.clear();
        entries_.clear();
        history_.clear();
        history_order_.clear();
        free_slots_.clear();
        free_slots_.reserve(max_entries_);
        for (size_t i = max_entries_; i > 0u; --i) free_slots_.push_back(i - 1u);
        hits_ = misses_ = admissions_ = evictions_ = rejected_cold_ = tick_ = 0ull;
    }

    PleHotCacheStats stats() const {
        std::lock_guard<std::mutex> lk(mu_);
        PleHotCacheStats s;
        s.hits = hits_;
        s.misses = misses_;
        s.admissions = admissions_;
        s.evictions = evictions_;
        s.rejected_cold = rejected_cold_;
        s.resident_entries = entries_.size();
        s.max_entries = max_entries_;
        s.resident_bytes = static_cast<uint64_t>(entries_.size()) * static_cast<uint64_t>(entry_bytes_);
        s.budget_bytes = budget_bytes_;
        return s;
    }

private:
    struct ResidentEntry {
        size_t slot = 0u;
        std::list<uint64_t>::iterator lru_it;
    };

    struct HistoryEntry {
        uint64_t access_count = 0ull;
        uint64_t last_tick = 0ull;
        uint64_t prev_tick = 0ull;
        uint8_t weight = 1u;
        std::list<uint64_t>::iterator order_it;
    };

    static uint64_t sat_weighted_score_(uint8_t weight, uint64_t count) noexcept {
        const uint64_t w = static_cast<uint64_t>(weight);
        if (w == 0ull || count == 0ull) return 0ull;
        return (count > UINT64_MAX / w) ? UINT64_MAX : (w * count);
    }

    bool lookup_view_locked_(uint64_t key, const uint8_t*& out_ptr) {
        out_ptr = nullptr;
        if (max_entries_ == 0u || entry_bytes_ == 0u) {
            ++misses_;
            return false;
        }
        const uint64_t now = ++tick_;
        record_history_locked_(key, now, 1u);
        auto it = entries_.find(key);
        if (it == entries_.end()) {
            ++misses_;
            return false;
        }
        lru_.splice(lru_.begin(), lru_, it->second.lru_it);
        out_ptr = slab_.data() + it->second.slot * entry_bytes_;
        ++hits_;
        return true;
    }

    const HistoryEntry& record_history_locked_(uint64_t key, uint64_t now, uint8_t weight) {
        auto it = history_.find(key);
        if (it != history_.end()) {
            it->second.prev_tick = it->second.last_tick;
            it->second.last_tick = now;
            if (it->second.access_count < UINT64_MAX) ++it->second.access_count;
            if (weight > it->second.weight) it->second.weight = weight;
            history_order_.splice(history_order_.begin(), history_order_, it->second.order_it);
            return it->second;
        }
        if (history_.size() >= history_cap_ && !history_order_.empty()) {
            const uint64_t drop_key = history_order_.back();
            history_order_.pop_back();
            history_.erase(drop_key);
        }
        history_order_.push_front(key);
        auto [ins_it, ok] = history_.emplace(key, HistoryEntry{1ull, now, 0ull, weight, history_order_.begin()});
        (void) ok;
        return ins_it->second;
    }

    mutable std::mutex mu_;
    size_t entry_bytes_ = 0u;
    uint64_t budget_bytes_ = 0ull;
    size_t max_entries_ = 0u;
    size_t history_cap_ = 64u;
    std::vector<uint8_t> slab_;
    std::vector<size_t> free_slots_;
    std::list<uint64_t> lru_;
    std::unordered_map<uint64_t, ResidentEntry> entries_;
    std::list<uint64_t> history_order_;
    std::unordered_map<uint64_t, HistoryEntry> history_;
    uint64_t tick_ = 0ull;
    uint64_t hits_ = 0ull;
    uint64_t misses_ = 0ull;
    uint64_t admissions_ = 0ull;
    uint64_t evictions_ = 0ull;
    uint64_t rejected_cold_ = 0ull;
};

struct PlePrefetchQueueStats {
    uint64_t enqueued = 0ull;
    uint64_t dedup_skipped = 0ull;
    uint64_t cache_hit_skipped = 0ull;
    uint64_t dropped_queue_full = 0ull;
    uint64_t dispatched = 0ull;
    uint64_t completed = 0ull;
    size_t current_depth = 0u;
    size_t inflight_count = 0u;
    uint32_t max_depth = 0u;
};

/// Bounded-queue-depth predictive async direct-IO prefetch queue for MTP draft tokens.
/// Deduplicates in-flight/queued rows and skips rows already resident in the RAM-first PLE cache.
class PlePredictivePrefetchQueue {
public:
    explicit PlePredictivePrefetchQueue(uint32_t max_depth = ple_predictive_queue_depth())
        : max_depth_(std::clamp(max_depth == 0u ? 1u : max_depth, 1u, kPleMaxQueueDepth)),
          ring_(max_depth_, 0u) {
        size_t cap = 16u;
        while (cap < static_cast<size_t>(max_depth_) * 2u) cap <<= 1u;
        table_.resize(cap);
        table_mask_ = cap - 1u;
    }

    size_t enqueue_draft_rows(const uint32_t* rows, size_t count, const PleHotTokenCache* ram_cache = nullptr) {
        if (rows == nullptr || count == 0u) return 0u;
        std::lock_guard<std::mutex> lk(mu_);
        size_t added = 0u;
        for (size_t i = 0u; i < count; ++i) {
            const uint32_t row = rows[i];
            if (ram_cache != nullptr && ram_cache->contains(row)) {
                ++cache_hit_skipped_;
                continue;
            }
            if (find_slot_locked_(row) != kNoSlot) {
                ++dedup_skipped_;
                continue;
            }
            if (ring_count_ + inflight_count_ >= max_depth_) {
                ++dropped_queue_full_;
                continue;
            }
            ring_[(ring_head_ + ring_count_) % max_depth_] = row;
            ++ring_count_;
            insert_slot_locked_(row, kQueued);
            ++enqueued_;
            ++added;
        }
        return added;
    }

    size_t pop_dispatch_batch(std::vector<uint32_t>& out, size_t max_batch) {
        out.clear();
        if (max_batch == 0u) return 0u;
        std::lock_guard<std::mutex> lk(mu_);
        if (ring_count_ == 0u) return 0u;
        const size_t take = std::min(max_batch, ring_count_);
        out.reserve(take);
        for (size_t i = 0u; i < take; ++i) {
            const uint32_t row = ring_[ring_head_];
            ring_head_ = (ring_head_ + 1u) % max_depth_;
            --ring_count_;
            const size_t idx = find_slot_locked_(row);
            if (idx != kNoSlot) table_[idx].state = kInflight;
            ++inflight_count_;
            out.push_back(row);
            ++dispatched_;
        }
        return take;
    }

    bool mark_completed(uint32_t row) {
        std::lock_guard<std::mutex> lk(mu_);
        const size_t idx = find_slot_locked_(row);
        if (idx == kNoSlot || table_[idx].state != kInflight) return false;
        table_[idx].state = kTombstone;
        ++tombstones_;
        --inflight_count_;
        ++completed_;
        if (ring_count_ == 0u && inflight_count_ == 0u) {
            clear_table_locked_();
        } else if (tombstones_ * 2u >= table_.size()) {
            compact_table_locked_();
        }
        return true;
    }

    void reset() {
        std::lock_guard<std::mutex> lk(mu_);
        ring_head_ = 0u;
        ring_count_ = 0u;
        inflight_count_ = 0u;
        clear_table_locked_();
        enqueued_ = dedup_skipped_ = cache_hit_skipped_ = dropped_queue_full_ = dispatched_ = completed_ = 0ull;
    }

    PlePrefetchQueueStats stats() const {
        std::lock_guard<std::mutex> lk(mu_);
        PlePrefetchQueueStats s;
        s.enqueued = enqueued_;
        s.dedup_skipped = dedup_skipped_;
        s.cache_hit_skipped = cache_hit_skipped_;
        s.dropped_queue_full = dropped_queue_full_;
        s.dispatched = dispatched_;
        s.completed = completed_;
        s.current_depth = ring_count_;
        s.inflight_count = inflight_count_;
        s.max_depth = max_depth_;
        return s;
    }

private:
    static constexpr uint8_t kEmpty = 0u;
    static constexpr uint8_t kQueued = 1u;
    static constexpr uint8_t kInflight = 2u;
    static constexpr uint8_t kTombstone = 3u;
    static constexpr size_t kNoSlot = ~size_t{0};

    struct Slot {
        uint32_t row = 0u;
        uint8_t state = kEmpty;
    };

    static size_t hash_row_(uint32_t x) noexcept {
        x = ((x >> 16) ^ x) * 0x45d9f3bu;
        x = ((x >> 16) ^ x) * 0x45d9f3bu;
        return static_cast<size_t>((x >> 16) ^ x);
    }

    size_t find_slot_locked_(uint32_t row) const noexcept {
        size_t idx = hash_row_(row) & table_mask_;
        for (size_t step = 0u; step < table_.size(); ++step) {
            const Slot& s = table_[idx];
            if (s.state == kEmpty) return kNoSlot;
            if ((s.state == kQueued || s.state == kInflight) && s.row == row) return idx;
            idx = (idx + 1u) & table_mask_;
        }
        return kNoSlot;
    }

    void insert_slot_locked_(uint32_t row, uint8_t state) noexcept {
        if ((ring_count_ + inflight_count_ + tombstones_) * 4u >= table_.size() * 3u) {
            compact_table_locked_();
        }
        size_t idx = hash_row_(row) & table_mask_;
        for (size_t step = 0u; step < table_.size(); ++step) {
            Slot& s = table_[idx];
            if (s.state == kEmpty || s.state == kTombstone) {
                if (s.state == kTombstone && tombstones_ > 0u) --tombstones_;
                s.row = row;
                s.state = state;
                return;
            }
            idx = (idx + 1u) & table_mask_;
        }
    }

    void clear_table_locked_() noexcept {
        for (Slot& s : table_) s.state = kEmpty;
        tombstones_ = 0u;
    }

    void compact_table_locked_() noexcept {
        Slot tmp[kPleMaxQueueDepth * 2u];
        const size_t n = table_.size();
        for (size_t i = 0u; i < n; ++i) tmp[i] = table_[i];
        clear_table_locked_();
        for (size_t i = 0u; i < n; ++i) {
            if (tmp[i].state == kQueued || tmp[i].state == kInflight) {
                size_t idx = hash_row_(tmp[i].row) & table_mask_;
                while (table_[idx].state != kEmpty) idx = (idx + 1u) & table_mask_;
                table_[idx] = tmp[i];
            }
        }
    }

    mutable std::mutex mu_;
    uint32_t max_depth_ = kPleDefaultQueueDepth;
    std::vector<uint32_t> ring_;
    size_t ring_head_ = 0u;
    size_t ring_count_ = 0u;
    size_t inflight_count_ = 0u;
    std::vector<Slot> table_;
    size_t table_mask_ = 0u;
    size_t tombstones_ = 0u;
    uint64_t enqueued_ = 0ull;
    uint64_t dedup_skipped_ = 0ull;
    uint64_t cache_hit_skipped_ = 0ull;
    uint64_t dropped_queue_full_ = 0ull;
    uint64_t dispatched_ = 0ull;
    uint64_t completed_ = 0ull;
};

// ============================================================================
// Priority A (Lane 5): Unified Single-Budget VRAM/RAM/PLE Planner (RX 7800 XT)
// ============================================================================

inline constexpr const char* kEnvHipSafeCapMib = "STRATA_HIP_SAFE_CAP_MIB";
inline constexpr uint64_t kRx7800XtHeadlessVramCapMib = 15872ull;
inline constexpr uint64_t kRx7800XtHeadlessVramCapBytes = kRx7800XtHeadlessVramCapMib * kPleMiB;
inline constexpr uint64_t kRx7800XtDefaultHostRamBytes = 32ull * kGiB;
inline constexpr uint64_t kRx7800XtDefaultOsRamHeadroomBytes = 4ull * kGiB;
inline constexpr uint64_t kRx7800XtDefaultVramHeadroomBytes = 256ull * kPleMiB;
inline constexpr uint64_t kRx7800XtDefaultPinnedStagingBytes = 256ull * kPleMiB;
inline constexpr long kHipSafeCapMinMib = 256L;
inline constexpr long kHipSafeCapMaxMib = 1048576L;

namespace unified_budget_detail {

inline std::atomic<uint64_t>& hip_safe_cap_override_mib() noexcept {
    static std::atomic<uint64_t> val{0ull};
    return val;
}

inline std::atomic<uint64_t>& hip_safe_cap_last_observed_mib() noexcept {
    static std::atomic<uint64_t> val{kRx7800XtHeadlessVramCapMib};
    return val;
}

inline uint64_t sat_add_u64(uint64_t a, uint64_t b) noexcept {
    return a > UINT64_MAX - b ? UINT64_MAX : a + b;
}

}  // namespace unified_budget_detail

/// Lock-free programmatic override for STRATA_HIP_SAFE_CAP_MIB (0 clears override).
inline void set_unified_hip_safe_cap_override_mib(uint64_t cap_mib) noexcept {
    unified_budget_detail::hip_safe_cap_override_mib().store(cap_mib, std::memory_order_release);
}

/// Last resolved HIP safe VRAM cap in MiB (lock-free atomic telemetry).
inline uint64_t unified_hip_safe_cap_last_observed_mib() noexcept {
    return unified_budget_detail::hip_safe_cap_last_observed_mib().load(std::memory_order_acquire);
}

/// Dynamic lock-free resolver for STRATA_HIP_SAFE_CAP_MIB using std::atomic + std::strtol.
/// Never caches std::getenv in a static const; respects live updates and rejects malformed input.
inline uint64_t unified_hip_safe_cap_mib(uint64_t default_mib = kRx7800XtHeadlessVramCapMib) noexcept {
    const uint64_t ov = unified_budget_detail::hip_safe_cap_override_mib().load(std::memory_order_acquire);
    if (ov > 0ull) {
        const uint64_t clamped = std::clamp<uint64_t>(ov, static_cast<uint64_t>(kHipSafeCapMinMib),
                                                      static_cast<uint64_t>(kHipSafeCapMaxMib));
        unified_budget_detail::hip_safe_cap_last_observed_mib().store(clamped, std::memory_order_release);
        return clamped;
    }
    const uint64_t fallback = default_mib > 0ull ? default_mib : kRx7800XtHeadlessVramCapMib;
    const char* raw = std::getenv(kEnvHipSafeCapMib);
    if (raw != nullptr && raw[0] != '\0' && !std::isspace(static_cast<unsigned char>(raw[0]))) {
        errno = 0;
        char* end = nullptr;
        const long parsed = std::strtol(raw, &end, 10);
        if (errno == 0 && end != raw && *end == '\0' && parsed >= kHipSafeCapMinMib && parsed <= kHipSafeCapMaxMib) {
            const uint64_t resolved = static_cast<uint64_t>(parsed);
            unified_budget_detail::hip_safe_cap_last_observed_mib().store(resolved, std::memory_order_release);
            return resolved;
        }
    }
    unified_budget_detail::hip_safe_cap_last_observed_mib().store(fallback, std::memory_order_release);
    return fallback;
}

inline uint64_t unified_hip_safe_cap_bytes(uint64_t default_mib = kRx7800XtHeadlessVramCapMib) noexcept {
    const uint64_t mib = unified_hip_safe_cap_mib(default_mib);
    return mib > UINT64_MAX / kPleMiB ? UINT64_MAX : mib * kPleMiB;
}

struct UnifiedMemoryRequest {
    uint64_t vram_total_bytes = kRx7800XtHeadlessVramCapBytes;
    uint64_t host_ram_total_bytes = kRx7800XtDefaultHostRamBytes;
    uint64_t host_ram_available_bytes = 0ull;   // 0 => use host_ram_total_bytes
    uint64_t vram_fixed_weights_bytes = 0ull;   // dense trunk, lm_head, GDN, routers
    uint64_t vram_kv_cache_bytes = 0ull;        // hot/active KV cache in VRAM
    uint64_t vram_decode_scratch_bytes = 0ull;  // persistent decode activation workspace
    uint64_t vram_prefill_scratch_bytes = 0ull; // reclaimable transient prefill scratch arena tier
    uint64_t vram_headroom_bytes = kRx7800XtDefaultVramHeadroomBytes;
    uint64_t total_experts_bytes = 0ull;        // all routed experts across all layers
    uint64_t expert_blob_bytes = 0ull;          // optional uniform/representative blob size for slot count
    uint64_t ram_kv_overflow_bytes = 0ull;      // host DDR5 KV pool (e.g., NOSI/cold KV)
    uint64_t ram_ple_table_bytes = 0ull;        // requested PLE Q8_0 residency bytes in DDR5
    uint64_t ram_pinned_staging_bytes = kRx7800XtDefaultPinnedStagingBytes;
    uint64_t ram_os_headroom_bytes = kRx7800XtDefaultOsRamHeadroomBytes;
    bool allow_intentional_ple_direct_io = true;
};

struct UnifiedMemoryBudget {
    // Effective hardware / env ceilings
    uint64_t vram_safe_cap_bytes = 0ull;
    uint64_t host_ram_effective_bytes = 0ull;

    // VRAM partition (byte-exact; sum <= vram_safe_cap_bytes)
    uint64_t vram_fixed_weights_bytes = 0ull;
    uint64_t vram_kv_cache_bytes = 0ull;
    uint64_t vram_decode_scratch_bytes = 0ull;
    uint64_t vram_prefill_scratch_bytes = 0ull;
    uint64_t vram_headroom_bytes = 0ull;
    uint64_t vram_expert_residency_bytes = 0ull;
    uint64_t vram_expert_slots = 0ull;
    uint64_t vram_total_allocated_bytes = 0ull;
    uint64_t vram_unallocated_slack_bytes = 0ull;

    // DDR5 RAM partition (byte-exact; sum <= host_ram_effective_bytes)
    uint64_t ram_os_headroom_bytes = 0ull;
    uint64_t ram_kv_cache_bytes = 0ull;
    uint64_t ram_pinned_staging_bytes = 0ull;
    uint64_t ram_expert_staging_bytes = 0ull;
    uint64_t ram_ple_residency_bytes = 0ull;
    uint64_t ram_total_allocated_bytes = 0ull;
    uint64_t ram_unallocated_slack_bytes = 0ull;

    // Spill & invariant flags
    uint64_t unintended_ssd_spill_bytes = 0ull;
    uint64_t intentional_ple_direct_io_bytes = 0ull;
    bool vram_overcommit = false;
    bool ram_overcommit = false;
    bool zero_ssd_spill_ok = false;
    bool valid = false;

    uint64_t total_pinned_ram_budget_bytes() const noexcept {
        return unified_budget_detail::sat_add_u64(ram_pinned_staging_bytes, ram_expert_staging_bytes);
    }
};

/// Deterministic byte-exact single-budget planner for headless RX 7800 XT (15872 MiB VRAM + 32 GiB DDR5 RAM).
/// Unifies VRAM expert residency, reclaimable prefill scratch, KV cache, pinned DDR5 staging, and PLE Q8_0 residency
/// while enforcing STRATA_HIP_SAFE_CAP_MIB and the 0-SSD unintended spill invariant.
inline UnifiedMemoryBudget compute_unified_rx7800xt_budget(const UnifiedMemoryRequest& req) noexcept {
    UnifiedMemoryBudget b{};
    const uint64_t hip_cap_b = unified_hip_safe_cap_bytes(kRx7800XtHeadlessVramCapMib);
    b.vram_safe_cap_bytes = (req.vram_total_bytes > 0ull && req.vram_total_bytes < hip_cap_b)
                                ? req.vram_total_bytes
                                : hip_cap_b;

    if (req.host_ram_available_bytes > 0ull && req.host_ram_total_bytes > 0ull) {
        b.host_ram_effective_bytes = std::min(req.host_ram_total_bytes, req.host_ram_available_bytes);
    } else if (req.host_ram_available_bytes > 0ull) {
        b.host_ram_effective_bytes = req.host_ram_available_bytes;
    } else {
        b.host_ram_effective_bytes = req.host_ram_total_bytes;
    }

    // ---- 1. Solve VRAM partition (strictly <= vram_safe_cap_bytes) ----
    const uint64_t vram_mandatory_a = unified_budget_detail::sat_add_u64(req.vram_fixed_weights_bytes, req.vram_kv_cache_bytes);
    const uint64_t vram_mandatory = unified_budget_detail::sat_add_u64(vram_mandatory_a, req.vram_decode_scratch_bytes);
    uint64_t vram_headroom = std::min(req.vram_headroom_bytes, b.vram_safe_cap_bytes);
    uint64_t vram_usable = b.vram_safe_cap_bytes - vram_headroom;

    if (vram_mandatory > vram_usable) {
        if (vram_mandatory <= b.vram_safe_cap_bytes) {
            vram_headroom = b.vram_safe_cap_bytes - vram_mandatory;
            vram_usable = vram_mandatory;
        } else {
            b.vram_overcommit = true;
            vram_headroom = 0ull;
            vram_usable = b.vram_safe_cap_bytes;
        }
    }
    b.vram_headroom_bytes = vram_headroom;

    if (b.vram_overcommit) {
        uint64_t rem = b.vram_safe_cap_bytes;
        b.vram_fixed_weights_bytes = std::min(req.vram_fixed_weights_bytes, rem);
        rem -= b.vram_fixed_weights_bytes;
        b.vram_kv_cache_bytes = std::min(req.vram_kv_cache_bytes, rem);
        rem -= b.vram_kv_cache_bytes;
        b.vram_decode_scratch_bytes = std::min(req.vram_decode_scratch_bytes, rem);
        rem -= b.vram_decode_scratch_bytes;
        b.vram_prefill_scratch_bytes = 0ull;
        b.vram_expert_residency_bytes = 0ull;
        b.vram_expert_slots = 0ull;
    } else {
        b.vram_fixed_weights_bytes = req.vram_fixed_weights_bytes;
        b.vram_kv_cache_bytes = req.vram_kv_cache_bytes;
        b.vram_decode_scratch_bytes = req.vram_decode_scratch_bytes;
        uint64_t rem = vram_usable - vram_mandatory;

        // Dedicated reclaimable prefill scratch tier (decoupled from decode-resident experts)
        b.vram_prefill_scratch_bytes = std::min(req.vram_prefill_scratch_bytes, rem);
        rem -= b.vram_prefill_scratch_bytes;

        // Decode-resident expert tier takes remaining VRAM up to total_experts_bytes
        uint64_t expert_vram = (req.total_experts_bytes > 0ull) ? std::min(req.total_experts_bytes, rem) : rem;
        if (req.expert_blob_bytes > 0ull) {
            b.vram_expert_slots = expert_vram / req.expert_blob_bytes;
            expert_vram = b.vram_expert_slots * req.expert_blob_bytes;
        } else {
            b.vram_expert_slots = 0ull;
        }
        b.vram_expert_residency_bytes = expert_vram;
    }

    b.vram_total_allocated_bytes = b.vram_fixed_weights_bytes + b.vram_kv_cache_bytes +
                                   b.vram_decode_scratch_bytes + b.vram_prefill_scratch_bytes +
                                   b.vram_expert_residency_bytes;
    b.vram_unallocated_slack_bytes = (b.vram_safe_cap_bytes >= b.vram_total_allocated_bytes)
                                         ? (b.vram_safe_cap_bytes - b.vram_total_allocated_bytes)
                                         : 0ull;

    // ---- 2. Solve DDR5 RAM partition (strictly <= host_ram_effective_bytes - os_headroom) ----
    b.ram_os_headroom_bytes = std::min(req.ram_os_headroom_bytes, b.host_ram_effective_bytes);
    const uint64_t ram_usable = b.host_ram_effective_bytes - b.ram_os_headroom_bytes;
    const uint64_t ram_mandatory = unified_budget_detail::sat_add_u64(req.ram_kv_overflow_bytes, req.ram_pinned_staging_bytes);

    uint64_t ram_rem = 0ull;
    if (ram_mandatory > ram_usable) {
        b.ram_overcommit = true;
        uint64_t r = ram_usable;
        b.ram_kv_cache_bytes = std::min(req.ram_kv_overflow_bytes, r);
        r -= b.ram_kv_cache_bytes;
        b.ram_pinned_staging_bytes = std::min(req.ram_pinned_staging_bytes, r);
        ram_rem = 0ull;
    } else {
        b.ram_kv_cache_bytes = req.ram_kv_overflow_bytes;
        b.ram_pinned_staging_bytes = req.ram_pinned_staging_bytes;
        ram_rem = ram_usable - ram_mandatory;
    }

    // Non-VRAM experts must stay in DDR5 RAM to guarantee 0-SSD unintended spill.
    const uint64_t cold_experts_needed = (req.total_experts_bytes > b.vram_expert_residency_bytes)
                                             ? (req.total_experts_bytes - b.vram_expert_residency_bytes)
                                             : 0ull;
    b.ram_expert_staging_bytes = std::min(cold_experts_needed, ram_rem);
    ram_rem -= b.ram_expert_staging_bytes;
    b.unintended_ssd_spill_bytes = cold_experts_needed - b.ram_expert_staging_bytes;

    // PLE Q8_0 residency in remaining DDR5 RAM; overflow is intentional direct-IO when allowed.
    b.ram_ple_residency_bytes = std::min(req.ram_ple_table_bytes, ram_rem);
    ram_rem -= b.ram_ple_residency_bytes;
    const uint64_t ple_shortfall = req.ram_ple_table_bytes - b.ram_ple_residency_bytes;
    if (ple_shortfall > 0ull) {
        if (req.allow_intentional_ple_direct_io) {
            b.intentional_ple_direct_io_bytes = ple_shortfall;
        } else {
            b.unintended_ssd_spill_bytes = unified_budget_detail::sat_add_u64(b.unintended_ssd_spill_bytes, ple_shortfall);
        }
    }

    b.ram_total_allocated_bytes = b.ram_kv_cache_bytes + b.ram_pinned_staging_bytes +
                                  b.ram_expert_staging_bytes + b.ram_ple_residency_bytes;
    b.ram_unallocated_slack_bytes = (b.host_ram_effective_bytes >= b.ram_total_allocated_bytes)
                                        ? (b.host_ram_effective_bytes - b.ram_total_allocated_bytes)
                                        : 0ull;

    b.zero_ssd_spill_ok = !b.vram_overcommit && !b.ram_overcommit && (b.unintended_ssd_spill_bytes == 0ull);
    b.valid = b.zero_ssd_spill_ok &&
              (b.vram_total_allocated_bytes <= b.vram_safe_cap_bytes) &&
              (b.ram_total_allocated_bytes <= b.host_ram_effective_bytes);
    return b;
}

} // namespace strata::core
