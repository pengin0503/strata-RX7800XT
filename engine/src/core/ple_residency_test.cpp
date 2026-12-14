#include "strata/core/ple_residency.hpp"
#include "strata/core/ple_mall_joint_prefetch.hpp"
#include "strata/core/resident_ram_copy.hpp"
#include "strata/core/rdna3_infinity_cache_expert_pin.hpp"
#include "strata/core/mtp_expert_prefetch.hpp"
#include <array>
#include <atomic>
#include <cstring>
#include <thread>
#include <vector>

#include <cstdio>
#include <cstdlib>
#include <limits>

using namespace strata::core;
namespace {
int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}
constexpr uint64_t GiB = 1ull << 30;
}

int main() {
    const uint64_t table = 26ull * GiB + 870ull * (1ull << 20);   // IQ3_S's table, 26.8 GiB
    const uint64_t arena = 51ull * GiB + 100ull * (1ull << 20);   // IQ3_S's 51.1 GiB of experts
    // the owner PC, 2026-10-26: 45.2 GiB available when the table is opened, 63 GiB total.  The 0.2.7 first policy
    // (table + 8 GiB) admitted it and the expert load then failed with error 1453.  Not admitted now.
    check(!ple_resident_admit(45ull * GiB + (1ull << 28), table, arena, 8 * GiB), "64 GB PC with the IQ3_S arena: not admitted");
    check(!ple_resident_admit(40ull * GiB, table, arena, 8 * GiB), "40 GiB: not admitted");
    // STRATA_DEFAULTS=026: the policy does not run (v0.2.6 had none); an explicit STRATA_PLE_AUTO_RAM wins either way
    check(ple_auto_ram_allowed(nullptr, false), "policy on by default");
    check(!ple_auto_ram_allowed(nullptr, true), "policy off under STRATA_DEFAULTS=026");
    check(ple_auto_ram_allowed("1", true), "STRATA_PLE_AUTO_RAM=1 wins over 026");
    check(!ple_auto_ram_allowed("0", false), "STRATA_PLE_AUTO_RAM=0 is the old off switch");
    check(!ple_auto_ram_allowed("0", true), "STRATA_PLE_AUTO_RAM=0 under 026");
    // a PC that holds the table, the arena and 8 GiB
    check(ple_resident_admit(table + arena + 8 * GiB, table, arena, 8 * GiB), "exactly table + arena + headroom is admitted");
    check(!ple_resident_admit(table + arena + 8 * GiB - 1, table, arena, 8 * GiB), "one byte below is not");
    check(ple_resident_admit(240ull * GiB, table, arena, 8 * GiB), "a 256 GB box: admitted");
    // a smaller model's arena on a mid PC (Q2_0: 34 GiB arena): 26.8 + 34 + 8 = 68.8
    check(ple_resident_admit(80ull * GiB, table, 34ull * GiB, 8 * GiB), "Q2_0 on 96 GB: admitted");
    check(!ple_resident_admit(60ull * GiB, table, 34ull * GiB, 8 * GiB), "Q2_0 with 60 GiB available: not admitted");
    // unknowns fail closed
    check(!ple_resident_admit({}, table, arena, 8 * GiB), "unknown telemetry");
    check(!ple_resident_admit(240ull * GiB, 0, arena, 8 * GiB), "unknown table size");
    check(!ple_resident_admit(240ull * GiB, table, 0, 8 * GiB), "unknown arena size");
    check(!ple_resident_admit(std::numeric_limits<uint64_t>::max(), table, std::numeric_limits<uint64_t>::max(), 8 * GiB),
          "sizes cannot overflow");
    check(!ple_resident_admit(0, table, arena, 0), "zero available");
    // #4518: after the load, does the table's lock leave the automatic conversation cache no room?  (min free 2560 MiB, cache 40% of the
    // rest, 8192 MiB at most, 1024 MiB at least)
    {
        const int64_t floor_mib = 2560;
        check(!ple_lock_blocks_cache(std::nullopt, table, floor_mib), "unknown telemetry: leave the lock");
        check(!ple_lock_blocks_cache(40ull * GiB, 0, floor_mib), "unknown table size: leave the lock");
        check(ple_lock_blocks_cache(4ull * GiB, table, floor_mib), "the reporter: 4 GiB left with the table locked (cache off), 30 GiB without");
        check(ple_lock_blocks_cache(10ull * GiB, table, floor_mib), "10 GiB left: cache 1.9 GiB with the lock, 8 GiB without");
        check(!ple_lock_blocks_cache(40ull * GiB, table, floor_mib), "40 GiB left: the cache is already at its 8 GiB cap");
        check(!ple_lock_blocks_cache(23ull * GiB, table, floor_mib), "23 GiB: the cap is just reached with the lock");
        check(ple_lock_blocks_cache(22ull * GiB, table, floor_mib), "22 GiB: the lock costs the cache some of its 8 GiB");
        check(!ple_lock_blocks_cache(1ull * GiB, 1ull << 20, floor_mib), "a tiny table cannot make a cache");
        check(!ple_lock_blocks_cache(std::numeric_limits<uint64_t>::max(), table, floor_mib), "no overflow");
    }
    // #4846 (owner 11-01): RAM still short at the arena after the wait and the give-back: the --mmap-experts source, never a refusal,
    // never registering anyway.  A hand-set --ple-io ram or a shared arena file is respected (warn only).
    {
        const uint64_t need = arena + (1ull << 20);   // the arena and one blob
        const uint64_t none = std::numeric_limits<uint64_t>::max();   // no cgroup limit
        check(arena_ram_verdict(need, need, none, true) == ArenaRamVerdict::Load, "RAM exactly there: load");
        check(arena_ram_verdict(need, 240ull * GiB, none, true) == ArenaRamVerdict::Load, "plenty: load");
        check(arena_ram_verdict(need, need - 1, none, true) == ArenaRamVerdict::FallBack, "one byte short: file source");
        check(arena_ram_verdict(need, 20ull * GiB, none, true) == ArenaRamVerdict::FallBack, "20 GiB of 51: file source");
        check(arena_ram_verdict(need, 20ull * GiB, none, false) == ArenaRamVerdict::Warn, "20 GiB of 51, fixed by hand: warn only");
        check(arena_ram_verdict(need, 240ull * GiB, 30ull * GiB, true) == ArenaRamVerdict::FallBack, "a 30 GiB container limit: file source, not a refusal");
        check(arena_ram_verdict(need, 240ull * GiB, 30ull * GiB, false) == ArenaRamVerdict::Refuse, "a 30 GiB container limit, fixed by hand: as before");
        check(arena_ram_verdict(need, 240ull * GiB, need, true) == ArenaRamVerdict::Load, "a limit of exactly the arena: load");
        check(arena_ram_verdict(0, 0, 0, true) == ArenaRamVerdict::Load, "an unpriced arena loads");
        check(arena_ram_fallback_allowed(nullptr, false, false), "fallback on by default");
        check(!arena_ram_fallback_allowed(nullptr, true, false), "a hand-set --ple-io ram is kept");
        check(!arena_ram_fallback_allowed(nullptr, false, true), "a shared arena file is kept");
        check(!arena_ram_fallback_allowed("0", false, false), "STRATA_ARENA_RAM_FALLBACK=0 is the old behaviour");
        check(arena_ram_fallback_allowed("1", false, false), "STRATA_ARENA_RAM_FALLBACK=1");
        check(arena_ram_fallback_allowed("", false, false), "an empty value is unset");
        check(!arena_ram_fallback_allowed("1", true, false), "the user's --ple-io ram wins over the env value");
    }
    // #5327: a shortfall the kernel can serve by dropping the box's own file cache loads through it (0.1.55's
    // warn-and-proceed), one it cannot (anonymous RAM: #4051's host) keeps the #4846 fallback
    {
        const uint64_t need = 31ull * GiB + 687000000ull;   // the reporter's Q2_0 arena: 31.64 GiB
        check(arena_shortfall_served_by_file_cache(need, 1ull * GiB, 38ull * GiB),
              "12.9 GiB available, the model's files hot in the cache: load through the file cache");
        check(!arena_shortfall_served_by_file_cache(need, 300ull << 20, 6ull * GiB),
              "#4051's host: an exiting engine's anonymous RAM is not the cache: keep the fallback");
        check(arena_shortfall_served_by_file_cache(need, need, 0), "free pages alone cover it");
        check(!arena_shortfall_served_by_file_cache(need, 0, need - 1), "one byte short even with the cache");
        check(!arena_shortfall_served_by_file_cache(0, 0, 0), "an unpriced arena is not this decision");
        check(arena_shortfall_served_by_file_cache(std::numeric_limits<uint64_t>::max(), 5, std::numeric_limits<uint64_t>::max()),
              "no overflow");
        check(arena_shortfall_served_by_file_cache(need, 1ull * GiB, 6ull * GiB, 32ull * GiB),
              "a reserved hugetlb pool that holds the whole arena: load");
        check(!arena_shortfall_served_by_file_cache(need, 1ull * GiB, 6ull * GiB, need - 1),
              "a pool one page short serves none of it (MAP_HUGETLB is all-or-nothing): keep the fallback");
        uint64_t free_b = 1, drop_b = 1, huge_b = 1;
        check(meminfo_free_and_droppable(
                  "MemTotal:       1000 kB\nMemFree:          10 kB\nMemAvailable:    100 kB\nBuffers:           5 kB\n"
                  "Cached:         400 kB\nSwapCached:       0 kB\nActive(file):   200 kB\nDirty:            2 kB\n"
                  "Shmem:          30 kB\nSReclaimable:    15 kB\nHugePages_Total: 16384\nHugePages_Free:  16384\n"
                  "Hugepagesize:    2048 kB\n",
                  free_b, drop_b, &huge_b) && free_b == 10 * 1024 && drop_b == (400 + 5 + 15 - 30 - 2) * 1024 &&
                  huge_b == 16384ull * 2048 * 1024,
              "free, droppable and huge pages parsed (Shmem and Dirty are not droppable)");
        check(meminfo_free_and_droppable("MemFree: 1 kB\nCached: 2 kB\n", free_b, drop_b) && free_b == 1024 && drop_b == 2 * 1024,
              "Buffers/SReclaimable/Shmem/Dirty are optional");
        check(!meminfo_free_and_droppable("MemFree: 1 kB\n", free_b, drop_b), "no Cached line: unknown, no credit");
        check(!meminfo_free_and_droppable("Cached: 1 kB\n", free_b, drop_b), "no MemFree line: unknown, no credit");
        // the loopholes a review of #5531 found: locked file pages (the PLE table's mlock) sit in Cached but the kernel cannot
        // drop them (MemAvailable leaves them out); reserved huge pages are counted free but spoken for; only a 2 MiB pool
        // is the arena's pool
        check(meminfo_free_and_droppable("MemFree: 10 kB\nCached: 4000 kB\nBuffers: 5 kB\nMlocked: 3000 kB\nDirty: 2 kB\nShmem: 30 kB\n",
                                         free_b, drop_b) &&
                  drop_b == (4000 + 5 - 30 - 2 - 3000) * 1024,
              "Mlocked pages are not droppable");
        check(meminfo_free_and_droppable("MemFree: 1 kB\nCached: 100 kB\nMlocked: 5000 kB\n", free_b, drop_b) && drop_b == 0,
              "Mlocked above the cache floors at 0");
        check(meminfo_free_and_droppable("MemFree: 1 kB\nCached: 1 kB\nHugePages_Free: 16384\nHugePages_Rsvd: 16000\nHugepagesize: 2048 kB\n",
                                         free_b, drop_b, &huge_b) &&
                  huge_b == 384ull * 2048 * 1024,
              "reserved huge pages are not free for the arena");
        check(meminfo_free_and_droppable("MemFree: 1 kB\nCached: 1 kB\nHugePages_Free: 16\nHugePages_Rsvd: 20\nHugepagesize: 2048 kB\n",
                                         free_b, drop_b, &huge_b) &&
                  huge_b == 0,
              "more reserved than free: none");
        check(meminfo_free_and_droppable("MemFree: 1 kB\nCached: 1 kB\nHugePages_Free: 64\nHugepagesize: 1048576 kB\n",
                                         free_b, drop_b, &huge_b) &&
                  huge_b == 0,
              "a 1 GiB default pool is not the 2 MiB pool the arena maps");
        // #4051's other shape: an engine still exiting holds the PLE table mlocked.  Cached has it, MemAvailable does not.
        {
            const uint64_t need_x = 47ull * GiB;
            check(meminfo_free_and_droppable("MemFree: " + std::to_string(2 * GiB / 1024) + " kB\nCached: " + std::to_string(55 * GiB / 1024) +
                                             " kB\nMlocked: " + std::to_string(27 * GiB / 1024) + " kB\n",
                                             free_b, drop_b) &&
                      !arena_shortfall_served_by_file_cache(need_x, free_b, drop_b),
                  "a locked PLE table in the cache does not serve the arena: keep the fallback");
        }
    }
    // --ram-keep-gib W (R5070): ONE setting for both RAM decisions at the start.  The arena is used only if W GiB stay available after it;
    // otherwise the RAM copy leaves max(W, the safety headroom: 8 GiB Windows, 4 GiB elsewhere), unless STRATA_RESIDENT_HEADROOM_GIB is set.
    {
        const uint64_t need = 46ull * GiB + 860ull * (1ull << 20) + 2660000ull;   // IQ3_S: 46.84 GiB of experts and the spare blob
        const uint64_t none = std::numeric_limits<uint64_t>::max();
        const uint64_t win = fallback_safety_headroom(true), lin = fallback_safety_headroom(false);
        check(win == 8 * GiB && lin == 4 * GiB, "safety headroom: 8 GiB Windows, 4 GiB elsewhere");
        check(ram_keep_from_gib(0.0) == 0 && ram_keep_from_gib(-3.0) == 0 && ram_keep_from_gib(8.0) == 8 * GiB, "W in GiB");
        check(ram_keep_from_gib(1e9) == kRamKeepMax, "a typo cannot ask for more than 1 TiB");
        check(arena_need_with_keep(need, 0) == need && arena_need_with_keep(need, 8 * GiB) == need + 8 * GiB, "need plus W");
        check(arena_need_with_keep(none - 5, 100) == none, "need plus W cannot overflow");
        // W = 0 is the behaviour before the setting: the arena exactly when arena_ram_verdict says Load, the copy leaves the safety headroom
        const double frees[] = {10.0, 24.0, 30.0, 36.0, 40.0, 44.6, 46.5, 48.0, 48.9, 49.1, 50.0, 54.9, 60.0, 100.0};
        for (const double f : frees) {
            const uint64_t avail = (uint64_t) (f * (double) GiB);
            for (const uint64_t safety : {win, lin}) {
                const RamKeepPlan p0 = ram_keep_plan(need, avail, 0, std::nullopt, safety);
                check(p0.arena == (arena_ram_verdict(need, avail, none, true) == ArenaRamVerdict::Load), "W=0: the arena whenever it fits, as before");
                check(p0.headroom == safety, "W=0: the safety headroom");
                check(p0.budget == (p0.arena ? 0 : (avail > safety + GiB ? avail - safety : 0)), "W=0: the budget is what is available less the safety headroom");
                uint64_t prev_budget = none;
                bool prev_arena = true;
                for (const uint64_t w : {0ull, 5ull * GiB, 7ull * GiB, 8ull * GiB, 16ull * GiB}) {
                    const RamKeepPlan p = ram_keep_plan(need, avail, w, std::nullopt, safety);
                    check(p.arena == (avail >= need + w), "the arena only if W GiB stay available after it");
                    if (p.arena) check(avail - need >= w, "an arena start leaves at least W free");
                    check(p.headroom == (w > safety ? w : safety), "the headroom is max(W, safety)");
                    if (!p.arena && p.budget > 0) check(avail - p.budget >= p.headroom, "a RAM copy leaves at least the headroom free");
                    check(!p.arena || prev_arena, "a larger W never turns the fallback into the arena");
                    check(p.budget <= prev_budget || prev_arena, "a larger W never grows the copy");
                    prev_arena = p.arena;
                    prev_budget = p.arena ? none : p.budget;
                }
                // the environment variable wins over both W and the safety headroom, even when smaller
                const RamKeepPlan e = ram_keep_plan(need, avail, 8 * GiB, std::optional<uint64_t>(2 * GiB), safety);
                check(e.headroom == 2 * GiB, "STRATA_RESIDENT_HEADROOM_GIB still wins");
                check(e.arena == (avail >= need + 8 * GiB), "the environment does not move the arena decision");
            }
        }
        // the owner's PC (63.1 GB, 12 GB card, IQ3_S): 48.9 GiB free at the start
        const uint64_t f489 = (uint64_t) (48.9 * (double) GiB), f446 = (uint64_t) (44.6 * (double) GiB);
        check(ram_keep_plan(need, f489, 0, std::nullopt, win).arena, "48.9 GiB free, W=0: the arena");
        check(!ram_keep_plan(need, f489, 8 * GiB, std::nullopt, win).arena, "48.9 GiB free, W=8: not the arena (2 GiB left)");
        const RamKeepPlan w8 = ram_keep_plan(need, f489, 8 * GiB, std::nullopt, win);
        check(w8.headroom == 8 * GiB && w8.budget > 39 * GiB && w8.budget < 41 * GiB, "48.9 GiB free, W=8: a 40.9 GiB RAM copy, 8 GiB left");
        const RamKeepPlan w5 = ram_keep_plan(need, f489, 5 * GiB, std::nullopt, win);
        check(!w5.arena && w5.headroom == 8 * GiB, "48.9 GiB free, W=5 on Windows: 48.9 < 46.8 + 5, so the copy, and the safety headroom of 8 GiB wins over 5");
        check(ram_keep_plan(need, f489, 5 * GiB, std::nullopt, lin).headroom == 5 * GiB, "W=5 on Linux: the copy leaves 5 GiB");
        check(!ram_keep_plan(need, f446, 0, std::nullopt, win).arena && ram_keep_plan(need, f446, 0, std::nullopt, win).budget > 36 * GiB,
              "44.6 GiB free, W=0: the fallback with a 36.6 GiB copy");
    }
    // A HARD memory limit just above the arena (R5070, found on l620: a 49 GiB cgroup limit, the 46.84 GiB arena chosen, the engine killed by the
    // cgroup OOM killer at the start).  With the fallback allowed the arena needs its headroom under the limit too.
    {
        const uint64_t need = 46ull * GiB + 860ull * (1ull << 20) + 2660000ull;   // IQ3_S: 46.84 GiB of experts and the spare blob
        const uint64_t head4 = 4 * GiB, head8 = 8 * GiB;
        auto verdict = [&](uint64_t limit, uint64_t keep, uint64_t headroom, bool fallback) {
            return arena_ram_verdict(arena_hard_limit_need(need, keep, headroom, fallback), ~uint64_t{0}, limit, fallback);
        };
        check(arena_hard_limit_need(need, 0, head4, true) == need + head4, "fallback allowed: the arena needs its headroom under the limit");
        check(arena_hard_limit_need(need, 8 * GiB, head4, true) == need + 8 * GiB, "the RAM to keep counts when it is larger than the headroom");
        check(arena_hard_limit_need(need, 0, head4, false) == need, "fallback not allowed: the comparison stays as it was");
        check(arena_hard_limit_need(need, 8 * GiB, head4, false) == need + 8 * GiB, "fallback not allowed: the RAM to keep is still asked");
        check(verdict(49ull * GiB, 0, head4, true) == ArenaRamVerdict::FallBack, "49 GiB limit, 4 GiB headroom: the copy, not an arena that the OOM killer ends");
        check(verdict(49ull * GiB, 0, head8, true) == ArenaRamVerdict::FallBack, "49 GiB limit, 8 GiB headroom (Windows): the copy");
        check(verdict(51ull * GiB, 0, head4, true) == ArenaRamVerdict::Load, "51 GiB limit, 4 GiB headroom: the arena");
        check(verdict(need + head4, 0, head4, true) == ArenaRamVerdict::Load, "a limit of exactly arena + headroom: the arena");
        check(verdict(need + head4 - 1, 0, head4, true) == ArenaRamVerdict::FallBack, "one byte under: the copy");
        check(verdict(need - 1, 0, head4, true) == ArenaRamVerdict::FallBack, "a limit under the arena: the copy, as before");
        check(verdict(49ull * GiB, 0, head4, false) == ArenaRamVerdict::Load, "fallback not allowed, 49 GiB limit: as before (no new refusal)");
        check(verdict(45ull * GiB, 0, head4, false) == ArenaRamVerdict::Refuse, "fallback not allowed, limit under the arena: refused as before");
        check(verdict(60ull * GiB, 8 * GiB, head4, true) == ArenaRamVerdict::Load, "60 GiB limit, 8 GiB to keep: the arena");
        check(verdict(54ull * GiB, 8 * GiB, head4, true) == ArenaRamVerdict::FallBack, "54 GiB limit, 8 GiB to keep: the copy");
        check(verdict(std::numeric_limits<uint64_t>::max(), 0, head4, true) == ArenaRamVerdict::Load, "no limit: the arena");
    }
    // ========================================================================
    // Roadmap #13: Dynamic getenv switches, RAM-first Q8_0 LRU-2 cache,
    // bounded predictive MTP prefetch queue, zero-bounce direct-IO planner,
    // and coordinated <= 52 MiB MALL joint prefetch.
    // ========================================================================
    {
        auto set_env = [](const char* k, const char* v) {
#if defined(_WIN32)
            _putenv_s(k, v ? v : "");
#else
            if (v == nullptr) unsetenv(k);
            else setenv(k, v, 1);
#endif
        };

        // 1. Dynamic getenv switches (never static-const cached, never presence-only)
        set_env(kEnvPlePredictivePrefetch, nullptr);
        check(!ple_predictive_prefetch_enabled(), "STRATA_PLE_PREDICTIVE_PREFETCH default OFF");
        set_env(kEnvPlePredictivePrefetch, "");
        check(!ple_predictive_prefetch_enabled(), "empty string is OFF");
        set_env(kEnvPlePredictivePrefetch, "0");
        check(!ple_predictive_prefetch_enabled(), "0 is OFF");
        set_env(kEnvPlePredictivePrefetch, "true");
        check(!ple_predictive_prefetch_enabled(), "true is OFF (exact '1' only)");
        set_env(kEnvPlePredictivePrefetch, "10");
        check(!ple_predictive_prefetch_enabled(), "10 is OFF (exact '1' only)");
        set_env(kEnvPlePredictivePrefetch, "1");
        check(ple_predictive_prefetch_enabled(), "exact '1' turns ON");
        set_env(kEnvPlePredictivePrefetch, "0");
        check(!ple_predictive_prefetch_enabled(), "dynamically turns OFF again (not cached)");
        set_env(kEnvPlePredictivePrefetch, "1");
        check(ple_predictive_prefetch_enabled(), "dynamically turns ON again");

        set_env(kEnvPleQueueDepth, nullptr);
        check(ple_predictive_queue_depth() == kPleDefaultQueueDepth, "default queue depth 32");
        set_env(kEnvPleQueueDepth, "0");
        check(ple_predictive_queue_depth() == kPleDefaultQueueDepth, "0 falls back to default");
        set_env(kEnvPleQueueDepth, "-4");
        check(ple_predictive_queue_depth() == kPleDefaultQueueDepth, "negative falls back to default");
        set_env(kEnvPleQueueDepth, "abc");
        check(ple_predictive_queue_depth() == kPleDefaultQueueDepth, "malformed falls back to default");
        set_env(kEnvPleQueueDepth, "48");
        check(ple_predictive_queue_depth() == 48u, "valid queue depth 48");
        set_env(kEnvPleQueueDepth, "9999");
        check(ple_predictive_queue_depth() == kPleMaxQueueDepth, "clamped to max queue depth 256");

        set_env(kEnvPleRamCacheMib, nullptr);
        check(ple_ram_cache_mib() == kPleDefaultRamCacheMib, "default RAM cache 512 MiB");
        set_env(kEnvPleRamCacheMib, "0");
        check(ple_ram_cache_mib() == 0ull, "0 explicitly disables RAM cache");
        check(ple_ram_cache_budget_bytes(32ull * GiB, 20ull * GiB, 4ull * GiB) == 0ull, "disabled budget is 0");
        set_env(kEnvPleRamCacheMib, "-10");
        check(ple_ram_cache_mib() == kPleDefaultRamCacheMib, "negative falls back to default");
        set_env(kEnvPleRamCacheMib, "bad");
        check(ple_ram_cache_mib() == kPleDefaultRamCacheMib, "malformed falls back to default");
        set_env(kEnvPleRamCacheMib, "1024");
        check(ple_ram_cache_mib() == 1024ull, "valid RAM cache 1024 MiB");
        // Respects DDR5 headroom + expert arena so host never swaps (0-SSD PASS)
        check(ple_ram_cache_budget_bytes(32ull * GiB, 20ull * GiB, 4ull * GiB) == 1024ull * kPleMiB,
              "32 GiB RAM with 20 GiB arena + 4 GiB headroom fits 1024 MiB cache");
        check(ple_ram_cache_budget_bytes(24ull * GiB + 256ull * kPleMiB, 20ull * GiB, 4ull * GiB) == 256ull * kPleMiB,
              "tight DDR5 headroom clamps RAM cache to remaining 256 MiB");
        check(ple_ram_cache_budget_bytes(24ull * GiB, 20ull * GiB, 4ull * GiB) == 0ull,
              "zero spare DDR5 headroom yields 0 cache (no swap)");
        set_env(kEnvPleRamCacheMib, "99999");
        check(ple_ram_cache_mib() == kPleMaxRamCacheMib, "clamped to max 8192 MiB");

        // 2. RAM-first hot-token PLE Q8_0 cache (exact KLD=0 parity + LRU-2 frequency-weighted admission)
        {
            // Capacity for 4 exact 170-byte Q8_0 head rows.
            PleHotTokenCache cache(4ull * kPleQ8_0HeadRowBytes, kPleQ8_0HeadRowBytes);
            auto make_q8_row = [](uint8_t tag) {
                std::array<uint8_t, kPleQ8_0HeadRowBytes> row{};
                for (size_t i = 0; i < row.size(); ++i) row[i] = static_cast<uint8_t>((tag * 31u + i * 7u) & 0xFFu);
                return row;
            };
            const auto row_ja1 = make_q8_row(11);
            const auto row_ja2 = make_q8_row(22);
            const auto row_code = make_q8_row(33);
            const auto row_punct = make_q8_row(44);
            check(cache.admit(1001, row_ja1.data(), PleTokenClass::Japanese), "admit JA token 1");
            check(cache.admit(1002, row_ja2.data(), PleTokenClass::Japanese), "admit JA token 2");
            check(cache.admit(2001, row_code.data(), PleTokenClass::Code), "admit code token");
            check(cache.admit(3001, row_punct.data(), PleTokenClass::Punctuation), "admit punct token");

            // Exact bit-for-bit Q8_0 parity (KLD = 0)
            std::array<uint8_t, kPleQ8_0HeadRowBytes> out{};
            check(cache.lookup(1001, out.data()) && std::memcmp(out.data(), row_ja1.data(), out.size()) == 0,
                  "JA token 1 exact Q8_0 parity");
            check(cache.lookup(2001, out.data()) && std::memcmp(out.data(), row_code.data(), out.size()) == 0,
                  "code token exact Q8_0 parity");
            const uint8_t* view = nullptr;
            check(cache.lookup_view(3001, view) && view != nullptr &&
                      std::memcmp(view, row_punct.data(), row_punct.size()) == 0,
                  "zero-copy lookup_view exact Q8_0 parity");

            // Flood with cold one-hit-wonder Normal tokens: must be rejected so hot JA/code/punct stay resident
            for (uint64_t cold = 9000; cold < 9020; ++cold) {
                const auto cold_row = make_q8_row(static_cast<uint8_t>(cold & 0xFFu));
                check(!cache.admit(cold, cold_row.data(), PleTokenClass::Normal),
                      "cold one-hit-wonder rejected over hot JA/code/punct");
            }
            check(cache.contains(1001) && cache.contains(1002) && cache.contains(2001) && cache.contains(3001),
                  "all hot JA/code/punct tokens survived cold scan");
            const auto st = cache.stats();
            check(st.rejected_cold == 20ull, "20 cold admissions rejected");
            check(st.resident_bytes <= st.budget_bytes, "strict DDR5 budget cap");
            check(st.resident_entries == 4u, "4 resident entries");

            // A token seen repeatedly (LRU-2 warm) earns admission and evicts weakest resident entry
            const auto warm_row = make_q8_row(77);
            check(!cache.lookup(5555, out.data()), "first lookup miss records history");
            check(!cache.lookup(5555, out.data()), "second lookup miss establishes LRU-2 recency");
            check(cache.admit(5555, warm_row.data(), PleTokenClass::Japanese), "warm JA token admitted");
            check(cache.lookup(5555, out.data()) && std::memcmp(out.data(), warm_row.data(), out.size()) == 0,
                  "warm JA token exact Q8_0 parity after admission");
            check(cache.stats().evictions == 1ull, "exactly 1 eviction");

            // Zero-budget cache disables cleanly
            PleHotTokenCache zero_cache(0, kPleQ8_0HeadRowBytes);
            check(!zero_cache.admit(1, row_ja1.data()), "zero-budget cache rejects admit");
            check(!zero_cache.lookup(1, out.data()), "zero-budget cache misses");
            check(zero_cache.stats().max_entries == 0u && zero_cache.stats().resident_bytes == 0ull,
                  "zero-budget stats clean");
        }

        // 3. Bounded-queue-depth predictive async direct-IO prefetch queue for MTP draft tokens
        {
            PleHotTokenCache cache(8ull * kPleQ8_0HeadRowBytes, kPleQ8_0HeadRowBytes);
            std::array<uint8_t, kPleQ8_0HeadRowBytes> dummy{};
            cache.admit(10, dummy.data(), PleTokenClass::Japanese);
            cache.admit(20, dummy.data(), PleTokenClass::Code);

            PlePredictivePrefetchQueue pq(4u);
            const uint32_t draft_rows[] = {10u, 100u, 20u, 101u, 100u, 102u, 103u, 104u, 105u};
            const size_t added = pq.enqueue_draft_rows(draft_rows, 9u, &cache);
            check(added == 4u, "bounded queue admits at most max_depth=4 unique miss rows");
            const auto qs1 = pq.stats();
            check(qs1.cache_hit_skipped == 2ull, "skipped 2 RAM-cached rows (zero SSD IO)");
            check(qs1.dedup_skipped == 1ull, "deduplicated duplicate row 100");
            check(qs1.dropped_queue_full == 2ull, "dropped 2 rows past bounded queue depth");
            check(qs1.current_depth == 4u && qs1.inflight_count == 0u, "queue depth 4, inflight 0");

            std::vector<uint32_t> batch;
            check(pq.pop_dispatch_batch(batch, 2u) == 2u && batch.size() == 2u && batch[0] == 100u && batch[1] == 101u,
                  "dispatched first 2 rows in FIFO order");
            check(pq.stats().current_depth == 2u && pq.stats().inflight_count == 2u, "2 queued + 2 inflight == cap 4");
            // While 2 queued + 2 inflight == 4, new row must still be bounded
            const uint32_t extra = 200u;
            check(pq.enqueue_draft_rows(&extra, 1u, &cache) == 0u, "queue + inflight respects max_depth");
            check(pq.mark_completed(100u), "complete inflight row 100");
            check(!pq.mark_completed(999u), "unknown row completion returns false");
            check(pq.enqueue_draft_rows(&extra, 1u, &cache) == 1u, "completing frees slot for row 200");
        }

        // 4. Zero-bounce page-alignment direct-IO span planner
        {
            const DirectIoSpanPlan aligned = plan_direct_io_span(8192ull, 16384ull, 0x100000u, 4096ull);
            check(aligned.valid && aligned.zero_bounce_eligible && aligned.aligned_off == 8192ull &&
                      aligned.aligned_len == 16384ull && aligned.head_pad == 0ull && aligned.tail_pad == 0ull,
                  "4 KiB aligned offset/len/dst is zero-bounce eligible");

            const DirectIoSpanPlan unaligned_dst = plan_direct_io_span(8192ull, 16384ull, 0x100080u, 4096ull);
            check(unaligned_dst.valid && !unaligned_dst.zero_bounce_eligible && unaligned_dst.head_pad == 0ull,
                  "unaligned dst requires bounce");

            const DirectIoSpanPlan unaligned_off = plan_direct_io_span(4100ull, 500ull, 0x100000u, 4096ull);
            check(unaligned_off.valid && !unaligned_off.zero_bounce_eligible &&
                      unaligned_off.aligned_off == 4096ull && unaligned_off.aligned_len == 4096ull &&
                      unaligned_off.head_pad == 4ull && unaligned_off.tail_pad == 3592ull,
                  "unaligned offset computes exact aligned span & head/tail padding");

            check(!plan_direct_io_span(0, 0, 0x1000u, 4096ull).valid, "zero length invalid");
            check(!plan_direct_io_span(0, 4096ull, 0x1000u, 3000ull).valid, "non-pow2 align invalid");
            check(!plan_direct_io_span(UINT64_MAX - 10ull, 100ull, 0x1000u, 4096ull).valid, "overflow invalid");
        }

        // 5. Coordinated <= 52 MiB MALL joint prefetch with MTP draft tokens + RAM cache hits
        {
            set_env(kEnvPlePredictivePrefetch, "1");
            set_env(kEnvPleQueueDepth, "8");
            set_env(kEnvPleRamCacheMib, "512");

            PleMallJointPrefetchPlanner planner(PleMallPlannerConfig::for_rx7800xt());
            PleMallLayerRequest req;
            req.layer_index = 1u;
            req.ple_row_bytes = ple_row_bytes_for_dim(2560u, PleQuantFormat::Q8_0);  // 80 blocks * 34 B = 2720 B
            check(req.ple_row_bytes == kPleQ8_0TokenBytes, "Q8_0 16-head token row is 2720 B");
            req.layer_l_tokens = {10u, 20u, 10u};
            req.layer_l1_prefetch_tokens = {20u, 30u};
            // MTP draft tokens: 10 & 20 already covered, 12 new unique tokens -> bounded to queue depth 8
            req.mtp_draft_tokens = {10u, 20u, 101u, 102u, 103u, 104u, 105u, 106u, 107u, 108u, 109u, 110u};
            req.ram_cache_hit_tokens = 6u;
            req.layer_l1_experts = {
                {1u, 16ull << 20, 0.95, true},
                {2u, 16ull << 20, 0.90, false},
                {3u, 16ull << 20, 0.85, false},
                {4u, 16ull << 20, 0.80, false},  // 64 MiB > 52 MiB cap -> spills to DDR5, never SSD
            };
            req.layer_l_compute_us = 180.0;

            const auto plan = planner.plan(req);
            check(plan.predictive_prefetch_env_enabled, "plan reflects STRATA_PLE_PREDICTIVE_PREFETCH=1");
            check(plan.effective_queue_depth == 8u, "plan reflects STRATA_PLE_QUEUE_DEPTH=8");
            check(plan.effective_ram_cache_mib == 512ull, "plan reflects STRATA_PLE_RAM_CACHE_MIB=512");
            check(plan.mtp_draft_dedup.unique_token_count == 8u, "MTP draft bounded to queue depth 8 & deduped");
            check(plan.pinned_mtp_draft_ple_bytes == 8ull * kPleQ8_0TokenBytes, "MTP draft PLE pinned in MALL");
            check(plan.ram_cache_ple_hit_tokens == 6u, "6 RAM cache hits accounted");
            check(plan.direct_io_ple_miss_tokens == 4u, "10 total unique - 6 RAM hits = 4 direct-IO misses");
            check(plan.fits_cache_budget && plan.total_pinned_bytes <= (52ull << 20), "strict <= 52 MiB MALL cap");
            check(plan.zero_ssd_pass_verified && plan.ssd_io_bytes == 0ull, "strict 0-SSD PASS");
            check(plan.effective_spill_tier == PleMallStorageTier::HostDdr5Pinned, "spills only to DDR5");
        }

        // 6. Round-7 Adversarial Red-Team Regressions
        {
            // 6a. O_DIRECT / plan_direct_io_span must reject NULL dst_addr for zero-bounce
            const DirectIoSpanPlan null_dst = plan_direct_io_span(4096ull, 4096ull, 0u, 4096ull);
            check(null_dst.valid && !null_dst.zero_bounce_eligible, "NULL dst_addr cannot be zero-bounce eligible");

            // 6b. meminfo_free_and_droppable saturating sum on Cached + Buffers + SReclaimable
            uint64_t fb = 0, db = 0;
            const std::string huge_mem =
                "MemFree: 10 kB\nCached: 18014398509481983 kB\nBuffers: 18014398509481983 kB\n";
            check(meminfo_free_and_droppable(huge_mem, fb, db) && db == UINT64_MAX,
                  "meminfo Cached+Buffers saturates without uint64 wrap");

            // 6c. Leading whitespace & ERANGE overflow in PLE env parsers
            set_env(kEnvPleQueueDepth, " 16");
            check(ple_predictive_queue_depth() == kPleDefaultQueueDepth, "leading space queue depth falls back");
            set_env(kEnvPleQueueDepth, "99999999999999999999999999999");
            check(ple_predictive_queue_depth() == kPleMaxQueueDepth, "ERANGE positive queue depth clamps to max");
            set_env(kEnvPleRamCacheMib, " 256");
            check(ple_ram_cache_mib() == kPleDefaultRamCacheMib, "leading space RAM cache MiB falls back");
            set_env(kEnvPleRamCacheMib, "99999999999999999999999999999");
            check(ple_ram_cache_mib() == kPleMaxRamCacheMib, "ERANGE positive RAM cache MiB clamps to max");

            // 6d. Thread-safe concurrent PleHotTokenCache + PlePredictivePrefetchQueue stress test
            {
                PleHotTokenCache conc_cache(32ull * kPleQ8_0HeadRowBytes, kPleQ8_0HeadRowBytes);
                PlePredictivePrefetchQueue conc_pq(16u);
                std::atomic<bool> stop{false};
                std::thread writer([&] {
                    std::array<uint8_t, kPleQ8_0HeadRowBytes> row{};
                    for (uint64_t i = 0; i < 400; ++i) {
                        row.fill(static_cast<uint8_t>(i & 0xFFu));
                        conc_cache.admit(i % 64u, row.data(), (i & 1u) ? PleTokenClass::Japanese : PleTokenClass::Normal);
                        const uint32_t dr[2] = {static_cast<uint32_t>(i % 64u), static_cast<uint32_t>((i + 1u) % 64u)};
                        conc_pq.enqueue_draft_rows(dr, 2u, &conc_cache);
                    }
                    stop.store(true, std::memory_order_release);
                });
                std::thread reader([&] {
                    std::array<uint8_t, kPleQ8_0HeadRowBytes> out_buf{};
                    std::vector<uint32_t> batch;
                    while (!stop.load(std::memory_order_acquire)) {
                        for (uint64_t k = 0; k < 16u; ++k) (void) conc_cache.lookup(k, out_buf.data());
                        if (conc_pq.pop_dispatch_batch(batch, 4u) > 0u) {
                            for (uint32_t r : batch) (void) conc_pq.mark_completed(r);
                        }
                    }
                });
                writer.join();
                reader.join();
                const auto cst = conc_cache.stats();
                check(cst.resident_bytes <= cst.budget_bytes, "concurrent cache respects budget");
            }

            // 6e. Learned expert placement: NaN/Inf/zero-bytes + overflow sentinel + round-robin floor anti-starvation
            {
                check(align_up_cacheline_64(UINT64_MAX - 10ull) == 0ull, "align_up_cacheline_64 overflow returns 0 sentinel");
                const double nan_v = std::numeric_limits<double>::quiet_NaN();
                const double inf_v = std::numeric_limits<double>::infinity();
                check(latency_weighted_placement_utility(nan_v, 10.0, 4096u) == 0.0, "NaN prob -> 0 utility");
                check(latency_weighted_placement_utility(0.5, inf_v, 4096u) == 0.0, "Inf latency -> 0 utility");
                check(latency_weighted_placement_utility(0.5, 10.0, 0u) == 0.0, "zero bytes -> 0 utility");

                // 4 layers, per_layer_floor=2, budget fits exactly 4 experts (4 * 4096 B).
                // Round-robin floor must give EVERY layer 1 expert instead of giving layers 0-1 two each and starving 2-3!
                std::vector<ExpertPlacementCandidate> cands = {
                    {0, 0, 0.99, 100.0, 4096u}, {0, 1, 0.98, 100.0, 4096u},
                    {1, 0, 0.97, 100.0, 4096u}, {1, 1, 0.96, 100.0, 4096u},
                    {2, 0, 0.50, 50.0,  4096u}, {2, 1, 0.49, 50.0,  4096u},
                    {3, 0, 0.40, 50.0,  4096u}, {3, 1, 0.39, 50.0,  4096u},
                    {0, 2, nan_v, inf_v, 4096u}, {1, 2, 0.5, 10.0, 0u},
                };
                const auto picked = plan_learned_expert_placement(cands, 4, /*per_layer_floor=*/2, 4u * 4096u);
                check(picked.size() == 4u, "picked exactly 4 experts within budget");
                std::array<int, 4> per_layer_cnt{0, 0, 0, 0};
                for (const auto& pr : picked) per_layer_cnt[static_cast<size_t>(pr.first)]++;
                check(per_layer_cnt[0] == 1 && per_layer_cnt[1] == 1 && per_layer_cnt[2] == 1 && per_layer_cnt[3] == 1,
                      "round-robin per-layer floor prevents layer starvation under tight budget");

                // PinnedRamComplementView overflow & zero-byte safety
                PinnedRamComplementView bad_view{};
                uint8_t dummy_byte = 0;
                uint64_t dummy_off = 0;
                uint64_t dummy_sz = 0;
                bad_view.host_base = &dummy_byte;
                bad_view.offsets = &dummy_off;
                bad_view.layer_blob_bytes = &dummy_sz;
                bad_view.offset_count = 1;
                bad_view.complement_bytes = 1;
                bad_view.n_layers = 1ll << 32;
                bad_view.n_expert = 1ll << 32;
                check(!bad_view.valid(), "PinnedRamComplementView::valid catches n_layers*n_expert overflow");
                bad_view.n_layers = 1;
                bad_view.n_expert = 1;
                check(bad_view.valid() && bad_view.lookup_host(0, 0) == nullptr, "zero-byte layer blob returns nullptr");
            }

            // 6f. Rdna3InfinityCacheExpertPinPlanner unconditional <= 52 MiB MALL & <= 15360 MiB VRAM caps + anti-starvation
            {
                Rdna3MallConfig cfg;
                cfg.total_mall_bytes = 96ULL * kMiB;
                cfg.safe_pin_budget_bytes = 80ULL * kMiB;
                cfg.safe_hip_vram_cap_mib = 24576ULL;
                cfg.use_learned_placement = true;
                cfg.per_layer_residency_floor = 2u;
                Rdna3InfinityCacheExpertPinPlanner mall_planner(cfg);
                check(mall_planner.config().safe_pin_budget_bytes == kRx7800XtSafeMallPinCapBytes,
                      "MALL pin budget unconditionally capped at <= 52 MiB even for non-64 MiB total_mall_bytes");
                check(mall_planner.config().safe_hip_vram_cap_mib <= 15360ULL,
                      "HIP VRAM cap clamped to <= 15360 MiB");

                // 4 layers, 2 tensors each of 13 MiB -> 52 MiB fits 4 tensors -> every layer gets 1 (no starvation)
                std::vector<MallTensorDescriptor> tensors;
                for (uint32_t l = 0; l < 4u; ++l) {
                    tensors.push_back({l * 2u, l, TensorRole::RoutedExpert, 13ULL * kMiB, 0.9 - 0.1 * l, 50.0});
                    tensors.push_back({l * 2u + 1u, l, TensorRole::RoutedExpert, 13ULL * kMiB, 0.89 - 0.1 * l, 50.0});
                }
                const auto sum = mall_planner.plan_with_gate(tensors, true);
                check(sum.pinned_working_set_bytes <= kRx7800XtSafeMallPinCapBytes, "MALL working set <= 52 MiB");
                std::array<int, 4> lp{0, 0, 0, 0};
                for (const auto& a : sum.assignments) {
                    if (a.pinned_in_mall) lp[a.layer_id]++;
                }
                check(lp[0] == 1 && lp[1] == 1 && lp[2] == 1 && lp[3] == 1,
                      "MALL round-robin per-layer floor prevents layer starvation");
            }

            // 6g. MtpPrefetchGovernor ERANGE env cap + worst-case single-prefetch traffic cap + flat bitset
            {
                set_env(kMtpPrefetchTrafficCapEnvVar, "9999999999999999999999999999999999");
                check(mtp_prefetch_traffic_cap_bytes_from_env() == 0u, "ERANGE traffic cap rejected cleanly");
                set_env(kMtpPrefetchTrafficCapEnvVar, nullptr);

                MtpPrefetchConfig mcfg;
                mcfg.enabled = true;
                mcfg.expert_blob_bytes = 2u << 20;  // 2 MiB
                mcfg.max_wasted_bytes_per_round = 1u << 20;  // 1 MiB (< single 2 MiB expert!)
                MtpPrefetchGovernor gov(mcfg);
                gov.begin_round();
                // Even with confidence=1.0, a 2 MiB prefetch must not be scheduled when cap is 1 MiB
                const auto sched = gov.schedule({ExpertPrediction{0, 5, 1.0, 1, 50.0, 2u << 20}});
                check(sched.empty() && gov.stats().filtered_traffic_cap == 1u,
                      "traffic cap blocks single prefetch exceeding remaining waste cap even at confidence=1.0");
            }
        }

        // Clean up env vars
        set_env(kEnvPlePredictivePrefetch, nullptr);
        set_env(kEnvPleQueueDepth, nullptr);
        set_env(kEnvPleRamCacheMib, nullptr);
    }
    std::printf("ple_residency_test: %d checks passed\n", checks);
    return 0;
}
