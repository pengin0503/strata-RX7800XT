// The elastic K/V once the expert cache is known (strata/core/kv_grow_rules.hpp): pools made elastic always grow, from
// the cache's slots only when the cache can give them, else from new VRAM; a grow covers the request, never past the
// context; when the pre-loan band hits `floor`, `top` retreats into the prompt loan tail up to `kv_grow_top_cap`,
// prompt loans stay at or above `kv_lend_min_first` on the 256-token grid, and `kvg_trim` restores the tail first.
#include "strata/core/kv_grow_rules.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

using namespace strata::core;

namespace {
int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)
}  // namespace

int main() {
    // pools not elastic (no --kv-grow, or it was turned off at init): nothing to grow
    CHECK(!kv_grow_start(false, true, true, true, 9000, 128).on);
    CHECK(!kv_grow_start(false, true, true, true, 9000, 128).from_cache);
    // every condition met: grows from the cache's slots
    CHECK(kv_grow_start(true, true, true, true, 9000, 128).on);
    CHECK(kv_grow_start(true, true, true, true, 9000, 128).from_cache);
    // the refused states (6-arg default top_cap == top): pools elastic, K/V grows from new VRAM, cache gives nothing
    const KvGrowStart floor_hit = kv_grow_start(true, true, true, true, 128, 128);   // --expert-cache 100 -> 128 slots
    CHECK(floor_hit.on && !floor_hit.from_cache);
    CHECK(kv_grow_start(true, true, true, true, 0, 128).on);   // a loan that starts at slot 0
    CHECK(!kv_grow_start(true, true, true, true, 0, 128).from_cache);
    CHECK(kv_grow_start(true, false, true, true, 9000, 128).on);   // no VMM range for the cache
    CHECK(!kv_grow_start(true, false, true, true, 9000, 128).from_cache);
    CHECK(kv_grow_start(true, true, false, true, 9000, 128).on);   // no residency table
    CHECK(!kv_grow_start(true, true, false, true, 9000, 128).from_cache);
    CHECK(kv_grow_start(true, true, true, false, 9000, 128).on);   // no expert source
    CHECK(!kv_grow_start(true, true, true, false, 9000, 128).from_cache);
    CHECK(kv_grow_start(true, true, true, true, 129, 128).from_cache);   // one slot above the floor
    // with retreat enabled, top == floor still allows growing from the prompt loan tail up to top_cap
    CHECK(kv_grow_start(true, true, true, true, 128, 128, 2000).from_cache);
    CHECK(!kv_grow_start(true, true, true, true, 253, 2106, 253).from_cache);   // STRATA_KV_GROW_FLOOR == slots
    // #11426 HIP expert-cache floor (>=25%, at least 128, capped by lendable top) and free-VRAM-first need
    CHECK(kv_grow_hip_floor(1000, 1000) == 250);
    CHECK(kv_grow_hip_floor(1000, 200) == 200);
    CHECK(kv_grow_hip_floor(200, 200) == 128);
    CHECK(kv_grow_hip_floor(64, 64) == 64);
    CHECK(kv_grow_hip_floor(0, 0) == 128);
    {
        const uint64_t G = 2ull << 20;
        const uint64_t base = 960ull * 1048576ull + G;
        CHECK(kv_grow_need_from_cache(10, base, 0, G) == 10);       // free == reserve+headroom: cache must give all
        CHECK(kv_grow_need_from_cache(10, base + 3 * G, 0, G) == 7);
        CHECK(kv_grow_need_from_cache(10, base + 20 * G, 0, G) == 0);   // free VRAM covers the whole growth
        CHECK(kv_grow_need_from_cache(10, 4096ull * 1048576ull + G + 4 * G, 4096, G) == 6);
        CHECK(kv_grow_need_from_cache(10, 2048ull * 1048576ull + G + 4 * G, 4096, G) == 10);
        CHECK(kv_grow_need_from_cache(0, base + 20 * G, 0, G) == 0);
    }

    // the grow target: whole steps, covering the request, at most the context (never a smaller context)
    CHECK(kv_grow_target(20256, 8192, 131072) == 24576);
    CHECK(kv_grow_target(16384, 8192, 131072) == 16384);
    CHECK(kv_grow_target(16385, 8192, 131072) == 24576);
    CHECK(kv_grow_target(1, 8192, 131072) == 8192);
    CHECK(kv_grow_target(130000, 8192, 131072) == 131072);
    CHECK(kv_grow_target(131072 + 256, 8192, 131072) == 131072);
    for (int64_t c = 1; c <= 131072; c += 997) {
        const int64_t t = kv_grow_target(c, 8192, 131072);
        CHECK(t >= c && t <= 131072 && t % 8192 == 0);
    }
    for (int64_t c = 1; c <= 100000; c += 991) CHECK(kv_grow_target(c, 8192, 100000) >= c);
    // kvg_trim move-undo guard (upstream #8212): strictly larger tail slot + fitting occupant only
    CHECK(kv_trim_should_undo_move(1073152, 1253376, 1073152));
    CHECK(!kv_trim_should_undo_move(1073152, 1073152, 1073152));
    CHECK(!kv_trim_should_undo_move(1253376, 1122304, 1073152));
    CHECK(!kv_trim_should_undo_move(1073152, 1253376, 1122304));
    CHECK(!kv_trim_should_undo_move(1073152, 1253376, 0));
    // Phase H (#8399): kv_ensure_pick_cold_victim skips smaller-layer cold.back() corks
    {
        std::vector<KvColdCandidate> cold = {
            {-1000.0f, 10, 500, 1253376},
            {-4000.0f, 11, 501, 1253376},
            {-4500.0f, 12, 502, 1122304},
            {-5000.0f, 13, 503, 1073152},
        };
        CHECK(kv_ensure_pick_cold_victim(cold.data(), cold.size(), -2000.0f, 1253376) == 1);
        CHECK(kv_ensure_pick_cold_victim(cold.data(), cold.size(), -2000.0f, 1073152) == 3);
        CHECK(kv_ensure_pick_cold_victim(cold.data(), cold.size(), -4200.0f, 1253376) == -1);
        CHECK(kv_ensure_pick_cold_victim(cold.data(), cold.size(), -5000.0f, 1073152) == -1);
        CHECK(kv_ensure_pick_cold_victim(cold.data(), cold.size(), 1000.0f, 2097152) == -1);
        std::vector<KvColdCandidate> tied = {
            {-5000.0f, 20, 600, 1073152},
            {-5000.0f, 21, 601, 1253376},
        };
        CHECK(kv_ensure_pick_cold_victim(tied.data(), tied.size(), -1000.0f, 1073152) == 0);
        CHECK(kv_ensure_pick_cold_victim(tied.data(), tied.size(), -1000.0f, 1253376) == 1);
        CHECK(kv_ensure_pick_cold_victim(nullptr, 1, 0.0f, 1073152) == -1);
        CHECK(kv_ensure_pick_cold_victim(cold.data(), 0, 0.0f, 1073152) == -1);
        CHECK(kv_ensure_pick_cold_victim(cold.data(), cold.size(), 0.0f, 0) == -1);
        CHECK(kv_ensure_pick_cold_victim(cold.data(), cold.size(), std::numeric_limits<float>::quiet_NaN(), 1073152) == -1);
    }

    // kv_grow_top_cap: keeps min_loan_slots AND honors STRATA_KV_GROW_FLOOR total resident slots
    CHECK(kv_grow_top_cap(2106, 253, 128, 128, 80, true) == 2026);
    CHECK(kv_grow_top_cap(2106, 253, 128, 128, 80, false) == 253);      // head-alias / no-loan cannot retreat
    CHECK(kv_grow_top_cap(2106, 253, 253, 2106, 80, true) == 253);      // STRATA_KV_GROW_FLOOR == slots: 0 retreat
    CHECK(kv_grow_top_cap(2106, 253, 253, 1500, 80, true) == 859);      // 253 + (2106 - 859) == 1500 kept
    CHECK(kv_grow_top_cap(2106, 2050, 128, 128, 80, true) == 2050);     // never lowers top_init
    CHECK(kv_grow_top_cap(128, 128, 128, 128, 64, true) == 128);        // tiny cache: no room to retreat

    // kv_grow_plan_band: 12 GB scenario (2106 slots, top_init=253, floor=128, 1 slot == 1 chunk)
    {
        auto freeable_1to1 = [](int64_t lo, int64_t top) -> int64_t { return top > lo ? top - lo : 0; };
        // 30K growth (105 chunks): satisfied purely below top_init without touching prompt loan
        const KvGrowBand b30 = kv_grow_plan_band(253, 253, 2106, 128, 80, true, 105, 0, freeable_1to1);
        CHECK(b30.lo == 148 && b30.top == 253);
        // 120K growth (686 chunks): exhausts [128, 253) = 125 slots, then retreats top 253 -> 814 (561 slots)
        const KvGrowBand b120 = kv_grow_plan_band(253, 253, 2106, 128, 80, true, 686, 0, freeable_1to1);
        CHECK(b120.lo == 128 && b120.top == 814);
        CHECK(b120.top - b120.lo == 686);
        // multi-step grow: chunks in [128, 450) already unmapped, need 364 more -> top advances 450 -> 814
        auto freeable_after_450 = [](int64_t lo, int64_t top) -> int64_t {
            int64_t k = 0;
            if (lo < 128) k += 128 - lo;
            if (top > 450) k += top - 450;
            return k;
        };
        const KvGrowBand b_step2 = kv_grow_plan_band(128, 450, 2106, 128, 80, true, 364, 0, freeable_after_450);
        CHECK(b_step2.lo == 128 && b_step2.top == 814);
        // extreme demand: stops cleanly at top_cap (2026), keeping 80 tail slots for min_chunk
        const KvGrowBand b_max = kv_grow_plan_band(253, 253, 2106, 128, 80, true, 3000, 0, freeable_1to1);
        CHECK(b_max.lo == 128 && b_max.top == 2026);
        // STRATA_KV_GROW_FLOOR == 1500: keeps >= 1500 resident slots (lo=253, top<=859)
        const KvGrowBand b_fl = kv_grow_plan_band(253, 253, 2106, 1500, 80, true, 1000, 0, freeable_1to1);
        CHECK(b_fl.lo == 253 && b_fl.top == 859);
        CHECK(b_fl.lo + (2106 - b_fl.top) == 1500);
        // non-retreatable (head-alias): stops at floor=128 without advancing top
        const KvGrowBand b_no = kv_grow_plan_band(253, 253, 2106, 128, 80, false, 686, 0, freeable_1to1);
        CHECK(b_no.lo == 128 && b_no.top == 253);
    }

    // kv_lend_min_first: clamps to max(lend_keep, kv_top) strictly while [kv_lo, kv_top) is unmapped
    CHECK(kv_lend_min_first(128, false, 128, 814) == 128);
    CHECK(kv_lend_min_first(128, true, 253, 253) == 128);   // nothing unmapped yet
    CHECK(kv_lend_min_first(128, true, 128, 814) == 814);
    CHECK(kv_lend_min_first(900, true, 128, 814) == 900);   // larger lend_keep wins

    // kv_lend_fit_chunk: finds exact largest 256-aligned chunk including non-monotonic #2090 ring boundary
    {
        auto non_mono = [](int64_t c) -> int64_t {
            // Simulate #2090: chunks > 4096 use 199-slot byte-budget ring; <= 4096 use 384-slot default ring
            if (c > 4096) return 200 + (c / 256) * 60;          // 4608 -> 1280, 6656 -> 1760
            if (c >= 1024) return 450 + (c / 256) * 60;         // 4096 -> 1410 (> 4608!), 2048 -> 930
            return 40 + (c / 256) * 20;                         // 256 -> 60
        };
        CHECK(kv_lend_fit_chunk(6656, 1853, non_mono) == 6656);   // O(1) fast path when startup chunk fits
        CHECK(kv_lend_fit_chunk(6656, 1292, non_mono) == 4608);   // beats halving (3328 -> 1230 or 1536) & beats 4096!
        CHECK(kv_lend_fit_chunk(6656, 950, non_mono) == 2048);
        CHECK(kv_lend_fit_chunk(6656, 80, non_mono) == 512);      // exact fit on 256-token grid (40+2*20 == 80)
        CHECK(kv_lend_fit_chunk(6656, 75, non_mono) == 256);      // guaranteed fallback to min_chunk
        CHECK(kv_lend_fit_chunk(6656, 50, non_mono) == 0);        // nothing fits
        CHECK(kv_lend_fit_chunk(128, 80, non_mono, 128) == 128);  // sub-256 min_chunk
        CHECK(kv_lend_fit_chunk(0, 80, non_mono) == 0);
        CHECK(kv_lend_fit_chunk(512, 0, non_mono) == 0);
        auto non256_floor = [](int64_t c) -> int64_t { return c <= 300 ? 90 : 150; };
        CHECK(kv_lend_fit_chunk(512, 100, non256_floor, 300) == 300);  // non-256 min_chunk > 256
    }

    // kv_grow_trim_plan: restores retreated prompt-loan tail [c_init, c1) FIRST, then [c0, c_init)
    {
        std::vector<uint8_t> mapped(700, 1);
        for (int64_t c = 100; c < 600; ++c) mapped[(size_t) c] = 0;   // [100, 600) unmapped; c_init = 200
        auto is_mapped = [&](int64_t c) { return mapped[(size_t) c] != 0; };
        // Partial trim (150 chunks): restores ONLY tail [450, 600) so prompt loan recovers immediately
        const KvTrimRemap p1 = kv_grow_trim_plan(100, 600, 200, true, 150, is_mapped);
        CHECK(p1.top_lo == 450 && p1.top_hi == 600);
        CHECK(p1.front_lo == 0 && p1.front_hi == 0);
        // Full trim (500 chunks): restores tail [200, 600) AND front [100, 200)
        const KvTrimRemap p2 = kv_grow_trim_plan(100, 600, 200, true, 500, is_mapped);
        CHECK(p2.top_lo == 200 && p2.top_hi == 600);
        CHECK(p2.front_lo == 100 && p2.front_hi == 200);
        // Oversized spare (600 chunks, e.g. fresh chunks also freed): never overruns [c0, c1)
        const KvTrimRemap p3 = kv_grow_trim_plan(100, 600, 200, true, 600, is_mapped);
        CHECK(p3.top_lo == 200 && p3.top_hi == 600);
        CHECK(p3.front_lo == 100 && p3.front_hi == 200);
        // Non-retreated trim: preserves original front-only behavior [100, 250)
        const KvTrimRemap p4 = kv_grow_trim_plan(100, 600, 600, false, 150, is_mapped);
        CHECK(p4.top_lo == 0 && p4.top_hi == 0);
        CHECK(p4.front_lo == 100 && p4.front_hi == 250);
        // Unaligned c_init < c0 (e.g. top_init == lo): clamps split to c0
        const KvTrimRemap p5 = kv_grow_trim_plan(100, 600, 99, true, 500, is_mapped);
        CHECK(p5.top_lo == 100 && p5.top_hi == 600);
        CHECK(p5.front_lo == 0 && p5.front_hi == 0);
    }

    // kv_grow_trim_bounds: sub-2 MiB unaligned slots across grow -> partial trim -> full trim (no band inversion or
    // duplicate refill of slots sharing the left boundary chunk with slot lo - 1)
    {
        constexpr uint64_t G = 2ull << 20;
        auto run_sub2m_cycle = [&](uint64_t slot_bytes, int64_t top_init, int64_t floor_s, int64_t top_grown) {
            const int64_t slots = top_grown + 100;
            auto off = [&](int64_t s) -> uint64_t { return (uint64_t) s * slot_bytes; };
            const int64_t n_chunks = (int64_t) ((off(slots) + G - 1) / G);
            std::vector<uint8_t> mapped((size_t) n_chunks, 1);
            int64_t lo = std::min<int64_t>(top_init, floor_s);
            int64_t top = top_grown;
            // Unmap wholly-inside chunks [ceil(off(lo)/G), floor(off(top)/G)) as kvg_ensure does
            const int64_t u0 = (int64_t) ((off(lo) + G - 1) / G);
            const int64_t u1 = (int64_t) (off(top) / G);
            for (int64_t c = u0; c < u1; ++c) mapped[(size_t) c] = 0;

            std::vector<int> refill_count((size_t) slots, 0);
            auto slot_mapped = [&](int64_t s) -> bool {
                const int64_t a = (int64_t) (off(s) / G);
                const int64_t b = (int64_t) ((off(s + 1) + G - 1) / G);
                for (int64_t c = a; c < b; ++c)
                    if (!mapped[(size_t) c]) return false;
                return true;
            };
            auto do_trim = [&](int64_t spare) {
                const int64_t c0 = (int64_t) (off(lo) / G);
                const int64_t c1 = (int64_t) (off(top) / G);
                const int64_t ci = (int64_t) (off(top_init) / G);
                const KvTrimRemap pl = kv_grow_trim_plan(c0, c1, ci, top > top_init, spare,
                                                         [&](int64_t c) { return mapped[(size_t) c] != 0; });
                for (int64_t c = pl.top_lo; c < pl.top_hi; ++c) mapped[(size_t) c] = 1;
                for (int64_t c = pl.front_lo; c < pl.front_hi; ++c) mapped[(size_t) c] = 1;
                const int64_t lo0 = lo, top0 = top;
                const KvGrowBand tb = kv_grow_trim_bounds(lo, top, top_init, slot_mapped);
                lo = tb.lo;
                top = tb.top;
                CHECK(lo <= top);
                CHECK(lo <= top_init);
                CHECK(top >= top_init);
                for (int64_t s = lo0; s < lo; ++s) ++refill_count[(size_t) s];
                for (int64_t s = top; s < top0; ++s) ++refill_count[(size_t) s];
            };
            // Partial trim (half of unmapped chunks), then full trim (all remaining chunks)
            const int64_t half = std::max<int64_t>(1, (u1 - u0) / 2);
            do_trim(half);
            do_trim(u1 - u0);
            CHECK(lo == top_init && top == top_init);
            for (int64_t s = std::min<int64_t>(top_init, floor_s); s < top_grown; ++s)
                CHECK(refill_count[(size_t) s] == 1);
        };
        run_sub2m_cycle(838860, 128, 128, 500);   // 0.8 MiB slots, top_init == floor
        run_sub2m_cycle(1048576, 129, 129, 450);  // 1.0 MiB slots, odd unaligned top_init == floor
        run_sub2m_cycle(838860, 129, 128, 500);   // 0.8 MiB slots, 1-slot gap inside shared left boundary chunk
        run_sub2m_cycle(1073741, 253, 128, 814);  // ~1.02 MiB heterogeneous-like Qwen4 UD-IQ2_S geometry
    }

    // kv_grow_plan_band with 2 MiB VMM chunk rounding: never vacates boundary slots for 0 freed chunks,
    // preserves chunks straddling top_init, and composes cleanly across heterogeneous multi-cycle grow/trim
    {
        constexpr uint64_t G = 2ull << 20;
        auto freeable_uniform = [&](uint64_t slot_bytes) {
            return [slot_bytes](int64_t lo, int64_t top) -> int64_t {
                const int64_t c0 = (int64_t) (((uint64_t) lo * slot_bytes + G - 1) / G);
                const int64_t c1 = (int64_t) (((uint64_t) top * slot_bytes) / G);
                return c1 > c0 ? c1 - c0 : 0;
            };
        };
        // top_cap == top_init + 1 on 1.02 MiB slots yields 0 chunks: band must stay unchanged (no false retreat)
        const KvGrowBand b0 = kv_grow_plan_band(290, 290, 2836, 2835, 80, true, 50, 0, freeable_uniform(1073741));
        CHECK(b0.lo == 290 && b0.top == 290);
        // Unaligned floor (129) on 1.0 MiB slots shares chunk 64 with slot 128: tightens lo back to 130
        const KvGrowBand b1 = kv_grow_plan_band(253, 253, 2106, 129, 80, false, 100, 0, freeable_uniform(1048576));
        CHECK(b1.lo == 130 && b1.top == 253 && freeable_uniform(1048576)(b1.lo, b1.top) == 61);
        // Chunk 64 straddles top_init == 129 (1.0 MiB slots, floor == 128): keeps both moved endpoints [128, 130)
        const KvGrowBand b2 = kv_grow_plan_band(129, 129, 500, 128, 80, true, 1, 0, freeable_uniform(1048576));
        CHECK(b2.lo == 128 && b2.top == 130 && freeable_uniform(1048576)(b2.lo, b2.top) == 1);

        // Heterogeneous 0.7 MiB..4.5 MiB slot table: grow -> partial trim -> grow -> full trim + floor > top_init
        const int64_t slots = 360;
        std::vector<uint64_t> off((size_t) slots + 1, 0);
        constexpr uint64_t kSizes[4] = {734003, 1363148, 2621440, 4718592};
        for (int64_t s = 0; s < slots; ++s) off[(size_t) (s + 1)] = off[(size_t) s] + kSizes[(size_t) (s & 3)];
        const int64_t n_chunks = (int64_t) ((off[(size_t) slots] + G - 1) / G);
        auto run_hetero = [&](int64_t top_init, int64_t floor_s) {
            std::vector<uint8_t> mapped((size_t) n_chunks, 1);
            int64_t lo = top_init, top = top_init;
            std::vector<int> evicted((size_t) slots, 0), refilled((size_t) slots, 0);
            auto freeable = [&](int64_t l, int64_t t) -> int64_t {
                const int64_t c0 = (int64_t) ((off[(size_t) l] + G - 1) / G);
                const int64_t c1 = (int64_t) (off[(size_t) t] / G);
                int64_t n = 0;
                for (int64_t c = c0; c < c1; ++c) n += mapped[(size_t) c];
                return n;
            };
            auto slot_mapped = [&](int64_t s) -> bool {
                const int64_t a = (int64_t) (off[(size_t) s] / G);
                const int64_t b = (int64_t) ((off[(size_t) (s + 1)] + G - 1) / G);
                for (int64_t c = a; c < b; ++c)
                    if (!mapped[(size_t) c]) return false;
                return true;
            };
            auto do_grow = [&](int64_t need) {
                const KvGrowBand nb = kv_grow_plan_band(lo, top, slots, floor_s, 40, true, need, 0, freeable);
                for (int64_t s = nb.lo; s < lo; ++s) ++evicted[(size_t) s];
                for (int64_t s = top; s < nb.top; ++s) ++evicted[(size_t) s];
                lo = nb.lo;
                top = nb.top;
                const int64_t u0 = (int64_t) ((off[(size_t) lo] + G - 1) / G);
                const int64_t u1 = (int64_t) (off[(size_t) top] / G);
                for (int64_t c = u0; c < u1; ++c) mapped[(size_t) c] = 0;
                CHECK(lo + (slots - top) >= std::min<int64_t>(floor_s, slots));
            };
            auto do_trim = [&](int64_t spare) {
                const int64_t c0 = (int64_t) (off[(size_t) lo] / G);
                const int64_t c1 = (int64_t) (off[(size_t) top] / G);
                const int64_t ci = (int64_t) (off[(size_t) top_init] / G);
                const KvTrimRemap pl = kv_grow_trim_plan(c0, c1, ci, top > top_init, spare,
                                                         [&](int64_t c) { return mapped[(size_t) c] != 0; });
                for (int64_t c = pl.top_lo; c < pl.top_hi; ++c) mapped[(size_t) c] = 1;
                for (int64_t c = pl.front_lo; c < pl.front_hi; ++c) mapped[(size_t) c] = 1;
                const int64_t lo0 = lo, top0 = top;
                const KvGrowBand tb = kv_grow_trim_bounds(lo, top, top_init, slot_mapped);
                lo = tb.lo;
                top = tb.top;
                CHECK(lo <= top && lo <= top_init && top >= top_init);
                for (int64_t s = lo0; s < lo; ++s) ++refilled[(size_t) s];
                for (int64_t s = top; s < top0; ++s) ++refilled[(size_t) s];
            };
            do_grow(120);
            do_trim(40);
            do_grow(80);
            do_trim(n_chunks);
            CHECK(lo == top_init && top == top_init);
            for (int64_t s = 0; s < slots; ++s) CHECK(evicted[(size_t) s] == refilled[(size_t) s]);
        };
        run_hetero(110, 64);    // standard grow -> partial trim -> grow -> full trim
        run_hetero(110, 240);   // STRATA_KV_GROW_FLOOR > top_init multi-cycle
    }

    // ---- Wave T3: opt-in default-OFF flags (STRATA_KV_GROW_REFILL_HETERO / STRATA_KV_GROW_HOLD) ----
    {
        CHECK(!kv_grow_parse_env_flag(nullptr));
        CHECK(!kv_grow_parse_env_flag(""));
        CHECK(!kv_grow_parse_env_flag("0"));
        CHECK(!kv_grow_parse_env_flag("00"));
        CHECK(!kv_grow_parse_env_flag("false"));
        CHECK(kv_grow_parse_env_flag("1"));
        CHECK(kv_grow_parse_env_flag("2"));
        CHECK(kv_grow_parse_env_flag("-1"));

        const KvGrowOptInConfig def;
        CHECK(!def.refill_hetero && !def.hold);
        const KvGrowOptInConfig env_cfg = kv_grow_opt_in_from_env();
        CHECK(env_cfg.refill_hetero == kv_grow_parse_env_flag(std::getenv("STRATA_KV_GROW_REFILL_HETERO")));
        CHECK(env_cfg.hold == kv_grow_parse_env_flag(std::getenv("STRATA_KV_GROW_HOLD")));
        if (std::getenv("STRATA_KV_GROW_REFILL_HETERO") == nullptr) CHECK(!env_cfg.refill_hetero);
        if (std::getenv("STRATA_KV_GROW_HOLD") == nullptr) CHECK(!env_cfg.hold);
    }

    // ---- Wave T3: STRATA_KV_GROW_HOLD=1 (issue #1128, commit 56ae98d) ----
    {
        // Issue #1128 repro: 127,557-token parked conversation + 204-token short request on 131,072-cell K/V
        // Default OFF: trims 131072 -> 8192 cells
        const KvTrimTargetDecision off_d = kv_grow_trim_target(204 + 256, 131072, 8192, 128, 933, false, 127557);
        CHECK(off_d.want_cells == 460);
        CHECK(off_d.target_cells == 8192);
        CHECK(off_d.should_trim);

        // Opt-in ON (STRATA_KV_GROW_HOLD=1): holds 127557 + 256 = 127813 -> target 131072 -> skips trim!
        const KvTrimTargetDecision on_d = kv_grow_trim_target(204 + 256, 131072, 8192, 128, 933, true, 127557);
        CHECK(on_d.want_cells == 127557 + 256);
        CHECK(on_d.target_cells == 131072);
        CHECK(!on_d.should_trim);

        // Opt-in ON when K/V grew past parked length by >= 2 steps (e.g. 163840 vs 131072): trims down to 131072 only
        const KvTrimTargetDecision on_partial = kv_grow_trim_target(204 + 256, 163840, 8192, 128, 933, true, 127557);
        CHECK(on_partial.target_cells == 131072);
        CHECK(on_partial.should_trim);

        // Opt-in ON with longest_parked_tokens == 0 (e.g. RAM admission refused parking): trims normally to req_cells
        const KvTrimTargetDecision no_park = kv_grow_trim_target(53 + 256, 131072, 8192, 128, 933, true, 0);
        CHECK(no_park.want_cells == 309);
        CHECK(no_park.target_cells == 8192);
        CHECK(no_park.should_trim);

        // Hysteresis boundary (target + 2 * step) and empty band (kv_lo >= kv_top) + max_context clamp
        CHECK(!kv_grow_trim_target(100, 8192 + 2 * 8192 - 1, 8192, 128, 200, false).should_trim);
        CHECK(kv_grow_trim_target(100, 8192 + 2 * 8192, 8192, 128, 200, false).should_trim);
        CHECK(!kv_grow_trim_target(100, 131072, 8192, 200, 200, false).should_trim);
        const KvTrimTargetDecision clamped = kv_grow_trim_target(100, 131072, 8192, 128, 200, true, 131000, 256, 131072);
        CHECK(clamped.target_cells == 131072 && !clamped.should_trim);
        const KvTrimTargetDecision bad_step = kv_grow_trim_target(100, 65536, 0, 128, 200, true, 10000);
        CHECK(!bad_step.should_trim && bad_step.target_cells == 65536);
    }

    // ---- Wave T3: PR #8212 kvg_trim heterogeneous refill planning (STRATA_KV_GROW_REFILL_HETERO=1) ----
    {
        // Heterogeneous Qwen4-35B-A3B UD-IQ2_S style layout:
        // Front slots [0..3]: small L00 (1,073,152 B = 1.023 MiB)
        // Front slot  [4]:    mid   L24 (1,122,304 B = 1.070 MiB)
        // Tail slots  [5..7]: large L39 (1,253,376 B = 1.195 MiB), kv_top = 5, total_slots = 8
        constexpr uint64_t kSmall = 1073152;
        constexpr uint64_t kMid = 1122304;
        constexpr uint64_t kLarge = 1253376;
        const std::vector<uint64_t> rooms = {kSmall, kSmall, kSmall, kSmall, kMid, kLarge, kLarge, kLarge};
        // Experts:
        // 0..3: L00 small (kSmall); 4: L00 adaptive-swap replacement (kSmall); 5: L24 mid (kMid);
        // 6..8: L39 large (kLarge) evicted to RAM during post-64K kvg_ensure!
        const std::vector<uint64_t> blobs = {kSmall, kSmall, kSmall, kSmall, kSmall, kMid, kLarge, kLarge, kLarge};
        // Post-64K state after kvg_ensure reclaimed [1..4) and moved small experts into large tail slots [5..7]:
        // - expert 0 still resident in front slot 0
        // - expert 1 moved 1 -> 5 (still in slot 5)
        // - expert 2 moved 2 -> 6, then adaptive tier swapped expert 4 (same-layer L00) into slot 6!
        // - expert 3 moved 3 -> 7 (still in slot 7)
        // - experts 2, 5, 6, 7, 8 are evicted (-1); profile ranks large L39 experts (6, 7, 8) hottest first!
        const std::vector<int32_t> host_res = {0, 5, -1, 7, 6, -1, -1, -1, -1};
        const std::vector<KvGrowMove> moves = {
            {1, 1, 5},
            {2, 2, 6},
            {3, 3, 7},
        };
        const std::vector<int32_t> profile = {6, 7, 8, 5, 2};
        auto slot_room = [&](int32_t s) -> uint64_t { return rooms[(size_t) s]; };
        auto blob_bytes = [&](int32_t e) -> uint64_t { return blobs[(size_t) e]; };

        // Default OFF (hetero_enabled=false): reproduces legacy behavior (0 undos, 0 large L39 refills!)
        const KvTrimRefillPlan plan_off = kv_trim_plan_refill(1, 5, 5, 8, moves, host_res, profile,
                                                              slot_room, blob_bytes, false);
        CHECK(plan_off.undo_moves.empty());
        CHECK(plan_off.kept_moves.size() == moves.size());
        // Slot 1 (kSmall) skips 6,7,8,5 and picks expert 2 (advancing pi to end of profile!), so slots 2,3,4 get 0!
        CHECK(plan_off.fills.size() == 1);
        CHECK(plan_off.fills[0].expert == 2 && plan_off.fills[0].slot == 1);

        // Opt-in ON (STRATA_KV_GROW_REFILL_HETERO=1): undoes all 3 moves (including adaptive replacement exp 4!),
        // reopens all 3 large tail slots [5, 6, 7], sorts refill_slots ascending (slot 4 kMid, then 5,6,7 kLarge),
        // and refills 100% of evicted upper-layer experts (5 -> slot 4; 6,7,8 -> slots 5,6,7)!
        const KvTrimRefillPlan plan_on = kv_trim_plan_refill(1, 5, 5, 8, moves, host_res, profile,
                                                             slot_room, blob_bytes, true);
        CHECK(plan_on.undo_moves.size() == 3);
        CHECK(plan_on.kept_moves.empty());
        // Verify adaptive-tier replacement (expert 4 occupying slot 6) is restored to slot 2
        bool found_adaptive_undo = false;
        for (const KvGrowMove& u : plan_on.undo_moves) {
            if (u.src == 2 && u.dst == 6 && u.expert == 4) found_adaptive_undo = true;
        }
        CHECK(found_adaptive_undo);
        // refill_slots sorted by ascending byte capacity: slot 4 (kMid) before tail slots 5, 6, 7 (kLarge)
        CHECK(plan_on.refill_slots.size() == 4);
        CHECK(plan_on.refill_slots[0] == 4);
        CHECK(slot_room(plan_on.refill_slots[0]) == kMid);
        CHECK(slot_room(plan_on.refill_slots[1]) == kLarge);
        CHECK(slot_room(plan_on.refill_slots[2]) == kLarge);
        CHECK(slot_room(plan_on.refill_slots[3]) == kLarge);
        // All 4 slots filled: expert 5 (kMid) in slot 4, and all 3 L39 experts (6, 7, 8) in tail slots!
        CHECK(plan_on.fills.size() == 4);
        CHECK(plan_on.fills[0].expert == 5 && plan_on.fills[0].slot == 4);
        CHECK(plan_on.fills[1].expert == 6 && plan_on.fills[2].expert == 7 && plan_on.fills[3].expert == 8);

        // Partial trim: reclaiming only [2..4) keeps move {1, 1, 5} intact in kept_moves
        const KvTrimRefillPlan partial = kv_trim_plan_refill(2, 4, 5, 8, moves, host_res, profile,
                                                             slot_room, blob_bytes, true);
        CHECK(partial.undo_moves.size() == 2);
        CHECK(partial.kept_moves.size() == 1 && partial.kept_moves[0].src == 1 && partial.kept_moves[0].dst == 5);
        CHECK(partial.fills.size() == 2);
        CHECK(partial.fills[0].expert == 6 && partial.fills[1].expert == 7);

        // Uniform-layer model with hetero ON: dst_room == src_room -> 0 wasted D2D undo copies, still refills all slots
        const std::vector<uint64_t> uni_rooms(6, kSmall);
        const std::vector<uint64_t> uni_blobs(6, kSmall);
        const std::vector<int32_t> uni_res = {0, -1, -1, 3, 4, 5};
        const std::vector<KvGrowMove> uni_moves = {{4, 1, 4}, {5, 2, 5}};
        const std::vector<int32_t> uni_prof = {1, 2};
        const KvTrimRefillPlan uni_plan = kv_trim_plan_refill(
            1, 3, 3, 6, uni_moves, uni_res, uni_prof,
            [&](int32_t s) { return uni_rooms[(size_t) s]; },
            [&](int32_t e) { return uni_blobs[(size_t) e]; }, true);
        CHECK(uni_plan.undo_moves.empty());
        CHECK(uni_plan.fills.size() == 2);
        CHECK(uni_plan.fills[0].expert == 1 && uni_plan.fills[1].expert == 2);

        // Two-phase trim with retreated tail [top1, top0) = [5, 7) reclaimed alongside front [1, 2):
        // Tail slots 5 and 6 were unmapped (not occupied), so they enter refill_slots directly without duplicates.
        const std::vector<int32_t> res_2phase = {0, -1, -1, 7, -1, -1, -1, -1, -1};
        const KvTrimRefillPlan plan_2p = kv_trim_plan_refill(1, 2, 5, 8, {}, res_2phase, profile,
                                                             slot_room, blob_bytes, true, 5, 7);
        CHECK(plan_2p.refill_slots.size() == 3);
        CHECK(plan_2p.refill_slots[0] == 1);  // kSmall first, then kLarge (5, 6)
        CHECK(plan_2p.fills.size() == 3);
        CHECK(plan_2p.fills[0].expert == 2 && plan_2p.fills[0].slot == 1);
        CHECK(plan_2p.fills[1].expert == 6 && plan_2p.fills[2].expert == 7);
    }

    // ---- Wave T3: PR #8212 elastic adaptive tier arming & zero-overhead live residency gating ----
    {
        // Default OFF (hetero_enabled=false): never arms when all_experts_resident == true
        CHECK(!kv_grow_may_evict_experts(true, true, true, false, false));
        CHECK(!kv_grow_may_evict_experts(true, false, false, true, false));
        CHECK(kv_grow_may_evict_experts(false, false, false, false, false));

        // Opt-in ON (STRATA_KV_GROW_REFILL_HETERO=1): arms when kv_grow_from_cache or xcache_segmented
        CHECK(kv_grow_may_evict_experts(true, true, true, false, true));
        CHECK(kv_grow_may_evict_experts(true, false, false, true, true));
        CHECK(!kv_grow_may_evict_experts(true, true, false, false, true));   // new-VRAM-only kv_grow cannot evict
        CHECK(!kv_grow_may_evict_experts(true, false, false, false, true));  // static 100% resident

        // Live residency check
        const std::vector<int32_t> all_in = {0, 1, 2, 3};
        const std::vector<int32_t> one_out = {0, -1, 2, 3};
        CHECK(kv_grow_all_resident_now(nullptr, 0));
        CHECK(kv_grow_all_resident_now(all_in.data(), all_in.size()));
        CHECK(!kv_grow_all_resident_now(one_out.data(), one_out.size()));

        // Zero-overhead gating when 100% resident, auto-engage on spill
        CHECK(!kv_grow_should_run_adapt(true, true, true));   // armed + 100% resident -> 0% overhead
        CHECK(kv_grow_should_run_adapt(true, false, true));   // armed + evicted -> adaptive tier active!
        CHECK(!kv_grow_should_run_adapt(false, false, true)); // not armed -> off
        CHECK(kv_grow_should_run_adapt(true, true, false));   // default OFF preserves legacy `armed` behavior

        // --expert-profile-save guard: don't overwrite profile on short-context-only sessions with 0 heat
        CHECK(!kv_grow_should_save_profile(true, true, false, true));  // 100% resident + 0 heat -> skip overwrite
        CHECK(kv_grow_should_save_profile(true, true, true, true));    // had post-peak heat then trimmed -> save
        CHECK(kv_grow_should_save_profile(true, false, false, true));  // currently evicted -> save
        CHECK(!kv_grow_should_save_profile(false, false, true, true)); // heat not armed -> skip
        CHECK(kv_grow_should_save_profile(true, true, false, false));  // default OFF preserves legacy behavior
    }

    // Refill search: each slot-size run needs one profile pass. An expert
    // skipped for size must be considered again when larger rooms start.
    {
        std::vector<int32_t> res(1024, -1), prof;
        for (int i = 0; i < 1024; ++i) {
            prof.push_back(i);
            if (i < 512) res[i] = 512 + i;
        }
        size_t calls = 0;
        auto plan = kv_trim_plan_refill(0, 512, 512, 1024, {}, res, prof,
            [](int32_t s) { return s < 256 ? 4u : 8u; },
            [&](int32_t e) { ++calls; return e < 768 ? 8u : 4u; }, true);
        CHECK(plan.fills.size() == 512);
        for (int s = 0; s < (int) plan.fills.size(); ++s) {
            CHECK(plan.fills[s].slot == s);
            CHECK(plan.fills[s].expert == (s < 256 ? 768 + s : 256 + s));
        }
        CHECK(calls == 768);
    }

    // Non-aligned slots, granularities, unmapped holes and existing loans:
    // compare the original exhaustive coverage after *each* claimed slot.
    {
        const uint64_t off[] = {0, 2, 3, 16, 19, 21, 29, 36, 41};
        for (uint64_t g : {5u, 8u, 17u}) for (int mask = 0; mask < 256; ++mask)
        for (int lo = 1; lo <= 8; ++lo) for (int need = 0; need <= 9; ++need) {
            const auto offset = [&](int64_t i) { return off[i]; };
            const auto mapped = [&](int64_t c) { return (mask & (1 << c)) != 0; };
            int want = lo, reads = 0;
            while (want > 1) {
                int count = 0;
                for (uint64_t c = (off[want] + g - 1) / g; c < off[8] / g; ++c) count += mapped(c);
                if (count >= need) break;
                --want;
            }
            CHECK(kv_grow_donation_lo(lo, 8, 1, need, g, offset,
                [&](int64_t c) { ++reads; return mapped(c); }) == want);
            CHECK(reads <= (int) (off[8] / g));
            int end = lo;
            for (; end < 8; ++end) {
                bool all = true;
                for (uint64_t c = off[end] / g; c < (off[end + 1] + g - 1) / g; ++c) all &= mapped(c);
                if (!all) break;
            }
            CHECK(kv_trim_reclaim_end(lo, 8, g, offset, mapped) == end);
        }
    }
    // An inaccessible blob is not a refill, and probes are lazy: never
    // read the resident head, the oversized entry or the unused tail.
    for (bool hetero : {false, true}) {
        const std::vector<int32_t> res{1,-1,-1,-1,-1}, prof{0,1,2,3,4};
        std::vector<int32_t> probes;
        const auto plan = kv_trim_plan_refill(0, 1, 1, 2, {}, res, prof,
            [](int32_t) { return 16u; }, [](int32_t e) { return e == 1 ? 17u : 12u; },
            hetero, 0, 0, [&](int32_t e) { probes.push_back(e); return e != 2; });
        CHECK(probes == std::vector<int32_t>({2,3}));
        CHECK(plan.fills.size() == 1 && plan.fills[0].expert == 3 && plan.fills[0].slot == 0);
    }

    if (failed) {
        std::fprintf(stderr, "kv_grow_rules_test: %d failed\n", failed);
        return 1;
    }
    std::printf("kv_grow_rules_test: ok\n");
    return 0;
}
