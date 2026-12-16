// Host regression for the completion boundary shared by generate and serve.
// A device error is NOT "still pending", and no CPU storage is surrendered
// until the whole device table agrees with the newly resident experts.
#include "../src/program/generate_adapt.hpp"
#include <cassert>
#include <cstdio>

using namespace strata::program::adapt;

int main() {
    // CP2 opens before the arena. Reserve that pending allocation even
    // when available RAM alone would appear to fit the packed table.
    constexpr uint64_t gb = 1ull << 30;
    struct Layout {
        int n_layers, n_expert;
        uint64_t blob_bytes(int64_t layer) const { return layer ? b : a; }
        uint64_t a, b;
    };
    const auto arena = expert_arena_bytes(Layout{2, 256, gb / 32, gb / 64});
    assert(arena == 12 * gb);
    assert(cp2_room(32 * gb, arena, 0) == 14 * gb);
    assert(cp2_room(32 * gb, arena, 12 * gb) == 8 * gb);
    assert(cp2_room(18 * gb, arena, 0) == 0);
    assert(cp2_room(17 * gb, arena, 0) == 0);
    assert(cp2_room(0, arena, 0) == 0);
    assert(cp2_room(32 * gb, 0, 0) == 0);
    assert(cp2_room(UINT64_MAX, UINT64_MAX, 0) == 0);
    assert(expert_arena_bytes(Layout{2, 2, UINT64_MAX / 2, 2}) == UINT64_MAX);
    assert(expert_arena_bytes(Layout{1, 2, UINT64_MAX, 0}) == UINT64_MAX);

    constexpr int ok = 0, busy = 1, error = 2;
    for (bool wait : {false, true}) {
        for (int code : {ok, busy, error}) {
            for (bool upload_ok : {false, true}) {
                std::vector<int32_t> res{-1, -1, 8, -1};
                std::vector<std::pair<int32_t,int32_t>> pending{{0, 4}, {3, 2}};
                int uploads = 0, commits = 0;
                const auto state = landing(code, ok, busy, wait);
                const bool result = finish_pending(state, pending, res, [&] {
                    ++uploads;
                    assert(res[0] == 4 && res[3] == 2 && res[2] == 8);
                    assert(commits == 0);
                    return upload_ok;
                }, [&] {
                    assert(uploads == 1 && upload_ok && pending.size() == 2);
                    ++commits;
                });
                assert(result == ((!wait && code == busy) || (code == ok && upload_ok)));
                assert(uploads == (code == ok));
                assert(commits == (code == ok && upload_ok));
                assert(pending.empty() == (commits != 0));
                if (code != ok) assert(res[0] == -1 && res[3] == -1);
            }
        }
    }
    // No experts in a borrowed tail != no loan: its NaN scratch
    // still needs a boundary scrub. Drain every submitted stage, even
    // after a partial launch, without publishing any unconfirmed slots.
    for (bool serial : {false, true}) {
        for (int fail_issue : {-1, 0, 2, 3}) for (int fail_wait : {-1, 0, 2, 3}) {
            struct Part { int id, lent_chunk; std::vector<int> lent; };
            std::vector<Part> parts{{0, 256, {}}, {1, 0, {}}, {2, 512, {0}}, {3, 256, {1}}};
            int submitted = 0, drained = 0, committed = 0, peak = 0, busy_count = 0;
            bool ok = drain_loans(parts, serial, [&](Part& p) {
                ++submitted;
                peak = std::max(peak, ++busy_count);
                return p.id != fail_issue;
            }, [&](Part& p) {
                ++drained;
                --busy_count;
                return p.id != fail_wait;
            }, [&](Part& p) {
                assert(!busy_count && submitted == drained);
                ++committed;
                p.lent_chunk = 0;
                p.lent.clear();
            });
            assert(ok == (fail_issue < 0 && fail_wait < 0));
            assert(submitted == drained && !busy_count && committed == (ok ? 3 : 0));
            assert(!ok || (peak == (serial ? 1 : 3) && !has_loan(parts[0])));
            assert(ok || (has_loan(parts[0]) && !parts[2].lent.empty()));
        }
    }
    // Refill retries must keep all evictions (also those of other GPUs).
    // The residency array address is captured by the decode driver.
    for (int fail : {-1, 0, 1, 2}) for (bool fence : {false, true}) {
        const std::vector<int32_t> old{3, -1, -1, -1, -1};
        const std::vector<std::pair<int32_t, int32_t>> pending{{0, 7}, {1, 8}, {4, 9}, {2, 10}};
        auto slots = old;
        auto queue = pending;
        auto* addr = slots.data();
        int submits = 0, waits = 0;
        auto status = refill_evicted(slots, queue, [&](auto& staged, int i, int slot) {
            assert(slots == old && queue == pending);
            if (i == 4) return RefillStep::defer;
            if (submits++ == fail) return RefillStep::failed;
            staged[i == 0 ? 3 : i] = slot;
            return RefillStep::placed;
        }, [&] {
            ++waits;
            assert(slots == old && queue == pending);
            return fence;
        });
        assert(slots.data() == addr && waits == 1);
        if (!fence || fail >= 0) {
            assert(status == (fence ? RefillStatus::retry : RefillStatus::failed));
            assert(slots == old && queue == pending);
        } else {
            assert(status == RefillStatus::ready && slots == std::vector<int32_t>({3, 8, 10, 7, -1}));
            assert(queue.size() == 1 && queue.front() == pending[2]);
        }
    }
    std::vector<int32_t> res(40 * 256, 1);
    assert(!track_cli(4, 96, 10240, res));
    res[8000] = -1; // coverage is the live, post-prompt map, not the configured capacity
    assert(track_cli(4, 96, 10240, res));
    assert(!track_cli(4, 96, 0, res));
    assert(!track_cli(4, 96, 1, {}));
    assert(!track_cli(0, 96, 1, res));
    assert(!track_cli(4, 0, 1, res));

    // Compare each request's threshold, per-layer eligibility and re-use of
    // ranking storage. All layers must be considered before taking the cap.
    Ranking rank;
    auto select = [&](float threshold) {
        rank.clear();
        for (int layer : {0, 1}) {
            rank.begin_layer();
            rank.candidate(2.0f + layer, 0);
            rank.candidate(4.0f + layer, 1);
            rank.victim(1.0f, 2);
            rank.victim(0.5f, 3);
            rank.end_layer(layer, threshold);
        }
        rank.sort();
    };
    select(0.5f);
    auto& v = rank.swaps;
    assert(v.size() == 4 && v[0].gain == 4.5f && v[0].layer == 1);
    assert(v[0].in == 1 && v[0].out == 3 && v[3].in == 0 && v[3].out == 2);
    auto* const storage = v.data();
    select(1.5f);
    assert(storage == v.data() && v.size() == 3);
    select(4.5f);
    assert(v.size() == 1 && v[0].layer == 1);
    select(5);
    assert(v.empty());
    rank.begin_layer();
    rank.candidate(4, 2);
    rank.end_layer(4, 0);
    rank.begin_layer();
    rank.victim(0, 3);
    rank.end_layer(5, 0);
    assert(v.empty());
    std::puts("generate_adapt: completion, live residency and ranking passed");
}
