// Host-only regression fixture. Build with -Itests/core/verify_host_mock -Iinclude -pthread.
#define STRATA_VERIFY_HOST_MOCK 1
#include "strata/core/host_graph_launch.hpp"
#include "strata/core/alesha_v3_loop.hpp"
#include "strata/core/verify_replay.hpp"
#include "strata/core/verify_residency.hpp"
#include "strata/kernels/qsa_wide_masks.hpp"
#include "strata/kernels/dflash2.hpp"
#include "strata/kernels/head_screen_math.hpp"
#include "strata/core/verify_proposal_inputs.hpp"
#include "strata/core/verify_sample_tail.hpp"
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <set>
#include <vector>

namespace {
void check(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); std::exit(1); }
}

void swift_sparse_page_route() {
    using strata::core::verify_swift_sparse_page_scan;
    int accepted = 0;
    // Reject every independent scope violation, not just an all-off case.
    for (int bits = 0; bits < 32; ++bits)
        for (int mode : {0, 1, 2})
            for (int n : {0, 1, 3, 8, 9})
                for (int cap : {2050, 2051})
                    for (int page : {4, 8})
                        for (int block : {4, 8}) {
                            const bool fast = verify_swift_sparse_page_scan(
                                bits & 1, bits & 2, bits & 4, bits & 8, bits & 16,
                                mode, n, cap, page, block);
                            const bool want = bits == 31 && mode == 1 && n >= 1 && n <= 8 &&
                                              cap == 2051 && page == 4 && block == 4;
                            check(fast == want, "sparse page resolver route isolation");
                            accepted += fast;
                        }
    check(accepted == 3, "eligible sparse page cases");
}

void residency_replay() {
    using namespace strata::core;
    int cases = 0;
    for (int n : {0, 1, 7, 8, 9, 15, 16, 23, 24, 31, 32, 33, 64, 127, 255, 256, 257, 10240})
        for (int off = 0; off < 8; ++off) {
            std::vector<int32_t> ids(n + off, -1);
            int32_t* p = n ? ids.data() + off : nullptr;
            for (int i = 0; i < n; ++i) p[i] = (i * 153241) & INT32_MAX;
            for (int i = -1; i < n; ++i) {
                if (i >= 0) p[i] = (i % 2 ? INT32_MIN : -13);
                check(verify_any_nonresident(p, n) == (i >= 0), "residency scan ignores prefix, preserves every negative marker");
                if (i >= 0) p[i] = (i * 153241) & INT32_MAX;
                ++cases;
            }
        }
    check(cases == 91328, "scan all selected offsets and row/stage boundaries");
}

void self_commit_replay() {
    using namespace strata::core;
    VerifyReplayHeads<int> graph;
    using Wide = VerifyReplayHeads<int>::WideRoute;
    for (int T : {0, 1, 2, 3, 16}) for (bool publish : {false, true})
        for (bool batch : {false, true}) for (bool qfuse : {false, true})
            for (bool requested : {false, true}) for (bool eligible : {false, true}) {
                const bool self = T == 1 && !publish && !batch && !qfuse && requested;
                const auto captured = verify_self_commit_capture(T, publish, batch, qfuse, requested, eligible);
                check(captured.self == self, "window and commit agree about self-commit");
                check(captured.omit_qsa_tail == (self && eligible), "tail backup elided only on a self-committing replay");
                graph.remember(81, false, false, 0, Wide::other, 0, 0, 0, captured);
                graph.remember(82, true);
                graph.begin(81);
                check(graph.self_committed() == self && graph.omitted_qsa_tail() == (self && eligible),
                      "actual replay supplies its own commit and QSA plan");
                graph.remember(81, false);   // a recapture cannot mutate the in-flight plan
                check(graph.self_committed() == self, "recapture cannot change an active plan");
                graph.begin(82);
                check(!graph.self_committed() && !graph.omitted_qsa_tail() && graph.pending(),
                      "a different executable cannot inherit the last commit mode");
                graph.begin(81);
                check(!graph.self_committed() && !graph.omitted_qsa_tail(),
                      "an evicted handle cannot inherit self-commit");
            }

    // Model a live indexer tail (past 3 raw rows) independently of its
    // explicit backup. Follow partial acceptance and selector changes.
    for (int start = 0; start < 84; ++start) for (int first = 0; first < 9; ++first) {
        std::array<int, 3> old{{start - 3, start - 2, start - 1}}, opt = old;
        int absolute = start;
        auto append = [](auto& buf, int t) { buf[(unsigned)t % 3] = t * 13 + 1; };
        for (int trial = 0; trial < 21; ++trial) {
            const int T = (first + trial) % 3 + 1;
            const int keep = ((start + trial * 7) % T) + 1;
            const bool request = (trial & 1) == 0;
            const auto capture = verify_self_commit_capture(T, false, false, false, request, true);
            const auto old_snap = old;
            std::array<int, 3> opt_snap{{-777, -888, -999}};
            if (!capture.omit_qsa_tail) opt_snap = opt;
            for (int t = 0; t < T; ++t) { append(old, absolute + t); append(opt, absolute + t); }
            if (!capture.self) {
                old = old_snap;
                opt = opt_snap;
                for (int t = 0; t < keep; ++t) { append(old, absolute + t); append(opt, absolute + t); }
            }
            check(old == opt, "never consume an omitted snapshot on a later rejected window");
            absolute += keep;
        }
    }
}

void sample_tail_order() {
    using strata::kernels::SampleTailSubmit;
    using strata::core::join_verify_sample_tail;
    using strata::core::VerifySampleTailIn;
    VerifySampleTailIn eligible{};
    eligible.solo_native = eligible.materialized = eligible.plain_sample = eligible.service_done = true;
    check(eligible.admit(), "normal sampled window can enqueue");
    auto input = eligible; input.plain_sample = false; check(!input.admit(), "proposal/greedy keep the old route");
    input = eligible; input.solo_native = false; check(!input.admit(), "split/slot keep the old route");
    input = eligible; input.materialized = false; check(!input.admit(), "bitplane/LoRA keep the old route");
    input = eligible; input.service_done = false; check(!input.admit(), "wait-dependent and diagnostic paths stay separate");
    for (bool on : {false, true})
        for (auto r : {SampleTailSubmit::Deferred, SampleTailSubmit::Queued, SampleTailSubmit::Failed})
            for (bool fence_ok : {false, true}) {
                std::vector<char> events{'V'};
                auto tail = join_verify_sample_tail(on, [&] {
                    events.push_back('S');
                    return r;
                }, [&] {
                    events.push_back('W');
                    return fence_ok;
                });
                check(tail.fence == fence_ok, "return verify fence result");
                check(tail.sample == (on ? r : SampleTailSubmit::Deferred), "return submission outcome");
                check(events == (on ? std::vector<char>{'V', 'S', 'W'} : std::vector<char>{'V', 'W'}),
                      "same stream FIFO and exactly one mandatory drain, even on launch failure");
            }
}
void proposal_device_inputs() {
    using namespace strata::core;
    constexpr int MaxT = 16;
    std::array<int32_t, MaxT> host{}, device{};
    std::array<int32_t, MaxT * kSpecQStride> q{};
    std::array<int32_t, MaxT * (1 + kSpecQStride)> staging{};
    for (int i = 0; i < MaxT; ++i) host[i] = 1007 + 31 * i;
    std::copy(host.begin(), host.end(), device.begin());
    for (size_t i = 0; i < q.size(); ++i) q[i] = -12 + 17 * (int32_t) i;
    for (int T : {1, 2, 5, MaxT}) for (int nq = 0; nq <= T; ++nq)
        for (bool reuse : {false, true}) for (int fail : {0, 1, 2, 3}) {
            int allocs = 0, ids = 0, qs = 0;
            staging.fill(-1234);
            const auto got = stage_verify_proposal_inputs<MaxT>(T, nq, host.data(),
                reuse ? device.data() : nullptr, nq > 0 ? q.data() : nullptr,
                [&]() -> int32_t* { ++allocs; return fail == 1 ? nullptr : staging.data(); },
                [&](int32_t* dst, const int32_t* src, size_t entries) {
                    if (src == host.data() + 1) {
                        ++ids;
                        check(entries == (size_t) T - 1, "exclude root from draft upload");
                        if (fail == 2) return false;
                    } else {
                        ++qs;
                        check(src == q.data() && entries == (size_t) nq * kSpecQStride,
                              "q rows are neither truncated nor extended");
                        if (fail == 3) return false;
                    }
                    std::copy_n(src, entries, dst);
                    return true;
                });
            const bool need_buffer = (!reuse && T > 1) || nq > 0;
            const bool alloc_ok = !need_buffer || fail != 1;
            const bool ids_attempted = alloc_ok && !reuse && T > 1;
            const bool ids_ok = !ids_attempted || fail != 2;
            const bool q_attempted = alloc_ok && ids_ok && nq > 0;
            const bool q_ok = !q_attempted || fail != 3;
            check(allocs == (int) need_buffer && ids == (int) ids_attempted && qs == (int) q_attempted,
                  "stage only missing draft IDs or nonempty q rows");
            check(got.ready == (alloc_ok && ids_ok && q_ok), "no sampler on staging error");
            if (!got.ready) continue;
            if (T > 1) {
                check(got.drafts == (reuse ? device.data() + 1 : staging.data()), "use exactly the draft slice");
                check(std::equal(got.drafts, got.drafts + T - 1, host.data() + 1), "identical device draft IDs");
            }
            if (nq > 0) {
                check(got.q == staging.data() + MaxT, "q and drafts never alias");
                check(std::equal(got.q, got.q + nq * kSpecQStride, q.data()), "identical q bits");
            } else {
                check(!got.q, "nq==0 uses NULL q data, not a q row of zero values");
            }
        }
}

void launch_guard() {
    using strata::core::HostGraphLaunch;
    cudaError_t submit = cudaSuccess;
    for (bool threaded : {false, true}) {
        for (bool aborted : {true, false}) {
            int releases = 0;
            {
                HostGraphLaunch launch(&submit, nullptr, 0, threaded, [&] { ++releases; });
                if (!aborted) check(launch.finish() == cudaSuccess, "submitted graph");
            }
            check(releases == (aborted ? 1 : 0), "abandoned graph must release device waits exactly once");
        }
    }
    submit = verify_mock_launch_failure;
    int releases = 0;
    {
        HostGraphLaunch invalid(nullptr, nullptr, 0, false, [&] { ++releases; });
        HostGraphLaunch failed(&submit, nullptr, 0, false, [&] { ++releases; });
        check(invalid.status() == cudaErrorInvalidValue && failed.status() == submit, "preserve launch error");
    }
    check(releases == 0, "no graph submitted");
}

void launch_worker_reuse() {
    using namespace strata::core;
    constexpr unsigned windows = 64;
    cudaError_t ok = cudaSuccess;
    const auto start = verify_mock_launch_threads.load();
    for (unsigned i = 0; i < windows; ++i) {
        HostGraphLaunch launch(&ok, nullptr, 0, true, [] {});
        check(launch.finish() == cudaSuccess, "separate launch result");
    }
    check(verify_mock_launch_threads.load() - start == windows, "baseline worker per window");
    HostGraphLaunchWorker worker;
    const auto reused_start = verify_mock_launch_threads.load();
    for (unsigned i = 0; i < windows; ++i) {
        HostGraphLaunch launch(&ok, nullptr, 0, true, [] {}, &worker);
        check(launch.finish() == cudaSuccess && !launch.pending(), "reused launch result");
    }
    check(verify_mock_launch_threads.load() - reused_start == 1, "one thread for 64 launches");

    cudaError_t other = cudaSuccess;
    verify_mock_blocked_exec = &ok;
    verify_mock_release = false;
    verify_mock_entered = false;
    unsigned releases = 0;
    auto wait_until = [&](auto predicate, const char* why) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (!predicate() && std::chrono::steady_clock::now() < deadline) std::this_thread::yield();
        check(predicate(), why);
    };
    {
        HostGraphLaunch first(&ok, nullptr, 0, true, [&] { ++releases; verify_mock_release = true; }, &worker);
        wait_until([] { return verify_mock_entered.load(); }, "worker entered blocking launch");
        check(first.query() == cudaErrorNotReady, "blocked launch remains pending");
        HostGraphLaunch second(&other, nullptr, 0, true, [] {}, &worker);
        wait_until([&] { return !second.pending(); }, "busy launcher falls back, never waits behind first");
        check(second.finish() == cudaSuccess, "busy fallback result");
    }
    check(releases == 1 && verify_mock_release.load(), "abandoned reused launch released before join");
    verify_mock_blocked_exec = nullptr;
    const auto cleared = verify_mock_cleared_errors.load();
    {
        HostGraphLaunch bad(&ok, nullptr, -1, true, [] {}, &worker);
        check(bad.finish() == cudaErrorInvalidValue, "reused worker propagates device error");
    }
    {
        cudaError_t fail = verify_mock_launch_failure;
        HostGraphLaunch bad(&fail, nullptr, 0, true, [] {}, &worker);
        check(bad.finish() == verify_mock_launch_failure, "reused worker propagates launch error");
    }
    check(verify_mock_cleared_errors.load() == cleared + 2, "worker clears both latched errors");
    {
        HostGraphLaunch launch(&ok, nullptr, 0, true, [] {}, &worker);
        check(launch.finish() == cudaSuccess, "worker reusable after error and abandonment");
    }
}

using namespace strata::core;

// A legal QSA pattern: high-scoring current page, common prefix, different top
// pages per query. Fill the remaining budget (2051 cells) from those full pages.
std::set<int> selected_pages(int row, int common) {
    const int live = 32769 + row;
    std::set<int> pages{(live - 1) / 4};
    int used = (live - 1) % 4 + 1;
    for (int j = 0; j < common; ++j) { pages.insert(j); used += 4; }
    for (int j = 0; used < 2051; ++j, used += 4) pages.insert(1024 * (row + 1) + j);
    return pages;
}

void check_stream(int count, int common, int slots, int expected) {
    std::set<int> all;
    std::vector<std::set<int>> rows;
    for (int t = 0; t < count; ++t) {
        rows.push_back(selected_pages(t, common));
        all.insert(rows.back().begin(), rows.back().end());
    }
    check((int) all.size() == expected && expected > slots, "full-window resolve would overflow");
    int seen = 0;
    const int n = verify_kv_rows(count, 1, slots, 2051, 4, 4);
    check(n > 0 && n < count, "bounded streamed run");
    for (int b = 0; b < count; b += n) {
        std::set<int> pages;
        for (int t = b; t < b + n && t < count; ++t, ++seen)
            pages.insert(rows[t].begin(), rows[t].end());
        check((int) pages.size() <= slots, "each run fits residency");
    }
    check(seen == count, "no dropped row");
}

void prelaunch() {
    VerifyPrelaunchGate cancelled;
    check(!cancelled.cancel(), "no release while staging");
    check(!cancelled.arm(), "aborted parent prevents late submission");
    VerifyPrelaunchGate active;
    check(active.arm(), "staged launch can proceed");
    check(active.cancel(), "release submitted graph before join");
    check(!active.cancel(), "do not drain the same graph twice");

    for (int i = 0; i < 128; ++i) {
        VerifyPrelaunchGate race;
        bool submitted = false;
        std::thread th([&] { submitted = race.arm(); });
        const bool drain = race.cancel();
        th.join();
        check(drain == submitted, "exactly one submit/cancel order");
    }
}

void deferred_ple_order() {
    for (int mask = 0; mask < 32; ++mask) {
        const bool enabled = mask & 1, ready = mask & 2, direct = mask & 4;
        const bool owns = mask & 8, bypass = mask & 16;
        VerifyDeferredPle p(enabled, ready, direct, owns, bypass);
        check(p.pending() == (enabled && ready && direct && owns && !bypass), "defer only safe Direct stages");
    }
    std::vector<int> trace{1, 2}; // prefetch, then successful graph launch
    VerifyDeferredPle p(true, true, true, true, false);
    auto gather = [&] { trace.push_back(3); return true; };
    auto fence = [&] { trace.push_back(4); };
    auto abort = [&] { trace.push_back(9); };
    check(p.complete(gather, fence, abort), "deferred gather complete");
    trace.push_back(5); // existing doorbell publication
    check(trace == std::vector<int>{1, 2, 3, 4, 5}, "launch overlaps gather before doorbell");
    check(!p.pending() && p.complete(gather, fence, abort) && trace.size() == 5, "no repeated gather");
    VerifyDeferredPle failed(true, true, true, true, false);
    trace.clear();
    check(!failed.complete([&] { trace.push_back(3); return false; }, fence, abort), "propagate gather error");
    check(trace == std::vector<int>{3, 9}, "release live graph without publishing successful data");
}

void replay() {
    using namespace strata::loop::alesha_v3;
    for (int pass = 1; pass <= 3; ++pass) {
        const int steps = kNumLayers + (pass - 1) * kCoreNumLayers;
        check(verify_balance_fits(steps, 2 * kNumLayers) == (pass == 1),
              "per-layer PCIe timing slots cannot cover repeated steps");
    }
    check_stream(3, 128, 1024, 1283);
    check_stream(5, 128, 2048, 2053);
    check_stream(5, 64, 2048, 2309);
    check(verify_kv_rows(3, 1, 2048, 2051, 4, 4) == 3, "already fits");
    check(verify_kv_rows(5, 0, 1024, 2051, 4, 4) == 5, "resident unchanged");
    check(verify_kv_rows(5, 1, 1023, 2051, 4, 4) == 0, "invalid resolve geometry");
    for (int slots = 1024; slots <= 8192; ++slots)
        for (int width = 1; width <= 16; ++width) {
            const int n = verify_kv_rows(width, 1, slots, 2051, 4, 4);
            check(n > 0 && n <= width && n * 514 <= slots, "conservative union bound");
        }
    check(verify_ple_wait_needed(true, false), "no host doorbell for resident");
    check(verify_ple_wait_needed(false, true), "device plan can skip host doorbells");
    check(!verify_ple_wait_needed(false, false), "host already served layer 0");

    using strata::kernels::df2_selector_offset;
    for (int n = 1; n <= 7; ++n) {
        const int offset = df2_selector_offset(true, true, 2048, 2048, n);
        check(offset == 2048 && offset / 32 == 64 && offset + 2048 * n <= 8 * 2048,
              "DFlash selector reads exactly rows 1..ndraft, not anchor row");
        check(!df2_selector_offset(false, true, 2048, 2048, n) &&
              !df2_selector_offset(true, false, 2048, 2048, n) &&
              !df2_selector_offset(true, true, 2560, 2560, n) &&
              !df2_selector_offset(true, true, 2048, 1024, n), "selector full quantize fallback");
    }
    for (int n : {-1, 0, 8, 9}) check(!df2_selector_offset(true, true, 2048, 2048, n), "invalid draft count");
    VerifyReplayHeads<int> heads;
    using strata::kernels::q6_head_reduce::WideRoute;
    heads.remember(7, false, false, 0, WideRoute::raw_v1);
    heads.remember(8, false, false, 0, WideRoute::wide2);
    check(heads.wide_head() == WideRoute::other, "unused captures cannot be reported");
    heads.begin(7);
    check(heads.wide_head() == WideRoute::raw_v1 && !heads.pending(), "full logit control");
    heads.begin(8);
    check(heads.wide_head() == WideRoute::wide2 && !heads.pending(), "full logit candidate");
    heads.forget(8);
    heads.begin(8);
    check(heads.wide_head() == WideRoute::other, "eviction discards Q6 route");
    heads.remember(9, false, false, 0, WideRoute::probe_fallback);
    heads.begin(9);
    check(heads.wide_head() == WideRoute::probe_fallback && !heads.pending(),
          "a replayed fallback cannot be mistaken for an unexercised capture");
    QsaPageWaveCoverage page;
    page.note(1, 1);
    check(page.complete(2, false) == 0, "partial QSA graph");
    page.note(1, 1);
    check(page.complete(2, false) == 2 && page.complete(2, true) == 4, "sparse and dense replay flag");
    page.note(0, 1);
    check(page.complete(3, true) == 0, "mixed QSA modes");
    heads.remember(21, false, false, 0, WideRoute::other, 2);
    heads.remember(22, false, false, 0, WideRoute::other, 3);
    check(heads.page_wave() == 0, "unlaunched QSA capture");
    heads.begin(21);
    check(heads.page_wave() == 2 && !heads.pending(), "replayed sparse B");
    heads.begin(22);
    check(heads.page_wave() == 3 && !heads.pending(), "replayed dense A");
    heads.forget(22);
    heads.begin(22);
    check(heads.page_wave() == 0, "eviction discards QSA route");
    using strata::kernels::qsa_verify_masks_mode;
    check(qsa_verify_masks_mode("0") == 0 && qsa_verify_masks_mode("1") == 1 &&
          qsa_verify_masks_mode("01") == -1 && qsa_verify_masks_mode(nullptr) == -1, "exact decode trial switch");
    heads.remember(27, false, false, 0, WideRoute::other, 0, 1);
    heads.remember(28, false, false, 0, WideRoute::other, 0, 2);
    check(heads.wide_masks() == 0, "unreplayed wide masks capture");
    heads.begin(27);
    check(heads.wide_masks() == 1, "wide-mask stock replay");
    heads.begin(28);
    check(heads.wide_masks() == 2, "wide-mask candidate replay");
    heads.forget(28);
    heads.begin(28);
    check(heads.wide_masks() == 0, "eviction discards wide-mask route");
    namespace hs = strata::kernels::head_screen;
    for (int i = 0; i < 16; ++i) {
        const auto route = hs::route(i & 4 ? 512 : 256, i & 2, i & 1, i & 8);
        check(route == i + 1 && route < kHeadScreenProbeFallback, "distinct screen routes");
        heads.remember(40 + i, true, false, 0, WideRoute::other, 0, 0, route);
        heads.begin(40 + i);
        check(heads.screen() == route, "stored screen route");
        heads.forget(40 + i);
        heads.begin(40 + i);
        check(!heads.screen(), "screen eviction");
    }
    for (int t = -1; t <= 16; ++t) {
        check(!hs::cache_x(false, t) && hs::cache_x(true, t) == (t >= 3 && t <= 6),
              "optional screen fragment cache widths");
    }
    heads.remember(30, true, false, 0, WideRoute::other, 0, 0, 8);
    heads.remember(31, false, false, 0, WideRoute::other, 0, 0, kHeadScreenProbeFallback);
    check(!heads.screen(), "unlaunched screen is not an execution");
    heads.begin(30);
    check(heads.screen() == 8 && heads.pending(), "screened pick has lazy logits");
    heads.materialized();
    check(heads.screen() == 8 && !heads.pending(), "later diagnostics do not erase a screen launch");
    heads.begin(31);
    check(heads.screen() == kHeadScreenProbeFallback && !heads.pending(), "unscreened graph stays distinct");
    heads.forget(30);
    heads.begin(30);
    check(!heads.screen(), "no stale screen on exec reuse");
    heads.remember(4, true);
    heads.remember(5, false);
    for (int pass = 0; pass < 3; ++pass) {
        heads.begin(4);
        check(heads.pending(), "argmax-only replay needs fresh logits");
        heads.materialized();
        check(!heads.pending(), "same replay reuses materialization");
        heads.begin(5);
        check(!heads.pending(), "full projection graph");
    }
    heads.begin(4);
    heads.forget(4);
    check(heads.pending(), "eviction does not erase the most recent result");
    heads.begin(4);
    check(!heads.pending(), "recycled handle cannot inherit bitplane metadata");
    heads.remember(6, false, true);
    check(!heads.folded(), "unexecuted capture is not a fold receipt");
    heads.begin(5);
    check(!heads.folded(), "different graph cannot borrow fold status");
    heads.begin(6);
    check(heads.folded() && !heads.pending(), "folded verifier with full logits");
    heads.remember(7, true, true);
    heads.begin(7);
    check(heads.folded() && heads.pending(), "folded verifier with lazy logits");
    heads.materialized();
    check(heads.folded() && !heads.pending(), "materializing logits preserves fold receipt");
    heads.forget(7);
    heads.begin(7);
    check(!heads.folded() && !heads.pending(), "evicted graph cannot claim either flag");
    heads.remember(6, true);
    heads.begin(6);
    check(!heads.folded() && heads.pending(), "fallback recapture clears only fold flag");
    heads.remember(8, true, true, 7);
    check(!heads.input_once(), "not a receipt before execution");
    heads.begin(8);
    heads.materialized();
    check(heads.folded() && heads.input_once() && heads.input_routes() == 7 &&
          !heads.pending(), "stage and independent paired candidates survive materialization");
    heads.remember(8, true, true, 3);
    heads.begin(8);
    check(heads.input_routes() == 3, "independent routes may not borrow another candidate receipt");
    heads.remember(8, false, true);
    heads.begin(8);
    check(heads.folded() && !heads.input_once(), "fold-only recapture cannot inherit an input receipt");
    heads.remember(8, true, false, true);
    heads.begin(8);
    check(!heads.input_once(), "no input proof without fold coverage");
    unsigned flags[16 * 2]{};
    flags[11 * 2 + 1] = 1;
    flags[15 * 2] = 1;
    check(verify_nonfinite_mask(flags, 8, 2) == 0, "ignore stale tail");
    check(verify_nonfinite_mask(flags, 12, 2) == (1u << 11), "lookup row past row 8");
    check(verify_nonfinite_mask(flags, 16, 2) == ((1u << 11) | (1u << 15)), "last row");
}
}

int main() {
    swift_sparse_page_route();
    self_commit_replay();
    residency_replay();
    sample_tail_order();
    proposal_device_inputs();
    launch_guard();
    launch_worker_reuse();
    prelaunch();
    deferred_ple_order();
    replay();
    std::puts("PASS: graph cleanup, streamed windows, PLE readiness, head replay and guard");
}
