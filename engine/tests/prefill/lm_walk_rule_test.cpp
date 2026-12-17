// lm_walk_rule.hpp: the experts the layer-major prompt walk counts and streams (#5104, #5354, #5966, #6018, #6134).
// A 256-expert pack on an engine compiled for 512: the walk must not ask for experts 256.., and the resident-slot table has the MODEL's stride.  No GPU, no model.
#include <array>
#include <cstdio>
#include <string>
#include <string_view>
#if defined(__linux__)
#include <unistd.h>
#endif
#include <vector>

#include "strata/prefill/lm_walk_rule.hpp"
#include "strata/prefill/lm_hc_up_views.hpp"
#include "strata/prefill/prefill_debug_tail.hpp"
#include "../../src/prefill/prefill_env_config.hpp"

using strata::prefill::lm_expert_count;
using strata::prefill::lm_streamed_experts;

static int failed = 0;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); ++failed; } } while (0)

static void check_chunk_only_diagnostics() {
    using strata::prefill::env_cfg::lm_chunk_probe;
    using S = std::string_view;
    const char* active = nullptr;
    const char* value = nullptr;
    auto read = [&](S name) -> const char* { return active && name == active ? value : nullptr; };
    CHECK(lm_chunk_probe(read) == nullptr);
    // Match the actual consumers, not arbitrary truthiness. Legacy
    // presence probes remain active even for an empty value or "0".
    for (const char* key : {"STRATA_SEL_OVERLAP", "STRATA_IDX_FP16_CHECK", "STRATA_DBG_CPU_GATE",
                           "STRATA_DUMP_MOE_INPUT"}) {
        active = key;
        for (const char* v : {"", "0", "1", "false"}) {
            value = v;
            const char* got = lm_chunk_probe(read);
            CHECK(got && S(got) == active);
        }
    }
    active = "STRATA_QSA_DUMP";
    value = "";
    CHECK(lm_chunk_probe(read) == nullptr);
    value = "qsa.bin";
    CHECK(lm_chunk_probe(read) != nullptr);
    for (const char* key : {"STRATA_F16_RANGE", "STRATA_DBG_NAN", "STRATA_STATE_HASH_GDN", "STRATA_PF_STEP_SYNC"}) {
        active = key;
        for (const char* v : {"", "0", "false", "off", "no", "none"}) {
            value = v;
            CHECK(lm_chunk_probe(read) == nullptr);
        }
        for (const char* v : {"1", "true", "ON", "Yes", "-1"}) {
            value = v;
            const char* got = lm_chunk_probe(read);
            CHECK(got && S(got) == active);
        }
    }
    for (const char* key : {"STRATA_HC_UPMIX_CHECK", "STRATA_CVEC_FUSE_CHECK"}) {
        active = key;
        for (const char* v : {"", "0", "-1", "true"}) {
            value = v;
            CHECK(lm_chunk_probe(read) == nullptr);
        }
        value = "2";
        const char* got = lm_chunk_probe(read);
        CHECK(got && S(got) == active);
    }
    active = "STRATA_DBG_FORCE_SLOW_LAYER";
    value = "0";
    CHECK(lm_chunk_probe(read) == nullptr);
    value = "1";
    CHECK(lm_chunk_probe(read) != nullptr);
    for (const char* key : {"STRATA_PREFILL_DUMP_R", "STRATA_PF_SWIFT_LM_QSA_QUERY_SUFFIX",
                           "STRATA_PF_SWIFT_LM_QSA_PAGE_WAVE", "STRATA_PF_SWIFT_LM_QSA_ROPE",
                           "STRATA_PREFILL_TIMING", "STRATA_PF_KV_AB_PROBE"}) {
        active = key;
        value = "1";
        CHECK(lm_chunk_probe(read) == nullptr);
    }
}

static void check_route_observer() {
    using strata::prefill::observe_lm_routes;
    struct Sub { int64_t t0, T; };
    std::vector<int32_t> scratch, ids;
    constexpr int64_t K = 8;
    unsigned cases = 0;
    for (int64_t n : {1, 2, 7, 128, 512, 4096, 8192, 32768}) {
        ids.resize(size_t(n * K));
        std::vector<uint8_t> narrow(ids.size());
        for (size_t i = 0; i < ids.size(); ++i) {
            ids[i] = int32_t((i * 31 + i / 17) & 255u);
            narrow[i] = static_cast<uint8_t>(ids[i]);
        }
        for (int64_t chunk : {1, 3, 31, 512, 4096, 8192, 16384}) {
            std::vector<Sub> subs;
            for (int64_t r = 0; r < n; r += chunk) subs.push_back({r, std::min(chunk, n-r)});
            for (bool packed : {false, true}) {
                // The actual GPU writes byte IDs to the same backing storage.
                std::vector<int32_t> backed((narrow.size() + 3u) / 4u);
                std::memcpy(backed.data(), narrow.data(), narrow.size());
                auto read = packed ? backed.data() : ids.data();
                size_t j = 0;
                CHECK(observe_lm_routes(read, n, K, packed, subs, scratch, [&](const int32_t* got, int64_t words) {
                    if (j >= subs.size()) { CHECK(false); return; }
                    CHECK(words == subs[j].T * K);
                    CHECK(std::equal(got, got + words, ids.data() + subs[j].t0 * K));
                    if (!packed) CHECK(got == ids.data() + subs[j].t0 * K);
                    ++j;
                }));
                CHECK(j == subs.size());
                ++cases;
            }
        }
    }
    const std::array bad{
        std::vector<Sub>{}, std::vector<Sub>{{1, 1}}, std::vector<Sub>{{0, 1}, {0, 1}},
        std::vector<Sub>{{0, 1}, {1, 0}}, std::vector<Sub>{{0, 1}, {1, 2}},
        std::vector<Sub>{{0, 1}, {9, 1}}, std::vector<Sub>{{0, 1}}};
    for (const auto& subs : bad) {
        int callbacks = 0;
        CHECK(!observe_lm_routes(ids.data(), 2, K, false, subs, scratch, [&](const int32_t*, int64_t) { ++callbacks; }));
        CHECK(callbacks == 0);
        ++cases;
    }
    const std::array<Sub, 1> valid{{{0, 2}}};
    CHECK(!observe_lm_routes(nullptr, 2, K, true, valid, scratch, [](const int32_t*, int64_t) { CHECK(false); }));
    CHECK(!observe_lm_routes(ids.data(), INT64_MAX, K, true, valid, scratch, [](const int32_t*, int64_t) { CHECK(false); }));
    auto null_visit = [](const int32_t*, int64_t) { CHECK(false); };
    CHECK(!observe_lm_routes(ids.data(), 2, 0, false, valid, scratch, null_visit));
    CHECK(cases == 119);
}

static void check_debug_tail() {
    using strata::prefill::PrefillDebugTail;
    PrefillDebugTail tail;
    CHECK(tail.row == -1 && tail.pos == -1);
    tail.complete(0, 2048);
    tail.complete(2048, 4096);
    tail.complete(6144, 2048);
    CHECK(tail.row == 2047 && tail.pos == 8191);
    CHECK(tail.row != (8192 - 1) % 4096); // legacy report reads a stale row
    tail.complete(20000, 256);
    // A graceful yield before the next chunk leaves this completed row live.
    CHECK(tail.row == 255 && tail.pos == 20255);
    CHECK(tail.row != (16384 - 1) % 4096);
    tail.complete(20000, 0);
    CHECK(tail.row == 255 && tail.pos == 20255);
    tail.complete(INT64_MAX, 2);
    CHECK(tail.row == 255 && tail.pos == 20255);
}

static void check_debug_dump() {
#if defined(__linux__)
    using strata::prefill::write_prefill_dump;
    std::string err;
    const auto emit = [](std::FILE* f) { return std::fwrite("abcd", 1, 4, f) == 4; };
    char path[] = "/tmp/strata-pf-dump-XXXXXX";
    const int fd = mkstemp(path);
    CHECK(fd >= 0);
    if (fd < 0) return;
    (void) close(fd);
    CHECK(write_prefill_dump(path, "wb", "test dump", err, emit));
    CHECK(write_prefill_dump(path, "ab", "test dump", err, emit));
    if (auto* f = std::fopen(path, "rb")) {
        std::array<char, 9> replay{};
        CHECK(std::fread(replay.data(), 1, replay.size(), f) == 8);
        CHECK(std::string_view(replay.data(), 8) == "abcdabcd");
        CHECK(std::fclose(f) == 0);
    } else CHECK(false);
    // An emitter's readback error is not hidden by a subsequent close.
    auto fail = [&](std::FILE*) { err = "D2H failed"; return false; };
    CHECK(!write_prefill_dump(path, "ab", "test dump", err, fail));
    CHECK(err == "D2H failed");
    (void) unlink(path);
    err.clear();
    const auto missing_parent = std::string(path) + "/child";
    CHECK(!write_prefill_dump(missing_parent.c_str(), "ab", "test dump", err, emit));
    CHECK(err == "test dump: open failed");
    err.clear();
    CHECK(!write_prefill_dump("/dev/full", "ab", "test dump", err, emit));
    CHECK(err == "test dump: write failed");
#endif
}

int main() {
    check_chunk_only_diagnostics();
    check_route_observer();
    check_debug_tail();
    check_debug_dump();
    // the count: the model's, never above the compiled one
    CHECK(lm_expert_count(256, 512) == 256);   // GSQ-RCO Coder on the default (flash_next) geometry
    CHECK(lm_expert_count(512, 512) == 512);   // Flash-Next: as before
    CHECK(lm_expert_count(512, 256) == 256);   // never past what the tables hold
    CHECK(lm_expert_count(0, 512) == 0);

    // a 256-expert pack, 48 layers, nothing resident, nothing pinned (the small-card case of #5104): the prefetch lists 0..255 and not one id more
    const int32_t ne = lm_expert_count(256, 512);
    auto none = [](int64_t, int32_t) { return false; };
    for (int64_t l : {0, 1, 24, 47}) {
        const std::vector<int32_t> v = lm_streamed_experts(l, ne, nullptr, none);
        CHECK(v.size() == 256);
        CHECK(!v.empty() && v.front() == 0 && v.back() == 255);   // with the compiled count the list went to 511: "could not copy experts 256.. of layer 0"
    }

    // the resident-slot table is n_layers x 256: layer 1's entries sit at 256.., so layer 1 expert 5 is slot_of[1 * 256 + 5], not slot_of[1 * 512 + 5]
    std::vector<int32_t> host_res(48 * 256, -1);
    host_res[(size_t) 1 * 256 + 5] = 7;       // layer 1, expert 5 resident
    host_res[(size_t) 1 * 256 + 255] = 9;     // layer 1, the last expert resident
    host_res[(size_t) 0 * 256 + 5] = 3;       // layer 0, expert 5 resident
    {
        const std::vector<int32_t> v = lm_streamed_experts(1, ne, host_res.data(), none);
        CHECK(v.size() == 254);
        bool has5 = false, has255 = false, has6 = false;
        for (int32_t e : v) { has5 |= e == 5; has255 |= e == 255; has6 |= e == 6; }
        CHECK(!has5 && !has255 && has6);
    }
    {   // the last layer reads inside the table (a 512 stride read past its end from layer 24 on)
        const std::vector<int32_t> v = lm_streamed_experts(47, ne, host_res.data(), none);
        CHECK(v.size() == 256);
    }
    // a pinned expert is not streamed
    {
        auto pin3 = [](int64_t l, int32_t e) { return l == 2 && e == 3; };
        const std::vector<int32_t> v = lm_streamed_experts(2, ne, nullptr, pin3);
        CHECK(v.size() == 255);
        bool has3 = false;
        for (int32_t e : v) has3 |= e == 3;
        CHECK(!has3);
    }
    // One pass emits resident/pinned misses in the exact old order:
    // fully resident, pinned-only, or deterministic interleaving of tiers.
    for (int l : {0, 1, 31, 47}) for (int layout : {0, 1, 2, 3}) {
        std::vector<int32_t> slots(48 * 256, -1), expect, got;
        int expected_pin_calls = 0, pin_calls = 0;
        for (int e = 0; e < 256; ++e) {
            const bool resident = layout == 1 || (layout == 3 && (e + l) % 3 == 0);
            if (resident) slots[l * 256 + e] = e;
            else {
                ++expected_pin_calls;
                if (!(layout == 2 || (layout == 3 && (e + l) % 3 == 1))) expect.push_back(e);
            }
        }
        strata::prefill::visit_lm_streamed_experts(l, 256, slots.data(), [&](int layer, int e) {
            CHECK(layer == l);
            ++pin_calls;
            return layout == 2 || (layout == 3 && (e + l) % 3 == 1);
        }, [&](int e) { got.push_back(e); });
        CHECK(pin_calls == expected_pin_calls && got == expect);
    }
    // the old behaviour (the compiled count as the loop bound) is the bug: it lists 512 and goes past the model's table
    CHECK(lm_streamed_experts(0, 512, nullptr, none).size() == 512);


    using namespace strata::prefill;
    CHECK(lm_hc_up_view_mode(nullptr) == -1 && lm_hc_up_view_mode("") == -1);
    CHECK(lm_hc_up_view_mode("01") == -1 && lm_hc_up_view_mode("10") == -1);
    CHECK(lm_hc_up_view_mode("true") == -1 && lm_hc_up_view_mode(" 1") == -1);
    CHECK(lm_hc_up_view_mode("0") == 0 && lm_hc_up_view_mode("1") == 1);
    constexpr uint64_t rows = 512, bf16_bytes = 4u << 20, slab_bytes = 256u << 20;
    CHECK(lm_hc_up_view_bytes(1, true, 2 * rows, rows, bf16_bytes, slab_bytes, slab_bytes + bf16_bytes) == bf16_bytes);
    CHECK(lm_hc_up_view_bytes(1, true, 2 * rows, rows, bf16_bytes, slab_bytes, slab_bytes + bf16_bytes - 1) == 0);
    CHECK(lm_hc_up_view_bytes(1, true, 2 * rows, rows, bf16_bytes, slab_bytes, 0) == 0);
    CHECK(lm_hc_up_view_bytes(1, true, rows, rows, bf16_bytes, slab_bytes, UINT64_MAX) == 0);
    CHECK(lm_hc_up_view_bytes(1, true, rows + 1, rows, bf16_bytes, slab_bytes, UINT64_MAX) == bf16_bytes);
    CHECK(lm_hc_up_view_bytes(0, true, 2 * rows, rows, bf16_bytes, slab_bytes, UINT64_MAX) == 0);
    CHECK(lm_hc_up_view_bytes(1, false, 2 * rows, rows, bf16_bytes, slab_bytes, UINT64_MAX) == 0);
    CHECK(lm_hc_up_view_bytes(1, true, 2 * rows, 0, bf16_bytes, slab_bytes, UINT64_MAX) == 0);
    CHECK(lm_hc_up_view_bytes(1, true, 2 * rows, rows, 0, slab_bytes, UINT64_MAX) == 0);
    // Replay the real loop order without a device. Both halves must survive later sub-chunks;
    // throwing away the cache each new layer/super-chunk is required because scratch is reused.
    struct Ref { int token; const uint16_t* data; };
    unsigned comparisons = 0;
    for (const int chunks : {1, 2, 7, 16}) {
        unsigned restores = 0, reused = 0;
        uint16_t scratch[2] = {};
        for (int super = 0; super < 3; ++super)
            for (int layer = 0; layer < 40; ++layer) {
                LmHcUpViews<Ref> views;
                Ref compressed[2] = {{1 + super * 80 + layer * 2, nullptr}, {2 + super * 80 + layer * 2, nullptr}};
                for (int chunk = 0; chunk < chunks; ++chunk)
                    for (unsigned half = 0; half < 2; ++half) {
                        const Ref* weight = &compressed[half];
                        const auto got = views.use(half, weight, [&](const Ref& src, Ref& dst) {
                            scratch[half] = static_cast<uint16_t>(src.token);
                            dst = {src.token, &scratch[half]};
                            return true;
                        });
                        CHECK(got == (chunk == 0 ? LmHcUpView::Restored : LmHcUpView::Reused));
                        CHECK(weight->data && *weight->data == compressed[half].token);
                        CHECK(weight->token == compressed[half].token);
                        ++comparisons;
                        restores += got == LmHcUpView::Restored;
                        reused += got == LmHcUpView::Reused;
                    }
            }
        CHECK(restores == 240 && reused == 240u * (chunks - 1));
    }
    CHECK(comparisons == 6240);
    {
        LmHcUpViews<Ref> views;
        Ref x{23, nullptr}, y{29, nullptr};
        const Ref* weight = &x;
        uint16_t scratch = 0;
        auto load = [&](const Ref& src, Ref& dst) {
            scratch = static_cast<uint16_t>(src.token);
            dst = {src.token, &scratch};
            return true;
        };
        const Ref* missing = nullptr;
        CHECK(views.use(2, weight, load) == LmHcUpView::Failed && weight == &x);
        CHECK(views.use(0, missing, load) == LmHcUpView::Failed && !missing);
        CHECK(views.use(0, weight, load) == LmHcUpView::Restored && *weight->data == 23);
        weight = &y;
        CHECK(views.use(0, weight, [&](const Ref& src, Ref& dst) {
            load(src, dst);  // failed restore may already have overwritten the staging slot
            return false;
        }) == LmHcUpView::Failed && weight == &y);
        weight = &x;
        CHECK(views.use(0, weight, load) == LmHcUpView::Restored && *weight->data == 23);
        weight = &y;
        CHECK(views.use(0, weight, load) == LmHcUpView::Restored && *weight->data == 29);
        views.invalidate(0);   // stock materialization into the same slot
        scratch = 0;
        weight = &y;
        CHECK(views.use(0, weight, load) == LmHcUpView::Restored && *weight->data == 29);
    }

    if (failed) { std::fprintf(stderr, "lm_walk_rule_test: %d failed\n", failed); return 1; }
    std::printf("lm_walk_rule_test: ok\n");
    return 0;
}
