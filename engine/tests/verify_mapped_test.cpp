// CPU descriptor oracle: the graph kernels themselves need gfx1101 replay.
#include "strata/core/verify_mapped.hpp"
#include "strata/core/mtp_row_flow.hpp"
#include "strata/core/mtp_slot_graphs.hpp"
#include "strata/core/mtp_tail_fence.hpp"
#include "strata/core/mtp_adaptive.hpp"
#include "strata/kernels/mapped_copy_grid.hpp"
#include "strata/kernels/fetch_tiles.hpp"

#include "strata/kernels/qsa.hpp"
#include "strata/kernels/native_rope.hpp"
#include <algorithm>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::cerr << "failed line " << __LINE__ << ": " #x "\n"; std::abort(); } } while (0)
using strata::kernels::RopePositionLayout;
static_assert(RopePositionLayout{}.valid(12));
static_assert(RopePositionLayout{6,24}.valid(12));
static_assert(!RopePositionLayout{6,24}.valid(13));
static_assert(!RopePositionLayout{6,5}.valid(12));
static_assert(!RopePositionLayout{0,24}.valid(12));
namespace {
int launches, words, descriptors;
int stream_id;

void transfer(void* dst, const void* src, int64_t count) {
    CHECK(count > 0);
    ++descriptors;
    words += count;
    std::memcpy(dst, src, count * sizeof(int32_t));
}
}
namespace strata::kernels {
void copy_i32_from_mapped(int32_t* dst, const int32_t* src, int64_t count, void* stream) {
    CHECK(stream == &stream_id);
    ++launches;
    transfer(dst, src, count);
}
void copy_from_mapped(float* dst, const float* src, int64_t count, void* stream) {
    CHECK(stream == &stream_id);
    ++launches;
    transfer(dst, src, count);
}
void copy_from_mapped_multi(const MappedCopy* copies, int n, void* stream) {
    CHECK(stream == &stream_id && n > 0 && n <= 8);
    ++launches;
    for (int i = 0; i < n; ++i) transfer(copies[i].dst, copies[i].src, copies[i].words);
}
}

static void test_swift_verify_positions() {
    using P = strata::kernels::SwiftVerifyPositions;
    static_assert(P::q == 16 && P::kv == 2 && P::index == 4 && P::width == 22);
    for (int cap = 2; cap <= 32; ++cap) {
        for (int rows = 1; rows <= cap; ++rows) {
            const P layout{cap};
            std::vector<int32_t> got(cap * 22 + 2, -99), expected = got;
            for (int t = 0; t < rows; ++t) {
                const int32_t pos = t % 2 == 0 ? 1048576 - t : 777 + t;
                std::fill_n(expected.data() + 1 + t * 16, 16, pos);
                std::fill_n(expected.data() + 1 + cap * 16 + t * 2, 2, pos);
                std::fill_n(expected.data() + 1 + cap * 18 + t * 4, 4, pos);
                for (int lane = 31; lane >= 0; --lane) layout.write(got.data() + 1, t, lane, pos);
            }
            CHECK(got == expected);
        }
    }
    CHECK(!P::matches(16, 2, 8) && !P::matches(16, 0, 4) && P::matches(16, 2, 4));
}

// Deliberately run block zero first. Publishing the rebased pointers into
// the source list would let later blocks read the stale/partial destination.
static void test_fetch_rebase() {
    namespace tiles = strata::kernels::fetch_tiles;
    struct alignas(16) Vec { uint64_t lo, hi; };
    CHECK(!tiles::blocks(0) && !tiles::blocks(-8192) && !tiles::blocks(8192 + 16));
    CHECK(!tiles::blocks(1LL << 35));
    CHECK(tiles::blocks(1204224) == 147);
    constexpr int cap = 16;
    for (const int bytes : {8192, 1204224, 240 * 8192, 241 * 8192}) {
        const int count = bytes == 8192 ? cap : 3;
        const int per = bytes / 16;
        const int blocks = tiles::blocks(bytes);
        CHECK(blocks > 0 && blocks <= 240);
        std::vector<Vec> host(count * per), stage(count * per + 2), slot(stage.size()), ref(stage.size()), cache(stage.size());
        std::vector<uint8_t> reads(host.size());
        unsigned long long src[cap], alternate[cap], out[cap], want[cap];
        for (int i = 0; i < count * per; ++i) host[i] = {uint64_t(i), ~uint64_t(i)};
        for (int n : {0, 1, 3, 16, 8, 0}) {
            if (n > count) continue;
            std::memset(stage.data(), 0xa5, stage.size() * sizeof(Vec));
            std::memset(slot.data(), 0xcc, slot.size() * sizeof(Vec));
            ref = stage;
            cache = slot;
            std::fill(reads.begin(), reads.end(), 0);
            const bool adapt = n != 8;
            for (int k = 0; k < cap; ++k) {
                src[k] = k < n ? (uintptr_t) (host.data() + (n - 1 - k) * per) : 0;
                alternate[k] = k < n && adapt && k % 3 == 1 ? (uintptr_t) (slot.data() + 1 + (count - 1 - k) * per) : 0;
                out[k] = want[k] = 0xdeadbeef;
                if (k >= n) continue;
                want[k] = alternate[k] ? alternate[k] : (uintptr_t) (stage.data() + 1 + k * per);
                Vec* expected = alternate[k] ? cache.data() + 1 + (count - 1 - k) * per : ref.data() + 1 + k * per;
                std::memcpy(expected, (const void*) src[k], bytes);
            }
            for (int b = 0; b < blocks; ++b)
                for (int lane = 0; lane < tiles::threads; ++lane)
                    tiles::copy_lane(src, n, stage.data() + 1, per, adapt ? alternate : nullptr, out,
                                     b, blocks, lane, [&](const Vec* p) {
                                         CHECK(p >= host.data() && p < host.data() + host.size());
                                         CHECK(!reads[p - host.data()]++);
                                         return *p;
                                     });
            CHECK(std::memcmp(out, want, sizeof(out)) == 0);
            CHECK(std::memcmp(stage.data(), ref.data(), stage.size() * sizeof(Vec)) == 0);
            CHECK(std::memcmp(slot.data(), cache.data(), slot.size() * sizeof(Vec)) == 0);
            CHECK(std::count(reads.begin(), reads.end(), 1) == n * per);
        }
    }
}

// The pair graph covers an already-approved fixed chain of two. Reproduce
// stage_step_pos independently, including the exact next cell at a page,
// prompt or context boundary. No accepted prefix may pull in a rejected ID.
static void test_mtp_pair() {
    using strata::core::MtpRowFlow;
    constexpr int cap = 1048576;
    for (int t = 1; t <= 8; ++t) {
        const MtpRowFlow flow{true, t};
        for (int steps = 0; steps < 8; ++steps)
        for (bool rule : {false, true})
        for (bool direct : {false, true})
        for (const float minp : {0.f, 0.1f}) {
            const MtpRowFlow f{direct, t};
            CHECK(f.pair_eligible("1", steps, minp, rule, cap - t - 1, cap)
                  == (direct && !rule && minp == 0.f && steps == 2));
        }
        for (const char* flag : {"", "0", "1x", "2"})
            CHECK(!flow.pair_eligible(flag, 2, 0, false, 0, cap));
        CHECK(!flow.pair_eligible(nullptr, 2, 0, false, 0, cap));
        CHECK(!flow.pair_eligible("1", 2, 0, false, -1, cap));
        CHECK(!flow.pair_eligible("1", 2, 0, false, cap - t, cap));
        CHECK(!flow.pair_eligible("1", 2, 0, false, INT32_MAX - t, INT64_MAX));
        CHECK(!flow.pair_eligible("1", 2, 0, false, 0, t));
        for (int heads : {1, 16, 24, 32, 64})
        for (int p : {0, 3, 63, 8191, 32767, cap - t - 1, INT32_MAX - t - 1}) {
            const strata::kernels::MtpPairLayout layout{t, heads};
            std::vector<int32_t> tok(t+2, -1), step(4*(t+1)+2, -1), pos(heads*(t+1)+2, -1);
            std::vector<int32_t> ids(t);
            std::iota(ids.begin(), ids.end(), 100);
            for (int lane = 31; lane >= 0; --lane)
                layout.stage_lane(lane, p, ids.data(), tok.data()+1, step.data()+1, pos.data()+1);
            CHECK(tok.front() == -1 && tok.back() == -1 && std::equal(ids.begin(), ids.end(), tok.begin()+1));
            CHECK(step.front() == -1 && step.back() == -1 && pos.front() == -1 && pos.back() == -1);
            for (int i = 0; i <= t; ++i) {
                const int cell = p+i;
                const int32_t want[] = {cell, cell+1, (cell+1)/4, cell+1};
                CHECK(std::equal(want, want+4, step.begin()+1+4*i));
                for (int h = 0; h < heads; ++h) CHECK(pos[1+i*heads+h] == cell);
            }
            for (int fail : {0, 1, 2}) {
                int count = 0;
                bool ok = flow.record_pair([&](MtpRowFlow f, int start, int tail) {
                    const int j = count++;
                    CHECK(f.direct && f.pair_slot == j);
                    CHECK(f.rows == (j ? 1 : t) && f.front_row() == (j ? 0 : t-1));
                    CHECK(start == (j ? t : 0) && tail == t-1+j);
                    CHECK(step[1+tail*4] == p+t-1+j);
                    return fail != j;
                });
                CHECK(ok == (fail == 2) && count == std::min(fail+1, 2));
            }
        }
    }
}

// Compare the real plan against the prior end-of-chunk skip predicate.
static void test_prefill_packet() {
    using namespace strata::core;
    using strata::kernels::MtpSerialLayout;
    unsigned checked = 0;
    for (int t=2;t<=8;++t) {
        const MtpPrefillPacket plan{t};
        CHECK(plan.words(-1)==-1 && plan.words(INT64_MAX)==-1 && plan.words(0)==0);
        for (int n=1;n<=257;++n) for (int start : {0,3,63,8191,1048319,INT32_MAX-257}) {
            std::vector<int32_t> ids(n), packet(plan.words(n)+2,-1);
            std::iota(ids.begin(), ids.end(), 2300);
            CHECK(plan.words(n)==n + ((n+t-1)/t)*2);
            plan.encode(packet.data()+1, ids.data(), n, start);
            CHECK(packet.front()==-1 && packet.back()==-1);
            int64_t read = 0;
            for(int first=0;first<n;first+=t) {
                CHECK(plan.offset(first)==read);
                const int count = std::min(t,n-first);
                const int32_t* b = packet.data()+1+read;
                CHECK(b[0]==start+first && b[1]==1);
                int32_t tok[8], st[64], pos[256];
                std::fill_n(tok,8,-1); std::fill_n(st,64,-1); std::fill_n(pos,256,-1);
                for(int i=31;i>=0;--i) MtpSerialLayout{count,t,16}.stage_lane(i,b[0],b[1],b+2,tok,st,pos);
                for(int i=0;i<count;++i) {
                    const int cell=start+first+i;
                    CHECK(tok[i]==ids[first+i] && st[4*i]==cell && st[4*i+1]==cell+1);
                    CHECK(st[4*i+2]==(cell+1)/4 && st[4*i+3]==cell+1);
                    for(int h=0;h<16;++h) CHECK(pos[16*i+h]==cell);
                }
                for(int i=count;i<8;++i) CHECK(tok[i]==-1);
                for(int i=count*4;i<64;++i) CHECK(st[i]==-1);
                for(int i=count*16;i<256;++i) CHECK(pos[i]==-1);
                read += 2+count;
                ++checked;
            }
            CHECK(read==plan.words(n));
        }
    }
    CHECK(MtpPrefillPacket{1}.words(1)==-1 && MtpPrefillPacket{9}.words(1)==-1);
    std::cout << "MTP compact packets: " << checked << " groups matched\n";
}

static void test_mtp_prefill_slice() {
    using namespace strata::core;
    unsigned checked = 0;
    for (int chunk = 1; chunk <= 8; ++chunk) {
        for (int64_t n : {1, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 65}) {
            for (int64_t cell0 : {0, 16, 8191, 1048511}) {
                for (int64_t floor = cell0 - 2; floor <= cell0 + n + 2; ++floor) {
                    const int64_t first = mtp_first_live_chunk(n, cell0, floor, chunk);
                    CHECK(first >= 0 && first <= n && (first == n || first % chunk == 0));
                    std::vector<int64_t> ref, got;
                    for (int64_t c = 0; c < n; c += chunk) {
                        const int64_t width = std::min<int64_t>(chunk, n - c);
                        if (cell0 + c + width > floor)
                            for (int t = 0; t < width; ++t) ref.push_back(cell0 + c + t);
                    }
                    for (int64_t c = first; c < n; c += chunk) {
                        const int64_t width = std::min<int64_t>(chunk, n - c);
                        for (int t = 0; t < width; ++t) got.push_back(cell0 + c + t);
                    }
                    CHECK(ref == got);
                    ++checked;
                }
            }
        }
    }
    CHECK(mtp_first_live_chunk(17, INT64_MAX - 18, INT64_MAX, 4) == 17);
    CHECK(mtp_first_live_chunk(INT64_MAX, 0, INT64_MAX - 1, 8) == INT64_MAX - 7);
    CHECK(mtp_first_live_chunk(32768, 0, 28672, 4) == 28672); // Swift: 2,408,448 input bytes skipped.
    std::cout << "MTP prefill partition: " << checked << " live/dead ranges matched\n";
}

static void test_mtp_front_trials() {
    using namespace strata::core;
    CHECK(mtp_front_trial(nullptr) == MtpFrontTrial::None);
    for (const char* flag : {"", "01", "11", "on", " 0"})
        CHECK(mtp_front_trial(flag) == MtpFrontTrial::None);
    CHECK(mtp_front_trial("0") == MtpFrontTrial::Reference);
    CHECK(mtp_front_trial("1") == MtpFrontTrial::Candidate);
    for (int rows = 0; rows <= 8; ++rows)
        for (int n : {2048, 2560})
            for (int kv : {512, 256})
                for (int q : {8192, 4096})
                    for (int type : {8, 12, 14}) {
                        const bool expected = rows == 1 && n == 2048 && kv == 512 && q == 8192 && type == 8;
                        CHECK(mtp_qkv_shape(rows, n, kv, q, type, type, type) == expected);
                        CHECK(!mtp_qkv_shape(rows, n, kv, q, type, type, 2));
                    }
    // A partial fusion can replace only those projections whose bit was
    // returned. The selected tail still needs Q unless bit two was set.
    for (unsigned mask = 0; mask < 8; ++mask) {
        unsigned calls = 0;
        mtp_unfused_projections(mask, 2, [&](int i) { calls |= 1u << i; });
        CHECK((calls & mask) == 0 && (calls | (mask & 3)) == 3);
        CHECK(mtp_qkv_ready(mask) == bool(mask & 4));
    }
    for (auto mode : {MtpFrontTrial::None, MtpFrontTrial::Reference, MtpFrontTrial::Candidate}) {
        MtpFrontCoverage coverage;
        coverage.note(mode, 3);
        coverage.note(mode, 2);
        CHECK(coverage.total == 5 && coverage.complete() == mode);
        coverage.note(mode == MtpFrontTrial::Reference ? MtpFrontTrial::Candidate : MtpFrontTrial::Reference, 1);
        CHECK(coverage.total == 6 && coverage.complete() == MtpFrontTrial::None);
    }
}

static void mtp_slot_cache_test() {
    using Cache = strata::core::MtpSlotGraphs<int>;
    int slots[9] = {};
    int* states[8];
    std::iota(states, states + 8, slots);
    // All catch-up subsequences, widths, and injection modes must be
    // distinct keys. Compare old pointer-vector graph bindings directly.
    std::map<Cache::Key, std::vector<uintptr_t>> reference;
    for (int n = 1; n <= 8; ++n) for (unsigned mask = 0; mask < (1u << n); ++mask) {
        for (bool omit : {false, true}) {
            if (!mask && omit) continue;
            std::vector<uintptr_t> old{0, uintptr_t(n)};
            for (int i = 0; i < n; ++i) if (mask & (1u << i)) {
                ++old[0];
                old.push_back(uintptr_t(states[i]));
            }
            for (int i = 0; i < n; ++i) old.push_back(uintptr_t(states[i]));
            old.push_back(omit);
            auto key = Cache::key(states, n, mask, omit);
            CHECK(reference.emplace(key, old).second);
            for (int i = 0; i < n; ++i) {
                states[i] = slots + 8;
                CHECK(key != Cache::key(states, n, mask, omit));
                states[i] = slots + i;
            }
            CHECK(reference.at(Cache::key(states, n, mask, omit)) == old);
        }
    }
    CHECK(reference.size() == 1012);
    using strata::core::MtpSlotFronts;
    using strata::core::MtpFrontTrial;
    for (int n = 1; n <= 8; ++n) for (int c = 0; c <= n; ++c)
        for (const char* flag : {static_cast<const char*>(nullptr), "0", "1", "11"})
            for (bool profile : {false, true}) for (bool supported : {false, true}) {
                auto request = supported ? strata::core::mtp_front_trial(flag) : MtpFrontTrial::None;
                MtpSlotFronts plan(c, n, request, profile);
                bool active = c && !profile && supported && flag && !flag[1];
                bool omit = active && flag[0] == '1';
                CHECK(plan.omit() == omit);
                CHECK((plan.mode != MtpFrontTrial::None) == active);
                int calls = 0;
                CHECK(plan.record([&](bool catchup, int rows, bool skipped) {
                    CHECK(catchup == (calls == 0 && c != 0));
                    CHECK(rows == (catchup ? c : n));
                    CHECK(skipped == (catchup && omit));
                    ++calls;
                    return true;
                }));
                CHECK(calls == 1 + (c > 0));
                calls = 0;
                CHECK(!plan.record([&](bool, int, bool) { ++calls; return false; }));
                CHECK(calls == 1);
            }
    Cache cache;
    std::vector<int> retired;
    auto release = [&](int h) { retired.push_back(h); };
    auto key = [&](int i) { return Cache::key(states, 8, i, false); };
    for (int i = 0; i < 64; ++i) {
        CHECK(!cache.find_or_evict(key(i), release));
        cache.insert(key(i), 100 + i);
    }
    CHECK(retired.empty() && cache.find_or_evict(key(0), release) == 100);
    CHECK(!cache.find_or_evict(key(64), release));
    CHECK(retired.size() == 1 && retired[0] == 101);
    cache.insert(key(64), 164);
    CHECK(cache.find_or_evict(key(0), release) == 100);
    cache.clear(release);
    CHECK(!cache.find_or_evict(key(0), release));
    cache.clear(release);
    std::sort(retired.begin(), retired.end());
    CHECK(retired.size() == 65);
    for (int i = 0; i < 65; ++i) CHECK(retired[i] == 100 + i);
}

int main() {
    test_swift_verify_positions();
    mtp_slot_cache_test();
    for (bool native : {false, true}) for (bool hc_ready : {false, true})
        for (bool early_branch : {false, true}) {
            using strata::core::mtp_reuse_routed_q81;
            using strata::core::mtp_shared_q81_mode;
            using strata::core::MtpFrontTrial;
            const bool ok = native && !hc_ready && !early_branch;
            CHECK(mtp_shared_q81_mode("0", native, hc_ready, early_branch, false, true) ==
                  (ok ? MtpFrontTrial::Reference : MtpFrontTrial::None));
            CHECK(mtp_shared_q81_mode("1", native, hc_ready, early_branch, false, true) ==
                  (ok ? MtpFrontTrial::Candidate : MtpFrontTrial::None));
            CHECK(mtp_shared_q81_mode("1", native, hc_ready, early_branch, true, true) == MtpFrontTrial::None);
            CHECK(mtp_shared_q81_mode("1", native, hc_ready, early_branch, false, false) == MtpFrontTrial::None);
            CHECK(mtp_reuse_routed_q81("1", native, hc_ready, early_branch) == (native && !hc_ready && !early_branch));
            CHECK(!mtp_reuse_routed_q81(nullptr, native, hc_ready, early_branch));
            CHECK(!mtp_reuse_routed_q81("0", native, hc_ready, early_branch));
            CHECK(!mtp_reuse_routed_q81("11", native, hc_ready, early_branch));
        }
    // The ordinary legacy round still uploads/selects its dynamic row;
    // only later steps may read the final tail from R_[0]. Direct flow
    // already had that behavior independent of the new flag.
    for (bool direct : {false, true}) for (bool retained : {false, true}) {
        strata::core::MtpRowFlow flow{direct, 3, -1, retained};
        float r[2]{3.f, 4.f}, rin[2]{5.f, 6.f};
        CHECK(flow.keep_tail() == (direct || retained));
        CHECK(flow.next(r, rin) == (direct || retained ? r : rin));
        CHECK(flow.front_row() == (direct ? 2 : 0));
        CHECK(flow.needs_tail_record() == !direct);
    }
    {
        strata::core::MtpTailFence<int> left, right;
        int creates = 0, records = 0, waits = 0, destroys = 0;
        auto create = [&] { return ++creates; };
        auto record = [&](int e) { CHECK(e == 1); ++records; return true; };
        auto wait = [&](int e) { CHECK(e == 1); ++waits; return true; };
        CHECK(left.wait(wait) && right.wait(wait) && !waits);
        CHECK(!left.record([] { return 0; }, record) && !records);
        CHECK(!left.record(create, [](int) { return false; }) && creates == 1);
        CHECK(left.record(create, record) && creates == 1 && records == 1);
        CHECK(!left.record(create, record) && records == 1);
        CHECK(right.wait(wait) && !waits);
        CHECK(!left.wait([](int) { return false; }) && !left.record(create, record));
        CHECK(left.wait(wait) && left.wait(wait) && waits == 1);
        CHECK(left.record(create, record) && creates == 1 && records == 2);
        left.drained(); // existing stream sync (idle) also clears ownership
        CHECK(left.wait(wait) && waits == 1);
        left.release([&](int e) { CHECK(e == 1); ++destroys; });
        left.release([&](int) { CHECK(false); });
        CHECK(destroys == 1);
    }
    {
        strata::core::MtpAdaptiveSpec left, right;
        const auto cap = [&](auto& state, int p, int a) { return state.cap(p, a, 2, .45f, .62f); };
        CHECK(cap(left, 1, 0) == 2); left.record(1, 2);
        CHECK(cap(left, 2, 0) == 2); left.record(2, 2);
        CHECK(cap(left, 3, 0) == 1); left.record(3, 1);
        CHECK(cap(right, 3, 0) == 2);
        CHECK(cap(left, 1, 0) == 2); // rewind resets the historical policy only for this slot
        CHECK(left.cap(1, 0, 0, .45f, .62f) == 0);
    }
    test_prefill_packet();
    test_mtp_prefill_slice();
    test_mtp_front_trials();
    test_mtp_pair();
    test_fetch_rebase();
    using namespace strata::core;
    // A direct MTP round borrows the verifier rows and only uploads the
    // catch-up tokens, steps and positions. Poison unused staging and all
    // rejected rows so an accidental row-zero or max-T selection is visible.
    {
        using Flow = MtpRowFlow;
        CHECK(!Flow::eligible(nullptr, "gfx1101", 32, true, false, false, false));
        CHECK(!Flow::eligible("1x", "gfx1101", 32, true, false, false, false));
        CHECK(!Flow::eligible("1", "gfx11010", 32, true, false, false, false));
        CHECK(!Flow::eligible("1", "gfx1101", 64, true, false, false, false));
        for (int flags = 0; flags < 16; ++flags)
            CHECK(Flow::eligible("1", "gfx1101:xnack-", 32, flags & 1, flags & 2, flags & 4, flags & 8)
                  == (flags == 1));
        for (int mt = 2; mt <= 8; ++mt)
        for (int T = 1; T <= mt; ++T)
        for (bool direct : {false, true})
        for (int a = direct ? T - 1 : 0; a < T; ++a) {
            constexpr int heads = 16, stride = 4 * 2048;
            const Flow route{direct, T};
            const int ra = 2 * mt - 1;
            std::vector<int32_t> host(2 * mt * heads), dst(host.size(), -1), steps(8 * mt, -1), tokens(mt, -1);
            std::iota(host.begin(), host.end(), 19);
            std::copy_n(host.begin() + a * heads, heads, host.begin() + ra * heads);
            const int expected_step[4] = {201+a, 202+a, (202+a)/4, 202+a};
            std::vector<int32_t> records(8 * mt, -99);
            for (int t = 0; t < T; ++t) {
                const int rec[4] = {201+t, 202+t, (202+t)/4, 202+t};
                std::copy_n(rec, 4, records.data() + 4*t);
            }
            std::copy_n(expected_step, 4, records.data() + 4*ra);
            std::vector<float> win(mt * stride, -1), rin(mt * stride, -2), r(stride, -3);
            std::iota(win.begin(), win.begin() + T * stride, 1.f);
            int32_t row[2] = {-1, -1}, from[2] = {a, 0};
            const strata::kernels::MappedCopy in[7] = {
                {tokens.data(), host.data(), T}, {steps.data(), records.data(), T * 4}, {dst.data(), host.data(), T * heads},
                {row, from, 2}, {rin.data(), win.data(), T * stride},
                {steps.data() + ra * 4, records.data() + ra * 4, 4},
                {dst.data() + ra * heads, host.data() + ra * heads, heads}};
            launches = words = descriptors = 0;
            const float* input = route.stage(in, &stream_id);
            const bool duplicate = !direct && T > 1;
            CHECK(route.needs_tail_record() == duplicate);
            CHECK(launches == 1 && descriptors == (direct ? 3 : duplicate ? 7 : 5));
            CHECK(words == T * (heads + 5) + (direct ? 0 : T * stride + 2) + (duplicate ? heads + 4 : 0));
            if (!duplicate) CHECK(steps[4*ra] == -1 && dst[ra*heads] == -1);
            CHECK(input == (direct ? win.data() : rin.data()) && std::equal(win.begin(), win.begin() + T * stride, input));
            CHECK(rin.back() == (direct || T < mt ? -2 : win.back()));
            CHECK(row[0] == (direct ? -1 : a) && row[1] == (direct ? -1 : 0));
            CHECK(route.front_row() == (direct ? T - 1 : 0));
            CHECK(std::equal(host.begin(), host.begin() + T, tokens.begin()));
            CHECK(std::equal(records.begin(), records.begin() + T * 4, steps.begin()));
            CHECK(std::equal(host.begin(), host.begin() + T * heads, dst.begin()));
            CHECK(std::equal(expected_step, expected_step+4, steps.begin() + route.step_row(mt) * 4));
            CHECK(std::equal(host.begin() + a * heads, host.begin() + (a + 1) * heads,
                             dst.begin() + route.step_row(mt) * heads));
            std::copy_n(input + (T - 1) * stride, stride, r.data());
            for (int j = 1; j < mt - 1; ++j) {
                if (!direct) std::copy(r.begin(), r.end(), rin.begin());
                const auto* next = route.next(r.data(), rin.data());
                CHECK(next == (direct ? r.data() : rin.data()) && std::equal(r.begin(), r.end(), next));
                for (float& f : r) f += 7.f;
            }
            CHECK(route.reuse_q8(true, false) == direct);
            CHECK(!route.reuse_q8(false, false) && !route.reuse_q8(true, true));
        }
    }
    std::mt19937 gen(945);
    {
        int rows[16];
        std::iota(rows, rows + 16, 0);
        std::vector<int32_t> src(16 * 18), dst(src.size(), -1);
        std::iota(src.begin(), src.end(), 1);
        launches = words = descriptors = 0;
        copy_commit_ranges(rows, 16, 18, dst.data(), src.data(), &stream_id, true);
        CHECK(launches == 1 && descriptors == 1 && words == 16 * 18 && dst == src);
    }
    using namespace strata::kernels;
    for (int heads = 1; heads <= 257; ++heads) {
        const QsaTokenLayout layout(heads);
        CHECK(layout.step_offset >= heads && layout.step_offset < heads + 4 && layout.step_offset % 4 == 0);
        std::vector<int32_t> host(layout.words + 1, 0), device(layout.words + 1, -1);
        host.back() = 42;
        for (int pos : {0, 31, 32, 131071}) {
            std::fill_n(host.begin(), heads, pos + 7);
            std::iota(host.begin() + layout.step_offset, host.end() - 1, pos);
            std::memcpy(device.data(), host.data(), layout.words * sizeof(int32_t));
            CHECK(device.back() == -1 && host[layout.step_offset + kStepCount] == 42);
            for (int i = 0; i < heads; ++i) CHECK(device[i] == pos + 7);
            for (int i = 0; i < kStepCount; ++i) CHECK(device[layout.step_offset + i] == pos + i);
        }
    }

    for (int n = 1; n <= 8; ++n) {
        for (int rep = 0; rep < 512; ++rep) {
            MappedGrid grid{};
            int counts[8] = {};
            for (int i = 0; i < n; ++i) {
                const int64_t size = rep == 0 ? 32768 : rep == 1 ? 0 : gen() % 45000;
                counts[i] = std::min<int64_t>(32, (size + 1023) / 1024);
                grid.add(i, size);
            }
            int block = 0;
            for (int i = 0; i < n; ++i)
                for (int x = 0; x < counts[i]; ++x) {
                    const auto slice = grid.locate(block++);
                    CHECK(slice.copy == i && slice.local == x && slice.width == counts[i]);
                }
            CHECK(grid.total == block);
        }
    }
    MappedGrid skew{};
    for (int i = 0; i < 7; ++i) skew.add(i, i == 4 ? 51200 : 16);
    CHECK(skew.total == 38);
    for (int i = 0; i < 3000; ++i) {
        const int S = 1 + gen() % 16, stride = 3 + gen() % 78;
        int slots[40], rows[16], groups = 0;
        std::iota(slots, slots + 40, 0);
        std::shuffle(slots, slots + 40, gen);
        for (int t = 0; t < S; ++t) {
            if (!t || gen() % 4 != 0) ++groups;
            rows[t] = slots[groups - 1];
        }
        std::vector<int32_t> src(40 * stride), a(src.size(), -1), b(a);
        std::iota(src.begin(), src.end(), 1);
        launches = words = descriptors = 0;
        copy_commit_ranges(rows, S, stride, a.data(), src.data(), &stream_id, false);
        CHECK(launches == groups && descriptors == groups && words == groups * stride);
        int contiguous = 1;
        for (int j = 1; j < groups; ++j)
            if (slots[j] != slots[j - 1] + 1) ++contiguous;
        launches = words = descriptors = 0;
        copy_commit_ranges(rows, S, stride, b.data(), src.data(), &stream_id, true);
        CHECK(launches == (contiguous + 7) / 8 && descriptors == contiguous &&
              words == groups * stride && a == b);
        // Nonzero first row, unused slots, and a group split inside a run.
        const int first = gen() % S;
        std::vector<float> tails(40 * stride), snaps(40 * 3 * stride, -1);
        std::iota(tails.begin(), tails.end(), 1.0f);
        launches = words = 0;
        copy_tail_snapshots(rows, first, S, 3, 1, stride, snaps.data(),
                            [&](int t) { return tails.data() + rows[t] * stride; }, &stream_id);
        int active_count = 0;
        for (int slot = 0; slot < 40; ++slot) {
            const bool active = std::find(rows + first, rows + S, slot) != rows + S;
            active_count += active;
            for (int j = 0; j < 3 * stride; ++j) {
                const float expected = active && j / stride == 1 ? tails[slot * stride + j - stride] : -1;
                CHECK(snaps[slot * 3 * stride + j] == expected);
            }
        }
        CHECK(launches == (active_count + 7) / 8 && words == active_count * stride);
        for (int t = 0; t < 40; ++t) {
            const bool active = std::find(rows, rows + S, t) != rows + S;
            for (int j = t * stride; j < (t + 1) * stride; ++j) CHECK(b[j] == (active ? src[j] : -1));
        }
    }
    for (bool branch : {false, true})
    for (int T = 1; T <= 16; ++T)
    for (int nh : {8, 32, 64})
    for (int nkv : {0, 4, 16})
    for (int iq : {0, 8, 32}) {
        const int mt = 16, steps = 21, dim = nh + nkv + iq;
        std::vector<int32_t> src(mt * (dim + steps)), pos(mt * dim, -1), step(T * steps), tok(T, -1);
        std::iota(src.begin(), src.end(), 19);
        launches = words = 0;
        copy_window_inputs(T, mt, nh, nkv, iq, steps, branch ? nullptr : tok.data(), src.data(), step.data(),
                           src.data(), pos.data(), src.data(), &stream_id);
        const int copied = nkv <= nh && iq <= nh ? T : mt;
        CHECK(launches == 1 && words == copied * dim + T * (steps + !branch));
        CHECK(std::equal(step.begin(), step.end(), src.begin()));
        for (int j = 0; j < T; ++j) CHECK(tok[j] == (branch ? -1 : src[j]));
        int offset = 0;
        for (int width : {nh, nkv, iq}) {
            for (int j = 0; j < mt * width; ++j)
                CHECK(pos[offset + j] == (j < copied * width ? src[offset + j] : -1));
            offset += mt * width;
        }
    }
    // The packed launch assigns only useful blocks to each copy, but the
    // per-copy grid stride must still cover every word/vector exactly once.
    using namespace strata::kernels;
    alignas(16) int32_t da[4] = {}, sa[4] = {};
    MappedCopy c[8] = {{da, sa, 32768}, {da, sa, 64}, {da, sa, 64}, {da, sa, 64}};
    auto grid = mapped_copy_grid(c, 4, 256);
    CHECK(grid.blocks == 35 && grid.end[0] == 32 && grid.end[1] == 33 && grid.end[2] == 34 && grid.end[3] == 35);
    for (int k = 0; k < 2000; ++k) {
        const int n = 1 + gen() % 8;
        for (int i = 0; i < n; ++i) {
            int64_t w = gen() % 100000;
            if (k % 4 == 0) w &= ~3ll;
            if (i % 3 == 0 && k % 3 == 0) w = 0;
            c[i] = {da + (gen() % 2), sa, w};
        }
        grid = mapped_copy_grid(c, n, 256);
        unsigned prev = 0;
        for (int i = 0; i < n; ++i) {
            const bool vec = c[i].words % 4 == 0 && c[i].dst == da;
            const int64_t units = vec ? c[i].words / 4 : c[i].words;
            const unsigned blocks = grid.end[i] - prev;
            CHECK(blocks == (units ? std::min<int64_t>(32, (units + 255) / 256) : 0));
            if (units) {
                std::vector<uint8_t> visits(units);
                for (unsigned b = prev; b < grid.end[i]; ++b)
                    for (unsigned t = 0; t < 256; ++t)
                        for (int64_t j = (b - prev) * 256 + t; j < units; j += blocks * 256) ++visits[j];
                CHECK(std::all_of(visits.begin(), visits.end(), [](int v) { return v == 1; }));
            }
            prev = grid.end[i];
        }
        CHECK(grid.blocks == prev);
    }
    c[0] = {da, sa, INT64_MAX};
    CHECK(mapped_copy_grid(c, 1, 256).blocks == 32);
    CHECK(mapped_copy_grid(c, 0, 256).blocks == 0 && mapped_copy_grid(c, 9, 256).blocks == 0);
    std::cout << "18 staged expert plans, 257 QSA layouts, 4096 grids, 3000 commit/snapshot layouts, 864 input shapes + 2000 packed grids OK\n";
}
