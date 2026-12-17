#include "strata/core/df2_host_log.hpp"
#include "strata/core/df2_round_profile.hpp"

#include "strata/kernels/dflash2.hpp"
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <cstring>

#define CHECK(v) do { if (!(v)) { std::fprintf(stderr, "failed at %d: %s\n", __LINE__, #v); std::abort(); } } while (0)

using namespace strata::core;
static void lineage(int width) {
    constexpr int n = 825;
    std::vector<int8_t> q(n*width);
    std::vector<float> d(n*(width/32));
    for (size_t i = 0; i < q.size(); ++i) q[i] = int8_t((i*17 + i/width*7) % 255 - 127);
    for (size_t i = 0; i < d.size(); ++i) {
        const uint32_t bits = static_cast<uint32_t>(i * 2654435761u);
        std::memcpy(&d[i], &bits, sizeof(bits)); // includes exceptional and non-normal FP values
    }
    Df2HostLog log;
    CHECK(log.store(249, 8, width, q.data()+249*width, d.data()+249*(width/32)));
    CHECK(log.store(257, 64, width, q.data()+257*width, d.data()+257*(width/32)));
    CHECK(log.store(778, 47, width, q.data()+778*width, d.data()+778*(width/32)));
    CHECK(!log.logged(-1) && !log.logged(248) && !log.logged(321) && !log.logged(700));
    CHECK(!log.store(-1, 1, width, q.data(), d.data()));
    CHECK(!log.store(249, 1, width == 2048 ? 2560 : 2048, q.data(), d.data()));
    CHECK(log.bytes() == 3ull * 256 * (width + width/8 + 1));
    CHECK(log.charge() == 3ull * 256 * (2560 + 320 + 1));
    std::vector<int32_t> positions;
    for (int i=0; i<n; ++i) {
        const bool expected = (i>=249 && i<321) || i>=778;
        CHECK(log.logged(i) == expected);
        if (expected && i % 11 != 0) positions.push_back(i);
    }
    std::vector<int8_t> outq(positions.size() * width);
    std::vector<float> outd(positions.size() * (width/32));
    CHECK(log.gather(positions, width, outq.data(), outd.data()));
    for (size_t i=0; i<positions.size(); ++i) {
        CHECK(!std::memcmp(outq.data()+i*width, q.data()+positions[i]*width, width));
        CHECK(!std::memcmp(outd.data()+i*(width/32), d.data()+positions[i]*(width/32), width/8));
    }
    CHECK(!log.gather({320,321}, width, outq.data(), outd.data()));
    Df2HostLog parked = log;
    log.truncate(790);
    CHECK(!log.logged(790) && log.logged(789) && parked.logged(790));
    CHECK(log.chunks[0] == parked.chunks[0] && log.chunks[3] != parked.chunks[3]);
    log.truncate(256);
    CHECK(log.logged(255) && !log.logged(256) && parked.logged(256));
    CHECK(log.store(255, 8, width, q.data(), d.data()));
    CHECK(log.gather({255,256,257,258},width,outq.data(),outd.data()));
    CHECK(!std::memcmp(outq.data(),q.data(),4*width));
    CHECK(parked.gather({255,256,257,258},width,outq.data(),outd.data()));
    CHECK(!std::memcmp(outq.data(),q.data()+255*width,4*width));
    // A shared tail with no logged rows at or after the cut does not detach.
    Df2HostLog clean = parked;
    clean.truncate(826);
    CHECK(clean.chunks[3] == parked.chunks[3]);
    parked.hist = {2,5,1};
    CHECK(parked.charge() == 3ull * 256 * (2560 + 320 + 1) + parked.hist.capacity() * 4);
    const int32_t other[] = {2,5,7,4};
    CHECK(parked.covers(nullptr, 0) && !parked.covers(nullptr, 1));
    CHECK(parked.covers(other, 2) && !parked.covers(other, 3) && !parked.covers(other, 4));
    log.truncate(0);
    CHECK(!log.logged(0) && !log.logged(255) && !log.logged(256));
}

// A retained column must keep its tap, physical eight-column lane, position,
// scale and tag. Compare a tagged full ring including 64 possible cuts,
// not just the number of launches. This is an index oracle, not GPU math.
static void boundary_oracle() {
    constexpr int slots = 2064, epoch = 7;
    for (int over = 0; over < 64; ++over) for (bool logging : {false, true}) {
        const int n = slots + over, start = 2061;
        std::vector<int64_t> tags(slots, -1), payload(slots, -1);
        for (int r0 = 0; r0 < n; r0 += 64) {
            const int m = std::min(n-r0, 64);
            const auto d = df2_context_tail(true, logging, n-r0, m, slots);
            if (logging) CHECK(d.drop_fc == 0);
            const int first = d.drop_kv - d.drop_fc;
            for (int j = 0; j < m - d.drop_kv; ++j) {
                const int p = start + r0 + d.drop_kv + j, slot = p % slots;
                const int fc_tap = r0 + d.drop_fc + first + j;
                const int old_lane = (p - start - r0) % 8;
                CHECK(old_lane == j % 8 && old_lane == (first + j) % 8);
                CHECK(std::min(8, m - (j + d.drop_kv - old_lane)) ==
                      std::min(8, m - d.drop_kv - (j - j%8)));
                tags[slot] = (int64_t(epoch) << 32) | p;
                payload[slot] = int64_t(fc_tap) * 2048 + j%8;
            }
        }
        for (int i = over; i < n; ++i) {
            const int pos = start + i, slot = pos % slots;
            CHECK(tags[slot] == ((int64_t(epoch) << 32) | pos));
            CHECK(payload[slot] == int64_t(i) * 2048 + i%8);
        }
    }
}

static void plans() {
    for (int n : {9, 63, 64, 65, 2063, 2064, 2065, 2071, 2072, 2112, 4097, 8192, 32768, 1048576}) {
        for (bool logging : {false,true}) {
            std::vector<int> slots(2064,-1);
            int logged = 0;
            for (int r0=0; r0<n; r0+=64) {
                const int m = std::min(64, n-r0);
                const auto keep = df2_context_tail(true,logging,n-r0,m,2064);
                const auto base = df2_context_tail(false,logging,n-r0,m,2064);
                CHECK(base.drop_kv == 0 && base.drop_fc == 0);
                CHECK(keep.drop_fc % 8 == 0 && keep.drop_kv % 8 == 0);
                CHECK(keep.drop_fc <= keep.drop_kv && keep.drop_kv <= m);
                if (logging) { CHECK(!keep.drop_fc); logged += m; }
                for (int i=keep.drop_kv; i<m; ++i) slots[(r0+i)%2064] = r0+i;
            }
            CHECK(logged == (logging ? n : 0));
            for (int p=std::max(0,n-2064); p<n; ++p) CHECK(slots[p%2064] == p);
        }
    }
}
// Fake monotonic events: only stamps *inside* draft rounds allocate or record.
// Check reuse at the eight-layer upper bound and atomic rejection of errors.
static void profiling() {
    Df2RoundProfile<int> p;
    int made=0, recorded=0;
    auto stamp=[&](const char* name, bool fail=false) {
        p.stamp(name,[&](int& e) { e=++made; return true; },
                    [&](int) { ++recorded; return !fail; });
    };
    auto elapsed=[](int a, int b, float& ms){ms=0.25f; return b==a+1;};
    for(int i=0;i<100000;++i) stamp("unused");
    CHECK(!made && !recorded);
    for(int r=0;r<256;++r) {
        p.start();
        stamp("start");
        for(int i=1;i<132;++i) stamp(i%2?"odd":"even");
        p.seal();
        stamp("unused");
        CHECK(p.harvest(elapsed));
        CHECK(made==132 && recorded==(r+1)*132);
    }
    CHECK(p.rounds==256 && p.total.size()==2 && p.total[0].second==256*66*.25 && p.total[1].second==256*65*.25);
    const auto before=p.total;
    p.start(); stamp("start"); stamp("odd"); stamp("error",true); stamp("late"); p.seal();
    CHECK(!p.harvest(elapsed));
    p.start(); stamp("start"); stamp("odd"); stamp("late"); p.seal();
    CHECK(!p.harvest([](int a,int,float& ms){ms=.125f;return a!=2;}));
    p.start(); stamp("start"); stamp("odd"); p.seal();
    CHECK(!p.harvest([](int,int,float& ms){ms=-1.f;return true;}));
    p.start(); for(int i=0;i<200;++i) stamp("overflow"); p.seal();
    CHECK(!p.harvest(elapsed));
    CHECK(p.rounds==256 && p.dropped==4 && p.total==before && made==132);
    p.start();stamp("start"); stamp("changed");p.seal();CHECK(p.harvest(elapsed));
    CHECK(p.total.size()==3 && p.total[2].second==.25 && p.rounds==257);
    Df2RoundProfile<int> broken;
    broken.start(); broken.stamp("start",[](int&){return false;},[](int){return true;}); broken.seal();
    CHECK(!broken.harvest(elapsed) && broken.dropped==1);
}

static void handoff_plans() {
    constexpr int B=64, slots=2064;
    for (int n=1;n<=8193;++n) for (bool log:{false,true}) {
        const int64_t first=df2_first_context_batch(log,n,slots,B);
        unsigned records=0, waits=0;
        bool pending[2]={false,false};
        for (int r=0;r<n;r+=B) {
            CHECK((r>=first)==(log || r+std::min(B,n-r)>n-slots));
            if(!log) continue;
            const int s=(r/B)&1;
            CHECK(pending[s]==(r>=2*B));
            waits+=pending[s];
            pending[s]=df2_log_needs_fence(n-r,B);
            records+=pending[s];
        }
        CHECK(records==waits && !pending[0] && !pending[1]);
        CHECK(records==(log ? unsigned(std::max(0,(n+B-1)/B-2)) : 0u));
    }
    CHECK(df2_first_context_batch(false,1048576,slots,B)==16351*B);
    for (int d=1;d<=7;++d) {
        CHECK(df2_warm_graphs(false,d)==8 && df2_warm_graphs(true,d)==d+1);
        for (int w=1;w<=8;++w) {
            const bool prepared=w<=df2_warm_graphs(true,d);
            CHECK(prepared || w>d+1);
        }
    }
    for (int d:{-1,0,8,9,123456}) CHECK(df2_warm_graphs(true,d)==8);
}

// Compare every old physical column and matrix offset, including poisoned
// padding at the last tile. Verify valid writes cover exactly [0,ncols).
static void context_grid() {
    using namespace strata::kernels;
    for (int cols = 1; cols <= 64; ++cols) {
        for (int in : {2048, 10240}) {
            const int out = in == 2048 ? 256 : 2048;
            CHECK(df2_swift_grid_shape(in == 2048 ? 2 : 1,in,out,out,cols) == (cols > 8));
            int seen[64] = {};
            for (int i = 0; i < cols; i += 8) {
                const auto t = df2_swift_grid_tile(i/8, cols, in, out);
                CHECK(t.cols == std::min(cols-i,8));
                for (int lane=0;lane<8;++lane) {
                    CHECK(t.q + lane*in == (i+lane)*in);
                    CHECK(t.d + lane*(in/32) == (i+lane)*(in/32));
                    CHECK(t.y + lane*out == (i+lane)*out);
                    if (lane < t.cols) ++seen[i+lane];
                }
            }
            for (int i=0;i<64;++i) CHECK(seen[i] == (i<cols));
        }
    }
    CHECK(!df2_swift_grid_shape(1,12800,2560,0,64));
    CHECK(!df2_swift_grid_shape(2,2048,256,512,64));
    CHECK(!df2_swift_grid_shape(2,2048,256,256,65));
    CHECK(!df2_swift_grid_shape(2,2048,256,256,0));
    CHECK(!df2_swift_grid_shape(3,2048,256,256,64));
    for (int n=1;n<=2064;++n) {
        int tiles=0;
        for (int from=0;from<n;from+=64) {
            const int m=std::min(64,n-from);
            for(int j=0;j<m;++j) CHECK((j&7)==((from+j)&7));
            ++tiles;
        }
        CHECK(tiles==(n+63)/64);
    }
}

// Sparse COW must never revive a hole or copy rows about to be discarded.
// Compare every public read against an independent owner-per-row model.
static void swift_sparse_cow() {
    constexpr int width=2048, rows=517;
    struct Branch { Df2HostLog log; std::array<int,rows> expected{}; };
    Branch branches[3];
    std::mt19937 rng(12);
    std::vector<int8_t> q(rows*width), outq(q.size());
    std::vector<float> d(rows*(width/32)), outd(d.size());
    std::vector<int32_t> index;
    for(int t=1;t<=512;++t) {
        auto& b=branches[rng()%3];
        const int p=int(rng()%rows);
        if (t%5==0) b=branches[rng()%3];
        else if (t%7==0) {
            b.log.truncate(p);
            std::fill(b.expected.begin()+p,b.expected.end(),0);
        } else {
            const int count=std::min(rows-p,1+int(rng()%128));
            std::memset(q.data(),t,count*width);
            std::memset(d.data(),t+1,count*(width/8));
            CHECK(b.log.store(p,count,width,q.data(),d.data()));
            std::fill_n(b.expected.begin()+p,count,t);
        }
        for (const auto& branch : branches) {
            index.clear();
            for(int i=0;i<rows;++i) {
                CHECK(branch.log.logged(i)==bool(branch.expected[i]));
                if (branch.expected[i]) index.push_back(i);
            }
            CHECK(branch.log.gather(index,width,outq.data(),outd.data()));
            for (size_t i=0;i<index.size();++i) {
                const int id=branch.expected[index[i]];
                CHECK(uint8_t(outq[i*width])==uint8_t(id) && uint8_t(outq[(i+1)*width-1])==uint8_t(id));
                const auto* bytes=reinterpret_cast<const uint8_t*>(outd.data()+i*(width/32));
                CHECK(bytes[0]==uint8_t(id+1) && bytes[width/8-1]==uint8_t(id+1));
            }
        }
    }
    Df2HostLog a;
    CHECK(a.store(0,256,width,q.data(),d.data()));
    const auto original=a.chunks[0];
    const auto kept=original->without(13,252);
    for (size_t i=0;i<256;++i) {
        CHECK(original->ok[i]==1);
        CHECK(kept->ok[i]==(i<13 || i>=252));
    }
    CHECK(kept->bytes()==256u*(2048+256+1));
}

// Compare the coalesced upload plan with the original ring-indexed
// gather. Absolute positions (including wrap) and physical 8-column tile
// boundaries must still select the same tap row and log destination.
static void deferred_replay() {
    constexpr int host_ring = 2048;
    for (int base : {0, 1, 7, 8, 1980, 1984, 2014, 2047, 1048575}) {
        for (int count = 1; count <= 2047; ++count) {
            int uploaded = 0, calls = 0, blocks = 0;
            for (int off = 0; off < count; off += 64) {
                const int m = std::min(64, count - off);
                const auto s = df2_deferred_replay_span(base + off, m, host_ring);
                CHECK(s.first > 0 && s.second >= 0 && s.first + s.second == m);
                CHECK(s.slot >= 0 && s.slot + s.first <= host_ring);
                for (int lane = 0; lane < m; ++lane) {
                    const int original = (base + off + lane) % host_ring;
                    const int staged = lane < s.first ? s.slot + lane : lane - s.first;
                    CHECK(staged == original);
                    CHECK((off + lane) % 8 == lane % 8);
                    CHECK(std::min(8, count - (off + (lane/8)*8)) ==
                          std::min(8, m - (lane/8)*8));
                }
                uploaded += m;
                calls += 1 + (s.second > 0);
                ++blocks;
            }
            CHECK(uploaded == count && blocks == (count+63)/64 && calls <= blocks+1);
        }
    }
}

static void stash_ledger() {
    Df2HostStash actual;
    std::vector<Df2HostLog> old;
    std::minstd_rand r(903);
    int8_t q[2560]{};
    float d[80]{};
    for (int i=0; i<4096; ++i) {
        const unsigned mode = r()%19;
        if (mode == 0) { actual.clear(); old.clear(); }
        else if (mode < 5 && !old.empty()) {
            const size_t at = r()%old.size();
            auto log = actual.take(at);
            CHECK(log.hist == old[at].hist && log.charge() == old[at].charge() && log.bytes() == old[at].bytes());
            old.erase(old.begin()+at);
        } else {
            Df2HostLog log;
            log.hist.assign(128 + r()%399, i);
            if (r()%2) log.hist.reserve(1024 + r()%2048);
            CHECK(log.store(r()%3 * 256,1,i%3 ? 2048 : 2560,q,d));
            auto original = log;
            original.hist.reserve(log.hist.capacity());
            old.push_back(std::move(original));
            const uint64_t budget = (uint64_t)(r()%6) * 1048576;
            uint64_t total = 0;
            size_t evicted = 0;
            for (const auto& l : old) total += l.charge();
            while (total > budget) {
                total -= old.front().charge();
                old.erase(old.begin());
                ++evicted;
            }
            CHECK(actual.push(std::move(log),budget) == evicted);
        }
        CHECK(actual.size() == old.size());
        uint64_t bytes = 0;
        for (size_t j=0; j<old.size(); ++j) {
            CHECK(actual[j].covers(old[j].hist.data(),old[j].hist.size()));
            CHECK(actual[j].charge() == old[j].charge());
            bytes += old[j].bytes();
        }
        CHECK(actual.bytes() == bytes);
    }
}

int main() {
    stash_ledger();
    deferred_replay();
    swift_sparse_cow();
    context_grid();
    handoff_plans();
    profiling();
    lineage(2048);
    lineage(2560);
    plans();
    boundary_oracle();
    std::puts("DFlash2 log, rewind, sparse restore and context tail passed");
}
