#include "strata/ngram/ple_reader.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <random>
#include <string>
#include <unistd.h>
#include <sys/vfs.h>
#include <linux/magic.h>
#include <vector>
constexpr uint32_t N=160001536, W=136, A=192;
int main(int argc, char** argv) {
    const bool hints = argc == 2 && std::strcmp(argv[1], "--lookahead") == 0;
    const bool lazy = argc == 2 && std::strcmp(argv[1], "--lazy") == 0;
    const bool dense = argc == 2 && std::strcmp(argv[1], "--dense") == 0;
    const bool boundary = argc == 2 && std::strcmp(argv[1], "--dense-boundary") == 0;
    if (argc > 1 && !hints && !lazy && !dense && !boundary) return 1;
    char path[]="/tmp/arch-ple-fixture-XXXXXX";
    const int fd=mkstemp(path);
    if (fd < 0) { std::perror("mkstemp"); return 2; }
    struct Scratch { const char* path; int fd; ~Scratch() { close(fd); unlink(path); } } cleanup{path, fd};
    struct statfs fs{};
    if (fstatfs(fd, &fs) || fs.f_type != TMPFS_MAGIC) {
        std::fputs("direct_probe requires tmpfs at /tmp; refusing to write elsewhere\n", stderr);
        return 2;
    }
    if (ftruncate(fd, A + (uint64_t)N * W)) { std::perror("ftruncate"); return 2; }
    if (boundary) {
        setenv("STRATA_PLE_COMPACT_PLAN", "1", 1);
        setenv("STRATA_PLE_LAZY_COMPACT", "1", 1);
        setenv("STRATA_PLE_PAIR_PAGES", "1", 1);
        setenv("STRATA_PLE_DENSE_READ", "1", 1);
        setenv("STRATA_PLE_SUBPAGE_READ", "0", 1);
        setenv("STRATA_PLE_LOOKAHEAD", "0", 1);
        std::vector<uint32_t> ids(4096);
        std::array<uint8_t, W> payload{};
        std::vector<uint8_t> expected(ids.size()*W), actual(expected.size());
        for (size_t i=0; i<ids.size(); ++i) ids[i] = (uint32_t)(((7-i%8)*4096 + 768 - A)/W);
        for (bool worker : {false, true}) {
            if (ftruncate(fd, A + (uint64_t)N * W)) return 6;
            for (size_t i=0; i<8; ++i) {
                for (size_t j=0; j<W; ++j) payload[j] = (uint8_t)((ids[i]+j)%251);
                if (pwrite(fd, payload.data(), W, A + (uint64_t)ids[i]*W) != W) return 7;
            }
            for (size_t i=0; i<ids.size(); ++i)
                if (pread(fd, &expected[i*W], W, A + (uint64_t)ids[i]*W) != W) return 8;
            strata::ngram::PleReader reader;
            std::string e;
            if (!reader.open(path,A,N,64,0,e,worker,W)) { puts(e.c_str()); return 9; }
            if (!reader.collect(reader.issue(ids.data(), ids.size(), actual.data()), e) || actual!=expected) return 10;
            const auto ok=reader.snapshot();
            if (ok.reads!=1 || ok.bytes!=32768 || ok.dense_extra_cells_peak!=3) return 11;
            reader.close();
            if (!reader.open(path,A,N,64,0,e,worker,W)) return 12;
            const uint64_t required=A + (uint64_t)ids[0]*W + W;
            if (ftruncate(fd,required)) return 13;
            std::fill(actual.begin(),actual.end(),0xa9);
            if (!reader.collect(reader.issue(ids.data(),ids.size(),actual.data()),e) || actual!=expected) return 14;
            const auto at_eof=reader.snapshot();
            if (at_eof.reads!=1 || at_eof.bytes!=required || at_eof.dense_extra_cells_peak!=3) return 15;
            reader.close();
            if (ftruncate(fd,A+(uint64_t)N*W) || !reader.open(path,A,N,64,0,e,worker,W)) return 16;
            if (ftruncate(fd,required - 1)) return 17;
            std::fill(actual.begin(),actual.end(),0xa9);
            if (reader.collect(reader.issue(ids.data(),ids.size(),actual.data()),e) ||
                e.find("short read")==std::string::npos ||
                !std::all_of(actual.begin(),actual.end(),[](uint8_t x){return x==0xa9;})) return 18;
            if (reader.snapshot().dense_extra_cells_peak!=3 || reader.snapshot().reads!=1) return 19;
            printf("worker=%d one exact 32768-byte extent; EOF at last row end: accepted; end minus one: rejected\n",worker);
        }
        return 0;
    }
    const auto tick=[] { return std::chrono::steady_clock::now(); };
    for (size_t t:{8192,32768}) {
        if (hints && t != 32768) continue;
        std::mt19937 rng(71);
        std::vector<uint32_t> ids(t*16);
        std::array<uint8_t,W> data;
        std::vector<uint8_t> expected(ids.size()*W,0);
        for (size_t i=0;i<ids.size();++i) {
            const uint32_t r = 1000 + rng()%(N-1000);
            ids[i] = r;
        }
        // Include nonzero payloads on both sides of 2^31, 2^32 and at EOF.
        // Keep them disjoint from the body of the random workload so
        // repeated IDs use the same known sentinel bytes.
        for (size_t i=0;i<ids.size();i+=2111) {
            ids[i] = 1;  // repeated row is intentionally shared
            data.fill(173);
            if (pwrite(fd,data.data(),W,A+(uint64_t)W*ids[i]) != W) return 3;
        }
        const uint32_t special[]={28,29,15790319,15790320,31580641,31580642,N-1};
        const auto sample=[](uint64_t row,uint32_t j) { return static_cast<uint8_t>((row+j)%251); };
        for (size_t i=0;i<sizeof(special)/sizeof(*special);++i) {
            ids[i]=special[i];
            for(uint32_t j=0;j<W;++j) data[j]=sample(ids[i],j);
            if (pwrite(fd,data.data(),W,A+(uint64_t)W*ids[i])!=W) return 3;
        }
        // Truth from independent POSIX pread of all logical rows. No mmap
        // or write traffic from a model image; only holes plus sentinels.
        for(size_t i=0;i<ids.size();++i)
            if(pread(fd,&expected[i*W],W,A+(uint64_t)W*ids[i]) != W) return 3;
        std::vector<uint32_t> next(hints ? ids.size() : 0);
        std::vector<uint8_t> expected_next(next.size() * W);
        for (size_t i = 0; i < next.size(); ++i) {
            next[i] = rng() % N;
            if (pread(fd, &expected_next[i * W], W, A + (uint64_t)next[i] * W) != W) return 3;
        }
        for (bool worker:{false,true}) for (bool treatment:{false,true,true,false}) {
            const bool compact = hints || lazy || dense || treatment;
            const bool prepare = hints && treatment;
            setenv("STRATA_PLE_COMPACT_PLAN",compact?"1":"0",1);
            setenv("STRATA_PLE_LOOKAHEAD", prepare ? "1" : "0", 1);
            setenv("STRATA_PLE_LAZY_COMPACT", (lazy && treatment) || dense ? "1" : "0", 1);
            setenv("STRATA_PLE_DENSE_READ", dense && treatment ? "1" : "0", 1);
            setenv("STRATA_PLE_SUBPAGE_READ", "0", 1);
            setenv("STRATA_PLE_PAIR_PAGES","1",1);
            setenv("STRATA_PLE_INDEXED_JOB_ORDER","1",1);
            setenv("STRATA_PLE_WIDE_SUBMIT","1",1);
            setenv("STRATA_PLE_LAZY_ROW_CACHE","1",1);
            strata::ngram::PleReader r;
            std::string e;
            if (!r.open(path,A,N,256,1u<<20,e,worker,W)) { puts(e.c_str()); return 4; }
            std::vector<uint8_t> actual(expected.size(),221);
            for (unsigned repeat=0;repeat<2;++repeat) {
                r.reset_stats();
                const auto start=tick();
                const auto& rows = hints && repeat ? next : ids;
                const auto& truth = hints && repeat ? expected_next : expected;
                const bool prefetch = prepare && !repeat;
                const auto ticket=r.issue(rows.data(), rows.size(), actual.data(),
                                          prefetch ? next.data() : nullptr, prefetch ? next.size() : 0, prepare && repeat);
                const auto issued=tick();
                if (!r.collect(ticket,e) || actual!=truth) { puts(e.c_str()); return 5; }
                const auto end=tick();
                const auto s=r.snapshot();
                printf("tokens=%zu worker=%d compact=%d lookahead=%d repeat=%u issue=%.3fms gather=%.3fms reads=%llu bytes=%llu hit=%llu plans=%llu hint_hits=%llu streamed=%llu dense_elided=%llu dense_gap_B=%llu dense_extra_cells=%u\n",
                        t,worker,compact,prepare,repeat,std::chrono::duration<double,std::milli>(issued-start).count(),
                        std::chrono::duration<double,std::milli>(end-start).count(),
                        (unsigned long long)s.reads,(unsigned long long)s.bytes,
                        (unsigned long long)s.cache_hits,(unsigned long long)s.compact_plans,
                        (unsigned long long)s.lookahead_hits,(unsigned long long)s.compact_streamed_plans,
                        (unsigned long long)s.dense_reads_elided,(unsigned long long)s.dense_gap_bytes,
                        s.dense_extra_cells_peak);
            }
        }
    }
}
