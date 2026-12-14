#include "strata/ngram/ple_job_order.hpp"
#include <cassert>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

struct Job {
    uint64_t offset;
    std::vector<unsigned> uses;
    static inline size_t moves = 0;
    Job(uint64_t o, unsigned i) : offset(o), uses{i, i+1} {}
    Job(Job&& other) noexcept : offset(other.offset), uses(std::move(other.uses)) { ++moves; }
    Job& operator=(Job&& other) noexcept { offset=other.offset; uses=std::move(other.uses); ++moves; return *this; }
};
int main() {
    std::mt19937 rng(42);
    std::vector<strata::ngram::PleJobOrderEntry> scratch;
    for (size_t n : {0u,1u,63u,255u,256u,257u,4096u,8193u}) {
        std::vector<unsigned> ids(n); std::iota(ids.begin(),ids.end(),0);
        for (int pattern=0; pattern<3; ++pattern) {
            if (pattern==1) std::reverse(ids.begin(),ids.end());
            if (pattern==2) std::shuffle(ids.begin(),ids.end(),rng);
            for (bool fast : {false,true}) {
                std::vector<Job> jobs; jobs.reserve(n);
                for (unsigned i : ids) jobs.emplace_back(uint64_t(i)*4096+((uint64_t(1)<<45)),i);
                Job::moves=0;
                size_t seen=0;
                strata::ngram::emit_sorted_ple_jobs(jobs,scratch,fast,[&](Job&& j) {
                    assert(j.offset==seen*4096+(uint64_t(1)<<45));
                    assert(j.uses.size()==2 && j.uses[0]==seen && j.uses[1]==seen+1);
                    ++seen;
                });
                assert(seen==n);
                if(fast && n>=256 && n<=4096) assert(Job::moves==0);
                assert(scratch.capacity()<=4096);
            }
        }
    }
    std::puts("PASS: sorted offsets, payload ownership, zero job moves on indexed arm, scratch reuse");
}
