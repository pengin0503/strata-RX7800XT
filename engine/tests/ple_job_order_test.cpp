#include "strata/ngram/ple_job_order.hpp"
#include <cassert>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

struct Job {
    uint64_t offset;
    struct { uint32_t row; } inline_use;
    std::vector<unsigned> uses;
    static inline size_t moves = 0;
    Job(uint64_t o, unsigned i) : offset(o), inline_use{i}, uses{i, i+1} {}
    Job(Job&& other) noexcept : offset(other.offset), inline_use(other.inline_use), uses(std::move(other.uses)) { ++moves; }
    Job& operator=(Job&& other) noexcept { offset=other.offset; inline_use=other.inline_use; uses=std::move(other.uses); ++moves; return *this; }
};
int main() {
    std::mt19937 rng(42);
    strata::ngram::PleRowRadix digits;
    for (uint32_t i=0; i<256; ++i) digits.add((i << 8) | 7u);
    for (unsigned p=0; p<4; ++p)
        assert((digits.positions(p, 7, 256) != nullptr) == (p == 1));
    for (size_t n : {0u,1u,63u,255u,256u,257u,4096u,4097u,8193u}) {
        std::vector<unsigned> ids(n); std::iota(ids.begin(),ids.end(),0);
        for (int pattern=0; pattern<3; ++pattern) {
            if (pattern==1) std::reverse(ids.begin(),ids.end());
            if (pattern==2) std::shuffle(ids.begin(),ids.end(),rng);
            for (bool fast : {false,true}) {
                std::vector<Job> jobs; jobs.reserve(n);
                for (unsigned i : ids) jobs.emplace_back(uint64_t(i)*4096+((uint64_t(1)<<45)),i);
                Job::moves=0;
                std::vector<uint32_t> slots(2*n, UINT32_MAX);
                auto* before=slots.data();
                auto* order=strata::ngram::order_ple_jobs(jobs,slots,fast);
                assert(slots.data()==before && slots.size()==2*n);
                if(fast && n>=256) assert(Job::moves==0);
                for(size_t i=0; i<n; ++i) {
                    const auto& j=jobs[order ? order[i] : i];
                    assert(j.offset==i*4096+(uint64_t(1)<<45));
                    assert(j.uses.size()==2 && j.uses[0]==i && j.uses[1]==i+1);
                }
                if(order) strata::ngram::permute_ple_jobs(jobs,order);
                for(size_t i=0; i<n; ++i) assert(jobs[i].uses[0]==i);
            }
        }
    }
    std::puts("PASS: sorted offsets, payload ownership, zero job moves on indexed arm, retired slot reuse");
}
