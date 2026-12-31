#include "strata/core/expert_dispatch_work.hpp"
#include "strata/core/expert_transport_plan.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace strata::core::detail;
void require(bool pass) { if (!pass) std::abort(); }

void transport_fixture() {
    using namespace strata::core;
    constexpr size_t CAP = 160, H = 16;
    struct Meta {
        unsigned long long ptr[CAP];
        int32_t start[CAP+1], dst[CAP], tok[CAP], count[4], out[CAP];
    };
    std::mt19937 r(1122);
    size_t trials = 0;
    for (size_t rows = 1; rows <= CAP; ++rows) {
        for (size_t groups = 1; groups <= rows; ++groups) {
            for (bool scatter : {false, true}) {
                Meta old{}, data{};
                for(size_t i=0; i<CAP; ++i) {
                    old.ptr[i]=r(); old.dst[i]=int32_t(r()); old.tok[i]=int32_t(r());
                    old.out[i]=int32_t(r()); old.start[i]=int32_t(r());
                }
                old.start[CAP]=int32_t(r());
                old.count[0]=int32_t(groups); old.count[1]=int32_t(rows);
                data=old;
                const auto plan=ExpertTransportLayout::make(groups,rows,4,scatter);
                require(plan.bytes <= sizeof(Meta));
                plan.pack(&data,data.ptr,data.start,data.dst,data.tok,data.count,
                          scatter?data.out:nullptr,groups,rows,4);
                require(std::equal(old.ptr,old.ptr+groups,plan.get<unsigned long long>(&data,plan.ptr)));
                require(std::equal(old.start,old.start+groups+1,plan.get<int32_t>(&data,plan.start)));
                require(std::equal(old.dst,old.dst+rows,plan.get<int32_t>(&data,plan.dst)));
                require(std::equal(old.tok,old.tok+rows,plan.get<int32_t>(&data,plan.tok)));
                require(std::equal(old.count,old.count+4,plan.get<int32_t>(&data,plan.count)));
                if(scatter) require(std::equal(old.out,old.out+rows,plan.get<int32_t>(&data,plan.out_row)));
                ++trials;
            }
        }
    }
    for(size_t t=1;t<=16;++t) for (size_t n=1;n<=t*10;++n) {
        std::array<int32_t,CAP> orig{}, ids{}, remap{}, used{};
        std::array<float,CAP*H> x{}, compact{}, scattered{}, ref{};
        for(float& v:x)v=float(r()%1000);
        for(size_t i=0;i<n;++i) orig[i]=ids[i]=int32_t(r()%t);
        const size_t count=compact_expert_token_rows(ids.data(),n,t,remap.data(),used.data());
        require(count>0 && count<=t);
        copy_expert_input_rows(compact.data(),x.data(),H,used.data(),count);
        for(size_t i=0;i<n;++i)
            require(std::equal(x.data()+orig[i]*H,x.data()+(orig[i]+1)*H,compact.data()+ids[i]*H));
        scatter_expert_output_rows(scattered.data(),compact.data(),H,used.data(),count);
        for(size_t i=0;i<count;++i)
            std::copy_n(x.data()+used[i]*H,H,ref.data()+used[i]*H);
        require(ref==scattered);
    }
    // Weighted reduction packet and result compare, including signed-zero
    // addition on inactive helper rows. No change to original expert order.
    constexpr size_t K=10,T=16;
    for(uint32_t bits=1;bits<(1U<<T);++bits) {
        std::array<int32_t,T*K> orig{};
        alignas(8) std::array<int32_t,2*T*K> packed{};
        std::array<float,T*K> weights{};
        std::array<float,T*H> reduce_old{},reduce_new{}, sum_old{},sum_new{},compact_parts{};
        std::array<int32_t,T> used{};
        for(size_t t=0;t<T;++t) for(size_t j=0;j<K;++j) {
            orig[t*K+j]=(bits>>t)&1U ? int32_t(t*K+j) : -1;
            weights[t*K+j]=float((t+j)%7)/7.0f;
        }
        std::copy(orig.begin(),orig.end(),packed.begin());
        const size_t n=compact_expert_reduction_rows(packed.data(),weights.data(),T,K,used.data());
        const auto* wp=reinterpret_cast<const float*>(packed.data()+n*K);
        require(n==(size_t)std::popcount(bits));
        for(size_t i=0;i<n;++i) {
            const size_t t=(size_t)used[i];
            require(std::equal(orig.data()+t*K,orig.data()+(t+1)*K,packed.data()+i*K));
            require(std::equal(weights.data()+t*K,weights.data()+(t+1)*K,wp+i*K));
            for(size_t d=0;d<H;++d)reduce_old[t*H+d]=compact_parts[i*H+d]=float((i+d)%17)-8.0f;
        }
        sum_old.fill(-0.0f);sum_new=sum_old;
        for(size_t i=0;i<T*H;++i)sum_old[i]+=reduce_old[i];
        accumulate_expert_reduction_rows(sum_new.data(),compact_parts.data(),H,T,used.data(),n);
        require(std::memcmp(sum_old.data(),sum_new.data(),sizeof(sum_old))==0);
    }
    const auto plan=ExpertTransportLayout::make(2,2,1,false);
    std::printf("transport: %zu exact metadata packs; T=16, active2: input 16→2 rows; 3208→%zu bytes in remote plan\n", trials,plan.bytes);
}

int main() {
    transport_fixture();
    std::mt19937 rng(24152);
    constexpr int cap = 256;
    for (int t = 1; t <= 16; ++t) for (int k = 1; k <= cap / t; ++k) for (int rep = 0; rep < 9; ++rep) {
        std::array<int32_t, cap> kind;
        int n = t * k;
        for (int i = 0; i < n; ++i) kind[i] = rep == 0 ? 0 : int(rng() % 5) - 2;
        CpuExpertRows<cap> work(kind.data(), t, k);
        int q = 0;
        uint32_t mask = 0;
        for (int i = 0; i < n; ++i)
            if (kind[i] == -1) {
                require(work.index[q++] == i);
                mask |= uint32_t{1} << (i / k);
            }
        require(q == work.size && mask == work.tokens);
    }
    for (int rep = 0; rep < 2600; ++rep) {
        const int experts = 1 + rng() % 64;
        const int rows = 1 + rng() % cap;
        std::array<uint8_t, 64> state;
        std::array<int, cap> expert;
        for (int e = 0; e < experts; ++e) state[e] = rng() % 2;
        PendingExpertRows<cap> pending;
        for (int i = 0; i < rows; ++i) {
            expert[i] = rng() % experts;
            if (state[expert[i]] == 1) pending.add(i, expert[i]);
        }
        int done = 0;
        while (true) {
            bool left = false;
            for (int e = 0; e < experts; ++e) if (state[e] == 1) { left = true; break; }
            if (!left) break;
            for (int e = 0; e < experts; ++e) if (state[e] == 1) {
                state[e] = 2;
                if (rng() & 1) break;
            }
            std::vector<int> expected, actual;
            for (int i = 0; i < rows; ++i) if (state[expert[i]] == 2) expected.push_back(i);
            require(pending.drain(state.data(), [&](int row) { actual.push_back(row); return true; }));
            require(actual == expected);
            done += int(actual.size());
            auto copy = state;
            const auto next = settle_cold_batch(state.data(), experts, true);
            bool ref_left = false;
            for (int e = 0; e < experts; ++e) {
                if (copy[e] == 2) copy[e] = 3;
                ref_left |= copy[e] == 1;
                require(copy[e] == state[e]);
            }
            require(next.left == ref_left && !next.landed);
        }
        require(!pending.size && done <= rows);
    }
    {
        PendingExpertRows<4> pending;
        pending.add(2, 0); pending.add(7, 1);
        const uint8_t landed[] = {2,2};
        int actual = 0;
        require(!pending.drain(landed, [&](int i) { actual = i; return false; }));
        require(actual == 2);
        auto state = std::array<uint8_t, 3>{0,1,2};
        const auto after = settle_cold_batch(state.data(), 3, false);
        require(after.left && after.landed && state[2] == 2);
    }
    require(host_plan_covers_every_row(8, 8, true, false, 0));
    require(host_plan_covers_every_row(16, 16, true, false, 0));
    require(!host_plan_covers_every_row(8, 7, true, false, 0));
    require(!host_plan_covers_every_row(8, -1, true, false, 0));
    require(!host_plan_covers_every_row(8, 8, false, false, 0));
    require(!host_plan_covers_every_row(8, 8, true, true, 0));
    require(!host_plan_covers_every_row(8, 8, true, false, 1));
    std::vector<uint64_t> scratch;
    for (int experts : {1,64,65,256,512,513,257,2048,513,256}) {
        for (int rep = 0; rep < 20; ++rep) {
            WindowRoutedExperts mark(experts, scratch);
            std::vector<bool> ref(experts);
            for (int i = 0; i < 66; ++i) {
                const int e = rng() % experts;
                ref[e] = true;
                mark.add(e);
            }
            for (int e = 0; e < experts; ++e) require(mark.has(e) == ref[e]);
        }
    }
    std::puts("expert dispatch work: PASS");
}
