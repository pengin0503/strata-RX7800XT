#include "strata/core/tap_plan.hpp"
#include <cstdlib>
#include <algorithm>
#include <cstdint>
#include <array>
#include <iostream>
using namespace strata::core::tap_plan;
int main() {
    const auto check = [](bool yes, const char* what) {
        if (!yes) { std::cerr << what << '\n'; std::exit(1); }
    };
    int cases = 0;
    // Every permutation, every split and both physical tap conventions; the
    // receipt includes untouched canaries and non-unit per-row strides.
    std::array<int,5> perm{0,1,3,5,8};
    do {
        const std::vector<int> req(perm.begin(), perm.end());
        for (auto style : {Style::Output,Style::BlockInput}) for (int cut=0;cut<=10;++cut) {
            constexpr int T=3, N=4, width=5;
            std::vector<int> dst(2 + T*N*width, -1);
            for (int stage=0;stage<2;++stage) {
                int lo=stage ? cut : 0, hi=stage ? 10 : cut;
                auto layers=stage_layers(req,style,lo,hi,10);
                auto runs=gather_runs(req,style,lo,hi,10);
                std::vector<int> src(T*layers.size()*N);
                for(int t=0;t<T;++t) for(size_t j=0;j<layers.size();++j) for(int d=0;d<N;++d)
                    src[(t*layers.size()+j)*N+d]=1000*t+10*layers[j]+d;
                for (auto run:runs) for (int t=0;t<T;++t) {
                    check(run.src+run.count <= layers.size() && run.dst+run.count<=width,"tap run bounds");
                    std::copy_n(src.data()+(t*layers.size()+run.src)*N,run.count*N,dst.data()+1+(t*width+run.dst)*N);
                }
            }
            check(dst.front()==-1 && dst.back()==-1,"tap landing canaries");
            for(int t=0;t<T;++t) for(int j=0;j<width;++j) for(int d=0;d<N;++d)
                check(dst[1+(t*width+j)*N+d]==1000*t+10*(req[j]+(style==Style::BlockInput))+d,"physical source/logical slot");
            ++cases;
        }
    } while(std::next_permutation(perm.begin(),perm.end()));
    check(!rows_fit(SIZE_MAX,2,3) && !rows_fit(2,SIZE_MAX,3) && !rows_fit(1,0,1) && rows_fit(2048,32,8192),"checked tap bytes");
    std::cout << cases << " tap gather reconstructions passed\n";
    const std::vector<int> usual{2, 13, 24, 35};
    const std::vector<int> last{2, 38};
    const auto block = Style::BlockInput, out = Style::Output;
    check(resolve_default({}, {}, {}, 2048, 40, usual) == block, "Swift geometry");
    check(resolve_default({}, {}, {}, 2560, 48, usual) == out, "Flash-Next compatibility");
    check(resolve_default({}, {}, "RadixArk/Qwen4", 2560, 48, usual) == block, "upstream pack identity");
    check(resolve_default({}, "output", {}, 2048, 40, usual) == out, "explicit pack metadata");
    check(resolve_default("output", "block-input", {}, 2048, 40, usual) == out, "CLI takes precedence");
    check(resolve_default("block_input", {}, {}, 2560, 48, usual) == block, "canonicalize underscore alias");
    check(resolve_default({}, "unexpected", {}, 2048, 40, usual) == std::nullopt, "reject unknown metadata");
    check(resolve_default({}, {}, {}, 2048, 40, last) == block, "entering final layer is allowed");
    check(resolve_default({}, {}, {}, 2048, 40, {2, 39}) == std::nullopt, "refuse tap without a destination");
    check(resolve_default({}, {}, {}, 2048, 40, {-1, 2}) == std::nullopt, "reject negative logical rows");
    check(resolve_default({}, {}, {}, 2048, 40, {}) == std::nullopt, "reject missing tap rows");
}
