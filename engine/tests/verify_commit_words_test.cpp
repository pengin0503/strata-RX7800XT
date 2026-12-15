#include "strata/core/verify_commit_words.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdio>
#include <cstdint>
#include <vector>
using namespace strata::core;
int main() {
    for (int cap : {1, 4, 16, 128, 512}) {
        for (int keep = 1; keep <= cap; ++keep) {
            for (bool log : {false, true}) for (int64_t pos : {int64_t(0), int64_t(12345), int64_t(2147483000)}) {
                std::vector<int32_t> actual(cap + 5, 123), expected(actual);
                assert(verify_commit_word_count(cap, log) == cap + 2 + int(log) && verify_commit_window_index(cap) == cap + 2);
                expected[1]=keep; expected[2]=keep-1;
                for (int i=0; i<cap; ++i) expected[3+i]=i<keep?static_cast<int32_t>(pos+i):-1;
                for (int window : {keep, std::min(cap, keep + 1), cap}) {
                    std::fill(actual.begin(), actual.end(), 123);
                    if (log) expected[cap + 3] = window;
                    assert(prepare_verify_commit_words(actual.data() + 1, cap, keep, window, pos, false, log));
                    assert(actual == expected);
                }
                if (keep==1) {
                    std::fill(actual.begin(),actual.end(),123);
                    assert(!prepare_verify_commit_words(actual.data() + 1, cap, keep, 1, pos, true, log));
                    assert(std::all_of(actual.begin(),actual.end(),[](int32_t v){return v==123;}));
                }
            }
            std::vector<int32_t> tokens(keep);
            for(int i=0;i<keep;++i) tokens[i]=i*13-7;
            int32_t old[2]={42,99}, now[2]={42,99};
            for (auto t:tokens) {old[0]=old[1]; old[1]=t;}
            advance_verify_ple_history(now,tokens.data(),keep);
            assert(old[0]==now[0] && old[1]==now[1]);
        }
    }
    std::puts("PASS: commit words parity, self-commit untouched, PLE history parity");
}
