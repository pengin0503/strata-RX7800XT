// Host-only. Build from repo root with g++ -O3 -std=c++23 -Iengine/src/glimmer
// and this source. Select a baseline header with an alternate -I directory.
#include "glimmer_serve_prefix_reuse.hpp"
#include <chrono>
#include <cstdio>

int main() {
    using namespace strata::glimmer::serve_prefix;
    using Clock = std::chrono::steady_clock;
    constexpr int turns = 1000;
    for (int initial : {4096, 65536, 262144}) {
        PrefixKvCacheState state;
        std::vector<int32_t> prompt(initial, 42), generated(32, 42);
        prompt.reserve(initial + turns * (1 + generated.size()));
        state.cached_tokens = prompt;
        const auto start = Clock::now();
        for (int i = 0; i < turns; ++i) {
            prompt.push_back(i);
            const auto decision = state.plan_reuse(prompt, 0);
            if (decision.reuse_len != prompt.size() - 1) return 1;
            state.record_turn_completion(prompt, generated, decision, 0);
            prompt.insert(prompt.end(), generated.begin(), generated.end());
        }
        const auto elapsed = std::chrono::duration<double, std::micro>(Clock::now() - start);
        if (state.cached_tokens != prompt) return 1;
        std::printf("initial=%d %.2f us/turn reused=%llu\n", initial, elapsed.count() / turns,
                    static_cast<unsigned long long>(state.total_reused_tokens));
    }
}
