// Cross-check the online search against all earlier windows. Build without
// NDEBUG. This fixture keeps individual hash chains below the 512-hop cap.
// The native suite exercises the conservative cutoff separately.
#include "kfd_df2_wave_bc.hpp"
#include <cassert>
#include <cstdio>
#include <random>

int main() {
    using namespace strata::kfd;
    std::mt19937 rng(20261225);
    int checked = 0, ties = 0;
    for (int rep = 0; rep < 32; ++rep) {
        OnlineSuffixIndex index;
        std::vector<int32_t> text;
        const int alphabet = 2 + rep % 8;
        for (int n = 1; n <= 2100; ++n) {
            int32_t t = rng() % alphabet;
            if (n > 80 && (n % 29) < 15) t = text[n - 58];
            index.append(t);
            text.push_back(t);
            if (n < 5 || n % 3) continue;

            const int preferred = rng() % n;
            ArbitratorConfig cfg{};
            cfg.max_match_len = 4 + rng() % 29;
            cfg.max_copy_horizon = rng() % 25;
            const auto m = index.find(cfg, preferred);
            int best = 0;
            std::vector<int> ends;
            for (int end = 4; end < n; ++end) {
                int len = 0;
                while (len < end && len < int(cfg.max_match_len) &&
                       text[end - len - 1] == text[n - len - 1]) ++len;
                if (len < 4 || len < best) continue;
                if (len > best) {
                    best = len;
                    ends.clear();
                }
                ends.push_back(end);
            }
            assert(m.found == !ends.empty() && int(m.match_len) == best);
            ++checked;
            if (!best) continue;
            if (ends.size() > 1) ++ties;
            const bool tied = std::find(ends.begin(), ends.end(), n - preferred) != ends.end();
            const int end = tied ? n - preferred : ends.back();
            const int available = std::min({15, int(cfg.max_copy_horizon), n - end});
            int shared = 0;
            while (shared < available && std::all_of(ends.begin(), ends.end(), [&](int j) {
                return j + shared < n && text[j + shared] == text[end + shared];
            })) ++shared;
            assert(int(m.recency_dist) == n - end && int(m.avail_len) == available);
            assert(int(m.common_len) == shared);
            assert(std::equal(text.begin() + end, text.begin() + end + available, m.block + 1));
        }
    }
    std::printf("oracle agreement %d suffixes including %d ties\n", checked, ties);
}
