#include "strata/prefill/swift_embedding.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <unordered_map>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d: %s failed\n", __LINE__, #x); std::abort(); } } while (false)

int main() {
    using namespace strata::prefill;
    CHECK(swift_embed_mode(nullptr) == -1);
    for (const char* s : {"", "3", "01", "10", " 2", "true"}) CHECK(swift_embed_mode(s) == -1);
    CHECK(swift_embed_mode("0") == 0 && swift_embed_mode("1") == 1 && swift_embed_mode("2") == 2);
    CHECK(swift_embed_token(0, 248320) && swift_embed_token(248319, 248320));
    CHECK(!swift_embed_token(-1, 248320) && !swift_embed_token(248320, 248320));
    CHECK(!swift_embed_token(INT64_MAX, INT64_MAX));

    // Repeat each plan with shared scratch; use a separate first-occurrence
    // oracle. Consecutive and dispersed duplicate anchors must name exactly
    // one earlier anchor, not another duplicate or a token from an old chunk.
    std::vector<int32_t> hash;
    std::mt19937 rng(0xd052ed1u);
    size_t passed = 0;
    for (int n : {2, 128, 511, 512, 513, 1024, 4095, 4096, 4097, 8191, 8192, 8193, 32768}) {
        for (int flavor = 0; flavor < 12; ++flavor) {
            std::vector<int32_t> ids((size_t)n);
            for (int i = 0; i < n; ++i) {
                ids[(size_t)i] = flavor == 0 ? i : flavor == 1 ? 0 :
                    flavor == 2 ? i % std::max(1, n / 2) : flavor == 3 ? i % (n / 2 + 1) :
                    flavor == 4 ? (i / 3) * 2 : flavor == 5 ? 248319 - i % 5 :
                    int32_t(rng() % uint32_t(1 + (flavor - 5) * n / 4));
            }
            auto result = ids;
            const size_t unique = swift_embed_plan(result, n, hash);
            std::unordered_map<int32_t, int32_t> oracle;
            for (int i = 0; i < n; ++i) {
                const auto [it, inserted] = oracle.try_emplace(ids[(size_t)i], i);
                CHECK(result[(size_t)i] == (inserted ? ids[(size_t)i] : ~it->second));
                if (!inserted) {
                    CHECK(~result[(size_t)i] < i);
                    CHECK(result[(size_t)~result[(size_t)i]] == ids[(size_t)i]);
                }
            }
            CHECK(unique == oracle.size());
            CHECK(swift_embed_use_dedup(n, unique, true) == (n >= 512 && unique * 2 <= size_t(n)));
            CHECK(!swift_embed_use_dedup(n, unique, false));
            ++passed;
        }
    }
    std::vector<int32_t> bad = {0, -1, 0}, saved = bad;
    CHECK(swift_embed_plan(bad, 3, hash) == 0 && bad == saved);
    CHECK(swift_embed_plan(bad, 4, hash) == 0 && bad == saved);
    CHECK(swift_embed_plan(bad, INT64_MAX, hash) == 0 && bad == saved);
    std::printf("Swift embedding planner: %zu route sequences pass\n", passed);
}
