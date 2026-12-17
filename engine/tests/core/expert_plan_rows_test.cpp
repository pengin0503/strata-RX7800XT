#include "strata/core/expert_plan_rows.hpp"

#include <array>
#include <cstdlib>
#include <random>

void check(bool pass) { if (!pass) std::abort(); }

int main() {
    using namespace strata::core::detail;
    std::mt19937 rng(20);
    constexpr int N = 512;
    for (int k = 1; k <= 64; ++k) {
        for (int run = 0; run < 100; ++run) {
            const int groups = 1 + rng() % 32;
            const int n = run % 2 == 0 ? k : k * (1 + rng() % (N / k));
            const ExpertPlanToken token(k, n);
            std::array<int16_t,N> next;
            std::array<int,N> start, tail, kind, dst, tok, ref_dst, ref_tok, ref_kind;
            next.fill(-1); start.fill(-1); tail.fill(-1);
            kind.fill(-111); ref_kind = kind;
            dst.fill(-111); tok.fill(-111); ref_dst = dst; ref_tok = tok;
            for (int row = 0; row < n; ++row) {
                if (run % 3 == 0 && rng() % 3 == 0) continue;
                const int g = rng() % groups;
                if (start[g] < 0) start[g] = row;
                else next[tail[g]] = row;
                tail[g] = row;
            }
            int entries = 0, ref = 0;
            for (int g = 0; g < groups; ++g) {
                if (start[g] < 0) continue;
                for (int i = start[g]; i >= 0; i = next[i]) ref_kind[i] = 0;
                for (int i = start[g]; i >= 0; i = next[i]) {
                    ref_dst[ref] = i;
                    ref_tok[ref++] = i / k;
                }
                entries = emit_resident_expert_rows(start[g], next.data(), token, kind.data(), dst.data(),
                                                    tok.data(), entries);
            }
            check(entries == ref && kind == ref_kind && dst == ref_dst && tok == ref_tok);
            for (int row = 0; row < n; ++row) check(token(row) == row / k);
        }
    }
}
