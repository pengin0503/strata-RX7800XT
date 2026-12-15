#include "strata/kernels/ple.hpp"

#include <cassert>
#include <cstdio>
#include <cstring>

namespace {

constexpr int kHistory = 9;   // NG_HIST in the inference geometry
constexpr int kChannels = 7;  // arbitrary small channel count; the mapping is per channel
constexpr int kMaxTokens = 32;

using Row = float[kChannels];
using Rows = Row[kHistory];
using TokenRows = float[kMaxTokens][kChannels];

void fill_inputs(Rows h0, TokenRows normalized, int window_tokens) {
    for (int r = 0; r < kHistory; ++r)
        for (int c = 0; c < kChannels; ++c) h0[r][c] = float(1000 + r * 100 + c);
    for (int t = 0; t < window_tokens; ++t)
        for (int c = 0; c < kChannels; ++c) normalized[t][c] = float(5000 + t * 100 + c);
}

// Direct definition: row r of H_keep is normalized[keep-history+r], or H0[...] for negative positions.
void reference_rows(const Rows h0, const TokenRows normalized, int keep, Rows out) {
    for (int r = 0; r < kHistory; ++r) {
        const int source = keep - kHistory + r;
        for (int c = 0; c < kChannels; ++c)
            out[r][c] = source >= 0 ? normalized[source][c] : h0[source + kHistory][c];
    }
}

void shift_one(Rows h, const TokenRows normalized, int token) {
    for (int r = 0; r + 1 < kHistory; ++r)
        for (int c = 0; c < kChannels; ++c) h[r][c] = h[r + 1][c];
    for (int c = 0; c < kChannels; ++c) h[kHistory - 1][c] = normalized[token][c];
}

}  // namespace

int main() {
    for (int window_tokens = 1; window_tokens <= kMaxTokens; ++window_tokens) {
        Rows h0;
        TokenRows normalized;
        fill_inputs(h0, normalized, window_tokens);

        // 1. Per-token eviction log (the default path with no split window).
        Rows history;
        std::memcpy(history, h0, sizeof(history));
        Row log[kMaxTokens];
        for (int t = 0; t < window_tokens; ++t) {
            if (t > 0)
                for (int c = 0; c < kChannels; ++c) log[t - 1][c] = history[0][c];
            shift_one(history, normalized, t);
        }
        for (int keep = 1; keep <= window_tokens; ++keep) {
            Rows expected;
            reference_rows(h0, normalized, keep, expected);
            for (int r = 0; r < kHistory; ++r) {
                int index = 0;
                const bool from_log =
                    strata::kernels::ple_history_restore_source(keep, r, window_tokens, index);
                for (int c = 0; c < kChannels; ++c) {
                    const float got = from_log ? log[index][c] : history[index][c];
                    assert(got == expected[r][c]);
                }
            }
        }

        // 2. Batched group kernel with every possible split point. Each group logs its global rows
        //    [base, base+T) from its starting history and its own normalized rows.
        for (int split = 1; split < window_tokens; ++split) {
            std::memcpy(history, h0, sizeof(history));
            Row grouped_log[kMaxTokens];
            for (int group = 0; group < 2; ++group) {
                const int base = group == 0 ? 0 : split;
                const int n = group == 0 ? split : window_tokens - split;
                Rows h0_group;
                std::memcpy(h0_group, history, sizeof(history));
                for (int t = 0; t < n; ++t) {
                    const int global = base + t;
                    if (global <= 0) continue;
                    for (int c = 0; c < kChannels; ++c) {
                        const int p = t - kHistory;
                        grouped_log[global - 1][c] =
                            p >= 0 ? normalized[base + p][c] : h0_group[t][c];
                    }
                }
                for (int r = 0; r < kHistory; ++r) {
                    const int p = r + n - kHistory;
                    for (int c = 0; c < kChannels; ++c)
                        history[r][c] = p >= 0 ? normalized[base + p][c] : h0_group[r + n][c];
                }
            }
            Rows expected_final;
            reference_rows(h0, normalized, window_tokens, expected_final);
            for (int r = 0; r < kHistory; ++r)
                for (int c = 0; c < kChannels; ++c) assert(history[r][c] == expected_final[r][c]);
            for (int keep = 1; keep <= window_tokens; ++keep) {
                Rows expected;
                reference_rows(h0, normalized, keep, expected);
                for (int r = 0; r < kHistory; ++r) {
                    int index = 0;
                    const bool from_log =
                        strata::kernels::ple_history_restore_source(keep, r, window_tokens, index);
                    for (int c = 0; c < kChannels; ++c) {
                        const float got = from_log ? grouped_log[index][c] : history[index][c];
                        assert(got == expected[r][c]);
                    }
                }
            }
        }
    }
    std::puts("PASS: PLE history restored for every window/keep and group split");
    return 0;
}
