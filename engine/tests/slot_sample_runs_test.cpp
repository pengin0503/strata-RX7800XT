#include "strata/kernels/slot_sample_runs.hpp"

#include <array>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <vector>

using namespace strata::kernels;
#define CHECK(x) do { if (!(x)) { std::cerr << "failed line " << __LINE__ << ": " #x "\n"; return 1; } } while (0)

struct Row {
    int slot, stride;
    size_t offset;
    uint64_t counter, seed;
    const float* bias;
    bool operator==(const Row& rhs) const {
        return slot == rhs.slot && stride == rhs.stride && offset == rhs.offset &&
               counter == rhs.counter && seed == rhs.seed && bias == rhs.bias;
    }
};

// Expand each mock launch to the exact (slot, history slice, RNG, bias) read by
// each block. Never compare two production planners: the reference is per-row.
int main() {
    constexpr int N = 16;
    int rows[N]{};
    int64_t pos[N]{};
    size_t offsets[N + 1]{};
    SamplerParams params[4]{};
    float bias[4]{};
    std::mt19937 rnd(2211);
    for (int trial = 0; trial < 10003; ++trial) {
        const bool initial = trial < 3;
        const int n = initial ? N : 1 + int(rnd() % N);
        for (int j = 0; j < 4; ++j) {
            auto& p = params[j];
            p.seed = rnd();
            p.counter = rnd();
            p.greedy = !initial && rnd() % 5 == 0;
            p.penalty_last_n = initial ? 17 : int(rnd() % 5000);
            p.penalty_freq = (initial || rnd() % 2) ? -0.25f : 0.0f;
            p.logit_bias = rnd() % 2 ? &bias[j] : nullptr;
            p.temperature = initial ? 0.8f : rnd() % 5 ? 0.6f : 0.0f;
        }
        for (int i = 0; i < n; ++i) {
            rows[i] = initial ? (trial == 0 ? 0 : i / 4) : int(rnd() % 4);
            pos[i] = (initial || rnd() % 3) ? 4294967294LL + i : int(rnd() % 97);
        }
        slot_penalty_offsets(rows, n, params, offsets);
        if (trial == 2) ++offsets[1];  // mismatched strides cut runs, even within one slot
        for (bool lora : {false, true}) {
            std::vector<Row> expected;
            for (int i = 0; i < n; ++i) {
                const auto& p = params[rows[i]];
                const int h = int(offsets[i + 1] - offsets[i]);
                const bool plain = (p.greedy || p.temperature <= 0.0f) && !h && !p.logit_bias;
                if (!plain || lora)
                    expected.push_back({rows[i], h, offsets[i], plain ? p.counter : uint64_t(pos[i]), p.seed, p.logit_bias});
            }
            for (int mode = 0; mode < 3; ++mode) {
                std::vector<Row> got;
                int launches = 0;
                auto submit = [&](int t, int nrows, int h, SamplerParams p) {
                    if (nrows > 1 && mode == 2) return false;  // capture/unsupported/OOM, no launch
                    ++launches;
                    for (int i = 0; i < nrows; ++i)
                        got.push_back({rows[t], h, offsets[t] + size_t(i * h), p.counter + i, p.seed, p.logit_bias});
                    return true;
                };
                const bool any = dispatch_slot_samples(rows, pos, offsets, params, n, lora, mode != 0, submit);
                CHECK(any == !expected.empty());
                CHECK(got == expected);
                if (mode != 1 || lora) CHECK(launches == int(expected.size()));
                if (mode == 1 && !lora && initial) CHECK(launches == (trial == 0 ? 1 : trial == 1 ? 4 : 6));
            }
        }
    }
}
