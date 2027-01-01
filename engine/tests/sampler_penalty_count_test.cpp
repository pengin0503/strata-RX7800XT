// CPU parity for the shared sampler's bitmap gate, not a GPU throughput test.
#include "strata/kernels/sampler.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

namespace {
using strata::kernels::SamplerParams;
#include "../src/kernels/cuda/sampler_penalty_count.inl"
}

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); return 1; } } while (0)
int main() {
    using Limits = std::numeric_limits<float>;
    int cases = 0;
    for (int vocab : {31, 4097, 120832, 248320}) {
        const int history[] = {-1, 0, 1, 1, 1, 30, 31, 4095, 4096, vocab - 1, vocab, -1};
        constexpr int len = sizeof(history) / sizeof(*history);
        std::vector<unsigned> bits((vocab + 31) / 32);
        for (int id : history)
            if (id >= 0 && id < vocab) bits[id >> 5] |= 1u << (id & 31);
        for (float freq : {0.0f, -0.0f, 0.75f, -1.25f, Limits::denorm_min(), Limits::infinity(), Limits::quiet_NaN()}) {
            SamplerParams p;
            p.penalty_freq = freq;
            p.penalty_repeat = 1.2f;
            p.penalty_present = 0.125f;
            for (int id : {0, 1, 2, 30, 31, 4095, 4096, vocab - 1}) {
                if (id >= vocab) continue;
                const int exact = (int) std::count(history, history + len, id);
                // A null history on zero frequency makes accidental rescans fail.
                const int* row = freq == 0.0f ? nullptr : history;
                const int hit = bitmap_hit_count(true, bits.data(), row, len, id, freq);
                CHECK(hit == (freq == 0.0f ? int(exact > 0) : exact));
                if (hit) CHECK(known_hit_count(row, len, id, freq) == hit);
                for (float raw : {-Limits::infinity(), -2.0f, -0.0f, 0.0f, 4.0f, Limits::infinity(), Limits::quiet_NaN()}) {
                    const float before = apply_penalties(raw, exact, p);
                    const float after = apply_penalties(raw, hit, p);
                    CHECK(penalty_bits(before) == penalty_bits(after));
                    ++cases;
                }
            }
        }
    }
    // Force actual low-bit collisions at 32K intervals even with zero
    // frequency. A positive folded bit alone must never apply a penalty.
    const int ids[] = {1, 32769, 32769, 32769, 131073, 524288, 524288};
    unsigned fold[kFoldedPenaltyWords]{};
    for (auto id:ids) fold[folded_penalty_word(id)] |= 1u << (id & 31);
    int folded_checks=0;
    for (int id=0;id<=1048576;++id) for(float freq:{0.f,0.75f}) {
        const int exact=std::count(std::begin(ids),std::end(ids),id);
        CHECK(folded_hit_count(fold,ids,int(std::size(ids)),id,freq) == (freq==0 ? int(exact>0) : exact));
        ++folded_checks;
    }
    std::printf("folded count parity: %d ids/frequencies\n", folded_checks);
    // Typical large window: only the initial bitmap build reads history.
    // A nonzero frequency still requires the exact multiplicity of each ID.
    std::vector<int> many(4096);
    for (int i = 0; i < 4096; ++i) many[i] = i % 1024;
    for (int id = 0; id < 1024; ++id) {
        CHECK(known_hit_count(nullptr, 4096, id, 0.0f) == 1);
        CHECK(known_hit_count(many.data(), 4096, id, 0.5f) == 4);
    }
    CHECK(bitmap_hit_count(false, nullptr, nullptr, 0, 0, 1.0f) == 0);
    std::printf("sampler penalty parity: %d comparisons passed\n", cases);
}
