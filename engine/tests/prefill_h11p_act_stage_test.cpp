#include "strata/prefill/h11p_act_stage.hpp"
#include "strata/prefill/h11p_iq3.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {
struct alignas(16) Word { std::array<uint16_t, 8> bits; };
static_assert(sizeof(Word) == 16);

// Compare every raw word against byte-wise GGUF decoding, independently of
// host alignment and the vectorized reader. Keep the final block exactly
// at allocation end so ASan also sees accidental tail over-reads.
template<bool S>
void check_iq3() {
    constexpr int size = S ? 110 : 98, blocks = 257;
    uint32_t seed = S ? 48271u : 173u;
    for (int shift = 0; shift < 16; shift += 2) {
        std::vector<uint8_t> bytes(shift + blocks * size);
        for (auto& b : bytes) {
            seed = seed * 1664525u + 1013904223u;
            b = seed >> 24;
        }
        for (int i = 0; i < blocks; ++i) {
            const auto* bp = bytes.data() + shift + i * size;
            const auto u32 = [&](int off) {
                return uint32_t(bp[off]) | (uint32_t(bp[off + 1]) << 8) |
                       (uint32_t(bp[off + 2]) << 16) | (uint32_t(bp[off + 3]) << 24);
            };
            for (int j = 0; j < 8; ++j) {
                uint32_t words[5]{0, 0, 0, 0, 0x76543210u};
                strata::prefill::h11p_iq3_wide_unit<S>(bp, j, words);
                assert(words[0] == u32(2 + j * 8));
                assert(words[1] == u32(6 + j * 8));
                assert(words[2] == u32((S ? 74 : 66) + j * 4));
                uint32_t meta = uint32_t(bp[0]) | (uint32_t(bp[1]) << 8);
                if constexpr (S) {
                    const int byte = bp[106 + j / 2];
                    meta |= uint32_t(bp[66 + j]) << 16;
                    meta |= uint32_t((j % 2 ? byte >> 4 : byte & 15)) << 24;
                }
                assert(words[3] == meta);
                assert(words[4] == 0x76543210u);
            }
        }
    }
}

void compare(int k, int rows, bool gathered) {
    constexpr int width = 72 / 8, lanes = 256, tile = 128;
    constexpr Word fence{{0x7a99, 0x1865, 0xa771, 0x6612, 0, 0x8000, 0x7e09, 0x7c00}};
    std::vector<Word> activations(tile * k / 8);
    uint32_t rng = k * 17 + rows;
    for (auto& x : activations) for (auto& v : x.bits) {
        rng = rng * 1664525u + 1013904223u;
        v = rng >> 16;
    }
    std::array<int, tile> src;
    // Representative routed gathers include repeated source tokens and non-monotone rows.
    for (int i = 0; i < tile; ++i) src[i] = (i * 43 % tile) / 2;
    std::array<Word, width * tile> baseline, candidate;
    baseline.fill(fence);
    candidate.fill(fence);
    using Stage = std::array<std::array<Word, 4>, lanes>;
    Stage pending{};
    const int stages = k / 64;
    const auto base = [&](int lane) {
        const int r = std::min(lane / 2, rows - 1);
        return activations.data() + (gathered ? src[r] : r) * k / 8 + (lane % 2) * 4;
    };
    const auto active = [&](int lane) { return ((lane / 32) * 16) < rows; };
    const auto prefetch = [&](Stage& into, int stage) {
        for (int lane = 0; lane < lanes; ++lane)
            if (active(lane)) std::copy_n(base(lane) + stage * 8, 4, into[lane].begin());
    };
    prefetch(pending, 0);
    for (int s = 0; s < stages; ++s) {
        for (int lane = 0; lane < lanes; ++lane) {
            if (!active(lane)) continue;
            const int ld = (lane / 2) * width + (lane % 2) * 4;
            std::copy_n(pending[lane].begin(), 4, baseline.begin() + ld);
            strata::prefill::h11p_copy_b_stage(candidate.data() + ld, base(lane), s);
        }
        assert(std::memcmp(baseline.data(), candidate.data(), sizeof(baseline)) == 0);
        if (s + 1 < stages) prefetch(pending, s + 1);
    }
}
}

int main() {
    check_iq3<false>();
    check_iq3<true>();
    std::puts("32896 exact IQ3_XXS/S raw activation-stage weight units passed");
    for (int k : {512, 2048}) for (bool gathered : {false, true})
        for (int r = 1; r <= 128; ++r) compare(k, r, gathered);
    std::puts("512 exact h11p B-stage tail, stride and source-map cases passed");
}
