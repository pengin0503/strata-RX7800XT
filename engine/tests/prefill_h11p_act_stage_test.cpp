#include "strata/prefill/h11p_act_stage.hpp"
#include "strata/prefill/h11p_iq3.hpp"

#include <algorithm>
#include <array>
#include <cmath>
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
        // Replay actual K-step prefetch order. Four stages share one
        // weight block. Odd/even lanes read different code units within it.
        for (int uj : {0, 1}) {
            uint32_t got[4]{0, 0, 0, 0x12345678u};
            for (int stage = 0; stage < blocks*4; ++stage) {
                const auto* bp = bytes.data() + shift + (stage/4)*size;
                const int sub = 2 * (stage % 4) + uj;
                const auto scale = strata::prefill::h11p_iq3_d_at(bp, stage, got[3]);
                strata::prefill::h11p_iq3_wide_unit_d<S>(bp, sub, scale, got);
                uint32_t ref[4]{};
                strata::prefill::h11p_iq3_wide_unit<S>(bp, sub, ref);
                assert(std::memcmp(got, ref, sizeof(got)) == 0);
            }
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
    // GU uses even as gate and odd as up. Down writes the same pair
    // in adjacent output columns. Exercise every partial tile length.
    for (int n = 1; n <= 128; ++n) {
        std::vector<int> stores(n*128);
        for (int wave = 0; wave < 8; ++wave) for (int nt = 0; nt < 4; ++nt)
            for (int lane = 0; lane < 32; ++lane) for (int i = 0; i < 8; ++i) {
                const int r = 64*(wave/4) + 16*nt + lane%16;
                if (r >= n) continue;
                const int hi = lane/16;
                const int base = r*128 + 32*(wave%4) + 2*i;
                const float a = float(base+hi), b = float(base+16+hi);
                auto exchange = [&](float x) {
                    assert(x == (hi ? a : b));
                    return float(hi ? base+16 : base+1);
                };
                const auto p = strata::prefill::h11p_fold_pair(a,b,hi,exchange);
                const int off = base+16*hi;
                assert(p.even == off && p.odd == off+1);
                ++stores[off]; ++stores[off+1];
            }
        for (int x : stores) assert(x == 1);
    }
    // Use independent FP32 accumulators and a real peer-lane lookup,
    // not just monotone tags. Check the untouched down payload plus
    // the exact input ordering of the SiLU path before its FP16 cast.
    auto bits = [](float x) { uint32_t n; std::memcpy(&n, &x, sizeof(n)); return n; };
    uint32_t seed = 271828;
    for (int wave = 0; wave < 4096; ++wave) {
        float acc[2][32];
        for (auto& tile : acc) for (auto& x : tile) {
            seed = seed * 1664525u + 1013904223u;
            std::memcpy(&x, &seed, sizeof(seed));
        }
        for (int lane = 0; lane < 32; ++lane) {
            const int hi = lane / 16;
            const auto p = strata::prefill::h11p_fold_pair(acc[0][lane], acc[1][lane], hi, [&](float x) {
                assert(bits(x) == bits(acc[1-hi][lane]));
                return acc[hi][lane ^ 16];
            });
            const float gate = acc[hi][lane % 16], up = acc[hi][lane % 16 + 16];
            assert(bits(gate) == bits(p.even));
            assert(bits(up) == bits(p.odd));
            if (std::isfinite(gate) && std::isfinite(up)) {
                const auto silu = [](float g, float u) { return g / (1.f + std::exp(-g)) * u; };
                assert(bits(silu(gate, up)) == bits(silu(p.even, p.odd)));
            }
        }
    }
    // The H11P WMMA B-matrix has independent output columns. The
    // active source rows must be byte-identical; only padding changes.
    for (int rows = 1; rows <= 128; ++rows) {
        const int width = 512/8;
        std::vector<int> src(width*rows), dst(128*width, -1);
        for (size_t i = 0; i < src.size(); ++i) src[i] = int(i+1);
        int read_rows = 0;
        for (int r = 0; r < (rows + 15) / 16 * 16; ++r) {
            const bool live = strata::prefill::h11p_b_live(r, rows);
            read_rows += int(live);
            for (int s = 0; s < width/8; ++s)
                for (int h = 0; h < 2; ++h) {
                    const int at = 8*s+4*h;
                    strata::prefill::h11p_copy_b_live(dst.data()+r*width+at, live ? src.data()+r*width+4*h : nullptr, s, live);
                }
            for (int c = 0; c < width; ++c)
                assert(dst[r*width+c] == (r < rows ? src[r*width+c] : 0));
        }
        assert(read_rows == rows); // a copy of the tail's last live row is not a new source row
    }
    check_iq3<false>();
    check_iq3<true>();
    std::puts("32896 exact IQ3_XXS/S raw activation-stage weight units passed");
    for (int k : {512, 2048}) for (bool gathered : {false, true})
        for (int r = 1; r <= 128; ++r) compare(k, r, gathered);
    std::puts("512 exact h11p B-stage tail, stride and source-map cases passed");
}
