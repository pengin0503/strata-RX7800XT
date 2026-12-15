#include "strata/kernels/mtp_q4_packed.hpp"
#include <array>
#include <cstdio>
#include <random>
#include <vector>

namespace p = strata::kernels::mtp_q4_packed;
#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "failed at line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

int main() {
    CHECK(p::eligible("1", "gfx1101:xnack-", 32, 2048, 95324, 1680));
    CHECK(!p::eligible(nullptr, "gfx1101", 32, 2048, 95324, 1680));
    CHECK(!p::eligible("10", "gfx1101", 32, 2048, 95324, 1680));
    CHECK(!p::eligible("1", "gfx11010", 32, 2048, 95324, 1680));
    CHECK(!p::eligible("1", "gfx1101", 64, 2048, 95324, 1680));
    CHECK(!p::eligible("1", "gfx1101", 32, 2560, 95324, 1680));
    CHECK(!p::eligible("1", "gfx1101", 32, 2048, 1, 1680));
    CHECK(!p::eligible("1", "gfx1101", 32, 2048, 1, 0));
    CHECK(p::eligible("1", "gfx1101", 32, 2048, 1, 1152));
    CHECK(p::row_bytes * 95324 == 109813248);
    CHECK(!p::ordered_eligible(nullptr, 95324, 1));
    CHECK(!p::ordered_eligible("10", 95324, 1));
    CHECK(!p::ordered_eligible("1", 95324, 2));
    CHECK(!p::ordered_eligible("1", 511, 1));
    CHECK(!p::ordered_eligible("1", INT32_MAX, 1));
    CHECK(p::ordered_eligible("1", 95324, 1));
    // Each projection tile must cover exactly its rows. Each reduction
    // thread must visit the same row sequence as the old persistent wave.
    for (int n : {512, 513, 543, 544, 545, 8193, 95324, 131071}) {
        CHECK(p::ordered_eligible("1", n, 1));
        std::vector<int> seen(n);
        for (unsigned block = 0; block < p::ordered_blocks(n); ++block) {
            for (int wave = 0; wave < p::tile_waves; ++wave) {
                const int first = (block * p::tile_waves + wave) * p::tile_rows;
                for (int j = 0; j < p::tile_rows && first + j < n; ++j) ++seen[first + j];
            }
        }
        for (int i : seen) CHECK(i == 1);
        const int nb = std::min(64, (n + 7) / 8);
        for (int b = 0; b < nb; ++b) for (int w = 0; w < 8; ++w) {
            int old_row = b * 8 + w;
            for (int r = p::ordered_chain_width * b + w; r < n; r += p::ordered_chains) {
                CHECK(r == old_row);
                old_row += 8 * nb;
            }
            CHECK(old_row >= n);
        }
    }

    // Bound every temporary native gather by the smaller, final allocation.
    for (int n : {2, 3, 7, 4096, 95324}) for (int stride : {1088, 1152, 1680, 2176}) {
        const auto chunk = p::gather_rows_per_chunk(n, stride);
        CHECK(chunk > 0 && chunk <= n && chunk * stride <= n * 1152);
    }

    std::mt19937 rng(0xaba0);
    for (int row = 0; row < 128; ++row) {
        std::array<uint8_t, 64 * 18> src;
        std::array<uint8_t, 64 * 18 + 2> out{};
        for (auto& byte : src) byte = row == 0 ? 0xff : uint8_t(rng());
        p::pack_row(src.data(), out.data() + 1);
        CHECK(out.front() == 0 && out.back() == 0);
        const auto* dst = out.data() + 1;
        // Independent decode of the two uint4 loads per lane and grouped scales.
        for (int lane = 0; lane < 32; ++lane) for (int g = 0; g < 4; ++g) {
            const auto* block = src.data() + 18 * (16 * g + lane / 2);
            const auto* scale = dst + 1024 + 8 * (lane / 2) + g * 2;
            CHECK(scale[0] == block[0] && scale[1] == block[1]);
            const auto* qs = dst + 512 * (g / 2) + 16 * lane + 8 * (g % 2);
            int original = 0, packed = 0;
            for (int i = 0; i < 16; ++i) {
                const int a = int(rng() & 255) - 128;
                const int j = 8 * (lane % 2) + i % 8 + 16 * (i / 8);
                original += (((block[2 + j % 16] >> (4 * (j / 16))) & 15) - 8) * a;
                packed += (((qs[i % 8] >> (4 * (i / 8))) & 15) - 8) * a;
            }
            CHECK(original == packed);
        }
    }
    return 0;
}
