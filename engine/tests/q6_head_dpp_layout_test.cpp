// Bitwise CPU reconstruction of the QL/QH loads used by the gfx1101 head.
#include "strata/kernels/q6_head_dpp.hpp"

#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>

namespace q = strata::kernels::q6_head_dpp;
static void check(bool pass, const char* message) {
    if (!pass) { std::cerr << message << '\n'; std::exit(1); }
}
static uint32_t word(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}

int main() {
    check(q::shape_ok(2048, 248320, 1) && q::shape_ok(2048, 65539, 1), "Swift and odd vocab are eligible");
    check(!q::shape_ok(1792, 248320, 1) && !q::shape_ok(2304, 248320, 1) && !q::shape_ok(2048, 248320, 2)
          && !q::shape_ok(2048, 65535, 1), "Fallback on unmatched dimensions");
    alignas(16) std::array<uint8_t, 11 * 8 * 210> weights{};
    uint32_t state = 0x8ad210bc;
    for (auto& byte : weights) { state ^= state << 13; state ^= state >> 17; state ^= state << 5; byte = state; }
    for (int row = 0; row < 11; ++row) {
        for (int pass = 0; pass < 2; ++pass) {
            struct Tile { std::array<uint32_t, 4> ql; std::array<uint32_t, 3> qh; };
            std::array<Tile, 32> tiles;
            const uint8_t* const base = weights.data() + row * 8 * 210;
            for (int lane = 0; lane < 32; ++lane) {
                const int b = q::aligned_block(q::superblock(lane, pass));
                const int l = b + q::ql_offset(lane);
                const int h = b + q::qh_pair_offset(lane);
                check(l >= 0 && h >= 0 && l + 16 <= 8*210 && h + 12 <= 8*210 && ((l | h) & 3) == 0,
                      "Every vector load remains aligned and inside the row");
                for (int j = 0; j < 4; ++j) tiles[lane].ql[j] = word(base + l + (4 * j));
                for (int j = 0; j < 3; ++j) tiles[lane].qh[j] = word(base + h + (4 * j));
            }
            for (int lane = 0; lane < 32; ++lane) {
                const int t = lane % 8;
                const int a = lane & ~7;
                const auto& self = tiles[lane];
                const auto& peer = tiles[a + q::selector_lane(q::kPair, t)];
                const auto& low = q::pair_hi(lane) ? peer.qh : self.qh;
                const auto& high = q::pair_hi(lane) ? self.qh : peer.qh;
                const uint32_t tail = t == 7 ? tiles[a + q::selector_lane(q::kFirst, t)].qh[0]
                                             : tiles[a + q::selector_lane(q::kAhead, t)].ql[0];
                const uint32_t lc[]{self.ql[0], self.ql[1], self.ql[2], self.ql[3], tail};
                const uint32_t hc[]{low[0], low[1], high[0], high[1], high[2]};
                const int sb = (lane >> 3) + 4 * pass;  // independent GGUF offsets
                const int l = sb * 210 + t * 16;
                const int h = sb * 210 + 128 + (t / 4) * 32 + (t % 2) * 16;
                for (int j = 0; j < 4; ++j) {
                    check(q::align_word(lc[j], lc[j + 1], q::half_aligned(sb)) == word(base + l + j * 4),
                          "DPP reconstructs all four exact QL dwords, including the row edge");
                    check(q::align_word(hc[j], hc[j + 1], q::half_aligned(sb)) == word(base + h + j * 4),
                          "DPP reconstructs all four exact QH dwords including halfword phases");
                }
            }
        }
    }
    std::cout << "Q6 native DPP layout: 5632 exact words, both halfword phases, 11 complete rows\n";
}
