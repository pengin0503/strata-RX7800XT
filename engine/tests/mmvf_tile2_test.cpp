#include "strata/kernels/mmvf_tile2.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace tile = strata::kernels::mmvf_tile2;

// Replicate both 32-lane butterflies, including the two additions of +0
// in the second one. Only the lane-zero result reaches the output row.
static float reduce(float* v) {
    float warp[32]{};
    for (int i = 0; i < 8; ++i) {
        float* lane = v + 32 * i;
        for (int d = 16; d; d /= 2)
            for (int l = 0; l < d; ++l) lane[l] += lane[l + d];
        warp[i] = lane[0];
    }
    for (int d = 16; d; d /= 2)
        for (int l = 0; l < d; ++l) warp[l] += warp[l + d];
    return warp[0];
}

static float expand(uint16_t w) {
    const uint32_t bits = uint32_t(w) << 16;
    float value;
    std::memcpy(&value, &bits, 4);
    return value;
}

static void run(bool index, int nt) {
    constexpr int k = 2048;
    const int n = index ? 128 : 256;
    const int m = index ? 512 : 0;
    std::vector<uint16_t> w(k*n), q(k*m);
    std::vector<float> x(k*nt), y(n*nt + 2, -19.f), z(m*nt + 2, -21.f);
    std::mt19937 rng(91);
    for (auto* weight : {&w, &q})
        for (auto& b : *weight) b = uint16_t((rng() & 0x8000) | (0x3800 + rng()%4096));
    for (auto& v : x) v = std::ldexp(float(int(rng() % 20001) - 10000), -11);
    int loads = 0;
    for (int b = 0; b < (n+m)/2; ++b) {
        const auto rows = tile::map(b, index);
        const auto& weights = rows.query ? q : w;
        auto& out = rows.query ? z : y;
        assert(rows.first >= 0 && rows.first + 1 < rows.stride);
        assert(rows.stride == (rows.query ? m : n));
        float lane[3][2][256]{};
        for (int t = 0; t < 256; ++t) {
            for (int pass = 0; pass < 4; ++pass) {
                const int p = 2 * tile::pair(t, pass);
                for (int tok = 0; tok < nt; ++tok) {
                    const float lo = x[tok*k + p], hi = x[tok*k + p+1];
                    ++loads;
                    for (int r = 0; r < 2; ++r) {
                        uint32_t packed;
                        std::memcpy(&packed, &weights[(rows.first+r)*k+p], 4);
                        float& a = lane[tok][r][t];
                        a = tile::dot(packed, lo, hi, a);
                    }
                }
            }
        }
        for (int tok = 0; tok < nt; ++tok)
            for (int r = 0; r < 2; ++r)
                out[1 + tok*rows.stride + rows.first+r] = reduce(lane[tok][r]);
    }
    assert(loads*2 == (n+m)*nt*1024);
    for (int row = 0; row < n+m; ++row) {
        const uint16_t* weight = row < n ? w.data()+row*k : q.data()+(row-n)*k;
        for (int tok = 0; tok < nt; ++tok) {
            float lane[256]{};
            for (int i = 0; i < k; ++i) {
                auto& a = lane[(i/2)%256];
                a = std::fma(expand(weight[i]), x[tok*k+i], a);
            }
            const float ref = reduce(lane);
            const float got = row < n ? y[1+tok*n+row] : z[1+tok*m+row-n];
            assert(std::memcmp(&ref, &got, 4) == 0);
        }
    }
    assert(y.front() == -19.f && y.back() == -19.f && z.front() == -21.f && z.back() == -21.f);
}

int main() {
    for (int nt = 0; nt <= 16; ++nt) {
        const bool ok = nt == 1 || nt == 3;
        assert(tile::shape(2048, 256, 0, nt) == ok);
        assert(tile::shape(2048, 128, 512, nt) == ok);
        assert(!tile::shape(2048, 128, 0, nt) && !tile::shape(2048, 256, 512, nt));
        assert(!tile::shape(2560, 256, 0, nt) && !tile::shape(2048, 128, 511, nt));
        assert(!tile::index_allowed(nt, true, true, false, false));
        assert(!tile::index_allowed(nt, true, false, true, false));
        assert(!tile::index_allowed(nt, true, false, false, true));
        assert(tile::index_allowed(nt, false, false, false, false) == (nt == 1));
        assert(tile::index_allowed(nt, true, false, false, false) == ok);
        if (ok) { run(false, nt); run(true, nt); }
    }
    std::puts("mmvf tile2: 3584 exact output bit patterns, router and K+Q, T=1/3");
}
