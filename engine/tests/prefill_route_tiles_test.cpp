#include "strata/prefill/route_tiles.hpp"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

using namespace strata::prefill;

static void parity(int n, int k, int experts, int pattern, std::mt19937& rng) {
    const auto plan = route_tiles(n, experts);
    assert(plan.tiles >= 1);
    assert(plan.tiles <= 128);
    auto expert = [pattern, k, experts, &rng](int i) {
        if (pattern == 0) return (i % k) % experts;              // all requests contend for K experts
        if (pattern == 1) return (i + i / k * 13) % experts;    // balanced
        if (pattern == 2) return int(rng() % experts);           // diffuse
        return (i / 1024 + i % k) % experts;                    // disjoint/overlapping tile prefixes
    };
    std::vector<int32_t> ids(n), count(experts), ref_slot(n), ref_src(n), seen(n), src(n), offsets(experts);
    for (int i = 0; i < n; ++i) {
        ids[i] = expert(i);
        ++count[ids[i]];
    }
    std::exclusive_scan(count.begin(), count.end(), offsets.begin(), 0);
    auto ref = offsets;
    for (int i = 0; i < n; ++i) {
        ref_slot[i] = ref[ids[i]]++;
        ref_src[ref_slot[i]] = i / k;
    }

    std::vector<int32_t> tables(plan.tiles * experts);
    auto index = [experts](int tile, int e) { return tile * experts + e; };
    for (int tile = 0; tile < plan.tiles; ++tile) {
        for (int64_t base = plan.first(tile); base < n; base += plan.stride())
            for (int i = int(base); i < std::min<int64_t>(base + kRouteTile, n); ++i) {
                ++tables[index(tile, ids[i])];
                ++seen[i];
            }
    }
    assert(std::all_of(seen.begin(), seen.end(), [](int v) { return v == 1; }));
    for (int e = 0; e < experts; ++e) {
        int acc = 0;
        for (int tile = 0; tile < plan.tiles; ++tile) {
            auto& c = tables[index(tile, e)];
            const int next = acc + c;
            c = acc;
            acc = next;
        }
        assert(acc == count[e]);
    }

    std::vector<int32_t> slot(n), visits(n), work;
    // Model reverse CTA scheduling and a random order of LDS atomic updates
    // within the CTA. The expert's physical row order may change but never
    // its input token or the token/rank consumer of the output.
    for (int tile = plan.tiles; tile-- > 0;) {
        work.clear();
        for (int64_t base = plan.first(tile); base < n; base += plan.stride())
            for (int64_t i = base; i < std::min<int64_t>(base + kRouteTile, n); ++i) work.push_back(int(i));
        std::shuffle(work.begin(), work.end(), rng);
        for (int i : work) {
            const int e = ids[i], row = offsets[e] + tables[index(tile, e)]++;
            assert(row >= offsets[e] && row < offsets[e] + count[e]);
            ++visits[row];
            slot[i] = row;
            src[row] = k == 8 ? route_source<8>(i, k) : route_source(i, k);
        }
    }
    assert(std::all_of(visits.begin(), visits.end(), [](int v) { return v == 1; }));
    const auto projected = [](int token, int e) { return float(token * 17 + e * 7) * 0.01327f; };
    for (int start = 0; start < n; start += k) {
        float actual = 0, expected = 0;
        for (int i = start; i < std::min(start + k, n); ++i) {
            assert(src[slot[i]] == ref_src[ref_slot[i]]);
            const float weight = 1.0f / float(2 + (i % k));
            actual += weight * projected(src[slot[i]], ids[i]);
            expected += weight * projected(ref_src[ref_slot[i]], ids[i]);
        }
        assert(std::memcmp(&actual, &expected, sizeof(float)) == 0);  // the original routed-rank accumulation order
    }
}

int main() {
    assert(!route_tiles(kRouteMinEntries - 1, 256).tiles);
    assert(!route_tiles(kRouteMinEntries, 0).tiles);
    assert(!route_tiles(kRouteMinEntries, 513).tiles);
    assert(!route_tiles(int64_t(INT32_MAX) + 1, 256).tiles);
    std::mt19937 rng(8372);
    for (int n : {32768, 32769, 49131, 65536, 131072, 131073, 181123}) {
        for (int k : {6, 8, 10}) {
            for (int experts : {8, 121, 256, 512}) {
                for (int pattern = 0; pattern < 4; ++pattern) parity(n, k, experts, pattern, rng);
            }
        }
    }
    for (int k : {1, 6, 8, 10}) {
        assert(route_source(INT32_MAX - 1, k) == (INT32_MAX - 1) / k);
    }
    assert(route_source<8>(INT32_MAX - 1, 8) == (INT32_MAX - 1) / 8);
    assert(route_tiles(8192 * 8, 256).bytes() == 65536);
    std::puts("336 routed grouping simulations passed, including 8K Swift");
}
