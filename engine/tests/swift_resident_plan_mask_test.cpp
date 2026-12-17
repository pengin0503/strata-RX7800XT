#include "strata/kernels/swift_resident_plan_mask.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
using namespace strata::kernels::swift_resident;
void check(bool ok, const char* why) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", why); std::exit(1); }
}

uint32_t next(uint32_t& x) {
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    return x;
}

int masks() {
    int checks = 0;
    for (uint32_t mask = 1; mask < 65536u; ++mask)
        for (int plane = 0; plane < 4; ++plane) {
            const uint32_t lo = (plane & 1 ? mask : 0u) | (plane & 2 ? mask << 16u : 0u);
            const uint32_t hi = (plane & 1 ? 0u : mask << 16u) | (plane & 2 ? 0u : mask);
            int first = -1, count = 0;
            for (int p = 0; p < 64; ++p)
                if (((p < 32 ? lo : hi) >> (p & 31)) & 1u) {
                    if (first == -1) first = p;
                    ++count;
                }
            int before = 0;
            for (int p = 0; p < 64; ++p)
                if (((p < 32 ? lo : hi) >> (p & 31)) & 1u) {
                    const Occurrence a = occurrence(lo, hi, p);
                    check(a.first == first && a.count == count && a.rank == before, "all bit windows incl 31/32 and 63");
                    ++before;
                    ++checks;
                }
        }
    return checks;
}

struct Plan { std::vector<int> head, dst, tok, slots; };

Plan plan_oracle(const std::vector<int>& ids, const std::array<int, 256>& res) {
    Plan out;
    std::vector<int> order;
    for (int id : ids) {
        if (id < 0 || id >= 256 || res[id] < 0) continue;
        if (std::find(order.begin(), order.end(), id) == order.end()) order.push_back(id);
    }
    for (int id : order) {
        out.slots.push_back(res[id]); out.head.push_back((int) out.dst.size());
        for (int i = 0; i < (int) ids.size(); ++i)
            if (ids[i] == id) {
                out.dst.push_back(i); out.tok.push_back(i / 8);
            }
    }
    out.head.push_back((int) out.dst.size());
    return out;
}

Plan from_membership(const std::vector<int>& ids, const std::array<int, 256>& res) {
    std::array<uint32_t, 512> bitplanes{};
    for (int t = 0; t < (int) ids.size(); ++t) {
        const int id = ids[t];
        if (id >= 0 && id < 256 && res[id] >= 0) bitplanes[plane_index(id, t)] |= member_bit(t);
    }
    Plan out;
    std::array<int, 64> head;
    int entries = 0;
    for (int t = 0; t < (int) ids.size(); ++t) {
        const int e = ids[t];
        if (e < 0 || e >= 256 || res[e] < 0) continue;
        const auto a = occurrence(bitplanes[2 * e], bitplanes[2 * e + 1], t);
        if (a.first == t) {
            out.head.push_back(entries); out.slots.push_back(res[e]); head[t] = entries;
            entries += a.count;
        }
    }
    out.head.push_back(entries); out.dst.resize(entries); out.tok.resize(entries);
    for (int t = 0; t < (int) ids.size(); ++t) {
        const int e = ids[t];
        if (e < 0 || e >= 256 || res[e] < 0) continue;
        const auto a = occurrence(bitplanes[2 * e], bitplanes[2 * e + 1], t);
        const int where = head[a.first] + a.rank;
        out.dst[where] = t; out.tok[where] = t / 8;
    }
    return out;
}
}

int main() {
    const int bitmap_cases = masks();
    uint32_t seed = 32845;
    int plans = 0;
    for (int rows = 1; rows <= 8; ++rows) for (int g : {1, 2, 4, 7, 8, 32, 255, 256})
        for (int k = 0; k < 256; ++k) {
            std::array<int, 256> res{};
            for (int& v : res) v = int(next(seed) % 65536);
            std::vector<int> ids(rows * 8);
            for (int& id : ids) id = int(next(seed) % g);
            for (int pass = 0; pass < 3; ++pass) {
                if (pass == 1) {
                    for (int& v : res) if (next(seed) % 3 != 0) v = -1;
                    for (int& id : ids) if (next(seed) % 17 == 0) id = (next(seed) & 1) ? -1 : 256;
                }
                if (pass == 2) res.fill(-1);
                const Plan a = plan_oracle(ids, res), b = from_membership(ids, res);
                check(a.head == b.head && a.dst == b.dst && a.tok == b.tok && a.slots == b.slots,
                      "identical first-occurrence groups and ranks for complete, partial and zero hits");
                ++plans;
            }
        }
    std::printf("%d bit positions and %d resident plans matched\n", bitmap_cases, plans);
}
