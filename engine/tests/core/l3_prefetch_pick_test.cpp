#include "strata/kernels/cpu/l3_prefetch_pick.hpp"
#include <array>
#include <atomic>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <random>
#include <thread>
#include <vector>

using namespace strata::kernels::cpu::detail;
void check(bool ok) { if (!ok) std::abort(); }

std::vector<int> prefetch_ref(const std::vector<float>& scores, const std::vector<int32_t>& res,
                             int nt, int k, int top) {
    const int ne = int(res.size());
    std::vector<int32_t> votes(ne), order(ne);
    k = std::min(k, ne);
    for (int t = 0; t < nt; ++t) {
        for (int e = 0; e < ne; ++e) order[e] = e;
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            const float x = scores[t * ne + a], y = scores[t * ne + b];
            const bool nx = std::isnan(x), ny = std::isnan(y);
            if (nx != ny) return !nx;
            if (nx) return a < b;
            return x > y || (x == y && a < b);
        });
        for (int r = 0; r < k; ++r) if (res[order[r]] < 0) votes[order[r]] += k - r;
    }
    std::vector<int> out;
    for (int p = 0; p < std::min(top, 16); ++p) {
        const int e = int(std::max_element(votes.begin(), votes.end()) - votes.begin());
        if (!votes[e]) break;
        out.push_back(e);
        votes[e] = 0;
    }
    return out;
}

int main() {
    std::mt19937 rng(498);
    const float values[] = {-INFINITY, -2.0f, 0.0f, -0.0f, 1.0f, 1.0f, INFINITY, NAN};
    for (int ne : {1, 7, 256, 513}) for (int nt : {1, 3, 8, 16})
        for (int k : {1, 8, 64, 1024}) for (int top : {1, 4, 16, 23}) for (int rep = 0; rep < 14; ++rep) {
            std::vector<int32_t> res(ne), once(ne), votes(ne);
            std::vector<float> scores(ne * nt);
            for (int32_t& r : res) r = rep == 0 || rng() % 6 ? 0 : -1;
            for (float& v : scores) v = values[rng() % 8];
            int picks[16];
            const int n = l3_prefetch_picks(scores.data(), res.data(), ne, nt, k, top, once.data(), votes.data(), picks);
            check(std::vector<int>(picks, picks+n) == prefetch_ref(scores, res, nt, k, top));
        }
    for (int repeat = 0; repeat < 80; ++repeat) for (int workers : {2,3,5,9}) {
        L3PrefetchPublication pub;
        pub.reset();
        std::array<int, 9> rows{};
        std::atomic<int> elected{0};
        std::vector<std::thread> members;
        for (int j = 0; j < workers; ++j) members.emplace_back([&,j] {
            rows[j] = j+3;
            if (pub.arrive_last(workers)) {
                elected.fetch_add(1, std::memory_order_relaxed);
                for (int i = 0; i < workers; ++i) check(rows[i] == i+3);
                pub.blobs[0] = reinterpret_cast<const uint8_t*>(rows.data());
                pub.publish(1);
            }
            while (pub.ready() < 0) std::this_thread::yield();
            check(pub.ready() == 1 && pub.blobs[0] == reinterpret_cast<const uint8_t*>(rows.data()));
        });
        for (auto& t : members) t.join();
        check(elected.load() == 1);
        pub.reset();
        check(pub.ready() < 0);
    }
}
