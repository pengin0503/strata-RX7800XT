// Exercise the exact selector used by every CTA; no HIP installation or device needed.
#include "../src/kernels/mmvq_fused_plan.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace strata::kernels;

#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #cond); std::exit(1); } } while (0)

static void check(int cols, std::array<int, 3> types, std::array<int, 3> rows, unsigned mask, const char* extra = "1") {
    int weights[3]{};
    std::vector<float> y[3];
    NativeMmvqProjection p[3];
    const int count = rows[2] ? 3 : 2;
    for (int i = 0; i < count; ++i) {
        y[i].resize(2 + rows[i] * cols);
        p[i] = {types[i], rows[i], &weights[i], y[i].data() + 1};
    }
    const auto plan = mmvq_fusion::plan(p, count, 2048, cols, extra);
    CHECK(plan.mask == mask);
    const int tile = cols == 1 && plan.a.type == 23 ? 4 : 2;
    for (int b = 0; b < plan.blocks; ++b) {
        int local = b;
        const auto q = plan.select(local);
        int i = 0;
        while (i < count && q.weights != p[i].weights) ++i;
        CHECK(i < count && (mask & (1u << i)) && q.type == types[i]);
        CHECK(q.y == p[i].y && q.rows == rows[i]);
        CHECK(local >= 0 && tile * local < q.rows);
        for (int c = 0; c < cols; ++c)
            for (int r = tile * local; r < q.rows && r < tile * local + tile; ++r)
                ++q.y[c * q.rows + r];
    }
    for (int i = 0; i < count; ++i) {
        CHECK(y[i].front() == 0 && y[i].back() == 0);
        for (int j = 1; j <= cols * rows[i]; ++j) CHECK(y[i][j] == ((mask >> i) & 1u));
    }
}

int main() {
    for (int c : {2, 3, 4, 5, 6, 7, 8}) {
        for (int t : {2, 6, 8, 12, 13, 14}) {
            check(c, {t,t,t}, {512,512,8192}, 7);
            check(c, {t,t,t}, {8192,4096,0}, 3);
            check(c, {t,t,t}, {512,512,0}, 3);
            for (int a = 1; a <= 9; ++a)
                for (int b = 1; b <= 9; ++b)
                    for (int d = 0; d <= 9; ++d)
                        check(c, {t,t,t}, {a,b,d}, d ? 7 : 3);
        }
        check(c, {13,13,8}, {3,5,7}, 3);
        check(c, {13,8,13}, {3,5,7}, 5);
        check(c, {13,8,8}, {3,5,7}, 6);
        check(c, {13,8,12}, {3,5,7}, 0);
        check(c, {13,8,0}, {3,5,0}, 0);
        check(c, {14,14,8}, {3,5,7}, 3);
        check(c, {11,11,8}, {3,5,7}, 0);
    }
    // T=1: Q4_K/Q5_K, IQ4_XS and Q8_0 cover the split Swift GDN projections,
    // QSA K/V and shared experts. A partial CTA must decline the entire fusion.
    for (const char* off : std::array<const char*, 6>{nullptr, "", "0", "01", "1x", "2"}) {
        for (int t : {2,6,11,14,20}) {
            check(1, {t,t,t}, {512,512,8192}, 0, off);
            check(1, {8,t,t}, {512,512,8192}, 0, off);
        }
        for (int t : {8,12,13,23}) check(1, {t,t,t}, {512,512,8192}, 7, off);
        for (int t : {2,6,14}) check(2, {t,t,t}, {512,512,8192}, 7, off);
    }
    for (int t : {2,6,8,11,12,13,14,20,23}) {
        check(1, {t,t,t}, {8192,4096,0}, 3);
        check(1, {t,t,t}, {512,512,8192}, 7);
        check(1, {t,t,t}, {512,512,0}, 3);
        check(1, {t,t,t}, {512,511,0}, 0);
        check(1, {t,t,t}, {512,512,1}, 0);
        check(1, {t,t,t}, {2,6,0}, t == 23 ? 0 : 3);
        check(1, {t,t,t}, {4,8,12}, 7);
    }
    check(1, {8,13,8}, {512,511,512}, 5);
    check(1, {8,23,23}, {1,4,8}, 6);
    check(1, {13,8,23}, {4,4,4}, 0);
    for (int t : {7,16,17,18,21,22,29,42}) check(1, {t,t,t}, {512,512,0}, 0);
    for (int t : {11,20}) check(2, {t,t,t}, {512,512,0}, 0);
    int w[2]; float y[2];
    NativeMmvqProjection p[] = {{12, 1, &w[0], &y[0]}, {12, 1, &w[1], &y[1]}};
    const auto ok = [&](int n, int k, int c) { return mmvq_fusion::plan(p, n, k, c).mask != 0; };
    CHECK(!ok(1,2048,2) && !ok(4,2048,2) && !ok(2,2048,1) && !ok(2,2048,9));
    CHECK(!ok(2,0,4) && !ok(2,32,4) && !ok(2,INT_MAX - 255,4) && ok(2,256,4));
    p[0].rows = p[1].rows = 2;
    CHECK(ok(2,2048,1) && !ok(2,4096,1) && !ok(2,1024,1) && !ok(2,2048,0));
    p[0].rows = 1;
    p[1].rows = INT_MAX / 8 + 1; CHECK(!ok(2,2048,8));
    p[1].rows = 1;
    for (int type : {2,6,8}) {
        p[0].type = p[1].type = type;
        CHECK(ok(2,32,8) && !ok(2,33,8));
    }
    p[1].rows = INT_MAX; CHECK(!ok(2,2048,4));
    p[1].rows = -1; CHECK(!ok(2,2048,4));
    p[1].rows = 1; p[1].weights = nullptr; CHECK(!ok(2,2048,4));
    p[1].weights = reinterpret_cast<const char*>(&w[1]) + 1; CHECK(!ok(2,2048,4));
    std::puts("MMVQ fused block and stride coverage: PASS");
}
