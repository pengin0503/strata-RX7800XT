#include "strata/prefill/qsa_legacy_layout.hpp"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d: %s failed\n", __LINE__, #x); std::abort(); } } while (false)

template<int64_t H, int64_t D>
void run() {
    using Layout = strata::prefill::QsaLegacyLayout<H, D>;
    for (int64_t rows : {1, 3, 17, 129}) for (int64_t pad : {0, 19, 128}) {
        const int64_t cols = H * D, stride = cols + pad;
        std::vector<int64_t> result(size_t(rows * stride + 7), -1);
        CHECK(Layout::elements(rows) == rows * cols);
        for (int64_t i = 0; i < Layout::elements(rows); ++i) {
            const int64_t t = i / cols, h = i / D % H, d = i % D;
            CHECK(Layout::query(i) == (2 * H * t + 2 * h) * D + d);
            CHECK(Layout::gate(i) == (2 * H * t + 2 * h + 1) * D + d);
            const auto j = Layout::output(i, stride);
            CHECK(j == t * stride + h * D + d);
            CHECK(result[size_t(j)] == -1);
            result[size_t(j)] = i;
        }
        for (int64_t t = 0; t < rows; ++t)
            for (int64_t d = cols; d < stride; ++d) CHECK(result[size_t(t * stride + d)] == -1);
        for (int64_t i = rows * stride; i < (int64_t)result.size(); ++i) CHECK(result[size_t(i)] == -1);
    }
}
int main() {
    run<16,256>();
    run<24,256>();
    run<3,128>();
    std::puts("QSA legacy fallback: q4_lite, Flash-Next and shape oracle pass");
}
