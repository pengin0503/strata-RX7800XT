#include "strata/core/ple_window_copy.hpp"
#include <cstdio>
#include <vector>
#include <cstdint>
using strata::core::copy_ple_window_input;
int main() {
    for (bool wait : {false, true}) for (bool opt : {false, true})
    for (int64_t rows : {1, 2, 3, 8, 9, 16, 128, 512})
    for (int64_t width : {128, 4096, 4097, 8192, 8196}) {
        std::vector<int> calls;
        copy_ple_window_input(wait, opt, rows, width,
            [&] { calls.push_back(1); }, [&] { calls.push_back(2); }, [&] { calls.push_back(3); });
        const bool fused = wait && opt && rows <= 8 && width <= 8192 && width % 4 == 0;
        const auto expected = fused ? std::vector<int>{3}
                                  : wait ? std::vector<int>{1, 2} : std::vector<int>{2};
        if (calls != expected) {
            std::fprintf(stderr, "PLE dispatch mismatch: wait=%d opt=%d rows=%lld width=%lld\n",
                         wait, opt, (long long)rows, (long long)width);
            return 1;
        }
    }
    std::puts("PASS: 160 dispatch combinations; original wait order and no-wait path retained");
}
