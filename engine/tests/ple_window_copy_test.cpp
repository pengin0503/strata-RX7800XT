#include "strata/core/ple_window_copy.hpp"
#include <cassert>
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
        std::vector<int> expected;
        if (wait && opt && rows <= 8 && width <= 8192 && width % 4 == 0) expected = {3};
        else if (wait) expected = {1, 2};
        else expected = {2};
        assert(calls == expected);
    }
    std::puts("PASS: 160 dispatch combinations; original wait order and no-wait path retained");
}
