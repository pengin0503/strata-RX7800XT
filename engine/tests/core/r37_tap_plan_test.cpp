#include "strata/core/tap_plan.hpp"
#include <cstdlib>
#include <iostream>
using namespace strata::core::tap_plan;
int main() {
    const auto check = [](bool yes, const char* what) {
        if (!yes) { std::cerr << what << '\n'; std::exit(1); }
    };
    const std::vector<int> usual{2, 13, 24, 35};
    const std::vector<int> last{2, 38};
    const auto block = Style::BlockInput, out = Style::Output;
    check(resolve_default({}, {}, {}, 2048, 40, usual) == block, "Swift geometry");
    check(resolve_default({}, {}, {}, 2560, 48, usual) == out, "Flash-Next compatibility");
    check(resolve_default({}, {}, "RadixArk/Qwen4", 2560, 48, usual) == block, "upstream pack identity");
    check(resolve_default({}, "output", {}, 2048, 40, usual) == out, "explicit pack metadata");
    check(resolve_default("output", "block-input", {}, 2048, 40, usual) == out, "CLI takes precedence");
    check(resolve_default("block_input", {}, {}, 2560, 48, usual) == block, "canonicalize underscore alias");
    check(resolve_default({}, "unexpected", {}, 2048, 40, usual) == std::nullopt, "reject unknown metadata");
    check(resolve_default({}, {}, {}, 2048, 40, last) == block, "entering final layer is allowed");
    check(resolve_default({}, {}, {}, 2048, 40, {2, 39}) == std::nullopt, "refuse tap without a destination");
    check(resolve_default({}, {}, {}, 2048, 40, {-1, 2}) == std::nullopt, "reject negative logical rows");
    check(resolve_default({}, {}, {}, 2048, 40, {}) == std::nullopt, "reject missing tap rows");
}
