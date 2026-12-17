#pragma once

#include <array>

namespace strata::kernels::cpu {

// Structural fingerprint, not a filename or an assertion about model contents.
// Swift GSQ-RCO IQ3_XXS, revision 6e756eda: first 40 trunk layers ONLY.
// See docs/research/swift_deep_device_2026_12_14/swift_header.json.
// GGML type IDs ordered as gate / up / down, one triple per block.
inline constexpr std::array<std::array<int, 3>, 40> kSwiftIq3XxsRoster = {{
    {16,16,21}, {29,29,16}, {16,16,17}, {22,22,22}, {16,16,21},
    {17,17,21}, {22,22,21}, {21,21,21}, {22,22,18}, {16,16,21},
    {22,22,18}, {22,22,21}, {17,17,22}, {18,18,21}, {16,16,21},
    {21,21,21}, {21,21,21}, {22,22,21}, {22,22,21}, {21,21,21},
    {21,21,21}, {21,21,21}, {17,17,21}, {21,21,21}, {21,21,21},
    {21,21,21}, {17,17,18}, {21,21,21}, {22,22,22}, {21,21,21},
    {21,21,21}, {21,21,21}, {21,21,21}, {22,22,21}, {18,18,21},
    {21,21,22}, {21,21,21}, {18,18,18}, {21,21,21}, {21,21,21},
}};

} // namespace strata::kernels::cpu
