#pragma once

#include <string_view>

namespace strata::core {

// The selector dispatch uses a single storage type for predecessor and successor rows.
inline constexpr bool dflash2_selector_codebooks_compatible(std::string_view pred, std::string_view succ) {
    return pred == succ && (pred == "q4_0" || pred == "bf16");
}

}  // namespace strata::core
