#pragma once

#include <cstdint>

namespace strata::prefill {

// Chunks c and c+2 alias in the layer-major host-mode ping-pong.
// Only a complete single-stage, single-prompt walk on <=2 chunks can keep
// both unchanged between layers. The initial embedding never reads them.
constexpr bool swift_lm_keep_residual_slots(int64_t chunks, bool vram, bool split, bool single) {
    return !vram && !split && single && chunks > 0 && chunks <= 2;
}

}  // namespace strata::prefill
