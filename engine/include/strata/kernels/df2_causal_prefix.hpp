#pragma once

namespace strata::kernels {

struct Df2CausalPrefix {
    int active_rows = 8; // anchor plus offered rows; never the physical tile width
    int final_begin = 0; // the final norm's anchor has no remaining consumer
    constexpr int final_rows() const { return active_rows - final_begin; }
};

// This plan is only applied after the last layer has produced its full Q/K/V
// inputs. In particular, never truncate the keys: a future V with Inf/NaN can
// affect the implementation's 0*V PV accumulation even with a causal mask.
inline constexpr Df2CausalPrefix df2_causal_prefix(bool enabled, bool causal, bool complete, int width, int drafts) {
    return enabled && causal && complete && width == 2048 && drafts > 0 && drafts < 7
        ? Df2CausalPrefix{drafts + 1, 1} : Df2CausalPrefix{};
}

}  // namespace strata::kernels
