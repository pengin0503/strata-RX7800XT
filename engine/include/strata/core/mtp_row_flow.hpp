#pragma once

#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/gfx_arch.hpp"

namespace strata::core {

// A serial draft catches up exactly [0, a]. Its graph is keyed by that
// width, so the input to the one-row attention/MLP tail is known at capture.
// Forced chains and full-window catch-up can select an interior row instead.
struct MtpRowFlow {
    bool direct;
    int rows;

    static bool eligible(const char* flag, const char* arch, int wave, bool native, bool shared, bool force, bool all) {
        return flag && std::strcmp(flag, "1") == 0 && strata::kernels::gfx_arch_is(arch, "gfx1101") &&
               wave == 32 && native && !shared && !force && !all;
    }

    int front_row() const { return direct ? rows - 1 : 0; }
    int step_row(int max_t) const { return direct ? rows - 1 : 2 * max_t - 1; }

    // The first three entries are always token/step/position. Entry four
    // selects a dynamic row, five stages the device residual, six and seven
    // hold a second copy of the selected step and position for the old path.
    const float* stage(const strata::kernels::MappedCopy (&inputs)[7], void* stream) const {
        strata::kernels::copy_from_mapped_multi(inputs, direct ? 3 : 7, stream);
        return static_cast<const float*>(direct ? inputs[4].src : inputs[4].dst);
    }

    // Only the hidden RMS reads this pointer, before the same stream writes
    // its new residual. No final residual is needed after the last step.
    const float* next(const float* r, const float* rin) const { return direct ? r : rin; }
    bool reuse_q8(bool native, bool branch) const { return direct && native && !branch; }
};

} // namespace strata::core
