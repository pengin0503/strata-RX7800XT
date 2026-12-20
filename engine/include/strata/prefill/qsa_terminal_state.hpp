// Continuation-only prompt read: only the last layer can lose its output.
// Every preceding block still produces the original input to the next one.
#pragma once

#include <cstdint>

namespace strata::prefill {

struct QsaTerminalUse {
    bool residual = false, taps = false, routes = false, diagnostics = false,
         split = false, paged = false, approximate = false, cpu_share = false;
};

struct QsaTerminalPlan {
    int mode = -1;  // -1: no probe, 0: reference, 1: no terminal output
    int64_t layer = -1;

    bool state_only(int64_t l) const { return mode == 1 && l == layer; }

    // Staging is also the source of the host-DMA writeback. At a partial
    // first page keep the prefix so the old cells survive the whole-page copy.
    bool needs_prefix(int64_t l, int64_t pos, int64_t page) const {
        return !state_only(l) || page <= 0 || pos % page != 0;
    }
};

inline QsaTerminalPlan qsa_terminal_plan(const char* mode, int64_t layers, int64_t interval, QsaTerminalUse use) {
    if (!mode || (*mode != '0' && *mode != '1') || mode[1] ||
        layers <= 0 || interval <= 0 || layers % interval != 0 ||
        use.residual || use.taps || use.routes || use.diagnostics ||
        use.split || use.paged || use.approximate || use.cpu_share) return {};
    return {*mode - '0', layers - 1};
}

}  // namespace strata::prefill
