#pragma once
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_DF2_WORK_HD __host__ __device__
#else
#define STRATA_DF2_WORK_HD
#endif

namespace strata::kernels {

// Eight physical block rows are required by existing Q/K/V and GEMM
// layout. Only dead final-layer outputs and repeated mask RMS are optional.
struct Df2Sm86WorkPlan {
    bool mask_reuse{};
    int selector_offset{};
    int terminal_live{8}, terminal_begin{}, terminal_rows{8};

    static constexpr Df2Sm86WorkPlan make(int width, int selector_width, int drafts,
                    bool causal, bool masks, bool selector, bool terminal) noexcept {
        Df2Sm86WorkPlan p{};
        const bool supported=width>0 && width<=3072 && width%512==0 &&
                             drafts>0 && drafts<=7;
        if (!supported) return p;
        p.mask_reuse=masks;
        if (selector && selector_width==width) p.selector_offset=width;
        if (terminal && causal && drafts<7) {
            p.terminal_live=drafts+1;
            p.terminal_begin=1;
            p.terminal_rows=drafts;
        }
        return p;
    }
};

// Preserve destination slots [0,live_context) and [8,16). The other
// context slots have no consumers in this draft launch.
STRATA_DF2_WORK_HD constexpr int df2_sm86_rope_slot(int block, int live_context) noexcept {
    return block<live_context ? block : 8+block-live_context;
}

// Two pinned/device transfer slots. A reused slot needs both host DMA
// completion and the previous device quantizer's consume event.
struct Df2ContextSlot {
    int slot;
    bool reused;
    constexpr explicit Df2ContextSlot(int tile) noexcept : slot(tile&1),reused(tile>=2) {}
};

} // namespace strata::kernels
#undef STRATA_DF2_WORK_HD
