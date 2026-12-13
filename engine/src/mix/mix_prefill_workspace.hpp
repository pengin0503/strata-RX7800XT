// SPDX-License-Identifier: 0BSD AND LGPL-3.0-or-later
#pragma once

namespace strata::mix {

// Snapshot once per prefill request, not per process. The dynamic chunk size
// still uses the conservative, unpruned budget so the selected shape is stable.
struct PrefillWorkspace {
    bool compact;
    bool fused;
    bool combine;
    bool gpu_router;
    bool layer_lora;

    constexpr bool rotation() const { return !compact || !fused; }
    // Even with fusion, a layer adapter can require the original FP32 shared
    // activations or gathered inputs. Do not base allocation on current scales.
    constexpr bool lora_or_unfused() const { return !compact || !fused || layer_lora; }
    constexpr bool slots() const { return !compact || combine; }
    constexpr bool scatter() const { return !compact || !combine; }
    constexpr bool host_plan() const { return !compact || !gpu_router; }
};

}  // namespace strata::mix
