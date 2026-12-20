// include/strata/core/per_device_flag.hpp - a yes / no answer that depends on the card, remembered per device.
//
// A layer split can run its stages on cards of two architectures (an RX 7900 XTX gfx1100 beside an RX 9070 XT gfx1201, #4431).  A choice of kernel that was
// made with `static const bool x = [] { ...the current device's arch... }();` is made once, by whichever stage reaches it first, and every other card gets
// that answer: a gfx11 matrix-core kernel launched on the gfx12 card, which has no code for it ("no kernel image is available for execution on the device",
// reported late by the next error check: gr_mix_r).  This asks the probe once per device ordinal instead.  Header only, no GPU: the probe is the caller's.
#pragma once

#include <atomic>
#include <cstddef>
#include <type_traits>

namespace strata::core {

template <int N = 64>
class PerDeviceFlag {
    static_assert(N > 0, "PerDeviceFlag: N must be positive");
public:
    /// The answer for device `dev`: supports both `probe(dev)` (per_device_flag API) and `probe()` (ink_caps API).
    template <class Probe>
    bool get(int dev, Probe&& probe) {
        if (dev < 0) return false;
        if constexpr (std::is_invocable_v<Probe, int>) {
            if (dev >= N) return probe(dev);
            const auto idx = static_cast<std::size_t>(dev);
            signed char v = v_[idx].load(std::memory_order_acquire);
            if (v == 0) {
                const signed char computed = probe(dev) ? 2 : 1;
                signed char expected = 0;
                if (v_[idx].compare_exchange_strong(expected, computed, std::memory_order_acq_rel, std::memory_order_acquire)) {
                    v = computed;
                } else {
                    v = expected;
                }
            }
            return v == 2;
        } else {
            if (dev >= N) return probe();
            const auto idx = static_cast<std::size_t>(dev);
            signed char v = v_[idx].load(std::memory_order_acquire);
            if (v == 0) {
                const signed char computed = probe() ? 2 : 1;
                signed char expected = 0;
                if (v_[idx].compare_exchange_strong(expected, computed, std::memory_order_acq_rel, std::memory_order_acquire)) {
                    v = computed;
                } else {
                    v = expected;
                }
            }
            return v == 2;
        }
    }

private:
    std::atomic<signed char> v_[static_cast<std::size_t>(N)] = {};   // 0 not asked yet, 1 no, 2 yes
};

}  // namespace strata::core
