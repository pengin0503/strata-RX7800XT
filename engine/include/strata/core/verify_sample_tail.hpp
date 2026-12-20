// Same-stream sampled-head join. There is still a mandatory completion
// fence; nothing in this policy publishes tokens or advances a session.
#pragma once

#include "strata/kernels/sampler.hpp"

namespace strata::core {

struct VerifySampleTailIn {
    bool solo_native = false;
    bool materialized = false;
    bool plain_sample = false;
    bool service_done = false;
    constexpr bool admit() const noexcept {
        return solo_native && materialized && plain_sample && service_done;
    }
};

template<class Status>
struct VerifySampleTailJoin {
    Status fence;
    kernels::SampleTailSubmit sample;
};

template<class Submit, class Wait>
auto join_verify_sample_tail(bool early, Submit submit, Wait wait) {
    struct DrainOnThrow {
        Wait& wait_fn;
        bool active = true;
        ~DrainOnThrow() {
            if (active) (void)wait_fn();
        }
    } guard{wait, early};
    const auto result = early ? submit() : kernels::SampleTailSubmit::Deferred;
    guard.active = false;
    // A failed submission can have queued the first half of the sampler.
    // In both success and failure, drain before releasing the graph inputs.
    return VerifySampleTailJoin<decltype(wait())>{wait(), result};
}

}  // namespace strata::core
