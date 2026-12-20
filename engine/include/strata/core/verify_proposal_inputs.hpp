// Stage only the proposal inputs that the verifier graph did not already copy.
#pragma once

#include <cstddef>
#include <cstdint>
#include "strata/core/spec_prob.hpp"

namespace strata::core {

struct VerifyProposalInputs {
    const int32_t* drafts = nullptr;
    const int32_t* q = nullptr;
    bool ready = false;
};

// device_window, when non-null, has all T freshly copied verifier IDs
// (including the root). It cannot be modified before proposal sampling.
template<int MaxT, class Acquire, class Upload>
VerifyProposalInputs stage_verify_proposal_inputs(int T, int nq, const int32_t* host_window,
    const int32_t* device_window, const int32_t* host_q, Acquire acquire, Upload upload) {
    if (MaxT <= 0 || T < 0 || T > MaxT || nq < 0 || nq > MaxT) return {};
    const bool need_drafts = T > 1 && device_window == nullptr;
    if (need_drafts && host_window == nullptr) return {};
    if (nq > 0 && host_q == nullptr) return {};
    const bool need_staging = need_drafts || nq > 0;
    int32_t* staging = need_staging ? acquire() : nullptr;
    if (need_staging && staging == nullptr) return {};
    const int32_t* drafts = nullptr;
    if (T > 1) {
        if (device_window) drafts = device_window + 1;
        else {
            if (!upload(staging, host_window + 1, static_cast<size_t>(T - 1))) return {};
            drafts = staging;
        }
    }
    int32_t* q = nq > 0 ? staging + MaxT : nullptr;
    if (nq > 0 && !upload(q, host_q, static_cast<size_t>(nq) * kSpecQStride)) return {};
    return {drafts, q, true};
}

}  // namespace strata::core
