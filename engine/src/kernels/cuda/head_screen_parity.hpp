#pragma once

#include "strata/kernels/head_screen_2bit.hpp"

namespace strata::kernels::head_screen {

// For graph parity only. Borrowed device arrays [T][count] are overwritten
// by the next launch on this handle. Read them on the execution stream.
struct CandidateView {
    const float* scores;
    const int32_t* ids;
    int count;
    const float* top_scores;
    const int32_t* top_ids;
};
CandidateView parity_view(const HeadScreen2BitHandle* h);

}  // namespace strata::kernels::head_screen
