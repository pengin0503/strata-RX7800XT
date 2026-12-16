#pragma once

#include <cstring>

namespace strata::spec {

struct MtpConfidenceUse {
    bool serial_native_greedy = false;
    bool policy = false;
    bool diagnostic = false;
    bool lookup_chain = false;
    bool other_drafter = false;
    double min_probability = 0;
    double product_cut = 0;
    double cumulative_mass = 0;
};

// Ordinary suffix lookup uses the draft ID, never its confidence. A lookup
// *chain* or any policy that reads probabilities still needs the reduction.
inline int mtp_unused_prob_mode(const char* flag, const MtpConfidenceUse& use) {
    if (!flag || (std::strcmp(flag, "0") && std::strcmp(flag, "1"))) return -1;
    if (!use.serial_native_greedy || use.policy || use.diagnostic || use.lookup_chain || use.other_drafter ||
        use.min_probability != 0.0 || use.product_cut != 0.0 || use.cumulative_mass != 0.0) return -1;
    return *flag - '0';
}

}  // namespace strata::spec
