// include/strata/prefill/lm_walk_rule.hpp - which experts the layer-major prompt walk (src/prefill/prefill.cpp lm_run) counts and streams.
//
// #5104, #5354, #5966, #6018, #6134: a pruned pack (GSQ-RCO Coder IQ1_M: 48 layers, 256 experts) on an engine whose kernels are compiled for 512 experts
// (the default geometry, flash_next).  The walk used the compiled count NE for its tables, its prefetch loop and the stride of the resident-slot table
// (host_res is n_layers x the MODEL's n_expert), so it asked the stager for experts 256..511 that the pack does not have ("the expert source could not
// copy experts 256.. of layer 0", abort; 0xC0000409 on Windows) and read another layer's slots for every layer from 1 on.  It is reached from two chunks on a
// small expert cache (the small-card rule) and on every layer-major read.  The count is the model's, never above the compiled one.
// Pure: no GPU, no environment read.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace strata::prefill {

/// the experts per layer the walk loops over: the model's, capped at the compiled shape's (the tables are sized for that many at most)
inline int32_t lm_expert_count(int64_t model_n_expert, int64_t compiled_n_expert) {
    const int64_t n = (std::max<int64_t>)(0, (std::min)(model_n_expert, compiled_n_expert));
    return (int32_t) (std::min<int64_t>)(n, std::numeric_limits<int32_t>::max());
}

/// the experts of `layer` the prefetch streams, in id order: every id of the model's range that has no resident slot (`host_res`: n_layers x `n_expert` slots, -1
/// none, nullptr no table) and that the source does not hold pinned.  `pinned(layer, e)` is the source's answer.
template <class Pinned, class Visit>
void visit_lm_streamed_experts(int64_t layer, int32_t n_expert, const int32_t* host_res, Pinned&& pinned, Visit&& visit) {
    if (layer < 0 || n_expert <= 0) return;
    if (host_res != nullptr && uint64_t(layer) > std::numeric_limits<size_t>::max() / size_t(n_expert)) return;
    const auto* resident = host_res != nullptr ? host_res + size_t(layer) * size_t(n_expert) : nullptr;
    for (int32_t e = 0; e < n_expert; ++e)
        if ((!resident || resident[e] < 0) && !pinned(layer, e)) visit(e);
}

template <class Pinned>
std::vector<int32_t> lm_streamed_experts(int64_t layer, int32_t n_expert, const int32_t* host_res, Pinned&& pinned) {
    std::vector<int32_t> out;
    visit_lm_streamed_experts(layer, n_expert, host_res, pinned, [&](int32_t e) { out.push_back(e); });
    return out;
}

// The router slab is in super-chunk row order, not expert-group
// order. Replay a host observer's per-sub-chunk contract after readback,
// using the actual T of each sub-chunk (RAM policy normalizes by T).
// Validate the whole partition before notifying anyone. Narrow IDs have
// already been range-checked by the caller; expand just the live span.
template<class Subs, class Visit>
bool observe_lm_routes(const int32_t* ids, int64_t rows, int64_t k, bool byte_ids,
                       const Subs& subs, std::vector<int32_t>& scratch, Visit&& visit) {
    if (!ids || rows <= 0 || k <= 0 || rows > INT64_MAX / k ||
        uint64_t(rows * k) > std::numeric_limits<size_t>::max() / sizeof(int32_t)) return false;
    int64_t covered = 0;
    for (const auto& sub : subs) {
        if (sub.t0 != covered || sub.T <= 0 || sub.T > rows - covered) return false;
        covered += sub.T;
    }
    if (covered != rows) return false;
    const auto* ids8 = reinterpret_cast<const uint8_t*>(ids);
    for (const auto& sub : subs) {
        const size_t begin = size_t(sub.t0 * k), count = size_t(sub.T * k);
        const int32_t* result = ids + (byte_ids ? 0 : begin);
        if (byte_ids) {
            if (scratch.size() < count) scratch.resize(count);
            std::copy_n(ids8 + begin, count, scratch.data());
            result = scratch.data();
        }
        visit(result, int64_t(count));
    }
    return true;
}

}  // namespace strata::prefill
