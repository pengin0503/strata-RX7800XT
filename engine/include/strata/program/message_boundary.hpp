// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::program {

template <typename T>
inline int64_t last_turn_boundary(const std::vector<T>& ids, int64_t resume, int64_t turn, int64_t tail_role) {
    if (turn < 0 || resume < -1) return -1;
    int64_t found = -1;
    for (int64_t i = int64_t(ids.size()) - 1; i > resume; --i)
        if (int64_t(ids[std::size_t(i)]) == turn) { found = i; break; }
    if (found > 0 && tail_role >= 0)
        for (int64_t i = found - 1; i > resume; --i)
            if (int64_t(ids[std::size_t(i)]) == turn) {
                if (i + 1 < int64_t(ids.size()) && int64_t(ids[std::size_t(i + 1)]) == tail_role) found = i;
                break;
            }
    return found;
}

template <typename T>
inline int64_t root_turn_boundary(const std::vector<T>& ids, int64_t last, int64_t turn, int64_t minimum) {
    if (turn < 0 || minimum <= 0 || last <= 1) return -1;
    const int64_t limit = last < int64_t(ids.size()) ? last : int64_t(ids.size());
    for (int64_t i = 1; i < limit; ++i)
        if (int64_t(ids[std::size_t(i)]) == turn) return i >= minimum ? i : -1;
    return -1;
}

/// X21 (upstream #9729 / #7919 / #11531): start index of the first non-system turn after a run of
/// leading consecutive system sections (tools and system instructions), strictly before `limit`
/// (the final turn boundary).  Unlike a bare leading-role match, this never crosses a user or other
/// non-system turn.  Returns -1 when the system role is unknown, the prompt does not open with a
/// system turn, or a system section has no known closing turn boundary below `limit`.
template <typename T>
inline int64_t consecutive_system_root_boundary(const std::vector<T>& ids, int64_t limit,
                                                int64_t turn_token, int64_t system_role) {
    if (turn_token < 0 || system_role < 0 || limit <= 1 || limit > int64_t(ids.size())) return -1;
    int64_t at = 0;
    while (at < limit) {
        if (int64_t(ids[std::size_t(at)]) != turn_token) return -1;
        if (at + 1 >= limit || int64_t(ids[std::size_t(at + 1)]) != system_role) return at > 0 ? at : -1;
        int64_t next = -1;
        for (int64_t i = at + 2; i < limit; ++i)
            if (int64_t(ids[std::size_t(i)]) == turn_token) { next = i; break; }
        if (next < 0) return -1;   // boundary unknown: keep the current root search
        at = next;
    }
    return -1;
}

/// X21: apply a candidate root boundary only when it still meets `minimum` and improves on `legacy`.
/// With all experts resident (or exact checkpoint comparison) `chunk <= 0` keeps the exact position;
/// otherwise the candidate is floored to a `chunk` boundary before the threshold and monotonicity checks.
inline int64_t root_candidate_effective(int64_t candidate, int64_t legacy, int64_t minimum, int64_t chunk) {
    if (candidate <= 0 || minimum <= 0) return legacy;
    const int64_t c = chunk > 1 ? (candidate / chunk) * chunk : candidate;
    return (c >= minimum && c > legacy) ? c : legacy;
}

inline int64_t message_checkpoint_boundary(const std::vector<int64_t>& ids, int64_t resume,
        int64_t turn_at, int64_t turn_token, int64_t min_prefix = 8192, int64_t max_tail = 1024) {
    if (resume < 0 || turn_token < 0 || turn_at <= resume || turn_at >= int64_t(ids.size()) ||
        ids[std::size_t(turn_at)] != turn_token || min_prefix < 0 || max_tail <= 0) return -1;
    for (int64_t i = turn_at - 1; i > resume; --i) {
        if (turn_at - i > max_tail) return -1;
        if (ids[std::size_t(i)] == turn_token) return i >= min_prefix ? i : -1;
    }
    return -1;
}

/// Exact token index right after the final image's pad run, or -1 if absent/invalid.
/// Enables cross-request reuse of all prompt images when a follow-up question changes text after the images.
template <class ImageKey, class Token>
inline int64_t media_end_boundary(const std::vector<ImageKey>& imgs, const std::vector<Token>& ids,
                                  int64_t image_pad, int64_t video_pad = -1) {
    if (imgs.empty()) return -1;
    int64_t end = imgs.back().start;
    if (end < 0 || end >= int64_t(ids.size())) return -1;
    const int64_t start = end;
    while (end < int64_t(ids.size()) &&
           (int64_t(ids[std::size_t(end)]) == image_pad ||
            (video_pad >= 0 && int64_t(ids[std::size_t(end)]) == video_pad))) {
        ++end;
    }
    return end > start ? end : -1;
}

/// Token index immediately before the final image block (`imgs.back().start`) when at least two images are present.
/// Cutting right before the final image excludes it from the checkpoint's image keys without splitting any image's
/// rows, so replacing the final image in a later request safely reuses the entire visual prefix before it.
template <class ImageKey>
inline int64_t media_prefix_boundary(const std::vector<ImageKey>& imgs, int64_t floor, int64_t below) {
    if (imgs.size() < 2) return -1;
    const int64_t at = imgs.back().start;
    return at > floor && at < below ? at : -1;
}

} // namespace strata::program
