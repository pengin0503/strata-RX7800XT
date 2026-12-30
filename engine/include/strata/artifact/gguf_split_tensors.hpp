// SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
#pragma once

#include <cstdint>

namespace strata::artifact {

/// M1 (upstream #12271): `split.tensors.count` is authoritative on the first shard only.  A later shard may omit
/// the key or carry an older (smaller) total from before a shard swap; a newer (larger) total belongs to a
/// different model and is refused.  When the first shard declares no total, later shards must agree (no total
/// or 0).  Type checks, `split.count`, `split.no`, unique ordinals, architecture, duplicate tensor names and
/// payload bounds remain separate checks and are never relaxed here.
inline bool split_tensors_count_ok(uint64_t first_total, bool first_declared,
                                   bool later_declared, uint64_t later_total) {
    if (!first_declared || first_total == 0) return !later_declared || later_total == 0;
    return !later_declared || later_total <= first_total;
}

/// Full-set tensor count check for NativeDense: only when every shard of the split has been read once with
/// unique ordinals does the sum of directory sizes have to equal the first shard's `split.tensors.count`.
/// Partial / narrowed reads do not apply a full-set comparison.
inline bool split_full_set_tensors_ok(uint64_t declared, bool declared_present,
                                      uint64_t actual, bool complete) {
    if (!complete || !declared_present || declared == 0) return true;
    return actual == declared;
}

} // namespace strata::artifact
