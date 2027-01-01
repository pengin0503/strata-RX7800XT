// SPDX-License-Identifier: LGPL-3.0-or-later
// Host slot metadata only; no KV payload or GPU throughput is measured.
#include "strata/core/spec_kv_cow_rollback.hpp"
#include <chrono>
#include <cstdio>
using namespace strata::core;
int main() {
    constexpr uint32_t prefix = 262144, rounds = 2048;
    SpecKvCowConfig cfg{};
    cfg.total_slots = cfg.max_sequence_slots = prefix + rounds;
    SpecKvCowRollbackManager mgr(cfg);
    if (mgr.allocate_committed_slots(prefix) != SpecKvStatus::Ok) return 1;
    unsigned moves = 0;
    uint64_t copied = 0;
    const auto start = std::chrono::steady_clock::now();
    for (uint32_t i = 0; i < rounds; ++i) {
        const size_t cap = mgr.committed_slots().capacity();
        if (mgr.begin_speculative_tree() != SpecKvStatus::Ok ||
            mgr.attach_draft_node(kSpecKvRootNodeId, 37) != SpecKvStatus::Ok ||
            mgr.commit_accepted_bitmask_detailed(1).status != SpecKvStatus::Ok) return 2;
        if (cap != mgr.committed_slots().capacity()) {
            ++moves;
            copied += static_cast<uint64_t>(prefix+i) * sizeof(uint32_t);
        }
    }
    const double ms = std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
    uint64_t sum = 0;
    for (const auto slot : mgr.committed_slots()) sum += slot;
    const uint64_t n = prefix + rounds;
    if (sum != n*(n-1)/2 || !mgr.verify_invariants()) return 3;
    std::printf("host_dir_reallocs=%u copied_dir_bytes=%llu wall_ms=%.3f sum=%llu\n", moves,
                static_cast<unsigned long long>(copied), ms, static_cast<unsigned long long>(sum));
}
