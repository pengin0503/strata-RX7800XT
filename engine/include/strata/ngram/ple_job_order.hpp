#pragma once
#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

namespace strata::ngram {
struct PleJobOrderEntry { uint64_t offset; uint32_t index; };

// The page planner has already deduplicated offsets. For large batches,
// sort compact keys rather than repeatedly moving jobs and their use lists.
// Scratch belongs to the reader and is reused only under its existing lock.
template<class Job, class Emit>
void emit_sorted_ple_jobs(std::vector<Job>& jobs, std::vector<PleJobOrderEntry>& scratch,
                          bool indexed, Emit&& emit) {
    // Bound additional retained scratch to 4096 entries; larger tickets
    // use the existing sorter rather than retaining an unbounded index.
    if (!indexed || jobs.size() < 256 || jobs.size() > 4096) {
        std::sort(jobs.begin(), jobs.end(), [](const Job& a, const Job& b) { return a.offset < b.offset; });
        for (auto& j : jobs) emit(std::move(j));
        return;
    }
    scratch.clear();
    if (scratch.capacity() < jobs.size()) scratch.reserve(4096);
    for (size_t i = 0; i < jobs.size(); ++i)
        scratch.push_back({jobs[i].offset, static_cast<uint32_t>(i)});
    std::sort(scratch.begin(), scratch.end(), [](const PleJobOrderEntry& a, const PleJobOrderEntry& b) {
        return a.offset < b.offset;
    });
    for (const auto& e : scratch) emit(std::move(jobs[e.index]));
}
}  // namespace strata::ngram
