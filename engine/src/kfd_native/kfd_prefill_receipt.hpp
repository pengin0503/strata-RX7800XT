#pragma once
#include <algorithm>
#include <cstdint>
#include <span>
#include <vector>

namespace strata::kfd {
// Observe only projections for which the alternative plan actually differs.
// Full and KV-only IBs can share an address, but not their executed extent.
// Skipped packet ranges must be excluded; a partial overlap has no safe receipt.
class PrefillSelectionReceipt {
public:
    struct Range { uint32_t begin, end; bool operator==(const Range&) const = default; };
    struct Count { uint64_t selected{}, eligible{}; };
    void record(uint64_t va,uint32_t begin,uint32_t end,bool selected) {
        if (begin>=end) { valid_=false; return; }
        projections_.push_back({va,{begin,end},selected});
        cached_.clear();
    }
    // Call only after the submitted step's fence and dependent relay wait retire.
    void complete(uint64_t va,uint32_t length,std::span<const Range> omitted) {
        if (!valid_) return;
        const auto old=std::find_if(cached_.begin(),cached_.end(),[&](const auto& row) {
            return row.va==va && row.length==length && std::ranges::equal(row.omitted,omitted);
        });
        if (old!=cached_.end()) { add(old->count); return; }
        Count n{};
        for (auto const& p:projections_) {
            if (p.va!=va || p.range.begin>=length) continue;
            if (p.range.end>length) { valid_=false; return; }
            bool excluded=false;
            for (auto const& gap:omitted) {
                if (p.range.end<=gap.begin || p.range.begin>=gap.end) continue;
                if (gap.begin<=p.range.begin && gap.end>=p.range.end) { excluded=true; break; }
                valid_=false; return;
            }
            if (!excluded) { ++n.eligible; n.selected+=p.selected; }
        }
        cached_.push_back({va,length,{omitted.begin(),omitted.end()},n});
        add(n);
    }
    [[nodiscard]] bool valid() const { return valid_; }
    [[nodiscard]] Count count() const { return total_; }
private:
    struct Projection { uint64_t va; Range range; bool selected; };
    struct Replay { uint64_t va; uint32_t length; std::vector<Range> omitted; Count count; };
    void add(Count n) { total_.selected+=n.selected; total_.eligible+=n.eligible; }
    std::vector<Projection> projections_;
    std::vector<Replay> cached_;
    Count total_{};
    bool valid_{true};
};
}
