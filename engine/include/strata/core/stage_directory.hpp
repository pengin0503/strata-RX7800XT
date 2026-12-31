#pragma once
#include <algorithm>
#include <cstddef>
#include <limits>
#include <new>
#include <utility>
#include <vector>
#include <cstdint>

namespace strata::core {

inline size_t stage_directory_capacity(size_t current,size_t required) noexcept {
    if(current>=required) return current;
    const size_t doubled=current>(std::numeric_limits<size_t>::max)()/2 ?
        (std::numeric_limits<size_t>::max)() : current*2;
    return (std::max)({size_t(64),required,doubled});
}

// The request sequence and layer epoch advance together under stage_mu_.
// Track recency once per claim instead of scanning every slot on every
// miss. The first non-busy entry is the oldest eligible candidate; if
// neither age threshold has elapsed no younger entry can be eligible.
class StageAgeOrder {
    static constexpr size_t none=(std::numeric_limits<size_t>::max)();
    struct Link { size_t prev=none,next=none; };
    std::vector<Link> links_;
    size_t oldest_=none,newest_=none;
    uint64_t last_seq_=0,last_epoch_=0;
    bool monotone_=true;
public:
    void reserve(size_t n) { links_.reserve(n); }
    void clear() { std::vector<Link>().swap(links_); oldest_=newest_=none; last_seq_=last_epoch_=0; monotone_=true; }
    void append() noexcept { // caller reserves before publishing a stage slot
        size_t i=links_.size();
        links_.push_back({newest_,none});
        if(newest_!=none)links_[newest_].next=i;else oldest_=i;
        newest_=i;
    }
    void touch(size_t i,uint64_t seq,uint64_t epoch) noexcept {
        if(seq<last_seq_ || epoch<last_epoch_)monotone_=false;
        last_seq_=seq;last_epoch_=epoch;
        if(i==newest_)return;
        auto l=links_[i];
        if(l.prev!=none)links_[l.prev].next=l.next;else oldest_=l.next;
        if(l.next!=none)links_[l.next].prev=l.prev;
        links_[i]={newest_,none};
        links_[newest_].next=i;newest_=i;
    }
    size_t victim(const char* busy,const uint64_t* epochs,const uint64_t* used,
                  uint64_t epoch,uint64_t seq,uint64_t age_epoch,uint64_t age_seq) const noexcept {
        const size_t n=links_.size();
        auto aged=[&](size_t i) {
            return (epoch>=epochs[i] && epoch-epochs[i]>=age_epoch) ||
                   (seq>=used[i] && seq-used[i]>=age_seq);
        };
        if(monotone_ && epoch>=last_epoch_ && seq>=last_seq_) {
            for(size_t i=oldest_;i!=none;i=links_[i].next) {
                if(!aged(i))return n;
                if(!busy[i])return i;
            }
            return n;
        }
        // Integer rollover or a nonmonotonic epoch: preserve the original
        // numeric minimum rule rather than making a lifetime assumption.
        uint64_t oldest=(std::numeric_limits<uint64_t>::max)();
        size_t result=n;
        for(size_t i=0;i<n;++i)
            if(!busy[i] && used[i]<oldest && aged(i)) { oldest=used[i];result=i; }
        return result;
    }
};

// Replace a victim's directory key without allocating another hash node.
// The caller holds the stage lock and has proved any DMA complete. Failed
// insertions retain the original identity; no buffer has been republished.
template<class Map,class Key>
bool rekey_stage_directory(Map& map,Key old_key,Key new_key,size_t slot) {
    if(map.find(new_key)!=map.end()) return false;
    auto old=map.find(old_key);
    if(old==map.end()) {
        try { return map.emplace(new_key,slot).second; }
        catch(const std::bad_alloc&) { return false; }
    }
    if(old->second!=slot) return false;
    auto node=map.extract(old);
    node.key()=new_key;
    auto r=map.insert(std::move(node));
    if(r.inserted) return true;
    r.node.key()=old_key;
    (void)map.insert(std::move(r.node));
    return false;
}

} // namespace strata::core
