#pragma once
#include <algorithm>
#include <cstddef>
#include <limits>
#include <new>
#include <utility>

namespace strata::core {

inline size_t stage_directory_capacity(size_t current,size_t required) noexcept {
    if(current>=required) return current;
    const size_t doubled=current>(std::numeric_limits<size_t>::max)()/2 ?
        (std::numeric_limits<size_t>::max)() : current*2;
    return (std::max)({size_t(64),required,doubled});
}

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
