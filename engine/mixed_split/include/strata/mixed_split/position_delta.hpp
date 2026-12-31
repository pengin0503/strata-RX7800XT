#pragma once

// Exact MRoPE table update range for independent GPU copies. The caller
// retains the previously *committed* table, not merely last attempted bytes.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace strata::mixed_split {
struct PositionDelta {
    size_t first = 0, count = 0; // in int32 elements, always full MRoPE rows
};
inline PositionDelta position_delta(const std::vector<int32_t>& old_table,
                                    const std::vector<int32_t>& next_table) noexcept {
    const size_t n=next_table.size();
    if (old_table.size()!=n || n%3!=0) return {0,n};
    constexpr size_t block=3*1024;
    const auto* a=old_table.data(); const auto* b=next_table.data();
    size_t first=0,end=n;
    while(first<end) {
        const size_t k=std::min(block,end-first);
        if (std::memcmp(a+first,b+first,k*sizeof(int32_t))) break;
        first+=k;
    }
    if(first==end)return {};
    while(first<end && std::memcmp(a+first,b+first,3*sizeof(int32_t))==0)first+=3;
    while(end>first) {
        const size_t k=std::min(block,end-first);
        if (std::memcmp(a+end-k,b+end-k,k*sizeof(int32_t))) break;
        end-=k;
    }
    while(end>first && std::memcmp(a+end-3,b+end-3,3*sizeof(int32_t))==0)end-=3;
    return {first,end-first};
}
// Restore identity positions and only write changed rows. The enclosing
// interval may include unchanged rows between the first and last difference.
inline PositionDelta identity_position_delta(std::vector<int32_t>& table) noexcept {
    size_t first=table.size(),end=0;
    for(size_t i=0;i+2<table.size();i+=3) {
        const int32_t pos=static_cast<int32_t>(i/3);
        if(table[i]==pos && table[i+1]==pos && table[i+2]==pos)continue;
        first=std::min(first,i);end=i+3;
        table[i]=table[i+1]=table[i+2]=pos;
    }
    return end?PositionDelta{first,end-first}:PositionDelta{};
}
enum class PositionUploadResult { committed, repaired_identity, unrecoverable };
// Upload may fail after touching arbitrary device bytes. Never use the old
// or partially updated device contents as the next delta baseline until a
// successful FULL identity upload proves every destination byte again.
template<class Upload>
PositionUploadResult upload_position_or_identity(std::vector<int32_t>& table, PositionDelta change, Upload&& upload) {
    if (upload(change)) return PositionUploadResult::committed;
    (void)identity_position_delta(table);
    return upload({0,table.size()}) ? PositionUploadResult::repaired_identity : PositionUploadResult::unrecoverable;
}
} // namespace strata::mixed_split
