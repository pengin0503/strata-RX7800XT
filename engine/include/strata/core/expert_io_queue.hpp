#pragma once
#include <cmath>
#include <cstdint>
#include <limits>
#include <new>
#include <stdexcept>
#include <utility>

namespace strata::core {
// Scheduled read-ahead is advisory. A failed metadata allocation must leave
// no dedup ghost that prevents a later valid request from being queued.
template<class Set,class Queue,class Key,class Job>
bool append_unique_io_job(Set& keys,Queue& jobs,Key key,Job&& job) {
    try {
        auto added=keys.insert(key);
        if(!added.second)return false;
        try {jobs.push_back(std::forward<Job>(job));}
        catch(...) {keys.erase(added.first);throw;}
        return true;
    }catch(const std::bad_alloc&){return false;}
     catch(const std::length_error&){return false;}
}

inline uint64_t bounded_io_budget(double measured, uint64_t floor) noexcept {
    if(std::isnan(measured) || measured<=static_cast<double>(floor)) return floor;
    if(measured>=static_cast<double>((std::numeric_limits<uint64_t>::max)()))
        return (std::numeric_limits<uint64_t>::max)();
    return static_cast<uint64_t>(measured);
}

inline float scheduling_confidence(float c) noexcept {
    // NaN cannot be compared as a strict weak ordering; an unknown routing
    // score is not evidence for optional speculative I/O. Demand is untouched.
    return std::isfinite(c)?c:-(std::numeric_limits<float>::infinity)();
}
} // namespace strata::core
