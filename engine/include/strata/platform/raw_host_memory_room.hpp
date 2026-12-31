#pragma once

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>

namespace strata::platform {

// Conservative room for a new *resident* host allocation: no reclaimable
// cgroup file-cache credit and no swap. This is a point-in-time estimate,
// not a reservation, and only visible cgroup ancestors can be considered.
struct RawHostMemoryPaths {
    std::filesystem::path meminfo = "/proc/meminfo";
    std::filesystem::path self_cgroup = "/proc/self/cgroup";
    std::filesystem::path cgroup_root = "/sys/fs/cgroup";
};

namespace raw_host_memory_detail {
inline bool number(const std::string& s,uint64_t& v) {
    if(s.empty()) return false;
    const auto r=std::from_chars(s.data(),s.data()+s.size(),v);
    return r.ec==std::errc{} && r.ptr==s.data()+s.size();
}
struct Counter {
    enum class Kind { absent, invalid, unlimited, number };
    Kind kind = Kind::absent;
    uint64_t n=0;
};
inline Counter read_counter(const std::filesystem::path& p) {
    std::ifstream f(p);
    if(!f) {
        std::error_code ec;
        const bool exists=std::filesystem::exists(p,ec);
        return {exists || ec ? Counter::Kind::invalid : Counter::Kind::absent,0};
    }
    std::string token,extra;
    if(!(f>>token) || (f>>extra) || f.bad()) return {Counter::Kind::invalid,0};
    if(token=="max") return {Counter::Kind::unlimited,0};
    uint64_t n;
    if(!number(token,n)) return {Counter::Kind::invalid,0};
    return {Counter::Kind::number,n};
}
inline bool contains_memory(std::string_view ctrls) {
    while(!ctrls.empty()) {
        const size_t comma=ctrls.find(',');
        if(ctrls.substr(0,comma)=="memory") return true;
        if(comma==std::string_view::npos) break;
        ctrls.remove_prefix(comma+1);
    }
    return false;
}
inline bool scan_ancestors(const std::filesystem::path& root,const std::string& group,bool v1,uint64_t& room) {
    using K=Counter::Kind;
    const std::filesystem::path full(group);
    if(!full.is_absolute()) return false;
    auto relative=full.relative_path();
    for(const auto& part:relative)
        if(part==".." || part==".") return false;
    for(;;) {
        const auto dir=root/relative;
        const Counter hard=read_counter(dir/(v1?"memory.limit_in_bytes":"memory.max"));
        const Counter high=v1?Counter{}:read_counter(dir/"memory.high");
        if(hard.kind==K::invalid || high.kind==K::invalid) return false;
        if(hard.kind==K::number || high.kind==K::number) {
            const Counter used=read_counter(dir/(v1?"memory.usage_in_bytes":"memory.current"));
            if(used.kind!=K::number) return false;
            if(hard.kind==K::number) room=std::min(room,used.n<hard.n?hard.n-used.n:0);
            if(high.kind==K::number) room=std::min(room,used.n<high.n?high.n-used.n:0);
        }
        if(relative.empty()) return true;
        relative=relative.parent_path();
    }
}
} // namespace raw_host_memory_detail

inline std::optional<uint64_t> raw_host_memory_room(const RawHostMemoryPaths& p={}) {
    using namespace raw_host_memory_detail;
    std::ifstream mem(p.meminfo);
    std::optional<uint64_t> available;
    std::string line;
    while(std::getline(mem,line)) {
        std::istringstream fields(line);
        std::string key,kb,unit,extra;
        if(!(fields>>key) || key!="MemAvailable:") continue;
        uint64_t n;
        if(available || !(fields>>kb>>unit) || unit!="kB" || (fields>>extra) ||
           !number(kb,n) || n>UINT64_MAX/1024) return {};
        available=n*1024;
    }
    if(!available || mem.bad()) return {};
    std::ifstream group(p.self_cgroup);
    if(!group) return {};
    uint64_t room=*available;
    bool v2_seen=false,v1_seen=false;
    while(std::getline(group,line)) {
        const size_t a=line.find(':');
        const size_t b=a==std::string::npos?std::string::npos:line.find(':',a+1);
        if(b==std::string::npos) return {};
        const auto ctrls=std::string_view(line).substr(a+1,b-a-1);
        if(a==1 && line[0]=='0' && ctrls.empty()) {
            if(v2_seen || !scan_ancestors(p.cgroup_root,line.substr(b+1),false,room)) return {};
            v2_seen=true;
        } else if(contains_memory(ctrls)) {
            if(v1_seen || !scan_ancestors(p.cgroup_root/"memory",line.substr(b+1),true,room)) return {};
            v1_seen=true;
        }
    }
    if(group.bad()) return {};
    return room;
}

} // namespace strata::platform
