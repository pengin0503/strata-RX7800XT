#include "strata/core/conversation_memory.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#if !defined(_WIN32)
#include <cerrno>
#include <fcntl.h>
#include <unistd.h>
#else
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace strata::core {

namespace fs = std::filesystem;

namespace {

inline uint64_t sat_sub(uint64_t a, uint64_t b) { return a > b ? a - b : 0; }

inline uint64_t sat_add(uint64_t a, uint64_t b) {
    return b > std::numeric_limits<uint64_t>::max() - a ? std::numeric_limits<uint64_t>::max() : a + b;
}

inline bool is_ws(char ch) {
    return ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n' || ch == '\v' || ch == '\f';
}

inline bool next_token(std::string_view& sv, std::string_view& tok) {
    size_t i = 0;
    while (i < sv.size() && is_ws(sv[i])) ++i;
    if (i >= sv.size()) {
        sv = {};
        return false;
    }
    size_t j = i;
    while (j < sv.size() && !is_ws(sv[j])) ++j;
    tok = sv.substr(i, j - i);
    sv.remove_prefix(j);
    return true;
}

inline bool next_line(std::string_view& rem, std::string_view& line) {
    if (rem.empty()) return false;
    const size_t nl = rem.find('\n');
    if (nl == std::string_view::npos) {
        line = rem;
        rem = {};
    } else {
        line = rem.substr(0, nl);
        rem.remove_prefix(nl + 1);
    }
    return true;
}

inline bool parse_u64(std::string_view sv, uint64_t& out) {
    if (sv.empty()) return false;
    uint64_t n = 0;
    const auto parsed = std::from_chars(sv.data(), sv.data() + sv.size(), n);
    if (parsed.ec != std::errc{} || parsed.ptr != sv.data() + sv.size()) return false;
    out = n;
    return true;
}

inline bool parse_kb_line(std::string_view line, std::string_view wanted, std::optional<uint64_t>& slot) {
    std::string_view key, value, unit, extra;
    if (!next_token(line, key) || key != wanted) return true;
    if (slot || !next_token(line, value) || !next_token(line, unit) || unit != "kB" || next_token(line, extra))
        return false;
    uint64_t kb = 0;
    if (!parse_u64(value, kb) || kb > std::numeric_limits<uint64_t>::max() / 1024) return false;
    slot = kb * 1024;
    return true;
}

ArenaCgroupRoom finalize_arena_room(uint64_t limit, uint64_t usage, uint64_t raw_credit) {
    ArenaCgroupRoom r;
    r.applies = true;
    uint64_t credit = std::min(raw_credit, usage);
    credit = sat_sub(credit, std::min(credit / 2, limit / 64));
    r.credit = credit;
    r.room = sat_sub(limit, sat_sub(usage, credit));
    return r;
}

std::atomic<uint64_t> g_locked_own_file_bytes{0};
std::atomic<uint64_t> g_unlocked_ple_bytes{0};
std::atomic<bool> g_unlocked_ple_lock_refused{false};
std::atomic<uint64_t> g_memory_limit_bytes{0};

#if !defined(_WIN32)
struct FdGuard {
    int fd = -1;
    ~FdGuard() {
        if (fd >= 0) ::close(fd);
    }
};

int open_readonly_eintr(const char* path) {
    for (;;) {
        const int fd = ::open(path, O_RDONLY | O_CLOEXEC);
        if (fd >= 0 || errno != EINTR) return fd;
    }
}
#endif

bool read_proc_file(const fs::path& path, std::string& out) {
    constexpr size_t kMaxProcBytes = 16u << 20;
#if !defined(_WIN32)
    FdGuard fg{open_readonly_eintr(path.c_str())};
    if (fg.fd < 0) return false;
    out.clear();
    if (out.capacity() < 4096) out.reserve(4096);
    char buf[4096];
    for (;;) {
        const ssize_t n = ::read(fg.fd, buf, sizeof buf);
        if (n < 0) {
            if (errno == EINTR) continue;
            out.clear();
            return false;
        }
        if (n == 0) break;
        if (static_cast<size_t>(n) > kMaxProcBytes - out.size()) {
            out.clear();
            return false;
        }
        out.append(buf, static_cast<size_t>(n));
    }
    return true;
#else
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    out.clear();
    if (out.capacity() < 4096) out.reserve(4096);
    char buf[4096];
    while (in.read(buf, sizeof buf) || in.gcount() > 0) {
        const size_t n = static_cast<size_t>(in.gcount());
        if (n > kMaxProcBytes - out.size()) {
            out.clear();
            return false;
        }
        out.append(buf, n);
    }
    return !in.bad();
#endif
}

// "<key> <n> kB", exactly once, nothing else on the line; the value in bytes.  Anything else is unknown.
std::optional<uint64_t> meminfo_kb_bytes(std::istream& meminfo, std::string_view wanted) {
    std::optional<uint64_t> result;
    std::string line;
    line.reserve(128);
    while (std::getline(meminfo, line)) {
        if (!parse_kb_line(line, wanted, result)) return {};
    }
    if (meminfo.bad() || (meminfo.fail() && !meminfo.eof())) return {};
    return result;
}

// Single-pass extraction of MemAvailable and MemTotal from /proc/meminfo (zero per-line heap allocs).
bool read_meminfo_avail_total(const std::string& path, std::optional<uint64_t>& available,
                              std::optional<uint64_t>& total, std::string& text) {
    if (!read_proc_file(path, text)) {
        available.reset();
        total.reset();
        return false;
    }
    bool avail_bad = false;
    bool total_bad = false;
    std::string_view rem(text), line;
    while (next_line(rem, line)) {
        if (!avail_bad && !parse_kb_line(line, "MemAvailable:", available)) {
            avail_bad = true;
            available.reset();
        }
        if (!total_bad && !parse_kb_line(line, "MemTotal:", total)) {
            total_bad = true;
            total.reset();
        }
    }
    return available.has_value();
}

// One cgroup control file: absent (no such file), a number, "max", or unusable (unreadable, empty, not a number).
struct Value {
    enum Kind { absent, bad, max, number } kind = absent;
    uint64_t n = 0;
};

Value read_value(const fs::path& path) {
    char buf[64];
    size_t len = 0;
#if !defined(_WIN32)
    FdGuard fg{open_readonly_eintr(path.c_str())};
    if (fg.fd < 0) {
        if (errno == ENOENT || errno == ENOTDIR) return {};
        return {Value::bad, 0};
    }
    while (len < sizeof buf) {
        const ssize_t n = ::read(fg.fd, buf + len, sizeof buf - len);
        if (n < 0) {
            if (errno == EINTR) continue;
            return {Value::bad, 0};
        }
        if (n == 0) break;
        len += static_cast<size_t>(n);
    }
    if (len == sizeof buf) return {Value::bad, 0};
#else
    std::error_code ec;
    const bool there = fs::exists(path, ec);
    if (ec) return {Value::bad, 0};
    if (!there) return {};
    std::ifstream file(path);
    if (!file) return {Value::bad, 0};
    file.read(buf, sizeof buf);
    if (file.bad()) return {Value::bad, 0};
    len = static_cast<size_t>(file.gcount());
    if (len == sizeof buf) return {Value::bad, 0};
#endif
    while (len > 0 && is_ws(buf[len - 1])) --len;
    if (len == 0) return {Value::bad, 0};
    const std::string_view sv(buf, len);
    if (sv == "max") return {Value::max, 0};
    Value v{Value::number, 0};
    if (!parse_u64(sv, v.n)) return {Value::bad, 0};
    return v;
}

// The reclaimable file cache of one group, from its memory.stat, in the two forms the guard uses
// (cache_credit_from_stat in the header has the rules).  A memory.stat that is missing gives no credit - not an
// unknown sample.
CacheCredit reclaimable_cache(const fs::path& dir, uint64_t current, bool v1, std::string& text) {
    if (!read_proc_file(dir / "memory.stat", text)) return {};
    return cache_credit_from_stat(text, current, v1);
}

// What the cgroup files say: every finite limit with the usage charged against it (and the cache credits of that
// group), and the usage and credit of the topmost visible group (the root of this namespace - what a container's own
// limit is measured over).
struct CgroupScan {
    struct Limit { uint64_t limit, current; CacheCredit credit; };
    std::vector<Limit> limits;
    std::optional<uint64_t> root_current;
    uint64_t root_credit = 0;
    bool any_files = false;
};

// `dirs` runs from the top visible group down to the process's own.  False when a file that is there cannot be used.
bool scan_levels(const std::vector<fs::path>& dirs, const char* const* limit_names, size_t n_limits,
                 const char* current_name, bool v1, bool root_credit_needed, CgroupScan& out, std::string& scratch) {
    constexpr size_t kMaxLimitNames = 2;
    if (n_limits > kMaxLimitNames) return false;
    if (!dirs.empty() && n_limits > 0) out.limits.reserve(out.limits.size() + dirs.size() * n_limits);
    for (size_t i = 0; i < dirs.size(); ++i) {
        const Value current = read_value(dirs[i] / current_name);
        std::array<Value, kMaxLimitNames> limits{};
        bool unusable = current.kind == Value::bad || current.kind == Value::max;
        bool finite_limit = false;
        for (size_t k = 0; k < n_limits; ++k) {
            limits[k] = read_value(dirs[i] / limit_names[k]);
            unusable = unusable || limits[k].kind == Value::bad;
            finite_limit = finite_limit || limits[k].kind == Value::number;
        }
        if (unusable) return false;
        if (current.kind == Value::absent) {
            if (finite_limit) return false;   // a limit with no usage beside it: the room cannot be told
            continue;                          // no memory controller at this level (e.g. the host's root group)
        }
        out.any_files = true;
        const bool has_budget=std::any_of(limits.begin(),limits.begin()+n_limits,[&](const Value& v){
            return v.kind==Value::number && (!v1 || v.n<(1ull<<62));
        });
        const CacheCredit credit=(has_budget || (root_credit_needed && i == 0 && !out.root_current))
            ?reclaimable_cache(dirs[i],current.n,v1,scratch):CacheCredit{};
        if (i == 0 && !out.root_current) { out.root_current = current.n; out.root_credit = credit.inactive; }
        for (size_t k = 0; k < n_limits; ++k) {
            const Value& v = limits[k];
            if (v.kind != Value::number) continue;
            if (v1 && v.n >= (1ull << 62)) continue;   // v1's "unlimited" is a number near 2^63
            out.limits.push_back({v.n, current.n, credit});
        }
    }
    return true;
}

// "/a/b/c" -> root, root/a, root/a/b, root/a/b/c, cut at the first one that is not a directory here: a container
// without its own cgroup namespace sees its group's host path in /proc/self/cgroup, but only its own subtree under
// the mount, so the deepest one that exists (at worst the mount itself) is the nearest group we can read.
bool group_dirs(const fs::path& root, std::string_view group, std::vector<fs::path>& dirs) {
    dirs.clear();
    size_t depth = 0;
    for (std::string_view rem = group; !rem.empty();) {
        const size_t slash = rem.find('/');
        const std::string_view part = slash == std::string_view::npos ? rem : rem.substr(0, slash);
        if (slash == std::string_view::npos) rem = {};
        else rem.remove_prefix(slash + 1);
        if (part.empty()) continue;
        if (part == "." || part == "..") return false;   // never walk out of the mount, nor trust a path that tries
        ++depth;
    }
    std::error_code ec;
    if (!fs::is_directory(root, ec)) return true;   // nothing mounted: no cgroup terms
    dirs.reserve(depth + 1);
    dirs.push_back(root);
    fs::path at = root;
    for (std::string_view rem = group; !rem.empty();) {
        const size_t slash = rem.find('/');
        const std::string_view part = slash == std::string_view::npos ? rem : rem.substr(0, slash);
        if (slash == std::string_view::npos) rem = {};
        else rem.remove_prefix(slash + 1);
        if (part.empty()) continue;
        at /= part;
        if (!fs::is_directory(at, ec)) break;
        dirs.push_back(at);
    }
    return true;
}

bool scan_cgroups(const MemoryProbePaths& paths, CgroupScan& out, std::string& scratch, bool root_credit_needed) {
    std::optional<std::string_view> v2_group, v1_group;
    std::string groups_text;
    if (!read_proc_file(paths.self_cgroup, groups_text)) {
        v2_group = "/";   // no /proc/self/cgroup: the mount's own top group is still readable
    } else {
        std::string_view rem_lines(groups_text), sv;
        while (next_line(rem_lines, sv)) {
            if (!sv.empty() && sv.back() == '\r') sv.remove_suffix(1);
            const size_t c1 = sv.find(':');
            const size_t c2 = c1 == std::string_view::npos ? c1 : sv.find(':', c1 + 1);
            if (c2 == std::string_view::npos) continue;
            const std::string_view controllers = sv.substr(c1 + 1, c2 - c1 - 1);
            const std::string_view group = sv.substr(c2 + 1);
            if (sv.substr(0, c1) == "0" && controllers.empty()) {
                v2_group = group;
                continue;
            }
            std::string_view rem = controllers;
            while (!rem.empty()) {
                const size_t comma = rem.find(',');
                const std::string_view name = comma == std::string_view::npos ? rem : rem.substr(0, comma);
                if (name == "memory") v1_group = group;
                if (comma == std::string_view::npos) break;
                rem.remove_prefix(comma + 1);
            }
        }
    }
    std::vector<fs::path> dirs;
    dirs.reserve(8);
    if (v2_group) {
        if (!group_dirs(paths.cgroup_root, *v2_group, dirs)) return false;
        static const char* const names[] = {"memory.max", "memory.high"};
        if (!scan_levels(dirs, names, 2, "memory.current", false, root_credit_needed, out, scratch)) return false;
    }
    if (!out.any_files && v1_group) {   // cgroup v1: the memory controller's own tree
        if (!group_dirs(fs::path(paths.cgroup_root) / "memory", *v1_group, dirs)) return false;
        static const char* const names[] = {"memory.limit_in_bytes"};
        if (!scan_levels(dirs, names, 1, "memory.usage_in_bytes", true, root_credit_needed, out, scratch)) return false;
    }
    return true;
}

std::optional<HostMemoryReading> combine(std::optional<uint64_t> available, std::optional<uint64_t> total,
                                         const CgroupScan& cg, uint64_t explicit_limit, bool inactive_only,
                                         std::optional<uint64_t> own_mapped) {
    if (!available) return {};
    HostMemoryReading r;
    r.mem_available = *available;
    r.available = *available;
    r.source = MemorySource::meminfo;
    r.limit = total.value_or(0);
    r.current = total && *total >= *available ? *total - *available : 0;
    for (const CgroupScan::Limit& l : cg.limits) {
        const uint64_t credit = cache_credit_for_limit(l.credit, l.limit, total, inactive_only, own_mapped);
        const uint64_t used = sat_sub(l.current, credit);
        const uint64_t room = sat_sub(l.limit, used);
        if (room < r.available) {
            r.available = room;
            r.source = MemorySource::cgroup;
            r.limit = l.limit;
            r.current = l.current;
            r.credit = credit;
        }
    }
    if (explicit_limit != 0) {
        uint64_t used = 0, credit = 0;
        if (cg.root_current) { used = *cg.root_current; credit = cg.root_credit; }
        else if (total && *total >= *available) used = *total - *available;
        else return {};
        const uint64_t net = sat_sub(used, credit);
        const uint64_t room = sat_sub(explicit_limit, net);
        if (room <= r.available) {   // a tie goes to the operator's number: it is the one that names the real cap
            r.available = room;
            r.source = MemorySource::flag;
            r.limit = explicit_limit;
            r.current = used;
            r.credit = credit;
        }
    }
    return r;
}

} // namespace

CacheCredit cache_credit_from_stat(const std::string& stat, uint64_t current, bool v1) {
    const std::string_view inactive_key = v1 ? "total_inactive_file" : "inactive_file";
    const std::string_view active_key = v1 ? "total_active_file" : "active_file";
    const std::string_view dirty_key = v1 ? "total_dirty" : "file_dirty";
    const std::string_view writeback_key = v1 ? "total_writeback" : "file_writeback";
    std::optional<uint64_t> inactive, active;
    bool active_bad = false;
    std::optional<uint64_t> dirty, writeback;
    std::string_view rem(stat), line;
    while (next_line(rem, line)) {
        std::string_view key, value, extra;
        if (!next_token(line,key)) continue;
        if (key!=inactive_key && key!=active_key && key!=dirty_key && key!=writeback_key) continue;
        uint64_t n=0;
        const bool ok=next_token(line,value) && !next_token(line,extra) && parse_u64(value,n);
        if (key==active_key) {if (!ok || active) active_bad=true; else active=n;}
        else {
            auto& slot=key==inactive_key?inactive:(key==dirty_key?dirty:writeback);
            if (!ok || slot) return {}; // malformed/ambiguous dirty charge cannot increase RAM credit
            slot=n;
        }
    }
    if (!inactive) return {};
    auto clean = [&](uint64_t cached) {
        return sat_sub(sat_sub(std::min(cached, current), dirty.value_or(0)), writeback.value_or(0));
    };
    CacheCredit c;
    c.inactive = clean(*inactive);
    // an active_file that is missing or cannot be read adds nothing: the lists figure is then the inactive one
    const uint64_t both = active && !active_bad ? sat_add(*inactive, *active) : *inactive;
    c.lists = clean(both);
    return c;
}

bool mem_credit_inactive_only(const char* env_value) {
    return env_value != nullptr && env_value[0] == '1';
}

bool mem_guard_subtract_ple(const char* env_value) {
    if (env_value == nullptr || env_value[0] == '\0') return false;
    return std::strcmp(env_value, "1") == 0 || std::strcmp(env_value, "true") == 0 || std::strcmp(env_value, "TRUE") == 0 ||
           std::strcmp(env_value, "on") == 0 || std::strcmp(env_value, "ON") == 0 ||
           std::strcmp(env_value, "yes") == 0 || std::strcmp(env_value, "YES") == 0;
}

bool mem_guard_subtract_ple_enabled() {
    return mem_guard_subtract_ple(std::getenv("STRATA_MEM_GUARD_SUBTRACT_PLE"));
}

uint64_t adjust_available_for_unlocked_ple(uint64_t available, uint64_t unlocked_ple, bool subtract_enabled) {
    if (!subtract_enabled || unlocked_ple == 0) return available;
    return available > unlocked_ple ? available - unlocked_ple : 0;
}

uint64_t cache_credit_for_limit(const CacheCredit& credit, uint64_t limit, std::optional<uint64_t> mem_total,
                                bool inactive_only, std::optional<uint64_t> own_mapped) {
    if (inactive_only || !mem_total || limit >= *mem_total || !own_mapped) return credit.inactive;
    return sat_sub(credit.lists, *own_mapped);
}

ArenaCgroupRoom arena_cgroup_room(uint64_t limit, uint64_t current, const std::string& stat_text,
                                  std::optional<uint64_t> mem_total, bool inactive_only) {
    if (inactive_only || !mem_total || limit >= *mem_total) return {};
    return finalize_arena_room(limit, current, cache_credit_from_stat(stat_text, current, false).lists);
}

ArenaCgroupRoom arena_cgroup_room_v1(uint64_t limit, uint64_t usage, const std::string& stat_text, bool inactive_only) {
    const CacheCredit c = cache_credit_from_stat(stat_text, usage, true);
    return finalize_arena_room(limit, usage, inactive_only ? c.inactive : c.lists);
}

void set_locked_own_file_bytes(uint64_t bytes) { g_locked_own_file_bytes.store(bytes, std::memory_order_relaxed); }
uint64_t locked_own_file_bytes() { return g_locked_own_file_bytes.load(std::memory_order_relaxed); }

void set_unlocked_ple_bytes(uint64_t bytes, bool lock_refused) {
    g_unlocked_ple_lock_refused.store(lock_refused && bytes > 0, std::memory_order_release);
    g_unlocked_ple_bytes.store(bytes, std::memory_order_release);
}
uint64_t unlocked_ple_bytes() { return g_unlocked_ple_bytes.load(std::memory_order_acquire); }
bool unlocked_ple_lock_refused() { return g_unlocked_ple_lock_refused.load(std::memory_order_acquire); }

bool mem_guard_subtract_ple_active() {
    const char* env = std::getenv("STRATA_MEM_GUARD_SUBTRACT_PLE");
    if (env != nullptr && env[0] != '\0') return mem_guard_subtract_ple(env);
    return unlocked_ple_lock_refused();
}

std::optional<uint64_t> own_evictable_mapped_bytes(const std::string& status_text, uint64_t locked_file_bytes) {
    std::optional<uint64_t> rss;
    std::string_view rem(status_text), line;
    while (next_line(rem, line)) {
        if (!parse_kb_line(line, "RssFile:", rss)) return {};
    }
    if (!rss) return {};
    return sat_sub(*rss, locked_file_bytes);
}

const char* memory_source_name(MemorySource source) {
    switch (source) {
    case MemorySource::flag: return "flag";
    case MemorySource::cgroup: return "cgroup";
    default: return "meminfo";
    }
}

uint64_t zfs_arc_reclaimable_from_text(const std::string& arcstats) {
    std::optional<uint64_t> size, c_min;
    std::string_view rem(arcstats), line;
    while (next_line(rem, line)) {
        std::string_view name, type, data;
        if (!next_token(line,name) || (name!="size" && name!="c_min")) continue;
        std::string_view extra;
        uint64_t v=0;
        auto& slot=name=="size"?size:c_min;
        if (slot || !next_token(line,type) || !next_token(line,data) || next_token(line,extra) ||
            !parse_u64(data,v)) return 0;
        slot=v;
    }
    if (!size || !c_min || *size <= *c_min) return 0;
    return *size - *c_min;
}

namespace {
uint64_t zfs_arc_reclaimable_bytes_with_scratch(const std::string& path, std::string& text) {
    if (!read_proc_file(path, text)) return 0;
    const uint64_t b = zfs_arc_reclaimable_from_text(text);
    static std::atomic<bool> said{false};
    if (b >= (uint64_t(1) << 30) && !said.exchange(true))
        std::fprintf(stderr, "[strata] memory: %.1f GiB of the ZFS ARC is counted as available RAM (ZFS gives it back when "
                             "programs need it; #5519)\n", static_cast<double>(b) / static_cast<double>(uint64_t(1) << 30));
    return b;
}
} // namespace

uint64_t zfs_arc_reclaimable_bytes(const std::string& path) {
    std::string text;
    return zfs_arc_reclaimable_bytes_with_scratch(path, text);
}

std::optional<uint64_t> conversation_mem_available(std::istream& meminfo) {
    return meminfo_kb_bytes(meminfo, "MemAvailable:");
}

void set_memory_limit_bytes(uint64_t bytes) { g_memory_limit_bytes.store(bytes, std::memory_order_relaxed); }
uint64_t memory_limit_bytes() { return g_memory_limit_bytes.load(std::memory_order_relaxed); }

std::optional<HostMemoryReading> sample_host_memory(const MemoryProbePaths& paths, uint64_t explicit_limit) {
    std::string scratch;
    scratch.reserve(4096);
    std::optional<uint64_t> available, total;
    if (!read_meminfo_avail_total(paths.meminfo, available, total, scratch)) return {};
    if (const uint64_t arc = zfs_arc_reclaimable_bytes_with_scratch(paths.zfs_arcstats, scratch); arc > 0) { // #5519: the ZFS ARC gives its share back
        available = sat_add(*available, arc);
        if (total && *available > *total) available = *total;
    }
    // #11050 / Q4-45: Linux MemAvailable counts unlocked file-backed PLE pages as reclaimable; subtract before
    // combining with cgroup limits (which already deduct own_evictable_mapped_bytes) so container room is never double-subtracted.
    available = adjust_available_for_unlocked_ple(*available, unlocked_ple_bytes(), mem_guard_subtract_ple_active());
    CgroupScan cg;
    if (!scan_cgroups(paths, cg, scratch,explicit_limit!=0)) {
        // Without an operator cap the cgroup files are only an extra: the guard falls back to MemAvailable alone (what
        // 0.1.41 used), once-warned.  With a cap the usage cannot be told, so the sample stays unknown.
        if (explicit_limit != 0) return {};
        static std::atomic<bool> warned{false};
        if (!warned.exchange(true))
            std::fprintf(stderr, "[strata] memory guard: the cgroup memory files could not be read or parsed, using "
                                 "MemAvailable; set --memory-limit-mib to the container's limit\n");
        cg = CgroupScan{};
    }
    std::optional<uint64_t> own_mapped;
    const bool inactive_only=mem_credit_inactive_only(std::getenv("STRATA_MEM_CREDIT_INACTIVE"));
    if (!inactive_only && total && std::any_of(cg.limits.begin(),cg.limits.end(),
            [&](const auto& l){return l.limit<*total && l.credit.lists!=0;})) {
        if (read_proc_file(paths.self_status, scratch)) {
            own_mapped = own_evictable_mapped_bytes(scratch, locked_own_file_bytes());
        }
    }
    return combine(available, total, cg, explicit_limit, inactive_only, own_mapped);
}

std::optional<HostMemoryReading> sample_host_memory() {
#if defined(_WIN32)
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (!::GlobalMemoryStatusEx(&ms)) return {};
    const uint64_t total = static_cast<uint64_t>(ms.ullTotalPhys);
    const uint64_t avail = static_cast<uint64_t>(ms.ullAvailPhys);
    const uint64_t used = sat_sub(total, avail);
    const uint64_t explicit_limit = memory_limit_bytes();
    HostMemoryReading out{};
    out.available = avail;
    out.source = MemorySource::meminfo;
    out.limit = total;
    out.current = used;
    out.credit = 0;
    out.mem_available = avail;
    if (explicit_limit != 0) {
        const uint64_t cap_avail = sat_sub(explicit_limit, used);
        if (cap_avail < out.available) {
            out.available = cap_avail;
            out.source = MemorySource::flag;
            out.limit = explicit_limit;
            out.current = used;
        }
    }
    return out;
#else
    // Ubuntu/Linux: /proc/meminfo MemAvailable counts only free + reclaimable RAM (never swap: 0 B SSD write invariant).
    return sample_host_memory(MemoryProbePaths{}, memory_limit_bytes());
#endif
}

std::optional<uint64_t> available_host_bytes() {
    const auto reading = sample_host_memory();
    if (!reading) return {};
    return reading->available;
}

} // namespace strata::core
