
namespace detail {

inline constexpr uint64_t kb_to_bytes(uint64_t kb) noexcept {
    return kb > std::numeric_limits<uint64_t>::max() / 1024ull
               ? std::numeric_limits<uint64_t>::max()
               : kb * 1024ull;
}

bool cgroup_available_bytes(uint64_t limit, const CgroupMemoryStat& stat, uint64_t& bytes) {
    bytes = 0;
    if (!stat.valid) return false;

    // memory.stat's counters can race memory.current, so bound them to charged usage first.  The whole clean page
    // cache is reclaimable (149: MemAvailable counts active file pages too); the kernel keeps a low-watermark share.
    uint64_t reclaimable = std::min(std::max(stat.file, stat.inactive_file), stat.current);
    reclaimable = stat.file_dirty >= reclaimable ? 0 : reclaimable - stat.file_dirty;
    reclaimable = stat.file_writeback >= reclaimable ? 0 : reclaimable - stat.file_writeback;
    reclaimable -= std::min(reclaimable / 2, limit / 64);

    // Reclaiming clean file pages reduces usage; saturating subtraction also handles a transient over-limit read.
    const uint64_t usage_after_reclaim = stat.current - reclaimable;
    bytes = usage_after_reclaim < limit ? limit - usage_after_reclaim : 0;
    return true;
}

uint64_t clamp_resident_budget(uint64_t requested, uint64_t physical, uint64_t commit, uint64_t headroom) {
    const uint64_t available = std::min(physical, commit);
    const uint64_t room = available > headroom ? available - headroom : 0;
    if (requested <= room) return requested;
    const uint64_t margin = 256ull << 20;
    return room > margin ? room - margin : 0;
}

uint64_t clamp_budget_to_shared_segment(uint64_t budget, uint64_t segment_left, uint64_t reserve) {
    const uint64_t cap = segment_left > reserve ? segment_left - reserve : 0;
    return budget > cap ? cap : budget;
}

bool pin_depends_on_reclaim(uint64_t free_now, uint64_t bytes, uint64_t reserve) {
    return bytes > 0 && (bytes > std::numeric_limits<uint64_t>::max() - reserve || free_now < bytes + reserve);
}

bool wait_for_ram(uint64_t need, double max_wait_s, double step_s, double note_s,
                  const std::function<bool(uint64_t&)>& sample, const std::function<void(double)>& sleep,
                  const std::function<void(double, uint64_t)>& progress, double& waited, uint64_t& available) {
    waited = 0.0;
    if (!sample(available)) return false;
    if (!(max_wait_s > 0.0) || !(step_s > 0.0) || !std::isfinite(max_wait_s) || !std::isfinite(step_s))
        return available >= need;
    const double safe_note_s = (std::isfinite(note_s) && note_s > 0.0) ? note_s : step_s;
    double next_note = 0.0;
    while (available < need && waited < max_wait_s) {
        if (progress && waited >= next_note) {
            progress(waited, available);
            next_note = waited + safe_note_s;
        }
        sleep(step_s);
        const double next_waited = waited + step_s;
        if (next_waited <= waited) { waited = max_wait_s; break; }
        waited = next_waited;
        if (!sample(available)) return false;
    }
    return available >= need;
}

bool pin_step_fits(uint64_t available, uint64_t step, uint64_t reserve) {
    return step <= std::numeric_limits<uint64_t>::max() - reserve && available >= step + reserve;
}

uint64_t meminfo_bytes(const std::string& meminfo_text, const std::string& key) {
    if (key.empty()) return 0;
    const char* cur = meminfo_text.data();
    const char* const end = cur + meminfo_text.size();
    const size_t klen = key.size();
    while (cur < end) {
        const char* nl = static_cast<const char*>(std::memchr(cur, '\n', (size_t) (end - cur)));
        const char* line_end = nl ? nl : end;
        const char* p = cur;
        while (p < line_end && (*p == ' ' || *p == '\t')) ++p;
        if ((size_t) (line_end - p) > klen && std::memcmp(p, key.data(), klen) == 0 && p[klen] == ':') {
            p += klen + 1;
            if (p < line_end && (*p == ' ' || *p == '\t')) {
                while (p < line_end && (*p == ' ' || *p == '\t')) ++p;
                if (p < line_end && *p >= '0' && *p <= '9') {
                    char* num_end = nullptr;
                    errno = 0;
                    const unsigned long long value = std::strtoull(p, &num_end, 10);
                    if (num_end > p && errno != ERANGE) {
                        const char* u = num_end;
                        while (u < line_end && (*u == ' ' || *u == '\t')) ++u;
                        const bool is_kb = (line_end - u) >= 2 && u[0] == 'k' && u[1] == 'B' &&
                                           ((line_end - u) == 2 || u[2] == ' ' || u[2] == '\t' || u[2] == '\r');
                        if (is_kb) return kb_to_bytes((uint64_t) value);
                        return (uint64_t) value;
                    }
                }
            }
        }
        cur = nl ? nl + 1 : end;
    }
    return 0;
}

uint64_t numa_pin_free(uint64_t global_free, const std::vector<uint64_t>& node_free) {
    if (node_free.size() < 2) return global_free;
    const uint64_t smallest = *std::min_element(node_free.begin(), node_free.end());
    const uint64_t n = (uint64_t) node_free.size();
    const uint64_t scaled = smallest > std::numeric_limits<uint64_t>::max() / n
                                ? std::numeric_limits<uint64_t>::max()
                                : smallest * n;
    return std::min<uint64_t>(global_free, scaled);
}

std::array<std::pair<uint64_t, uint64_t>, 3> numa_slice_ranges(uint64_t slot_off, const uint64_t role_bytes[3],
                                                               int slice, uint64_t page) {
    assert(slice == 0 || slice == 1);
    std::array<std::pair<uint64_t, uint64_t>, 3> out{};
    if (page == 0) page = 4096;
    const bool pow2 = (page & (page - 1)) == 0;
    const uint64_t mask = page - 1;
    uint64_t start = slot_off;
    constexpr uint64_t kMaxU64 = std::numeric_limits<uint64_t>::max();
    for (int r = 0; r < 3; ++r) {
        const uint64_t half = role_bytes[r] >> 1;
        const uint64_t mid = start > kMaxU64 - half ? kMaxU64 : start + half;
        const uint64_t end = start > kMaxU64 - role_bytes[r] ? kMaxU64 : start + role_bytes[r];
        if (pow2) {
            const uint64_t mid_up = mid > kMaxU64 - mask ? (kMaxU64 & ~mask) : ((mid + mask) & ~mask);
            if (slice == 0) {
                out[r] = {start & ~mask, mid_up};
            } else {
                const uint64_t lo = mid_up, hi = end & ~mask;
                out[r] = hi > lo ? std::make_pair(lo, hi) : std::make_pair(lo, lo);
            }
        } else {
            const uint64_t mid_up = mid > kMaxU64 - (page - 1) ? (kMaxU64 / page * page) : ((mid + page - 1) / page * page);
            if (slice == 0) {
                out[r] = {start / page * page, mid_up};
            } else {
                const uint64_t lo = mid_up, hi = end / page * page;
                out[r] = hi > lo ? std::make_pair(lo, hi) : std::make_pair(lo, lo);
            }
        }
        start = end;
    }
    return out;
}

std::string page_cache_hint(const std::string& meminfo_text) {
    const uint64_t cached = meminfo_bytes(meminfo_text, "Cached");
    const uint64_t buffers = meminfo_bytes(meminfo_text, "Buffers");
    const uint64_t cache = cached > std::numeric_limits<uint64_t>::max() - buffers
                               ? std::numeric_limits<uint64_t>::max()
                               : cached + buffers;
    if (cache < (1ull << 30)) return "";
    char msg[420];
    std::snprintf(msg, sizeof msg,
                  "; %.1f GiB of the RAM is file cache (earlier runs' model files, which Linux gives back on demand - "
                  "'free' showing little is normal). If the start still fails, free it with: "
                  "sync; echo 1 | sudo tee /proc/sys/vm/drop_caches   (or start strata serve with "
                  "STRATA_DROP_CACHE_ON_EXIT=1 so it releases its model files when it stops)",
                  (double) cache / 1073741824.0);
    return msg;
}

bool make_cache_complement_plan(
    int64_t n_layers, int64_t n_expert, const std::vector<uint64_t>& layer_blob_bytes,
    const std::vector<std::pair<int32_t, int32_t>>& primary_gpu_pairs,
    const std::vector<std::pair<int32_t, int32_t>>& additional_gpu_pairs,
    std::vector<uint64_t>& offsets, uint64_t& bytes, std::string& err) {
    offsets.clear();
    bytes = 0;
    err.clear();
    if (n_layers <= 0 || n_expert <= 0 || layer_blob_bytes.size() != (size_t) n_layers) {
        err = "FileExpertSource: invalid geometry for the cache complement plan";
        return false;
    }
    if ((uint64_t) n_layers > (uint64_t) std::numeric_limits<size_t>::max() / (uint64_t) n_expert) {
        err = "FileExpertSource: cache complement index table is too large";
        return false;
    }
    const size_t count = (size_t) n_layers * (size_t) n_expert;
    std::vector<uint8_t> omitted(count, 0);
    auto mark_pairs = [&](const std::vector<std::pair<int32_t, int32_t>>& pairs, uint8_t bit,
                          const char* label) -> bool {
        for (const auto& pair : pairs) {
            if (pair.first < 0 || pair.second < 0 || pair.first >= n_layers || pair.second >= n_expert) {
                err = std::string("FileExpertSource: ") + label + " pair is outside the expert geometry";
                return false;
            }
            const size_t index = (size_t) pair.first * (size_t) n_expert + (size_t) pair.second;
            if ((omitted[index] & bit) != 0) {
                err = std::string("FileExpertSource: duplicate ") + label + " pair in the cache complement plan";
                return false;
            }
            if (bit == 2 && (omitted[index] & 1) != 0) {
                err = "FileExpertSource: the primary and additional GPU expert tiers overlap";
                return false;
            }
            omitted[index] |= bit;
        }
        return true;
    };
    if (!mark_pairs(primary_gpu_pairs, 1, "primary GPU") ||
        !mark_pairs(additional_gpu_pairs, 2, "additional GPU")) return false;
    for (uint64_t blob_bytes : layer_blob_bytes) {
        if (blob_bytes == 0) {
            err = "FileExpertSource: cache complement layer has zero-sized expert blobs";
            return false;
        }
    }

    offsets.assign(count, kNoCacheComplement);
    for (int64_t layer = 0; layer < n_layers; ++layer) {
        const uint64_t blob_bytes = layer_blob_bytes[(size_t) layer];
        for (int64_t expert = 0; expert < n_expert; ++expert) {
            const size_t index = (size_t) layer * (size_t) n_expert + (size_t) expert;
            if (omitted[index] != 0) continue;
            if (bytes > std::numeric_limits<uint64_t>::max() - blob_bytes) {
                offsets.clear();
                bytes = 0;
                err = "FileExpertSource: cache complement size overflows";
                return false;
            }
            offsets[index] = bytes;
            bytes += blob_bytes;
        }
    }
    if (bytes > (uint64_t) std::numeric_limits<size_t>::max()) {
        offsets.clear();
        bytes = 0;
        err = "FileExpertSource: cache complement exceeds the host address space";
        return false;
    }
    return true;
}

const uint8_t* cache_complement_blob_or_fallback(
    size_t index, const std::vector<uint64_t>& offsets, const uint8_t* complement_host,
    const uint8_t* mapped_fallback) {
    if (complement_host != nullptr && index < offsets.size() && offsets[index] != kNoCacheComplement)
        return complement_host + (size_t) offsets[index];
    return mapped_fallback;
}

int64_t choose_resident_keep_from(const std::vector<uint64_t>& slot_bytes, uint64_t base_bytes, uint64_t budget,
                                  int64_t lend_from) {
    if (base_bytes > budget) return -1;
    const int64_t slots = (int64_t) slot_bytes.size();
    if (lend_from < 0 || lend_from > slots) lend_from = slots;   // no lend region: only the experts no slot holds
    int64_t keep = slots;
    uint64_t bytes = base_bytes;
    while (keep > lend_from) {
        const uint64_t b = slot_bytes[(size_t) keep - 1];
        if (b > budget - bytes) break;
        bytes += b;
        --keep;
    }
    return keep;
}

int64_t append_stage_lend_regions(int64_t n_layers, int64_t n_expert, const std::vector<uint64_t>& layer_blob_bytes,
                                  std::vector<uint64_t>& offsets, uint64_t& bytes, uint64_t cap_bytes,
                                  const std::vector<std::vector<std::pair<int32_t, int32_t>>>& regions,
                                  std::string& err) {
    if (n_layers <= 0 || n_expert <= 0 ||
        (uint64_t) n_layers > (uint64_t) std::numeric_limits<size_t>::max() / (uint64_t) n_expert) {
        err = "append_stage_lend_regions: the plan does not match the geometry";
        return -1;
    }
    const size_t blobs = (size_t) n_layers * (size_t) n_expert;
    if (layer_blob_bytes.size() != (size_t) n_layers || offsets.size() != blobs) {
        err = "append_stage_lend_regions: the plan does not match the geometry";
        return -1;
    }
    if (regions.empty()) return 0;
    size_t max_region = 0;
    for (const auto& region : regions) max_region = std::max(max_region, region.size());
    const bool use_gen_table = max_region > 64 && regions.size() < (size_t) std::numeric_limits<uint32_t>::max();
    std::vector<uint32_t> seen_gen;
    std::vector<std::pair<int32_t, int32_t>> sorted;
    if (use_gen_table) seen_gen.assign(blobs, 0u);
    else sorted.reserve(max_region);
    for (size_t ri = 0; ri < regions.size(); ++ri) {   // validate the whole request before touching the plan
        const auto& region = regions[ri];
        const uint32_t gen = (uint32_t) (ri + 1u);
        for (const auto& pair : region) {
            if (pair.first < 0 || pair.first >= n_layers || pair.second < 0 || pair.second >= n_expert) {
                err = "append_stage_lend_regions: a lend-region expert is outside the model";
                return -1;
            }
            if (use_gen_table) {
                const size_t index = (size_t) pair.first * (size_t) n_expert + (size_t) pair.second;
                if (seen_gen[index] == gen) {
                    err = "append_stage_lend_regions: a stage's lend region repeats an expert";
                    return -1;
                }
                seen_gen[index] = gen;
            }
        }
        if (!use_gen_table && region.size() > 1) {
            sorted.assign(region.begin(), region.end());
            std::sort(sorted.begin(), sorted.end());
            for (size_t i = 1; i < sorted.size(); ++i)
                if (sorted[i] == sorted[i - 1]) {
                    err = "append_stage_lend_regions: a stage's lend region repeats an expert";
                    return -1;
                }
        }
    }
    int64_t kept = 0;
    for (const auto& region : regions) {
        for (const auto& pair : region) {
            const size_t index = (size_t) pair.first * (size_t) n_expert + (size_t) pair.second;
            if (offsets[index] != kNoCacheComplement) continue;   // already in the copy: the complement, or a
                                                                  // CUDA0 lend slot the region is asked to skip
            const uint64_t b = layer_blob_bytes[(size_t) pair.first];
            if (bytes > cap_bytes || b > cap_bytes - bytes) break; // this stage's rest keeps the file fallback
            offsets[index] = bytes;
            bytes += b;
            ++kept;
        }
    }
    return kept;
}

int split_lend_reserve_percent(const char* env, std::string* why) {
    if (env != nullptr && env[0] != '\0') {
        if (std::strcmp(env, "full") == 0) {
            if (why != nullptr) *why = "STRATA_SPLIT_LEND_RESERVE=full";
            return 100;
        }
        if (std::strcmp(env, "auto") != 0) {
            char* end = nullptr;
            errno = 0;
            const long n = std::strtol(env, &end, 10);
            if (end != env && *end == '\0' && errno != ERANGE && n >= 0 && n <= 100) {
                if (why != nullptr) {
                    why->assign("STRATA_SPLIT_LEND_RESERVE=");
                    why->append(env);
                }
                return (int) n;
            }
        }
    }
    if (why != nullptr) *why = "the whole reservation (#6583), the default";
    return 100;
}

bool exchange_cache_complement(std::vector<uint64_t>& offsets, size_t in, size_t out) {
    if (in == out || in >= offsets.size() || out >= offsets.size() || offsets[in] == kNoCacheComplement ||
        offsets[out] != kNoCacheComplement) return false;
    offsets[out] = offsets[in];
    offsets[in] = kNoCacheComplement;
    return true;
}

}  // namespace detail

namespace {

#if defined(__linux__)
bool parse_cgroup_memory_stat_text(const std::string& text, uint64_t current,
                                   detail::CgroupMemoryStat& stat) {
    detail::CgroupMemoryStat parsed{};
    bool inactive_file = false, file_dirty = false, file_writeback = false, file = false;
    const char* cur = text.data();
    const char* const end = cur + text.size();
    while (cur < end) {
        const char* nl = static_cast<const char*>(std::memchr(cur, '\n', (size_t) (end - cur)));
        const char* line_end = nl ? nl : end;
        const char* p = cur;
        while (p < line_end && (*p == ' ' || *p == '\t' || *p == '\r')) ++p;
        if (p == line_end) return false;
        const char* kstart = p;
        while (p < line_end && *p != ' ' && *p != '\t' && *p != '\r') ++p;
        const size_t klen = (size_t) (p - kstart);
        while (p < line_end && (*p == ' ' || *p == '\t')) ++p;
        if (p == line_end || *p < '0' || *p > '9') return false;
        char* num_end = nullptr;
        errno = 0;
        const unsigned long long value = std::strtoull(p, &num_end, 10);
        if (num_end == p || errno == ERANGE) return false;
        const char* tail = num_end;
        while (tail < line_end && (*tail == ' ' || *tail == '\t' || *tail == '\r')) ++tail;
        if (tail != line_end) return false;

        if (klen == 13 && std::memcmp(kstart, "inactive_file", 13) == 0) {
            if (inactive_file) return false;
            inactive_file = true;
            parsed.inactive_file = (uint64_t) value;
        } else if (klen == 10 && std::memcmp(kstart, "file_dirty", 10) == 0) {
            if (file_dirty) return false;
            file_dirty = true;
            parsed.file_dirty = (uint64_t) value;
        } else if (klen == 14 && std::memcmp(kstart, "file_writeback", 14) == 0) {
            if (file_writeback) return false;
            file_writeback = true;
            parsed.file_writeback = (uint64_t) value;
        } else if (klen == 4 && std::memcmp(kstart, "file", 4) == 0) {   // 149: optional (every v2 kernel has it); 0 = inactive_file alone
            if (file) return false;
            file = true;
            parsed.file = (uint64_t) value;
        }
        cur = nl ? nl + 1 : end;
    }
    if (!inactive_file || !file_dirty || !file_writeback) return false;
    parsed.current = current;
    parsed.valid = true;
    stat = parsed;
    return true;
}

bool read_cgroup_memory_stat(const std::filesystem::path& path, uint64_t current,
                             detail::CgroupMemoryStat& stat, std::string* raw_out = nullptr) {
    const std::string p = (path / "memory.stat").string();
    std::FILE* f = std::fopen(p.c_str(), "rb");
    if (f == nullptr) return false;
    std::string text;
    text.reserve(2048);
    char buf[4096];
    for (;;) {
        const size_t n = std::fread(buf, 1, sizeof buf, f);
        if (n > 0) text.append(buf, n);
        if (n < sizeof buf) {
            const bool err = std::ferror(f) != 0;
            std::fclose(f);
            if (err) return false;
            break;
        }
    }
    if (!parse_cgroup_memory_stat_text(text, current, stat)) return false;
    if (raw_out != nullptr) *raw_out = std::move(text);
    return true;
}
#endif

inline bool parse_env_long(const char* v, long& out) noexcept {
    if (v == nullptr || v[0] == '\0') return false;
    char* end = nullptr;
    errno = 0;
    const long parsed = std::strtol(v, &end, 10);
    if (end == v || errno == ERANGE) return false;
    out = parsed;
    return true;
}

inline uint64_t os_page_size() noexcept {
    static std::atomic<uint64_t> cached{0};
    uint64_t pg = cached.load(std::memory_order_relaxed);
    if (pg != 0) return pg;
#if defined(_WIN32)
    SYSTEM_INFO info{};
    GetSystemInfo(&info);
    pg = info.dwPageSize > 0 ? (uint64_t) info.dwPageSize : 4096ull;
#else
    const long s = sysconf(_SC_PAGESIZE);
    pg = s > 0 ? (uint64_t) s : 4096ull;
#endif
    cached.store(pg, std::memory_order_relaxed);
    return pg;
}

#if defined(__linux__)
inline bool parse_meminfo_kb_line(const char* buf, const char* prefix, size_t prefix_len, uint64_t& bytes_out) noexcept {
    if (std::strncmp(buf, prefix, prefix_len) != 0) return false;
    const char* p = buf + prefix_len;
    while (*p == ' ' || *p == '\t') ++p;
    if (*p < '0' || *p > '9') return false;
    char* end = nullptr;
    errno = 0;
    const unsigned long long value = std::strtoull(p, &end, 10);
    if (end == p || errno == ERANGE) return false;
    if ((uint64_t) value <= std::numeric_limits<uint64_t>::max() / 1024ull) {
        bytes_out = (uint64_t) value * 1024ull;
        return true;
    }
    return false;
}
#endif

}  // namespace

namespace detail {

bool host_available_memory(HostMemory& m, const std::string& meminfo, const std::string& self_cgroup,
                           const std::string& cgroup_root, const std::string& zfs_arcstats) {
    m = HostMemory{};
#if defined(_WIN32)
    (void) meminfo; (void) self_cgroup; (void) cgroup_root; (void) zfs_arcstats;
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof(status);
    if (!GlobalMemoryStatusEx(&status)) return false;
    m.available = (uint64_t) status.ullAvailPhys;
    // #5742: with the room the page files may still grow by (the DeepSeek engine's rule, ds4_os.hpp); the clamp of a RAM
    // budget and the arena read this
    m.commit = strata::platform::commit_available((uint64_t) status.ullAvailPageFile,
                                                  strata::platform::commit_growth((uint64_t) status.ullTotalPhys));
    return m.available > 0;
#elif defined(__linux__)
    // MemAvailable includes reclaimable page cache, unlike _SC_AVPHYS_PAGES.
    uint64_t bytes = 0;
    std::optional<uint64_t> mem_total;   // a limit below it is a container's (its /proc/meminfo is the host's)
    if (std::FILE* f = std::fopen(meminfo.c_str(), "r")) {
        char buf[256];
        while (std::fgets(buf, sizeof buf, f) != nullptr) {
            uint64_t parsed = 0;
            if (bytes == 0 && parse_meminfo_kb_line(buf, "MemAvailable:", 13, parsed)) {
                bytes = parsed;
            } else if (!mem_total && parse_meminfo_kb_line(buf, "MemTotal:", 9, parsed)) {
                mem_total = parsed;
            }
            if (bytes != 0 && mem_total.has_value()) break;
        }
        std::fclose(f);
    }
    std::string line;
    if (bytes == 0) { m.why = "MemAvailable is not in /proc/meminfo"; return false; }
    // #5519: the ZFS ARC's share above its floor, which MemAvailable leaves out (the cgroup room below still bounds a container)
    if (const uint64_t arc = strata::core::zfs_arc_reclaimable_bytes(zfs_arcstats); arc > 0)
        bytes = bytes > std::numeric_limits<uint64_t>::max() - arc ? std::numeric_limits<uint64_t>::max() : bytes + arc;
    const bool inactive_only = strata::core::mem_credit_inactive_only(std::getenv("STRATA_MEM_CREDIT_INACTIVE"));
    // Account for the tightest cgroup ancestor limit when its normal mount is visible.
    // This is a point-in-time guard, not a reservation against concurrent allocations.
    std::ifstream groups(self_cgroup);
    if (!groups) { m.why = "/proc/self/cgroup cannot be read"; return false; }
    const std::filesystem::path root(cgroup_root);
    const std::string root_str = root.string();
    bool v2 = false;
    std::string v1_path;   // the memory controller's group (cgroup v1), when there is no v2 line
    while (std::getline(groups, line)) {
        if (line.rfind("0::/", 0) != 0) {
            // v1: "N:controller[,controller]:/path"
            const size_t c1 = line.find(':'), c2 = c1 == std::string::npos ? c1 : line.find(':', c1 + 1);
            if (c2 == std::string::npos) continue;
            size_t pos = c1 + 1;
            while (pos <= c2) {
                const size_t comma = line.find(',', pos);
                const size_t tok_end = (comma == std::string::npos || comma > c2) ? c2 : comma;
                if (tok_end - pos == 6 && line.compare(pos, 6, "memory") == 0) {
                    v1_path = line.substr(c2 + 1);
                    break;
                }
                if (tok_end == c2) break;
                pos = tok_end + 1;
            }
            continue;
        }
        // A hybrid host (cgroup v1 controllers plus a "0::/..." line for the unified hierarchy; Docker on a v1 host, e.g.
        // Vast's containers): the root is the v1 tree, it has no cgroup.controllers, and the "0::" path is not in it.
        // That line is no v2 limit then; the v1 branch below reads the memory controller.  (Before, this returned false
        // and --resident-budget-gib was ignored: "cannot determine available memory".)
        auto is_under_root = [](const std::string& p, const std::string& r) -> bool {
            if (p == r) return true;
            if (p.size() <= r.size() || p.rfind(r, 0) != 0) return false;
            return !r.empty() && (r.back() == '/' || p[r.size()] == '/');
        };
        std::error_code fs_ec;
        if (!std::filesystem::exists(root / "cgroup.controllers", fs_ec) || fs_ec) continue;
        auto path = (root / line.substr(4)).lexically_normal();
        if (!is_under_root(path.string(), root_str)) { m.why = "the process's cgroup path leaves the cgroup mount"; return false; }
        // #5196: a process whose "0::" path is not in this mount (a container without a cgroup namespace of its own: its
        // /proc/self/cgroup names the host's path, while /sys/fs/cgroup is its own group) - the mount's root is that group.
        // On a real v2 host the root has no memory.max and imposes nothing, so MemAvailable alone applies then.
        fs_ec.clear();
        if (!std::filesystem::is_directory(path, fs_ec) || fs_ec) path = root;
        v2 = true;
        while (is_under_root(path.string(), root_str)) {
            // A group without a memory.max has no memory controller (it is not in its parent's subtree_control) and no limit
            // of its own; its parents are read.  (Before: "cannot determine available memory" on such a host, with free RAM.)
            fs_ec.clear();
            if (!std::filesystem::exists(path / "memory.max", fs_ec) || fs_ec) {
                if (path == root) break;
                path = path.parent_path();
                continue;
            }
            std::ifstream limit_file(path / "memory.max"), current_file(path / "memory.current");
            std::string limit;
            uint64_t current = 0;
            const bool readable = bool(limit_file >> limit) && bool(current_file >> current);
            if (!readable) { m.why = "a cgroup's memory.max or memory.current cannot be read"; return false; }
            if (readable && limit != "max") {
                try {
                    size_t consumed = 0;
                    const uint64_t cap = std::stoull(limit, &consumed);
                    if (consumed != limit.size()) { m.why = "a cgroup's memory.max is not a number"; return false; }
                    CgroupMemoryStat stat;
                    std::string stat_text;
                    if (!read_cgroup_memory_stat(path, current, stat, &stat_text)) { m.why = "a cgroup's memory.stat has no counters"; return false; }
                    uint64_t cgroup_available = 0;
                    if (!cgroup_available_bytes(cap, stat, cgroup_available)) { m.why = "a cgroup's counters do not add up"; return false; }
                    // a container's limit: the memory guard's file-list credit (no shmem, no locked pages), this margin kept
                    const strata::core::ArenaCgroupRoom room =
                        strata::core::arena_cgroup_room(cap, current, stat_text, mem_total, inactive_only);
                    if (room.applies) cgroup_available = room.room;
                    bytes = std::min(bytes, cgroup_available);
                    m.cgroup_limit = std::min(m.cgroup_limit, cap);
                } catch (...) { m.why = "a cgroup's memory.max is not a number"; return false; }
            }
            if (path == root) break;
            path = path.parent_path();
        }
    }
    if (!v2 && !v1_path.empty()) {
        // #633: cgroup v1 (older Docker hosts, RHEL 7/8): the memory controller's group and its ancestors.  An
        // unlimited group says a number near 2^63 (rounded to its page size); a group whose files are not
        // visible (no mount in this namespace) is skipped - MemAvailable alone, as with no cgroup at all.
        const std::filesystem::path mroot = root / "memory";
        const std::string mroot_str = mroot.string();
        auto is_under_mroot = [&](const std::string& p) -> bool {
            if (p == mroot_str) return true;
            if (p.size() <= mroot_str.size() || p.rfind(mroot_str, 0) != 0) return false;
            return !mroot_str.empty() && (mroot_str.back() == '/' || p[mroot_str.size()] == '/');
        };
        auto path = (mroot / v1_path.substr(v1_path.rfind('/', 0) == 0 ? 1 : 0)).lexically_normal();
        while (is_under_mroot(path.string())) {
            std::ifstream limit_file(path / "memory.limit_in_bytes"), usage_file(path / "memory.usage_in_bytes");
            uint64_t cap = 0, usage = 0;
            if (limit_file >> cap && usage_file >> usage && cap < (1ull << 62)) {
                // usage_in_bytes charges the whole page cache, which the kernel evicts before it fails an allocation at the limit
                // (a container that read its model through the file cache sat at its limit: "only 0.1 GiB of RAM is free"): the
                // clean file pages of the group's memory.stat count as room, as on the v2 path above (no memory.stat: none)
                std::string stat_text;
                stat_text.reserve(2048);
                if (std::FILE* sf = std::fopen((path / "memory.stat").string().c_str(), "rb")) {
                    char sbuf[4096];
                    bool read_err = false;
                    for (;;) {
                        const size_t sn = std::fread(sbuf, 1, sizeof sbuf, sf);
                        if (sn > 0) stat_text.append(sbuf, sn);
                        if (sn < sizeof sbuf) { read_err = std::ferror(sf) != 0; break; }
                    }
                    std::fclose(sf);
                    if (read_err) stat_text.clear();
                }
                bytes = std::min(bytes, strata::core::arena_cgroup_room_v1(cap, usage, stat_text, inactive_only).room);
                m.cgroup_limit = std::min(m.cgroup_limit, cap);
            }
            if (path == mroot) break;
            path = path.parent_path();
        }
    }
    m.available = bytes;
    return true;
#elif defined(__APPLE__)
    // macOS: free + inactive + purgeable pages (what the OS can hand out without swapping), as vm_stat reports them
    (void) meminfo; (void) self_cgroup; (void) cgroup_root;
    vm_statistics64_data_t vs{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    vm_size_t page_bytes = 0;
    if (host_page_size(mach_host_self(), &page_bytes) != KERN_SUCCESS ||
        host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t) &vs, &count) != KERN_SUCCESS) return false;
    m.available = ((uint64_t) vs.free_count + vs.inactive_count + vs.purgeable_count) * (uint64_t) page_bytes;
    return m.available > 0;
#else
    (void) meminfo; (void) self_cgroup; (void) cgroup_root;
    const long pages = sysconf(_SC_AVPHYS_PAGES);
    const uint64_t page_bytes = os_page_size();
    if (pages <= 0 || page_bytes == 0 ||
        (uint64_t) pages > std::numeric_limits<uint64_t>::max() / page_bytes) return false;
    m.available = (uint64_t) pages * page_bytes;
    return m.available > 0;
#endif
}

}  // namespace detail

namespace {

bool available_memory_bytes(uint64_t& bytes, uint64_t* commit = nullptr, std::string* why = nullptr) {
    detail::HostMemory m;
    if (!detail::host_available_memory(m)) {
        if (why != nullptr && m.why != nullptr) *why = std::string(" (") + m.why + ")";   // what could not be read, for the log line
        return false;
    }
    bytes = m.available;
    if (commit != nullptr) *commit = m.commit;
    return bytes > 0;
}

#if defined(__linux__)
std::vector<uint64_t> read_numa_node_memfree() {
    std::vector<uint64_t> out;
    out.reserve(4);
    for (int n = 0; n < 64; ++n) {
        char path[96];
        std::snprintf(path, sizeof path, "/sys/devices/system/node/node%d/meminfo", n);
        std::FILE* node = std::fopen(path, "r");
        if (node == nullptr) break;
        char buf[256];
        uint64_t kb = 0;
        while (std::fgets(buf, sizeof buf, node) != nullptr) {
            int nid = 0;
            unsigned long long v = 0;
            if (std::sscanf(buf, "Node %d MemFree: %llu kB", &nid, &v) == 2) { kb = (uint64_t) v; break; }
        }
        std::fclose(node);
        out.push_back(detail::kb_to_bytes(kb));
    }
    return out;
}
#endif

/// #1250: the pages that are really free (MemFree), not the reclaimable cache MemAvailable counts; false when unknown.
bool free_memory_bytes(uint64_t& bytes) {
#if defined(__linux__)
    bytes = 0;
    if (std::FILE* info = std::fopen("/proc/meminfo", "r")) {
        char buf[256];
        while (std::fgets(buf, sizeof buf, info) != nullptr) {
            if (parse_meminfo_kb_line(buf, "MemFree:", 8, bytes)) break;
        }
        std::fclose(info);
    }
    if (bytes == 0) return false;
    // Single-NUMA fast path (e.g., Ryzen 7 9700X): numa_pin_free is a no-op with < 2 nodes.
    static std::atomic<int8_t> cached_multi_numa{-1};
    int8_t mn = cached_multi_numa.load(std::memory_order_relaxed);
    if (mn < 0) {
        mn = (::access("/sys/devices/system/node/node1/meminfo", R_OK) == 0) ? 1 : 0;
        cached_multi_numa.store(mn, std::memory_order_relaxed);
    }
    if (mn == 0) return true;
    bytes = detail::numa_pin_free(bytes, read_numa_node_memfree());
    return bytes > 0;
#else
    bytes = 0;
    return false;
#endif
}

void log_complement_memory(const char* stage, uint64_t requested) {
#if defined(_WIN32)
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof(status);
    if (!GlobalMemoryStatusEx(&status)) {
        std::fprintf(stderr, "FileExpertSource: %s: GlobalMemoryStatusEx failed (error %lu)\n", stage, GetLastError());
        return;
    }
    std::fprintf(stderr, "FileExpertSource: %s: requested %.2f GiB, available RAM %.2f GiB, available commit %.2f GiB "
                         "(limit %.2f GiB; the page files may grow by %.2f GiB more), available virtual address space %.2f GiB\n",
                 stage, (double) requested / 1073741824.0, (double) status.ullAvailPhys / 1073741824.0,
                 (double) status.ullAvailPageFile / 1073741824.0, (double) status.ullTotalPageFile / 1073741824.0,
                 (double) strata::platform::commit_growth((uint64_t) status.ullTotalPhys) / 1073741824.0,
                 (double) status.ullAvailVirtual / 1073741824.0);
#else
    (void) stage;
    (void) requested;
#endif
}

#if defined(__linux__)
/// STRATA_NUMA_SPLIT step B: each NUMA slice of every complement slot (numa_slice_ranges) is first-touched by a helper
/// thread pinned to one core of that slice's node, so the default local policy puts its pages there (no mbind: ~113k
/// ranges would split the arena into more VMAs than vm.max_map_count allows).  Inactive (`place` false) unless the
/// live pool split on real nodes; then the paced fault loop hands it each step to touch.
struct NumaComplementPlacement {
    bool place = false;
    int nodes[2] = {-1, -1};
    int core[2] = {-1, -1};
    std::vector<std::pair<uint64_t, uint64_t>> ranges[2];   ///< page-aligned, sorted, coalesced, arena offsets
    uint64_t slice_bytes[2] = {0, 0};
    std::vector<uint64_t> free_before;                      ///< MemFree per node before the allocation
    std::vector<uint64_t> free_after;                       ///< the same after the model files' pages are released
    std::atomic<bool> pin_failed{false};
    std::chrono::steady_clock::time_point t0;

    static std::vector<uint64_t> node_free() { return read_numa_node_memfree(); }
    static std::string free_text(const std::vector<uint64_t>& free) {
        std::string s;
        char buf[64];
        for (size_t n = 0; n < free.size(); ++n) {
            std::snprintf(buf, sizeof buf, "%snode %zu %.2f GiB", n ? ", " : "", n, (double) free[n] / 1073741824.0);
            s += buf;
        }
        return s;
    }

    /// Decides from the live pool's plan; false with a logged reason when the split is on but placement cannot run.
    void init(const std::vector<uint64_t>& offsets, int64_t n_expert, const std::vector<uint64_t>& blob_bytes,
              const std::vector<uint64_t>& role_bytes) {
        // relies on the pool being built first (generate.cpp: the ExpertPool at ~5632, the complement at ~7690)
        const auto& plan = strata::kernels::cpu::active_numa_split();
        if (!plan.on || plan.test) return;
        free_before = node_free();
        const char* why = nullptr;
        if (n_expert <= 0) why = "invalid expert count for NUMA placement";
        else if (blob_bytes.size() > (std::numeric_limits<size_t>::max)() / 3 ||
                 role_bytes.size() != 3 * blob_bytes.size())
            why = "this pack has no per-role byte sizes (not a GGUF-mapped native pack)";
        else if (blob_bytes.size() > (std::numeric_limits<size_t>::max)() / (size_t) n_expert ||
                 offsets.size() != blob_bytes.size() * (size_t) n_expert)
            why = "complement offsets size does not match layer/expert geometry";
        for (size_t l = 0; why == nullptr && l < blob_bytes.size(); ++l) {
            const uint64_t r0 = role_bytes[3 * l], r1 = role_bytes[3 * l + 1], r2 = role_bytes[3 * l + 2];
            if (r0 > std::numeric_limits<uint64_t>::max() - r1 ||
                r0 + r1 > std::numeric_limits<uint64_t>::max() - r2 ||
                r0 + r1 + r2 != blob_bytes[l])
                why = "the role sizes do not add up to the expert blob";
        }
        for (int k = 0; why == nullptr && k < 2; ++k)
            if (plan.cores[k].empty()) why = "a slice has no core";
            else if (plan.nodes[k] < 0 || plan.nodes[k] >= 64) why = "a node id is out of range";
        if (why != nullptr) {
            std::fprintf(stderr, "FileExpertSource: WARNING: NUMA placement FAILED: %s; the complement is placed by "
                                 "first touch as usual (the split runs with remote reads)\n", why);
            return;
        }
        for (int k = 0; k < 2; ++k) {
            nodes[k] = plan.nodes[k];
            core[k] = plan.cores[k].front();   // workers come before the host core in the plan
            std::vector<std::pair<uint64_t, uint64_t>> all;
            all.reserve(offsets.size());
            for (size_t i = 0; i < offsets.size(); ++i) {
                if (offsets[i] == detail::kNoCacheComplement) continue;
                const size_t l = i / (size_t) n_expert;
                for (const auto& r : detail::numa_slice_ranges(offsets[i], &role_bytes[3 * l], k))
                    if (r.second > r.first) all.push_back(r);
            }
            std::sort(all.begin(), all.end());
            for (const auto& r : all) {   // coalesce: ends become monotonic, so a step finds its first range by bisection
                if (!ranges[k].empty() && r.first <= ranges[k].back().second)
                    ranges[k].back().second = std::max(ranges[k].back().second, r.second);
                else ranges[k].push_back(r);
            }
            for (const auto& r : ranges[k]) slice_bytes[k] += r.second - r.first;
        }
        place = true;
        t0 = std::chrono::steady_clock::now();
        std::fprintf(stderr, "FileExpertSource: NUMA placement of the complement: slice 0 -> node %d (%.2f GiB, toucher "
                             "CPU %d), slice 1 -> node %d (%.2f GiB, toucher CPU %d), 4 KiB pages; free before: %s\n",
                     nodes[0], (double) slice_bytes[0] / 1073741824.0, core[0], nodes[1],
                     (double) slice_bytes[1] / 1073741824.0, core[1], free_text(free_before).c_str());
    }

    /// Touches one byte per page of each slice's ranges clipped to [lo, hi), one pinned thread per slice; then the
    /// calling thread touches the step's other pages (outside every slice: slot tails, the arena end).  The caller
    /// must not re-touch slice pages: with automatic NUMA balancing on, its access faults would migrate them to its node.
    void touch_step(uint8_t* arena, uint64_t lo, uint64_t hi) {
        // CBA: two threads spawned per 1 GiB step (~50 spawns per start); long-lived touchers if the spawn ever shows
        auto touch = [&](int k) {
            if (core[k] >= 0 && core[k] < CPU_SETSIZE) {
                cpu_set_t set;
                CPU_ZERO(&set);
                CPU_SET(core[k], &set);
                if (sched_setaffinity(0, sizeof set, &set) != 0) pin_failed = true;
            } else {
                pin_failed = true;
            }
            const auto& rs = ranges[k];
            auto it = std::partition_point(rs.begin(), rs.end(), [&](const auto& r) { return r.second <= lo; });
            for (; it != rs.end() && it->first < hi; ++it)
                for (uint64_t at = std::max(it->first, lo); at < std::min(it->second, hi); at += 4096)
                    ((volatile uint8_t*) arena)[at] = 0;
        };
        std::thread a, b;
        bool spawned_a = false, spawned_b = false;
        try { a = std::thread(touch, 0); spawned_a = true; } catch (const std::exception&) {}
        try { b = std::thread(touch, 1); spawned_b = true; } catch (const std::exception&) {}
        if (!spawned_a) touch(0);
        if (!spawned_b) touch(1);
        if (a.joinable()) a.join();
        if (b.joinable()) b.join();
        size_t c[2];            // the pages no slice holds, as the default loop touches them
        for (int k = 0; k < 2; ++k) {
            auto it = std::partition_point(ranges[k].begin(), ranges[k].end(),
                                           [&](const auto& r) { return r.second <= lo; });
            c[k] = (size_t) (it - ranges[k].begin());
        }
        for (uint64_t at = lo; at < hi; at += 4096) {
            bool covered = false;
            for (int k = 0; k < 2; ++k) {
                while (c[k] < ranges[k].size() && ranges[k][c[k]].second <= at) ++c[k];
                covered = covered || (c[k] < ranges[k].size() && ranges[k][c[k]].first <= at);
            }
            if (!covered) ((volatile uint8_t*) arena)[at] = 0;
        }
    }

    /// After the drop: a node whose free memory cannot take its slice plus `reserve_share` will spill to the other node
    /// (no local reclaim); named up front, the 95 % check stays the verdict.
    void check_room(uint64_t reserve_share) const {
        for (int k = 0; k < 2; ++k) {
            const uint64_t room = (size_t) nodes[k] < free_after.size() ? free_after[(size_t) nodes[k]] : 0;
            if (slice_bytes[k] > std::numeric_limits<uint64_t>::max() - reserve_share ||
                room < slice_bytes[k] + reserve_share)
                std::fprintf(stderr, "FileExpertSource: WARNING: NUMA placement at risk: node %d has %.2f GiB free for its "
                                     "%.2f GiB slice plus %.2f GiB of reserve\n",
                             nodes[k], (double) room / 1073741824.0, (double) slice_bytes[k] / 1073741824.0,
                             (double) reserve_share / 1073741824.0);
        }
    }

    /// Samples one page in 64 of each slice with move_pages (null node list: returns each page's node) and logs the
    /// share on the intended node, once the arena is registered (its final state); `got < bytes` means the paced loop
    /// stopped early, `registered < bytes` that the driver did not page-lock all of it: the placement then fails.
    void report(const uint8_t* arena, uint64_t got, uint64_t registered, uint64_t bytes, const char* stop) const {
        const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        uint64_t on_node[2] = {0, 0}, sampled[2] = {0, 0}, per_node[2][64] = {}, absent[2] = {0, 0};
        constexpr int kNotSampled = -100000;   // outside any per-page status (a node id, or -errno)
        int sys_errno[2] = {0, 0};              // first errno of a failed move_pages batch, per slice
        size_t batches[2] = {0, 0}, failed[2] = {0, 0};
        std::vector<void*> pages;
        std::vector<int> status;
        for (int k = 0; k < 2; ++k) {
            uint64_t n = 0;
            pages.clear();
            for (const auto& r : ranges[k])
                for (uint64_t at = r.first; at < r.second; at += 4096, ++n)
                    if (n % 64 == 0) pages.push_back((void*) (arena + at));
            status.assign(pages.size(), -1);
            for (size_t b = 0; b < pages.size(); b += 4096) {
                const size_t cnt = std::min<size_t>(4096, pages.size() - b);
                ++batches[k];
                if (syscall(SYS_move_pages, 0, (unsigned long) cnt, pages.data() + b, nullptr, status.data() + b, 0) != 0) {
                    if (sys_errno[k] == 0) sys_errno[k] = errno;
                    ++failed[k];
                    for (size_t i = b; i < b + cnt; ++i) status[i] = kNotSampled;   // the syscall failed: no sample, unlike a page's own -errno
                }
            }
            for (int s : status) {
                if (s == kNotSampled) continue;
                ++sampled[k];
                if (s >= 0 && s < 64) ++per_node[k][s];
                else ++absent[k];
            }
            on_node[k] = nodes[k] >= 0 && nodes[k] < 64 ? per_node[k][nodes[k]] : 0;
        }
        double share[2];
        for (int k = 0; k < 2; ++k) share[k] = sampled[k] > 0 ? 100.0 * (double) on_node[k] / (double) sampled[k] : 0.0;
        char what[2][96];   // a slice whose move_pages batches all failed has no share to print
        for (int k = 0; k < 2; ++k) {
            if (batches[k] > 0 && failed[k] == batches[k]) std::snprintf(what[k], sizeof what[k], "not verified");
            else std::snprintf(what[k], sizeof what[k], "%.2f GiB (%.1f %% of its slices)",
                               share[k] / 100.0 * (double) slice_bytes[k] / 1073741824.0, share[k]);
        }
        std::fprintf(stderr, "FileExpertSource: NUMA placement: node %d %s, node %d %s; free before: %s; after the drop: %s; "
                             "pages taken and page-locked in %.1f s since the placement started\n",
                     nodes[0], what[0], nodes[1], what[1], free_text(free_before).c_str(), free_text(free_after).c_str(), secs);
        if (got < bytes)
            std::fprintf(stderr, "FileExpertSource: WARNING: NUMA placement FAILED: the paced loop stopped at %.2f of %.2f "
                                 "GiB (%s); the rest is first-touched by unpinned copy threads (memory not placed on its node: the split runs with remote reads)\n",
                         (double) got / 1073741824.0, (double) bytes / 1073741824.0, stop != nullptr ? stop : "?");
        else if (registered < bytes)
            std::fprintf(stderr, "FileExpertSource: WARNING: NUMA placement FAILED: only %.2f of %.2f GiB page-locked (%s); "
                                 "the unregistered pages can be migrated by NUMA balancing (memory not placed on its node: the split runs with remote reads)\n",
                         (double) registered / 1073741824.0, (double) bytes / 1073741824.0, stop != nullptr ? stop : "?");
        if (pin_failed)
            std::fprintf(stderr, "FileExpertSource: WARNING: NUMA placement: a toucher could not be pinned to its core\n");
        for (int k = 0; k < 2; ++k) {
            if (batches[k] > 0 && failed[k] == batches[k]) {
                std::fprintf(stderr, "FileExpertSource: WARNING: NUMA placement could not be verified: move_pages failed "
                                     "(errno %d: %s) for slice %d (node %d)\n", sys_errno[k], std::strerror(sys_errno[k]), k, nodes[k]);
                continue;
            }
            if (failed[k] > 0)
                std::fprintf(stderr, "FileExpertSource: WARNING: NUMA placement: move_pages failed (errno %d: %s) for %zu of %zu "
                                     "batches of slice %d; judged on the other samples\n", sys_errno[k],
                             std::strerror(sys_errno[k]), failed[k], batches[k], k);
            if (share[k] < 95.0)
                std::fprintf(stderr, "FileExpertSource: WARNING: NUMA placement FAILED: slice %d has %.1f %% of its pages "
                                     "on node %d (< 95 %%; of %llu sampled: node %d %llu, node %d %llu, not present %llu)\n",
                             k, share[k], nodes[k], (unsigned long long) sampled[k], nodes[0],
                             (unsigned long long) per_node[k][nodes[0]], nodes[1], (unsigned long long) per_node[k][nodes[1]],
                             (unsigned long long) absent[k]);
        }
    }
};
#endif

/// #286: an unbuffered file handle - a HANDLE on Windows, an O_DIRECT descriptor (as a pointer-sized integer) on Linux.
void close_direct(void* h) {
#if defined(_WIN32)
    if (h == nullptr || (HANDLE) h == INVALID_HANDLE_VALUE) return;
    CloseHandle((HANDLE) h);
#else
    if (h == nullptr) return;
    const int fd = (int) (intptr_t) h;
    if (fd >= 0) ::close(fd);
#endif
}

#if defined(__linux__)
/// #3237: how fast this drive serves the experts' reads the two ways the file tier can take them - O_DIRECT preads of
/// 1 MiB at random places on 8 threads (the unbuffered tier's I/O threads) against first touches of the pages of random
/// 1 MiB pieces of a mapping on 3 threads (the cached tier: the pool's threads faulting the page cache in).  Regions the
/// page cache already holds are skipped, and the probed ranges are dropped from the cache again.  The best of two
/// rounds each; a few hundred MiB read, under two seconds per pass.  Done once per process.  false: not measurable.
struct TierProbeResult { bool done = false, ok = false; double direct_bps = 0, cached_bps = 0; };

bool file_tier_probe(const std::vector<std::string>& paths, double& direct_bps, double& cached_bps) {
    static std::mutex mu;
    static TierProbeResult memo;
    std::lock_guard<std::mutex> lk(mu);
    if (memo.done) { direct_bps = memo.direct_bps; cached_bps = memo.cached_bps; return memo.ok; }
    memo.done = true;
    const std::string* best = nullptr;
    uint64_t size = 0;
    for (const std::string& p : paths) {
        struct stat st{};
        if (::stat(p.c_str(), &st) == 0 && st.st_size > 0 && (uint64_t) st.st_size > size) { size = (uint64_t) st.st_size; best = &p; }
    }
    constexpr uint64_t kRegion = 1ull << 20;
    constexpr int kPerPass = 96, kRounds = 2;
    constexpr int kDirectThreads = 8, kCachedThreads = 3;
    if (best == nullptr || size < 8ull * kPerPass * kRegion * 2 || size > (uint64_t) std::numeric_limits<size_t>::max()) return false;
    const int fd_d = ::open(best->c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
    const int fd_b = ::open(best->c_str(), O_RDONLY | O_CLOEXEC);
    void* map = fd_b >= 0 ? mmap(nullptr, (size_t) size, PROT_READ, MAP_SHARED, fd_b, 0) : MAP_FAILED;
    auto cleanup = [&] {
        if (map != MAP_FAILED) munmap(map, (size_t) size);
        if (fd_d >= 0) ::close(fd_d);
        if (fd_b >= 0) ::close(fd_b);
    };
    if (fd_d < 0 || map == MAP_FAILED) { cleanup(); return false; }
    const uint8_t* base = static_cast<const uint8_t*>(map);
    uint64_t seed = (uint64_t) std::chrono::steady_clock::now().time_since_epoch().count() * 6364136223846793005ull + 1442695040888963407ull;
    std::unordered_set<uint64_t> used;
    used.reserve((size_t) (kPerPass * kRounds * 2));
    const uint64_t probe_pg = os_page_size();
    std::vector<unsigned char> vec((size_t) ((kRegion + probe_pg - 1) / probe_pg));
    const int max_res = (int) vec.size() / 4;
    auto pick = [&](std::vector<uint64_t>& out) {   // kPerPass distinct 1 MiB pieces the page cache does not hold
        out.clear();
        out.reserve(kPerPass);
        for (int tries = 0; (int) out.size() < kPerPass && tries < kPerPass * 40; ++tries) {
            seed = seed * 6364136223846793005ull + 1442695040888963407ull;
            const uint64_t off = ((seed >> 20) % (size / kRegion)) * kRegion;
            if (used.find(off) != used.end()) continue;
            if (mincore((void*) (base + off), (size_t) kRegion, vec.data()) != 0) continue;
            int res = 0;
            for (unsigned char c : vec) {
                res += c & 1;
                if (res > max_res) break;
            }
            if (res > max_res) continue;
            used.insert(off);
            out.push_back(off);
        }
        return (int) out.size() >= kPerPass / 2;
    };
    auto preadn = [&](uint8_t* dst, uint64_t off) {
        uint64_t done = 0;
        while (done < kRegion) {
            if ((done & 4095ull) != 0) return false;   // O_DIRECT requires 4 KiB-aligned remainder
            const ssize_t r = ::pread(fd_d, dst + done, (size_t) (kRegion - done), (off_t) (off + done));
            if (r < 0) { if (errno == EINTR) continue; return false; }
            if (r == 0) return false;
            done += (uint64_t) r;
        }
        return true;
    };
    double best_d = 0, best_c = 0;
    bool ok = true;
    std::vector<uint64_t> offs;
    offs.reserve(kPerPass);
    for (int round = 0; round < kRounds && ok; ++round) {
        for (int mode = 0; mode < 2 && ok; ++mode) {   // 0: direct, 1: cached
            if (!pick(offs)) { ok = false; break; }
            alignas(64) std::atomic<size_t> next{0};
            alignas(64) std::atomic<uint64_t> bytes{0};
            alignas(64) std::atomic<int> failed{0};
            const auto t0 = std::chrono::steady_clock::now();
            const auto deadline = t0 + std::chrono::milliseconds(1500);
            std::vector<std::thread> th;
            const int nthreads = mode == 0 ? kDirectThreads : kCachedThreads;
            th.reserve((size_t) nthreads);
            for (int t = 0; t < nthreads; ++t) {
                try {
                th.emplace_back([&] {
                    void* buf = nullptr;
                    if (mode == 0 && posix_memalign(&buf, 4096, kRegion) != 0) { failed = 1; return; }
                    volatile uint8_t sink = 0;
                    for (;;) {
                        const size_t i = next.fetch_add(1, std::memory_order_relaxed);
                        if (i >= offs.size() || std::chrono::steady_clock::now() > deadline) break;
                        if (mode == 0) {
                            if (!preadn((uint8_t*) buf, offs[i])) { failed.store(1, std::memory_order_relaxed); break; }
                        } else {
                            for (uint64_t pg = 0; pg < kRegion; pg += 4096) sink = (uint8_t) (sink + base[offs[i] + pg]);
                        }
                        bytes.fetch_add(kRegion, std::memory_order_relaxed);
                    }
                    std::free(buf);
                });
                } catch (const std::exception&) { failed.store(1, std::memory_order_relaxed); break; }
            }
            for (std::thread& x : th) if (x.joinable()) x.join();
            const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (failed.load() != 0 || bytes.load() == 0 || secs <= 0) { ok = false; break; }
            const double bps = (double) bytes.load() / secs;
            (mode == 0 ? best_d : best_c) = std::max(mode == 0 ? best_d : best_c, bps);
            for (uint64_t off : offs) {   // leave the page cache as it was
                (void) madvise((void*) (base + off), (size_t) kRegion, MADV_DONTNEED);
                (void) posix_fadvise(fd_b, (off_t) off, (off_t) kRegion, POSIX_FADV_DONTNEED);
            }
        }
    }
    cleanup();
    memo.ok = ok && best_d > 0 && best_c > 0;
    memo.direct_bps = best_d;
    memo.cached_bps = best_c;
    direct_bps = best_d;
    cached_bps = best_c;
    return memo.ok;
}
#endif

/// #286/#577: whether the file tier reads its `read_bytes` unbuffered, beside `arena_bytes` of RAM copy still to be
/// taken.  Windows times probe reads too (experts_unbuffered); on Linux the same rule as its `cache_counts = false`
/// arm decides: whether the file cache could keep those bytes at all, from MemAvailable and the tightest cgroup
/// limit (host_available_memory).  STRATA_UNBUFFERED_LOAD=1 / 0 forces it either way, as on Windows.
bool file_tier_unbuffered(const std::vector<std::string>& paths, uint64_t arena_bytes, uint64_t read_bytes,
                          std::string& why) {
#if defined(_WIN32)
    return experts_unbuffered(paths, arena_bytes, why, /*cache_counts=*/false, read_bytes);
#elif defined(__linux__)
    (void) paths;
    if (const char* env = std::getenv("STRATA_UNBUFFERED_LOAD"); env != nullptr && env[0] != '\0') {
        why = std::string("STRATA_UNBUFFERED_LOAD=") + env;
        return env[0] != '0';
    }
    uint64_t avail = 0;
    if (!available_memory_bytes(avail)) {
        why = "the available RAM is unknown";
        return false;
    }
    // The room the file cache can really have (on by default; STRATA_FILE_TIER_HONEST=0 turns it off; an I/O-path change only).  available_memory_bytes credits the group's whole `file`
    // counter as reclaimable (cgroup_available_bytes), and on a RAM-budget config that credit includes pages the engine itself holds
    // (P2003, v31, 22 GiB RAM copy: the room read 18.7 GiB while the group had limit 36 GiB, current 24.8 GiB, i.e. 11 GiB left).  The re-check
    // after the copy then saw held >= 0.5, skipped the drive probe and switched the file tier to the cache: 2-3x slower prompts.  The
    // conversation cache's sampler (only the clean inactive file cache is credited) is the honest figure; the smaller of the two decides.
    // The operator cap (--memory-limit-mib) is NOT applied: it bounds the engine's own allocations, not the page cache (counting it sent IQ3_S
    // unbuffered and cut its decode 2-3x).
    if (const char* ho = std::getenv("STRATA_FILE_TIER_HONEST"); ho == nullptr || ho[0] != '0') {
        if (const auto honest = strata::core::sample_host_memory(strata::core::MemoryProbePaths{}, 0); honest && honest->available < avail) avail = honest->available;
    }
    // #1194: the experts read from the files are a skewed set: a cache holding a twentieth of them (at least 1.5 GiB)
    // serves most of the repeats, and beat the unbuffered reads at every room measured (it reads 2 to 7 times less from
    // the drive).  `avail` already has what this process and the cgroup hold taken off, so 1 GiB is left for the rest.
    // #1752 (KevinX8): ROCm queues are suspended while the kernel reclaims around the process's HMM-tracked arena
    // (#1691) on an MI50 (gfx906): the cached reads churn the page cache and reclaim unmaps the arena, so the gfx906
    // backend keeps the old room >= read_bytes rule.  Other HIP cards (gfx1201 measured: not affected) keep the new
    // rule; STRATA_FILE_CACHE_OLD_RULE=1 / 0 forces the old rule on / off on any Linux build.
    bool old_rule = false;
#if defined(STRATA_HIP_GFX906)
    old_rule = true;
#endif
    if (const char* r = std::getenv("STRATA_FILE_CACHE_OLD_RULE"); r != nullptr && r[0] != '\0') old_rule = r[0] != '0';
    const bool keepable = old_rule
        ? strata::platform::file_cache_keeps(avail, arena_bytes, read_bytes)
        : strata::platform::file_cache_keeps(avail, arena_bytes, read_bytes, 1ull << 30, 0.05, 3ull << 29);
    char msg[256];
    std::snprintf(msg, sizeof msg, "%.1f GiB available, %.1f GiB of it still to be taken by the RAM copy, %.1f GiB "
                  "of experts read from the files: the file cache %s keep the ones that come back",
                  (double) avail / (1ull << 30), (double) arena_bytes / (1ull << 30), (double) read_bytes / (1ull << 30),
                  keepable ? "can" : "cannot");
    why = msg;
    // #3237: the room rule says the cache can keep the experts that come back, but when it holds under half of the read
    // set, whether it pays depends on the drive: on a PCIe 5 NVMe (8 GB/s direct) the cached path read prompts at half
    // the speed and decoded 3-4x slower than unbuffered reads, on a 1.7-2.5 GB/s NVMe the cache decodes faster.  So time
    // both paths once at start and read unbuffered only when the drive is fast and serves direct reads clearly faster
    // (platform::file_tier_prefers_direct).  STRATA_FILE_TIER_PROBE=0 keeps the room rule alone.
    if (keepable && !old_rule && read_bytes > 0) {
        const char* pe = std::getenv("STRATA_FILE_TIER_PROBE");
        const uint64_t margin = 1ull << 30;
        const double room = (arena_bytes <= std::numeric_limits<uint64_t>::max() - margin &&
                             avail > arena_bytes + margin)
                                ? (double) (avail - arena_bytes - margin)
                                : 0.0;
        const double held = room / (double) read_bytes;
        if (!(pe != nullptr && pe[0] == '0') && held < 0.5) {
            double d = 0, c = 0;
            char pm[256];
            if (file_tier_probe(paths, d, c)) {
                const bool direct = strata::platform::file_tier_prefers_direct(held, d, c);
                std::snprintf(pm, sizeof pm, "; the cache holds %.0f%% of the read set, direct reads %.2f GB/s, cached-path reads "
                              "%.2f GB/s (%.2fx): %s", held * 100.0, d / 1e9, c / 1e9, d / c,
                              direct ? "the file tier reads unbuffered" : "the file cache stays");
                why += pm;
                return direct;
            }
            why += "; the drive probe could not run, the file cache stays";
        }
    }
    return !keepable;
#else
    (void) paths; (void) arena_bytes; (void) read_bytes;
    why = "through the file cache (no unbuffered reads on this platform)";
    return false;
#endif
}

}  // namespace

