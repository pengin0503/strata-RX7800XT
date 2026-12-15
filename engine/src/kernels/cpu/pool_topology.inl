// Split from engine/src/kernels/cpu/pool.cpp (Wave 17 modular split, <=55 KB per file).
namespace {
std::vector<int> g_pool_cores;   // --pool-cores: set once at start-up, before the pool exists
}  // namespace
void set_pool_cores(const std::vector<int>& cpus) { g_pool_cores = cpus; }
const std::vector<int>& pool_cores_setting() { return g_pool_cores; }

#if defined(__linux__)
namespace {
inline long read_sysfs_long(const char* path) noexcept {
    long v = -1;
    if (std::FILE* f = std::fopen(path, "r")) {
        if (std::fscanf(f, "%ld", &v) != 1) v = -1;
        std::fclose(f);
    }
    return v;
}

inline long read_cpu_topo_long(int cpu, const char* what) noexcept {
    if (cpu < 0 || cpu >= 4096 || what == nullptr) return -1;
    char path[96];
    const int n = std::snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/topology/%s", cpu, what);
    if (n < 0 || (size_t) n >= sizeof path) return -1;
    return read_sysfs_long(path);
}

constexpr int kSysfsTopoCacheMaxCpus = 256;

// Constant-initialized, lock-free sysfs topology cache (zero static constructors, 64B-aligned).
// Immutable per-CPU hardware attributes (package, core, NUMA node, hybrid PMU presence, cgroup quota)
// are read once instead of re-opening 64+ /sys and /proc files on every pool/topology query.
struct alignas(64) LinuxSysfsTopoCache {
    // Bit 63: populated; bits 31..61: (core_id + 1) or 0 if unknown; bits 0..30: (pkg_id + 1) or 0 if unknown.
    std::atomic<uint64_t> pkg_core[kSysfsTopoCacheMaxCpus]{};
    alignas(64) std::atomic<int> has_cpu_capacity{-1};   // -1 = unknown, 0 = absent, 1 = present
    std::atomic<int> has_hybrid_pmu{-1};                 // -1 = unknown, 0 = absent, 1 = present
    std::atomic<int> real_numa_nodes{0};                 // 0 = unknown, >= 1 = cached real /sys node count
    std::atomic<int> cgroup_quota_state{0};              // 0 = uninit, 1 = ready
    std::atomic<double> cgroup_quota_val{0.0};
    // 0 = uninit, 1 = unknown (-1), (node + 2) for real NUMA node >= 0 (only when STRATA_TEST_SYSFS_ROOT unset).
    alignas(64) std::atomic<int16_t> cpu_numa[kSysfsTopoCacheMaxCpus]{};
};
LinuxSysfsTopoCache g_sysfs_cache{};

inline void read_cpu_pkg_core_cached(int cpu, long& pkg_out, long& core_out) noexcept {
    if (cpu < 0 || cpu >= 4096) {
        pkg_out = -1;
        core_out = -1;
        return;
    }
    if (cpu < kSysfsTopoCacheMaxCpus) {
        const uint64_t cached = g_sysfs_cache.pkg_core[(size_t) cpu].load(std::memory_order_relaxed);
        if ((cached & (1ULL << 63)) != 0) {
            const uint64_t p_enc = cached & 0x7fffffffULL;
            const uint64_t c_enc = (cached >> 31) & 0x7fffffffULL;
            pkg_out = p_enc ? static_cast<long>(p_enc - 1ULL) : -1L;
            core_out = c_enc ? static_cast<long>(c_enc - 1ULL) : -1L;
            return;
        }
    }
    const long pkg = read_cpu_topo_long(cpu, "physical_package_id");
    const long core = read_cpu_topo_long(cpu, "core_id");
    if (cpu < kSysfsTopoCacheMaxCpus) {
        const uint64_t p_enc = (pkg >= 0 && pkg < 0x3fffffffL) ? static_cast<uint64_t>(pkg + 1) : 0ULL;
        const uint64_t c_enc = (core >= 0 && core < 0x3fffffffL) ? static_cast<uint64_t>(core + 1) : 0ULL;
        const uint64_t packed = (1ULL << 63) | (c_enc << 31) | p_enc;
        g_sysfs_cache.pkg_core[(size_t) cpu].store(packed, std::memory_order_relaxed);
    }
    pkg_out = pkg;
    core_out = core;
}

inline int real_numa_node_count() noexcept {
    const int cached = g_sysfs_cache.real_numa_nodes.load(std::memory_order_relaxed);
    if (cached > 0) return cached;
    const int n = (std::max)(1, numa_cpu_node_count_at("/sys/devices/system/node"));
    g_sysfs_cache.real_numa_nodes.store(n, std::memory_order_relaxed);
    return n;
}
}  // namespace
#endif

std::vector<LogicalCpuInfo> logical_cpu_layout() {
    std::vector<LogicalCpuInfo> out;
#if defined(_WIN32)
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    if (len == 0) return out;
    std::vector<char> buf(len);
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore, (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX) buf.data(), &len))
        return out;
    // a `start /affinity` or a job limit on a PC with one processor group: only those processors are the process's
    DWORD_PTR proc_mask = 0, sys_mask = 0;
    const bool limited = GetActiveProcessorGroupCount() == 1 && GetProcessAffinityMask(GetCurrentProcess(), &proc_mask, &sys_mask);
    long core = 0;
    const char* const end = buf.data() + len;
    for (const char* p = buf.data(); p < end;) {
        const auto* e = (const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*) p;
        if (e->Size == 0 || p + e->Size > end) break;
        if (e->Relationship == RelationProcessorCore) {
        for (WORD group = 0; group < e->Processor.GroupCount; ++group) {
            const GROUP_AFFINITY& g = e->Processor.GroupMask[group];
            for (int bit = 0; bit < 64; ++bit)
                if ((g.Mask & (KAFFINITY(1) << bit)) && (!limited || (proc_mask & (DWORD_PTR(1) << bit))))
                    out.push_back({(int) (g.Group * 64 + bit), core});
        }
        ++core;
        }
        p += e->Size;
    }
#elif defined(__linux__)
    std::vector<unsigned long> mask;
    std::vector<int> allowed;
    if (detail::get_thread_affinity(mask, &allowed) != 0) return out;
    out.reserve(allowed.size());
    for (int cpu : allowed) {
        if (cpu < 0 || cpu >= 4096) continue;
        long pkg = -1, core = -1;
        read_cpu_pkg_core_cached(cpu, pkg, core);
        out.push_back({cpu, pkg >= 0 && core >= 0 ? pkg * 1000000 + core : -1});
    }
#else
    for (unsigned i = 0; i < std::thread::hardware_concurrency(); ++i) out.push_back({(int) i, -1});
#endif
    return out;
}

static CpuTopology detect_cpu_topology_impl(bool skip_first, PoolAffinity affinity);

// The fields the default worker count needs (pool_plan.hpp): the logical processors the process may use, the CPU
// package of the host core and of every worker core, whether the OS told physical cores from SMT siblings, the
// container CPU quota.  On a multi-socket CPU (not hybrid) the host package comes first in `worker_cores`.
#if defined(_WIN32)
// #6523: map a Windows encoded logical CPU (group * 64 + bit) to its NUMA node across ALL processor groups.
static int cpu_numa_node_win(int cpu) {
    if (cpu < 0) return -1;
    static const std::vector<int> map = [] {
        std::vector<int> m;
        DWORD len = 0;
        GetLogicalProcessorInformationEx(RelationNumaNode, nullptr, &len);
        if (len == 0) return m;
        std::vector<char> buf(len);
        if (!GetLogicalProcessorInformationEx(RelationNumaNode,
                                              reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()),
                                              &len))
            return m;
        for (DWORD off = 0; off < len;) {
            const auto* e = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data() + off);
            if (e->Size == 0 || off + e->Size > len) break;
            if (e->Relationship == RelationNumaNode) {
                const int node = (int) e->NumaNode.NodeNumber;
                const GROUP_AFFINITY& g = e->NumaNode.GroupMask;
                const int base = (int) g.Group * 64;
                if (g.Mask != 0 && base + 64 > (int) m.size()) m.resize((size_t) (base + 64), -1);
                for (int bit = 0; bit < 64; ++bit)
                    if (g.Mask & (KAFFINITY(1) << bit)) m[(size_t) (base + bit)] = node;
            }
            off += e->Size;
        }
        return m;
    }();
    return cpu < (int) map.size() ? map[(size_t) cpu] : -1;
}
#endif

static void fill_plan_fields(CpuTopology& topo, bool skip_first) {
    topo.cpu_quota = container_cpu_quota();
    topo.worker_package.assign(topo.worker_cores.size(), -1);
#if defined(_WIN32)
    topo.logical = (int) GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
    // #6523: populate NUMA node / package per physical core across all processor groups so multi-socket servers
    // (>64 logical CPUs) plan workers across both sockets instead of collapsing into a single group.
    bool known = !topo.worker_cores.empty() || topo.host_core >= 0;
    if (topo.host_core >= 0) {
        topo.host_package = cpu_numa_node_win(topo.host_core);
        if (topo.host_package < 0) known = false;
    }
    for (size_t i = 0; i < topo.worker_cores.size(); ++i) {
        topo.worker_package[i] = cpu_numa_node_win(topo.worker_cores[i]);
        if (topo.worker_package[i] < 0) known = false;
    }
    if (known && skip_first && !topo.is_hybrid && topo.host_core >= 0 && topo.host_package >= 0) {
        std::vector<size_t> order(topo.worker_cores.size());
        for (size_t i = 0; i < order.size(); ++i) order[i] = i;
        std::stable_partition(order.begin(), order.end(),
                              [&](size_t i) { return topo.worker_package[i] == topo.host_package; });
        std::vector<int> cores, pkgs;
        for (size_t i : order) { cores.push_back(topo.worker_cores[i]); pkgs.push_back(topo.worker_package[i]); }
        topo.worker_cores = std::move(cores);
        topo.worker_package = std::move(pkgs);
    }
    return;
#elif defined(__APPLE__)
    (void) skip_first;
    topo.logical = (int) std::thread::hardware_concurrency();
    return;   // no SMT on Apple silicon and no sysfs: the cores are the processors
#else
    std::vector<unsigned long> mask;
    std::vector<int> allowed;
    topo.logical = detail::get_thread_affinity(mask, &allowed) == 0 ? (int) allowed.size()
                                                                     : (int) std::thread::hardware_concurrency();
    bool known = !topo.worker_cores.empty() || topo.host_core >= 0;
    auto pkg_of = [&](int cpu) {
        long pkg = -1, core = -1;
        read_cpu_pkg_core_cached(cpu, pkg, core);
        if (pkg < 0 || core < 0) known = false;
        return (int) pkg;
    };
    if (topo.host_core >= 0) topo.host_package = pkg_of(topo.host_core);
    bool all_local = true;
    for (size_t i = 0; i < topo.worker_cores.size(); ++i) {
        const int p = pkg_of(topo.worker_cores[i]);
        topo.worker_package[i] = p;
        if (p != topo.host_package) all_local = false;
    }
    topo.layout_known = known;
    if (!known || all_local) return;   // single-socket / single-CCD (e.g. Ryzen 7 9700X): already local
    if (skip_first && !topo.is_hybrid && topo.host_core >= 0 && topo.host_package >= 0) {
        // the host socket first (stable inside each socket): the default workers are the local ones
        std::vector<size_t> order(topo.worker_cores.size());
        for (size_t i = 0; i < order.size(); ++i) order[i] = i;
        std::stable_partition(order.begin(), order.end(),
                              [&](size_t i) { return topo.worker_package[i] == topo.host_package; });
        std::vector<int> cores, pkgs;
        cores.reserve(order.size());
        pkgs.reserve(order.size());
        for (size_t i : order) { cores.push_back(topo.worker_cores[i]); pkgs.push_back(topo.worker_package[i]); }
        topo.worker_cores = std::move(cores);
        topo.worker_package = std::move(pkgs);
    }
#endif
}

CpuTopology detect_cpu_topology(bool skip_first, PoolAffinity affinity) {
    CpuTopology topo = detect_cpu_topology_impl(skip_first, affinity);
    // --host-core last: the host takes the last core, the workers the others (the first included)
    if (skip_first && host_core_setting() == HostCore::Last && !topo.is_hybrid && topo.host_core >= 0 &&
        !topo.worker_cores.empty()) {
        const int last = topo.worker_cores.back();
        topo.worker_cores.pop_back();
        topo.worker_cores.insert(topo.worker_cores.begin(), topo.host_core);
        topo.host_core = last;
    }
    // --host-core sibling: the host on its core's other hardware thread; the first logical processor stays to the
    // interrupts and to nothing else (a worker on it would share the host's core)
    if (skip_first && host_core_setting() == HostCore::Sibling && topo.host_sibling >= 0) {
        topo.worker_cores.erase(std::remove(topo.worker_cores.begin(), topo.worker_cores.end(), topo.host_sibling),
                                topo.worker_cores.end());
        topo.host_core = topo.host_sibling;
    }
    fill_plan_fields(topo, skip_first);
    return topo;
}

double container_cpu_quota() {
#if defined(__linux__)
    if (g_sysfs_cache.cgroup_quota_state.load(std::memory_order_acquire) == 1) {
        return g_sysfs_cache.cgroup_quota_val.load(std::memory_order_relaxed);
    }
    // the smallest cgroup CPU quota from this process's group up to the mount's root (cgroup v2 cpu.max, v1 cfs quota); see cgroup_cpu.hpp
    std::string self;
    if (std::FILE* f = std::fopen("/proc/self/cgroup", "r")) {
        char buf[512];
        size_t n;
        while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) self.append(buf, n);
        std::fclose(f);
    }
    const double quota = cgroup_cpu_quota_at("/sys/fs/cgroup", self);
    g_sysfs_cache.cgroup_quota_val.store(quota, std::memory_order_relaxed);
    g_sysfs_cache.cgroup_quota_state.store(1, std::memory_order_release);
    return quota;
#else
    return 0.0;
#endif
}

PoolPlanInput pool_plan_input(const CpuTopology& topo) {
    PoolPlanInput in;
    in.logical = topo.logical > 0 ? topo.logical : (int) std::thread::hardware_concurrency();
    in.cpu_quota = topo.cpu_quota;
    if (topo.is_hybrid) { in.p_cores = topo.p_cores; in.e_cores = topo.e_cores; }
    if (!topo.layout_known) return in;   // cores_per_package stays empty
    // the cores per package, the host package first; the host core counts in its package
    std::vector<std::pair<int, int>> counts;   // (package, cores)
    counts.reserve(4);
    auto add = [&](int pkg) {
        for (auto& c : counts)
            if (c.first == pkg) { ++c.second; return; }
        counts.emplace_back(pkg, 1);
    };
    if (topo.host_core >= 0) add(topo.host_package);   // host package is always first in counts
    for (size_t i = 0; i < topo.worker_cores.size(); ++i)
        add(i < topo.worker_package.size() ? topo.worker_package[i] : -1);
    for (const auto& c : counts) in.cores_per_package.push_back(c.second);
    return in;
}

int planned_host_core(PoolAffinity affinity) { return detect_cpu_topology(true, affinity).host_core; }

static CpuTopology detect_cpu_topology_impl(bool skip_first, PoolAffinity affinity) {
    CpuTopology topo;
#if defined(_WIN32)
    // Ask the OS rather than assuming a layout.  `hardware_concurrency()` returns LOGICAL processors, and on
    // every SMT machine half of them are siblings - pinning one worker to each of the first N would put two
    // workers on each physical core and halve the bandwidth the expert kernel is bound by.
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    if (len == 0) {
        // Preserve group identity even when detailed core topology is unavailable.
        const WORD groups = GetActiveProcessorGroupCount();
        for (WORD group = 0; group < groups; ++group) {
            const DWORD count = GetActiveProcessorCount(group);
            if (count == 0 || count == (DWORD) -1 || count > 64) continue;
            for (DWORD i = 0; i < count; ++i) topo.worker_cores.push_back((int) group * 64 + (int) i);
        }
        if (skip_first && !topo.worker_cores.empty()) {
            topo.host_core = topo.worker_cores.front();
            topo.worker_cores.erase(topo.worker_cores.begin());
        }
        // The OS did not say which logical processors share a core, and every one is listed as a core above: the default
        // worker count must not count them as cores (30 workers on a 16c/32t PC would sit two to a core).  With the layout
        // unknown the plan takes half the logical processors (pool_plan.hpp), as on Linux without sysfs.
        topo.layout_known = false;
        return topo;
    }
    std::vector<char> buf(len);
    if (GetLogicalProcessorInformationEx(RelationProcessorCore,
                                         (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX) buf.data(), &len)) {
        const char* p = buf.data();
        const char* end = p + len;
        struct CoreDesc {
            uint8_t efficiency = 0;
            bool has_smt = false;
            std::vector<int> lps;
        };
        std::vector<CoreDesc> descs;
        while (p < end) {
            const auto* e = (const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*) p;
            if (e->Size == 0 || p + e->Size > end) break;
            if (e->Relationship == RelationProcessorCore) {
                CoreDesc cd;
                cd.efficiency = e->Processor.EfficiencyClass;
                cd.has_smt = (e->Processor.Flags & LTP_PC_SMT) != 0;
                for (WORD group = 0; group < e->Processor.GroupCount; ++group) {
                    const GROUP_AFFINITY& g = e->Processor.GroupMask[group];
                    for (int bit = 0; bit < 64; ++bit) {
                        if (g.Mask & (KAFFINITY(1) << bit)) {
                            cd.lps.push_back((int) (g.Group * 64 + bit));
                        }
                    }
                }
                if (!cd.lps.empty()) {
                    descs.push_back(std::move(cd));
                }
            }
            p += e->Size;
        }

        uint8_t min_eff = 255, max_eff = 0;
        for (const auto& c : descs) {
            min_eff = (std::min)(min_eff, c.efficiency);
            max_eff = (std::max)(max_eff, c.efficiency);
        }

        topo.is_hybrid = (max_eff > min_eff);
        if (topo.is_hybrid) {
            for (const auto& c : descs) {
                if (c.efficiency == max_eff) {
                    topo.p_cores++;
                    topo.p_threads += (int) c.lps.size();
                } else {
                    topo.e_cores++;
                }
            }
        } else {
            topo.p_cores = (int) descs.size();
            for (const auto& c : descs) topo.p_threads += (int) c.lps.size();
        }

        if (affinity == PoolAffinity::All || !topo.is_hybrid) {
            // #642 (from Hardin22's fork): on a hybrid CPU the P-cores first (the host takes the first of them), so a
            // pool smaller than the core count (setup's --pool-workers for a hybrid CPU) runs on the P-cores and the
            // first E-cores rather than on whatever the OS numbered first.  All cores alike: the order is unchanged.
            if (topo.is_hybrid)
                std::stable_sort(descs.begin(), descs.end(),
                                 [](const CoreDesc& x, const CoreDesc& y) { return x.efficiency > y.efficiency; });
            for (const auto& c : descs) topo.worker_cores.push_back(c.lps[0]);
            if (skip_first && !topo.worker_cores.empty()) {
                topo.host_core = topo.worker_cores.front();
                topo.worker_cores.erase(topo.worker_cores.begin());
                if (descs.front().lps.size() > 1) topo.host_sibling = descs.front().lps[1];
            }
            return topo;
        }

        // Hybrid CPU with Auto or PCores affinity:
        // Prioritize Performance cores:
        // 1. Primary logical processor of each P-core (avoids SMT resource contention)
        // 2. SMT sibling logical processors of P-cores
        // 3. E-cores (only as overflow in Auto mode)
        std::vector<int> p_primaries;
        std::vector<int> p_siblings;
        std::vector<int> e_cores;

        for (const auto& c : descs) {
            if (c.efficiency == max_eff) {
                p_primaries.push_back(c.lps[0]);
                for (size_t s = 1; s < c.lps.size(); ++s) {
                    p_siblings.push_back(c.lps[s]);
                }
            } else {
                for (int lp : c.lps) e_cores.push_back(lp);
            }
        }

        if (skip_first && !p_primaries.empty()) {
            topo.host_core = p_primaries.front();
            p_primaries.erase(p_primaries.begin());
            for (const auto& c : descs)
                if (c.lps[0] == topo.host_core) {
                    if (c.lps.size() > 1) topo.host_sibling = c.lps[1];
                    break;
                }
        }

        for (int cpu : p_primaries) topo.worker_cores.push_back(cpu);
        for (int cpu : p_siblings) topo.worker_cores.push_back(cpu);
        if (affinity != PoolAffinity::PCores) {
            for (int cpu : e_cores) topo.worker_cores.push_back(cpu);
        }
        return topo;
    }
#else
    // The logical CPUs this process may run on, ONE PER PHYSICAL CORE (issue #40): SMT siblings share a core's
    // load/store bandwidth, so a worker on each would put two workers on one core, as the Windows branch above
    // explains.  sysfs names each CPU's (package, core); the first allowed CPU of each pair is kept, so a taskset
    // that leaves out the first sibling still gets its core.  Without sysfs every allowed CPU counts, as before.
    bool probe_capacity = g_sysfs_cache.has_cpu_capacity.load(std::memory_order_relaxed) != 0;
    auto cap_read = [&](int cpu) -> long {
        if (!probe_capacity || cpu < 0 || cpu >= 4096) return -1;
        char path[96];
        const int n = std::snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/cpu_capacity", cpu);
        if (n < 0 || (size_t) n >= sizeof path) return -1;
        const long v = read_sysfs_long(path);
        if (v < 0) {
            probe_capacity = false;   // x86_64 AMD Zen 5 has no cpu_capacity sysfs file
            g_sysfs_cache.has_cpu_capacity.store(0, std::memory_order_relaxed);
        } else {
            g_sysfs_cache.has_cpu_capacity.store(1, std::memory_order_relaxed);
        }
        return v;
    };

    // #798: a cpulist ("0-7,16") of one of the hybrid PMU's CPU sets: /sys/devices/cpu_core/cpus and cpu_atom/cpus
    auto cpulist_read = [](const char* path, std::vector<int>& out) -> bool {
        std::FILE* f = std::fopen(path, "r");
        if (!f) return false;
        char text[1024] = {0};
        const size_t n = std::fread(text, 1, sizeof text - 1, f);
        std::fclose(f);
        text[n] = '\0';
        const char* p = text;
        while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') ++p;
        while (*p) {
            char* end = nullptr;
            const long lo = std::strtol(p, &end, 10);
            if (end == p) break;
            long hi = lo;
            if (*end == '-') {
                p = end + 1;
                hi = std::strtol(p, &end, 10);
                if (end == p) break;
            }
            if (lo >= 0 && hi >= lo && lo < 4096) {
                for (long c = lo; c <= hi && c < 4096; ++c) out.push_back((int) c);
            }
            p = end;
            while (*p == ',' || *p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') ++p;
        }
        return !out.empty();
    };

    std::vector<int> allowed;
    std::vector<unsigned long> allowed_mask;
    if (detail::get_thread_affinity(allowed_mask, &allowed) != 0) {
        for (unsigned i = 0; i < std::thread::hardware_concurrency(); ++i) allowed.push_back((int) i);
    }
    if (detail::is_zen5_single_ccd_8c16t()) {
        // Ensure physical-core-first ordering on 8C/16T Zen 5 even if sysfs core_id is unavailable or interleaved.
        allowed = detail::zen5_physical_core_order(allowed);
    }

    struct CoreLinux {
        int cpu = -1;
        long pkg = -1;
        long core = -1;
        long cap = -1;
        bool is_sibling = false;
    };
    std::vector<CoreLinux> all_cpus;
    std::vector<std::pair<long, long>> seen_phys;
    all_cpus.reserve(allowed.size());
    seen_phys.reserve(allowed.size());
    long max_cap = 0;

    for (int cpu : allowed) {
        if (cpu < 0 || cpu >= 4096) continue;
        CoreLinux cl;
        cl.cpu = cpu;
        read_cpu_pkg_core_cached(cpu, cl.pkg, cl.core);
        cl.cap = cap_read(cpu);
        if (cl.cap > 0) {
            max_cap = (std::max)(max_cap, cl.cap);
        }
        if (cl.pkg >= 0 && cl.core >= 0) {
            const std::pair<long, long> key{cl.pkg, cl.core};
            if (std::find(seen_phys.begin(), seen_phys.end(), key) != seen_phys.end()) {
                cl.is_sibling = true;
            } else {
                seen_phys.push_back(key);
            }
        }
        all_cpus.push_back(cl);
    }

    // #798: which CPUs are E-cores.  Intel's hybrid PMU lists them (cpu_atom/cpus beside cpu_core/cpus); without it a
    // CPU is an E-core when its capacity is under 90% of the largest.  Turbo Boost Max 3.0 gives the "favored"
    // P-cores a slightly higher capacity (1024 against 1012 on a Core Ultra 7 270K Plus): "capacity == the maximum"
    // counted 2 of its 8 P-cores and started 1 pool worker.
    // #3262: Meteor Lake and Arrow Lake-H list their LP-E cores (SoC tile, no L3, ~2.5 GHz) in a third set,
    // /sys/devices/cpu_lowpower/cpus, that is in neither of the other two; they are E-cores too (and sort last).
    std::vector<int> pmu_core, pmu_atom, pmu_lowpower;
    int pmu_cached = g_sysfs_cache.has_hybrid_pmu.load(std::memory_order_relaxed);
    if (pmu_cached < 0) {
        pmu_cached = access("/sys/devices/cpu_core/cpus", F_OK) == 0 ? 1 : 0;
        g_sysfs_cache.has_hybrid_pmu.store(pmu_cached, std::memory_order_relaxed);
    }
    const bool has_hybrid_pmu = pmu_cached != 0;
    const bool pmu = has_hybrid_pmu &&
                     cpulist_read("/sys/devices/cpu_core/cpus", pmu_core) &&
                     cpulist_read("/sys/devices/cpu_atom/cpus", pmu_atom);
    if (has_hybrid_pmu) cpulist_read("/sys/devices/cpu_lowpower/cpus", pmu_lowpower);
    auto is_e = [&](const CoreLinux& cl) {
        return hybrid_cpu_is_efficiency(cl.cpu, cl.cap, max_cap, pmu, pmu_core, pmu_atom, pmu_lowpower);
    };
    bool any_e = false, any_p = false;
    for (const auto& cl : all_cpus) (is_e(cl) ? any_e : any_p) = true;
    topo.is_hybrid = any_e && any_p;
    if (topo.is_hybrid) {
        for (const auto& cl : all_cpus) {
            if (!is_e(cl)) {
                if (!cl.is_sibling) topo.p_cores++;
                topo.p_threads++;
            } else {
                if (!cl.is_sibling) topo.e_cores++;
            }
        }
    } else {
        topo.p_cores = (int) seen_phys.size();
        topo.p_threads = (int) all_cpus.size();
    }

    // the host core's SMT sibling, an allowed CPU of the same (package, core) (--host-core sibling)
    auto sibling_of = [&](int cpu) {
        for (const auto& h : all_cpus)
            if (h.cpu == cpu && h.pkg >= 0 && h.core >= 0)
                for (const auto& cl : all_cpus)
                    if (cl.cpu != cpu && cl.pkg == h.pkg && cl.core == h.core) return cl.cpu;
        return -1;
    };

    if (affinity == PoolAffinity::All || !topo.is_hybrid) {
        if (topo.is_hybrid)   // #642: the P-cores first (see the Windows branch)
            std::stable_sort(all_cpus.begin(), all_cpus.end(),
                             [&](const CoreLinux& x, const CoreLinux& y) {
                                 return is_e(x) != is_e(y) ? !is_e(x) : x.cap > y.cap;
                             });
        topo.worker_cores.reserve(seen_phys.empty() ? all_cpus.size() : seen_phys.size());
        for (const auto& cl : all_cpus) {
            if (!cl.is_sibling) topo.worker_cores.push_back(cl.cpu);
        }
        if (skip_first && !topo.worker_cores.empty()) {
            topo.host_core = topo.worker_cores.front();
            topo.worker_cores.erase(topo.worker_cores.begin());
            topo.host_sibling = sibling_of(topo.host_core);
        }
        return topo;
    }

    // Hybrid CPU on Linux:
    std::vector<int> p_primaries;
    std::vector<int> p_siblings;
    std::vector<int> e_cores;

    for (const auto& cl : all_cpus) {
        if (!is_e(cl)) {
            if (!cl.is_sibling) p_primaries.push_back(cl.cpu);
            else p_siblings.push_back(cl.cpu);
        } else {
            e_cores.push_back(cl.cpu);
        }
    }

    if (skip_first && !p_primaries.empty()) {
        topo.host_core = p_primaries.front();
        p_primaries.erase(p_primaries.begin());
        topo.host_sibling = sibling_of(topo.host_core);
    }

    for (int cpu : p_primaries) topo.worker_cores.push_back(cpu);
    for (int cpu : p_siblings) topo.worker_cores.push_back(cpu);
    if (affinity != PoolAffinity::PCores) {
        for (int cpu : e_cores) topo.worker_cores.push_back(cpu);
    }
    return topo;
#endif
    return topo;
}

std::vector<int> physical_cores(bool skip_first, PoolAffinity affinity) {
    return detect_cpu_topology(skip_first, affinity).worker_cores;
}

namespace {

bool pin_this_thread(int core, [[maybe_unused]] int worker = -1) {
    if (core < 0) return false;
#if defined(_WIN32)
    return detail::set_thread_group_affinity(core, worker);
#else
    const int error = detail::pin_thread_to_cpu(core);
    if (error != 0)
        std::fprintf(stderr, "strata cpu pool: affinity for worker %d (CPU %d) failed: %d; previous affinity kept\n",
                     worker, core, error);
    return error == 0;
#endif
}

#if defined(__linux__)
// The NUMA node of a logical CPU (sysfs), or -1.
// Single-NUMA fast path (Ryzen 7 9700X): when STRATA_TEST_SYSFS_ROOT is unset and only node0 exists,
// avoid up to 64 access() syscalls per logical CPU.
int cpu_numa_node(int cpu) {
    if (cpu < 0 || cpu >= 4096) return -1;
    const char* test_root = std::getenv("STRATA_TEST_SYSFS_ROOT");
    const bool has_test_root = test_root != nullptr && *test_root != '\0';
    if (!has_test_root) {
        if (real_numa_node_count() == 1) return 0;
        if (cpu < kSysfsTopoCacheMaxCpus) {
            const int16_t cached = g_sysfs_cache.cpu_numa[(size_t) cpu].load(std::memory_order_relaxed);
            if (cached != 0) return static_cast<int>(cached) - 2;
        }
    }
    const char* root = has_test_root ? test_root : "/sys";
    char path[512];
    int found = -1;
    for (int node = 0; node < 64; ++node) {
        const int n = std::snprintf(path, sizeof path, "%s/devices/system/cpu/cpu%d/node%d", root, cpu, node);
        if (n < 0 || (size_t) n >= sizeof path) return -1;
        if (access(path, F_OK) == 0) {
            found = node;
            break;
        }
    }
    if (!has_test_root && cpu < kSysfsTopoCacheMaxCpus) {
        g_sysfs_cache.cpu_numa[(size_t) cpu].store(static_cast<int16_t>(found + 2), std::memory_order_relaxed);
    }
    return found;
}
#endif

// The NUMA nodes with CPUs this machine has (0.2.2: the split is tried by itself from 2 on).  Linux: the sysfs node folder
// (numa_pool.hpp); Windows: GetNumaHighestNodeNumber; any other system, or a sandbox that hides the folder: 1.
int numa_node_count() {
#if defined(__linux__)
    const char* test_root = std::getenv("STRATA_TEST_SYSFS_ROOT");
    if (test_root == nullptr || *test_root == '\0') return real_numa_node_count();
    return (std::max)(1, numa_cpu_node_count_at(std::string(test_root) + "/devices/system/node"));
#elif defined(_WIN32)
    ULONG highest = 0;
    return GetNumaHighestNodeNumber(&highest) ? (int) highest + 1 : 1;
#else
    return 1;
#endif
}

// The real-node split for threads on `thread_core` (numa_pool.hpp).  On Linux it runs whenever >=2 nodes exist;
// on Windows (#6523/#6554) it runs across processor groups when STRATA_NUMA_ARENA=1 or explicit STRATA_NUMA_SPLIT=1.
NumaSplitDecision decide_real_numa_split([[maybe_unused]] const std::vector<int>& thread_core, [[maybe_unused]] int n_workers,
                                         [[maybe_unused]] bool pinned) {
#if defined(__linux__)
    // the expert source's own reading of it (expert_source.cpp): exactly "1"
    const char* rotate = std::getenv("STRATA_EXCHANGE_ROTATE");
    return decide_numa_split(thread_core, n_workers, pinned, rotate != nullptr && std::strcmp(rotate, "1") == 0, cpu_numa_node);
#elif defined(_WIN32)
    const char* arena = std::getenv("STRATA_NUMA_ARENA");
    const char* split = std::getenv("STRATA_NUMA_SPLIT");
    const bool win_numa_opt = (arena != nullptr && arena[0] == '1') || (split != nullptr && std::strcmp(split, "1") == 0);
    if (!win_numa_opt) {
        NumaSplitDecision d;
        d.why = "on Windows, set STRATA_NUMA_ARENA=1 (or STRATA_NUMA_SPLIT=1) to enable multi-node pool split";
        return d;
    }
    const char* rotate = std::getenv("STRATA_EXCHANGE_ROTATE");
    return decide_numa_split(thread_core, n_workers, pinned, rotate != nullptr && std::strcmp(rotate, "1") == 0, cpu_numa_node_win);
#else
    NumaSplitDecision d;
    d.why = "the split needs Linux or Windows";
    return d;
#endif
}

}  // namespace

ThreadAffinity pin_current_thread(int core) {
    if (core < 0) return {};
#if defined(_WIN32)
    ThreadAffinity previous;
    ULONG target = 0;
    if (!detail::get_thread_cpu_sets(previous.cpu_sets) || !detail::cpu_set_for_core(core, target) ||
        !SetThreadSelectedCpuSets(GetCurrentThread(), &target, 1)) {
        std::fprintf(stderr, "strata cpu pool: host CPU Set selection for processor %d failed: %lu; previous placement kept\n",
                     core, (unsigned long) GetLastError());
        return {};
    }
    previous.valid = true;
    return previous;
#else
    ThreadAffinity previous;
    int error = detail::get_thread_affinity(previous.mask);
    if (error == 0) error = detail::pin_thread_to_cpu(core);
    if (error != 0) {
        std::fprintf(stderr, "strata cpu pool: host affinity for CPU %d failed: %d; previous affinity kept\n", core, error);
        return {};
    }
    previous.valid = true;
    return previous;
#endif
}

void restore_thread_affinity(const ThreadAffinity& previous) {
    if (!previous.valid) return;
#if defined(_WIN32)
    // Clearing an originally empty selection restores process-default/all-group eligibility without
    // turning the caller's implicit Windows 11 affinity into an explicit single-group hard mask.
    if (!SetThreadSelectedCpuSets(GetCurrentThread(), previous.cpu_sets.empty() ? nullptr : previous.cpu_sets.data(),
                                 (ULONG) previous.cpu_sets.size()))
        std::fprintf(stderr, "strata cpu pool: host CPU Set restoration failed: %lu\n",
                     (unsigned long) GetLastError());
#else
    const int error = detail::set_thread_affinity(previous.mask);
    if (error != 0)
        std::fprintf(stderr, "strata cpu pool: host affinity restoration failed: %d\n", error);
#endif
}

namespace {
alignas(64) std::atomic<const ExpertPool*> g_diag_pool{nullptr};
alignas(64) std::atomic<int> g_diag_pool_enabled{-1};
void diag_active_pool(std::FILE* f) {
    if (const ExpertPool* p = g_diag_pool.load(std::memory_order_acquire)) p->diag(f);
}
int64_t now_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}
int64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}
// STRATA_DIAG_POOL=1: time the parts of run_split_multi_native (measuring build only); cached lock-free.
bool diag_pool_on() noexcept {
    const int cached = g_diag_pool_enabled.load(std::memory_order_relaxed);
    if (cached >= 0) return cached != 0;
    const char* v = std::getenv("STRATA_DIAG_POOL");
    const int resolved = (v != nullptr && v[0] == '1' && v[1] == '\0') ? 1 : 0;
    g_diag_pool_enabled.store(resolved, std::memory_order_relaxed);
    return resolved != 0;
}
// CBA: one plain global, written by the constructor and destructor of the pool that owns it; fine while pools are
// built and destroyed on one thread (generate's measure pools, then the main one), an atomic owner if that changes.
alignas(64) NumaSplitPlan g_numa_plan;
const ExpertPool* g_numa_owner = nullptr;
}  // namespace

const NumaSplitPlan& active_numa_split() { return g_numa_plan; }

void ExpertPool::diag(std::FILE* f) const {
    const uint64_t h = head_.load();
    uint32_t batch = (uint32_t) (h >> 32), claimed = (uint32_t) h & 0xffffu, total = (uint32_t) (h >> 16) & 0xffffu,
             done = done_.load();
    // CBA: this summed-slices branch is never run by a test (it needs a diag call mid-phase), it is a trivial sum, a mid-phase
    // diag test if it ever misreports
    if (numa_n_ > 0 && mode_ >= 5) {   // a split native batch never writes head_/done_: the slices' sums instead
        claimed = total = done = 0;
        for (int k = 0; k < numa_n_; ++k) {
            const uint64_t sh = nsync_[(size_t) k].head.load();
            batch = (uint32_t) (sh >> 32);   // every slice head carries the batch's epoch
            claimed += (uint32_t) sh & 0xffffu;
            total += (uint32_t) (sh >> 16) & 0xffffu;
            done += nsync_[(size_t) k].done.load();
        }
    }
    std::fprintf(f, "  expert pool: epoch %u, batch epoch %u: %u of %u jobs claimed, %u done; %u of %d workers parked, "
                    "%u sleeping; mode %d\n", epoch_.load(), batch, claimed, total, done, parked_count(), n_,
                 sleepers_.load(), mode_);
    if (numa_n_ > 0) std::fprintf(f, "  expert pool NUMA slices:%s\n", numa_counters().c_str());
    std::fprintf(f, "  expert pool threads:");
    for (int i = 0; i < n_; ++i) {
        const int32_t s = wstate_[(size_t) i].state.load();
        if (s == kParked) std::fprintf(f, " w%d=parked", i);
        else if (s == kSleeping) std::fprintf(f, " w%d=sleeping", i);
        else if (s == kBetween) std::fprintf(f, " w%d=draining", i);
        else std::fprintf(f, " w%d=job%d", i, s);
    }
    const int32_t hs = hstate_.load();
    const char* hn = hs == kIdle ? "idle" : hs == kWaitParked ? "waiting for the workers to park"
                   : hs == kWaitDone ? "waiting for the jobs to finish" : "running a job";
    std::fprintf(f, "; host %s", hn);
    if (hs >= 0) std::fprintf(f, " %d", hs);
    std::fprintf(f, " for %lld ms\n", (long long) (now_ms() - hstate_ms_.load()));
}
