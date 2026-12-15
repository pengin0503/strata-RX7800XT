// src/kernels/cpu/pool.cpp - P2.S3: the CPU expert pool.  Read pool.hpp first; it explains the protocol.
#include "strata/kernels/cpu/pool.hpp"
#include "strata/core/progress.hpp"
#include "strata/platform/aux_cpus.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/numa_pool.hpp"
#include "strata/kernels/cpu/cgroup_cpu.hpp"
#include "strata/kernels/cpu/kq_avx2.hpp"
#include "strata/kernels/zen5_expert_fastpath.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <chrono>
#include "strata/platform/cpu_relax.hpp"
#if defined(_MSC_VER)
#include <intrin.h>   // __cpuidex, __rdtsc (STRATA_POOL_UMWAIT)
#endif

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include "pool_affinity_win.hpp"
#else
#include <pthread.h>
#include <sched.h>
#include <unistd.h>
#if defined(__linux__)
#include <climits>
#include <linux/futex.h>
#include <sys/syscall.h>
#endif
#include "pool_affinity_linux.hpp"
#endif

namespace strata::kernels::cpu {

namespace {
// STRATA_POOL_UMWAIT=<TSC cycles> (experimental, x86 WAITPKG only): a parked worker waits with UMONITOR/UMWAIT on the
// epoch's cache line instead of spinning on _mm_pause.  It wakes when the host publishes (a write to that line) or
// after the cycles, in the light C0.1 state; on a laptop the CPU then gives back the power the spin took, which the
// GPU's share of the budget gets.  0 or unset (or no WAITPKG): the spin, unchanged.  STRATA_POOL_UMWAIT_C02=1: the
// deeper C0.2 state (slower wake).  MSVC x64 only for now (the intrinsics need no target flag there); other builds spin.
bool parse_nonneg_long(const char* e, long& out, long max_val) noexcept {
    if (e == nullptr || *e == '\0') return false;
    char* end = nullptr;
    errno = 0;
    const long v = std::strtol(e, &end, 10);
    if (end == e || *end != '\0' || v < 0) return false;
    if (errno == ERANGE || v > max_val) {
        out = max_val;
        return true;
    }
    out = v;
    return true;
}

[[maybe_unused]] bool parse_nonneg_ll(const char* e, long long& out) noexcept {
    if (e == nullptr || *e == '\0') return false;
    char* end = nullptr;
    errno = 0;
    const long long v = std::strtoll(e, &end, 10);
    if (end == e || *end != '\0' || v < 0 || errno == ERANGE) return false;
    out = v;
    return true;
}

std::chrono::microseconds dynamic_pool_spin_us(std::chrono::microseconds fallback) noexcept {
    long v = 0;
    if (parse_nonneg_long(std::getenv("STRATA_CPU_POOL_SPIN_US"), v, 60000000L)) {
        return std::chrono::microseconds(v);
    }
    if (parse_nonneg_long(std::getenv("STRATA_POOL_SPIN_US"), v, 60000000L)) {
        return std::chrono::microseconds(v);
    }
    return fallback;
}

// Lock-free, constant-initialized env cache isolated on its own cache line (zero static constructors,
// zero false sharing with g_host_core / pool atomics).
struct alignas(64) PoolEnvCache {
    std::atomic<int> zen5_adaptive_spin{-1};
    std::atomic<int> zen5_fast_pool{-1};
    std::atomic<int> zen5_phys_cap{-1};
    std::atomic<int> zen5_l2_tile_blocking{-1};
    std::atomic<int> zen5_roofline_opt{-1};
    std::atomic<int> umwait_state_val{-1};
    std::atomic<int64_t> umwait_cycles_val{-1};
    std::atomic<int64_t> umwait_escalate_val{-1};
};
PoolEnvCache g_env_cache{};

[[maybe_unused]] uint64_t umwait_cycles() noexcept {
    const int64_t cached = g_env_cache.umwait_cycles_val.load(std::memory_order_relaxed);
    if (cached >= 0) return static_cast<uint64_t>(cached);
    int64_t resolved = 0;
#if defined(_MSC_VER) && defined(_M_X64) && !defined(__clang__)   // MSVC proper: clang-cl (the Windows HIP build) has no WAITPKG intrinsics by default
    long long v = 0;
    if (parse_nonneg_ll(std::getenv("STRATA_POOL_UMWAIT"), v) && v > 0) {
        int r[4] = {0, 0, 0, 0};
        __cpuidex(r, 7, 0);
        if (((r[2] >> 5) & 1) != 0) resolved = static_cast<int64_t>(v);
    }
#endif
    g_env_cache.umwait_cycles_val.store(resolved, std::memory_order_relaxed);
    return static_cast<uint64_t>(resolved);
}
[[maybe_unused]] unsigned umwait_state() noexcept {
    const int cached = g_env_cache.umwait_state_val.load(std::memory_order_relaxed);
    if (cached >= 0) return static_cast<unsigned>(cached);
    const char* e = std::getenv("STRATA_POOL_UMWAIT_C02");
    const int resolved = (e != nullptr && e[0] == '1' && e[1] == '\0') ? 0 : 1;   // 1 = C0.1 (light), 0 = C0.2
    g_env_cache.umwait_state_val.store(resolved, std::memory_order_relaxed);
    return static_cast<unsigned>(resolved);
}
// STRATA_POOL_UMWAIT_ESC=<TSC cycles> (experimental): an escalating wait - C0.1 for the first cycles of a park, C0.2 after
// (a wait that has lasted that long is a GPU phase, a draft or a prompt read, where a slower wake costs little).
[[maybe_unused]] uint64_t umwait_escalate() noexcept {
    const int64_t cached = g_env_cache.umwait_escalate_val.load(std::memory_order_relaxed);
    if (cached >= 0) return static_cast<uint64_t>(cached);
    long long v = 0;
    const int64_t resolved = parse_nonneg_ll(std::getenv("STRATA_POOL_UMWAIT_ESC"), v) ? static_cast<int64_t>(v) : 0;
    g_env_cache.umwait_escalate_val.store(resolved, std::memory_order_relaxed);
    return static_cast<uint64_t>(resolved);
}

constexpr uint64_t pack_head(uint32_t epoch, uint32_t n, uint32_t i) {
    return ((uint64_t) epoch << 32) | ((uint64_t) n << 16) | (uint64_t) i;
}

inline void pool_thread_yield() noexcept {
#if defined(_WIN32)
    SwitchToThread();
#elif defined(__linux__)
    ::sched_yield();
#else
    std::this_thread::yield();
#endif
}

// Wave 2 Lane 9: Cache-line-aligned Zen 5 adaptive short-spin -> yield -> park policy.
// Eliminates false sharing and idle CPU spin power waste on Ryzen 7 9700X (8C/16T Linux futex).
struct alignas(64) Zen5BackoffPolicy {
    uint32_t hot_iters;
    uint32_t warm_iters;
    uint32_t cool_iters;
    uint32_t warm_burst;
    uint32_t cool_burst;
    uint32_t park_burst;
    uint32_t poll_mask_fast;
    uint32_t poll_mask_warm;
    bool roofline_opt;
};

inline void pool_backoff_pause(uint32_t spins, uint32_t hot_iters, uint32_t warm_iters, uint32_t warm_burst) noexcept {
    if (spins < hot_iters) {
        strata_cpu_pause();
    } else if (spins < warm_iters) {
        for (uint32_t p = 0; p < warm_burst; ++p) strata_cpu_pause();
    } else {
        for (uint32_t p = 0; p < 16u; ++p) strata_cpu_pause();
    }
}

inline void pool_adaptive_backoff_pause(uint32_t spins, const Zen5BackoffPolicy& pol) noexcept {
    if (spins < pol.hot_iters) {
        strata_cpu_pause();
    } else if (spins < pol.warm_iters) {
        for (uint32_t p = 0; p < pol.warm_burst; ++p) strata_cpu_pause();
    } else if (pol.roofline_opt && spins >= pol.cool_iters) {
        for (uint32_t p = 0; p < pol.park_burst; ++p) strata_cpu_pause();
    } else {
        for (uint32_t p = 0; p < pol.cool_burst; ++p) strata_cpu_pause();
    }
}

alignas(64) std::atomic<int> g_host_core{(int) HostCore::First};

bool zen5_adaptive_spin_on() noexcept {
    const int cached = g_env_cache.zen5_adaptive_spin.load(std::memory_order_relaxed);
    if (cached >= 0) return cached != 0;
    const int resolved = strata::kernels::zen5_adaptive_spin_enabled() ? 1 : 0;
    g_env_cache.zen5_adaptive_spin.store(resolved, std::memory_order_relaxed);
    return resolved != 0;
}
bool zen5_fast_pool_on() noexcept {
    const int cached = g_env_cache.zen5_fast_pool.load(std::memory_order_relaxed);
    if (cached >= 0) return cached != 0;
    const char* v = std::getenv("STRATA_ZEN5_FAST_POOL");
    int resolved = 0;
    if (v != nullptr && v[0] == '0' && v[1] == '\0') {
        resolved = 0;
    } else if (v != nullptr && v[0] == '1' && v[1] == '\0') {
        resolved = 1;
    } else {
#if defined(__linux__)
        // Default ON on Linux: direct FUTEX_WAIT_PRIVATE/WAKE_PRIVATE + 64B-isolated per-worker park flags
        // eliminate sleep_mu_ contention and shared parked_ cache-line bouncing on 8C/16T Zen 5 bursts.
        resolved = 1;
#else
        resolved = zen5_adaptive_spin_on() ? 1 : 0;
#endif
    }
    g_env_cache.zen5_fast_pool.store(resolved, std::memory_order_relaxed);
    return resolved != 0;
}
bool zen5_phys_cap_on() noexcept {
    const int cached = g_env_cache.zen5_phys_cap.load(std::memory_order_relaxed);
    if (cached >= 0) return cached != 0;
    const char* v = std::getenv("STRATA_ZEN5_PHYS_CAP");
    const int resolved = (v != nullptr && v[0] == '1' && v[1] == '\0') ? 1 : 0;
    g_env_cache.zen5_phys_cap.store(resolved, std::memory_order_relaxed);
    return resolved != 0;
}
#if defined(_WIN32)
struct WinAddrSync {
    using WaitFn = BOOL(WINAPI*)(volatile VOID*, PVOID, SIZE_T, DWORD);
    using WakeAllFn = VOID(WINAPI*)(PVOID);
    WaitFn wait = nullptr;
    WakeAllFn wake_all = nullptr;
};
const WinAddrSync& win_addr_sync() {
    static const WinAddrSync fn = [] {
        WinAddrSync s;
        HMODULE mod = GetModuleHandleW(L"api-ms-win-core-synch-l1-2-0.dll");
        if (!mod) mod = GetModuleHandleW(L"kernelbase.dll");
        if (mod) {
            s.wait = reinterpret_cast<WinAddrSync::WaitFn>(GetProcAddress(mod, "WaitOnAddress"));
            s.wake_all = reinterpret_cast<WinAddrSync::WakeAllFn>(GetProcAddress(mod, "WakeByAddressAll"));
        }
        return s;
    }();
    return fn;
}
#elif defined(__linux__)
inline void linux_futex_wait(std::atomic<uint32_t>* addr, uint32_t expected) noexcept {
    static_assert(sizeof(std::atomic<uint32_t>) == sizeof(uint32_t) && alignof(std::atomic<uint32_t>) >= 4,
                  "Linux SYS_futex requires a 4-byte aligned 32-bit atomic word");
    ::syscall(SYS_futex, reinterpret_cast<uint32_t*>(addr), FUTEX_WAIT_PRIVATE, expected, nullptr, nullptr, 0);
}
inline void linux_futex_wake(std::atomic<uint32_t>* addr, int count) noexcept {
    static_assert(sizeof(std::atomic<uint32_t>) == sizeof(uint32_t) && alignof(std::atomic<uint32_t>) >= 4,
                  "Linux SYS_futex requires a 4-byte aligned 32-bit atomic word");
    ::syscall(SYS_futex, reinterpret_cast<uint32_t*>(addr), FUTEX_WAKE_PRIVATE, count, nullptr, nullptr, 0);
}
#endif
bool zen5_l2_tile_blocking_on() noexcept {
    const int cached = g_env_cache.zen5_l2_tile_blocking.load(std::memory_order_relaxed);
    if (cached >= 0) return cached != 0;
    const int resolved = strata::kernels::zen5_l2_tile_blocking_enabled() ? 1 : 0;
    g_env_cache.zen5_l2_tile_blocking.store(resolved, std::memory_order_relaxed);
    return resolved != 0;
}
// Wave 2 Lane 9: STRATA_ZEN5_ROOFLINE_OPT (default ON via lock-free std::atomic + std::strtol).
// Controls adaptive short-spin->park backoff and Zen 5 L2 prefetch tuning without static constructors.
bool zen5_roofline_opt_on() noexcept {
    const int cached = g_env_cache.zen5_roofline_opt.load(std::memory_order_relaxed);
    if (cached >= 0) return cached != 0;
    const char* v = std::getenv("STRATA_ZEN5_ROOFLINE_OPT");
    int resolved = 1;
    if (v != nullptr && v[0] != '\0') {
        char* end = nullptr;
        const long parsed = std::strtol(v, &end, 10);
        if (end != v && *end == '\0') resolved = parsed != 0 ? 1 : 0;
    }
    g_env_cache.zen5_roofline_opt.store(resolved, std::memory_order_relaxed);
    return resolved != 0;
}

}  // namespace

void set_host_core(HostCore where) { g_host_core.store((int) where); }
HostCore host_core_setting() { return (HostCore) g_host_core.load(); }


#include "pool_topology.inl"

ExpertPool::ExpertPool(int n_workers, bool pin, bool host_works, PoolAffinity affinity, int tasks)
    : tasks_(tasks), host_works_(host_works), affinity_(affinity), topo_(detect_cpu_topology(true, affinity)) {
    if (tasks < 0 || tasks > kMaxTasks) throw std::invalid_argument("expert pool tasks must be in 0..4096");
    pinned_ = pin;
    layout_ = logical_cpu_layout();   // now, before anything pins the caller (Linux reads the calling thread's allowed CPUs)
#if defined(__linux__)
    if (detail::is_zen5_single_ccd_8c16t()) {
        // Wave 2 Lane 9: adaptive short-spin->park budget bridges consecutive layer bursts (<0.4 ms)
        // at sub-us wake latency while parking rapidly via FUTEX_WAIT_PRIVATE to eliminate idle spin waste.
        spin_before_sleep_ = zen5_roofline_opt_on()
                                 ? std::chrono::microseconds(400)
                                 : std::chrono::microseconds(1500);
    } else if (zen5_roofline_opt_on() && zen5_fast_pool_on()) {
        spin_before_sleep_ = std::chrono::microseconds(600);
    }
#endif
    // Resolve STRATA_CPU_POOL_SPIN_US / STRATA_POOL_SPIN_US once per pool construction so worker() never
    // calls std::getenv() on every park cycle while still honoring per-pool overrides (e.g. spin=0 tests).
    spin_before_sleep_ = dynamic_pool_spin_us(spin_before_sleep_);
    // STRATA_NUMA_SPLIT, read here for the worker count (the split itself is decided below, once the count is known).
    // 0.2.2: with 2 or more NUMA nodes and neither variable set the split is tried by itself, and STRATA_NUMA_POOL=0 turns that
    // off (numa_pool.hpp).  One node: pick_numa_pool says Unchanged and nothing below differs from the pool before the split.
    const char* env = std::getenv("STRATA_NUMA_SPLIT");
    const int numa_nodes = numa_node_count();
    const NumaPoolPick pool_pick = pick_numa_pool(std::getenv("STRATA_NUMA_POOL"), env, numa_nodes);
    if (!pool_pick.log.empty()) std::fprintf(stderr, "%s\n", pool_pick.log.c_str());
    if (pool_pick.choice == NumaPoolChoice::Off) env = nullptr;
    bool auto_pool = pool_pick.choice == NumaPoolChoice::Auto;   // the split without STRATA_NUMA_SPLIT: only if it can run
    bool env_off = !auto_pool && (env == nullptr || *env == '\0' || std::strcmp(env, "0") == 0);
    bool env_known = auto_pool || (!env_off && (std::strcmp(env, "1") == 0 || std::strcmp(env, "test") == 0));
    const PoolPlanInput plan_in = pool_plan_input(topo_);
    const PoolPlan wplan = plan_pool_workers(plan_in);
    // --pool-cores (experimental, off by default): the person's own list of logical processors for the workers.  The plan above
    // was made from the real topology; only the cores the workers are pinned to (and, by default, their count) come from the list.
    if (!pool_cores_setting().empty()) {
        const PoolCoresCheck chk = check_pool_cores(pool_cores_setting(), layout_, topo_.host_core);
        static std::atomic<bool> told{false};   // (a throw-away pool of --pool-affinity measure builds the same list again)
        const bool say = !told.exchange(true);
        if (say)
            for (const std::string& w : chk.warnings) std::fprintf(stderr, "strata cpu pool: --pool-cores: %s\n", w.c_str());
        if (chk.cpus.empty()) {
            if (say)
                std::fprintf(stderr, "strata cpu pool: --pool-cores: no usable logical processor in the list; the pool uses its "
                                     "default placement\n");
        } else {
            topo_.worker_cores = chk.cpus;
            topo_.worker_package.assign(chk.cpus.size(), -1);
            explicit_cores_ = true;
        }
    }
    // the split needs workers on both nodes: its cores are taken round-robin over the nodes (the packages when a core's node
    // is unknown), so any count under the core count (the default or a configured one) spans them evenly (one node: the order
    // is kept)
    auto interleave_cores = [&] {
        if (explicit_cores_) return;   // --pool-cores: the person's order stays
        if (topo_.worker_package.size() != topo_.worker_cores.size()) return;
        std::vector<int> key = topo_.worker_package;
#if defined(__linux__)
        std::vector<int> by_node;
        for (int c : topo_.worker_cores) by_node.push_back(cpu_numa_node(c));
        if (std::none_of(by_node.begin(), by_node.end(), [](int n) { return n < 0; })) key = by_node;
#elif defined(_WIN32)
        std::vector<int> by_node;
        for (int c : topo_.worker_cores) by_node.push_back(cpu_numa_node_win(c));
        if (std::none_of(by_node.begin(), by_node.end(), [](int n) { return n < 0; })) key = by_node;
#endif
        std::vector<int> cores, pkgs;
        for (size_t i : interleave_packages(key)) {
            cores.push_back(topo_.worker_cores[i]);
            pkgs.push_back(topo_.worker_package[i]);
        }
        topo_.worker_cores = std::move(cores);
        topo_.worker_package = std::move(pkgs);
    };
    // the worker count: configured, else the hybrid P cores, else the plan (`span`: every socket counts, the split's default)
    auto pick_workers = [&](bool span, const char** limit) -> int {
        if (n_workers > 0) return n_workers;
        if (explicit_cores_) {
            *limit = "your --pool-cores list";
            return (int) topo_.worker_cores.size();
        }
        if (topo_.is_hybrid && affinity_ != PoolAffinity::All) return (std::max)(1, topo_.p_cores - 1);
        if (span) {
            PoolPlanInput span_in = plan_in;
            span_in.span_packages = true;
            const PoolPlan sp = plan_pool_workers(span_in);
            *limit = sp.limit;
            return (std::min)(sp.workers, (std::max)(1, (int) topo_.worker_cores.size()));
        }
        *limit = wplan.limit;
        return (std::min)(wplan.workers, (std::max)(1, (int) topo_.worker_cores.size()));
    };
    if (auto_pool) {
        // try the split on a copy: when it cannot run the cores, the count and the plan stay exactly what they were
        const CpuTopology plain_topo = topo_;
        interleave_cores();
        const char* try_limit = nullptr;
        const int try_n = pick_workers(true, &try_limit);
        std::vector<int> thread_core;
        for (int j = 0; j < try_n; ++j)
            thread_core.push_back(pin && j < (int) topo_.worker_cores.size() ? topo_.worker_cores[(size_t) j] : -1);
        if (host_works_) thread_core.push_back(topo_.host_core);
        const NumaSplitDecision tried = decide_real_numa_split(thread_core, try_n, pin);
        if (!tried.on) {
            topo_ = plain_topo;
            auto_pool = env_known = false;
            env_off = true;
            std::fprintf(stderr, "strata cpu pool: NUMA pool off: %s (%d NUMA nodes found), the pool runs as before\n",
                         tried.why.c_str(), numa_nodes);
        }
    } else if (env_known) {
        interleave_cores();
    }
    {
        const char* limit = nullptr;
        n_ = pick_workers(env_known, &limit);
        if (zen5_phys_cap_on()) {
            const int phys = topo_.p_cores > 0
                                 ? topo_.p_cores
                                 : (int) topo_.worker_cores.size() + (topo_.host_core >= 0 ? 1 : 0);
            const int max_threads = (std::min)(8, (std::max)(1, phys));
            const int max_workers = (std::max)(1, max_threads - (host_works_ ? 1 : 0));
            if (n_ > max_workers) {
                std::fprintf(stderr,
                             "strata cpu pool: STRATA_ZEN5_PHYS_CAP=1: capped workers %d -> %d (total %d threads <= %d physical cores)\n",
                             n_, max_workers, max_workers + (host_works_ ? 1 : 0), max_threads);
                n_ = max_workers;
                limit = "STRATA_ZEN5_PHYS_CAP=1 (<=8 physical-core threads)";
            }
        }
        if (limit != nullptr) plan_limit_ = limit;
    }
    plan_cores_ = wplan.cores;
    plan_logical_ = plan_in.logical;
    if (n_ < 1) n_ = 1;
    scratch_.resize((size_t) n_);
    dg_w_.reset(new DiagW[(size_t) n_ + 1]);
    wstate_.reset(new WorkerState[(size_t) n_]);
    for (int i = 0; i < n_; ++i) {
        wstate_[(size_t) i].state.store(kParked, std::memory_order_relaxed);
        wstate_[(size_t) i].parked.store(0, std::memory_order_relaxed);
    }
    const bool fp_opt = zen5_fast_pool_on();
#if defined(_WIN32)
    fast_wake_ = fp_opt && win_addr_sync().wait != nullptr && win_addr_sync().wake_all != nullptr;
#elif defined(__linux__)
    fast_wake_ = fp_opt;
#endif
    hstate_ms_.store(now_ms());
    g_diag_pool.store(this);
    strata::core::diag_pool_fn().store(&diag_active_pool);
    split_.resize((size_t) kMaxSplit);
    split_multi_.resize((size_t) kMaxSplitMulti);
    dep_.reset(new DepExpert[(size_t) kMaxSplitMulti]);
    // STRATA_POOL_DEP: ON unless "0" (0.1.63: bit-exact, window -2.9%; =0 is the way back to the two-phase batch)
    dep_on_ = [] { const char* v = std::getenv("STRATA_POOL_DEP"); return v == nullptr || v[0] != '0'; }();
    // STRATA_NUMA_SPLIT: decided here, before any worker starts (a worker counts into its slice's `parked` from its
    // first instruction), and never revised.  Unset: the plan stays empty and nothing below runs.
    NumaSplitPlan plan;
    if (!env_off && !env_known) {
        plan.why = std::string("unknown STRATA_NUMA_SPLIT value '") + env + "' (use 1 or test)";
        std::fprintf(stderr, "strata cpu pool: NUMA split off: %s\n", plan.why.c_str());
    } else if (env_known) {
        plan.test = !auto_pool && std::strcmp(env, "test") == 0;
        const int threads = n_ + (host_works_ ? 1 : 0);   // thread j < n_: worker j; j == n_: the host
        std::vector<int> slice((size_t) threads, 0);
        std::string why;
        if (threads < 2) {
            why = "the pool has " + std::to_string(threads) + " thread, the split needs 2 or more";
        } else if (plan.test) {
            for (int j = 0; j < threads; ++j) slice[(size_t) j] = j % 2;
        } else {
            std::vector<int> thread_core;
            for (int j = 0; j < threads; ++j)
                thread_core.push_back(j == n_ ? topo_.host_core
                                              : pin && j < (int) topo_.worker_cores.size() ? topo_.worker_cores[(size_t) j] : -1);
            const NumaSplitDecision d = decide_real_numa_split(thread_core, n_, pin);
            why = d.why;
            if (d.on) {
                slice = d.slice;
                plan.nodes[0] = d.nodes[0];
                plan.nodes[1] = d.nodes[1];
                for (int j = 0; j < threads; ++j) plan.cores[slice[(size_t) j]].push_back(thread_core[(size_t) j]);
            }
        }
        plan.why = why;
        plan.on = plan.why.empty();
        if (!plan.on) {   // a refusal after the slices were planned (unbalanced) leaves no half-filled plan behind
            plan.nodes[0] = plan.nodes[1] = -1;
            plan.cores[0].clear();
            plan.cores[1].clear();
        }
        if (plan.on) {
            numa_n_ = 2;
            nsync_.reset(new NodeSync[2]);
            wslice_.assign(slice.begin(), slice.begin() + n_);
            hslice_ = host_works_ ? slice[(size_t) n_] : 0;
            slice_threads_.assign(2, 0);
            for (int k : slice) ++slice_threads_[(size_t) k];
            if (auto_pool)
                std::fprintf(stderr, "strata cpu pool: NUMA pool on: %d NUMA nodes found, one slice of the pool per node "
                                     "(STRATA_NUMA_POOL=0 turns it off)\n", numa_nodes);
            if (plan.test)
                std::fprintf(stderr, "strata cpu pool: NUMA split on (test, no real nodes): slice 0 = %d threads, "
                                     "slice 1 = %d threads\n", slice_threads_[0], slice_threads_[1]);
            else
                std::fprintf(stderr, "strata cpu pool: NUMA split on: slice 0 = node %d (%d threads), slice 1 = node %d "
                                     "(%d threads)\n", plan.nodes[0], slice_threads_[0], plan.nodes[1], slice_threads_[1]);
        } else {
            std::fprintf(stderr, "strata cpu pool: NUMA split off: %s\n", plan.why.c_str());
        }
    }
    if (n_workers > 0) {
        // recommend, never force: a count above what this CPU uses well runs as configured, with a plain warning
        // (STRATA_NUMA_SPLIT on: workers on the other socket are the point, that case is not warned about)
        PoolPlanInput warn_in = plan_in;
        warn_in.span_packages = plan.on;
        static std::atomic<bool> warned{false};
        const std::string why = pool_workers_warning(n_workers, warn_in, plan_pool_workers(warn_in));
        if (!why.empty() && !warned.exchange(true)) std::fprintf(stderr, "strata cpu pool: warning: %s\n", why.c_str());
    }
    fast_park_ = fp_opt && numa_n_ == 0;
    g_numa_plan = std::move(plan);
    g_numa_owner = this;
    threads_.reserve((size_t) n_);
    for (int i = 0; i < n_; ++i) {
        const int core = pin ? (i < (int) topo_.worker_cores.size() ? topo_.worker_cores[(size_t) i] : -1) : -1;
        threads_.emplace_back([this, i, core] {
            strata::platform::name_this_thread("strata-pool", i);
            strata::aux_cpus::note_owned_thread();   // --aux-cpus never moves a worker
            // a failed pin only costs locality under the split: the worker keeps the slice it was given
            if (!pin_this_thread(core, i) && core >= 0 && numa_n_ > 0)
                std::fprintf(stderr, "strata cpu pool: NUMA split: worker %d not pinned to CPU %d, its slice's rows may "
                                     "be read remotely\n", i, core);
            worker(i);
        });
    }
}

std::string ExpertPool::placement_line() const {
    if (n_ <= 0) return "";
    if (!pinned_) return "CPU workers: " + std::to_string(n_) + " workers, not pinned to logical processors (the OS places them)";
    // a worker beyond the cores listed runs unpinned (more --pool-workers than --pool-cores entries)
    std::vector<int> on(topo_.worker_cores.begin(), topo_.worker_cores.begin() + (std::min)((size_t) n_, topo_.worker_cores.size()));
    std::string s = describe_worker_placement(on, topo_.host_core, layout_, explicit_cores_);
    if ((int) on.size() < n_) s += " (" + std::to_string(n_ - (int) on.size()) + " more workers run unpinned)";
    return s;
}

void ExpertPool::diag_pool_print(const char* why) {
    int64_t busy = 0, wake = 0, tasks = 0;
    for (int i = 0; i < n_; ++i) {
        busy += dg_w_[(size_t) i].busy.load(std::memory_order_relaxed);
        wake += dg_w_[(size_t) i].wake.load(std::memory_order_relaxed);
        tasks += dg_w_[(size_t) i].tasks.load(std::memory_order_relaxed);
    }
    const int64_t hbusy = dg_w_[(size_t) n_].busy.load(std::memory_order_relaxed);
    const int64_t htasks = dg_w_[(size_t) n_].tasks.load(std::memory_order_relaxed);
    std::fprintf(stderr,
                 "strata diag-pool (%s): calls %lld batches %lld phases %lld experts %lld entries %lld workers %d host_works %d "
                 "numa_slices %d run_ms %.3f wp_before_ms %.3f phase_ms %.3f wp_after_ms %.3f quant_ms %.3f "
                 "worker_busy_ms %.3f worker_wake_ms %.3f worker_tasks %lld host_busy_ms %.3f host_tasks %lld\n",
                 why, (long long) dg_calls_, (long long) dg_batches_, (long long) dg_phases_, (long long) dg_experts_,
                 (long long) dg_entries_, n_, host_works_ ? 1 : 0, numa_n_, dg_run_ns_ / 1e6, dg_wp_before_ns_ / 1e6,
                 dg_phase_ns_ / 1e6, dg_wp_after_ns_ / 1e6, dg_quant_ns_ / 1e6, busy / 1e6, wake / 1e6, (long long) tasks,
                 hbusy / 1e6, (long long) htasks);
}

ExpertPool::~ExpertPool() {
    if (diag_pool_on() && dg_calls_ > 0) diag_pool_print("end");
    const ExpertPool* self = this;
    g_diag_pool.compare_exchange_strong(self, nullptr);
    if (g_numa_owner == this) {
        g_numa_plan = NumaSplitPlan{};
        g_numa_owner = nullptr;
    }
    pf_abort_.store(true, std::memory_order_release);
    stop_.store(true, std::memory_order_seq_cst);
    // Bump the epoch so a PARKED/SLEEPING worker notices the stop flag rather than sleeping through it.
    publish();
    for (auto& t : threads_) {
        if (t.joinable()) t.join();
    }
}

void ExpertPool::publish() {
    // Both sides are seq_cst, and that is the whole lost-wakeup argument: a worker going to sleep does
    // `sleepers_++` and then reads `epoch_`, the host does `epoch_++` and then reads `sleepers_`.  In one total
    // order at least one of them sees the other's write - the worker sees the new epoch and does not sleep, or
    // the host sees the sleeper and notifies under the mutex the worker holds until it is inside `wait`.
    // On x86 the fetch_add is a locked xadd either way, so this costs the token path nothing.
    epoch_.fetch_add(1, std::memory_order_seq_cst);
    if (sleepers_.load(std::memory_order_seq_cst) != 0) {
#if defined(_WIN32)
        if (fast_wake_) {
            win_addr_sync().wake_all(&epoch_);
            return;
        }
#elif defined(__linux__)
        if (fast_wake_) {
            // Cold path (sleepers_ != 0): always wake all sleepers so no worker remains asleep with a stale
            // epoch across subsequent batch transitions (matching Windows WakeByAddressAll and condvar notify_all).
            linux_futex_wake(&epoch_, INT_MAX);
            return;
        }
#endif
        std::lock_guard<std::mutex> lk(sleep_mu_);
        sleep_cv_.notify_all();
    }
}

void ExpertPool::worker(int id) {
    uint32_t seen = 0;
    const bool dg = diag_pool_on();
#if defined(_WIN32)
    constexpr bool kIsWin = true;
#else
    constexpr bool kIsWin = false;
#endif
    const strata::kernels::Zen5SpinConfig spin_cfg =
        strata::kernels::plan_zen5_adaptive_spin(n_ + (host_works_ ? 1 : 0), kIsWin);
    const auto spin_budget = spin_before_sleep_;
    const bool park_adaptive = zen5_adaptive_spin_on();
    const bool roof_opt = zen5_roofline_opt_on();
    const uint32_t hot_iters = roof_opt ? 128u : (park_adaptive ? (std::min)(spin_cfg.hot_spin_iters, 512u) : 256u);
    const uint32_t warm_iters = hot_iters + (roof_opt ? 384u : 768u);
    const uint32_t warm_burst = spin_cfg.warm_pause_burst >= 2u ? spin_cfg.warm_pause_burst : 4u;
    const uint32_t poll_mask_fast = (roof_opt || spin_budget.count() < 500) ? 63u : 255u;
    const Zen5BackoffPolicy backoff_pol{
        hot_iters,
        warm_iters,
        warm_iters + 512u,
        warm_burst,
        16u,
        32u,
        poll_mask_fast,
        31u,
        roof_opt,
    };
    const auto yield_after =
        spin_budget >= std::chrono::microseconds(200)
            ? (std::min)(std::chrono::microseconds(roof_opt ? 150u : spin_cfg.yield_after_us), spin_budget / 2)
            : spin_budget;
#if defined(_MSC_VER) && defined(_M_X64) && !defined(__clang__)   // MSVC proper: clang-cl (the Windows HIP build) has no WAITPKG intrinsics by default
    const uint64_t um_cur = umwait_cycles();
    const uint64_t um_esc = umwait_escalate();
#endif
    // ARRIVE at the park before the first wait, so `parked_ == n_` is true from construction.  Counting only
    // on the RETURN from a drain leaves `parked_` at 0 until each worker has finished one batch, and the first
    // `run()` - which waits for `parked_ == n_` before publishing - then deadlocks.  It deadlocks on the very
    // first call, which is the good case; a version that deadlocked on the second would be far worse.
    if (fast_park_) wstate_[(size_t) id].parked.store(1, std::memory_order_release);
    else parked_of(id).fetch_add(1, std::memory_order_acq_rel);
    for (;;) {
        // Park: wait for work.  `_mm_pause` rather than a bare spin because it yields the pipeline to the
        // sibling hyperthread; `epoch_` is bumped once per LAYER, not once per expert, so most of these
        // iterations are spent here with nothing to do.
        //
        // **AND NOTHING ELSE HAPPENS IN HERE.**  This loop used to do `pauses_.fetch_add(1)` on every iteration
        // - a locked read-modify-write, five workers against one cache line - so the workers spent their wait
        // invalidating each other's caches and the very line the host writes to publish work.  The counter was
        // diagnostic and nothing branched on it.  See the note on the atomics in pool.hpp.
        //
        // After `kSpinBeforeSleep` with no work the worker sleeps instead (issue #4).  The clock is read once
        // every 1024 pauses, so the spin itself is unchanged.
        bool have_parked_at = false;
        std::chrono::steady_clock::time_point parked_at{};
        uint32_t spins = 0;
#if defined(_MSC_VER) && defined(_M_X64) && !defined(__clang__)   // MSVC proper: clang-cl (the Windows HIP build) has no WAITPKG intrinsics by default
        const uint64_t um_t0 = um_cur != 0 && um_esc != 0 ? __rdtsc() : 0;
#endif
        while (epoch_.load(std::memory_order_acquire) == seen) {
            if (stop_.load(std::memory_order_acquire)) return;
            if (spin_budget.count() > 0) {
#if defined(_MSC_VER) && defined(_M_X64) && !defined(__clang__)   // MSVC proper: clang-cl (the Windows HIP build) has no WAITPKG intrinsics by default
                if (um_cur != 0) {   // STRATA_POOL_UMWAIT: wake on the publish's write to epoch_, or after `um_cur` cycles
                    _umonitor((void*) &epoch_);
                    if (epoch_.load(std::memory_order_acquire) != seen) break;
                    const uint64_t now = __rdtsc();
                    const unsigned st = um_esc != 0 ? (now - um_t0 < um_esc ? 1u : 0u) : umwait_state();
                    _umwait(st, now + um_cur);
                    if ((++spins & 15u) != 0) continue;   // each wait is ~um_cur cycles: look at the clock more often
                } else
#endif
                {
                    // Progressive 4-stage PAUSE backoff (1x -> 4x -> 16x -> 32x) -> yield -> futex park
                    // cuts idle core power and L1/L2 snoop traffic while keeping <1 us active-burst wake latency.
                    pool_adaptive_backoff_pause(spins, backoff_pol);
                    const uint32_t poll_mask = spins >= backoff_pol.warm_iters ? backoff_pol.poll_mask_warm : backoff_pol.poll_mask_fast;
                    if ((++spins & poll_mask) != 0) continue;
                }
                const auto now_t = std::chrono::steady_clock::now();
                if (!have_parked_at) { parked_at = now_t; have_parked_at = true; continue; }
                const auto elapsed = now_t - parked_at;
                if (elapsed < spin_budget) {
                    if (elapsed >= yield_after) {
                        pool_thread_yield();
                    }
                    continue;
                }
            }
#if defined(_WIN32) || defined(__linux__)
            if (fast_wake_) {
                wstate_[(size_t) id].state.store(kSleeping, std::memory_order_relaxed);
                sleepers_.fetch_add(1, std::memory_order_seq_cst);
                // First epoch check uses seq_cst to pair with publish()'s epoch_++ -> sleepers_ Dekker order;
                // subsequent spurious-wakeup retries only need acquire.
                if (epoch_.load(std::memory_order_seq_cst) == seen && !stop_.load(std::memory_order_acquire)) {
                    do {
#if defined(_WIN32)
                        uint32_t expected = seen;
                        win_addr_sync().wait(&epoch_, &expected, sizeof(expected), INFINITE);
#else
                        linux_futex_wait(&epoch_, seen);
#endif
                    } while (epoch_.load(std::memory_order_acquire) == seen && !stop_.load(std::memory_order_acquire));
                }
                sleepers_.fetch_sub(1, std::memory_order_relaxed);
                wstate_[(size_t) id].state.store(kParked, std::memory_order_relaxed);
                continue;
            }
#endif
            std::unique_lock<std::mutex> lk(sleep_mu_);
            wstate_[(size_t) id].state.store(kSleeping, std::memory_order_relaxed);
            sleepers_.fetch_add(1, std::memory_order_seq_cst);
            sleep_cv_.wait(lk, [&] {
                return epoch_.load(std::memory_order_seq_cst) != seen || stop_.load(std::memory_order_acquire);
            });
            sleepers_.fetch_sub(1, std::memory_order_relaxed);
            wstate_[(size_t) id].state.store(kParked, std::memory_order_relaxed);
        }
        if (stop_.load(std::memory_order_acquire)) return;
        // acquire: the batch this epoch published (`head`, and the description before it) is visible from here
        seen = epoch_.load(std::memory_order_acquire);
        if (dg && mode_ >= 5)
            dg_w_[(size_t) id].wake.fetch_add(now_ns() - dg_pub_ns_.load(std::memory_order_relaxed), std::memory_order_relaxed);
        if (fast_park_) wstate_[(size_t) id].parked.store(0, std::memory_order_release);
        else parked_of(id).fetch_sub(1, std::memory_order_acq_rel);   // leaving the park

        // Drain: one claim per iteration, so a slow worker takes fewer experts and a fast one takes more.
        // Every job is the same size (all experts are 1,382,400 bytes), so there is nothing to schedule.  Only
        // this epoch's jobs: if the host has already moved on, the claims fail and the worker parks again.
        wstate_[(size_t) id].state.store(kBetween, std::memory_order_relaxed);
        drain(id, scratch_[(size_t) id], seen);
        wstate_[(size_t) id].state.store(kParked, std::memory_order_relaxed);
        if (fast_park_) wstate_[(size_t) id].parked.store(1, std::memory_order_release);
        else parked_of(id).fetch_add(1, std::memory_order_acq_rel);   // back at the park
    }
}

int ExpertPool::claim(uint32_t epoch) {
    uint64_t h = head_.load(std::memory_order_acquire);
    uint32_t backoff = 1u;
    for (;;) {
        if ((uint32_t) (h >> 32) != epoch) return -1;               // not the batch this thread woke for
        const uint32_t n = (uint32_t) (h >> 16) & 0xffffu, i = (uint32_t) h & 0xffffu;
        if (i >= n) return -1;                                       // exhausted
        if (head_.compare_exchange_weak(h, h + 1, std::memory_order_acq_rel, std::memory_order_acquire))
            return (int) i;
        for (uint32_t p = 0; p < backoff; ++p) strata_cpu_pause();
        if (backoff < 16u) backoff <<= 1;
    }
}

int ExpertPool::claim_slice(uint32_t epoch, int slice) {
    if (slice < 0 || slice >= numa_n_ || !nsync_) return -1;
    NodeSync& ns = nsync_[(size_t) slice];
    uint64_t h = ns.head.load(std::memory_order_acquire);
    uint32_t backoff = 1u;
    for (;;) {
        if ((uint32_t) (h >> 32) != epoch) return -1;               // not this batch, or not a mode-5/6 batch
        const uint32_t n = (uint32_t) (h >> 16) & 0xffffu, i = (uint32_t) h & 0xffffu;
        if (i >= n) return -1;                                       // the slice is exhausted
        if (ns.head.compare_exchange_weak(h, h + 1, std::memory_order_acq_rel, std::memory_order_acquire))
            return ns.base + (int) i;                                // the description is stable from here
        for (uint32_t p = 0; p < backoff; ++p) strata_cpu_pause();
        if (backoff < 16u) backoff <<= 1;
    }
}

uint32_t ExpertPool::parked_count() const {
    if (fast_park_) {
        uint32_t p = 0;
        for (int i = 0; i < n_; ++i) p += wstate_[(size_t) i].parked.load(std::memory_order_acquire);
        return p;
    }
    if (numa_n_ == 0) return parked_.load(std::memory_order_acquire);
    uint32_t p = 0;   // each slice's counter is bounded by its own workers, so the sum is n_ only when each is full
    for (int k = 0; k < numa_n_; ++k) p += nsync_[(size_t) k].parked.load(std::memory_order_acquire);
    return p;
}

std::string ExpertPool::numa_counters() const {
    std::string s;
    for (int k = 0; k < numa_n_; ++k) {
        const NodeSync& ns = nsync_[(size_t) k];
        const uint64_t h = ns.head.load();
        char buf[200];
        std::snprintf(buf, sizeof buf, "%s slice %d: batch epoch %u, %u of %u claimed, %u done, %u parked, %d threads",
                      k == 0 ? " [" : ";", k, (uint32_t) (h >> 32), (uint32_t) h & 0xffffu, (uint32_t) (h >> 16) & 0xffffu,
                      ns.done.load(), ns.parked.load(), slice_threads_[(size_t) k]);
        s += buf;
    }
    if (numa_n_ > 0) s += "]";
    return s;
}

int ExpertPool::numa_plan_phase(int per, int nb) {
    if (numa_n_ <= 0 || per <= 0 || nb <= 0 || !nsync_) return 0;
    int base = 0;
    for (int k = 0; k < numa_n_; ++k) {
        NodeSync& ns = nsync_[(size_t) k];
        ns.row0 = (int) ((int64_t) per * k / numa_n_);
        ns.h = (int) ((int64_t) per * (k + 1) / numa_n_) - ns.row0;
        ns.rows = (int64_t) nb * ns.h;
        // about three tasks per thread of the slice's node; an explicit --pool-tasks is shared between the slices
        const int64_t want = tasks_ == 0 ? 3 * (int64_t) slice_threads_[(size_t) k] : (int64_t) (std::max)(1, tasks_ / 2);
        ns.tasks = (int) (std::min)(want, ns.rows);
        ns.base = base;
        base += ns.tasks;
    }
    return base;
}

uint32_t ExpertPool::begin_batch(int n) {
    if (n < 0 || n > 0xffff) {
        std::fprintf(stderr, "strata: expert pool batch of %d jobs is out of range\n", n);
        std::abort();
    }
    // Every job of the previous batch has completed (`wait_done`), and a claim of it can no longer succeed, so
    // nothing adds to `done` until this batch's first claim - which the release below orders after the reset.
    const uint32_t e = epoch_.load(std::memory_order_relaxed) + 1;   // only the host bumps the epoch
    if (numa_phase()) {
        // every slice's head, even a slice with no task, and never `head_`: for this epoch only the slice heads
        // carry `e`, so a claim on `head_` fails, and every head left from an earlier batch is exhausted (pool.hpp)
        for (int k = 0; k < numa_n_; ++k) {
            NodeSync& ns = nsync_[(size_t) k];
            ns.done.store(0, std::memory_order_relaxed);
            ns.drained_ns.store(0, std::memory_order_relaxed);
            ns.head.store(pack_head(e, (uint32_t) ns.tasks, 0), std::memory_order_release);
        }
        pub_ns_ = now_ns();
    } else {
        done_.store(0, std::memory_order_relaxed);
        head_.store(pack_head(e, (uint32_t) n, 0), std::memory_order_release);
    }
    publish();
    return e;
}

void ExpertPool::wait_parked(const char* what) {
    hstate_.store(kWaitParked, std::memory_order_relaxed);
    if (diag_pool_on()) hstate_ms_.store(now_ms(), std::memory_order_relaxed);
    if (pf_inflight_)   // a prefetch still reading stops at its next check; the batch below must not wait for it
        pf_abort_.store(true, std::memory_order_release);
    struct PfEnd {
        ExpertPool* p;
        ~PfEnd() {
            if (p->pf_inflight_) { p->pf_inflight_ = false; p->pf_abort_.store(false, std::memory_order_relaxed); }
        }
    } pf_end{this};
    uint32_t spins = 0;
    bool have_t0 = false;
    std::chrono::steady_clock::time_point t0{};
    int first_busy = 0;
    for (;;) {
        if (fast_park_) {
            if (first_busy < n_ && wstate_[(size_t) first_busy].parked.load(std::memory_order_acquire) == 0) {
                // Spin on this straggler's cache line without touching already-parked workers' lines.
            } else {
                int next_busy = -1;
                // A worker that woke late from the current epoch can transition parked 1 -> 0 while we spin on
                // another straggler, so sweep all n_ workers (wrapping past first_busy) before declaring all parked.
                for (int k = 0; k < n_; ++k) {
                    const int i = (first_busy + 1 + k) % n_;
                    if (wstate_[(size_t) i].parked.load(std::memory_order_acquire) == 0) {
                        next_busy = i;
                        break;
                    }
                }
                if (next_busy < 0) break;
                first_busy = next_busy;
            }
        } else if (parked_count() == (uint32_t) n_) {
            break;
        }
        pool_backoff_pause(spins, 64u, 512u, 4u);
        const uint32_t poll_mask = spins >= 512u ? 63u : 255u;
        if ((++spins & poll_mask) != 0) continue;
        const auto now = std::chrono::steady_clock::now();
        if (!have_t0) {
            t0 = now;
            have_t0 = true;
        } else if (now - t0 > kStall) {
            std::fprintf(stderr, "strata: the CPU expert pool stalled %s (%u of %d workers parked)%s - stopping the engine "
                                 "so the server can start it again (issue #29)\n",
                         what, parked_count(), n_, numa_counters().c_str());
            strata::core::release_gpu_waits(stderr);   // #267: the GPU may be spinning on this layer's flag
            std::fflush(stderr);
            std::abort();
        } else if (now - t0 >= (zen5_roofline_opt_on() ? std::chrono::microseconds(500) : std::chrono::microseconds(2000))) {
            pool_thread_yield();
        }
    }
}

void ExpertPool::wait_done(int n) {
    if (n <= 0) return;
    hstate_.store(kWaitDone, std::memory_order_relaxed);
    if (diag_pool_on()) hstate_ms_.store(now_ms(), std::memory_order_relaxed);
    uint32_t spins = 0, seen = 0;
    bool have_t0 = false;
    std::chrono::steady_clock::time_point t0{};
    for (;;) {
        uint32_t d = 0;
        if (numa_phase())   // the slices' counts, each bounded by its tasks: the sum is n only when every slice is done
            for (int k = 0; k < numa_n_; ++k) d += nsync_[(size_t) k].done.load(std::memory_order_acquire);
        else
            d = done_.load(std::memory_order_acquire);
        if (d >= (uint32_t) n) return;                                // `>=`: never a wait that an overshoot outlives
        pool_backoff_pause(spins, 64u, 512u, 4u);
        const uint32_t poll_mask = spins >= 512u ? 63u : 255u;
        if ((++spins & poll_mask) != 0) continue;
        const auto now = std::chrono::steady_clock::now();
        if (!have_t0 || d != seen) {
            t0 = now;
            seen = d;
            have_t0 = true;
        } else if (now - t0 > kStall) {
            std::fprintf(stderr, "strata: the CPU expert pool stalled: %u of %d jobs done, %u of %d workers parked%s - "
                                 "stopping the engine so the server can start it again (issue #29)\n",
                         d, n, parked_count(), n_, numa_counters().c_str());
            strata::core::release_gpu_waits(stderr);   // #267
            std::fflush(stderr);
            std::abort();
        } else if (now - t0 >= (zen5_roofline_opt_on() ? std::chrono::microseconds(500) : std::chrono::microseconds(2000))) {
            pool_thread_yield();
        }
    }
}

#include "pool_dispatch.inl"

}  // namespace strata::kernels::cpu

#if defined(_WIN32)
// strata/platform/thread_name.hpp: the Windows half lives here, where <windows.h> is already included.  SetThreadDescription
// (Windows 10 1607 and later) is looked up, not linked: older SDKs and toolchains lack the import.
namespace strata::platform {
void name_this_thread(const char* base, int index) {
    char name[64];
    if (index >= 0) std::snprintf(name, sizeof name, "%s-%d", base, index);
    else std::snprintf(name, sizeof name, "%s", base);
    using SetDesc = HRESULT(WINAPI*)(HANDLE, PCWSTR);
    static const SetDesc fn = (SetDesc) GetProcAddress(GetModuleHandleW(L"kernel32.dll"), "SetThreadDescription");
    if (fn == nullptr) return;
    wchar_t wide[64];
    int i = 0;
    for (; name[i] != '\0' && i < 63; ++i) wide[i] = (wchar_t) (unsigned char) name[i];
    wide[i] = L'\0';
    (void) fn(GetCurrentThread(), wide);
}
}  // namespace strata::platform
#endif
