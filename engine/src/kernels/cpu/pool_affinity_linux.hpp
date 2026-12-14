#pragma once

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstring>
#include <vector>

namespace strata::kernels::cpu::detail {

// AMD Ryzen 7 9700X (Zen 5) single-CCD / single-NUMA topology constants.
inline constexpr int kZen5SingleCcdPhysicalCores = 8;
inline constexpr int kZen5SingleCcdLogicalThreads = 16;

// CPU_ALLOC and the sized macros also handle kernels whose CPU mask exceeds CPU_SETSIZE.
// Keep the native mask opaque: copy its bytes for storage and use CPU_*_S to inspect it.
class LinuxCpuSet {
public:
    explicit LinuxCpuSet(int cpus) : bytes(CPU_ALLOC_SIZE(cpus)), set(CPU_ALLOC(cpus)) {
        if (set) CPU_ZERO_S(bytes, set);
    }
    ~LinuxCpuSet() { CPU_FREE(set); }
    LinuxCpuSet(const LinuxCpuSet&) = delete;
    LinuxCpuSet& operator=(const LinuxCpuSet&) = delete;

    const size_t bytes;
    cpu_set_t* const set;
};

// pthread affinity functions return an error number directly; they do not set errno.
// Fast path uses a stack cpu_set_t (zero heap alloc on 8C/16T Zen 5 and any host with <= CPU_SETSIZE CPUs);
// falls back to dynamically sized CPU_ALLOC when the kernel returns EINVAL for > CPU_SETSIZE masks.
inline int get_thread_affinity(std::vector<unsigned long>& mask, std::vector<int>* cpus = nullptr) {
    cpu_set_t stack_set;
    CPU_ZERO(&stack_set);
    const int fast_err = pthread_getaffinity_np(pthread_self(), sizeof(stack_set), &stack_set);
    if (fast_err == 0) {
        mask.resize(sizeof(stack_set) / sizeof(unsigned long));
        std::memcpy(mask.data(), &stack_set, sizeof(stack_set));
        if (cpus) {
            cpus->clear();
            const int n = CPU_COUNT(&stack_set);
            cpus->reserve(static_cast<size_t>(n > 0 ? n : 0));
            for (int cpu = 0, found = 0; cpu < CPU_SETSIZE && found < n; ++cpu) {
                if (CPU_ISSET(cpu, &stack_set)) {
                    cpus->push_back(cpu);
                    ++found;
                }
            }
        }
        return 0;
    }
    if (fast_err != EINVAL) return fast_err;

    for (int count = CPU_SETSIZE * 2;;) {
        LinuxCpuSet current(count);
        if (!current.set) return ENOMEM;
        const int error = pthread_getaffinity_np(pthread_self(), current.bytes, current.set);
        if (error == 0) {
            mask.resize(current.bytes / sizeof(unsigned long));
            std::memcpy(mask.data(), current.set, current.bytes);
            if (cpus) {
                cpus->clear();
                for (int cpu = 0; cpu < count; ++cpu)
                    if (CPU_ISSET_S(cpu, current.bytes, current.set)) cpus->push_back(cpu);
            }
            return 0;
        }
        if (error != EINVAL || count > INT_MAX / 2) return error;
        count *= 2;
    }
}

inline int set_thread_affinity(const std::vector<unsigned long>& mask) {
    constexpr size_t word_bits = sizeof(unsigned long) * CHAR_BIT;
    if (mask.empty() || mask.size() > INT_MAX / word_bits) return EINVAL;
    const size_t mask_bytes = mask.size() * sizeof(unsigned long);
    if (mask_bytes <= sizeof(cpu_set_t)) {
        cpu_set_t target;
        CPU_ZERO(&target);
        std::memcpy(&target, mask.data(), mask_bytes);
        return pthread_setaffinity_np(pthread_self(), sizeof(target), &target);
    }
    LinuxCpuSet target(static_cast<int>(mask.size() * word_bits));
    if (!target.set) return ENOMEM;
    std::memcpy(target.set, mask.data(), (std::min)(target.bytes, mask_bytes));
    return pthread_setaffinity_np(pthread_self(), target.bytes, target.set);
}

inline int pin_thread_to_cpu(int core) {
    if (core < 0 || core == INT_MAX) return EINVAL;
    if (core < CPU_SETSIZE) {
        cpu_set_t target;
        CPU_ZERO(&target);
        CPU_SET(core, &target);
        return pthread_setaffinity_np(pthread_self(), sizeof(target), &target);
    }
    LinuxCpuSet target(core + 1);
    if (!target.set) return ENOMEM;
    CPU_SET_S(core, target.bytes, target.set);
    return pthread_setaffinity_np(pthread_self(), target.bytes, target.set);
}

// Pin current thread to a subset of CPUs on the single CCD (zero heap alloc when all IDs < CPU_SETSIZE).
inline int pin_thread_to_cpus(const std::vector<int>& cpus) {
    if (cpus.empty()) return EINVAL;
    int max_cpu = -1;
    for (int c : cpus) {
        if (c < 0 || c == INT_MAX) return EINVAL;
        if (c > max_cpu) max_cpu = c;
    }
    if (max_cpu < CPU_SETSIZE) {
        cpu_set_t target;
        CPU_ZERO(&target);
        for (int c : cpus) CPU_SET(c, &target);
        return pthread_setaffinity_np(pthread_self(), sizeof(target), &target);
    }
    LinuxCpuSet target(max_cpu + 1);
    if (!target.set) return ENOMEM;
    for (int c : cpus) CPU_SET_S(c, target.bytes, target.set);
    return pthread_setaffinity_np(pthread_self(), target.bytes, target.set);
}

// Detects single-CCD / single-NUMA 8C/16T Linux topology (AMD Ryzen 7 9700X).
inline bool is_zen5_single_ccd_8c16t() noexcept {
    static const bool detected = [] {
        const long online = sysconf(_SC_NPROCESSORS_ONLN);
        if (online != kZen5SingleCcdLogicalThreads) return false;
        // Single NUMA node check: /sys/devices/system/node/online == "0\n"
        if (std::FILE* f = std::fopen("/sys/devices/system/node/online", "r")) {
            char buf[32]{};
            const size_t n = std::fread(buf, 1, sizeof(buf) - 1, f);
            std::fclose(f);
            buf[n] = '\0';
            if (std::strchr(buf, '-') != nullptr || std::strchr(buf, ',') != nullptr) return false;
        }
        // Verify SMT is active on cpu0 so 16C/16T (SMT-off) systems are not misclassified as 8C/16T.
        if (std::FILE* f = std::fopen("/sys/devices/system/cpu/cpu0/topology/thread_siblings_list", "r")) {
            char buf[64]{};
            const size_t n = std::fread(buf, 1, sizeof(buf) - 1, f);
            std::fclose(f);
            buf[n] = '\0';
            if (std::strchr(buf, ',') == nullptr && std::strchr(buf, '-') == nullptr) return false;
        }
        return true;
    }();
    return detected;
}

// Orders allowed CPUs physical-core-first (primary thread of each Zen 5 core first, then SMT sibling),
// strictly preserving the caller's allowed CPU mask.
inline std::vector<int> zen5_physical_core_order(const std::vector<int>& allowed) {
    std::vector<int> primaries;
    std::vector<int> siblings;
    std::vector<int> seen_cores;
    primaries.reserve(allowed.size());
    siblings.reserve(allowed.size());
    seen_cores.reserve(allowed.size());
    for (int cpu : allowed) {
        if (cpu < 0) continue;
        int first_sibling = cpu;
        char path[128];
        std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", cpu);
        if (std::FILE* f = std::fopen(path, "r")) {
            int parsed = -1;
            if (std::fscanf(f, "%d", &parsed) == 1 && parsed >= 0) first_sibling = parsed;
            std::fclose(f);
        } else if (is_zen5_single_ccd_8c16t() && cpu >= kZen5SingleCcdPhysicalCores && cpu < kZen5SingleCcdLogicalThreads) {
            first_sibling = cpu - kZen5SingleCcdPhysicalCores;
        }
        // Promote the first allowed CPU per physical core (sibling group) into primaries even if its
        // lower-numbered sibling is absent from the caller's allowed affinity mask.
        if (std::find(seen_cores.begin(), seen_cores.end(), first_sibling) == seen_cores.end()) {
            seen_cores.push_back(first_sibling);
            primaries.push_back(cpu);
        } else {
            siblings.push_back(cpu);
        }
    }
    primaries.insert(primaries.end(), siblings.begin(), siblings.end());
    return primaries;
}

}  // namespace strata::kernels::cpu::detail
#elif defined(__APPLE__)
#include <thread>
#include <vector>

// macOS has no thread-to-core pinning (the scheduler places threads; affinity tags are hints at most): every CPU is
// allowed and a pin is a no-op, so the pool keeps its threads where the OS puts them.
namespace strata::kernels::cpu::detail {
inline int get_thread_affinity(std::vector<unsigned long>& mask, std::vector<int>* cpus = nullptr) {
    mask.assign(1, ~0ul);
    if (cpus) {
        cpus->clear();
        for (unsigned i = 0; i < std::thread::hardware_concurrency(); ++i) cpus->push_back((int) i);
    }
    return 0;
}
inline int set_thread_affinity(const std::vector<unsigned long>&) { return 0; }
inline int pin_thread_to_cpu(int) { return 0; }   // nothing to do: the OS places the thread
}  // namespace strata::kernels::cpu::detail
#endif
