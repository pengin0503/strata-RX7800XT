// src/core/expert_source.cpp - the adapter.  See the header for the three clauses of the contract.
#include "strata/core/expert_source.hpp"
#include "arena_range_plan.hpp"
#include "strata/core/expert_fetch_worker_pool.hpp"
#include "strata/core/expert_aio_receipt.hpp"
#include "strata/core/stage_directory.hpp"
#include "strata/core/shared_arena_reader_lease.hpp"
#include "strata/core/stage_read_fence.hpp"
#include "strata/core/device_error_exit.hpp"
#include "strata/core/expert_plan_rows.hpp"
#include "strata/core/expert_dispatch_work.hpp"
#include "strata/core/expert_activation.hpp"
#include "strata/core/swift_mid_topk.hpp"
#include "strata/core/expert_nibble.hpp"
#include "strata/core/tail_skip_default.hpp"
#include "strata/core/conversation_memory.hpp"
#include "strata/core/foresight_swap.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/page_cache_drop.hpp"
#include "strata/core/ple_residency.hpp"
#include "strata/core/resident_ram_copy.hpp"
#include "strata/platform/aux_cpus.hpp"
#include "strata/core/remote_experts.hpp"
#include "strata/core/peer_experts.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/window_limits.hpp"
#include "strata/artifact/gguf_reader.hpp"

#include "strata/core/pinned.hpp"
#include "strata/platform/memory.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/quantize_act.hpp"
#include "strata/kernels/s2_expert_grouped.hpp"
#include "strata/kernels/cpu/kq_avx1.hpp"
#include "strata/kernels/cpu/kq_avx2.hpp"
#include "strata/kernels/cpu/pool.hpp"

#include <cuda_runtime.h>
#ifndef _WIN32
#include <signal.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <filesystem>
#include <iterator>
#include <sstream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX   // std::numeric_limits<T>::max() below
#endif
#include <windows.h>

#include "strata/platform/commit.hpp"   // after windows.h: it keeps WIN32_LEAN_AND_MEAN
#else
#include <fcntl.h>
#if defined(__APPLE__)
#include <mach/mach.h>   // host_statistics64: the available memory
#endif
#include <sys/mman.h>
#include <sys/stat.h>
#endif
#if defined(__linux__)
#include <linux/aio_abi.h>   // the kernel's own asynchronous reads (io_submit): no library, allowed by Docker's seccomp
#include <sched.h>
#include <sys/syscall.h>
#endif

// a 64-bit seek (as in pinned.cu): the 32-bit `fseek` wraps past 4 GiB, and the spelling differs per platform
#ifndef STRATA_FSEEK64
#ifdef _WIN32
#define STRATA_FSEEK64(f, o) _fseeki64((f), (long long) (o), SEEK_SET)
#else
#define STRATA_FSEEK64(f, o) fseeko((f), (off_t) (o), SEEK_SET)
#endif
#endif

// The pid of this process and whether a pid still exists (the shared arena's reader election, both OSes)
static uint64_t arena_this_pid() {
#ifdef _WIN32
    return (uint64_t) GetCurrentProcessId();
#else
    return (uint64_t) getpid();
#endif
}
static bool arena_pid_alive(uint64_t pid) {
    if (pid == 0) return false;
#ifdef _WIN32
    if (pid > (uint64_t) std::numeric_limits<DWORD>::max()) return false;
    HANDLE h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, (DWORD) pid);
    if (h == nullptr) return GetLastError() == ERROR_ACCESS_DENIED;     // (denied: it exists; invalid parameter: it does not)
    DWORD code = 0;
    const bool alive = GetExitCodeProcess(h, &code) && code == STILL_ACTIVE;
    CloseHandle(h);
    return alive;
#else
    if (pid > (uint64_t) std::numeric_limits<pid_t>::max()) return false;
    return !(kill((pid_t) pid, 0) != 0 && errno == ESRCH);
#endif
}

namespace strata::core {

#include "expert_source_helpers.inl"

// Shared dynamic environment parsers (zero static-const getenv, zero raw atoi).
inline bool expert_source_env_bool(const char* name, bool default_val) noexcept {
    if (name == nullptr) return default_val;
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return default_val;
    long parsed = 0;
    return parse_env_long(v, parsed) ? (parsed != 0) : false;
}

inline size_t expert_source_env_size(const char* name, size_t default_val, size_t min_val) noexcept {
    if (name == nullptr) return default_val;
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return default_val;
    long parsed = 0;
    if (!parse_env_long(v, parsed)) return default_val;
    if (parsed < 0 || (size_t) parsed < min_val) return min_val;
    return (size_t) parsed;
}

#include "expert_source_file_io.inl"
#include "expert_source_gguf_stage.inl"
#include "expert_source_prefetch_direct.inl"
#include "expert_source_read_warm.inl"
#include "expert_source_pin_complement.inl"
#include "expert_source_resident.inl"
#include "expert_source_adapter.inl"
#include "expert_source_arena_helpers.inl"
#include "expert_source_arena.inl"
#include "expert_source_foresight.inl"

}  // namespace strata::core
