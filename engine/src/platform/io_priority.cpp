// #4733: see include/strata/platform/io_priority.hpp
#include "strata/platform/io_priority.hpp"

#include <cerrno>
#include <cstdlib>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__linux__)
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace strata::platform {

namespace {

// Dynamically reads STRATA_KEEP_IO_PRIORITY with ERANGE-safe integer parsing (default OFF).
bool keep_io_priority_from_env() noexcept {
    const char* keep = std::getenv("STRATA_KEEP_IO_PRIORITY");
    if (keep == nullptr || keep[0] == '\0') return false;
    errno = 0;
    char* end = nullptr;
    const long long parsed = std::strtoll(keep, &end, 10);
    return end != keep && *end == '\0' && errno != ERANGE && parsed != 0;
}

}  // namespace

int restore_normal_io_priority(std::FILE* log) {
#if defined(_WIN32)
    if (keep_io_priority_from_env()) return -1;
    using Query = LONG(NTAPI*)(HANDLE, ULONG, PVOID, ULONG, PULONG);
    using Set = LONG(NTAPI*)(HANDLE, ULONG, PVOID, ULONG);
    HMODULE nt = GetModuleHandleW(L"ntdll.dll");
    if (nt == nullptr) return -1;
    auto query = reinterpret_cast<Query>(reinterpret_cast<void*>(GetProcAddress(nt, "NtQueryInformationProcess")));
    auto set = reinterpret_cast<Set>(reinterpret_cast<void*>(GetProcAddress(nt, "NtSetInformationProcess")));
    if (query == nullptr || set == nullptr) return -1;
    constexpr ULONG kProcessIoPriority = 33;
    ULONG now = 2, ret = 0;
    if (query(GetCurrentProcess(), kProcessIoPriority, &now, sizeof now, &ret) != 0 || ret < sizeof now) return -1;
    if (now >= 2) return (int) now;
    ULONG want = 2;
    if (set(GetCurrentProcess(), kProcessIoPriority, &want, sizeof want) != 0) {
        if (log != nullptr)
            std::fprintf(log, "strata: this program runs at a low disk priority (inherited from the program that started it) "
                              "and Windows did not let it go back to normal; reading the model can be several times slower (#4733)\n");
        return (int) now;
    }
    if (log != nullptr)
        std::fprintf(log, "strata: the program that started the engine runs at a low disk priority, which the engine inherits and "
                          "which makes model reads several times slower; the engine's disk priority is back to normal (#4733)\n");
    return (int) now;
#elif defined(__linux__) && defined(SYS_ioprio_get) && defined(SYS_ioprio_set)
    if (keep_io_priority_from_env()) return -1;
    constexpr int kIoprioWhoProcess = 1;
    constexpr int kIoprioClassShift = 13;
    constexpr unsigned long kIoprioPrioMask = (1UL << kIoprioClassShift) - 1UL;
    constexpr int kIoprioClassBe = 2;
    constexpr int kIoprioClassIdle = 3;
    constexpr int kNormalBeLevel = 4;
    long cur = -1;
    for (int attempt = 0; attempt < 4; ++attempt) {
        cur = ::syscall(SYS_ioprio_get, kIoprioWhoProcess, 0);
        if (cur >= 0 || errno != EINTR) break;
    }
    if (cur < 0) return -1;
    const unsigned long ucur = static_cast<unsigned long>(cur);
    const int cls = static_cast<int>(ucur >> kIoprioClassShift);
    const int prio = static_cast<int>(ucur & kIoprioPrioMask);
    int prev = 2;
    if (cls == kIoprioClassIdle) {
        prev = 0;
    } else if (cls == kIoprioClassBe && prio > kNormalBeLevel) {
        prev = 1;
    } else {
        return 2;
    }
    const int want = (kIoprioClassBe << kIoprioClassShift) | kNormalBeLevel;
    long set_rc = -1;
    for (int attempt = 0; attempt < 4; ++attempt) {
        set_rc = ::syscall(SYS_ioprio_set, kIoprioWhoProcess, 0, want);
        if (set_rc == 0 || errno != EINTR) break;
    }
    if (set_rc != 0) {
        if (log != nullptr)
            std::fprintf(log, "strata: this program runs at a low disk priority (inherited from the program that started it) "
                              "and Linux did not let it go back to normal; reading the model can be several times slower (#4733)\n");
        return prev;
    }
    if (log != nullptr)
        std::fprintf(log, "strata: the program that started the engine runs at a low disk priority, which the engine inherits and "
                          "which makes model reads several times slower; the engine's disk priority is back to normal (#4733)\n");
    return prev;
#else
    (void) log;
    return -1;
#endif
}

}  // namespace strata::platform
