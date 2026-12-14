// #4733: see include/strata/platform/io_priority.hpp
#include "strata/platform/io_priority.hpp"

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

int restore_normal_io_priority(std::FILE* log) {
#if defined(_WIN32)
    const char* keep = std::getenv("STRATA_KEEP_IO_PRIORITY");
    if (keep != nullptr && keep[0] == '1') return -1;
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
    const char* keep = std::getenv("STRATA_KEEP_IO_PRIORITY");
    if (keep != nullptr && keep[0] == '1') return -1;
    constexpr int kIoprioWhoProcess = 1;
    constexpr int kIoprioClassShift = 13;
    constexpr int kIoprioPrioMask = (1 << kIoprioClassShift) - 1;
    constexpr int kIoprioClassBe = 2;
    constexpr int kIoprioClassIdle = 3;
    constexpr int kNormalBeLevel = 4;
    const long cur = ::syscall(SYS_ioprio_get, kIoprioWhoProcess, 0);
    if (cur < 0) return -1;
    const int cls = static_cast<int>(cur >> kIoprioClassShift);
    const int prio = static_cast<int>(cur & kIoprioPrioMask);
    int prev = 2;
    if (cls == kIoprioClassIdle) {
        prev = 0;
    } else if (cls == kIoprioClassBe && prio > kNormalBeLevel) {
        prev = 1;
    } else {
        return 2;
    }
    const int want = (kIoprioClassBe << kIoprioClassShift) | kNormalBeLevel;
    if (::syscall(SYS_ioprio_set, kIoprioWhoProcess, 0, want) != 0) {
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
