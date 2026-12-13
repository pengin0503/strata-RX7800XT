#pragma once

#if defined(STRATA_USE_HIP) && defined(__linux__)
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#endif

namespace strata::core {

// Host ranges only. No HIP calls, events, stream waits or mandatory profiler
// dependency. Pair on this thread even on early returns; never enter capture.
class VerifyRange {
#if defined(STRATA_USE_HIP) && defined(__linux__)
    struct Api {
        int (*push)(const char*);
        int (*pop)();
    };
    static Api load() {
        const char* v = std::getenv("STRATA_VERIFY_ROCTX");
        if (!v || std::strcmp(v, "1") != 0) return {};
        // Keep the profiler's callbacks valid through process shutdown.
        if (void* h = dlopen("librocprofiler-sdk-roctx.so.1", RTLD_LAZY | RTLD_LOCAL)) {
            const Api api{reinterpret_cast<decltype(Api::push)>(dlsym(h, "roctxRangePushA")),
                          reinterpret_cast<decltype(Api::pop)>(dlsym(h, "roctxRangePop"))};
            if (api.push && api.pop) return api;
        }
        std::fprintf(stderr, "strata: STRATA_VERIFY_ROCTX requested but ROCTx unavailable; ranges UNMEASURED\n");
        return {};
    }
    int (*pop_)() = nullptr;
public:
    explicit VerifyRange(const char* name) {
        static const Api api = load();
        if (api.push && api.push(name) >= 0) pop_ = api.pop;
    }
    ~VerifyRange() { if (pop_) pop_(); }
#else
public:
    explicit VerifyRange(const char*) {}
#endif
    VerifyRange(const VerifyRange&) = delete;
    VerifyRange& operator=(const VerifyRange&) = delete;
};

}  // namespace strata::core
