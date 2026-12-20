#pragma once

#if defined(STRATA_USE_HIP) && defined(__linux__)
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <limits>
#include <optional>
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
            dlclose(h);
        }
        std::fprintf(stderr, "strata: STRATA_VERIFY_ROCTX requested but ROCTx unavailable; ranges UNMEASURED\n");
        return {};
    }
    int (*pop_)() = nullptr;
public:
    explicit VerifyRange(const char* name) {
        static const Api api = load();
        if (name != nullptr && api.push && api.push(name) >= 0) pop_ = api.pop;
    }
    bool active() const { return pop_ != nullptr; }
    ~VerifyRange() { if (pop_) pop_(); }
#else
public:
    explicit VerifyRange(const char*) {}
    bool active() const { return false; }
#endif
    VerifyRange(const VerifyRange&) = delete;
    VerifyRange& operator=(const VerifyRange&) = delete;
};

#if defined(STRATA_USE_HIP) && defined(__linux__)
// Only for separately profiled single-request runs. Drains before the first
// post-TTFT phase and at its 1K boundaries keep async work inside the phase.
// The nested window surrounds Verifier::run, which already syncs before return.
class SwiftPhases {
    const char* id_;
    char label_[96]{}, window_[128]{};
    std::optional<VerifyRange> phase_, verify_;
    long long boundary_ = 1024;
public:
    explicit SwiftPhases(const char* id) : id_(id) {}
    template<class Drain>
    bool begin(long long emitted, Drain drain) {
        if (!id_ || emitted <= 0 || phase_) return true;
        if (emitted == 1 && !drain()) return false;
        std::snprintf(label_, sizeof label_, "strata.swift.%s.phase.%lld", id_, emitted + 1);
        if (!phase_.emplace(label_).active()) {
            phase_.reset();
            return false;
        }
        return true;
    }
    bool window(long long round, long long emitted, int rows, bool suffix) {
        if (!phase_) return true;
        std::snprintf(window_, sizeof window_, "strata.swift.%s.verify.%lld.%lld.%d.%d",
                      id_, round, emitted, rows, int(suffix));
        if (!verify_.emplace(window_).active()) {
            verify_.reset();
            return false;
        }
        return true;
    }
    void verified() { verify_.reset(); }
    template<class Drain>
    bool finish(long long emitted, Drain drain) {
        if (!phase_ || emitted < boundary_) return true;
        if (!drain()) return false;
        phase_.reset();
        constexpr long long kStep = 1024;
        constexpr long long kMaxLL = (std::numeric_limits<long long>::max)();
        boundary_ = (emitted <= kMaxLL - kStep) ? (((emitted / kStep) + 1) * kStep) : kMaxLL;
        return true;
    }
};
#endif

}  // namespace strata::core
