// Swift T4-6: wait-sensitive MALL prefetch, separate from the unconditional =2 experiment.
#pragma once
#include <cstdint>
#include <cstring>

#if defined(__HIPCC__)
#define STRATA_MALL_HD __host__ __device__
#else
#define STRATA_MALL_HD
#endif

namespace strata::kernels::swift_mall {
inline bool enabled(const char* mode, const char* opt) {
    return mode && opt && std::strcmp(mode, "2") == 0 && std::strcmp(opt, "1") == 0;
}

inline bool window(int tokens, int groups, bool batch, bool profiling, bool all_resident,
                   bool device_hits, bool pruned) {
    return tokens > 1 && groups == 1 && !batch && !profiling && !all_resident && device_hits && !pruned;
}

// Count participating CTAs, not captures, windows or cache hits. No line ownership => no count.
enum Decision : unsigned { touched, resident, ready, invalid, count };

STRATA_MALL_HD inline Decision decide(int entries, int capacity, uint32_t done, uint32_t ring) {
    if (entries < 0 || entries > capacity || capacity <= 0 || !ring) return invalid;
    if (entries == capacity) return resident;
    return done >= ring ? ready : touched;
}

STRATA_MALL_HD inline bool has_word(unsigned long long line, unsigned long long bytes) {
    return bytes >= 4 && line <= ((bytes - 4) >> 7);
}
}  // namespace strata::kernels::swift_mall
#undef STRATA_MALL_HD
