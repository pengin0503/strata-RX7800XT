#pragma once
#include <array>
#include <cstddef>
#include <cstdint>

namespace strata::core {

// A GPU alias is not necessarily a CPU pointer (HIP/CUDA mapped memory
// differs across devices). Only translate a span proved to belong to the
// registered allocation, with overflow-safe range arithmetic.
inline uint8_t* verified_host_alias(uint8_t* cpu, const uint8_t* device, size_t allocation,
                                    const void* alias, size_t bytes) noexcept {
    if (!cpu || !device || !alias || !allocation || !bytes) return nullptr;
    const uintptr_t a = reinterpret_cast<uintptr_t>(alias);
    const uintptr_t d = reinterpret_cast<uintptr_t>(device);
    const uintptr_t h = reinterpret_cast<uintptr_t>(cpu);
    if (a < d || a - d > allocation || bytes > allocation - (a - d) ||
        allocation > UINTPTR_MAX - d || allocation > UINTPTR_MAX - h) return nullptr;
    return cpu + (a - d);
}

template <size_t N>
bool nonoverlapping_host_copies(const std::array<uint8_t*, N>& src,
                                const std::array<uint8_t*, N>& dst,
                                const std::array<size_t, N>& sizes) noexcept {
    auto overlaps = [](const void* a, size_t na, const void* b, size_t nb) {
        if (!na || !nb) return false;
        const uintptr_t x = reinterpret_cast<uintptr_t>(a), y = reinterpret_cast<uintptr_t>(b);
        return x <= y ? y - x < na : x - y < nb;
    };
    for (size_t i = 0; i < N; ++i) {
        if (!sizes[i]) continue;
        if (!src[i] || !dst[i]) return false;
        if (src[i] == dst[i]) continue;
        // Different active destination planes may never race each other,
        // or touch a source plane (including another plane copied in-place).
        for (size_t j = 0; j < N; ++j) {
            if (overlaps(dst[i], sizes[i], src[j], sizes[j]) ||
                (j != i && overlaps(dst[i], sizes[i], dst[j], sizes[j]))) return false;
        }
    }
    return true;
}

} // namespace strata::core
