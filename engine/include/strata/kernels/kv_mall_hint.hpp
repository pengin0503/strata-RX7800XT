#pragma once
// include/strata/kernels/kv_mall_hint.hpp
// Quantization- & model-agnostic KV-cache / activation MALL residency & non-temporal streaming helpers.
//
// Target invariants:
//   - AMD Radeon RX 7800 XT (gfx1101, Wave32, 64 MiB MALL): strictly enforces <= 52 MiB safe MALL pin cap.
//   - CUDA sm_86 parity: compiles cleanly under both HIP (ROCm 10.2) and CUDA (nvcc), using __ldcs on CUDA
//     and __builtin_nontemporal_load on AMD HIP when non-temporal streaming is selected.
//   - Dynamic runtime toggle: reads STRATA_UNIVERSAL_KV_MALL_HINT via std::getenv on EVERY call (default OFF,
//     never static-cached) so runtime A/B toggling works without process restart.

#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace strata::kernels {

/// RX 7800 XT (gfx1101) safe MALL working-set cap (52 MiB out of 64 MiB physical Infinity Cache).
inline constexpr uint64_t kUniversalKvMallSafeCapBytes = 52ULL * 1024ULL * 1024ULL;

/// Dynamic env var name (default OFF).
inline constexpr const char* kEnvUniversalKvMallHint = "STRATA_UNIVERSAL_KV_MALL_HINT";

/// Dynamic check: reads STRATA_UNIVERSAL_KV_MALL_HINT on every call (default OFF).
inline bool universal_kv_mall_hint_enabled() noexcept {
    const char* v = std::getenv(kEnvUniversalKvMallHint);
    if (v == nullptr || v[0] == '\0') return false;
    return v[0] == '1' || v[0] == 't' || v[0] == 'T' || v[0] == 'y' || v[0] == 'Y';
}

enum class KvMallPolicy : uint8_t {
    Default = 0,       ///< Toggle OFF: standard cached __ldg path
    HotResident = 1,   ///< Toggle ON & working set <= 52 MiB MALL safe cap: keep hot in MALL via __ldg
    ColdStreamNT = 2   ///< Toggle ON & working set >  52 MiB MALL safe cap: stream via NT load to avoid MALL thrash
};

/// Selects the cache-residency policy for a KV/activation working set of `active_bytes`.
inline KvMallPolicy select_kv_mall_policy(uint64_t active_bytes,
                                          uint64_t mall_cap_bytes = kUniversalKvMallSafeCapBytes) noexcept {
    if (!universal_kv_mall_hint_enabled()) return KvMallPolicy::Default;
    return (active_bytes <= mall_cap_bytes) ? KvMallPolicy::HotResident : KvMallPolicy::ColdStreamNT;
}

/// Dispatchers with only cached vs NT loads need not distinguish Default
/// from HotResident. For a hot set both arms use exactly the same kernel;
/// for a cold set sample the runtime flag once, never cache it across calls.
inline bool kv_mall_stream_nt(uint64_t active_bytes) noexcept {
    return active_bytes > kUniversalKvMallSafeCapBytes && universal_kv_mall_hint_enabled();
}

/// Overflow-safe byte-size estimate for K+V working sets across arbitrary GQA/MQA/MHA ratios and head_dim.
inline uint64_t estimate_kv_working_set_bytes(int64_t n_queries, int64_t n_cells, int64_t n_head_kv,
                                              uint64_t bytes_per_cell_per_kvh) noexcept {
    if (n_queries <= 0 || n_cells <= 0 || n_head_kv <= 0 || bytes_per_cell_per_kvh == 0u) return 0u;
    const uint64_t a = static_cast<uint64_t>(n_queries);
    const uint64_t b = static_cast<uint64_t>(n_cells);
    const uint64_t c = static_cast<uint64_t>(n_head_kv);
    constexpr uint64_t kMax = ~uint64_t{0};
    if (a > kMax / b) return kMax;
    const uint64_t ab = a * b;
    if (ab > kMax / c) return kMax;
    const uint64_t abc = ab * c;
    if (abc > kMax / bytes_per_cell_per_kvh) return kMax;
    return abc * bytes_per_cell_per_kvh;
}

#if defined(__CUDACC__) || defined(__HIPCC__)

namespace detail {

template <typename T>
__device__ __forceinline__ T kv_load_scalar_nt(const T* ptr) {
#if defined(__HIP_DEVICE_COMPILE__)
#if defined(__has_builtin)
#if __has_builtin(__builtin_nontemporal_load)
    return __builtin_nontemporal_load(ptr);
#else
    return __ldg(ptr);
#endif
#else
    return __ldg(ptr);
#endif
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
    return __ldcs(ptr);
#else
    return *ptr;
#endif
}

template <typename T>
__device__ __forceinline__ T kv_load_scalar_cached(const T* ptr) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    return __ldg(ptr);
#else
    return *ptr;
#endif
}

}  // namespace detail

template <bool NT>
__device__ __forceinline__ uint16_t kv_load_u16(const uint16_t* ptr) {
    if constexpr (NT) return detail::kv_load_scalar_nt(ptr);
    else return detail::kv_load_scalar_cached(ptr);
}

template <bool NT>
__device__ __forceinline__ int8_t kv_load_i8(const int8_t* ptr) {
    if constexpr (NT) return detail::kv_load_scalar_nt(ptr);
    else return detail::kv_load_scalar_cached(ptr);
}

template <bool NT>
__device__ __forceinline__ uint8_t kv_load_u8(const uint8_t* ptr) {
    if constexpr (NT) return detail::kv_load_scalar_nt(ptr);
    else return detail::kv_load_scalar_cached(ptr);
}

template <bool NT>
__device__ __forceinline__ uint32_t kv_load_u32(const uint32_t* ptr) {
    if constexpr (NT) return detail::kv_load_scalar_nt(ptr);
    else return detail::kv_load_scalar_cached(ptr);
}

template <bool NT>
__device__ __forceinline__ uint64_t kv_load_u64(const uint64_t* ptr) {
    if constexpr (NT) return detail::kv_load_scalar_nt(ptr);
    else return detail::kv_load_scalar_cached(ptr);
}

template <bool NT>
__device__ __forceinline__ uint2 kv_load_u2(const uint2* ptr) {
    if constexpr (NT) {
#if defined(__HIP_DEVICE_COMPILE__)
        // Load as 64-bit integer for Clang __builtin_nontemporal_load compatibility (struct types are rejected).
        const uint64_t bits = detail::kv_load_scalar_nt(reinterpret_cast<const uint64_t*>(ptr));
        uint2 out;
        memcpy(&out, &bits, sizeof(out));
        return out;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
        return __ldcs(ptr);
#else
        return *ptr;
#endif
    } else {
        return detail::kv_load_scalar_cached(ptr);
    }
}

template <bool NT>
__device__ __forceinline__ uint4 kv_load_u4(const uint4* ptr) {
    if constexpr (NT) {
#if defined(__HIP_DEVICE_COMPILE__)
        const uint64_t* p64 = reinterpret_cast<const uint64_t*>(ptr);
        const uint64_t lo = detail::kv_load_scalar_nt(p64 + 0);
        const uint64_t hi = detail::kv_load_scalar_nt(p64 + 1);
        uint4 out;
        uint64_t raw[2] = {lo, hi};
        memcpy(&out, raw, sizeof(out));
        return out;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
        return __ldcs(ptr);
#else
        return *ptr;
#endif
    } else {
        return detail::kv_load_scalar_cached(ptr);
    }
}

template <bool NT>
__device__ __forceinline__ float4 kv_load_f4(const float4* ptr) {
    if constexpr (NT) {
#if defined(__HIP_DEVICE_COMPILE__)
        const uint64_t* p64 = reinterpret_cast<const uint64_t*>(ptr);
        const uint64_t lo = detail::kv_load_scalar_nt(p64 + 0);
        const uint64_t hi = detail::kv_load_scalar_nt(p64 + 1);
        float4 out;
        uint64_t raw[2] = {lo, hi};
        memcpy(&out, raw, sizeof(out));
        return out;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
        return __ldcs(ptr);
#else
        return *ptr;
#endif
    } else {
        return detail::kv_load_scalar_cached(ptr);
    }
}

#endif  // defined(__CUDACC__) || defined(__HIPCC__)

}  // namespace strata::kernels
