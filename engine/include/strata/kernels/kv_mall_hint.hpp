#pragma once
// include/strata/kernels/kv_mall_hint.hpp
// Quantization- & model-agnostic KV-cache / activation MALL residency & non-temporal streaming helpers.
//
// Target invariants:
//   - AMD Radeon RX 7800 XT (gfx1101, Wave32, 64 MiB MALL): strictly enforces <= 52 MiB safe MALL pin cap.
//   - CUDA sm_86 parity: compiles cleanly under both HIP (ROCm 10.2) and CUDA (nvcc), using __ldcs on CUDA
//     and GFX11 global_load_b{32,64} dlc (L1/L2 bypass, MALL-safe) on AMD HIP when streaming is selected.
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

/// Overflow-safe addition for combining multi-buffer MALL working-set estimates.
inline constexpr uint64_t saturating_add_u64(uint64_t a, uint64_t b) noexcept {
    constexpr uint64_t kMax = ~uint64_t{0};
    return (a > kMax - b) ? kMax : (a + b);
}

/// Selects the cache-residency policy for a KV/activation working set of `active_bytes`.
/// Enforces the <= 52 MiB RX 7800 XT (gfx1101) MALL safe cap even if a caller passes a larger value.
inline KvMallPolicy select_kv_mall_policy(uint64_t active_bytes,
                                          uint64_t mall_cap_bytes = kUniversalKvMallSafeCapBytes) noexcept {
    if (!universal_kv_mall_hint_enabled()) return KvMallPolicy::Default;
    const uint64_t safe_cap = (mall_cap_bytes > kUniversalKvMallSafeCapBytes) ? kUniversalKvMallSafeCapBytes : mall_cap_bytes;
    return (active_bytes <= safe_cap) ? KvMallPolicy::HotResident : KvMallPolicy::ColdStreamNT;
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
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    if constexpr (sizeof(T) == 4) {
        uint32_t bits = 0u;
        asm volatile(
            "global_load_b32 %0, %1, off dlc\n\t"
            "s_waitcnt vmcnt(0)"
            : "=v"(bits)
            : "v"(ptr)
            : "memory");
        T val;
        std::memcpy(&val, &bits, sizeof(T));
        return val;
    } else if constexpr (sizeof(T) == 8) {
        uint64_t bits = 0ull;
        asm volatile(
            "global_load_b64 %0, %1, off dlc\n\t"
            "s_waitcnt vmcnt(0)"
            : "=v"(bits)
            : "v"(ptr)
            : "memory");
        T val;
        std::memcpy(&val, &bits, sizeof(T));
        return val;
    } else {
        return __ldg(ptr);
    }
#elif defined(__HIP_DEVICE_COMPILE__)
    return __ldg(ptr);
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
        // Load as 64-bit integer so GFX11 global_load_b64 dlc can be used directly.
        const uint64_t bits = detail::kv_load_scalar_nt(reinterpret_cast<const uint64_t*>(ptr));
        uint2 out;
        out.x = static_cast<uint32_t>(bits & 0xFFFFFFFFull);
        out.y = static_cast<uint32_t>(bits >> 32);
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
        out.x = static_cast<uint32_t>(lo & 0xFFFFFFFFull);
        out.y = static_cast<uint32_t>(lo >> 32);
        out.z = static_cast<uint32_t>(hi & 0xFFFFFFFFull);
        out.w = static_cast<uint32_t>(hi >> 32);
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
        out.x = __uint_as_float(static_cast<uint32_t>(lo & 0xFFFFFFFFull));
        out.y = __uint_as_float(static_cast<uint32_t>(lo >> 32));
        out.z = __uint_as_float(static_cast<uint32_t>(hi & 0xFFFFFFFFull));
        out.w = __uint_as_float(static_cast<uint32_t>(hi >> 32));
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
