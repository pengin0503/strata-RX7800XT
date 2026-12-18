#pragma once

// Shared CUDA sm_75+ PTX tensor-core & cp.async device primitives with clean
// HIP and Host stubs. Matches ling32_dev.cuh and ling32_mla_exp.cu contracts.

#include <cstdint>
#include <cstring>

#if defined(__HIPCC__) || defined(STRATA_USE_HIP)
#include <hip/hip_fp16.h>
#elif defined(__CUDACC__)
#include <cuda_fp16.h>
#endif

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_PTX_DEV __device__ __forceinline__
#else
#define STRATA_PTX_DEV inline
#endif

namespace strata::kernels::ptx {

/// Convert generic shared-memory pointer to 32-bit shared-space address (PTX).
STRATA_PTX_DEV uint32_t smem_u32(const void* p) {
#if defined(__CUDA_ARCH__) && !defined(STRATA_USE_HIP)
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
#else
    (void) p;
    return 0u;
#endif
}

/// FP16xFP16 -> FP32 warp MMA m16n8k16 (sm_80+ native; sm_75 Turing dual m16n8k8).
STRATA_PTX_DEV void mma_m16n8k16_f32_f16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && !defined(STRATA_USE_HIP) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#elif defined(__CUDA_ARCH__) && !defined(STRATA_USE_HIP) && (__CUDA_ARCH__ >= 750)
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(b0));
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[2]), "r"(a[3]), "r"(b1));
#else
    (void) c;
    (void) a;
    (void) b0;
    (void) b1;
#endif
}

/// ldmatrix.sync.aligned.m8n8.x4.shared.b16 (sm_75+).
STRATA_PTX_DEV void ldmatrix_x4(uint32_t (&r)[4], const void* p) {
#if defined(__CUDA_ARCH__) && !defined(STRATA_USE_HIP) && (__CUDA_ARCH__ >= 750)
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
        : "r"(smem_u32(p)));
#else
    (void) p;
    r[0] = r[1] = r[2] = r[3] = 0u;
#endif
}

/// ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 (sm_75+).
STRATA_PTX_DEV void ldmatrix_x4_trans(uint32_t (&r)[4], const void* p) {
#if defined(__CUDA_ARCH__) && !defined(STRATA_USE_HIP) && (__CUDA_ARCH__ >= 750)
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
        : "r"(smem_u32(p)));
#else
    (void) p;
    r[0] = r[1] = r[2] = r[3] = 0u;
#endif
}

/// 4-byte global -> shared copy (cp.async.ca on sm_80+; register copy fallback).
STRATA_PTX_DEV void cp_async_4(void* smem_dst, const void* gsrc) {
#if defined(__CUDA_ARCH__) && !defined(STRATA_USE_HIP) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n"
                 :: "r"(smem_u32(smem_dst)), "l"(gsrc));
#elif defined(__CUDACC__) || defined(__HIPCC__)
    *static_cast<uint32_t*>(smem_dst) = *static_cast<const uint32_t*>(gsrc);
#else
    std::memcpy(smem_dst, gsrc, 4);
#endif
}

/// 16-byte global -> shared copy (cp.async.cg on sm_80+; register copy fallback).
STRATA_PTX_DEV void cp_async_16(void* smem_dst, const void* gsrc) {
#if defined(__CUDA_ARCH__) && !defined(STRATA_USE_HIP) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(smem_u32(smem_dst)), "l"(gsrc));
#elif defined(__CUDACC__) || defined(__HIPCC__)
    *static_cast<uint4*>(smem_dst) = *static_cast<const uint4*>(gsrc);
#else
    std::memcpy(smem_dst, gsrc, 16);
#endif
}

/// Commit current cp.async group (sm_80+; no-op elsewhere).
STRATA_PTX_DEV void cp_async_commit() {
#if defined(__CUDA_ARCH__) && !defined(STRATA_USE_HIP) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

/// Wait until at most N cp.async groups remain in flight (sm_80+; no-op elsewhere).
template <int N>
STRATA_PTX_DEV void cp_async_wait() {
#if defined(__CUDA_ARCH__) && !defined(STRATA_USE_HIP) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
#endif
}

#if defined(__CUDACC__) || defined(__HIPCC__)
/// Reinterpret a packed __half2 as raw 32-bit unsigned integer bits.
STRATA_PTX_DEV uint32_t pack_half2_bits(__half2 h) {
    uint32_t bits = 0u;
    __builtin_memcpy(&bits, &h, sizeof(bits));
    return bits;
}
#endif

/// Pack two FP32 values into a packed __half2 (round-to-nearest-even) as uint32_t bits.
STRATA_PTX_DEV uint32_t pack_half2_bits(float a, float b) {
#if defined(__CUDACC__) || defined(__HIPCC__)
    return pack_half2_bits(__floats2half2_rn(a, b));
#else
    (void) a;
    (void) b;
    return 0u;
#endif
}

/// Split two FP32 values into hi + lo (scaled by 2048) packed __half2 bit pairs
/// for ~22-bit precision tensor-core MLA / GEMM paths (x ~= hi + lo / 2048).
STRATA_PTX_DEV void split_f32_to_f16x2(float x0, float x1, uint32_t& hi, uint32_t& lo) {
#if defined(__CUDACC__) || defined(__HIPCC__)
    const __half2 h = __floats2half2_rn(x0, x1);
    const float2 hf = __half22float2(h);
    hi = pack_half2_bits(h);
    lo = pack_half2_bits(__floats2half2_rn((x0 - hf.x) * 2048.0f, (x1 - hf.y) * 2048.0f));
#else
    (void) x0;
    (void) x1;
    hi = 0u;
    lo = 0u;
#endif
}

}  // namespace strata::kernels::ptx

#undef STRATA_PTX_DEV
