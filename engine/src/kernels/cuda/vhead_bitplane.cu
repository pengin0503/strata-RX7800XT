// src/kernels/cuda/vhead_bitplane.cu - Clean-room MIT exact 2-stage bit-plane LM head (Q8_0 & Q6_K).
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Derived strictly from NVIDIA PTX ISA mma.sync.aligned.m16n8k32 / m16n8k16 (sm_80+), AMD RDNA3 Wave32
// sdot4 + DPP butterfly (gfx1101), and Cauchy-Schwarz interval bounds on exact bit-plane decompositions:
//   - Q8_0 (int8 w in [-128..127]): w = 16 * hi4 + 8 + lo_c, hi4 = w >> 4 in [-8..7], lo_c = (w & 15) - 8 in [-8..7].
//   - Q6_K (int6 q in [-32..31]):   q =  4 * hi4 + 2 + lo_c, hi4 = q >> 2 in [-8..7], lo_c = (q &  3) - 2 in [-2..1].
//
// Overflow-free 2-stage tile-bound architecture (zero candidate list, minimal atomic contention):
//   - Stage 1 streams ONLY the coalesced 4-bit hi_tiled plane (~half bandwidth; optionally non-temporal when
//     weights >= 32 MiB to protect RX 7800 XT's 64 MiB MALL) across all T = 1..16 tokens simultaneously, computing
//     exact per-tile upper bound `tile_hi[t][tile] = max_{r in tile} hi(r,t)` (only 993 KB for 248K vocab x 16
//     tokens -> stays resident in L2/MALL!) and global lower bound
//     `g_max_lo[t] = max_r (approx(r, t) - rho[r] * ||x_t||_2)` with CTA-level pre-reduction (1 atomic per CTA).
//   - Stage 2 scans `tile_hi[t][tile] >= g_max_lo[t]` across all SMs/CUs and evaluates the exact dot product ONLY
//     on surviving 16-row tiles (typically 1..4 tiles per token), reducing the exact argmax via an order-preserving
//     64-bit atomicMax (lowest row index wins ties). Zero false negatives, exact KLD = 0 target parity.
#include "strata/kernels/vhead_bitplane.hpp"
#include "strata/kernels/dp4a.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#if defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "vhead_bitplane requires Wave32 on RX 7800 XT (gfx1101)");
#endif

#include "strata/core/hip_wave32_primitives.cuh"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::kernels {

struct BitplaneHeadHandle {
    int type = 0;            // 8 = Q8_0, 14 = Q6_K
    int n_in = 0;
    int n_out = 0;
    int n_tiles = 0;         // (n_out + 15) / 16
    int nb32 = 0;            // n_in / 32
    int n_scales = 0;        // Q8_0: n_in / 32; Q6_K: n_in / 16
    const void* raw_w = nullptr;
    void* planes_buf = nullptr;    // Single 256B-aligned slab owning hi_tiled + d_tiled + rho
    void* scratch_buf = nullptr;   // Single 256B-aligned slab owning all per-step scratch buffers
    void* hi_tiled = nullptr;      // Q8_0: uint2[n_tiles * nb32 * 32]; Q6_K: uint32_t[n_tiles * n_scales * 32]
    uint16_t* d_tiled = nullptr;   // uint16_t[n_tiles * n_scales * 16]
    float* rho = nullptr;          // float[n_out] exact residual L2 norm * (1 + safety)
    static constexpr int kMaxT = 16;
    float* d_x_norm = nullptr;     // [16]
    float* d_x_sum = nullptr;      // [16][n_scales]
    int32_t* d_max_lo = nullptr;   // [16] ordered-int32 for atomicMax
    float* d_tile_hi = nullptr;    // [16][n_tiles] (~993 KB for 248K vocab x 16 tokens)
    unsigned long long* d_best = nullptr; // [16] packed (ordered_u32(val) << 32) | (~row)
    uint32_t* d_nonfinite = nullptr;      // [16] non-zero if any non-finite norm/bound/logit occurred
    size_t stream_bytes = 0;       // hi_bytes + d_bytes (compared against 32 MiB NT streaming threshold)
    size_t total_bytes = 0;
};

namespace {

constexpr int kTypeQ8_0 = 8;
constexpr int kTypeQ6_K = 14;
constexpr float kBoundSafety = 1.0005f;

struct Q81Block {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81Block) == 36);

#if !defined(__HIPCC__) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800)
#define STRATA_VHEAD_SM80 1
#else
#define STRATA_VHEAD_SM80 0
#endif

#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
#define STRATA_VHEAD_HIP_WAVE32 1
#else
#define STRATA_VHEAD_HIP_WAVE32 0
#endif

constexpr size_t align_up_256(size_t n) noexcept {
    return (n + 255u) & ~size_t(255u);
}

// Tri-state env parser: -1 = unset/empty, 0 = explicitly false/0, 1 = explicitly true/non-zero.
int parse_env_tristate(const char* name) noexcept {
    const char* s = std::getenv(name);
    if (s == nullptr || s[0] == '\0') return -1;
    auto eq_ci = [](const char* a, const char* b) noexcept {
        for (; *a && *b; ++a, ++b) {
            const char ca = (*a >= 'A' && *a <= 'Z') ? static_cast<char>(*a - 'A' + 'a') : *a;
            if (ca != *b) return false;
        }
        return *a == '\0' && *b == '\0';
    };
    if (eq_ci(s, "true") || eq_ci(s, "yes") || eq_ci(s, "on")) return 1;
    if (eq_ci(s, "false") || eq_ci(s, "no") || eq_ci(s, "off")) return 0;
    char* end = nullptr;
    const long v = std::strtol(s, &end, 10);
    if (end != s && *end == '\0') return (v != 0) ? 1 : 0;
    return 0;
}

// Lock-free atomic env cache: -2 = uninitialized, -1 = unset, 0 = false, 1 = true.
int cached_env_tristate(std::atomic<int>& slot, const char* name) noexcept {
    int v = slot.load(std::memory_order_relaxed);
    if (v == -2) {
        v = parse_env_tristate(name);
        slot.store(v, std::memory_order_relaxed);
    }
    return v;
}

int lm_head_nt_stream_tristate() noexcept {
    static std::atomic<int> cache{-2};
    return cached_env_tristate(cache, "STRATA_LM_HEAD_NT_STREAM");
}

int shelf_sampler_opt_tristate() noexcept {
    static std::atomic<int> cache{-2};
    return cached_env_tristate(cache, "STRATA_SHELF_SAMPLER_OPT");
}

template <typename T>
__device__ __forceinline__ T vhead_load_scalar_nt(const T* ptr) {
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

template <bool NT, typename T>
__device__ __forceinline__ T vhead_ld(const T* ptr) {
    if constexpr (NT) return vhead_load_scalar_nt(ptr);
    else return __ldg(ptr);
}

template <bool NT>
__device__ __forceinline__ uint2 vhead_ld_u2(const uint2* ptr) {
    if constexpr (NT) {
#if defined(__HIP_DEVICE_COMPILE__)
        // Load as 64-bit integer for Clang __builtin_nontemporal_load compatibility (struct types are rejected).
        const uint64_t bits = vhead_load_scalar_nt(reinterpret_cast<const uint64_t*>(ptr));
        return make_uint2(static_cast<uint32_t>(bits & 0xFFFFFFFFull), static_cast<uint32_t>(bits >> 32));
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
        return __ldcs(ptr);
#else
        return *ptr;
#endif
    } else {
        return __ldg(ptr);
    }
}

__device__ __forceinline__ float vhead_neg_inf() {
    return __int_as_float(static_cast<int>(0xff800000u));
}

__device__ __forceinline__ float vhead_pos_inf() {
    return __int_as_float(0x7f800000);
}

__device__ __forceinline__ int32_t float_to_ordered(float f) {
    int32_t i = __float_as_int(f);
    // Canonicalize -0.0f to +0.0f so exact zero ties preserve lowest-row-index ordering (KLD = 0).
    if (i == static_cast<int32_t>(0x80000000u)) i = 0;
    return i >= 0 ? i : (i ^ 0x7fffffff);
}

__device__ __forceinline__ float ordered_to_float(int32_t o) {
    return __int_as_float(o >= 0 ? o : (o ^ 0x7fffffff));
}

__device__ __forceinline__ uint32_t float_to_u32_ordered(float f) {
    return (uint32_t) float_to_ordered(f) ^ 0x80000000u;
}

__device__ __forceinline__ unsigned long long pack_val_row(float val, int32_t row) {
    return ((unsigned long long) float_to_u32_ordered(val) << 32) | (unsigned long long) (0xFFFFFFFFu - (uint32_t) row);
}

__device__ __forceinline__ void atomic_max_float(int32_t* addr, float val) {
    atomicMax(addr, float_to_ordered(val));
}

__device__ __forceinline__ uint32_t unpack_s4x4(uint16_t p) {
    const uint32_t v = (uint32_t) (p & 0x000Fu) |
                       ((uint32_t) (p & 0x00F0u) << 4) |
                       ((uint32_t) (p & 0x0F00u) << 8) |
                       ((uint32_t) (p & 0xF000u) << 12);
    return v | ((v & 0x08080808u) * 0x1Eu);
}

#if STRATA_VHEAD_SM80
__device__ __forceinline__ void mma_s8_m16n8k32(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_s8_m16n8k16(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(b0));
}
#endif

// ---- Load-time lossless tiled repack kernels ----

__device__ __forceinline__ uint16_t pack_q8_hi4(const int8_t* qs, int k0) {
    const uint16_t h0 = (uint16_t) ((qs[k0 + 0] >> 4) & 0xF);
    const uint16_t h1 = (uint16_t) ((qs[k0 + 1] >> 4) & 0xF);
    const uint16_t h2 = (uint16_t) ((qs[k0 + 2] >> 4) & 0xF);
    const uint16_t h3 = (uint16_t) ((qs[k0 + 3] >> 4) & 0xF);
    return (uint16_t) (h0 | (h1 << 4) | (h2 << 8) | (h3 << 12));
}

__device__ __forceinline__ void repack_q8_0_row(bool valid, const uint8_t* src_row, int b, int tig,
                                                uint16_t* d_dst, uint16_t& p_lo, uint16_t& p_hi, double& err_sq) {
    if (!valid) {
        if (tig == 0) *d_dst = 0;
        return;
    }
    const uint8_t* blk = src_row + (size_t) b * 34u;
    const uint16_t d_bits = (uint16_t) blk[0] | ((uint16_t) blk[1] << 8);
    const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
    p_lo = pack_q8_hi4(qs, tig * 4);
    p_hi = pack_q8_hi4(qs, 16 + tig * 4);
    if (tig == 0) *d_dst = d_bits;
    const float d = __half2float(__ushort_as_half(d_bits));
    int lsq = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int c0 = ((int) qs[tig * 4 + j] & 15) - 8;
        const int c1 = ((int) qs[16 + tig * 4 + j] & 15) - 8;
        lsq += c0 * c0 + c1 * c1;
    }
    err_sq += (double) d * (double) d * (double) lsq;
}

__device__ __forceinline__ void finalize_row_rho(bool v0, bool v1, int r0, int r1, int tig,
                                                 double err_sq0, double err_sq1, float* rho) {
    err_sq0 += strata::core::wave32_shfl_xor_f64<1>(err_sq0);
    err_sq0 += strata::core::wave32_shfl_xor_f64<2>(err_sq0);
    err_sq1 += strata::core::wave32_shfl_xor_f64<1>(err_sq1);
    err_sq1 += strata::core::wave32_shfl_xor_f64<2>(err_sq1);
    if (tig == 0) {
        if (v0) rho[r0] = (float) sqrt(err_sq0) * kBoundSafety;
        if (v1) rho[r1] = (float) sqrt(err_sq1) * kBoundSafety;
    }
}

__global__ void __launch_bounds__(256, 2) repack_q8_0_tiled_kernel(const uint8_t* __restrict__ src, uint2* __restrict__ hi_tiled,
                                         uint16_t* __restrict__ d_tiled, float* __restrict__ rho,
                                         int n_in, int n_out) {
    const int tile = (int) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (tile >= ((n_out + 15) >> 4)) return;
    const int lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3, nb = n_in >> 5;
    const int r0 = tile * 16 + g, r1 = r0 + 8;
    const bool v0 = r0 < n_out, v1 = r1 < n_out;
    const uint8_t* src0 = src + (size_t) (v0 ? r0 : 0) * (size_t) nb * 34u;
    const uint8_t* src1 = src + (size_t) (v1 ? r1 : 0) * (size_t) nb * 34u;

    double err_sq0 = 0.0, err_sq1 = 0.0;
    for (int b = 0; b < nb; ++b) {
        uint16_t p00 = 0, p01 = 0, p10 = 0, p11 = 0;
        uint16_t* dt = d_tiled + ((size_t) tile * nb + b) * 16u;
        repack_q8_0_row(v0, src0, b, tig, dt + g, p00, p01, err_sq0);
        repack_q8_0_row(v1, src1, b, tig, dt + 8 + g, p10, p11, err_sq1);
        hi_tiled[((size_t) tile * nb + b) * 32 + lane] =
            make_uint2((uint32_t) p00 | ((uint32_t) p10 << 16), (uint32_t) p01 | ((uint32_t) p11 << 16));
    }
    finalize_row_rho(v0, v1, r0, r1, tig, err_sq0, err_sq1, rho);
}

// Hoists Q6_K sub-block pointer/shift arithmetic out of element loops (zero branches per element).
struct Q6KSub {
    const uint8_t* ql;
    const uint8_t* qh;
    int ql_shift;
    int qh_shift;

    __device__ __forceinline__ Q6KSub(const uint8_t* blk, int sub) {
        const int n = sub >> 3;
        const int rem = sub & 7;
        const int qid = rem >> 1;
        const int l0 = (rem & 1) * 16;
        ql = blk + 64 * n + ((qid & 1) ? 32 : 0) + l0;
        qh = blk + 128 + 32 * n + l0;
        ql_shift = (qid >= 2) ? 4 : 0;
        qh_shift = 2 * qid;
    }

    template <bool NT = false>
    __device__ __forceinline__ int elem(int j) const {
        const uint8_t low4 = (vhead_ld<NT>(ql + j) >> ql_shift) & 0x0Fu;
        const uint8_t hi2 = (vhead_ld<NT>(qh + j) >> qh_shift) & 0x03u;
        return (int) (low4 | (hi2 << 4)) - 32;
    }
};

__device__ __forceinline__ void repack_q6_k_row(bool valid, const uint8_t* src_row, int sb, int sub, int tig,
                                                uint16_t* d_dst, uint16_t& p_out, double& err_sq) {
    if (!valid) {
        if (tig == 0) *d_dst = 0;
        return;
    }
    const uint8_t* blk = src_row + (size_t) sb * 210u;
    const int8_t sc = reinterpret_cast<const int8_t*>(blk + 192)[sub];
    const float d_all = __half2float(__ushort_as_half((uint16_t) blk[208] | ((uint16_t) blk[209] << 8)));
    const float d_sub = d_all * (float) sc;
    const __half d_h = __float2half_rn(d_sub);
    const float d_q = __half2float(d_h);
    if (tig == 0) *d_dst = __half_as_ushort(d_h);
    const double d_err = fabs((double) d_sub - (double) d_q);
    const Q6KSub dec(blk, sub);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int v = dec.elem(tig * 4 + j);
        p_out |= (uint16_t) (((v >> 2) & 0xF) << (4 * j));
        const int c = (v & 3) - 2;
        const double e = (double) d_q * (double) c + d_err * (double) abs(v);
        err_sq += e * e;
    }
}

__global__ void __launch_bounds__(256, 2) repack_q6_k_tiled_kernel(const uint8_t* __restrict__ src, uint32_t* __restrict__ hi_tiled,
                                         uint16_t* __restrict__ d_tiled, float* __restrict__ rho,
                                         int n_in, int n_out) {
    const int tile = (int) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (tile >= ((n_out + 15) >> 4)) return;
    const int lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
    const int nsb = n_in >> 8, n_scales = n_in >> 4;
    const int r0 = tile * 16 + g, r1 = r0 + 8;
    const bool v0 = r0 < n_out, v1 = r1 < n_out;
    const uint8_t* src0 = src + (size_t) (v0 ? r0 : 0) * (size_t) nsb * 210u;
    const uint8_t* src1 = src + (size_t) (v1 ? r1 : 0) * (size_t) nsb * 210u;

    double err_sq0 = 0.0, err_sq1 = 0.0;
    for (int gsub = 0; gsub < n_scales; ++gsub) {
        uint16_t p0 = 0, p1 = 0;
        uint16_t* dt = d_tiled + ((size_t) tile * n_scales + gsub) * 16u;
        repack_q6_k_row(v0, src0, gsub >> 4, gsub & 15, tig, dt + g, p0, err_sq0);
        repack_q6_k_row(v1, src1, gsub >> 4, gsub & 15, tig, dt + 8 + g, p1, err_sq1);
        hi_tiled[((size_t) tile * n_scales + gsub) * 32 + lane] = (uint32_t) p0 | ((uint32_t) p1 << 16);
    }
    finalize_row_rho(v0, v1, r0, r1, tig, err_sq0, err_sq1, rho);
}

// ---- Per-step prep kernel ----
template <bool IS_Q6K>
__global__ void __launch_bounds__(128, 4) vhead_prep_kernel(const Q81Block* __restrict__ xq, int n_in, int T,
                                  float* __restrict__ x_norm, float* __restrict__ x_sum,
                                  int32_t* __restrict__ d_max_lo, unsigned long long* __restrict__ d_best,
                                  uint32_t* __restrict__ d_nonfinite) {
    const int t = (int) blockIdx.x;
    if (t >= T) return;
    const int tid = (int) threadIdx.x;
    const int nb32 = n_in >> 5;
    const Q81Block* xt = xq + (size_t) t * (size_t) nb32;
    const int n_scales = IS_Q6K ? (n_in >> 4) : nb32;

    if (tid == 0) {
        d_max_lo[t] = float_to_ordered(vhead_neg_inf());
        d_best[t] = 0ull;
        d_nonfinite[t] = 0u;
    }

    double sq = 0.0;
    constexpr int kOnes4 = 0x01010101;
    for (int b = tid; b < nb32; b += blockDim.x) {
        const float dx = __low2float(xt[b].ds);
        const int* q4 = reinterpret_cast<const int*>(xt[b].qs);
        int s_lo = 0, s_hi = 0, q_sq = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int w = __ldg(q4 + j);
            s_lo = STRATA_DP4A(w, kOnes4, s_lo);
            q_sq = STRATA_DP4A(w, w, q_sq);
        }
#pragma unroll
        for (int j = 4; j < 8; ++j) {
            const int w = __ldg(q4 + j);
            s_hi = STRATA_DP4A(w, kOnes4, s_hi);
            q_sq = STRATA_DP4A(w, w, q_sq);
        }
        if constexpr (IS_Q6K) {
            x_sum[(size_t) t * n_scales + 2 * b + 0] = (float) s_lo * dx;
            x_sum[(size_t) t * n_scales + 2 * b + 1] = (float) s_hi * dx;
        } else {
            x_sum[(size_t) t * n_scales + b] = (float) (s_lo + s_hi) * dx;
        }
        sq += (double) dx * (double) dx * (double) q_sq;
    }
    __shared__ __align__(16) double s_red[4];
    const int lane = tid & 31, warp = tid >> 5;
    sq = strata::core::wave32_reduce_sum_f64(sq);
    if (lane == 0) s_red[warp] = sq;
    STRATA_HIP_LDS_BARRIER();
    if (warp == 0) {
        // Exactly 4 warps (blockDim.x == 128): 2-step reduction instead of 5-step.
        double v = lane < 4 ? s_red[lane] : 0.0;
        v += strata::core::wave32_shfl_xor_f64<2>(v);
        v += strata::core::wave32_shfl_xor_f64<1>(v);
        if (lane == 0) {
            const float norm = (float) sqrt(v);
            x_norm[t] = norm;
            if (!isfinite(norm)) d_nonfinite[t] = 1u;
        }
    }
}

// ---- Shared Stage 1 helpers (K-chunk smem staging + tile/CTA bound reduction) ----
template <bool IS_Q6K, int MAX_T>
__device__ __forceinline__ void vhead_stage_xq_chunk(
    int tid, int T, int nb32, int n_scales, int k_blk0,
    const Q81Block* __restrict__ xq, const float* __restrict__ x_sum,
    int8_t* __restrict__ s_xq, float* __restrict__ s_dx, float* __restrict__ s_xsum) {
    for (int idx = tid; idx < MAX_T * 8; idx += 128) {
        const int t = idx >> 3;
        const int b = idx & 7;
        uint4* dst4 = reinterpret_cast<uint4*>(s_xq + idx * 32);
        if (t < T) {
            const Q81Block& blk = xq[(size_t) t * nb32 + k_blk0 + b];
            const float dx = __low2float(blk.ds);
            s_dx[idx] = IS_Q6K ? (4.0f * dx) : (16.0f * dx);
            if constexpr (IS_Q6K) {
                s_xsum[t * 16 + 2 * b + 0] = 2.0f * x_sum[(size_t) t * n_scales + (k_blk0 + b) * 2 + 0];
                s_xsum[t * 16 + 2 * b + 1] = 2.0f * x_sum[(size_t) t * n_scales + (k_blk0 + b) * 2 + 1];
            } else {
                s_xsum[idx] = 8.0f * x_sum[(size_t) t * n_scales + (k_blk0 + b)];
            }
            const uint32_t* src32 = reinterpret_cast<const uint32_t*>(blk.qs);
            dst4[0] = make_uint4(__ldg(src32 + 0), __ldg(src32 + 1), __ldg(src32 + 2), __ldg(src32 + 3));
            dst4[1] = make_uint4(__ldg(src32 + 4), __ldg(src32 + 5), __ldg(src32 + 6), __ldg(src32 + 7));
        } else {
            s_dx[idx] = 0.0f;
            if constexpr (IS_Q6K) {
                s_xsum[t * 16 + 2 * b + 0] = 0.0f;
                s_xsum[t * 16 + 2 * b + 1] = 0.0f;
            } else {
                s_xsum[idx] = 0.0f;
            }
            dst4[0] = make_uint4(0u, 0u, 0u, 0u);
            dst4[1] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

template <int MAX_T>
__device__ __forceinline__ void vhead_commit_tile_bounds(
    int tc, int T, int g, int warp, int tile, int n_tiles, bool tile_valid, bool v0, bool v1,
    float ap0, float ap1, float rho0, float rho1, const float* __restrict__ s_xnorm,
    float (*s_cta_lo)[MAX_T], float* __restrict__ d_tile_hi, uint32_t* __restrict__ d_nonfinite) {
    const float neg_inf = vhead_neg_inf();
    const float pos_inf = vhead_pos_inf();
    const bool active = tc < T;
    const float xn = active ? s_xnorm[tc] : 0.0f;
    const float rad0 = rho0 * xn;
    const bool bad0 = active && v0 && (!isfinite(ap0) || !isfinite(rad0));
    const float lo0 = (active && v0 && !bad0) ? (ap0 - rad0) : neg_inf;
    const float hi0 = (active && v0) ? (bad0 ? pos_inf : (ap0 + rad0)) : neg_inf;

    const float rad1 = rho1 * xn;
    const bool bad1 = active && v1 && (!isfinite(ap1) || !isfinite(rad1));
    const float lo1 = (active && v1 && !bad1) ? (ap1 - rad1) : neg_inf;
    const float hi1 = (active && v1) ? (bad1 ? pos_inf : (ap1 + rad1)) : neg_inf;

    if (bad0 || bad1) atomicOr(d_nonfinite + tc, 1u);

    float tile_lo = fmaxf(lo0, lo1);
    float tile_hi = fmaxf(hi0, hi1);
    tile_lo = fmaxf(tile_lo, strata::core::wave32_shfl_xor_f32<4>(tile_lo));
    tile_hi = fmaxf(tile_hi, strata::core::wave32_shfl_xor_f32<4>(tile_hi));
    tile_lo = fmaxf(tile_lo, strata::core::wave32_shfl_xor_f32<8>(tile_lo));
    tile_hi = fmaxf(tile_hi, strata::core::wave32_shfl_xor_f32<8>(tile_hi));
    tile_lo = fmaxf(tile_lo, strata::core::wave32_shfl_xor_f32<16>(tile_lo));
    tile_hi = fmaxf(tile_hi, strata::core::wave32_shfl_xor_f32<16>(tile_hi));
    if (g == 0) {
        if (tile_valid && active) {
            d_tile_hi[(size_t) tc * (size_t) n_tiles + (size_t) tile] = tile_hi;
        }
        s_cta_lo[warp][tc] = (tile_valid && active) ? tile_lo : neg_inf;
    }
}

template <int MAX_T>
__device__ __forceinline__ void vhead_cta_reduce_max_lo(
    int warp, int lane, int T, const float (*s_cta_lo)[MAX_T], int32_t* __restrict__ d_max_lo) {
    // CTA-level pre-reduction: at most 1 global atomicMax per CTA per token (4x less atomic contention).
    STRATA_HIP_LDS_BARRIER();
    if (warp == 0 && lane < T) {
        const float cta_lo = fmaxf(fmaxf(s_cta_lo[0][lane], s_cta_lo[1][lane]),
                                   fmaxf(s_cta_lo[2][lane], s_cta_lo[3][lane]));
        if (isfinite(cta_lo) && cta_lo > ordered_to_float(*reinterpret_cast<volatile int32_t*>(d_max_lo + lane))) {
            atomic_max_float(d_max_lo + lane, cta_lo);
        }
    }
}

// ---- Stage 1 Screen (CUDA sm_80+): High-occupancy K-chunked INT8 TC streaming over hi_tiled ----
#if defined(__HIP_PLATFORM_AMD__)
#define STRATA_VHEAD_STAGE1_LB __launch_bounds__(128, 2)
#else
#define STRATA_VHEAD_STAGE1_LB __launch_bounds__(128)
#endif

template <bool IS_Q6K, int MAX_NTILES, bool NT>
__global__ void STRATA_VHEAD_STAGE1_LB vhead_stage1_tc_kernel(
    const void* __restrict__ hi_tiled, const uint16_t* __restrict__ d_tiled, const float* __restrict__ rho,
    const Q81Block* __restrict__ xq, const float* __restrict__ x_norm, const float* __restrict__ x_sum,
    int n_in, int n_out, int T,
    int32_t* __restrict__ d_max_lo, float* __restrict__ d_tile_hi, uint32_t* __restrict__ d_nonfinite) {
#if STRATA_VHEAD_SM80
    constexpr int WARPS = 4;
    constexpr int MAX_T = MAX_NTILES * 8;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int nb32 = n_in >> 5;
    const int n_scales = IS_Q6K ? (n_in >> 4) : nb32;
    const int n_tiles = (n_out + 15) >> 4;
    const int tile = (int) blockIdx.x * WARPS + warp;
    const bool tile_valid = tile < n_tiles;

    // K-chunked 256-elem (8 block_q8_1) shared memory: only ~5.1 KB (T<=8) or ~10.2 KB (T<=16) -> max occupancy!
    __shared__ alignas(16) int8_t s_xq[MAX_T * 256];
    __shared__ __align__(16) float s_dx[MAX_T * 8];
    __shared__ __align__(16) float s_xsum[MAX_T * (IS_Q6K ? 16 : 8)];
    __shared__ __align__(16) float s_xnorm[MAX_T];
    __shared__ __align__(16) float s_cta_lo[WARPS][MAX_T];

    if (tid < MAX_T) s_xnorm[tid] = tid < T ? x_norm[tid] : 0.0f;

    const int r_base = tile << 4;
    const int r0 = r_base + g;
    const int r1 = r_base + 8 + g;
    const bool v0 = tile_valid && (r0 < n_out);
    const bool v1 = tile_valid && (r1 < n_out);

    float acc[MAX_NTILES][4];
#pragma unroll
    for (int nt = 0; nt < MAX_NTILES; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    const size_t safe_tile = tile_valid ? (size_t) tile : 0u;
    const uint2* hi2_base = reinterpret_cast<const uint2*>(hi_tiled) + safe_tile * nb32 * 32u + lane;
    const uint32_t* hi1_base = reinterpret_cast<const uint32_t*>(hi_tiled) + safe_tile * n_scales * 32u + lane;
    const uint16_t* dt_base = d_tiled + safe_tile * n_scales * 16u;

    for (int k_blk0 = 0; k_blk0 < nb32; k_blk0 += 8) {
        vhead_stage_xq_chunk<IS_Q6K, MAX_T>(tid, T, nb32, n_scales, k_blk0, xq, x_sum, s_xq, s_dx, s_xsum);
        STRATA_HIP_LDS_BARRIER();

        if (tile_valid) {
            if constexpr (!IS_Q6K) {
#pragma unroll
                for (int b = 0; b < 8; ++b) {
                    const uint2 pk = vhead_ld_u2<NT>(hi2_base + (size_t) (k_blk0 + b) * 32u);
                    const uint32_t a0 = unpack_s4x4((uint16_t) (pk.x & 0xFFFFu));
                    const uint32_t a1 = unpack_s4x4((uint16_t) (pk.x >> 16));
                    const uint32_t a2 = unpack_s4x4((uint16_t) (pk.y & 0xFFFFu));
                    const uint32_t a3 = unpack_s4x4((uint16_t) (pk.y >> 16));
                    const uint16_t* db = dt_base + (size_t) (k_blk0 + b) * 16u;
                    const float dw0 = __half2float(__ushort_as_half(vhead_ld<NT>(db + g)));
                    const float dw1 = __half2float(__ushort_as_half(vhead_ld<NT>(db + 8 + g)));

#pragma unroll
                    for (int nt = 0; nt < MAX_NTILES; ++nt) {
                        const int tg = nt * 8 + g;
                        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + tig * 4);
                        const uint32_t b1 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + 16 + tig * 4);
                        int32_t d[4] = {0, 0, 0, 0};
                        mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);

                        const int t0 = nt * 8 + 2 * tig;
                        const int t1 = t0 + 1;
                        acc[nt][0] = fmaf(dw0, fmaf(s_dx[t0 * 8 + b], (float) d[0], s_xsum[t0 * 8 + b]), acc[nt][0]);
                        acc[nt][1] = fmaf(dw0, fmaf(s_dx[t1 * 8 + b], (float) d[1], s_xsum[t1 * 8 + b]), acc[nt][1]);
                        acc[nt][2] = fmaf(dw1, fmaf(s_dx[t0 * 8 + b], (float) d[2], s_xsum[t0 * 8 + b]), acc[nt][2]);
                        acc[nt][3] = fmaf(dw1, fmaf(s_dx[t1 * 8 + b], (float) d[3], s_xsum[t1 * 8 + b]), acc[nt][3]);
                    }
                }
            } else {
#pragma unroll
                for (int sb = 0; sb < 16; ++sb) {
                    const int b = sb >> 1;
                    const int half16 = sb & 1;
                    const int gsub = k_blk0 * 2 + sb;
                    const uint32_t pk = vhead_ld<NT>(hi1_base + (size_t) gsub * 32u);
                    const uint32_t a0 = unpack_s4x4((uint16_t) (pk & 0xFFFFu));
                    const uint32_t a1 = unpack_s4x4((uint16_t) (pk >> 16));
                    const uint16_t* db = dt_base + (size_t) gsub * 16u;
                    const float dw0 = __half2float(__ushort_as_half(vhead_ld<NT>(db + g)));
                    const float dw1 = __half2float(__ushort_as_half(vhead_ld<NT>(db + 8 + g)));

#pragma unroll
                    for (int nt = 0; nt < MAX_NTILES; ++nt) {
                        const int tg = nt * 8 + g;
                        const uint32_t b0 = *reinterpret_cast<const uint32_t*>(s_xq + (tg * 8 + b) * 32 + half16 * 16 + tig * 4);
                        int32_t d[4] = {0, 0, 0, 0};
                        mma_s8_m16n8k16(d, a0, a1, b0);

                        const int t0 = nt * 8 + 2 * tig;
                        const int t1 = t0 + 1;
                        acc[nt][0] = fmaf(dw0, fmaf(s_dx[t0 * 8 + b], (float) d[0], s_xsum[t0 * 16 + sb]), acc[nt][0]);
                        acc[nt][1] = fmaf(dw0, fmaf(s_dx[t1 * 8 + b], (float) d[1], s_xsum[t1 * 16 + sb]), acc[nt][1]);
                        acc[nt][2] = fmaf(dw1, fmaf(s_dx[t0 * 8 + b], (float) d[2], s_xsum[t0 * 16 + sb]), acc[nt][2]);
                        acc[nt][3] = fmaf(dw1, fmaf(s_dx[t1 * 8 + b], (float) d[3], s_xsum[t1 * 16 + sb]), acc[nt][3]);
                    }
                }
            }
        }
        if (k_blk0 + 8 < nb32) STRATA_HIP_LDS_BARRIER();
    }

    const float rho0 = v0 ? vhead_ld<NT>(rho + r0) : 0.0f;
    const float rho1 = v1 ? vhead_ld<NT>(rho + r1) : 0.0f;
#pragma unroll
    for (int nt = 0; nt < MAX_NTILES; ++nt) {
        const int t0 = nt * 8 + 2 * tig;
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            vhead_commit_tile_bounds<MAX_T>(t0 + c, T, g, warp, tile, n_tiles, tile_valid, v0, v1,
                                            acc[nt][c], acc[nt][2 + c], rho0, rho1, s_xnorm,
                                            s_cta_lo, d_tile_hi, d_nonfinite);
        }
    }
    vhead_cta_reduce_max_lo<MAX_T>(warp, lane, T, s_cta_lo, d_max_lo);
#else
    (void) hi_tiled; (void) d_tiled; (void) rho; (void) xq; (void) x_norm; (void) x_sum;
    (void) n_in; (void) n_out; (void) T; (void) d_max_lo; (void) d_tile_hi; (void) d_nonfinite;
#endif
}

// ---- Stage 1 Screen (AMD RDNA3 Wave32 / gfx1101): sdot4 + DPP butterfly with optional NT streaming ----
// Specialized for MAX_T in {4, 8, 16}: each tig in 0..3 owns tokens t = m * 4 + tig (only 2 float accs/thread for T<=4!).
template <bool IS_Q6K, int MAX_T, bool NT>
__global__ void STRATA_VHEAD_STAGE1_LB vhead_stage1_wave32_kernel(
    const void* __restrict__ hi_tiled, const uint16_t* __restrict__ d_tiled, const float* __restrict__ rho,
    const Q81Block* __restrict__ xq, const float* __restrict__ x_norm, const float* __restrict__ x_sum,
    int n_in, int n_out, int T,
    int32_t* __restrict__ d_max_lo, float* __restrict__ d_tile_hi, uint32_t* __restrict__ d_nonfinite) {
#if STRATA_VHEAD_HIP_WAVE32
    constexpr int WARPS = 4;
    constexpr int N_PER_TIG = MAX_T / 4;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int nb32 = n_in >> 5;
    const int n_scales = IS_Q6K ? (n_in >> 4) : nb32;
    const int n_tiles = (n_out + 15) >> 4;
    const int tile = (int) blockIdx.x * WARPS + warp;
    const bool tile_valid = tile < n_tiles;

    __shared__ alignas(16) int8_t s_xq[MAX_T * 256];
    __shared__ __align__(16) float s_dx[MAX_T * 8];
    __shared__ __align__(16) float s_xsum[MAX_T * (IS_Q6K ? 16 : 8)];
    __shared__ __align__(16) float s_xnorm[MAX_T];
    __shared__ __align__(16) float s_cta_lo[WARPS][MAX_T];

    if (tid < MAX_T) s_xnorm[tid] = tid < T ? x_norm[tid] : 0.0f;

    const int r_base = tile << 4;
    const int r0 = r_base + g;
    const int r1 = r_base + 8 + g;
    const bool v0 = tile_valid && (r0 < n_out);
    const bool v1 = tile_valid && (r1 < n_out);

    float acc0[N_PER_TIG];
    float acc1[N_PER_TIG];
#pragma unroll
    for (int m = 0; m < N_PER_TIG; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }

    const size_t safe_tile = tile_valid ? (size_t) tile : 0u;
    const uint2* hi2_base = reinterpret_cast<const uint2*>(hi_tiled) + safe_tile * nb32 * 32u + lane;
    const uint32_t* hi1_base = reinterpret_cast<const uint32_t*>(hi_tiled) + safe_tile * n_scales * 32u + lane;
    const uint16_t* dt_base = d_tiled + safe_tile * n_scales * 16u;

    for (int k_blk0 = 0; k_blk0 < nb32; k_blk0 += 8) {
        vhead_stage_xq_chunk<IS_Q6K, MAX_T>(tid, T, nb32, n_scales, k_blk0, xq, x_sum, s_xq, s_dx, s_xsum);
        STRATA_HIP_LDS_BARRIER();

        if (tile_valid) {
            if constexpr (!IS_Q6K) {
#pragma unroll
                for (int b = 0; b < 8; ++b) {
                    const uint2 pk = vhead_ld_u2<NT>(hi2_base + (size_t) (k_blk0 + b) * 32u);
                    const int a0 = (int) unpack_s4x4((uint16_t) (pk.x & 0xFFFFu));
                    const int a1 = (int) unpack_s4x4((uint16_t) (pk.x >> 16));
                    const int a2 = (int) unpack_s4x4((uint16_t) (pk.y & 0xFFFFu));
                    const int a3 = (int) unpack_s4x4((uint16_t) (pk.y >> 16));
                    const uint16_t* db = dt_base + (size_t) (k_blk0 + b) * 16u;
                    const float dw0 = __half2float(__ushort_as_half(vhead_ld<NT>(db + g)));
                    const float dw1 = __half2float(__ushort_as_half(vhead_ld<NT>(db + 8 + g)));

                    const int8_t* x_ptr = s_xq + b * 32 + tig * 4;
                    for (int t = 0; t < T; ++t, x_ptr += 256) {
                        const int x0 = *reinterpret_cast<const int*>(x_ptr);
                        const int x1 = *reinterpret_cast<const int*>(x_ptr + 16);
                        int dot0 = STRATA_DP4A(a0, x0, 0);
                        dot0 = STRATA_DP4A(a2, x1, dot0);
                        int dot1 = STRATA_DP4A(a1, x0, 0);
                        dot1 = STRATA_DP4A(a3, x1, dot1);
                        dot0 += strata::core::wave32_shfl_xor_i32<1>(dot0);
                        dot0 += strata::core::wave32_shfl_xor_i32<2>(dot0);
                        dot1 += strata::core::wave32_shfl_xor_i32<1>(dot1);
                        dot1 += strata::core::wave32_shfl_xor_i32<2>(dot1);
                        if (tig == (t & 3)) {
                            const int m = t >> 2;
                            const float dx_s = s_dx[t * 8 + b];
                            const float xs_s = s_xsum[t * 8 + b];
                            acc0[m] = fmaf(dw0, fmaf(dx_s, (float) dot0, xs_s), acc0[m]);
                            acc1[m] = fmaf(dw1, fmaf(dx_s, (float) dot1, xs_s), acc1[m]);
                        }
                    }
                }
            } else {
#pragma unroll
                for (int sb = 0; sb < 16; ++sb) {
                    const int b = sb >> 1;
                    const int half16 = sb & 1;
                    const int gsub = k_blk0 * 2 + sb;
                    const uint32_t pk = vhead_ld<NT>(hi1_base + (size_t) gsub * 32u);
                    const int a0 = (int) unpack_s4x4((uint16_t) (pk & 0xFFFFu));
                    const int a1 = (int) unpack_s4x4((uint16_t) (pk >> 16));
                    const uint16_t* db = dt_base + (size_t) gsub * 16u;
                    const float dw0 = __half2float(__ushort_as_half(vhead_ld<NT>(db + g)));
                    const float dw1 = __half2float(__ushort_as_half(vhead_ld<NT>(db + 8 + g)));

                    const int8_t* x_ptr = s_xq + b * 32 + half16 * 16 + tig * 4;
                    for (int t = 0; t < T; ++t, x_ptr += 256) {
                        const int x0 = *reinterpret_cast<const int*>(x_ptr);
                        int dot0 = STRATA_DP4A(a0, x0, 0);
                        int dot1 = STRATA_DP4A(a1, x0, 0);
                        dot0 += strata::core::wave32_shfl_xor_i32<1>(dot0);
                        dot0 += strata::core::wave32_shfl_xor_i32<2>(dot0);
                        dot1 += strata::core::wave32_shfl_xor_i32<1>(dot1);
                        dot1 += strata::core::wave32_shfl_xor_i32<2>(dot1);
                        if (tig == (t & 3)) {
                            const int m = t >> 2;
                            const float dx_s = s_dx[t * 8 + b];
                            const float xs_s = s_xsum[t * 16 + sb];
                            acc0[m] = fmaf(dw0, fmaf(dx_s, (float) dot0, xs_s), acc0[m]);
                            acc1[m] = fmaf(dw1, fmaf(dx_s, (float) dot1, xs_s), acc1[m]);
                        }
                    }
                }
            }
        }
        if (k_blk0 + 8 < nb32) STRATA_HIP_LDS_BARRIER();
    }

    const float rho0 = v0 ? vhead_ld<NT>(rho + r0) : 0.0f;
    const float rho1 = v1 ? vhead_ld<NT>(rho + r1) : 0.0f;
#pragma unroll
    for (int m = 0; m < N_PER_TIG; ++m) {
        vhead_commit_tile_bounds<MAX_T>(m * 4 + tig, T, g, warp, tile, n_tiles, tile_valid, v0, v1,
                                        acc0[m], acc1[m], rho0, rho1, s_xnorm,
                                        s_cta_lo, d_tile_hi, d_nonfinite);
    }
    vhead_cta_reduce_max_lo<MAX_T>(warp, lane, T, s_cta_lo, d_max_lo);
#else
    (void) hi_tiled; (void) d_tiled; (void) rho; (void) xq; (void) x_norm; (void) x_sum;
    (void) n_in; (void) n_out; (void) T; (void) d_max_lo; (void) d_tile_hi; (void) d_nonfinite;
#endif
}

// Dedicated T == 1 Wave32 Stage-1 kernel for single-token AR decode on gfx1101:
// 4x smaller LDS footprint (~336 B vs ~1.5+ KiB), zero dead zero-fill branches,
// and __launch_bounds__(128, 4) for higher CU occupancy on 248K vocab.
template <bool IS_Q6K, bool NT>
__global__ void __launch_bounds__(128, 4) vhead_stage1_wave32_t1_kernel(
    const void* __restrict__ hi_tiled, const uint16_t* __restrict__ d_tiled, const float* __restrict__ rho,
    const Q81Block* __restrict__ xq, const float* __restrict__ x_norm, const float* __restrict__ x_sum,
    int n_in, int n_out,
    int32_t* __restrict__ d_max_lo, float* __restrict__ d_tile_hi, uint32_t* __restrict__ d_nonfinite) {
#if STRATA_VHEAD_HIP_WAVE32
    constexpr int WARPS = 4;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int nb32 = n_in >> 5;
    const int n_scales = IS_Q6K ? (n_in >> 4) : nb32;
    const int n_tiles = (n_out + 15) >> 4;
    const int tile = (int) blockIdx.x * WARPS + warp;
    const bool tile_valid = tile < n_tiles;

    __shared__ alignas(16) int8_t s_xq[256];
    __shared__ __align__(16) float s_dx[8];
    __shared__ __align__(16) float s_xsum[IS_Q6K ? 16 : 8];
    __shared__ __align__(16) float s_xnorm[1];
    __shared__ __align__(16) float s_cta_lo[WARPS][1];

    if (tid == 0) s_xnorm[0] = x_norm[0];

    const int r_base = tile << 4;
    const int r0 = r_base + g;
    const int r1 = r_base + 8 + g;
    const bool v0 = tile_valid && (r0 < n_out);
    const bool v1 = tile_valid && (r1 < n_out);

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    const size_t safe_tile = tile_valid ? (size_t) tile : 0u;
    const uint2* hi2_base = reinterpret_cast<const uint2*>(hi_tiled) + safe_tile * nb32 * 32u + lane;
    const uint32_t* hi1_base = reinterpret_cast<const uint32_t*>(hi_tiled) + safe_tile * n_scales * 32u + lane;
    const uint16_t* dt_base = d_tiled + safe_tile * n_scales * 16u;

    for (int k_blk0 = 0; k_blk0 < nb32; k_blk0 += 8) {
        if (tid < 8) {
            const Q81Block& blk = xq[k_blk0 + tid];
            const float dx = __low2float(blk.ds);
            s_dx[tid] = IS_Q6K ? (4.0f * dx) : (16.0f * dx);
            if constexpr (IS_Q6K) {
                s_xsum[2 * tid + 0] = 2.0f * x_sum[(k_blk0 + tid) * 2 + 0];
                s_xsum[2 * tid + 1] = 2.0f * x_sum[(k_blk0 + tid) * 2 + 1];
            } else {
                s_xsum[tid] = 8.0f * x_sum[k_blk0 + tid];
            }
            uint4* dst4 = reinterpret_cast<uint4*>(s_xq + tid * 32);
            const uint32_t* src32 = reinterpret_cast<const uint32_t*>(blk.qs);
            dst4[0] = make_uint4(__ldg(src32 + 0), __ldg(src32 + 1), __ldg(src32 + 2), __ldg(src32 + 3));
            dst4[1] = make_uint4(__ldg(src32 + 4), __ldg(src32 + 5), __ldg(src32 + 6), __ldg(src32 + 7));
        }
        STRATA_HIP_LDS_BARRIER();

        if (tile_valid) {
            if constexpr (!IS_Q6K) {
#pragma unroll
                for (int b = 0; b < 8; ++b) {
                    const uint2 pk = vhead_ld_u2<NT>(hi2_base + (size_t) (k_blk0 + b) * 32u);
                    const int a0 = (int) unpack_s4x4((uint16_t) (pk.x & 0xFFFFu));
                    const int a1 = (int) unpack_s4x4((uint16_t) (pk.x >> 16));
                    const int a2 = (int) unpack_s4x4((uint16_t) (pk.y & 0xFFFFu));
                    const int a3 = (int) unpack_s4x4((uint16_t) (pk.y >> 16));
                    const uint16_t* db = dt_base + (size_t) (k_blk0 + b) * 16u;
                    const float dw0 = __half2float(__ushort_as_half(vhead_ld<NT>(db + g)));
                    const float dw1 = __half2float(__ushort_as_half(vhead_ld<NT>(db + 8 + g)));
                    const int8_t* x_ptr = s_xq + b * 32 + tig * 4;
                    const int x0 = *reinterpret_cast<const int*>(x_ptr);
                    const int x1 = *reinterpret_cast<const int*>(x_ptr + 16);
                    int dot0 = STRATA_DP4A(a0, x0, 0);
                    dot0 = STRATA_DP4A(a2, x1, dot0);
                    int dot1 = STRATA_DP4A(a1, x0, 0);
                    dot1 = STRATA_DP4A(a3, x1, dot1);
                    dot0 += strata::core::wave32_shfl_xor_i32<1>(dot0);
                    dot0 += strata::core::wave32_shfl_xor_i32<2>(dot0);
                    dot1 += strata::core::wave32_shfl_xor_i32<1>(dot1);
                    dot1 += strata::core::wave32_shfl_xor_i32<2>(dot1);
                    if (tig == 0) {
                        acc0 = fmaf(dw0, fmaf(s_dx[b], (float) dot0, s_xsum[b]), acc0);
                        acc1 = fmaf(dw1, fmaf(s_dx[b], (float) dot1, s_xsum[b]), acc1);
                    }
                }
            } else {
#pragma unroll
                for (int sb = 0; sb < 16; ++sb) {
                    const int b = sb >> 1;
                    const int half16 = sb & 1;
                    const int gsub = k_blk0 * 2 + sb;
                    const uint32_t pk = vhead_ld<NT>(hi1_base + (size_t) gsub * 32u);
                    const int a0 = (int) unpack_s4x4((uint16_t) (pk & 0xFFFFu));
                    const int a1 = (int) unpack_s4x4((uint16_t) (pk >> 16));
                    const uint16_t* db = dt_base + (size_t) gsub * 16u;
                    const float dw0 = __half2float(__ushort_as_half(vhead_ld<NT>(db + g)));
                    const float dw1 = __half2float(__ushort_as_half(vhead_ld<NT>(db + 8 + g)));
                    const int x0 = *reinterpret_cast<const int*>(s_xq + b * 32 + half16 * 16 + tig * 4);
                    int dot0 = STRATA_DP4A(a0, x0, 0);
                    int dot1 = STRATA_DP4A(a1, x0, 0);
                    dot0 += strata::core::wave32_shfl_xor_i32<1>(dot0);
                    dot0 += strata::core::wave32_shfl_xor_i32<2>(dot0);
                    dot1 += strata::core::wave32_shfl_xor_i32<1>(dot1);
                    dot1 += strata::core::wave32_shfl_xor_i32<2>(dot1);
                    if (tig == 0) {
                        acc0 = fmaf(dw0, fmaf(s_dx[b], (float) dot0, s_xsum[sb]), acc0);
                        acc1 = fmaf(dw1, fmaf(s_dx[b], (float) dot1, s_xsum[sb]), acc1);
                    }
                }
            }
        }
        if (k_blk0 + 8 < nb32) STRATA_HIP_LDS_BARRIER();
    }

    const float rho0 = v0 ? vhead_ld<NT>(rho + r0) : 0.0f;
    const float rho1 = v1 ? vhead_ld<NT>(rho + r1) : 0.0f;
    vhead_commit_tile_bounds<1>(tig, 1, g, warp, tile, n_tiles, tile_valid, v0, v1,
                                acc0, acc1, rho0, rho1, s_xnorm,
                                s_cta_lo, d_tile_hi, d_nonfinite);
    vhead_cta_reduce_max_lo<1>(warp, lane, 1, s_cta_lo, d_max_lo);
#else
    (void) hi_tiled; (void) d_tiled; (void) rho; (void) xq; (void) x_norm; (void) x_sum;
    (void) n_in; (void) n_out; (void) d_max_lo; (void) d_tile_hi; (void) d_nonfinite;
#endif
}

// ---- Exact dot helpers for Stage 2 ----
template <bool NT>
__device__ __forceinline__ float exact_dot_q8_0_warp(const uint8_t* __restrict__ raw_w, int row,
                                                     const Q81Block* __restrict__ xt, int nb32, int lane) {
    const uint8_t* rsrc = raw_w + (size_t) row * (size_t) nb32 * 34u;
    float sum = 0.0f;
    for (int b = lane; b < nb32; b += 32) {
        const uint8_t* blk = rsrc + (size_t) b * 34u;
        const uint16_t* blk16 = reinterpret_cast<const uint16_t*>(blk);
        const float dw = __half2float(__ushort_as_half(vhead_ld<NT>(blk16)));
        const float dx = __low2float(xt[b].ds);
        const int* x4 = reinterpret_cast<const int*>(xt[b].qs);
        int dot = 0;
        // Shelf INT8 W32 packed 32-bit load idiom: odd Q8_0 blocks have 4-byte aligned `qs`
        // (since 34 * b + 2 ≡ 0 mod 4 for odd b), halving global load instructions.
        const uint8_t* qs = blk + 2;
        if ((reinterpret_cast<uintptr_t>(qs) & 3u) == 0u) {
            const uint32_t* qs32 = reinterpret_cast<const uint32_t*>(qs);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                dot = STRATA_DP4A((int) vhead_ld<NT>(qs32 + j), __ldg(x4 + j), dot);
            }
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t lo16 = vhead_ld<NT>(blk16 + 1 + j * 2);
                const uint32_t hi16 = vhead_ld<NT>(blk16 + 2 + j * 2);
                dot = STRATA_DP4A((int) (lo16 | (hi16 << 16)), __ldg(x4 + j), dot);
            }
        }
        sum = fmaf(dw * dx, (float) dot, sum);
    }
    return strata::core::wave32_reduce_sum_f32(sum);
}

template <bool NT>
__device__ __forceinline__ float exact_dot_q6_k_warp(const uint8_t* __restrict__ raw_w, int row,
                                                     const Q81Block* __restrict__ xt, int n_in, int lane) {
    const int nsb = n_in >> 8;
    const uint8_t* rsrc = raw_w + (size_t) row * (size_t) nsb * 210u;
    float sum = 0.0f;
    const int total_subs = nsb * 16;
    for (int gsub = lane; gsub < total_subs; gsub += 32) {
        const int sb = gsub >> 4;
        const int sub = gsub & 15;
        const uint8_t* blk = rsrc + (size_t) sb * 210u;
        const int8_t sc = vhead_ld<NT>(reinterpret_cast<const int8_t*>(blk + 192) + sub);
        const uint16_t d_bits = vhead_ld<NT>(reinterpret_cast<const uint16_t*>(blk + 208));
        const float d_all = __half2float(__ushort_as_half(d_bits));
        const float d_sub = d_all * (float) sc;

        const int b32 = gsub >> 1;
        const int half16 = gsub & 1;
        const float dx = __low2float(xt[b32].ds);
        const int* x4 = reinterpret_cast<const int*>(xt[b32].qs + half16 * 16);
        const Q6KSub dec(blk, sub);

        int dot = 0;
#pragma unroll
        for (int g4 = 0; g4 < 4; ++g4) {
            const int j0 = g4 * 4;
            const uint32_t w0 = (uint32_t) (uint8_t) (int8_t) dec.elem<NT>(j0 + 0);
            const uint32_t w1 = (uint32_t) (uint8_t) (int8_t) dec.elem<NT>(j0 + 1);
            const uint32_t w2 = (uint32_t) (uint8_t) (int8_t) dec.elem<NT>(j0 + 2);
            const uint32_t w3 = (uint32_t) (uint8_t) (int8_t) dec.elem<NT>(j0 + 3);
            const int wv = (int) (w0 | (w1 << 8) | (w2 << 16) | (w3 << 24));
            dot = STRATA_DP4A(wv, __ldg(x4 + g4), dot);
        }
        sum = fmaf(d_sub * dx, (float) dot, sum);
    }
    return strata::core::wave32_reduce_sum_f32(sum);
}

// ---- Stage 2 Multi-CTA Exact Tile Refinement ----
template <bool IS_Q6K, bool NT>
__global__ void __launch_bounds__(128, 4) vhead_stage2_tiles_kernel(
    const uint8_t* __restrict__ raw_w, const Q81Block* __restrict__ xq, int n_in, int n_out, int n_tiles,
    const int32_t* __restrict__ d_max_lo, const float* __restrict__ d_tile_hi,
    unsigned long long* __restrict__ d_best, uint32_t* __restrict__ d_nonfinite) {
    const int t = (int) blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int global_warp = (int) blockIdx.x * 4 + warp;
    const int total_warps = (int) gridDim.x * 4;

    const float final_lo = ordered_to_float(d_max_lo[t]);
    const float* th = d_tile_hi + (size_t) t * (size_t) n_tiles;
    const int nb32 = n_in >> 5;
    const Q81Block* xt = xq + (size_t) t * (size_t) nb32;

    unsigned long long best = 0ull;
    uint32_t saw_nonfinite = 0u;

    for (int tile = global_warp; tile < n_tiles; tile += total_warps) {
        const float tile_hi_v = __ldg(th + tile);
        if (!isnan(tile_hi_v) && tile_hi_v < final_lo) continue;
        const int r0 = tile << 4;
        const int r_end = min(r0 + 16, n_out);
        for (int row = r0; row < r_end; ++row) {
            const float val = IS_Q6K ? exact_dot_q6_k_warp<NT>(raw_w, row, xt, n_in, lane)
                                     : exact_dot_q8_0_warp<NT>(raw_w, row, xt, nb32, lane);
            if (lane == 0) {
                if (!isfinite(val)) saw_nonfinite = 1u;
                // Match argmax_rows: NaN never beats finite logits (NaN > bv is false).
                if (!isnan(val)) {
                    const unsigned long long cand = pack_val_row(val, row);
                    if (cand > best) best = cand;
                }
            }
        }
    }
    if (lane == 0) {
        if (best != 0ull) atomicMax(d_best + t, best);
        if (saw_nonfinite != 0u) atomicOr(d_nonfinite + t, 1u);
    }
}

__global__ void __launch_bounds__(32, 1) vhead_extract_tokens_kernel(const unsigned long long* __restrict__ d_best,
                                            const float* __restrict__ d_x_norm,
                                            const uint32_t* __restrict__ d_nonfinite, int T,
                                            int32_t* __restrict__ out_tokens,
                                            uint32_t* __restrict__ out_nonfinite, int nf_stride) {
    const int t = (int) threadIdx.x;
    if (t < T) {
        const unsigned long long packed = d_best[t];
        // Match argmax_rows / guarded_head: fallback to token 0 (never -1) if no candidate won.
        out_tokens[t] = (packed != 0ull)
                            ? (int32_t) (0xFFFFFFFFu - (uint32_t) (packed & 0xFFFFFFFFull))
                            : 0;
        if (out_nonfinite != nullptr && nf_stride > 0) {
            const float best_v = ordered_to_float((int32_t) ((uint32_t) (packed >> 32) ^ 0x80000000u));
            const uint32_t bad = (packed != 0ull && d_nonfinite[t] == 0u &&
                                  isfinite(d_x_norm[t]) && isfinite(best_v)) ? 0u : 1u;
            uint32_t* dst = out_nonfinite + (size_t) t * (size_t) nf_stride;
            dst[0] = bad;
            for (int b = 1; b < nf_stride; ++b) dst[b] = 0u;
        }
    }
}

int current_cc() {
#if defined(__HIPCC__)
    static std::atomic<int> hip_w32_cache[32] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 32) { (void) cudaGetLastError(); return 0; }
    int cached = hip_w32_cache[dev].load(std::memory_order_relaxed);
    if (cached == 0) {
        int ws = 0;
        if (cudaDeviceGetAttribute(&ws, cudaDevAttrWarpSize, dev) != cudaSuccess) {
            (void) cudaGetLastError();
            return 0;
        }
        // Encode 80 for Wave32 RDNA3+ (gfx1101) so vhead_bitplane_supported() returns true; 1 otherwise.
        cached = (ws == 32) ? 80 : 1;
        hip_w32_cache[dev].store(cached, std::memory_order_relaxed);
    }
    return cached;
#else
    static std::atomic<int> cc_cache[32] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 32) { (void) cudaGetLastError(); return 0; }
    int cc = cc_cache[dev].load(std::memory_order_relaxed);
    if (cc == 0) {
        int mj = 0, mn = 0;
        if (cudaDeviceGetAttribute(&mj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&mn, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
            (void) cudaGetLastError();
            return 0;
        }
        cc = mj * 10 + mn;
        cc_cache[dev].store(cc, std::memory_order_relaxed);
    }
    return cc;
#endif
}

template <bool IS_Q6K, bool NT>
void launch_stage1_dispatch(BitplaneHeadHandle* h, const Q81Block* xq, int T, unsigned grid_s1, cudaStream_t s) {
#if STRATA_VHEAD_HIP_WAVE32
    if (T == 1) {
        vhead_stage1_wave32_t1_kernel<IS_Q6K, NT><<<grid_s1, 128, 0, s>>>(
            h->hi_tiled, h->d_tiled, h->rho, xq, h->d_x_norm, h->d_x_sum,
            h->n_in, h->n_out, h->d_max_lo, h->d_tile_hi, h->d_nonfinite);
    } else if (T <= 4) {
        vhead_stage1_wave32_kernel<IS_Q6K, 4, NT><<<grid_s1, 128, 0, s>>>(
            h->hi_tiled, h->d_tiled, h->rho, xq, h->d_x_norm, h->d_x_sum,
            h->n_in, h->n_out, T, h->d_max_lo, h->d_tile_hi, h->d_nonfinite);
    } else if (T <= 8) {
        vhead_stage1_wave32_kernel<IS_Q6K, 8, NT><<<grid_s1, 128, 0, s>>>(
            h->hi_tiled, h->d_tiled, h->rho, xq, h->d_x_norm, h->d_x_sum,
            h->n_in, h->n_out, T, h->d_max_lo, h->d_tile_hi, h->d_nonfinite);
    } else {
        vhead_stage1_wave32_kernel<IS_Q6K, 16, NT><<<grid_s1, 128, 0, s>>>(
            h->hi_tiled, h->d_tiled, h->rho, xq, h->d_x_norm, h->d_x_sum,
            h->n_in, h->n_out, T, h->d_max_lo, h->d_tile_hi, h->d_nonfinite);
    }
#else
    if (T <= 8) {
        vhead_stage1_tc_kernel<IS_Q6K, 1, NT><<<grid_s1, 128, 0, s>>>(
            h->hi_tiled, h->d_tiled, h->rho, xq, h->d_x_norm, h->d_x_sum,
            h->n_in, h->n_out, T, h->d_max_lo, h->d_tile_hi, h->d_nonfinite);
    } else {
        vhead_stage1_tc_kernel<IS_Q6K, 2, NT><<<grid_s1, 128, 0, s>>>(
            h->hi_tiled, h->d_tiled, h->rho, xq, h->d_x_norm, h->d_x_sum,
            h->n_in, h->n_out, T, h->d_max_lo, h->d_tile_hi, h->d_nonfinite);
    }
#endif
}

}  // namespace

bool lm_head_nt_stream_enabled() noexcept {
    const int v = lm_head_nt_stream_tristate();
    if (v >= 0) return v == 1;
    return STRATA_VHEAD_HIP_WAVE32 && (shelf_sampler_opt_tristate() != 0);
}

bool lm_head_wave32_opt_enabled() noexcept {
    static std::atomic<int> cache{-2};
    const int v = cached_env_tristate(cache, "STRATA_LM_HEAD_WAVE32_OPT");
    if (v >= 0) return v == 1;
    return STRATA_VHEAD_HIP_WAVE32 && (shelf_sampler_opt_tristate() != 0);
}

bool vhead_bitplane_fast_enabled() noexcept {
    static std::atomic<int> cache{-2};
    return cached_env_tristate(cache, "STRATA_VHEAD_BITPLANE_FAST") == 1;
}

bool vhead_bitplane_supported() {
    return current_cc() >= 80;
}

bool vhead_bitplane_enabled() {
    static std::atomic<int> cache{-2};
    if (!vhead_bitplane_supported()) return false;
    const int v = cached_env_tristate(cache, "STRATA_VHEAD_BITPLANE");
    if (v == 0) return false;
    if (v == 1 || vhead_bitplane_fast_enabled()) return true;
    // Default ON on HIP Wave32 (gfx1101) unless STRATA_SHELF_SAMPLER_OPT=0;
    // NativeHead::load enforces strict VRAM headroom before allocating planes.
    return STRATA_VHEAD_HIP_WAVE32 && (shelf_sampler_opt_tristate() != 0);
}

BitplaneHeadHandle* vhead_bitplane_create(int ggml_type, const void* d_weights, int n_in, int n_out) {
    if (!vhead_bitplane_supported() || d_weights == nullptr || n_in <= 0 || n_out <= 0 || (n_in & 255) != 0)
        return nullptr;
    if (ggml_type != kTypeQ8_0 && ggml_type != kTypeQ6_K) return nullptr;

    auto* h = new BitplaneHeadHandle();
    h->type = ggml_type;
    h->n_in = n_in;
    h->n_out = n_out;
    h->n_tiles = (n_out + 15) >> 4;
    h->nb32 = n_in >> 5;
    h->n_scales = (ggml_type == kTypeQ6_K) ? (n_in >> 4) : h->nb32;
    h->raw_w = d_weights;

    const size_t hi_bytes = (ggml_type == kTypeQ8_0)
                                ? (size_t) h->n_tiles * (size_t) h->nb32 * 32u * sizeof(uint2)
                                : (size_t) h->n_tiles * (size_t) h->n_scales * 32u * sizeof(uint32_t);
    const size_t d_bytes = (size_t) h->n_tiles * (size_t) h->n_scales * 16u * sizeof(uint16_t);
    const size_t rho_bytes = (size_t) n_out * sizeof(float);

    const size_t off_hi = 0u;
    const size_t off_d = align_up_256(off_hi + hi_bytes);
    const size_t off_rho = align_up_256(off_d + d_bytes);
    const size_t planes_bytes = align_up_256(off_rho + rho_bytes);

    const size_t scratch_xnorm = BitplaneHeadHandle::kMaxT * sizeof(float);
    const size_t scratch_xsum = (size_t) BitplaneHeadHandle::kMaxT * (size_t) h->n_scales * sizeof(float);
    const size_t scratch_maxlo = BitplaneHeadHandle::kMaxT * sizeof(int32_t);
    const size_t scratch_tilehi = (size_t) BitplaneHeadHandle::kMaxT * (size_t) h->n_tiles * sizeof(float);
    const size_t scratch_best = BitplaneHeadHandle::kMaxT * sizeof(unsigned long long);
    const size_t scratch_nf = BitplaneHeadHandle::kMaxT * sizeof(uint32_t);

    const size_t off_xnorm = 0u;
    const size_t off_xsum = align_up_256(off_xnorm + scratch_xnorm);
    const size_t off_maxlo = align_up_256(off_xsum + scratch_xsum);
    const size_t off_tilehi = align_up_256(off_maxlo + scratch_maxlo);
    const size_t off_best = align_up_256(off_tilehi + scratch_tilehi);
    const size_t off_nf = align_up_256(off_best + scratch_best);
    const size_t scratch_bytes = align_up_256(off_nf + scratch_nf);

    // Coalesce 9 device allocations into 2 (read-only weight planes + per-step scratch) to cut
    // allocator page-slab fragmentation, TLB entries, and hipMalloc/cudaMalloc overhead.
    bool ok = cudaMalloc(&h->planes_buf, planes_bytes) == cudaSuccess &&
              cudaMalloc(&h->scratch_buf, scratch_bytes) == cudaSuccess;
    if (!ok) {
        (void) cudaGetLastError();
        vhead_bitplane_destroy(h);
        return nullptr;
    }

    auto* pbase = static_cast<uint8_t*>(h->planes_buf);
    h->hi_tiled = pbase + off_hi;
    h->d_tiled = reinterpret_cast<uint16_t*>(pbase + off_d);
    h->rho = reinterpret_cast<float*>(pbase + off_rho);

    auto* sbase = static_cast<uint8_t*>(h->scratch_buf);
    h->d_x_norm = reinterpret_cast<float*>(sbase + off_xnorm);
    h->d_x_sum = reinterpret_cast<float*>(sbase + off_xsum);
    h->d_max_lo = reinterpret_cast<int32_t*>(sbase + off_maxlo);
    h->d_tile_hi = reinterpret_cast<float*>(sbase + off_tilehi);
    h->d_best = reinterpret_cast<unsigned long long*>(sbase + off_best);
    h->d_nonfinite = reinterpret_cast<uint32_t*>(sbase + off_nf);

    h->stream_bytes = hi_bytes + d_bytes;
    h->total_bytes = planes_bytes + scratch_bytes;

    const unsigned grid = (unsigned) ((h->n_tiles + 7) / 8);
    if (ggml_type == kTypeQ8_0) {
        repack_q8_0_tiled_kernel<<<grid, 256>>>(reinterpret_cast<const uint8_t*>(d_weights),
                                                reinterpret_cast<uint2*>(h->hi_tiled),
                                                h->d_tiled, h->rho, n_in, n_out);
    } else {
        repack_q6_k_tiled_kernel<<<grid, 256>>>(reinterpret_cast<const uint8_t*>(d_weights),
                                                reinterpret_cast<uint32_t*>(h->hi_tiled),
                                                h->d_tiled, h->rho, n_in, n_out);
    }
    // Synchronize only the default stream (repack target) rather than stalling all device streams.
    if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(nullptr) != cudaSuccess) {
        (void) cudaGetLastError();
        vhead_bitplane_destroy(h);
        return nullptr;
    }
    return h;
}

void vhead_bitplane_destroy(BitplaneHeadHandle* h) {
    if (h == nullptr) return;
    if (h->planes_buf) cudaFree(h->planes_buf);
    if (h->scratch_buf) cudaFree(h->scratch_buf);
    delete h;
}

size_t vhead_bitplane_bytes(const BitplaneHeadHandle* h) {
    return h ? h->total_bytes : 0;
}

bool vhead_bitplane_argmax(BitplaneHeadHandle* h, const void* x_q8_1, int T, int32_t* out_tokens, void* stream,
                           uint32_t* out_nonfinite, int nonfinite_stride) {
    if (h == nullptr || x_q8_1 == nullptr || out_tokens == nullptr || T < 1 || T > BitplaneHeadHandle::kMaxT)
        return false;
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const auto* xq = reinterpret_cast<const Q81Block*>(x_q8_1);
    const bool is_q6k = (h->type == kTypeQ6_K);
    const int nt_env = lm_head_nt_stream_tristate();
    const bool fast_mode = vhead_bitplane_fast_enabled();
    // On HIP Wave32 (gfx1101 / 64 MiB MALL), default to non-temporal streaming for large (>= 32 MiB) cold
    // bitplane weights unless explicitly disabled via STRATA_LM_HEAD_NT_STREAM=0; preserve CUDA __ldg default.
    const bool nt_policy = (nt_env == 1) || fast_mode || (STRATA_VHEAD_HIP_WAVE32 && nt_env != 0);
    const bool use_nt = (h->stream_bytes >= kLmHeadNtStreamThresholdBytes) && nt_policy;

    auto run_pipeline = [&](auto is_q6k_tag) {
        constexpr bool Q6K = decltype(is_q6k_tag)::value;
        vhead_prep_kernel<Q6K><<<(unsigned) T, 128, 0, s>>>(xq, h->n_in, T, h->d_x_norm, h->d_x_sum,
                                                            h->d_max_lo, h->d_best, h->d_nonfinite);
        const unsigned grid_s1 = (unsigned) ((h->n_tiles + 3) / 4);
        // Use 60 CTAs on gfx1101 / fast mode for small T (1..4) to saturate all 60 CUs on RX 7800 XT.
        const unsigned s2_ctas = (fast_mode || (STRATA_VHEAD_HIP_WAVE32 && T <= 4)) ? 60u : 32u;
        if (use_nt) {
            launch_stage1_dispatch<Q6K, true>(h, xq, T, grid_s1, s);
            vhead_stage2_tiles_kernel<Q6K, true><<<dim3(s2_ctas, (unsigned) T), 128, 0, s>>>(
                reinterpret_cast<const uint8_t*>(h->raw_w), xq, h->n_in, h->n_out, h->n_tiles,
                h->d_max_lo, h->d_tile_hi, h->d_best, h->d_nonfinite);
        } else {
            launch_stage1_dispatch<Q6K, false>(h, xq, T, grid_s1, s);
            vhead_stage2_tiles_kernel<Q6K, false><<<dim3(s2_ctas, (unsigned) T), 128, 0, s>>>(
                reinterpret_cast<const uint8_t*>(h->raw_w), xq, h->n_in, h->n_out, h->n_tiles,
                h->d_max_lo, h->d_tile_hi, h->d_best, h->d_nonfinite);
        }
    };
    if (is_q6k) run_pipeline(std::true_type{});
    else run_pipeline(std::false_type{});
    vhead_extract_tokens_kernel<<<1, 32, 0, s>>>(h->d_best, h->d_x_norm, h->d_nonfinite, T,
                                                 out_tokens, out_nonfinite, nonfinite_stride);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace strata::kernels
