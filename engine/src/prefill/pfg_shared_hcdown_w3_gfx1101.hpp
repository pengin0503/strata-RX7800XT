#pragma once
// Track 4 (Session 11 Part 17 — RX 7800 XT / gfx1101):
// Opt-in W3 PFG helpers for shared-expert sigmoid epilogue fusion and
// bank-conflict-free BK=64 HC-down + SiLU staging.
//
// Gated strictly behind STRATA_PF_PFG_W3=0|1 (default: 0).
// Constraints:
//   - Zero raw v_dot4_i32_i8 inline ASM
//   - Zero static float* s_scratch
//   - Zero hipMalloc during HIP-Graph capture
//   - SCR = 0 B (register-bounded; avoids Session 10 pfg::kernel_bk64 b_nxt VGPR=256 / SCR=12 trap)
//   - LDS <= 28 KiB for W3 HC-down tile (16 KiB exact for 64x64x64 with XOR swizzle, 0 B padding)
//   - 0 B extra LDS for fused shared sigmoid epilogue

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace strata::prefill::pfg_w3 {

#if defined(__HIPCC__) || defined(__CUDA_ARCH__)
#define STRATA_PFG_W3_HD __host__ __device__ __forceinline__
#else
#define STRATA_PFG_W3_HD inline
#endif

// Opt-in gate: STRATA_PF_PFG_W3=0|1 (default 0 / OFF).
inline bool pfg_w3_enabled() noexcept {
    const char* env = std::getenv("STRATA_PF_PFG_W3");
    if (!env || env[0] == '\0') return false;
    return std::strcmp(env, "1") == 0 || std::strcmp(env, "true") == 0 ||
           std::strcmp(env, "TRUE") == 0 || std::strcmp(env, "on") == 0 ||
           std::strcmp(env, "ON") == 0;
}

// ---------------------------------------------------------------------------
// RDNA3 (gfx1101) LDS constants & 32-bank conflict-free XOR swizzle for BK=64
// ---------------------------------------------------------------------------
// For FP16/BF16 (2 B/elem), BK=64 elements = 128 B = 8 x 16B (uint4) chunks
// = 32 x 4B LDS banks (exact full bank-cycle per row).
constexpr int kW3Bk = 64;
constexpr int kW3VecElems = 8;           // 8 x uint16_t = 16 B (uint4)
constexpr int kW3ChunksPerRow = kW3Bk / kW3VecElems; // 8 chunks per row
constexpr int kW3LdsBanks = 32;
constexpr int kW3BanksPerChunk = 4;      // 16 B / 4 B bank width
constexpr int kW3MaxLdsBytes = 28 * 1024;
constexpr int kW3TileBm = 64;
constexpr int kW3TileBn = 64;
// Unpadded XOR-swizzled staging: sA[64][64] + sB[64][64] of uint16_t = 16,384 B (16 KiB).
constexpr int kW3TileLdsBytes = (kW3TileBm + kW3TileBn) * kW3Bk * static_cast<int>(sizeof(uint16_t));
static_assert(kW3TileLdsBytes == 16384, "W3 64x64x64 LDS must be exactly 16 KiB");
static_assert(kW3TileLdsBytes <= kW3MaxLdsBytes, "W3 LDS must stay <= 28 KiB");

// Bijective, self-inverse XOR swizzle on 16-byte (uint4) chunk indices for BK=64 FP16/BF16 LDS rows.
// Maps (row, col) with col in [0, 64) to swizzled column in [0, 64).
//   - Fixed row, col chunks 0..7 -> distinct 4-bank groups 0..7 (0 conflicts across 32 banks).
//   - Fixed col chunk, rows r..r+7 -> distinct 4-bank groups 0..7 (0 conflicts across 32 banks).
STRATA_PFG_W3_HD constexpr int pfg_lds_xor_swizzle_col(int row, int col) noexcept {
    const int chunk = (col >> 3) & (kW3ChunksPerRow - 1);
    const int swizzled_chunk = chunk ^ (row & (kW3ChunksPerRow - 1));
    return (swizzled_chunk << 3) | (col & (kW3VecElems - 1));
}

// Compute starting RDNA3 32-bit LDS bank index for a 16-byte (uint4) access at (row, col).
STRATA_PFG_W3_HD constexpr int pfg_lds_bank_for_uint16(int row, int col) noexcept {
    const int scol = pfg_lds_xor_swizzle_col(row, col);
    return ((scol * static_cast<int>(sizeof(uint16_t))) / 4) & (kW3LdsBanks - 1);
}

// ---------------------------------------------------------------------------
// Scalar/BF16/FP16 helpers (device + host exact parity)
// ---------------------------------------------------------------------------
STRATA_PFG_W3_HD float pfg_w3_sigmoid(float x) noexcept {
    // Matches moe_shared_init_kernel::sigm without overflow/NaN for large |x|.
    if (x < -88.0f) return 0.0f;
    if (x > 88.0f) return 1.0f;
    return 1.0f / (1.0f + std::exp(-x));
}

STRATA_PFG_W3_HD float pfg_w3_silu(float x) noexcept {
    if (x < -88.0f) return 0.0f;
    return x / (1.0f + std::exp(-x));
}

STRATA_PFG_W3_HD uint16_t pfg_w3_f32_to_bf16_rn(float s) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &s, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u; // canonical quiet NaN
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

STRATA_PFG_W3_HD float pfg_w3_bf16_to_f32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// ---------------------------------------------------------------------------
// Fused shared-expert sigmoid epilogue (0 B extra LDS, SCR = 0 B)
// Eliminates the extra 8,192 x 2,048 FP32 (64 MiB read + 64 MiB write)
// moe_shared_init global pass by multiplying directly in the epilogue.
// ---------------------------------------------------------------------------
STRATA_PFG_W3_HD float pfg_shared_epilogue_sigmoid_w3(float shared_val, float sg_t) noexcept {
    return shared_val * pfg_w3_sigmoid(sg_t);
}

// Row-tile helper for shared-down epilogue fusion (host-verifiable & device-inlinable).
// Computes out[t * N + n] = shared_out[t * N + n] * sigmoid(sg[t]) for t in [0, M), n in [0, N).
STRATA_PFG_W3_HD void pfg_shared_epilogue_sigmoid_tile_w3(
    const float* shared_out,
    const float* sg,
    float* acc_out,
    int M,
    int N,
    int lds_in,
    int lds_out) noexcept {
    for (int t = 0; t < M; ++t) {
        const float gate = pfg_w3_sigmoid(sg[t]);
        const float* in_row = shared_out + static_cast<size_t>(t) * lds_in;
        float* out_row = acc_out + static_cast<size_t>(t) * lds_out;
        for (int n = 0; n < N; ++n) {
            out_row[n] = in_row[n] * gate;
        }
    }
}

// ---------------------------------------------------------------------------
// W3 HC-Down + SiLU reference/host tile & gfx1101 HIP kernel (BK=64, uint4)
// ---------------------------------------------------------------------------
// Computes:
//   For n < nd: lo_bf16[m * nd + n] = bf16_rn(silu((sum_k X[m,k] * Wd[n,k]) * inv_hc))
//   For n >= nd: inj[m * ni + (n - nd)] = sum_k X[m,k] * Wi[n - nd, k]
// Handles arbitrary tail M (e.g., M=53) safely with bounds guards.
STRATA_PFG_W3_HD void pfg_hcdown_silu_w3_tile_ref(
    const uint16_t* X, int ldx,
    const uint16_t* Wd, const uint16_t* Wi,
    int nd, int ni,
    uint16_t* lo_bf16, float* inj,
    int M, int K, float inv_hc) noexcept {
    const int N = nd + ni;
    for (int m = 0; m < M; ++m) {
        const uint16_t* x_row = X + static_cast<size_t>(m) * ldx;
        for (int n = 0; n < N; ++n) {
            const uint16_t* w_row = (n < nd)
                ? (Wd + static_cast<size_t>(n) * K)
                : (Wi + static_cast<size_t>(n - nd) * K);
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) {
                acc += pfg_w3_bf16_to_f32(x_row[k]) * pfg_w3_bf16_to_f32(w_row[k]);
            }
            if (n < nd) {
                lo_bf16[static_cast<size_t>(m) * nd + n] =
                    pfg_w3_f32_to_bf16_rn(pfg_w3_silu(acc * inv_hc));
            } else {
                inj[static_cast<size_t>(m) * ni + (n - nd)] = acc;
            }
        }
    }
}

#if defined(__HIPCC__) && defined(__linux__)
// gfx1101 HIP kernel: BK=64 vectorized uint4 loads with XOR-swizzled LDS (16 KiB, 0 B pad)
// and register-bounded SiLU epilogue (target VGPR <= 192..209, SCR = 0 B).
// Note: intentionally avoids holding a second b_nxt register tile (Session 10 line 1279 trap).
static __global__ void __launch_bounds__(256, 2) pfg_hcdown_silu_w3_kernel(
    const uint16_t* __restrict__ X, int ldx,
    const uint16_t* __restrict__ Wd,
    const uint16_t* __restrict__ Wi, int nd, int ni,
    uint16_t* __restrict__ lo_bf16, float* __restrict__ inj,
    int M, int K, float inv_hc) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    const int N = nd + ni;
    if (!X || !Wd || !Wi || M <= 0 || nd < 0 || ni < 0 || N <= 0 || K <= 0 || ldx < K) return;

    __shared__ __align__(16) uint16_t sA[kW3TileBm][kW3Bk];
    __shared__ __align__(16) uint16_t sB[kW3TileBn][kW3Bk];
    static_assert(sizeof(sA) + sizeof(sB) == kW3TileLdsBytes, "W3 LDS size mismatch");
    static_assert(sizeof(sA) + sizeof(sB) <= kW3MaxLdsBytes, "W3 LDS exceeds 28 KiB");

    const int tid = threadIdx.x;
    const int m0 = static_cast<int>(blockIdx.y) * kW3TileBm;
    const int n0 = static_cast<int>(blockIdx.x) * kW3TileBn;
    if (m0 >= M || n0 >= N) return;

    // 256 threads cooperatively load 64x64 uint16_t tile using 16B uint4 (2 chunks/thread).
    // Thread layout: sr = tid >> 3 (0..31), sq = tid & 7 (0..7).
    const int sr = tid >> 3;
    const int sq = tid & 7;
    const int col = sq << 3;

    // Accumulate 4x4 output tile per thread? Better: 16 output elements per thread (64*64 / 256 = 16).
    // Layout: row_base = (tid >> 4) * 4 (0..60), col_base = (tid & 15) * 4 (0..60).
    // Register footprint is tiny (16 acc floats + 2 uint4 staging regs) -> VGPR well below 192, SCR = 0 B.
    const int r_base = (tid >> 4) * 4;
    const int c_base = (tid & 15) * 4;
    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += kW3Bk) {
        // Load two rows per thread into XOR-swizzled LDS via vectorized 16-byte uint4.
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int r = sr + pass * 32;
            const int gm = min(m0 + r, M - 1);
            const int gn = min(n0 + r, N - 1);
            const int sw_col = pfg_lds_xor_swizzle_col(r, col);
            const uint16_t* x_ptr = X + static_cast<size_t>(gm) * ldx + k0 + col;
            const uint16_t* w_row = (gn < nd)
                ? (Wd + static_cast<size_t>(gn) * K)
                : (Wi + static_cast<size_t>(gn - nd) * K);
            const uint16_t* w_ptr = w_row + k0 + col;
            const bool vec_ok = (k0 + col + 8 <= K) &&
                                ((reinterpret_cast<uintptr_t>(x_ptr) & 15u) == 0u) &&
                                ((reinterpret_cast<uintptr_t>(w_ptr) & 15u) == 0u);
            if (vec_ok) {
                *reinterpret_cast<uint4*>(&sA[r][sw_col]) = *reinterpret_cast<const uint4*>(x_ptr);
                *reinterpret_cast<uint4*>(&sB[r][sw_col]) = *reinterpret_cast<const uint4*>(w_ptr);
            } else {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const bool in_k = (k0 + col + e) < K;
                    sA[r][sw_col + e] = in_k ? x_ptr[e] : uint16_t{0};
                    sB[r][sw_col + e] = in_k ? w_ptr[e] : uint16_t{0};
                }
            }
        }
        __syncthreads();

#pragma unroll 4
        for (int kk = 0; kk < kW3Bk; kk += 8) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int k_cur = kk + e;
                float a_val[4];
                float b_val[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int r = r_base + i;
                    a_val[i] = pfg_w3_bf16_to_f32(sA[r][pfg_lds_xor_swizzle_col(r, k_cur)]);
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int c = c_base + j;
                    b_val[j] = pfg_w3_bf16_to_f32(sB[c][pfg_lds_xor_swizzle_col(c, k_cur)]);
                }
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        acc[i][j] = fmaf(a_val[i], b_val[j], acc[i][j]);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int gm = m0 + r_base + i;
        if (gm >= M) continue;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int gn = n0 + c_base + j;
            if (gn >= N) continue;
            const float v = acc[i][j];
            if (gn < nd) {
                const float x = v * inv_hc;
                const float s = (x < -88.0f) ? 0.0f : x / (1.0f + __expf(-x));
                lo_bf16[static_cast<size_t>(gm) * nd + gn] = pfg_w3_f32_to_bf16_rn(s);
            } else {
                inj[static_cast<size_t>(gm) * ni + (gn - nd)] = v;
            }
        }
    }
#else
    (void) X; (void) ldx; (void) Wd; (void) Wi; (void) nd; (void) ni;
    (void) lo_bf16; (void) inj; (void) M; (void) K; (void) inv_hc;
#endif
}
#endif // defined(__HIPCC__) && defined(__linux__)

#undef STRATA_PFG_W3_HD

} // namespace strata::prefill::pfg_w3
