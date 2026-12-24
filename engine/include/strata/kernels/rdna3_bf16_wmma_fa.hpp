// engine/include/strata/kernels/rdna3_bf16_wmma_fa.hpp
// Clean-room RDNA3 (gfx1100..gfx1103, gfx1150..gfx1151) and RDNA4 (gfx1200..gfx1201)
// native BF16 Wave32 16x16x16 WMMA online-softmax Flash Attention header.
//
// Strictly opt-in via STRATA_RDNA3_BF16_FA=1 (default OFF -> 0 KLD change).
//
// Design notes:
// - RDNA3 (gfx11) Wave32 WMMA instructions expect 16-element BF16 A/B input fragments
//   stored as `short __attribute__((ext_vector_type(16)))` (bit-identical to __bf16,
//   compatible across LLVM/ROCm versions including LLVM 23+) duplicated across half-waves
//   (lanes 0..15 and lanes 16..31 hold identical K=0..15 slices for row/col = lane & 15).
//   The FP32 accumulator C/D is 8 floats per lane: row = 2*i + (lane >> 4), col = lane & 15.
// - RDNA4 (gfx12) Wave32 WMMA instructions (`*_gfx12`) remove A/B duplication:
//   each lane holds 8 elements (`short __attribute__((ext_vector_type(8)))`), with
//   lanes 0..15 holding K=0..7 and lanes 16..31 holding K=8..15.
// - BF16 shares FP32's 8-bit exponent range (~3.39e38), avoiding FP16's 65504 overflow
//   ceiling on high-magnitude QK logits in long-context attention (e.g., Qwen4 head_dim=256).
#ifndef STRATA_KERNELS_RDNA3_BF16_WMMA_FA_HPP
#define STRATA_KERNELS_RDNA3_BF16_WMMA_FA_HPP

#include "strata/common/rdna3_wave32_primitives.hpp"
#include "strata/gfx1101/wmma_tile.cuh"
#include "strata/common/rx7800xt_env_guard.hpp"
#include "strata/core/hip_wave32_primitives.cuh"
#include "strata/gfx1101/rdna3_external_wave3_adapt.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define STRATA_BF16_FA_HD __host__ __device__
#define STRATA_BF16_FA_DEV __device__
#else
#define STRATA_BF16_FA_HD
#define STRATA_BF16_FA_DEV
#endif

namespace strata::kernels::rdna3_bf16_fa {

// ---------------------------------------------------------------------------
// RDNA3 / RDNA4 Wave32 WMMA 16x16x16 Layout Constants & Indexing Helpers
// ---------------------------------------------------------------------------

inline constexpr int kWmmaM = 16;
inline constexpr int kWmmaN = 16;
inline constexpr int kWmmaK = 16;
inline constexpr int kWaveSize = static_cast<int>(strata::common::Gfx1101HardwareSpec::kWaveSize);

// RDNA3 (gfx11): A and B fragments are duplicated across the two 16-lane half-waves.
inline constexpr int kGfx11FragElems = 16;
// RDNA4 (gfx12): A and B fragments are split across half-waves (K=0..7 / K=8..15).
inline constexpr int kGfx12FragElems = 8;
// Both gfx11 and gfx12 Wave32 FP32 C/D accumulators hold 8 elements per lane (32*8 = 256).
inline constexpr int kAccElemsPerLane = 8;

/// Row index in the 16x16 WMMA C/D output tile for lane [0..31] and element i [0..7].
// Wave s11p68: delegate to canonical strata::gfx1101::wmma::{wmma_d_row, wmma_d_col} (also covers __GFX12__).
STRATA_BF16_FA_HD inline constexpr int wmma_d_row(int i, int lane) noexcept {
    return ::strata::gfx1101::wmma::wmma_d_row(i, lane);
}

/// Column index in the 16x16 WMMA C/D output tile for lane [0..31].
STRATA_BF16_FA_HD inline constexpr int wmma_d_col(int lane) noexcept {
    return ::strata::gfx1101::wmma::wmma_d_col(lane);
}

/// Row (for A) or column (for B) index mapped to a lane in Wave32 WMMA.
STRATA_BF16_FA_HD inline constexpr int wmma_ab_index(int lane) noexcept {
    return lane & 15;
}

/// Starting K offset for RDNA4 (gfx12) non-duplicated A/B fragments (0 or 8).
STRATA_BF16_FA_HD inline constexpr int wmma_gfx12_k_base(int lane) noexcept {
    return (lane >> 4) * 8;
}

// ---------------------------------------------------------------------------
// WGP-Safe LDS Barrier Helper
// ---------------------------------------------------------------------------

/// Synchronizes all waves in a workgroup and ensures LDS writes are globally
/// visible across both CUs of an RDNA3 Workgroup Processor (WGP).
STRATA_BF16_FA_HD inline void wgp_lds_barrier() noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    STRATA_HIP_LDS_BARRIER();
#endif
}

// ---------------------------------------------------------------------------
// Portable IEEE-754 FP32 <-> BF16 RNE (Round-to-Nearest-Even) Conversions
// ---------------------------------------------------------------------------

/// Convert IEEE-754 FP32 to BF16 raw bits using round-to-nearest-even (RNE).
/// Preserves signed zero, infinities, and quiets NaNs without turning them into Inf/-0.
STRATA_BF16_FA_HD inline uint16_t f32_to_bf16_rne(float f) noexcept {
    uint32_t bits = 0;
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_memcpy(&bits, &f, sizeof(bits));
#else
    std::memcpy(&bits, &f, sizeof(bits));
#endif
    // NaN check: exponent all 1s and non-zero mantissa -> quiet NaN (set bit 6 of bf16).
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((bits >> 16) | 0x0040u);
    }
    // Round-to-nearest-even: add 0x7FFF + LSB of kept mantissa (bit 16).
    const uint32_t rounding_bias = 0x00007FFFu + ((bits >> 16) & 1u);
    return static_cast<uint16_t>((bits + rounding_bias) >> 16);
}

/// Convert BF16 raw bits to IEEE-754 FP32 (exact, zero-extended low 16 bits).
STRATA_BF16_FA_HD inline float bf16_to_f32(uint16_t bf16_bits) noexcept {
    const uint32_t bits = static_cast<uint32_t>(bf16_bits) << 16;
    float f = 0.0f;
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_memcpy(&f, &bits, sizeof(f));
#else
    std::memcpy(&f, &bits, sizeof(f));
#endif
    return f;
}

/// Convenience helper: round an FP32 value to BF16 precision and widen back to FP32.
STRATA_BF16_FA_HD inline float quantize_bf16_f32(float f) noexcept {
    return bf16_to_f32(f32_to_bf16_rne(f));
}

// ---------------------------------------------------------------------------
// Opt-in Runtime Gate & Architecture Eligibility Selector
// ---------------------------------------------------------------------------

namespace detail {

inline bool arch_matches(const char* gcn_arch, const char* target) noexcept {
    if (gcn_arch == nullptr || target == nullptr) {
        return false;
    }
    const std::size_t n = std::strlen(target);
    return std::strncmp(gcn_arch, target, n) == 0 &&
           (gcn_arch[n] == '\0' || gcn_arch[n] == ':');
}

}  // namespace detail

/// Strictly opt-in environment gate: returns true ONLY when STRATA_RDNA3_BF16_FA=1.
/// Default OFF guarantees 0 KLD change unless explicitly opted in.
inline bool bf16_fa_env_enabled() noexcept {
    return strata::common::is_exact_one(strata::common::default_env_lookup("STRATA_RDNA3_BF16_FA"));
}

/// Lightweight architecture and geometry eligibility selector.
/// Supports RDNA3 (gfx1100..gfx1103, gfx1150..gfx1151) and RDNA4 (gfx1200..gfx1201),
/// head_dim aligned to kWmmaK (16) up to 256, and n_kv_heads > 0.
inline bool bf16_fa_eligible(const char* gcn_arch, int head_dim, int n_kv_heads) noexcept {
    if (gcn_arch == nullptr) {
        return false;
    }
    if (head_dim <= 0 || head_dim > 256 || (head_dim % kWmmaK) != 0) {
        return false;
    }
    if (n_kv_heads <= 0) {
        return false;
    }
    static constexpr const char* kSupportedArches[] = {
        "gfx1100", "gfx1101", "gfx1102", "gfx1103",
        "gfx1150", "gfx1151", "gfx1200", "gfx1201",
    };
    for (const char* target : kSupportedArches) {
        if (detail::arch_matches(gcn_arch, target)) return true;
    }
    return false;
}

/// Combined dispatch predicate: requires BOTH opt-in env flag AND eligible GPU/geometry.
inline bool bf16_fa_should_dispatch(const char* gcn_arch, int head_dim, int n_kv_heads) noexcept {
    return bf16_fa_env_enabled() && bf16_fa_eligible(gcn_arch, head_dim, n_kv_heads);
}

// Wave s11p74: Wave 3 dispatch planner (quant-tile FA, maskless wide WMMA, 2-pass SDPA).
struct Bf16FaWave3DispatchPlan {
    bool use_quant_tile_fa = false;
    bool allow_maskless_kv = false;
    ::strata::gfx1101::ext_wave3::Wave32Sdpa2PassConfig sdpa2{};
};

[[nodiscard]] inline constexpr Bf16FaWave3DispatchPlan make_bf16_fa_wave3_plan(
    uint32_t head_dim, uint32_t seq_q, uint32_t seq_kv, uint32_t kv_tile_n,
    bool is_quant_kv, bool is_causal) noexcept {
    Bf16FaWave3DispatchPlan plan{};
    (void)seq_q;
    plan.use_quant_tile_fa = ::strata::gfx1101::ext_wave3::should_use_quant_tile_fa_rdna3(
        head_dim, seq_kv, is_quant_kv);
    plan.allow_maskless_kv =
        ::strata::gfx1101::ext_wave3::allow_maskless_wide_wmma_fa(seq_kv, kv_tile_n, is_causal);
    plan.sdpa2 = ::strata::gfx1101::ext_wave3::Wave32Sdpa2PassConfig::make(head_dim);
    return plan;
}

// ---------------------------------------------------------------------------
// HIP Device RDNA3 / RDNA4 Native BF16 Wave32 WMMA Online-Softmax Kernel
// ---------------------------------------------------------------------------
#if defined(__HIPCC__)

namespace device {

using bf16x16_raw_t = short __attribute__((ext_vector_type(16)));
using bf16x8_raw_t  = short __attribute__((ext_vector_type(8)));
using f32x8_t       = float __attribute__((ext_vector_type(8)));

/// Wrapper around the architecture-specific Wave32 BF16 16x16x16 WMMA intrinsic.
/// Accumulates `D = A * B + C` in FP32.
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
STRATA_BF16_FA_DEV inline f32x8_t wmma_bf16_f32_w32(
    bf16x16_raw_t a_frag, bf16x16_raw_t b_frag, f32x8_t c_frag) noexcept {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a_frag, b_frag, c_frag);
}
#elif defined(__gfx1200__) || defined(__gfx1201__)
STRATA_BF16_FA_DEV inline f32x8_t wmma_bf16_f32_w32(
    bf16x8_raw_t a_frag, bf16x8_raw_t b_frag, f32x8_t c_frag) noexcept {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a_frag, b_frag, c_frag);
}
#endif

/// Wave32 butterfly max reduction across the 16 lanes sharing a WMMA row (lanes 0..15 or 16..31).
STRATA_BF16_FA_DEV inline float halfwave_max(float v) noexcept {
    v = fmaxf(v, __shfl_xor(v, 8, 16));
    v = fmaxf(v, __shfl_xor(v, 4, 16));
    v = fmaxf(v, __shfl_xor(v, 2, 16));
    v = fmaxf(v, __shfl_xor(v, 1, 16));
    return v;
}

/// Wave32 butterfly sum reduction across the 16 lanes sharing a WMMA row (lanes 0..15 or 16..31).
STRATA_BF16_FA_DEV inline float halfwave_sum(float v) noexcept {
    v += __shfl_xor(v, 8, 16);
    v += __shfl_xor(v, 4, 16);
    v += __shfl_xor(v, 2, 16);
    v += __shfl_xor(v, 1, 16);
    return v;
}

/// Single-wave (32-lane) 16-query-row x 16-kv-col tiled online-softmax BF16 WMMA Flash Attention.
/// Launch configuration:
///   blockDim = (32, 1, 1)  (1 Wave32 per block; tile_q = 16, tile_kv = 16)
///   gridDim  = ((seq_q + 15) / 16, n_q_heads, 1)
/// Dynamic shared memory required:
///   lds_bytes = (16 * head_dim + 16 * head_dim + 16 * 16) * sizeof(uint16_t)
/// Layout of Q, K, V, O: [n_heads, seq, head_dim] row-major (BF16 stored as uint16_t for Q/K/V,
/// FP32 for O).
template <int kHeadDim>
__global__ void __launch_bounds__(32)
flash_attn_bf16_wmma_w32_kernel(
    const uint16_t* __restrict__ Q,
    const uint16_t* __restrict__ K,
    const uint16_t* __restrict__ V,
    float* __restrict__ O,
    int seq_q,
    int seq_kv,
    int n_q_heads,
    int n_kv_heads,
    int q_offset,
    float scale,
    bool causal) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || \
    defined(__gfx1200__) || defined(__gfx1201__)
    static_assert(kHeadDim > 0 && (kHeadDim % kWmmaK) == 0 && kHeadDim <= 256,
                  "kHeadDim must be a multiple of 16 and <= 256");

    const int lane = static_cast<int>(threadIdx.x);
    const int q_block_start = static_cast<int>(blockIdx.x) * kWmmaM;
    const int q_head = static_cast<int>(blockIdx.y);
    if (n_kv_heads <= 0 || n_q_heads < n_kv_heads || q_head >= n_q_heads || q_block_start >= seq_q) {
        return;
    }

    const int gqa_ratio = n_q_heads / n_kv_heads;
    const int kv_head = q_head / gqa_ratio;

    const uint16_t* q_base = Q + static_cast<std::size_t>(q_head) * seq_q * kHeadDim;
    const uint16_t* k_base = K + static_cast<std::size_t>(kv_head) * seq_kv * kHeadDim;
    const uint16_t* v_base = V + static_cast<std::size_t>(kv_head) * seq_kv * kHeadDim;
    float* o_base          = O + static_cast<std::size_t>(q_head) * seq_q * kHeadDim;

    // LDS staging buffers (with +8 padding on inner dim where helpful to minimize bank conflicts).
    extern __shared__ __align__(16) uint16_t lds_mem[];
    uint16_t* s_q = lds_mem;                                  // [16][kHeadDim]
    uint16_t* s_k = s_q + kWmmaM * kHeadDim;                  // [16][kHeadDim]
    uint16_t* s_p = s_k + kWmmaN * kHeadDim;                  // [16][16]

    // Cooperative load of Q tile [16, kHeadDim] into LDS.
    for (int idx = lane; idx < kWmmaM * kHeadDim; idx += kWaveSize) {
        const int r = idx / kHeadDim;
        const int d = idx % kHeadDim;
        const int q_row = q_block_start + r;
        s_q[idx] = (q_row < seq_q) ? q_base[static_cast<std::size_t>(q_row) * kHeadDim + d] : 0u;
    }
    wgp_lds_barrier();

    constexpr int kNumDBlocks = kHeadDim / kWmmaN;
    f32x8_t o_acc[kNumDBlocks];
    for (int db = 0; db < kNumDBlocks; ++db) {
        o_acc[db] = f32x8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    // Online softmax state per lane's 8 assigned query rows (wmma_d_row(i, lane)).
    float m_row[kAccElemsPerLane];
    float l_row[kAccElemsPerLane];
    for (int i = 0; i < kAccElemsPerLane; ++i) {
        m_row[i] = -3.402823466e+38f;
        l_row[i] = 0.0f;
    }

    const int max_kv_pos = causal
        ? ((q_offset + q_block_start + kWmmaM < seq_kv) ? (q_offset + q_block_start + kWmmaM) : seq_kv)
        : seq_kv;

    const bool maskless_kv_aligned =
        ::strata::gfx1101::ext_wave3::allow_maskless_wide_wmma_fa(
            static_cast<uint32_t>(seq_kv > 0 ? seq_kv : 0), static_cast<uint32_t>(kWmmaN), causal);

    for (int kv_start = 0; kv_start < max_kv_pos; kv_start += kWmmaN) {
        // 1. Load K tile [16, kHeadDim] into LDS.
        for (int idx = lane; idx < kWmmaN * kHeadDim; idx += kWaveSize) {
            const int r = idx / kHeadDim;
            const int d = idx % kHeadDim;
            const int kv_row = kv_start + r;
            s_k[idx] = (maskless_kv_aligned || kv_row < seq_kv)
                ? k_base[static_cast<std::size_t>(kv_row) * kHeadDim + d] : 0u;
        }
        wgp_lds_barrier();

        // 2. S = Q * K^T via BF16 WMMA (16x16 FP32 accumulator).
        f32x8_t s_acc = f32x8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        const int ab_idx = wmma_ab_index(lane);

        for (int k_step = 0; k_step < kHeadDim; k_step += kWmmaK) {
#if defined(__gfx1200__) || defined(__gfx1201__)
            bf16x8_raw_t a_frag;
            bf16x8_raw_t b_frag;
            const int k_base_lane = k_step + wmma_gfx12_k_base(lane);
            for (int kk = 0; kk < kGfx12FragElems; ++kk) {
                a_frag[kk] = static_cast<short>(s_q[ab_idx * kHeadDim + k_base_lane + kk]);
                b_frag[kk] = static_cast<short>(s_k[ab_idx * kHeadDim + k_base_lane + kk]);
            }
#else
            bf16x16_raw_t a_frag;
            bf16x16_raw_t b_frag;
            for (int kk = 0; kk < kGfx11FragElems; ++kk) {
                a_frag[kk] = static_cast<short>(s_q[ab_idx * kHeadDim + k_step + kk]);
                b_frag[kk] = static_cast<short>(s_k[ab_idx * kHeadDim + k_step + kk]);
            }
#endif
            s_acc = wmma_bf16_f32_w32(a_frag, b_frag, s_acc);
        }

        // 3. Apply scale, causal mask, and online softmax update; write BF16 P to s_p.
        const int col = wmma_d_col(lane);
        const int kv_pos = kv_start + col;

        for (int i = 0; i < kAccElemsPerLane; ++i) {
            const int r = wmma_d_row(i, lane);
            const int q_pos = q_offset + q_block_start + r;
            float score = s_acc[i] * scale;
            const bool masked = (!maskless_kv_aligned) && ((kv_pos >= seq_kv) || (causal && kv_pos > q_pos));
            if (masked) {
                score = -3.402823466e+38f;
            }

            const float tile_max = halfwave_max(score);
            const float m_new = fmaxf(m_row[i], tile_max);
            const float alpha = (m_row[i] > -1e37f) ? expf(m_row[i] - m_new) : 0.0f;
            const float p_val = masked ? 0.0f : expf(score - m_new);
            const float tile_sum = halfwave_sum(p_val);

            // Rescale existing O accumulator for this query row.
            for (int db = 0; db < kNumDBlocks; ++db) {
                o_acc[db][i] *= alpha;
            }
            l_row[i] = l_row[i] * alpha + tile_sum;
            m_row[i] = m_new;

            s_p[r * kWmmaN + col] = f32_to_bf16_rne(p_val);
        }
        wgp_lds_barrier();

        // 4. Load V tile [16, kHeadDim] into s_k (reusing LDS) and compute O += P * V via WMMA.
        for (int idx = lane; idx < kWmmaN * kHeadDim; idx += kWaveSize) {
            const int r = idx / kHeadDim;
            const int d = idx % kHeadDim;
            const int kv_row = kv_start + r;
            s_k[idx] = (maskless_kv_aligned || kv_row < seq_kv)
                ? v_base[static_cast<std::size_t>(kv_row) * kHeadDim + d] : 0u;
        }
        wgp_lds_barrier();

        for (int db = 0; db < kNumDBlocks; ++db) {
            const int d_col = db * kWmmaN + ab_idx;
#if defined(__gfx1200__) || defined(__gfx1201__)
            bf16x8_raw_t p_frag;
            bf16x8_raw_t v_frag;
            const int k_base_lane = wmma_gfx12_k_base(lane);
            for (int kk = 0; kk < kGfx12FragElems; ++kk) {
                p_frag[kk] = static_cast<short>(s_p[ab_idx * kWmmaN + k_base_lane + kk]);
                v_frag[kk] = static_cast<short>(s_k[(k_base_lane + kk) * kHeadDim + d_col]);
            }
#else
            bf16x16_raw_t p_frag;
            bf16x16_raw_t v_frag;
            for (int kk = 0; kk < kGfx11FragElems; ++kk) {
                p_frag[kk] = static_cast<short>(s_p[ab_idx * kWmmaN + kk]);
                v_frag[kk] = static_cast<short>(s_k[kk * kHeadDim + d_col]);
            }
#endif
            o_acc[db] = wmma_bf16_f32_w32(p_frag, v_frag, o_acc[db]);
        }
        wgp_lds_barrier();
    }

    // 5. Normalize and store O.
    const int d_col_local = wmma_d_col(lane);
    for (int i = 0; i < kAccElemsPerLane; ++i) {
        const int r = wmma_d_row(i, lane);
        const int q_row = q_block_start + r;
        if (q_row >= seq_q) {
            continue;
        }
        const float inv_l = (l_row[i] > 0.0f) ? (1.0f / l_row[i]) : 0.0f;
        for (int db = 0; db < kNumDBlocks; ++db) {
            const int d = db * kWmmaN + d_col_local;
            o_base[static_cast<std::size_t>(q_row) * kHeadDim + d] = o_acc[db][i] * inv_l;
        }
    }
#else
    (void)Q; (void)K; (void)V; (void)O;
    (void)seq_q; (void)seq_kv; (void)n_q_heads; (void)n_kv_heads;
    (void)q_offset; (void)scale; (void)causal;
#endif
}

}  // namespace device

#endif  // defined(__HIPCC__)

// ---------------------------------------------------------------------------
// CPU Reference Online-Softmax BF16 Flash Attention Implementation
// ---------------------------------------------------------------------------

struct FlashAttnConfig {
    int seq_q      = 0;
    int seq_kv     = 0;
    int n_q_heads  = 0;
    int n_kv_heads = 0;
    int head_dim   = 0;
    int q_offset   = 0;      // Starting position of query 0 in KV timeline (for causal mask)
    int tile_kv    = 32;     // KV tile size for online softmax
    float scale    = 0.0f;   // If <= 0, defaults to 1 / sqrt(head_dim)
    bool causal    = true;
};

/// Complete CPU reference online-softmax BF16 Flash Attention.
/// Matches the RDNA3 WMMA dataflow:
///   - Q, K, V inputs are rounded to BF16 (RNE) before matmul
///   - Q*K^T dot products accumulate in FP32
///   - Online softmax updates (m_i, l_i) execute in FP32 over `tile_kv` blocks
///   - Tile probabilities P are rounded to BF16 (RNE) before P*V accumulation in FP32
///   - Output O is normalized in FP32
/// Layout of Q, O: [n_q_heads, seq_q, head_dim]
/// Layout of K, V: [n_kv_heads, seq_kv, head_dim]
inline bool flash_attn_bf16_cpu_ref(
    const float* Q,
    const float* K,
    const float* V,
    float* O,
    const FlashAttnConfig& cfg) {
    if (Q == nullptr || K == nullptr || V == nullptr || O == nullptr) {
        return false;
    }
    if (cfg.seq_q <= 0 || cfg.seq_kv <= 0 || cfg.n_q_heads <= 0 ||
        cfg.n_kv_heads <= 0 || cfg.head_dim <= 0 || cfg.tile_kv <= 0) {
        return false;
    }
    if ((cfg.n_q_heads % cfg.n_kv_heads) != 0) {
        return false;
    }

    const int gqa_ratio = cfg.n_q_heads / cfg.n_kv_heads;
    const float scale = (std::isfinite(cfg.scale) && cfg.scale > 0.0f)
        ? cfg.scale
        : (1.0f / std::sqrt(static_cast<float>(cfg.head_dim)));

    // Quantize one KV head at a time and one Q row at a time into BF16-rounded FP32
    // (bit-identical to storing uint16_t BF16 and widening per MAC, with lower peak memory
    // and no per-MAC bit-cast overhead).
    const std::size_t head_dim_sz = static_cast<std::size_t>(cfg.head_dim);
    const std::size_t kv_head_elems = static_cast<std::size_t>(cfg.seq_kv) * head_dim_sz;
    const std::size_t q_head_elems = static_cast<std::size_t>(cfg.seq_q) * head_dim_sz;

    std::vector<float> q_row_bf16(head_dim_sz);
    std::vector<float> k_head_bf16(kv_head_elems);
    std::vector<float> v_head_bf16(kv_head_elems);
    std::vector<float> scores(static_cast<std::size_t>(cfg.tile_kv));
    std::vector<float> probs_bf16(static_cast<std::size_t>(cfg.tile_kv));
    std::vector<float> o_acc(head_dim_sz);

    const float neg_inf = -std::numeric_limits<float>::infinity();
    int cached_hkv = -1;

    for (int hq = 0; hq < cfg.n_q_heads; ++hq) {
        const int hkv = hq / gqa_ratio;
        if (hkv != cached_hkv) {
            const float* k_src = K + static_cast<std::size_t>(hkv) * kv_head_elems;
            const float* v_src = V + static_cast<std::size_t>(hkv) * kv_head_elems;
            for (std::size_t i = 0; i < kv_head_elems; ++i) {
                k_head_bf16[i] = quantize_bf16_f32(k_src[i]);
                v_head_bf16[i] = quantize_bf16_f32(v_src[i]);
            }
            cached_hkv = hkv;
        }
        const float* q_head_src = Q + static_cast<std::size_t>(hq) * q_head_elems;
        float* o_head_ptr = O + static_cast<std::size_t>(hq) * q_head_elems;

        for (int qi = 0; qi < cfg.seq_q; ++qi) {
            const float* q_src_row = q_head_src + static_cast<std::size_t>(qi) * head_dim_sz;
            for (std::size_t d = 0; d < head_dim_sz; ++d) {
                q_row_bf16[d] = quantize_bf16_f32(q_src_row[d]);
            }
            const int q_pos = cfg.q_offset + qi;
            const int kv_limit = cfg.causal
                ? std::min(cfg.seq_kv, q_pos + 1)
                : cfg.seq_kv;

            float m_running = neg_inf;
            float l_running = 0.0f;
            std::fill(o_acc.begin(), o_acc.end(), 0.0f);

            for (int kv_start = 0; kv_start < kv_limit; kv_start += cfg.tile_kv) {
                const int tile_len = std::min(cfg.tile_kv, kv_limit - kv_start);

                // 1. Q * K^T in FP32 from BF16 operands, tracking tile max.
                float tile_max = neg_inf;
                for (int t = 0; t < tile_len; ++t) {
                    const float* k_row =
                        k_head_bf16.data() + static_cast<std::size_t>(kv_start + t) * head_dim_sz;
                    float dot = 0.0f;
                    for (std::size_t d = 0; d < head_dim_sz; ++d) {
                        dot += q_row_bf16[d] * k_row[d];
                    }
                    const float s = dot * scale;
                    scores[static_cast<std::size_t>(t)] = s;
                    if (s > tile_max) {
                        tile_max = s;
                    }
                }

                // 2. Online softmax rescaling (guard against all--inf/NaN tiles to avoid (-inf)-(-inf)=NaN).
                const float m_new = std::max(m_running, tile_max);
                if (!std::isfinite(m_new)) {
                    continue;
                }
                const float alpha = (m_running == neg_inf) ? 0.0f : std::exp(m_running - m_new);
                if (alpha != 1.0f) {
                    for (std::size_t d = 0; d < head_dim_sz; ++d) {
                        o_acc[d] *= alpha;
                    }
                }

                float tile_sum = 0.0f;
                for (int t = 0; t < tile_len; ++t) {
                    const float s = scores[static_cast<std::size_t>(t)];
                    const float p = std::isfinite(s) ? std::exp(s - m_new) : 0.0f;
                    tile_sum += p;
                    probs_bf16[static_cast<std::size_t>(t)] = quantize_bf16_f32(p);
                }

                l_running = l_running * alpha + tile_sum;
                m_running = m_new;

                // 3. O += P_bf16 * V_bf16 accumulated in FP32.
                for (int t = 0; t < tile_len; ++t) {
                    const float p_q = probs_bf16[static_cast<std::size_t>(t)];
                    const float* v_row =
                        v_head_bf16.data() + static_cast<std::size_t>(kv_start + t) * head_dim_sz;
                    for (std::size_t d = 0; d < head_dim_sz; ++d) {
                        o_acc[d] += p_q * v_row[d];
                    }
                }
            }

            // 4. Final normalization.
            float* o_row = o_head_ptr + static_cast<std::size_t>(qi) * head_dim_sz;
            const float inv_l = (l_running > 0.0f && std::isfinite(l_running)) ? (1.0f / l_running) : 0.0f;
            for (std::size_t d = 0; d < head_dim_sz; ++d) {
                o_row[d] = o_acc[d] * inv_l;
            }
        }
    }
    return true;
}

}  // namespace strata::kernels::rdna3_bf16_fa

#endif  // STRATA_KERNELS_RDNA3_BF16_WMMA_FA_HPP
