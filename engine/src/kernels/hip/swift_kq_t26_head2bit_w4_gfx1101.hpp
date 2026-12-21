// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// engine/src/kernels/hip/swift_kq_t26_head2bit_w4_gfx1101.hpp
//
// Track 1 (Session 11 Part 18 — 10-Parallel Wave 4, RX 7800 XT / gfx1101):
//   1. kq_dense T=2..6 speculative-verify weight-reuse GEMV (Q4_K / Q5_K):
//      - Part 16 handled T=1 fused multi-projection decode.
//      - Wave 4 loads each quantized weight superblock once into registers,
//        decodes scales/mins/nibbles once, and accumulates across T=2..6
//        token activations in registers (0 B LDS, SCR=0 B, VGPR<=96 target,
//        NT=false, 1 row per Wave32 warp, 0 ULP FP32 parity vs sequential T=1).
//      - Target measured hotspot: kq_dense (3,032.0 us/r, 23.2%).
//   2. head_2bit Wave32 packed 2-bit sign/magnitude screening kernel & host
//      reference using branchless bit-extract / ballot / popc patterns:
//      - 0 B LDS (0 bank conflicts), SCR=0 B, exact Top-K threshold screening.
//      - Target measured hotspot: head_2bit (376.8 us/r, 2.9%).
//
// Guarded by STRATA_SWIFT_KQ_T26_HEAD2BIT_W4=0|1 (default 0 / OFF).
//
// Hard invariants (RX 7800 XT / gfx1101 / ROCm 10.2 / Wave32 / 60 CUs):
//   - Zero edits to engine/include/strata/ or engine/src/mix/.
//   - Zero raw v_dot4_i32_i8 inline ASM.
//   - Zero static float* s_scratch.
//   - Zero hipMalloc during HIP-Graph capture.
//   - 0 B LDS (kLdsBytes == 0), SCR = 0 B (kScratchBytes == 0).
//   - Non-temporal loads DISABLED (kUseNtLoads == false).
//   - Opt-in runtime default = 0.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

#if defined(__HIPCC__)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#define STRATA_W4_HD __host__ __device__ __forceinline__
#define STRATA_W4_D  __device__ __forceinline__
#else
#define STRATA_W4_HD inline
#define STRATA_W4_D  inline
#endif

namespace strata::kernels::swift_kq_t26_head2bit_w4 {

// ---------------------------------------------------------------------------
// Hardware & kernel geometry constants (RX 7800 XT / gfx1101 / Wave32)
// ---------------------------------------------------------------------------
inline constexpr int    kGfx1101CUs                 = 60;
inline constexpr int    kGfx1101WgPs                = 30;
inline constexpr int    kWaveSize                   = 32;
inline constexpr int    kBlockThreads               = 256;
inline constexpr int    kWarpsPerBlock              = kBlockThreads / kWaveSize;   // 8
inline constexpr int    kRowsPerWarp                = 1;                           // NEVER 2
inline constexpr int    kRowsPerBlock               = kWarpsPerBlock * kRowsPerWarp; // 8
inline constexpr int    kLdsBytes                   = 0;
inline constexpr int    kScratchBytes               = 0;
inline constexpr bool   kUseNtLoads                 = false;
inline constexpr int    kTargetMaxVgpr              = 96;
inline constexpr int    kMinVerifyT                 = 2;
inline constexpr int    kMaxVerifyT                 = 6;

// GGML K-quant / Q8_1 format constants
inline constexpr int    kTypeQ4K                    = 12;
inline constexpr int    kTypeQ5K                    = 13;
inline constexpr int    kSuperblockElems            = 256;
inline constexpr int    kQ81Elems                   = 32;
inline constexpr int    kQ4KBlockBytes              = 144;
inline constexpr int    kQ5KBlockBytes              = 176;
inline constexpr int    kQ81BlockBytes              = 36;
inline constexpr int    kSubblocksPerSuperblock     = kSuperblockElems / kQ81Elems; // 8

// Measured baseline hotspot references (Native Strata Swift Decode)
inline constexpr double kKqDenseBaselineUsPerRound  = 3032.0;
inline constexpr double kHead2BitBaselineUsPerRound = 376.8;

// head_2bit packed sign/magnitude format constants (16 codes per uint32_t)
// Encoding per 2-bit slot:
//   bit 0 (0x1): magnitude high (1 => |x| >= threshold, 0 => pruned/zero)
//   bit 1 (0x2): sign bit       (0 => non-negative,   1 => negative)
// Decoded values:
//   0b00 (0) ->  0
//   0b01 (1) -> +1
//   0b10 (2) ->  0 (negative zero canonicalized to 0 on encode)
//   0b11 (3) -> -1
inline constexpr int      kHead2BitBitsPerCode      = 2;
inline constexpr int      kHead2BitCodesPerWord     = 32 / kHead2BitBitsPerCode;   // 16
inline constexpr int      kHead2BitLdsBankConflicts = 0;
inline constexpr uint32_t kHead2BitMagMask          = 0x55555555u;

static_assert(kWaveSize == 32, "gfx1101 Wave32 required");
static_assert(kBlockThreads == 256, "gfx1101 block size must be 256 threads");
static_assert(kWarpsPerBlock == 8, "8 Wave32 warps per block");
static_assert(kRowsPerWarp == 1, "MUST preserve 1 row/warp to avoid rdna_kq_rows2 regression");
static_assert(kLdsBytes == 0, "Zero LDS required");
static_assert(kScratchBytes == 0, "SCR = 0 B required");
static_assert(!kUseNtLoads, "NT loads on unaligned K-quant weights are forbidden");
static_assert(kTargetMaxVgpr <= 96, "VGPR target must be <= 96");
static_assert(kHead2BitCodesPerWord == 16, "16 2-bit codes per uint32_t");
static_assert(kHead2BitLdsBankConflicts == 0, "Zero LDS bank conflicts required");

// ---------------------------------------------------------------------------
// Opt-in runtime env flag: STRATA_SWIFT_KQ_T26_HEAD2BIT_W4=0|1 (default 0)
// Cached atomic/once helper (lock-free fast path after first read).
// ---------------------------------------------------------------------------
[[nodiscard]] inline bool env_enabled_value(const char* v) noexcept {
    return (v != nullptr && v[0] == '1' && v[1] == '\0');
}

inline std::atomic<int>& env_flag_cache_storage() noexcept {
    static std::atomic<int> cached{-1};
    return cached;
}

[[nodiscard]] inline bool swift_kq_t26_head2bit_w4_enabled() noexcept {
    std::atomic<int>& cached = env_flag_cache_storage();
    int state = cached.load(std::memory_order_acquire);
    if (state == -1) {
        const int parsed = env_enabled_value(
            std::getenv("STRATA_SWIFT_KQ_T26_HEAD2BIT_W4")) ? 1 : 0;
        int expected = -1;
        if (cached.compare_exchange_strong(expected, parsed,
                                             std::memory_order_release,
                                             std::memory_order_acquire)) {
            state = parsed;
        } else {
            state = expected;
        }
    }
    return state == 1;
}

// Host-test helper: invalidate the cached flag so unit tests can re-sample env.
inline void reset_swift_kq_t26_head2bit_w4_env_cache_for_test() noexcept {
    env_flag_cache_storage().store(-1, std::memory_order_release);
}

// ---------------------------------------------------------------------------
// Q4_K / Q5_K format helpers & planner (T=2..6 speculative verify)
// ---------------------------------------------------------------------------
[[nodiscard]] constexpr int kq_block_bytes(int type) noexcept {
    return (type == kTypeQ4K) ? kQ4KBlockBytes
         : (type == kTypeQ5K) ? kQ5KBlockBytes
         : 0;
}

[[nodiscard]] constexpr int blocks_for_rows(int rows) noexcept {
    return (rows > 0)
        ? static_cast<int>((static_cast<uint64_t>(rows) + static_cast<uint64_t>(kRowsPerBlock - 1)) /
                           static_cast<uint64_t>(kRowsPerBlock))
        : 0;
}

struct KqT26Plan {
    bool   valid           = false;
    int    type            = 0;
    int    rows            = 0;
    int    n_in            = 0;
    int    t_tokens        = 0;
    int    n_superblocks   = 0;
    int    block_bytes     = 0;
    int    total_blocks    = 0;
    int    rows_per_warp   = kRowsPerWarp;
    int    lds_bytes       = kLdsBytes;
    int    scratch_bytes   = kScratchBytes;
    int    target_max_vgpr = kTargetMaxVgpr;
    bool   use_nt_loads    = kUseNtLoads;
    double blocks_per_cu   = 0.0;
    double warps_per_cu    = 0.0;
};

[[nodiscard]] constexpr KqT26Plan plan_kq_t26(int type, int rows, int n_in, int t_tokens) noexcept {
    KqT26Plan p{};
    p.type = type;
    p.rows = rows;
    p.n_in = n_in;
    p.t_tokens = t_tokens;

    const int bb = kq_block_bytes(type);
    if (bb == 0 ||
        rows <= 0 ||
        n_in <= 0 || (n_in % kSuperblockElems) != 0 ||
        t_tokens < kMinVerifyT || t_tokens > kMaxVerifyT) {
        return p;
    }

    const int tb = blocks_for_rows(rows);
    if (tb <= 0) {
        return p;
    }

    p.n_superblocks = n_in / kSuperblockElems;
    p.block_bytes   = bb;
    p.total_blocks  = tb;
    p.blocks_per_cu = static_cast<double>(tb) / static_cast<double>(kGfx1101CUs);
    p.warps_per_cu  = static_cast<double>(tb * kWarpsPerBlock) / static_cast<double>(kGfx1101CUs);
    p.valid         = true;
    return p;
}

// ---------------------------------------------------------------------------
// Analytical HBM traffic savings calculator (T=2..6 weight reuse vs seq T=1)
// ---------------------------------------------------------------------------
struct KqT26TrafficReport {
    bool     valid                          = false;
    int      type                           = 0;
    int      rows                           = 0;
    int      n_in                           = 0;
    int      t_tokens                       = 0;
    uint64_t weight_bytes                   = 0u;
    uint64_t act_bytes_per_token            = 0u;
    uint64_t output_bytes_per_token         = 0u;
    uint64_t seq_t1_hbm_bytes               = 0u;
    uint64_t reuse_hbm_bytes                = 0u;
    uint64_t saved_hbm_bytes                = 0u;
    double   weight_reuse_factor            = 0.0;
    double   total_traffic_reduction_factor = 0.0;
    double   weight_bw_saved_pct            = 0.0;
};

[[nodiscard]] constexpr KqT26TrafficReport estimate_kq_t26_hbm_traffic(
    int type, int rows, int n_in, int t_tokens) noexcept {
    KqT26TrafficReport r{};
    r.type     = type;
    r.rows     = rows;
    r.n_in     = n_in;
    r.t_tokens = t_tokens;

    const int bb = kq_block_bytes(type);
    if (bb == 0 ||
        rows <= 0 ||
        n_in <= 0 || (n_in % kSuperblockElems) != 0 ||
        t_tokens < kMinVerifyT || t_tokens > kMaxVerifyT) {
        return r;
    }

    const uint64_t nsb = static_cast<uint64_t>(n_in / kSuperblockElems);
    const uint64_t urows = static_cast<uint64_t>(rows);
    const uint64_t ut = static_cast<uint64_t>(t_tokens);
    const uint64_t q81_blocks = static_cast<uint64_t>(n_in / kQ81Elems);

    r.weight_bytes           = urows * nsb * static_cast<uint64_t>(bb);
    r.act_bytes_per_token    = q81_blocks * static_cast<uint64_t>(kQ81BlockBytes);
    r.output_bytes_per_token = urows * sizeof(float);

    const uint64_t io_per_tok = r.act_bytes_per_token + r.output_bytes_per_token;
    r.seq_t1_hbm_bytes = ut * (r.weight_bytes + io_per_tok);
    r.reuse_hbm_bytes  = r.weight_bytes + ut * io_per_tok;
    r.saved_hbm_bytes  = r.seq_t1_hbm_bytes - r.reuse_hbm_bytes;

    r.weight_reuse_factor = static_cast<double>(t_tokens);
    r.total_traffic_reduction_factor =
        static_cast<double>(r.seq_t1_hbm_bytes) / static_cast<double>(r.reuse_hbm_bytes);
    r.weight_bw_saved_pct = (1.0 - 1.0 / static_cast<double>(t_tokens)) * 100.0;
    r.valid = true;
    return r;
}

// ---------------------------------------------------------------------------
// Q8_1 block & low-level math helpers (zero raw v_dot4_i32_i8 inline ASM)
// ---------------------------------------------------------------------------
struct alignas(4) HostQ81Block {
    uint16_t d_f16;
    uint16_t s_f16;
    int8_t   qs[kQ81Elems];
};
static_assert(sizeof(HostQ81Block) == kQ81BlockBytes, "Q8_1 block must be 36 bytes");

[[nodiscard]] STRATA_W4_HD float fp16_to_f32_bits(uint16_t h) noexcept {
#if defined(__HIPCC__) && defined(__HIP_DEVICE_COMPILE__)
    __half hv;
    __builtin_memcpy(&hv, &h, sizeof(hv));
    return __half2float(hv);
#else
    const uint32_t sign = static_cast<uint32_t>(h >> 15) << 31;
    uint32_t exp        = (h >> 10) & 0x1Fu;
    uint32_t mant       = h & 0x03FFu;
    uint32_t out;
    if (exp == 0u) {
        if (mant == 0u) {
            out = sign;
        } else {
            exp = 1u;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            out = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    return std::bit_cast<float>(out);
#endif
}

[[nodiscard]] STRATA_W4_HD uint32_t load_u32_le(const uint8_t* p) noexcept {
    uint32_t v = 0u;
#if defined(__HIPCC__) && defined(__HIP_DEVICE_COMPILE__)
    __builtin_memcpy(&v, p, sizeof(v));
#else
    std::memcpy(&v, p, sizeof(v));
#endif
    return v;
}

[[nodiscard]] STRATA_W4_HD uint64_t load_u64_le(const uint8_t* p) noexcept {
    uint64_t v = 0u;
#if defined(__HIPCC__) && defined(__HIP_DEVICE_COMPILE__)
    __builtin_memcpy(&v, p, sizeof(v));
#else
    std::memcpy(&v, p, sizeof(v));
#endif
    return v;
}

// Portable signed 4-byte dot product (NO raw v_dot4_i32_i8 inline ASM).
[[nodiscard]] STRATA_W4_HD int32_t dot4_s8(uint32_t a, uint32_t b, int32_t acc) noexcept {
#if defined(__HIPCC__) && defined(__HIP_DEVICE_COMPILE__)
    return __dp4a(static_cast<int>(a), static_cast<int>(b), acc);
#else
    int32_t sum = acc;
    for (int i = 0; i < 4; ++i) {
        const int8_t ai = static_cast<int8_t>((a >> (8 * i)) & 0xFFu);
        const int8_t bi = static_cast<int8_t>((b >> (8 * i)) & 0xFFu);
        sum += static_cast<int32_t>(ai) * static_cast<int32_t>(bi);
    }
    return sum;
#endif
}

// Exact 5-step butterfly warp sum matching Wave32 __shfl_xor_sync(16,8,4,2,1).
[[nodiscard]] inline float wsum32_host(const float lane_acc[kWaveSize]) noexcept {
    float buf[kWaveSize];
    for (int i = 0; i < kWaveSize; ++i) buf[i] = lane_acc[i];
    for (int offset = 16; offset > 0; offset >>= 1) {
        float next[kWaveSize];
        for (int lane = 0; lane < kWaveSize; ++lane) {
            next[lane] = buf[lane] + buf[lane ^ offset];
        }
        for (int lane = 0; lane < kWaveSize; ++lane) buf[lane] = next[lane];
    }
    return buf[0];
}

// ---------------------------------------------------------------------------
// Host bit-exact reference: sequential T=1 vs T=2..6 weight-reuse GEMV
// ---------------------------------------------------------------------------
[[nodiscard]] inline float kq_row_seq_t1_host(
    int type, const uint8_t* w, const HostQ81Block* x, int n_in, int row) noexcept {
    const int bb  = kq_block_bytes(type);
    const int nsb = n_in / kSuperblockElems;
    float lane_acc[kWaveSize];

    for (int lane = 0; lane < kWaveSize; ++lane) {
        const int j           = lane >> 2;
        const int l           = lane & 3;
        const int l0          = l * 8;
        const int nibble_sh   = 4 * (j & 1);
        const int kq_q_off    = ((type == kTypeQ4K) ? 16 : 48) + (j >> 1) * 32 + l0;
        const int kq_h_off    = 16 + l0;
        const int kq_sc_shift = (j & 3) << 3;

        float acc = 0.0f;
        const uint8_t* b = w + static_cast<size_t>(row) * static_cast<size_t>(nsb) * static_cast<size_t>(bb);
        const HostQ81Block* x_sb = x + j;
        for (int sb = 0; sb < nsb; ++sb, b += bb, x_sb += kSubblocksPerSuperblock) {
            const uint64_t q64 = load_u64_le(b + kq_q_off);
            uint32_t v0 = (static_cast<uint32_t>(q64) >> nibble_sh) & 0x0f0f0f0fu;
            uint32_t v1 = (static_cast<uint32_t>(q64 >> 32) >> nibble_sh) & 0x0f0f0f0fu;
            if (type == kTypeQ5K) {
                const uint64_t h64 = load_u64_le(b + kq_h_off);
                v0 |= ((static_cast<uint32_t>(h64) >> j) & 0x01010101u) << 4;
                v1 |= ((static_cast<uint32_t>(h64 >> 32) >> j) & 0x01010101u) << 4;
            }
            const uint32_t s0 = load_u32_le(b + 4);
            const uint32_t s1 = load_u32_le(b + 8);
            const uint32_t b0 = (s0 >> kq_sc_shift) & 0xffu;
            const uint32_t b1 = (s1 >> kq_sc_shift) & 0xffu;
            int sc = 0;
            int m  = 0;
            if (j < 4) {
                sc = static_cast<int>(b0 & 63u);
                m  = static_cast<int>(b1 & 63u);
            } else {
                const uint32_t b2 = (load_u32_le(b + 12) >> kq_sc_shift) & 0xffu;
                sc = static_cast<int>((b2 & 0x0Fu) | ((b0 >> 6) << 4));
                m  = static_cast<int>((b2 >> 4) | ((b1 >> 6) << 4));
            }
            const uint32_t dm_raw = load_u32_le(b);
            const float d         = fp16_to_f32_bits(static_cast<uint16_t>(dm_raw));
            const float dmin      = fp16_to_f32_bits(static_cast<uint16_t>(dm_raw >> 16));
            const float f1        = d * static_cast<float>(sc);
            const float f2        = dmin * static_cast<float>(m);

            const uint64_t xq64 = load_u64_le(reinterpret_cast<const uint8_t*>(x_sb->qs) + l0);
            const uint32_t xq0  = static_cast<uint32_t>(xq64);
            const uint32_t xq1  = static_cast<uint32_t>(xq64 >> 32);
            int32_t is1 = dot4_s8(v0, xq0, 0);
            is1 = dot4_s8(v1, xq1, is1);
            const float d8 = fp16_to_f32_bits(x_sb->d_f16);
            int32_t is2 = dot4_s8(0x01010101u, xq0, 0);
            is2 = dot4_s8(0x01010101u, xq1, is2);
            acc = std::fmaf(d8, f1 * static_cast<float>(is1) - f2 * static_cast<float>(is2), acc);
        }
        lane_acc[lane] = acc;
    }
    return wsum32_host(lane_acc);
}

// Weight-reuse T=2..6 host kernel simulator:
// Loads/decodes each quantized weight superblock ONCE, then accumulates into T
// register accumulators with identical FP32 FMA order as kq_row_seq_t1_host
// (0 ULP bitwise parity).
template <int T>
inline void kq_row_reuse_t_host(
    int type,
    const uint8_t* w,
    const HostQ81Block* x_batch,
    size_t x_stride_blocks,
    int n_in,
    int row,
    float out_tok[T]) noexcept {
    static_assert(T >= kMinVerifyT && T <= kMaxVerifyT, "T must be in [2, 6]");
    const int bb  = kq_block_bytes(type);
    const int nsb = n_in / kSuperblockElems;
    float lane_acc[T][kWaveSize];

    for (int lane = 0; lane < kWaveSize; ++lane) {
        const int j           = lane >> 2;
        const int l           = lane & 3;
        const int l0          = l * 8;
        const int nibble_sh   = 4 * (j & 1);
        const int kq_q_off    = ((type == kTypeQ4K) ? 16 : 48) + (j >> 1) * 32 + l0;
        const int kq_h_off    = 16 + l0;
        const int kq_sc_shift = (j & 3) << 3;

        float acc[T];
        for (int t = 0; t < T; ++t) acc[t] = 0.0f;

        const uint8_t* b = w + static_cast<size_t>(row) * static_cast<size_t>(nsb) * static_cast<size_t>(bb);
        for (int sb = 0; sb < nsb; ++sb, b += bb) {
            // Single weight superblock load & decode reused across all T tokens.
            const uint64_t q64 = load_u64_le(b + kq_q_off);
            uint32_t v0 = (static_cast<uint32_t>(q64) >> nibble_sh) & 0x0f0f0f0fu;
            uint32_t v1 = (static_cast<uint32_t>(q64 >> 32) >> nibble_sh) & 0x0f0f0f0fu;
            if (type == kTypeQ5K) {
                const uint64_t h64 = load_u64_le(b + kq_h_off);
                v0 |= ((static_cast<uint32_t>(h64) >> j) & 0x01010101u) << 4;
                v1 |= ((static_cast<uint32_t>(h64 >> 32) >> j) & 0x01010101u) << 4;
            }
            const uint32_t s0 = load_u32_le(b + 4);
            const uint32_t s1 = load_u32_le(b + 8);
            const uint32_t b0 = (s0 >> kq_sc_shift) & 0xffu;
            const uint32_t b1 = (s1 >> kq_sc_shift) & 0xffu;
            int sc = 0;
            int m  = 0;
            if (j < 4) {
                sc = static_cast<int>(b0 & 63u);
                m  = static_cast<int>(b1 & 63u);
            } else {
                const uint32_t b2 = (load_u32_le(b + 12) >> kq_sc_shift) & 0xffu;
                sc = static_cast<int>((b2 & 0x0Fu) | ((b0 >> 6) << 4));
                m  = static_cast<int>((b2 >> 4) | ((b1 >> 6) << 4));
            }
            const uint32_t dm_raw = load_u32_le(b);
            const float d         = fp16_to_f32_bits(static_cast<uint16_t>(dm_raw));
            const float dmin      = fp16_to_f32_bits(static_cast<uint16_t>(dm_raw >> 16));
            const float f1        = d * static_cast<float>(sc);
            const float f2        = dmin * static_cast<float>(m);

            const int x_sb_idx = sb * kSubblocksPerSuperblock + j;
            for (int t = 0; t < T; ++t) {
                const HostQ81Block* x_sb = x_batch + static_cast<size_t>(t) * x_stride_blocks + x_sb_idx;
                const uint64_t xq64 = load_u64_le(reinterpret_cast<const uint8_t*>(x_sb->qs) + l0);
                const uint32_t xq0  = static_cast<uint32_t>(xq64);
                const uint32_t xq1  = static_cast<uint32_t>(xq64 >> 32);
                int32_t is1 = dot4_s8(v0, xq0, 0);
                is1 = dot4_s8(v1, xq1, is1);
                const float d8 = fp16_to_f32_bits(x_sb->d_f16);
                int32_t is2 = dot4_s8(0x01010101u, xq0, 0);
                is2 = dot4_s8(0x01010101u, xq1, is2);
                acc[t] = std::fmaf(d8, f1 * static_cast<float>(is1) - f2 * static_cast<float>(is2), acc[t]);
            }
        }
        for (int t = 0; t < T; ++t) lane_acc[t][lane] = acc[t];
    }

    for (int t = 0; t < T; ++t) {
        out_tok[t] = wsum32_host(lane_acc[t]);
    }
}

[[nodiscard]] inline bool run_kq_t26_gemv_host(
    const KqT26Plan& plan,
    const uint8_t* w,
    const HostQ81Block* x_batch,
    size_t x_stride_blocks,
    float* y_batch,
    size_t y_stride) noexcept {
    if (!plan.valid || !w || !x_batch || !y_batch) return false;
    const size_t min_x_stride = static_cast<size_t>(plan.n_in / kQ81Elems);
    if (x_stride_blocks < min_x_stride || y_stride < static_cast<size_t>(plan.rows)) {
        return false;
    }

    for (int bid = 0; bid < plan.total_blocks; ++bid) {
        for (int warp = 0; warp < kWarpsPerBlock; ++warp) {
            const int row = bid * kRowsPerBlock + warp;
            if (row >= plan.rows) continue;
            float tmp[kMaxVerifyT];
            switch (plan.t_tokens) {
                case 2:
                    kq_row_reuse_t_host<2>(plan.type, w, x_batch, x_stride_blocks, plan.n_in, row, tmp);
                    break;
                case 3:
                    kq_row_reuse_t_host<3>(plan.type, w, x_batch, x_stride_blocks, plan.n_in, row, tmp);
                    break;
                case 4:
                    kq_row_reuse_t_host<4>(plan.type, w, x_batch, x_stride_blocks, plan.n_in, row, tmp);
                    break;
                case 5:
                    kq_row_reuse_t_host<5>(plan.type, w, x_batch, x_stride_blocks, plan.n_in, row, tmp);
                    break;
                case 6:
                    kq_row_reuse_t_host<6>(plan.type, w, x_batch, x_stride_blocks, plan.n_in, row, tmp);
                    break;
                default:
                    return false;
            }
            for (int t = 0; t < plan.t_tokens; ++t) {
                y_batch[static_cast<size_t>(t) * y_stride + static_cast<size_t>(row)] = tmp[t];
            }
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// head_2bit packed 2-bit sign/magnitude encode, decode, dot & Top-K screening
// ---------------------------------------------------------------------------
[[nodiscard]] STRATA_W4_HD uint32_t head2bit_encode_code(float x, float threshold) noexcept {
    if (std::fabs(x) < threshold || threshold < 0.0f) {
        return 0u;  // 0b00: pruned / zero
    }
    return (x >= 0.0f) ? 1u : 3u;  // 0b01: +1, 0b11: -1
}

[[nodiscard]] STRATA_W4_HD int32_t head2bit_decode_code(uint32_t code) noexcept {
    const uint32_t c = code & 0x3u;
    if ((c & 0x1u) == 0u) return 0;
    return ((c & 0x2u) == 0u) ? 1 : -1;
}

[[nodiscard]] STRATA_W4_HD uint32_t head2bit_pack16(const float* vals, int count, float threshold) noexcept {
    uint32_t packed = 0u;
    const int n = (count < kHead2BitCodesPerWord) ? count : kHead2BitCodesPerWord;
    for (int i = 0; i < n; ++i) {
        packed |= (head2bit_encode_code(vals[i], threshold) << (2 * i));
    }
    return packed;
}

STRATA_W4_HD void head2bit_unpack16(uint32_t packed, int32_t out[kHead2BitCodesPerWord]) noexcept {
    for (int i = 0; i < kHead2BitCodesPerWord; ++i) {
        out[i] = head2bit_decode_code(packed >> (2 * i));
    }
}

[[nodiscard]] STRATA_W4_HD int32_t popcount_u32(uint32_t x) noexcept {
#if defined(__HIPCC__) && defined(__HIP_DEVICE_COMPILE__)
    return __popc(x);
#else
    return static_cast<int32_t>(std::popcount(x));
#endif
}

// Branchless 16-element 2-bit sign/magnitude dot product via bit ops + popc.
[[nodiscard]] STRATA_W4_HD int32_t head2bit_dot_word(uint32_t q_word, uint32_t k_word) noexcept {
    const uint32_t both_hi   = (q_word & k_word) & kHead2BitMagMask;
    const uint32_t sign_diff = ((q_word ^ k_word) >> 1) & kHead2BitMagMask;
    const uint32_t agree     = both_hi & ~sign_diff;
    const uint32_t disagree  = both_hi & sign_diff;
    return popcount_u32(agree) - popcount_u32(disagree);
}

// Multi-word head dot product over `n_words` packed uint32_t words.
[[nodiscard]] STRATA_W4_HD int32_t head2bit_dot_words(
    const uint32_t* q_words, const uint32_t* k_words, int n_words) noexcept {
    int32_t sum = 0;
    for (int i = 0; i < n_words; ++i) {
        sum += head2bit_dot_word(q_words[i], k_words[i]);
    }
    return sum;
}

// Exact Top-K threshold calculation & Wave32 ballot-word bitmask screening.
// `out_mask` must have at least `(n_heads + 31) / 32` uint32_t entries.
// Returns count of selected heads (all heads with score >= threshold; ties at
// the K-th rank boundary are broken by lowest head index so exactly `min(K, N)`
// heads are set when `strict_exact_k` is true, or `>= K` when false).
[[nodiscard]] inline int head2bit_screen_heads_host(
    const int32_t* scores,
    int n_heads,
    int top_k,
    uint32_t* out_mask,
    int32_t* out_threshold,
    bool strict_exact_k = true) noexcept {
    if (!scores || !out_mask || n_heads <= 0) {
        if (out_threshold) *out_threshold = 0;
        return 0;
    }

    const int n_mask_words = (n_heads + kWaveSize - 1) / kWaveSize;
    for (int w = 0; w < n_mask_words; ++w) out_mask[w] = 0u;

    if (top_k <= 0) {
        if (out_threshold) *out_threshold = INT32_MAX;
        return 0;
    }

    std::vector<int32_t> sorted(scores, scores + n_heads);
    std::sort(sorted.begin(), sorted.end(), std::greater<int32_t>());

    const int clamped_k = (top_k > n_heads) ? n_heads : top_k;
    const int32_t thr   = sorted[static_cast<size_t>(clamped_k - 1)];
    if (out_threshold) *out_threshold = thr;

    int ties_allowed = clamped_k;
    if (strict_exact_k) {
        int gt_count = 0;
        for (int h = 0; h < n_heads; ++h) {
            if (scores[h] > thr) ++gt_count;
        }
        ties_allowed = clamped_k - gt_count;
    }

    int selected   = 0;
    int ties_taken = 0;
    for (int w = 0; w < n_mask_words; ++w) {
        uint32_t ballot = 0u;
        const int base = w * kWaveSize;
        for (int lane = 0; lane < kWaveSize; ++lane) {
            const int h = base + lane;
            if (h >= n_heads) break;
            bool pass = false;
            if (scores[h] > thr) {
                pass = true;
            } else if (scores[h] == thr) {
                if (!strict_exact_k) {
                    pass = true;
                } else if (ties_taken < ties_allowed) {
                    pass = true;
                    ++ties_taken;
                }
            }
            if (pass) {
                ballot |= (1u << lane);
                ++selected;
            }
        }
        out_mask[w] = ballot;
    }
    return selected;
}

// ---------------------------------------------------------------------------
// Device kernels (compiled only under __HIPCC__)
// ---------------------------------------------------------------------------
#ifdef __HIPCC__

STRATA_W4_D float wsum32_dev(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

// T=2..6 speculative-verify weight-reuse GEMV kernel for Q4_K (12) / Q5_K (13).
// - 0 B LDS, SCR = 0 B, NT = false, 1 row per Wave32 warp, VGPR <= 96 target.
// - Zero raw v_dot4_i32_i8 inline ASM.
template <int FMT, int T>
__global__ void __launch_bounds__(kBlockThreads, 2) swift_kq_t26_reuse_kernel(
    const uint8_t* __restrict__ w,
    const HostQ81Block* __restrict__ x_batch,
    size_t x_stride_blocks,
    float* __restrict__ y_batch,
    size_t y_stride,
    int rows,
    int n_in) {
    static_assert(FMT == kTypeQ4K || FMT == kTypeQ5K, "FMT must be Q4_K (12) or Q5_K (13)");
    static_assert(T >= kMinVerifyT && T <= kMaxVerifyT, "T must be in [2, 6]");

    const int bid  = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const int row  = bid * kRowsPerBlock + warp;
    if (row >= rows) return;

    const int bb          = (FMT == kTypeQ4K) ? kQ4KBlockBytes : kQ5KBlockBytes;
    const int nsb         = n_in / kSuperblockElems;
    const int j           = lane >> 2;
    const int l           = lane & 3;
    const int l0          = l * 8;
    const int nibble_sh   = 4 * (j & 1);
    const int kq_q_off    = ((FMT == kTypeQ4K) ? 16 : 48) + (j >> 1) * 32 + l0;
    const int kq_h_off    = 16 + l0;
    const int kq_sc_shift = (j & 3) << 3;

    float acc[T];
    #pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.0f;

    const uint8_t* b = w + static_cast<size_t>(row) * static_cast<size_t>(nsb) * static_cast<size_t>(bb);
    for (int sb = 0; sb < nsb; ++sb, b += bb) {
        const uint64_t q64 = load_u64_le(b + kq_q_off);
        uint32_t v0 = (static_cast<uint32_t>(q64) >> nibble_sh) & 0x0f0f0f0fu;
        uint32_t v1 = (static_cast<uint32_t>(q64 >> 32) >> nibble_sh) & 0x0f0f0f0fu;
        if constexpr (FMT == kTypeQ5K) {
            const uint64_t h64 = load_u64_le(b + kq_h_off);
            v0 |= ((static_cast<uint32_t>(h64) >> j) & 0x01010101u) << 4;
            v1 |= ((static_cast<uint32_t>(h64 >> 32) >> j) & 0x01010101u) << 4;
        }
        const uint32_t s0 = load_u32_le(b + 4);
        const uint32_t s1 = load_u32_le(b + 8);
        const uint32_t b0 = (s0 >> kq_sc_shift) & 0xffu;
        const uint32_t b1 = (s1 >> kq_sc_shift) & 0xffu;
        int sc = 0;
        int m  = 0;
        if (j < 4) {
            sc = static_cast<int>(b0 & 63u);
            m  = static_cast<int>(b1 & 63u);
        } else {
            const uint32_t b2 = (load_u32_le(b + 12) >> kq_sc_shift) & 0xffu;
            sc = static_cast<int>((b2 & 0x0Fu) | ((b0 >> 6) << 4));
            m  = static_cast<int>((b2 >> 4) | ((b1 >> 6) << 4));
        }
        const uint32_t dm_raw = load_u32_le(b);
        const float d         = fp16_to_f32_bits(static_cast<uint16_t>(dm_raw));
        const float dmin      = fp16_to_f32_bits(static_cast<uint16_t>(dm_raw >> 16));
        const float f1        = d * static_cast<float>(sc);
        const float f2        = dmin * static_cast<float>(m);

        const int x_sb_idx = sb * kSubblocksPerSuperblock + j;
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            const HostQ81Block* x_sb = x_batch + static_cast<size_t>(t) * x_stride_blocks + x_sb_idx;
            const uint64_t xq64 = load_u64_le(reinterpret_cast<const uint8_t*>(x_sb->qs) + l0);
            const uint32_t xq0  = static_cast<uint32_t>(xq64);
            const uint32_t xq1  = static_cast<uint32_t>(xq64 >> 32);
            int32_t is1 = dot4_s8(v0, xq0, 0);
            is1 = dot4_s8(v1, xq1, is1);
            const float d8 = fp16_to_f32_bits(x_sb->d_f16);
            int32_t is2 = dot4_s8(0x01010101u, xq0, 0);
            is2 = dot4_s8(0x01010101u, xq1, is2);
            acc[t] = fmaf(d8, f1 * static_cast<float>(is1) - f2 * static_cast<float>(is2), acc[t]);
        }
    }

    #pragma unroll
    for (int t = 0; t < T; ++t) {
        const float total = wsum32_dev(acc[t]);
        if (lane == 0) {
            y_batch[static_cast<size_t>(t) * y_stride + static_cast<size_t>(row)] = total;
        }
    }
}

// Wave32 2-bit packed sign/magnitude head screening kernel.
// - Each lane computes 1 head's packed dot score against `q_words`.
// - Uses __ballot_sync + __popc to emit a 32-bit pass mask word per wave.
// - 0 B LDS (0 bank conflicts), SCR = 0 B.
__global__ void __launch_bounds__(kBlockThreads, 2) swift_head2bit_screen_w32_kernel(
    const uint32_t* __restrict__ q_words,
    const uint32_t* __restrict__ k_words,
    int n_heads,
    int n_words_per_head,
    int32_t threshold,
    int32_t* __restrict__ out_scores,
    uint32_t* __restrict__ out_ballot_masks,
    int32_t* __restrict__ out_pass_counts) {
    const int lane    = static_cast<int>(threadIdx.x & 31u);
    const int wave_id = static_cast<int>(blockIdx.x * kWarpsPerBlock + (threadIdx.x >> 5));
    const int head_id = wave_id * kWaveSize + lane;

    int32_t score = INT32_MIN;
    bool pass = false;
    if (head_id < n_heads) {
        const uint32_t* kh = k_words + static_cast<size_t>(head_id) * static_cast<size_t>(n_words_per_head);
        score = head2bit_dot_words(q_words, kh, n_words_per_head);
        if (out_scores) out_scores[head_id] = score;
        pass = (score >= threshold);
    }

    const uint32_t ballot = __ballot_sync(0xFFFFFFFFu, pass);
    if (lane == 0 && (wave_id * kWaveSize) < n_heads) {
        if (out_ballot_masks) out_ballot_masks[wave_id] = ballot;
        if (out_pass_counts)  out_pass_counts[wave_id]  = __popc(ballot);
    }
}

#endif  // __HIPCC__

}  // namespace strata::kernels::swift_kq_t26_head2bit_w4
