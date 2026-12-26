// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// engine/src/kernels/hip/rdna_kq_wave2_gfx1101.hpp
//
// Track 3 (Session 11 Part 16): Opt-in T=1 fused multi-projection Q4_K/Q5_K
// decode GEMV planner, host bit-exact verifier, and gfx1101 kernel wrapper.
//
// Guarded by STRATA_RDNA_KQ_W2=0|1 (default 0 / OFF).
//
// Hard invariants (RX 7800 XT / gfx1101):
//   - 1 row per Wave32 warp (kRowsPerWarp == 1): NEVER halve warps per row
//     (avoids the Session 8 rdna_kq_rows2 regression on 2048-row projections).
//   - Non-temporal loads DISABLED (kUseNtLoads == false): avoids the
//     STRATA_MMVQ_NT_WEIGHTS=1 regression on unaligned K-quant weights.
//   - 0 B LDS (kLdsBytes == 0), SCR = 0 B (kScratchBytes == 0).
//   - Zero raw v_dot4_i32_i8 inline ASM, zero static float* s_scratch,
//     zero hipMalloc during HIP-Graph capture.
//   - Bitwise-identical dot-product accumulation order vs rdna_kq_row_body
//     (delta KLD = 0, 0 ULP parity).
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace strata::kernels::kq_w2 {

// ---------------------------------------------------------------------------
// Hardware & kernel geometry constants (RX 7800 XT / gfx1101)
// ---------------------------------------------------------------------------
inline constexpr int kGfx1101CUs              = 60;
inline constexpr int kGfx1101WgPs             = 30;
inline constexpr int kWaveSize                = 32;
inline constexpr int kBlockThreads            = 256;
inline constexpr int kWarpsPerBlock           = kBlockThreads / kWaveSize;  // 8
inline constexpr int kRowsPerWarp             = 1;                          // NEVER 2
inline constexpr int kRowsPerBlock            = kWarpsPerBlock * kRowsPerWarp; // 8
inline constexpr int kLdsBytes                = 0;
inline constexpr int kScratchBytes            = 0;
inline constexpr bool kUseNtLoads             = false;
inline constexpr int kT1Unroll                = 5;  // matches rdna_kq_row_body UNR for NC <= 2
inline constexpr int kMinBlocksPerCuOn2048    = 4;  // 2048 / 8 = 256 blocks / 60 CUs = 4.267

// GGML K-quant / Q8_1 format constants
inline constexpr int kTypeQ4K                 = 12;
inline constexpr int kTypeQ5K                 = 13;
inline constexpr int kSuperblockElems         = 256;
inline constexpr int kQ81Elems                = 32;
inline constexpr int kQ4KBlockBytes           = 144;
inline constexpr int kQ5KBlockBytes           = 176;
inline constexpr int kSubblocksPerSuperblock  = kSuperblockElems / kQ81Elems; // 8

static_assert(kBlockThreads == 256, "gfx1101 Wave32 block must be 256 threads");
static_assert(kWarpsPerBlock == 8, "8 Wave32 warps per block");
static_assert(kRowsPerWarp == 1, "MUST preserve 1 row/warp to avoid rdna_kq_rows2 regression");
static_assert(kLdsBytes == 0, "Zero LDS required");
static_assert(kScratchBytes == 0, "SCR = 0 B required");
static_assert(!kUseNtLoads, "NT loads on unaligned K-quant weights are forbidden");

// ---------------------------------------------------------------------------
// Opt-in runtime env flag: STRATA_RDNA_KQ_W2=0|1 (default 0)
// ---------------------------------------------------------------------------
inline bool env_enabled_value(const char* v) noexcept {
    return (v != nullptr && v[0] == '1' && v[1] == '\0');
}

inline bool kq_w2_enabled() noexcept {
    static const bool cached = env_enabled_value(std::getenv("STRATA_RDNA_KQ_W2"));
    return cached;
}

// ---------------------------------------------------------------------------
// Block/row partition structures (mirrors KqFusedArgs in rdna_mmvq.cu)
// ---------------------------------------------------------------------------
struct KqW2Args {
    const uint8_t* w0;
    float*         y0;
    int            r0;
    int            b0;  // end block index (exclusive) for projection 0
    const uint8_t* w1;
    float*         y1;
    int            r1;
    int            b1;  // end block index (exclusive) for projection 1
    const uint8_t* w2;
    float*         y2;
    int            r2;
};

struct KqW2Plan {
    bool   valid            = false;
    int    type             = 0;
    int    n_in             = 0;
    int    ncols            = 0;
    int    r0               = 0;
    int    r1               = 0;
    int    r2               = 0;
    int    b0               = 0;  // blocks for proj 0
    int    b1               = 0;  // prefix sum: b0 + blocks for proj 1
    int    total_blocks     = 0;  // b1 + blocks for proj 2
    int    total_rows       = 0;
    int    n_projections    = 0;
    int    xq8_reads_saved  = 0;  // launches fused away (1 for 2-proj, 2 for 3-proj)
    int    lds_bytes        = kLdsBytes;
    int    scratch_bytes    = kScratchBytes;
    int    rows_per_warp    = kRowsPerWarp;
    bool   use_nt_loads     = kUseNtLoads;
    double blocks_per_cu    = 0.0;
    double warps_per_cu     = 0.0;
    double min_proj_blocks_per_cu = 0.0;
};

constexpr int kq_block_bytes(int type) noexcept {
    return (type == kTypeQ4K) ? kQ4KBlockBytes
         : (type == kTypeQ5K) ? kQ5KBlockBytes
         : 0;
}

constexpr int blocks_for_rows(int rows) noexcept {
    return (rows > 0) ? static_cast<int>((static_cast<uint64_t>(rows) + 7u) / 8u) : 0;
}

// Plans a T=1 fused multi-projection Q4_K/Q5_K launch (2-proj QKV+Z or 3-proj Q+K+V).
constexpr KqW2Plan plan_kq_w2(int type, int r0, int r1, int r2, int n_in, int ncols) noexcept {
    KqW2Plan p{};
    p.type = type;
    p.n_in = n_in;
    p.ncols = ncols;
    p.r0 = r0;
    p.r1 = r1;
    p.r2 = r2;
    if ((type != kTypeQ4K && type != kTypeQ5K) ||
        ncols != 1 ||
        n_in <= 0 || (n_in % kSuperblockElems) != 0 ||
        r0 <= 0 || r1 <= 0 || r2 < 0) {
        return p;
    }
    const uint64_t b0_u = (static_cast<uint64_t>(r0) + 7u) / 8u;
    const uint64_t b1_u = b0_u + (static_cast<uint64_t>(r1) + 7u) / 8u;
    const uint64_t b2_u = (r2 > 0) ? (static_cast<uint64_t>(r2) + 7u) / 8u : 0u;
    const uint64_t tot_u = b1_u + b2_u;
    if (tot_u == 0u || tot_u > 0x7fffffffu) {
        return p;
    }
    p.b0 = static_cast<int>(b0_u);
    p.b1 = static_cast<int>(b1_u);
    p.total_blocks = static_cast<int>(tot_u);
    p.total_rows = r0 + r1 + r2;
    p.n_projections = (r2 > 0) ? 3 : 2;
    p.xq8_reads_saved = p.n_projections - 1;
    p.blocks_per_cu = static_cast<double>(p.total_blocks) / static_cast<double>(kGfx1101CUs);
    p.warps_per_cu = static_cast<double>(p.total_blocks * kWarpsPerBlock) / static_cast<double>(kGfx1101CUs);

    int min_b = p.b0;
    const int p1_b = static_cast<int>((static_cast<uint64_t>(r1) + 7u) / 8u);
    if (p1_b < min_b) min_b = p1_b;
    if (r2 > 0) {
        const int p2_b = static_cast<int>(b2_u);
        if (p2_b < min_b) min_b = p2_b;
    }
    p.min_proj_blocks_per_cu = static_cast<double>(min_b) / static_cast<double>(kGfx1101CUs);
    p.valid = true;
    return p;
}

struct KqW2Mapping {
    int  proj_idx  = -1;  // 0, 1, or 2
    int  local_row = -1;  // [0, r_proj) when valid
    bool valid     = false;
};

constexpr KqW2Mapping map_block_warp_to_proj_row(const KqW2Plan& p, int bid, int warp) noexcept {
    KqW2Mapping m{};
    if (!p.valid || bid < 0 || bid >= p.total_blocks || warp < 0 || warp >= kWarpsPerBlock) {
        return m;
    }
    if (bid >= p.b1) {
        m.proj_idx = 2;
        m.local_row = (bid - p.b1) * kRowsPerBlock + warp;
        m.valid = (m.local_row < p.r2);
    } else if (bid >= p.b0) {
        m.proj_idx = 1;
        m.local_row = (bid - p.b0) * kRowsPerBlock + warp;
        m.valid = (m.local_row < p.r1);
    } else {
        m.proj_idx = 0;
        m.local_row = bid * kRowsPerBlock + warp;
        m.valid = (m.local_row < p.r0);
    }
    return m;
}

// ---------------------------------------------------------------------------
// Host bit-exact Q8_1 & K-quant reference helpers (mirrors rdna_kq_row_body)
// ---------------------------------------------------------------------------
struct HostQ81Block {
    uint16_t d_f16;
    uint16_t s_f16;
    int8_t   qs[32];
};
static_assert(sizeof(HostQ81Block) == 36, "Q8_1 block must be 36 bytes");

inline float fp16_to_f32_host(uint16_t h) noexcept {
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
    float f = 0.0f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

inline uint32_t load_u32_le(const uint8_t* p) noexcept {
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline uint64_t load_u64_le(const uint8_t* p) noexcept {
    uint64_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

// Signed 4-byte dot product matching __dp4a / dot4_s8 in rdna_mmvq.cu.
inline int32_t dot4_s8_host(uint32_t a, uint32_t b, int32_t acc) noexcept {
    int32_t sum = acc;
    for (int i = 0; i < 4; ++i) {
        const int8_t ai = static_cast<int8_t>((a >> (8 * i)) & 0xFFu);
        const int8_t bi = static_cast<int8_t>((b >> (8 * i)) & 0xFFu);
        sum += static_cast<int32_t>(ai) * static_cast<int32_t>(bi);
    }
    return sum;
}

// Exact 5-step butterfly warp sum matching wsum32 (__shfl_xor_sync 16,8,4,2,1).
inline float wsum32_host(const float lane_acc[kWaveSize]) noexcept {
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

// Bitwise-identical single-row T=1 Q4_K / Q5_K dot product (matches rdna_kq_row_body<FMT, 1, false, 5, false>).
inline float rdna_kq_row_host_t1(int type, const uint8_t* w, const HostQ81Block* x, int n_in, int row) noexcept {
    const int bb  = kq_block_bytes(type);
    const int nsb = n_in / kSuperblockElems;
    float lane_acc[kWaveSize];
    for (int lane = 0; lane < kWaveSize; ++lane) {
        const int j  = lane >> 2;
        const int l  = lane & 3;
        const int l0 = l * 8;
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
            int sc = 0, m = 0;
            if (j < 4) {
                sc = static_cast<int>(b0 & 63u);
                m  = static_cast<int>(b1 & 63u);
            } else {
                const uint32_t b2 = (load_u32_le(b + 12) >> kq_sc_shift) & 0xffu;
                sc = static_cast<int>((b2 & 0x0Fu) | ((b0 >> 6) << 4));
                m  = static_cast<int>((b2 >> 4) | ((b1 >> 6) << 4));
            }
            const uint32_t dm_raw = load_u32_le(b);
            const float d    = fp16_to_f32_host(static_cast<uint16_t>(dm_raw));
            const float dmin = fp16_to_f32_host(static_cast<uint16_t>(dm_raw >> 16));
            const float f1   = d * static_cast<float>(sc);
            const float f2   = dmin * static_cast<float>(m);

            const uint64_t xq64 = load_u64_le(reinterpret_cast<const uint8_t*>(x_sb->qs) + l0);
            const uint32_t xq0  = static_cast<uint32_t>(xq64);
            const uint32_t xq1  = static_cast<uint32_t>(xq64 >> 32);
            int32_t is1 = dot4_s8_host(v0, xq0, 0);
            is1 = dot4_s8_host(v1, xq1, is1);
            const float d8 = fp16_to_f32_host(x_sb->d_f16);
            int32_t is2 = dot4_s8_host(0x01010101u, xq0, 0);
            is2 = dot4_s8_host(0x01010101u, xq1, is2);
            acc = std::fmaf(d8, f1 * static_cast<float>(is1) - f2 * static_cast<float>(is2), acc);
        }
        lane_acc[lane] = acc;
    }
    return wsum32_host(lane_acc);
}

// Host simulator of the fused T=1 wave2 grid dispatch.
inline bool run_kq_w2_fused_host(
    const KqW2Plan& plan,
    const KqW2Args& args,
    const HostQ81Block* x,
    int n_in) noexcept {
    if (!plan.valid || !x || n_in != plan.n_in) return false;
    if (!args.w0 || !args.y0 || !args.w1 || !args.y1) return false;
    if (plan.r2 > 0 && (!args.w2 || !args.y2)) return false;

    for (int bid = 0; bid < plan.total_blocks; ++bid) {
        const uint8_t* w = nullptr;
        float* y = nullptr;
        int n_out = 0;
        int local_bid = 0;
        if (bid >= plan.b1) {
            w = args.w2; y = args.y2; n_out = plan.r2; local_bid = bid - plan.b1;
        } else if (bid >= plan.b0) {
            w = args.w1; y = args.y1; n_out = plan.r1; local_bid = bid - plan.b0;
        } else {
            w = args.w0; y = args.y0; n_out = plan.r0; local_bid = bid;
        }
        for (int warp = 0; warp < kWarpsPerBlock; ++warp) {
            const int row = local_bid * kRowsPerBlock + warp;
            if (row < n_out) {
                y[row] = rdna_kq_row_host_t1(plan.type, w, x, n_in, row);
            }
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Device kernel wrapper (compiled only on HIP gfx1100..gfx1151 builds)
// ---------------------------------------------------------------------------
#if defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_HIP_GFX906) && defined(STRATA_KQ_W2_HAS_ROW_BODY)
template <int FMT, bool UseDsY = false>
__global__ void __launch_bounds__(kBlockThreads, 2) rdna_kq_w2_fused_t1_kernel(
    KqW2Args args, const Q81* __restrict__ x, int n_in) {
    static_assert(FMT == kTypeQ4K || FMT == kTypeQ5K, "rdna_kq_w2 supports Q4_K (12) and Q5_K (13) only");
    const int bid  = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x & 31u);
    const int warp = static_cast<int>(threadIdx.x >> 5);
    const uint8_t* w;
    float* y;
    int n_out, local_bid;
    if (bid >= args.b1) {
        w = args.w2; y = args.y2; n_out = args.r2; local_bid = bid - args.b1;
    } else if (bid >= args.b0) {
        w = args.w1; y = args.y1; n_out = args.r1; local_bid = bid - args.b0;
    } else {
        w = args.w0; y = args.y0; n_out = args.r0; local_bid = bid;
    }
    rdna_kq_row_body<FMT, 1, kUseNtLoads, kT1Unroll, UseDsY>(
        w, x, y, n_in, n_out, local_bid * kRowsPerBlock + warp, lane, nullptr);
}
#endif

}  // namespace strata::kernels::kq_w2
