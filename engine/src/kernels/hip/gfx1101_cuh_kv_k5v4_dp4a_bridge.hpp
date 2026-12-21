// SPDX-FileCopyrightText: 2026 strata-RX7800XT contributors
// SPDX-License-Identifier: LGPL-3.0-or-later AND MIT AND Apache-2.0
//
// Track 4 wired bridge header for unwired gfx1101 .cuh kernels (Part B) +
// q4_dp4a_compat.cuh:
//   - engine/src/kernels/hip/gfx1101_fused_qknorm_rope_kvquant.cuh
//   - engine/src/kernels/hip/gfx1101_kv_k5v4_flash_decode.cuh
//   - engine/src/q4lite/q4_dp4a_compat.cuh
//
// Locked invariants (RX 7800 XT / gfx1101, Wave32):
//   - SCR = 0 B (zero persistent scratch)
//   - STRATA_KV_FP8 = 0
//   - STRATA_HC_Q8 = 0
//   - Wave32 (32 lanes/wave)
//   - NEVER emit forbidden signed dot4 instruction; use v_dot4_i32_iu8 on RDNA3.
//
// Compiles cleanly under both HIPCC (gfx1101 device/host) and host C++20.
#pragma once

#include <cstddef>
#include <cstdint>

#ifndef STRATA_KV_FP8
#define STRATA_KV_FP8 0
#endif
#ifndef STRATA_HC_Q8
#define STRATA_HC_Q8 0
#endif

static_assert(STRATA_KV_FP8 == 0,
              "gfx1101_cuh_kv_k5v4_dp4a_bridge requires STRATA_KV_FP8 == 0");
static_assert(STRATA_HC_Q8 == 0,
              "gfx1101_cuh_kv_k5v4_dp4a_bridge requires STRATA_HC_Q8 == 0");

#if defined(__HIPCC__)
// -----------------------------------------------------------------------------
// HIPCC compilation path (gfx1101 device + HIP host compilation)
// -----------------------------------------------------------------------------
#include "gfx1101_fused_qknorm_rope_kvquant.cuh"
#include "gfx1101_kv_k5v4_flash_decode.cuh"
#include "../../q4lite/q4_dp4a_compat.cuh"
#define STRATA_BRIDGE_B_HD __host__ __device__ __forceinline__
#define STRATA_BRIDGE_B_HIPCC 1
#else
// -----------------------------------------------------------------------------
// Host C++20 compilation path (non-HIPCC)
// All three .cuh headers guard device-only qualifiers/intrinsics safely and
// expose their real host-callable config, constants, and reference contracts.
// -----------------------------------------------------------------------------
#include "gfx1101_fused_qknorm_rope_kvquant.cuh"
#include "gfx1101_kv_k5v4_flash_decode.cuh"
#include "../../q4lite/q4_dp4a_compat.cuh"
#define STRATA_BRIDGE_B_HD inline
#define STRATA_BRIDGE_B_HIPCC 0
#endif

namespace strata::kernels::gfx1101_bridge_b {

namespace fused_t7 = ::strata::kernels::hip_fused_t7;
namespace flash_k5v4 = ::strata::kernels::hip_k5v4::flash_decode;

// -----------------------------------------------------------------------------
// Locked RX 7800 XT (gfx1101 / Wave32) Bridge Contract Constants
// -----------------------------------------------------------------------------
inline constexpr bool kIsHipccBuild = (STRATA_BRIDGE_B_HIPCC != 0);
inline constexpr int kWaveSize = 32;
inline constexpr std::size_t kScratchBytes = 0u;
inline constexpr int kKvFp8Enabled = STRATA_KV_FP8;
inline constexpr int kHcQ8Enabled = STRATA_HC_Q8;
inline constexpr bool kUseIu8Dot4Only = true;

// Fused QK-Norm + RoPE + Hadamard-128 + KVQuant contract checks
static_assert(fused_t7::kWaveSize == kWaveSize, "fused_t7 must be Wave32");
static_assert(fused_t7::kScratchBytes == 0, "fused_t7 SCR must be 0 B");
static_assert(fused_t7::kKernelLdsBytes <= fused_t7::kMaxLdsBytes,
              "fused_t7 LDS must be <= 4 KiB");
static_assert(fused_t7::kK5v4KRowBytes == 88, "fused_t7 k5v4 K row must be 88 B");
static_assert(fused_t7::kK5v4VRowBytes == 72, "fused_t7 k5v4 V row must be 72 B");
static_assert(fused_t7::kSinkTokens == 16, "fused_t7 Sink window must be 16");

// k5v4 Flash-Decode GQA-16 contract checks
static_assert(flash_k5v4::kWaveSize == kWaveSize, "flash_k5v4 must be Wave32");
static_assert(flash_k5v4::kDefaultGqaRatio == 16, "flash_k5v4 default GQA must be 16");
static_assert(flash_k5v4::kDefaultSinkTokens == 16, "flash_k5v4 Sink window must be 16");
static_assert(flash_k5v4::flash_decode_persistent_scratch_bytes() == kScratchBytes,
              "flash_k5v4 persistent scratch must be 0 B");
static_assert(flash_k5v4::FlashDecodeLdsBudget<64, 4>::kBytes <= flash_k5v4::kMaxLdsBytes,
              "flash_k5v4 HD=64 LDS exceeds 8 KiB");
static_assert(flash_k5v4::FlashDecodeLdsBudget<128, 4>::kBytes <= flash_k5v4::kMaxLdsBytes,
              "flash_k5v4 HD=128 LDS exceeds 8 KiB");
static_assert(flash_k5v4::FlashDecodeLdsBudget<256, 4>::kBytes <= flash_k5v4::kMaxLdsBytes,
              "flash_k5v4 HD=256 LDS exceeds 8 KiB");

// -----------------------------------------------------------------------------
// Portable q4_dp4a_compat contract (mirrors engine/src/q4lite/q4_dp4a_compat.cuh)
// -----------------------------------------------------------------------------
// Pure integer 4-way signed int8 dot-product accumulate for host C++20 verification
// and Pascal (< sm_61) fallback parity. On gfx1101, always lower via v_dot4_i32_iu8.
STRATA_BRIDGE_B_HD constexpr int32_t dp4a_i8_compat(int32_t a,
                                                    int32_t b,
                                                    int32_t c) noexcept {
    int32_t r = c;
    r += static_cast<int32_t>(static_cast<int8_t>(a & 0xFF)) *
         static_cast<int32_t>(static_cast<int8_t>(b & 0xFF));
    r += static_cast<int32_t>(static_cast<int8_t>((a >> 8) & 0xFF)) *
         static_cast<int32_t>(static_cast<int8_t>((b >> 8) & 0xFF));
    r += static_cast<int32_t>(static_cast<int8_t>((a >> 16) & 0xFF)) *
         static_cast<int32_t>(static_cast<int8_t>((b >> 16) & 0xFF));
    r += static_cast<int32_t>(static_cast<int8_t>((a >> 24) & 0xFF)) *
         static_cast<int32_t>(static_cast<int8_t>((b >> 24) & 0xFF));
    return r;
}

// Helper for gfx1101-safe unsigned/signed 4-way dot product semantics (v_dot4_i32_iu8).
STRATA_BRIDGE_B_HD constexpr int32_t dot4_i32_iu8_ref(uint32_t a_i8,
                                                      uint32_t b_u8,
                                                      int32_t c) noexcept {
    int32_t r = c;
    r += static_cast<int32_t>(static_cast<int8_t>(a_i8 & 0xFFu)) *
         static_cast<int32_t>(b_u8 & 0xFFu);
    r += static_cast<int32_t>(static_cast<int8_t>((a_i8 >> 8) & 0xFFu)) *
         static_cast<int32_t>((b_u8 >> 8) & 0xFFu);
    r += static_cast<int32_t>(static_cast<int8_t>((a_i8 >> 16) & 0xFFu)) *
         static_cast<int32_t>((b_u8 >> 16) & 0xFFu);
    r += static_cast<int32_t>(static_cast<int8_t>((a_i8 >> 24) & 0xFFu)) *
         static_cast<int32_t>((b_u8 >> 24) & 0xFFu);
    return r;
}

// -----------------------------------------------------------------------------
// Unified Bridge Metadata Summary
// -----------------------------------------------------------------------------
struct BridgeBContract {
    int wave_size = kWaveSize;
    std::size_t scratch_bytes = kScratchBytes;
    std::size_t fused_t7_lds_bytes = static_cast<std::size_t>(fused_t7::kKernelLdsBytes);
    std::size_t flash_k5v4_hd256_w4_lds_bytes = flash_k5v4::FlashDecodeLdsBudget<256, 4>::kBytes;
    int sink_tokens = fused_t7::kSinkTokens;
    int kv_fp8 = kKvFp8Enabled;
    int hc_q8 = kHcQ8Enabled;
    bool use_iu8_dot4_only = kUseIu8Dot4Only;
};

STRATA_BRIDGE_B_HD constexpr BridgeBContract get_contract() noexcept {
    return BridgeBContract{};
}

}  // namespace strata::kernels::gfx1101_bridge_b
