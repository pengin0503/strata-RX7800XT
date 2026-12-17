// SPDX-FileCopyrightText: 2026 pengin0503 and Strata RX 7800 XT contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// @strata-tier: S — model-independent gfx1101 GPU-autonomous zero-CPU-sync decode primitives
#pragma once

// ============================================================================
// Strata RX 7800 XT (gfx1101 / RDNA 3, Wave32) — GPU-Autonomous Decode Primitives
// Target: tools/patches/hip_prototypes/rx7800xt_gpu_autonomous_decode.cuh
//
// Eliminates per-token CPU synchronization during K-token decode bursts on a
// single RX 7800 XT (Ubuntu 24.04.5 LTS / ROCm 10.2):
//   1. k_gfx1101_embed_gather_i8_bf16_f32:
//      Wave32 GPU kernel reading *d_token_id directly from device/pinned memory
//      (with bounds and EOS-stopped guard), gathering 1 row of int8_t codes +
//      uint16_t BF16 group-128 scales (VRAM-resident or hipHostRegister zero-copy),
//      and writing float d_embed[embed_dim] bit-exact (0-ULP) to
//      Mix1GpuModel::embed_row_f32.
//   2. k_gfx1101_ring_commit_and_advance:
//      1-thread GPU kernel reading *d_argmax, committing next_tok to a pinned or
//      device ring buffer d_ring[step_idx], updating *d_token_id = next_tok,
//      incrementing *d_pos, and setting *d_stopped = 1 on eos_id / eos_id2 so
//      remaining steps in a K-token autonomous burst become clean no-ops.
//   3. Host-callable C++20 reference mirrors (ref_embed_gather_i8_bf16_f32 and
//      ref_ring_commit_and_advance) for hardware-free 0-ULP and state-machine
//      verification.
//
// Hard Invariants:
//   - Opt-in default OFF: STRATA_RX7800XT_GPU_AUTONOMOUS_DECODE == 0
//   - Wave32 safe (kWaveSize == 32), zero LDS/shared allocations, zero spills
//   - Zero cache-bypass hints, zero DPP bound_ctrl=false, zero hipGraph dependency
//   - Compiles cleanly under host C++20 (-Wall -Wextra -Werror) and HIP/ROCm
// ============================================================================

#ifndef STRATA_RX7800XT_GPU_AUTONOMOUS_DECODE
#define STRATA_RX7800XT_GPU_AUTONOMOUS_DECODE 0
#endif

#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define STRATA_AUTODEC_HD __host__ __device__ __forceinline__
#define STRATA_AUTODEC_DEV __device__ __forceinline__
#else
#define STRATA_AUTODEC_HD inline
#define STRATA_AUTODEC_DEV inline
#endif

namespace strata::hip_proto::gpu_autonomous_decode {

inline constexpr std::uint32_t kTargetGfxIsa = 1101u;
inline constexpr std::int32_t kWaveSize = 32;
inline constexpr std::int32_t kEmbedGroupSize = 128;
inline constexpr std::int32_t kDefaultEmbedThreads = 256;  // 8 Wave32s per WG
inline constexpr std::size_t kSharedAlignBytes = 16u;
inline constexpr bool kPrototypeCompiledIn = (STRATA_RX7800XT_GPU_AUTONOMOUS_DECODE != 0);

static_assert(kWaveSize == 32, "gfx1101 autonomous decode requires Wave32");
static_assert(kEmbedGroupSize == 128, "Mix1 embedding scale group size must be 128");
static_assert((kDefaultEmbedThreads % kWaveSize) == 0, "Block size must be a multiple of Wave32");
static_assert(kSharedAlignBytes == 16u, "Shared alignment invariant must be 16 bytes");

// Bit-exact BF16 (uint16_t) -> IEEE-754 FP32 conversion matching Mix1GpuModel::bf16_to_f32_host.
STRATA_AUTODEC_HD float bf16_to_f32_exact(std::uint16_t u) noexcept {
    const std::uint32_t bits = static_cast<std::uint32_t>(u) << 16;
#if defined(__HIP_DEVICE_COMPILE__)
    return __uint_as_float(bits);
#else
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
#endif
}

// Compute optimal Wave32 grid size for k_gfx1101_embed_gather_i8_bf16_f32.
STRATA_AUTODEC_HD std::int32_t embed_gather_grid_blocks(
    std::int32_t embed_dim,
    std::int32_t threads_per_block = kDefaultEmbedThreads) noexcept {
    if (embed_dim < kEmbedGroupSize || threads_per_block <= 0) {
        return 0;
    }
    const std::int32_t active_dim = (embed_dim / kEmbedGroupSize) * kEmbedGroupSize;
    return (active_dim + threads_per_block - 1) / threads_per_block;
}

// ============================================================================
// Device kernels (HIP / ROCm gfx1101 Wave32)
// ============================================================================
#if defined(__HIPCC__)

// Wave32 GPU kernel: gather and dequantize 1 embedding row directly from *d_token_id.
// Supports both VRAM-resident and zero-copy hipHostRegister pinned embedding tables.
// Bit-exact (0-ULP) to Mix1GpuModel::embed_row_f32.
__global__ void k_gfx1101_embed_gather_i8_bf16_f32(
    const std::int32_t* __restrict__ d_token_id,
    const std::int32_t* __restrict__ d_stopped,
    const std::int8_t* __restrict__ d_embed_codes,
    const std::uint16_t* __restrict__ d_embed_scales,
    float* __restrict__ d_embed,
    std::int32_t vocab_size,
    std::int32_t embed_dim) {
    if (!d_token_id || !d_embed_codes || !d_embed_scales || !d_embed) {
        return;
    }
    if (d_stopped != nullptr && *d_stopped != 0) {
        return;
    }
    if (vocab_size <= 0 || embed_dim < kEmbedGroupSize) {
        return;
    }

    const std::int32_t tok = *d_token_id;
    if (tok < 0 || tok >= vocab_size) {
        return;
    }

    const std::int32_t n_blk = embed_dim / kEmbedGroupSize;
    const std::int32_t active_dim = n_blk * kEmbedGroupSize;
    const std::size_t code_row_off = static_cast<std::size_t>(tok) * static_cast<std::size_t>(embed_dim);
    const std::size_t scale_row_off = static_cast<std::size_t>(tok) * static_cast<std::size_t>(n_blk);

    const std::int8_t* __restrict__ row_c = d_embed_codes + code_row_off;
    const std::uint16_t* __restrict__ row_s = d_embed_scales + scale_row_off;

    const std::int32_t tid = static_cast<std::int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    const std::int32_t stride = static_cast<std::int32_t>(gridDim.x * blockDim.x);

    // Every 32-lane Wave32 accesses a contiguous 32-element slice within a single 128-element
    // group (128 == 4 * 32), so row_s[b] is uniform across the wave and row_c[idx] is coalesced.
    for (std::int32_t idx = tid; idx < active_dim; idx += stride) {
        const std::int32_t b = idx >> 7;  // idx / 128
        const float sc = bf16_to_f32_exact(row_s[b]);
        d_embed[idx] = static_cast<float>(row_c[idx]) * sc;
    }
}

// 1-thread GPU kernel: commit *d_argmax into ring buffer d_ring[step_idx], advance *d_token_id
// and *d_pos, and latch *d_stopped = 1 on EOS so remaining burst steps become no-ops.
__global__ void k_gfx1101_ring_commit_and_advance(
    const std::int32_t* __restrict__ d_argmax,
    std::int32_t* __restrict__ d_ring,
    std::int32_t* __restrict__ d_token_id,
    std::int32_t* __restrict__ d_pos,
    std::int32_t* __restrict__ d_stopped,
    std::int32_t step_idx,
    std::int32_t ring_capacity,
    std::int32_t eos_id,
    std::int32_t eos_id2,
    std::int32_t* __restrict__ d_committed_count = nullptr) {
    if (blockIdx.x != 0u || threadIdx.x != 0u) {
        return;
    }
    if (!d_argmax || !d_token_id || !d_pos || !d_stopped) {
        return;
    }
    if (*d_stopped != 0) {
        return;
    }

    const std::int32_t next_tok = *d_argmax;
    if (d_ring != nullptr && step_idx >= 0 && ring_capacity > 0) {
        d_ring[step_idx % ring_capacity] = next_tok;
    }
    *d_token_id = next_tok;
    *d_pos = *d_pos + 1;
    if (d_committed_count != nullptr) {
        *d_committed_count = *d_committed_count + 1;
    }

    const bool hit_eos = (eos_id >= 0 && next_tok == eos_id) ||
                         (eos_id2 >= 0 && next_tok == eos_id2);
    if (hit_eos) {
        *d_stopped = 1;
    }
}

inline hipError_t launch_gfx1101_embed_gather_i8_bf16_f32(
    const std::int32_t* d_token_id,
    const std::int32_t* d_stopped,
    const std::int8_t* d_embed_codes,
    const std::uint16_t* d_embed_scales,
    float* d_embed,
    std::int32_t vocab_size,
    std::int32_t embed_dim,
    hipStream_t stream = nullptr) {
    const std::int32_t blocks = embed_gather_grid_blocks(embed_dim, kDefaultEmbedThreads);
    if (blocks <= 0) {
        return hipErrorInvalidValue;
    }
    hipLaunchKernelGGL(
        k_gfx1101_embed_gather_i8_bf16_f32,
        dim3(static_cast<unsigned int>(blocks)),
        dim3(static_cast<unsigned int>(kDefaultEmbedThreads)),
        0u,
        stream,
        d_token_id,
        d_stopped,
        d_embed_codes,
        d_embed_scales,
        d_embed,
        vocab_size,
        embed_dim);
    return hipGetLastError();
}

inline hipError_t launch_gfx1101_ring_commit_and_advance(
    const std::int32_t* d_argmax,
    std::int32_t* d_ring,
    std::int32_t* d_token_id,
    std::int32_t* d_pos,
    std::int32_t* d_stopped,
    std::int32_t step_idx,
    std::int32_t ring_capacity,
    std::int32_t eos_id,
    std::int32_t eos_id2,
    std::int32_t* d_committed_count = nullptr,
    hipStream_t stream = nullptr) {
    hipLaunchKernelGGL(
        k_gfx1101_ring_commit_and_advance,
        dim3(1u),
        dim3(1u),
        0u,
        stream,
        d_argmax,
        d_ring,
        d_token_id,
        d_pos,
        d_stopped,
        step_idx,
        ring_capacity,
        eos_id,
        eos_id2,
        d_committed_count);
    return hipGetLastError();
}

#endif  // defined(__HIPCC__)

// ============================================================================
// Host-callable C++20 reference mirrors (exact 1:1 semantics with GPU kernels)
// ============================================================================

// Host reference mirror of k_gfx1101_embed_gather_i8_bf16_f32.
// Returns true if the embedding row was gathered, false if skipped (EOS/bounds/invalid).
inline bool ref_embed_gather_i8_bf16_f32(
    const std::int32_t* d_token_id,
    const std::int32_t* d_stopped,
    const std::int8_t* d_embed_codes,
    const std::uint16_t* d_embed_scales,
    float* d_embed,
    std::int32_t vocab_size,
    std::int32_t embed_dim) noexcept {
    if (!d_token_id || !d_embed_codes || !d_embed_scales || !d_embed) {
        return false;
    }
    if (d_stopped != nullptr && *d_stopped != 0) {
        return false;
    }
    if (vocab_size <= 0 || embed_dim < kEmbedGroupSize) {
        return false;
    }

    const std::int32_t tok = *d_token_id;
    if (tok < 0 || tok >= vocab_size) {
        return false;
    }

    const std::int32_t n_blk = embed_dim / kEmbedGroupSize;
    const std::int32_t active_dim = n_blk * kEmbedGroupSize;
    const std::size_t code_row_off = static_cast<std::size_t>(tok) * static_cast<std::size_t>(embed_dim);
    const std::size_t scale_row_off = static_cast<std::size_t>(tok) * static_cast<std::size_t>(n_blk);

    const std::int8_t* row_c = d_embed_codes + code_row_off;
    const std::uint16_t* row_s = d_embed_scales + scale_row_off;

    // Simulate Wave32 grid-stride indexing identically to the device kernel.
    const std::int32_t blocks = embed_gather_grid_blocks(embed_dim, kDefaultEmbedThreads);
    const std::int32_t stride = blocks * kDefaultEmbedThreads;
    for (std::int32_t tid = 0; tid < stride; ++tid) {
        for (std::int32_t idx = tid; idx < active_dim; idx += stride) {
            const std::int32_t b = idx >> 7;
            const float sc = bf16_to_f32_exact(row_s[b]);
            d_embed[idx] = static_cast<float>(row_c[idx]) * sc;
        }
    }
    return true;
}

// Host reference mirror of k_gfx1101_ring_commit_and_advance.
// Returns true if a token was committed and state advanced, false if skipped (already stopped/invalid).
inline bool ref_ring_commit_and_advance(
    const std::int32_t* d_argmax,
    std::int32_t* d_ring,
    std::int32_t* d_token_id,
    std::int32_t* d_pos,
    std::int32_t* d_stopped,
    std::int32_t step_idx,
    std::int32_t ring_capacity,
    std::int32_t eos_id,
    std::int32_t eos_id2,
    std::int32_t* d_committed_count = nullptr) noexcept {
    if (!d_argmax || !d_token_id || !d_pos || !d_stopped) {
        return false;
    }
    if (*d_stopped != 0) {
        return false;
    }

    const std::int32_t next_tok = *d_argmax;
    if (d_ring != nullptr && step_idx >= 0 && ring_capacity > 0) {
        d_ring[step_idx % ring_capacity] = next_tok;
    }
    *d_token_id = next_tok;
    *d_pos = *d_pos + 1;
    if (d_committed_count != nullptr) {
        *d_committed_count = *d_committed_count + 1;
    }

    const bool hit_eos = (eos_id >= 0 && next_tok == eos_id) ||
                         (eos_id2 >= 0 && next_tok == eos_id2);
    if (hit_eos) {
        *d_stopped = 1;
    }
    return true;
}

}  // namespace strata::hip_proto::gpu_autonomous_decode
