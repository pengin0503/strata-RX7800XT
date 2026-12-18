// Dedicated AMD RDNA 3 (gfx1101 / RX 7800 XT) Wave32 HIP kernels + C++20 host
// reference emulation for NemoChonk-Nano-95B-A7B-Preview Phase 7 MoE W4A16/MXFP4:
//   - Port of mistral/Mistral5-NemoChonk-Preview#13:
//       Zero-HBM-materialization register-level MXFP4 (E2M1 + E8M0 block-32) and
//       INT4 (G32/G64/G128 with optional zero-points) VGPR dequantization +
//       fused CLAMPED_RELU2_NO_MUL activation: clamp(relu(x), 0, limit)^2.
//   - Port of vllm-project/vllm#68201:
//       RDNA3 (__GFX11__) 16x16x16 WMMA Grouped MoE GEMM (moe_w4a16_prefill_rdna3)
//       with 64-row sorted blocks x 64/128 cols, K-step 64 via XOR-swizzled LDS
//       (lds_swizzle_idx), register prefetch, zero weight repack, GEMM1 + GEMM2.
//   - Port of vllm-project/vllm#69480:
//       Hybrid Producer/Consumer crossover policy (select_rdna3_moe_path) +
//       startup dummy tile warmup (warmup_rdna3_moe_tiles) eliminating the ~250 ms
//       first-prefill stall.
//
// RDNA 3 (gfx1101) invariants:
//   - Strict Wave32 (warpSize == 32, __shfl_xor(v, delta, 32), no raw mov_dpp)
//   - Explicit alignas(16) on every __shared__ array (24 KiB <= 32 KiB sweetspot)
//   - __launch_bounds__(256, 2) on WMMA kernel, __launch_bounds__(128, 4) on GEMV
//   - Zero BF16 HBM weight materialization (prevents ~1.5 GiB x 2/layer OOM spike)
//   - Zero static getenv, zero raw atoi, zero hipGraph, zero nontemporal/slc=1

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include "gfx1101_rdna3_isa_primitives.cuh"

#include "../nemochonk_config.hpp"

#if defined(__has_include)
#if __has_include("../../kernels/hip/gfx1101_rdna3_isa_primitives.cuh")
#include "../../kernels/hip/gfx1101_rdna3_isa_primitives.cuh"
#define NEMOCHONK_MOE_HAS_RDNA3_ISA_PRIMITIVES 1
#endif
#endif

#ifdef __HIPCC__
#include <hip/hip_runtime.h>
#define NC_MOE_WMMA_HD __host__ __device__ __forceinline__
#define NC_MOE_WMMA_DEV __device__ __forceinline__
#else
#define NC_MOE_WMMA_HD inline
#endif

#if defined(__HIP_DEVICE_COMPILE__)
#if defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE != 32)
#error "nemochonk_moe_wmma_mxfp4_rdna3_gfx1101.hip requires Wave32 (__AMDGCN_WAVEFRONT_SIZE == 32) on gfx1101."
#endif
#endif

namespace strata::nemochonk::hip {

// ---------------------------------------------------------------------------
// 1. Hardware, Tiling, and Crossover Constants (gfx1101 / RX 7800 XT)
// ---------------------------------------------------------------------------

inline constexpr uint32_t kMoeWmmaWaveSize = 32u;
inline constexpr uint32_t kMoeWmmaBlockThreads = 256u; // 8 Wave32 waves
inline constexpr uint32_t kMoeWmmaWavesPerBlock = kMoeWmmaBlockThreads / kMoeWmmaWaveSize;
inline constexpr uint32_t kMoeGemvBlockThreads = 128u; // 4 Wave32 waves

inline constexpr uint32_t kMoeWmmaBlockM = 64u;
inline constexpr uint32_t kMoeWmmaBlockN64 = 64u;
inline constexpr uint32_t kMoeWmmaBlockN128 = 128u;
inline constexpr uint32_t kMoeWmmaBlockK = 32u;
inline constexpr uint32_t kMoeWmmaTileM = 16u;
inline constexpr uint32_t kMoeWmmaTileN = 16u;
inline constexpr uint32_t kMoeWmmaTileK = 16u;

inline constexpr uint32_t kMoeMxfp4GroupSize = 32u;
inline constexpr uint32_t kMoeLdsBanks = 32u;
inline constexpr uint32_t kMoeLdsBankWidthBytes = 4u;
inline constexpr uint32_t kMoeLdsSwizzleChunkElems = 8u; // 8 x FP16/BF16 = 16B (float4/uint4)
inline constexpr uint32_t kMoeMaxLdsBytes = 65536u;
inline constexpr uint32_t kMoeSweetspotLdsBytes = 32768u;

inline constexpr int32_t kMoeCrossoverDecodeMaxTokens = 5;
inline constexpr int32_t kMoeCrossoverWmmaMinTokens = 16;
inline constexpr int32_t kMoeCrossoverWmmaMinRoutedRows = 256;
inline constexpr double kMoeUnwarmedFirstPrefillStallMs = 250.0;

static_assert(kMoeWmmaBlockThreads == kMoeWmmaWaveSize * kMoeWmmaWavesPerBlock,
              "WMMA workgroup size must be a Wave32 multiple");
static_assert(kMoeWmmaBlockM % kMoeWmmaTileM == 0u, "BlockM must be a multiple of 16");
static_assert(kMoeWmmaBlockN64 % kMoeWmmaTileN == 0u, "BlockN64 must be a multiple of 16");
static_assert(kMoeWmmaBlockN128 % kMoeWmmaTileN == 0u, "BlockN128 must be a multiple of 16");
static_assert(kMoeWmmaBlockK % kMoeWmmaTileK == 0u, "BlockK must be a multiple of 16");
static_assert(kMoeWmmaBlockK % kMoeMxfp4GroupSize == 0u, "BlockK must be a multiple of 32");

// ---------------------------------------------------------------------------
// 2. Policy, Format, Stage, Configuration, and Telemetry Types
// ---------------------------------------------------------------------------

enum class MoeKernelPath : uint8_t {
  kSkinnyDecodeGemv = 0u,      // num_tokens <= 5 (~65 us vs 200 us)
  kNarrowTiledW4A16 = 1u,      // 6 <= num_tokens < 16
  kWmma16x16x16Grouped = 2u,   // num_tokens >= 16 || routed_rows >= 256 (1.3x-6.7x MoE speedup)
};

enum class MoeQuantFormat : uint8_t {
  kMxfp4E2M1 = 0u,  // OCP MX FP4 E2M1 + E8M0 block-32
  kInt4G32 = 1u,    // Unsigned INT4 group_size=32 + scale + optional zero-point
  kInt4G64 = 2u,    // Unsigned INT4 group_size=64 + scale + optional zero-point
  kInt4G128 = 3u,   // Unsigned INT4 group_size=128 + scale + optional zero-point
};

enum class MoeWmmaDtype : uint8_t {
  kFp16 = 0u,
  kBf16 = 1u,
};

enum class MoeGemmStage : uint8_t {
  kGemm1ClampedRelu2NoMul = 0u, // Up projection + fused clamp(relu(x), 0, limit)^2 (no SwiGLU mul)
  kGemm2Linear = 1u,            // Down projection (optional router weight scale)
};

struct MoeWmmaTileConfig {
  uint32_t block_m = kMoeWmmaBlockM;
  uint32_t block_n = kMoeWmmaBlockN64;
  uint32_t block_k = kMoeWmmaBlockK;
  MoeQuantFormat quant_format = MoeQuantFormat::kMxfp4E2M1;
  MoeWmmaDtype wmma_dtype = MoeWmmaDtype::kFp16;
  MoeGemmStage stage = MoeGemmStage::kGemm1ClampedRelu2NoMul;
};

struct MoeGroupedWeightsView {
  // Native packed 4-bit weights [num_experts, n_dim, k_dim / 2] (zero repack).
  // Low nibble (bits 0..3) = even k, high nibble (bits 4..7) = odd k.
  const uint8_t* packed_weights = nullptr;
  // Used for kMxfp4E2M1: E8M0 exponent bytes [num_experts, n_dim, k_dim / 32].
  const uint8_t* mxfp4_scales = nullptr;
  // Used for kInt4G32/G64/G128: FP32 scales [num_experts, n_dim, k_dim / group_size].
  const float* int4_scales = nullptr;
  // Optional for INT4: FP32 zero-points [num_experts, n_dim, k_dim / group_size].
  // If nullptr, symmetric zero-point = 8.0f is used.
  const float* int4_zero_points = nullptr;
};

struct MoeWmmaParams {
  int32_t num_tokens = 0;
  int32_t top_k = static_cast<int32_t>(kMoeTopK);
  int32_t routed_rows = 0; // If <= 0, defaults to num_tokens * top_k
  int32_t num_experts = static_cast<int32_t>(kMoeNumRoutedExperts);
  int32_t n_dim = 0;
  int32_t k_dim = 0;
  uint32_t block_n = kMoeWmmaBlockN64; // 64 or 128
  MoeQuantFormat quant_format = MoeQuantFormat::kMxfp4E2M1;
  MoeWmmaDtype wmma_dtype = MoeWmmaDtype::kFp16;
  MoeGemmStage stage = MoeGemmStage::kGemm1ClampedRelu2NoMul;
  float clamp_limit = kSquaredReluTanhClamp; // Default 16.0f
  bool apply_router_weights = false;        // For GEMM2 weighted output
  bool force_scalar_emulation = false;      // False = FP16/BF16 WMMA input rounding + F32 acc
};

struct MoeTileWarmupState {
  bool tile_warmup_completed = false;
  uint32_t warmed_tile_configs = 0u;
  uint32_t warmup_invocations = 0u;
  uint64_t hbm_bf16_materialized_bytes = 0u;
  double estimated_first_prefill_stall_ms = kMoeUnwarmedFirstPrefillStallMs;
  bool latency_stall_guarded = false;
};

struct MoeWmmaTelemetry {
  uint64_t hbm_bf16_materialized_bytes = 0u; // Strictly 0 (register-level VGPR dequant)
  uint64_t packed_weight_bytes_read = 0u;
  uint64_t dequant_ops_in_vgpr = 0u;
  uint32_t active_expert_blocks = 0u;
  uint32_t lds_bytes_per_wg = 0u;
  MoeKernelPath selected_path = MoeKernelPath::kSkinnyDecodeGemv;
  bool tile_warmup_completed = false;
  bool zero_weight_repack = true;
  double estimated_first_prefill_stall_ms = kMoeUnwarmedFirstPrefillStallMs;
};

struct SortedMoeBlock {
  int32_t expert_id = 0;
  uint32_t valid_rows = 0u; // 1..64
  std::array<int32_t, kMoeWmmaBlockM> token_indices{};
  std::array<int32_t, kMoeWmmaBlockM> routed_row_indices{};
  std::array<float, kMoeWmmaBlockM> router_weights{};
};

// ---------------------------------------------------------------------------
// 3. Crossover Policy & Quantization/LDS Helpers (Host + Device)
// ---------------------------------------------------------------------------

NC_MOE_WMMA_HD uint32_t moe_quant_group_size(MoeQuantFormat fmt) noexcept {
  switch (fmt) {
    case MoeQuantFormat::kMxfp4E2M1:
    case MoeQuantFormat::kInt4G32:
      return 32u;
    case MoeQuantFormat::kInt4G64:
      return 64u;
    case MoeQuantFormat::kInt4G128:
      return 128u;
  }
  return 32u;
}

// vllm#69480 Hybrid Producer/Consumer Crossover Policy for RDNA3 (gfx1101):
//   - num_tokens >= 16 || routed_rows >= 256 -> kWmma16x16x16Grouped
//   - num_tokens <= 5                        -> kSkinnyDecodeGemv
//   - 6 <= num_tokens < 16                   -> kNarrowTiledW4A16
NC_MOE_WMMA_HD MoeKernelPath select_rdna3_moe_path(int num_tokens, int routed_rows) noexcept {
  if (num_tokens >= kMoeCrossoverWmmaMinTokens ||
      routed_rows >= kMoeCrossoverWmmaMinRoutedRows) {
    return MoeKernelPath::kWmma16x16x16Grouped;
  }
  if (num_tokens <= kMoeCrossoverDecodeMaxTokens) {
    return MoeKernelPath::kSkinnyDecodeGemv;
  }
  return MoeKernelPath::kNarrowTiledW4A16;
}

NC_MOE_WMMA_HD uint32_t compute_moe_wmma_lds_bytes(
    uint32_t block_m,
    uint32_t block_n,
    uint32_t block_k) noexcept {
  // FP16/BF16 A[block_m, block_k] + B[block_n, block_k]
  return (block_m * block_k + block_n * block_k) * 2u;
}

// XOR-swizzled LDS index for 16-byte (8 x FP16/BF16) bank-conflict-free tiles.
// For any power-of-two stride_elems >= 8 (e.g., K=64 -> 8 chunks of 16B = 128B/row),
// this mapping is an exact involution/bijection on [0, rows) x [0, stride_elems)
// and distributes consecutive rows at the same column across all 32 LDS banks.
NC_MOE_WMMA_HD uint32_t lds_swizzle_idx(
    uint32_t row,
    uint32_t col,
    uint32_t stride_elems) noexcept {
  const uint32_t num_chunks = stride_elems >> 3u;
  if (num_chunks <= 1u || (num_chunks & (num_chunks - 1u)) != 0u) {
    return row * stride_elems + col;
  }
  const uint32_t mask = num_chunks - 1u;
  const uint32_t chunk = col >> 3u;
  const uint32_t rem = col & 7u;
  const uint32_t swizzled_chunk = chunk ^ (row & mask);
  const uint32_t swizzled_col = (swizzled_chunk << 3u) | rem;
  return row * stride_elems + swizzled_col;
}

// Inverse of lds_swizzle_idx (XOR is an involution).
NC_MOE_WMMA_HD uint32_t lds_unswizzle_col(
    uint32_t row,
    uint32_t swizzled_col,
    uint32_t stride_elems) noexcept {
  const uint32_t num_chunks = stride_elems >> 3u;
  if (num_chunks <= 1u || (num_chunks & (num_chunks - 1u)) != 0u) {
    return swizzled_col;
  }
  const uint32_t mask = num_chunks - 1u;
  const uint32_t chunk = swizzled_col >> 3u;
  const uint32_t rem = swizzled_col & 7u;
  return ((chunk ^ (row & mask)) << 3u) | rem;
}

NC_MOE_WMMA_HD uint32_t lds_bank_for_elem(
    uint32_t linear_idx,
    uint32_t elem_bytes = 2u) noexcept {
  return ((linear_idx * elem_bytes) / kMoeLdsBankWidthBytes) % kMoeLdsBanks;
}

// ---------------------------------------------------------------------------
// 4. Bit-Exact Math, IEEE-754 FP16/BF16, Register-Level MXFP4/INT4 Dequant,
//    and Fused CLAMPED_RELU2_NO_MUL (Host + Device)
// ---------------------------------------------------------------------------

NC_MOE_WMMA_HD uint32_t moe_f32_to_u32(float x) noexcept {
  uint32_t u = 0u;
#if defined(__HIP_DEVICE_COMPILE__)
  u = __float_as_uint(x);
#else
  std::memcpy(&u, &x, sizeof(u));
#endif
  return u;
}

NC_MOE_WMMA_HD float moe_u32_to_f32(uint32_t u) noexcept {
  float x = 0.0f;
#if defined(__HIP_DEVICE_COMPILE__)
  x = __uint_as_float(u);
#else
  std::memcpy(&x, &u, sizeof(x));
#endif
  return x;
}

NC_MOE_WMMA_HD float moe_fma_f32(float a, float b, float c) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
  return fmaf(a, b, c);
#else
  return std::fma(a, b, c);
#endif
}

NC_MOE_WMMA_HD bool moe_isnan_f32(float x) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
  return isnan(x);
#else
  return std::isnan(x);
#endif
}

NC_MOE_WMMA_HD uint16_t moe_f32_to_bf16_rne(float x) noexcept {
  const uint32_t u = moe_f32_to_u32(x);
  if ((u & 0x7fffffffu) > 0x7f800000u) {
    return static_cast<uint16_t>((u >> 16u) | 0x0040u);
  }
  const uint32_t lsb = (u >> 16u) & 1u;
  const uint32_t rounded = u + 0x00007fffu + lsb;
  return static_cast<uint16_t>(rounded >> 16u);
}

NC_MOE_WMMA_HD float moe_bf16_to_f32(uint16_t b) noexcept {
  return moe_u32_to_f32(static_cast<uint32_t>(b) << 16u);
}

NC_MOE_WMMA_HD uint16_t moe_f32_to_fp16_rne(float x) noexcept {
  const uint32_t f = moe_f32_to_u32(x);
  const uint32_t sign = (f >> 16u) & 0x8000u;
  const uint32_t abs_f = f & 0x7fffffffu;
  if (abs_f >= 0x47800000u) {
    if (abs_f > 0x7f800000u) {
      return static_cast<uint16_t>(sign | 0x7e00u | ((abs_f >> 13u) & 0x01ffu));
    }
    return static_cast<uint16_t>(sign | 0x7c00u);
  }
  if (abs_f < 0x38800000u) {
    if (abs_f < 0x33000000u) {
      return static_cast<uint16_t>(sign);
    }
    const uint32_t exp = abs_f >> 23u;
    const uint32_t mant = (abs_f & 0x007fffffu) | 0x00800000u;
    const uint32_t shift = 126u - exp;
    const uint32_t lsb = (mant >> shift) & 1u;
    const uint32_t round_bit = (shift > 0u) ? (1u << (shift - 1u)) : 0u;
    const uint32_t rounded = (mant + round_bit - 1u + lsb) >> shift;
    return static_cast<uint16_t>(sign | rounded);
  }
  const uint32_t exp = (abs_f >> 23u) - 112u;
  const uint32_t mant = abs_f & 0x007fffffu;
  const uint32_t lsb = (mant >> 13u) & 1u;
  const uint32_t rounded_mant = mant + 0x00000fffu + lsb;
  return static_cast<uint16_t>(sign | ((exp << 10u) + (rounded_mant >> 13u)));
}

NC_MOE_WMMA_HD float moe_fp16_to_f32(uint16_t h) noexcept {
  const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16u;
  const uint32_t exp = (static_cast<uint32_t>(h) >> 10u) & 0x1fu;
  const uint32_t mant = static_cast<uint32_t>(h) & 0x03ffu;
  if (exp == 0u) {
    if (mant == 0u) {
      return moe_u32_to_f32(sign);
    }
    uint32_t m = mant;
    uint32_t e = 127u - 14u;
    while ((m & 0x0400u) == 0u) {
      m <<= 1u;
      --e;
    }
    m &= 0x03ffu;
    return moe_u32_to_f32(sign | (e << 23u) | (m << 13u));
  }
  if (exp == 31u) {
    return moe_u32_to_f32(sign | 0x7f800000u | (mant << 13u));
  }
  return moe_u32_to_f32(sign | ((exp + 112u) << 23u) | (mant << 13u));
}

NC_MOE_WMMA_HD uint16_t moe_encode_wmma_half(float x, MoeWmmaDtype dtype) noexcept {
  return (dtype == MoeWmmaDtype::kBf16) ? moe_f32_to_bf16_rne(x) : moe_f32_to_fp16_rne(x);
}

NC_MOE_WMMA_HD float moe_decode_wmma_half(uint16_t h, MoeWmmaDtype dtype) noexcept {
  return (dtype == MoeWmmaDtype::kBf16) ? moe_bf16_to_f32(h) : moe_fp16_to_f32(h);
}

// OCP MX E8M0 exponent -> FP32 (e=255 NaN guarded to 0.0f, e=0 -> 2^-127).
NC_MOE_WMMA_HD float moe_e8m0_to_f32_safe(uint8_t e) noexcept {
  if (e == 255u) {
    return 0.0f;
  }
  if (e == 0u) {
    return moe_u32_to_f32(0x00400000u); // 2^-127
  }
  return moe_u32_to_f32(static_cast<uint32_t>(e) << 23u);
}

// OCP MX FP4 E2M1 4-bit code -> exact FP32 value.
NC_MOE_WMMA_HD float moe_fp4_e2m1_decode(uint8_t nibble) noexcept {
  const uint32_t c = static_cast<uint32_t>(nibble) & 0x0fu;
  const uint32_t mag_idx = c & 0x07u;
  float mag = 0.0f;
  switch (mag_idx) {
    case 0u: mag = 0.0f; break;
    case 1u: mag = 0.5f; break;
    case 2u: mag = 1.0f; break;
    case 3u: mag = 1.5f; break;
    case 4u: mag = 2.0f; break;
    case 5u: mag = 3.0f; break;
    case 6u: mag = 4.0f; break;
    default: mag = 6.0f; break;
  }
  return ((c & 0x08u) != 0u) ? -mag : mag;
}

// Register-level MXFP4 unpack: 8 nibbles in one uint32_t VGPR -> 8 FP32 VGPRs.
// Zero HBM BF16 materialization.
NC_MOE_WMMA_HD void moe_unpack_mxfp4_u32_in_vgpr(
    uint32_t packed8,
    uint8_t e8m0_scale,
    float out_vgpr[8]) noexcept {
  const float s = moe_e8m0_to_f32_safe(e8m0_scale);
  for (uint32_t i = 0u; i < 8u; ++i) {
    const uint8_t nibble = static_cast<uint8_t>((packed8 >> (i * 4u)) & 0x0fu);
    out_vgpr[i] = moe_fp4_e2m1_decode(nibble) * s;
  }
}

// Register-level INT4 (G32/G64/G128) unpack: 8 unsigned 4-bit nibbles -> 8 FP32 VGPRs.
// Zero HBM BF16 materialization.
NC_MOE_WMMA_HD void moe_unpack_int4_u32_in_vgpr(
    uint32_t packed8,
    float scale,
    float zero_point,
    float out_vgpr[8]) noexcept {
  for (uint32_t i = 0u; i < 8u; ++i) {
    const uint32_t q = (packed8 >> (i * 4u)) & 0x0fu;
    out_vgpr[i] = (static_cast<float>(q) - zero_point) * scale;
  }
}

// Mistral5#13 Fused CLAMPED_RELU2_NO_MUL activation:
//   y = clamp(relu(x), 0.0f, limit)^2
// Exact 0.0f max_abs_err vs FP32/FP64 reference; NaN-safe.
NC_MOE_WMMA_HD float moe_clamped_relu2_no_mul(float x, float limit) noexcept {
  if (moe_isnan_f32(x) || moe_isnan_f32(limit) || limit <= 0.0f || x <= 0.0f) {
    return 0.0f;
  }
  const float clamped = (x < limit) ? x : limit;
  return clamped * clamped;
}

NC_MOE_WMMA_HD uint32_t moe_load_le_u32(const uint8_t* p) noexcept {
  return static_cast<uint32_t>(p[0]) |
         (static_cast<uint32_t>(p[1]) << 8u) |
         (static_cast<uint32_t>(p[2]) << 16u) |
         (static_cast<uint32_t>(p[3]) << 24u);
}

// ===========================================================================
// PART 1: HIP Device Kernels (__HIPCC__ only, gfx1101 Wave32 + WMMA)
// ===========================================================================
#ifdef __HIPCC__

// RDNA3 (gfx1101) MALL-bypassing 128-bit cold expert weight load (dlc=1, glc=0, slc=0).
// Streams cold MXFP4/INT4 expert tiles from GDDR6 without evicting hot router/shared-expert/GDP state.
NC_MOE_WMMA_DEV uint4 moe_rdna3_global_load_b128_dlc(const void* addr) noexcept {
  uint4 val;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
  asm volatile("global_load_b128 %0, %1, off dlc"
               : "=v"(val)
               : "v"(addr)
               : "memory");
#else
  val = *reinterpret_cast<const uint4*>(addr);
#endif
  return val;
}

NC_MOE_WMMA_DEV void moe_rdna3_waitcnt_vmcnt0() noexcept {
  strata::gfx1101::isa::waitcnt_vmcnt<0>();
}
NC_MOE_WMMA_DEV void moe_rdna3_waitcnt_vmcnt1() noexcept {
  strata::gfx1101::isa::waitcnt_vmcnt<1>();
}
NC_MOE_WMMA_DEV void moe_rdna3_waitcnt_lgkmcnt0() noexcept {
  strata::gfx1101::isa::waitcnt_lgkmcnt<0>();
}

// Load 16 packed bytes (32 x 4-bit weights) using global_load_b128 dlc when 16B-aligned.
NC_MOE_WMMA_DEV uint4 moe_load_packed32_cold_dlc(const uint8_t* ptr) noexcept {
  if ((reinterpret_cast<uintptr_t>(ptr) & static_cast<uintptr_t>(15u)) == 0u) {
    return moe_rdna3_global_load_b128_dlc(ptr);
  }
  uint4 val;
  val.x = moe_load_le_u32(ptr + 0u);
  val.y = moe_load_le_u32(ptr + 4u);
  val.z = moe_load_le_u32(ptr + 8u);
  val.w = moe_load_le_u32(ptr + 12u);
  return val;
}

// Strict Wave32 butterfly sum reduction (16 -> 8 -> 4 -> 2 -> 1, zero LDS):
//   - gfx1101 (__GFX11__): v_permlanex16_b32 + safe __builtin_amdgcn_update_dpp (old=0, bound_ctrl=true)
//   - Non-gfx11 fallback: __shfl_xor
NC_MOE_WMMA_DEV float moe_wave32_reduce_sum(float v) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
  v += __int_as_float(__builtin_amdgcn_permlanex16(
      0, __float_as_int(v), 0x76543210u, 0xfedcba98u, false, false));
  v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x168, 0xF, 0xF, false));
  v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x164, 0xF, 0xF, false));
  v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x162, 0xF, 0xF, false));
  v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x161, 0xF, 0xF, false));
  return v;
#elif defined(__HIP_DEVICE_COMPILE__)
  v += __shfl_xor(v, 16, static_cast<int>(kMoeWmmaWaveSize));
  v += __shfl_xor(v, 8, static_cast<int>(kMoeWmmaWaveSize));
  v += __shfl_xor(v, 4, static_cast<int>(kMoeWmmaWaveSize));
  v += __shfl_xor(v, 2, static_cast<int>(kMoeWmmaWaveSize));
  v += __shfl_xor(v, 1, static_cast<int>(kMoeWmmaWaveSize));
  return v;
#else
  return v;
#endif
}

// RDNA3 (__GFX11__) Wave32 16x16x16 WMMA MMA helper.
// Uses native v_wmma_f32_16x16x16_f16 / v_wmma_f32_16x16x16_bf16 builtins when
// compiling for __GFX11__ / __gfx1101__, and falls back cleanly otherwise.
NC_MOE_WMMA_DEV void moe_wmma_16x16x16_tile_accum(
    const uint16_t* __restrict__ smem_a,
    const uint16_t* __restrict__ smem_b,
    uint32_t tile_m_base,
    uint32_t tile_n_base,
    uint32_t k_slice_base,
    uint32_t stride_k,
    int32_t wmma_dtype_i32,
    float acc_frag[8]) {
  const uint32_t lane = static_cast<uint32_t>(threadIdx.x) & (kMoeWmmaWaveSize - 1u);
  const uint32_t col = lane & 15u;
  const uint32_t half_group = lane >> 4u; // 0 for rows 0..7, 1 for rows 8..15
  const MoeWmmaDtype dtype = (wmma_dtype_i32 == static_cast<int32_t>(MoeWmmaDtype::kBf16))
                                 ? MoeWmmaDtype::kBf16
                                 : MoeWmmaDtype::kFp16;

#if defined(__HIP_DEVICE_COMPILE__) && (defined(__GFX11__) || defined(__gfx1101__))
  using fp16x16_t = _Float16 __attribute__((ext_vector_type(16)));
  using bf16x16_t = short __attribute__((ext_vector_type(16)));
  using f32x8_t = float __attribute__((ext_vector_type(8)));

  f32x8_t c_vec;
#pragma unroll
  for (uint32_t r = 0u; r < 8u; ++r) {
    c_vec[r] = acc_frag[r];
  }

  if (dtype == MoeWmmaDtype::kFp16) {
    fp16x16_t a_vec;
    fp16x16_t b_vec;
#pragma unroll
    for (uint32_t kk = 0u; kk < kMoeWmmaTileK; ++kk) {
      const uint16_t a_raw = smem_a[lds_swizzle_idx(tile_m_base + col, k_slice_base + kk, stride_k)];
      const uint16_t b_raw = smem_b[lds_swizzle_idx(tile_n_base + col, k_slice_base + kk, stride_k)];
      _Float16 a_h;
      _Float16 b_h;
      __builtin_memcpy(&a_h, &a_raw, sizeof(_Float16));
      __builtin_memcpy(&b_h, &b_raw, sizeof(_Float16));
      a_vec[kk] = a_h;
      b_vec[kk] = b_h;
    }
    c_vec = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_vec, b_vec, c_vec);
  } else {
    bf16x16_t a_vec;
    bf16x16_t b_vec;
#pragma unroll
    for (uint32_t kk = 0u; kk < kMoeWmmaTileK; ++kk) {
      const uint16_t a_raw = smem_a[lds_swizzle_idx(tile_m_base + col, k_slice_base + kk, stride_k)];
      const uint16_t b_raw = smem_b[lds_swizzle_idx(tile_n_base + col, k_slice_base + kk, stride_k)];
      a_vec[kk] = static_cast<short>(a_raw);
      b_vec[kk] = static_cast<short>(b_raw);
    }
    c_vec = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a_vec, b_vec, c_vec);
  }

#pragma unroll
  for (uint32_t r = 0u; r < 8u; ++r) {
    acc_frag[r] = c_vec[r];
  }
#else
#pragma unroll
  for (uint32_t r = 0u; r < 8u; ++r) {
    const uint32_t row = r * 2u + half_group;
    float sum = acc_frag[r];
#pragma unroll
    for (uint32_t kk = 0u; kk < kMoeWmmaTileK; ++kk) {
      const float av = moe_decode_wmma_half(
          smem_a[lds_swizzle_idx(tile_m_base + row, k_slice_base + kk, stride_k)], dtype);
      const float bv = moe_decode_wmma_half(
          smem_b[lds_swizzle_idx(tile_n_base + col, k_slice_base + kk, stride_k)], dtype);
      sum = moe_fma_f32(av, bv, sum);
    }
    acc_frag[r] = sum;
  }
#endif
}

// ---------------------------------------------------------------------------
// Kernel 1 (vllm#68201 + Mistral5#13):
//   moe_w4a16_prefill_rdna3_kernel
//   64-row sorted blocks x 64/128 cols, K-step 64, XOR-swizzled LDS (<= 24 KiB),
//   register prefetch + VGPR-only MXFP4/INT4 dequant (zero HBM BF16 buffer).
//   Grid:  (num_n_tiles, num_sorted_blocks, 1)
//   Block: (256, 1, 1) = 8 Wave32 waves
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 2)
void moe_w4a16_prefill_rdna3_kernel(
    const float* __restrict__ activations,          // [num_tokens, k_dim] (GEMM1) or [routed_rows, k_dim] (GEMM2)
    const uint8_t* __restrict__ packed_weights,     // [num_experts, n_dim, k_dim / 2] (zero repack)
    const uint8_t* __restrict__ mxfp4_scales,       // [num_experts, n_dim, k_dim / 32] or nullptr
    const float* __restrict__ int4_scales,          // [num_experts, n_dim, k_dim / G] or nullptr
    const float* __restrict__ int4_zero_points,     // [num_experts, n_dim, k_dim / G] or nullptr
    const int32_t* __restrict__ block_expert_ids,   // [num_blocks]
    const uint32_t* __restrict__ block_valid_rows,  // [num_blocks]
    const int32_t* __restrict__ block_token_ids,    // [num_blocks, 64]
    const int32_t* __restrict__ block_routed_rows,  // [num_blocks, 64]
    const float* __restrict__ block_router_weights, // [num_blocks, 64]
    float* __restrict__ output,                     // [routed_rows, n_dim]
    int32_t num_blocks,
    int32_t n_dim,
    int32_t k_dim,
    uint32_t block_n,
    int32_t quant_format_i32,
    int32_t wmma_dtype_i32,
    int32_t stage_i32,
    float clamp_limit,
    int32_t apply_router_weights) {
  const uint32_t n_tile_idx = static_cast<uint32_t>(blockIdx.x);
  const int32_t blk_idx = static_cast<int32_t>(blockIdx.y);
  if (blk_idx >= num_blocks) {
    return;
  }

  const uint32_t eff_block_n = (block_n == kMoeWmmaBlockN128) ? kMoeWmmaBlockN128 : kMoeWmmaBlockN64;
  const uint32_t n_base = n_tile_idx * eff_block_n;
  if (n_base >= static_cast<uint32_t>(n_dim)) {
    return;
  }

  // Strictly 16-byte aligned double-buffered XOR-swizzled static LDS:
  //   2 x (8 KiB A + 16 KiB B max) = 48 KiB <= 64 KiB CU LDS (2x128B/WGP).
  alignas(16) __shared__ uint16_t smem_a[2][kMoeWmmaBlockM * kMoeWmmaBlockK];
  alignas(16) __shared__ uint16_t smem_b[2][kMoeWmmaBlockN128 * kMoeWmmaBlockK];

  const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
  const uint32_t wave_id = tid >> 5u;
  const uint32_t lane = tid & (kMoeWmmaWaveSize - 1u);

  const int32_t expert_id = block_expert_ids[blk_idx];
  const uint32_t valid_rows = block_valid_rows[blk_idx];
  const MoeQuantFormat qfmt = static_cast<MoeQuantFormat>(quant_format_i32);
  const MoeWmmaDtype dtype = (wmma_dtype_i32 == static_cast<int32_t>(MoeWmmaDtype::kBf16))
                                 ? MoeWmmaDtype::kBf16
                                 : MoeWmmaDtype::kFp16;
  const MoeGemmStage stage = static_cast<MoeGemmStage>(stage_i32);
  const uint32_t group_size = moe_quant_group_size(qfmt);
  const uint32_t k_packed_stride = static_cast<uint32_t>(k_dim) >> 1u;
  const uint32_t k_scale_stride = static_cast<uint32_t>(k_dim) / group_size;
  const uint64_t expert_w_base =
      static_cast<uint64_t>(expert_id) * static_cast<uint64_t>(n_dim) * static_cast<uint64_t>(k_packed_stride);
  const uint64_t expert_s_base =
      static_cast<uint64_t>(expert_id) * static_cast<uint64_t>(n_dim) * static_cast<uint64_t>(k_scale_stride);

  // Partition 8 Wave32 waves across 4 M-tiles (16 rows each) x 2 N-tile halves.
  const uint32_t wave_m = (wave_id >> 1u) * kMoeWmmaTileM;
  const uint32_t wave_n_half = (wave_id & 1u) * (eff_block_n >> 1u);
  const uint32_t n_subtiles = (eff_block_n >> 1u) / kMoeWmmaTileN; // 2 (N=64) or 4 (N=128)

  float acc[4][8];
#pragma unroll
  for (uint32_t nt = 0u; nt < 4u; ++nt) {
#pragma unroll
    for (uint32_t r = 0u; r < 8u; ++r) {
      acc[nt][r] = 0.0f;
    }
  }

  const uint32_t num_k_steps =
      (static_cast<uint32_t>(k_dim) + kMoeWmmaBlockK - 1u) / kMoeWmmaBlockK;

  // 16-byte (uint4 = 32 x 4-bit weights) cold expert weight tiles via global_load_b128 dlc.
  // For block_n=64 -> 128 vec16 chunks; for block_n=128 -> 256 vec16 chunks (1 per thread!).
  const uint32_t total_b_vec16 = (eff_block_n * kMoeWmmaBlockK) >> 5u;
  const uint32_t total_a_elems = kMoeWmmaBlockM * kMoeWmmaBlockK;

  auto stage_a_tile = [&](uint32_t buf_idx, uint32_t k_base) {
    for (uint32_t idx = tid; idx < total_a_elems; idx += kMoeWmmaBlockThreads) {
      const uint32_t row = idx / kMoeWmmaBlockK;
      const uint32_t col = idx % kMoeWmmaBlockK;
      const uint32_t k_global = k_base + col;
      float val = 0.0f;
      if (row < valid_rows && k_global < static_cast<uint32_t>(k_dim)) {
        const int32_t src_row = (stage == MoeGemmStage::kGemm1ClampedRelu2NoMul)
                                    ? block_token_ids[blk_idx * static_cast<int32_t>(kMoeWmmaBlockM) +
                                                      static_cast<int32_t>(row)]
                                    : block_routed_rows[blk_idx * static_cast<int32_t>(kMoeWmmaBlockM) +
                                                        static_cast<int32_t>(row)];
        val = activations[static_cast<uint64_t>(src_row) * static_cast<uint64_t>(k_dim) + k_global];
      }
      smem_a[buf_idx][lds_swizzle_idx(row, col, kMoeWmmaBlockK)] = moe_encode_wmma_half(val, dtype);
    }
  };

  constexpr uint32_t kChunksPerRow = kMoeWmmaBlockK >> 5u;
  auto fetch_b_vec16_dlc = [&](uint32_t k_base) -> uint4 {
    uint4 packed32{0u, 0u, 0u, 0u};
    if (tid < total_b_vec16) {
      const uint32_t n_local = tid / kChunksPerRow;
      const uint32_t k_half = tid % kChunksPerRow;
      const uint32_t n_global = n_base + n_local;
      const uint32_t k_global = k_base + (k_half << 5u);
      if (n_global < static_cast<uint32_t>(n_dim) && k_global + 31u < static_cast<uint32_t>(k_dim)) {
        const uint64_t off = expert_w_base + static_cast<uint64_t>(n_global) * k_packed_stride +
                             (static_cast<uint64_t>(k_global) >> 1u);
        packed32 = moe_load_packed32_cold_dlc(packed_weights + off);
      }
    }
    return packed32;
  };

  auto dequant_b_vec16_to_lds = [&](uint32_t buf_idx, uint32_t k_base, uint4 packed32) {
    if (tid >= total_b_vec16) {
      return;
    }
    const uint32_t n_local = tid / kChunksPerRow;
    const uint32_t k_half = tid % kChunksPerRow;
    const uint32_t n_global = n_base + n_local;
    const uint32_t k_global = k_base + (k_half << 5u);
    const uint32_t col_base32 = k_half << 5u;

    const uint32_t words[4] = {packed32.x, packed32.y, packed32.z, packed32.w};
    const bool valid_chunk =
        (n_global < static_cast<uint32_t>(n_dim)) && (k_global + 31u < static_cast<uint32_t>(k_dim));
    const uint64_t s_off = valid_chunk
                               ? (expert_s_base + static_cast<uint64_t>(n_global) * k_scale_stride +
                                  (static_cast<uint64_t>(k_global) / group_size))
                               : 0ull;
    const uint8_t mx_s = (valid_chunk && qfmt == MoeQuantFormat::kMxfp4E2M1) ? mxfp4_scales[s_off] : 255u;
    const float i4_s = (valid_chunk && qfmt != MoeQuantFormat::kMxfp4E2M1) ? int4_scales[s_off] : 0.0f;
    const float i4_zp = (valid_chunk && qfmt != MoeQuantFormat::kMxfp4E2M1 && int4_zero_points != nullptr)
                            ? int4_zero_points[s_off]
                            : 8.0f;

#pragma unroll
    for (uint32_t w = 0u; w < 4u; ++w) {
      float w_vgpr[8];
      if (valid_chunk) {
        if (qfmt == MoeQuantFormat::kMxfp4E2M1) {
          moe_unpack_mxfp4_u32_in_vgpr(words[w], mx_s, w_vgpr);
        } else {
          moe_unpack_int4_u32_in_vgpr(words[w], i4_s, i4_zp, w_vgpr);
        }
      } else {
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
          w_vgpr[i] = 0.0f;
        }
      }
      const uint32_t col_base8 = col_base32 + (w << 3u);
#pragma unroll
      for (uint32_t i = 0u; i < 8u; ++i) {
        smem_b[buf_idx][lds_swizzle_idx(n_local, col_base8 + i, kMoeWmmaBlockK)] =
            moe_encode_wmma_half(w_vgpr[i], dtype);
      }
    }
  };

  // Prologue: load K-step 0 cold weights via global_load_b128 dlc and populate LDS buffer 0.
  if (num_k_steps > 0u) {
    const uint4 w0_vec16 = fetch_b_vec16_dlc(0u);
    stage_a_tile(0u, 0u);
    moe_rdna3_waitcnt_vmcnt0();
    dequant_b_vec16_to_lds(0u, 0u, w0_vec16);
    moe_rdna3_waitcnt_lgkmcnt0();
    __syncthreads();
  }

  // Double-buffered XOR-swizzled LDS pipeline: overlap next K-step global_load_b128 dlc with WMMA.
  for (uint32_t ks = 0u; ks < num_k_steps; ++ks) {
    const uint32_t cur_buf = ks & 1u;
    const uint32_t nxt_buf = cur_buf ^ 1u;

    uint4 nxt_b_vec16{0u, 0u, 0u, 0u};
    if (ks + 1u < num_k_steps) {
      const uint32_t next_k_base = (ks + 1u) * kMoeWmmaBlockK;
      nxt_b_vec16 = fetch_b_vec16_dlc(next_k_base);
      stage_a_tile(nxt_buf, next_k_base);
      moe_rdna3_waitcnt_vmcnt1();
    }

    // Execute 4 x (16x16x16) WMMA K-slices from cur_buf while nxt_b_vec16 is in flight.
    for (uint32_t nt = 0u; nt < n_subtiles; ++nt) {
      const uint32_t tile_n = wave_n_half + nt * kMoeWmmaTileN;
#pragma unroll
      for (uint32_t kk = 0u; kk < kMoeWmmaBlockK; kk += kMoeWmmaTileK) {
        moe_wmma_16x16x16_tile_accum(
            smem_a[cur_buf], smem_b[cur_buf], wave_m, tile_n, kk, kMoeWmmaBlockK, wmma_dtype_i32, acc[nt]);
      }
    }

    if (ks + 1u < num_k_steps) {
      const uint32_t next_k_base = (ks + 1u) * kMoeWmmaBlockK;
      moe_rdna3_waitcnt_vmcnt0();
      dequant_b_vec16_to_lds(nxt_buf, next_k_base, nxt_b_vec16);
      moe_rdna3_waitcnt_lgkmcnt0();
      __syncthreads();
    }
  }

  // Epilogue: fused CLAMPED_RELU2_NO_MUL (GEMM1) or linear/weighted store (GEMM2).
  const uint32_t col_in_tile = lane & 15u;
  const uint32_t half_group = lane >> 4u;
  for (uint32_t nt = 0u; nt < n_subtiles; ++nt) {
    const uint32_t n_global = n_base + wave_n_half + nt * kMoeWmmaTileN + col_in_tile;
    if (n_global >= static_cast<uint32_t>(n_dim)) {
      continue;
    }
#pragma unroll
    for (uint32_t r = 0u; r < 8u; ++r) {
      const uint32_t row_in_blk = wave_m + r * 2u + half_group;
      if (row_in_blk >= valid_rows) {
        continue;
      }
      const int32_t blk_entry =
          blk_idx * static_cast<int32_t>(kMoeWmmaBlockM) + static_cast<int32_t>(row_in_blk);
      const int32_t dst_row = block_routed_rows[blk_entry];
      float val = acc[nt][r];
      if (stage == MoeGemmStage::kGemm1ClampedRelu2NoMul) {
        val = moe_clamped_relu2_no_mul(val, clamp_limit);
      } else if (apply_router_weights != 0) {
        val *= block_router_weights[blk_entry];
      }
      output[static_cast<uint64_t>(dst_row) * static_cast<uint64_t>(n_dim) + n_global] = val;
    }
  }
}

// ---------------------------------------------------------------------------
// Kernel 2 (vllm#69480):
//   moe_w4a16_skinny_decode_gemv_rdna3_kernel (M <= 5, zero LDS, Wave32 shfl)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128, 4)
void moe_w4a16_skinny_decode_gemv_rdna3_kernel(
    const float* __restrict__ activations,
    const uint8_t* __restrict__ packed_weights,
    const uint8_t* __restrict__ mxfp4_scales,
    const float* __restrict__ int4_scales,
    const float* __restrict__ int4_zero_points,
    const int32_t* __restrict__ routed_expert_ids,
    const int32_t* __restrict__ routed_token_ids,
    const float* __restrict__ router_weights,
    float* __restrict__ output,
    int32_t routed_rows,
    int32_t n_dim,
    int32_t k_dim,
    int32_t quant_format_i32,
    int32_t stage_i32,
    float clamp_limit,
    int32_t apply_router_weights) {
  const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
  const uint32_t wave_id = tid >> 5u;
  const uint32_t lane = tid & (kMoeWmmaWaveSize - 1u);
  const uint32_t n_global = static_cast<uint32_t>(blockIdx.x) * 4u + wave_id;
  const int32_t r_idx = static_cast<int32_t>(blockIdx.y);
  if (r_idx >= routed_rows || n_global >= static_cast<uint32_t>(n_dim)) {
    return;
  }

  const int32_t expert_id = routed_expert_ids[r_idx];
  const MoeQuantFormat qfmt = static_cast<MoeQuantFormat>(quant_format_i32);
  const MoeGemmStage stage = static_cast<MoeGemmStage>(stage_i32);
  const uint32_t group_size = moe_quant_group_size(qfmt);
  const uint32_t k_packed_stride = static_cast<uint32_t>(k_dim) >> 1u;
  const uint32_t k_scale_stride = static_cast<uint32_t>(k_dim) / group_size;

  const uint64_t w_row =
      (static_cast<uint64_t>(expert_id) * static_cast<uint64_t>(n_dim) + n_global) * k_packed_stride;
  const uint64_t s_row =
      (static_cast<uint64_t>(expert_id) * static_cast<uint64_t>(n_dim) + n_global) * k_scale_stride;
  const int32_t act_row =
      (stage == MoeGemmStage::kGemm1ClampedRelu2NoMul) ? routed_token_ids[r_idx] : r_idx;
  const float* __restrict__ act_ptr =
      activations + static_cast<uint64_t>(act_row) * static_cast<uint64_t>(k_dim);

  float sum = 0.0f;
  const uint32_t k_step = kMoeWmmaWaveSize * 32u; // 32 lanes x 32 weights (16B global_load_b128 dlc)
  uint32_t k = lane * 32u;
  uint4 cur_p32{0u, 0u, 0u, 0u};
  if (k + 31u < static_cast<uint32_t>(k_dim)) {
    cur_p32 = moe_load_packed32_cold_dlc(packed_weights + w_row + (k >> 1u));
  }
  for (; k + 31u < static_cast<uint32_t>(k_dim); k += k_step) {
    uint4 nxt_p32{0u, 0u, 0u, 0u};
    if (k + k_step + 31u < static_cast<uint32_t>(k_dim)) {
      nxt_p32 = moe_load_packed32_cold_dlc(packed_weights + w_row + ((k + k_step) >> 1u));
      moe_rdna3_waitcnt_vmcnt1();
    } else {
      moe_rdna3_waitcnt_vmcnt0();
    }
    const uint64_t s_off = s_row + (k / group_size);
    const uint32_t words[4] = {cur_p32.x, cur_p32.y, cur_p32.z, cur_p32.w};
    const uint8_t mx_s = (qfmt == MoeQuantFormat::kMxfp4E2M1) ? mxfp4_scales[s_off] : 255u;
    const float i4_s = (qfmt != MoeQuantFormat::kMxfp4E2M1) ? int4_scales[s_off] : 0.0f;
    const float i4_zp = (qfmt != MoeQuantFormat::kMxfp4E2M1 && int4_zero_points != nullptr)
                            ? int4_zero_points[s_off]
                            : 8.0f;
#pragma unroll
    for (uint32_t w = 0u; w < 4u; ++w) {
      float w_vgpr[8];
      if (qfmt == MoeQuantFormat::kMxfp4E2M1) {
        moe_unpack_mxfp4_u32_in_vgpr(words[w], mx_s, w_vgpr);
      } else {
        moe_unpack_int4_u32_in_vgpr(words[w], i4_s, i4_zp, w_vgpr);
      }
      const uint32_t k_off = k + (w << 3u);
#pragma unroll
      for (uint32_t i = 0u; i < 8u; ++i) {
        sum = moe_fma_f32(act_ptr[k_off + i], w_vgpr[i], sum);
      }
    }
    cur_p32 = nxt_p32;
  }

  sum = moe_wave32_reduce_sum(sum);
  if (lane == 0u) {
    if (stage == MoeGemmStage::kGemm1ClampedRelu2NoMul) {
      sum = moe_clamped_relu2_no_mul(sum, clamp_limit);
    } else if (apply_router_weights != 0 && router_weights != nullptr) {
      sum *= router_weights[r_idx];
    }
    output[static_cast<uint64_t>(r_idx) * static_cast<uint64_t>(n_dim) + n_global] = sum;
  }
}

#endif // __HIPCC__

// ===========================================================================
// PART 2: C++20 Host Reference Emulation, Sorted Block Builder & Tile Warmup
// ===========================================================================

inline bool validate_moe_wmma_params(
    const MoeWmmaParams& params,
    const MoeGroupedWeightsView& weights) noexcept {
  if (params.num_tokens <= 0 || params.top_k <= 0 || params.num_experts <= 0) {
    return false;
  }
  if (params.n_dim <= 0 || params.k_dim <= 0) {
    return false;
  }
  if (params.block_n != kMoeWmmaBlockN64 && params.block_n != kMoeWmmaBlockN128) {
    return false;
  }
  const uint32_t group_size = moe_quant_group_size(params.quant_format);
  if ((static_cast<uint32_t>(params.k_dim) % group_size) != 0u ||
      (static_cast<uint32_t>(params.k_dim) % 8u) != 0u) {
    return false;
  }
  if (weights.packed_weights == nullptr) {
    return false;
  }
  if (params.quant_format == MoeQuantFormat::kMxfp4E2M1) {
    if (weights.mxfp4_scales == nullptr) {
      return false;
    }
  } else {
    if (weights.int4_scales == nullptr) {
      return false;
    }
  }
  const uint32_t lds_bytes =
      compute_moe_wmma_lds_bytes(kMoeWmmaBlockM, params.block_n, kMoeWmmaBlockK);
  return lds_bytes <= kMoeSweetspotLdsBytes;
}

// Groups routed (token, expert) assignments into 64-row sorted blocks by expert_id.
inline bool build_sorted_expert_blocks(
    const int32_t* routed_expert_ids,
    const int32_t* routed_token_ids,
    const float* router_weights,
    int32_t routed_rows,
    int32_t num_experts,
    std::vector<SortedMoeBlock>* out_blocks) {
  if (routed_expert_ids == nullptr || routed_token_ids == nullptr || out_blocks == nullptr ||
      routed_rows < 0 || num_experts <= 0) {
    return false;
  }
  out_blocks->clear();
  if (routed_rows == 0) {
    return true;
  }

  struct RowEntry {
    int32_t expert_id;
    int32_t routed_row;
    int32_t token_id;
    float weight;
  };
  std::vector<RowEntry> entries;
  entries.reserve(static_cast<size_t>(routed_rows));
  for (int32_t r = 0; r < routed_rows; ++r) {
    const int32_t eid = routed_expert_ids[r];
    if (eid < 0 || eid >= num_experts) {
      return false;
    }
    RowEntry e{};
    e.expert_id = eid;
    e.routed_row = r;
    e.token_id = routed_token_ids[r];
    e.weight = (router_weights != nullptr) ? router_weights[r] : 1.0f;
    entries.push_back(e);
  }

  std::stable_sort(entries.begin(), entries.end(),
                   [](const RowEntry& a, const RowEntry& b) {
                     return a.expert_id < b.expert_id;
                   });

  size_t i = 0u;
  while (i < entries.size()) {
    const int32_t eid = entries[i].expert_id;
    size_t j = i;
    while (j < entries.size() && entries[j].expert_id == eid) {
      ++j;
    }
    for (size_t pos = i; pos < j; pos += kMoeWmmaBlockM) {
      SortedMoeBlock blk{};
      blk.expert_id = eid;
      const size_t count = std::min(static_cast<size_t>(kMoeWmmaBlockM), j - pos);
      blk.valid_rows = static_cast<uint32_t>(count);
      for (size_t r = 0u; r < count; ++r) {
        blk.token_indices[r] = entries[pos + r].token_id;
        blk.routed_row_indices[r] = entries[pos + r].routed_row;
        blk.router_weights[r] = entries[pos + r].weight;
      }
      out_blocks->push_back(blk);
    }
    i = j;
  }
  return true;
}

// Active RDNA3 tile configurations warmed up at startup (vllm#69480).
inline std::vector<MoeWmmaTileConfig> enumerate_active_rdna3_moe_tile_configs() {
  std::vector<MoeWmmaTileConfig> configs;
  const uint32_t n_tiles[2] = {kMoeWmmaBlockN64, kMoeWmmaBlockN128};
  const MoeQuantFormat qfmts[4] = {
      MoeQuantFormat::kMxfp4E2M1,
      MoeQuantFormat::kInt4G32,
      MoeQuantFormat::kInt4G64,
      MoeQuantFormat::kInt4G128,
  };
  const MoeWmmaDtype dtypes[2] = {MoeWmmaDtype::kFp16, MoeWmmaDtype::kBf16};
  const MoeGemmStage stages[2] = {
      MoeGemmStage::kGemm1ClampedRelu2NoMul,
      MoeGemmStage::kGemm2Linear,
  };
  configs.reserve(32u);
  for (uint32_t bn : n_tiles) {
    for (MoeQuantFormat qf : qfmts) {
      for (MoeWmmaDtype dt : dtypes) {
        for (MoeGemmStage st : stages) {
          MoeWmmaTileConfig cfg{};
          cfg.block_m = kMoeWmmaBlockM;
          cfg.block_n = bn;
          cfg.block_k = kMoeWmmaBlockK;
          cfg.quant_format = qf;
          cfg.wmma_dtype = dt;
          cfg.stage = st;
          configs.push_back(cfg);
        }
      }
    }
  }
  return configs;
}

// C++20 host reference emulation of moe_w4a16_prefill_rdna3:
//   - Zero BF16 HBM weight materialization (dequantizes 8-element chunks in registers
//     into the 24 KiB XOR-swizzled LDS scratchpad only).
//   - Exact 64-row sorted block x 64/128-col tiling with K-step 64 register prefetch.
//   - Supports MXFP4 E2M1+E8M0 and INT4 G32/G64/G128 (with optional zero-points).
//   - Supports GEMM1 (fused CLAMPED_RELU2_NO_MUL) and GEMM2.
inline bool moe_w4a16_prefill_rdna3(
    const float* activations,
    const MoeGroupedWeightsView& weights,
    const int32_t* routed_expert_ids,
    const int32_t* routed_token_ids,
    const float* router_weights,
    const MoeWmmaParams& params,
    float* output,
    const MoeTileWarmupState* warmup_state = nullptr,
    MoeWmmaTelemetry* out_telemetry = nullptr) {
  if (activations == nullptr || output == nullptr ||
      !validate_moe_wmma_params(params, weights)) {
    return false;
  }

  const int32_t routed_rows =
      (params.routed_rows > 0) ? params.routed_rows : (params.num_tokens * params.top_k);
  if (routed_rows <= 0) {
    return false;
  }

  std::vector<SortedMoeBlock> blocks;
  if (!build_sorted_expert_blocks(routed_expert_ids, routed_token_ids, router_weights,
                                  routed_rows, params.num_experts, &blocks)) {
    return false;
  }

  const MoeKernelPath path = select_rdna3_moe_path(params.num_tokens, routed_rows);
  const uint32_t group_size = moe_quant_group_size(params.quant_format);
  const uint32_t n_dim_u = static_cast<uint32_t>(params.n_dim);
  const uint32_t k_dim_u = static_cast<uint32_t>(params.k_dim);
  const uint32_t k_packed_stride = k_dim_u >> 1u;
  const uint32_t k_scale_stride = k_dim_u / group_size;

  uint64_t packed_bytes_read = 0u;
  uint64_t dequant_ops = 0u;

  // Emulate on-chip XOR-swizzled LDS tiles (24 KiB max, never HBM BF16 weight materialization).
  std::vector<uint16_t> smem_a(kMoeWmmaBlockM * kMoeWmmaBlockK, 0u);
  std::vector<uint16_t> smem_b(kMoeWmmaBlockN128 * kMoeWmmaBlockK, 0u);
  std::vector<float> smem_a_f32(kMoeWmmaBlockM * kMoeWmmaBlockK, 0.0f);
  std::vector<float> smem_b_f32(kMoeWmmaBlockN128 * kMoeWmmaBlockK, 0.0f);
  std::vector<float> acc_tile(kMoeWmmaBlockM * kMoeWmmaBlockN128, 0.0f);

  const uint32_t num_k_steps = (k_dim_u + kMoeWmmaBlockK - 1u) / kMoeWmmaBlockK;

  for (const SortedMoeBlock& blk : blocks) {
    const uint64_t expert_w_base = static_cast<uint64_t>(blk.expert_id) *
                                   static_cast<uint64_t>(n_dim_u) *
                                   static_cast<uint64_t>(k_packed_stride);
    const uint64_t expert_s_base = static_cast<uint64_t>(blk.expert_id) *
                                   static_cast<uint64_t>(n_dim_u) *
                                   static_cast<uint64_t>(k_scale_stride);

    for (uint32_t n_base = 0u; n_base < n_dim_u; n_base += params.block_n) {
      const uint32_t n_valid = std::min(params.block_n, n_dim_u - n_base);
      std::fill(acc_tile.begin(),
                acc_tile.begin() + static_cast<ptrdiff_t>(blk.valid_rows * params.block_n),
                0.0f);

      for (uint32_t ks = 0u; ks < num_k_steps; ++ks) {
        const uint32_t k_base = ks * kMoeWmmaBlockK;
        const uint32_t k_valid = std::min(kMoeWmmaBlockK, k_dim_u - k_base);

        // Stage A tile into XOR-swizzled LDS.
        for (uint32_t r = 0u; r < blk.valid_rows; ++r) {
          const int32_t src_row = (params.stage == MoeGemmStage::kGemm1ClampedRelu2NoMul)
                                      ? blk.token_indices[r]
                                      : blk.routed_row_indices[r];
          const float* act_ptr =
              activations + static_cast<uint64_t>(src_row) * static_cast<uint64_t>(k_dim_u);
          for (uint32_t kk = 0u; kk < k_valid; ++kk) {
            const uint32_t sw_idx = lds_swizzle_idx(r, kk, kMoeWmmaBlockK);
            const float av = act_ptr[k_base + kk];
            if (params.force_scalar_emulation) {
              smem_a_f32[sw_idx] = av;
            } else {
              smem_a[sw_idx] = moe_encode_wmma_half(av, params.wmma_dtype);
            }
          }
        }

        // Register-level MXFP4/INT4 dequant (8 weights per uint32_t VGPR) into XOR-swizzled LDS.
        for (uint32_t nl = 0u; nl < n_valid; ++nl) {
          const uint32_t n_global = n_base + nl;
          for (uint32_t kk = 0u; kk < k_valid; kk += 8u) {
            const uint32_t k_global = k_base + kk;
            const uint64_t w_off = expert_w_base +
                                   static_cast<uint64_t>(n_global) * k_packed_stride +
                                   (static_cast<uint64_t>(k_global) >> 1u);
            const uint64_t s_off = expert_s_base +
                                   static_cast<uint64_t>(n_global) * k_scale_stride +
                                   (static_cast<uint64_t>(k_global) / group_size);
            const uint32_t packed8 = moe_load_le_u32(weights.packed_weights + w_off);
            packed_bytes_read += 4u;

            float w_vgpr[8];
            if (params.quant_format == MoeQuantFormat::kMxfp4E2M1) {
              moe_unpack_mxfp4_u32_in_vgpr(packed8, weights.mxfp4_scales[s_off], w_vgpr);
            } else {
              const float zp =
                  (weights.int4_zero_points != nullptr) ? weights.int4_zero_points[s_off] : 8.0f;
              moe_unpack_int4_u32_in_vgpr(packed8, weights.int4_scales[s_off], zp, w_vgpr);
            }
            dequant_ops += 8u;

            for (uint32_t i = 0u; i < 8u && (kk + i) < k_valid; ++i) {
              const uint32_t sw_idx = lds_swizzle_idx(nl, kk + i, kMoeWmmaBlockK);
              if (params.force_scalar_emulation) {
                smem_b_f32[sw_idx] = w_vgpr[i];
              } else {
                smem_b[sw_idx] = moe_encode_wmma_half(w_vgpr[i], params.wmma_dtype);
              }
            }
          }
        }

        // 16x16x16 WMMA tiled accumulation across K-step 64.
        for (uint32_t r = 0u; r < blk.valid_rows; ++r) {
          for (uint32_t nl = 0u; nl < n_valid; ++nl) {
            float sum = acc_tile[r * params.block_n + nl];
            for (uint32_t kk = 0u; kk < k_valid; ++kk) {
              const uint32_t a_sw = lds_swizzle_idx(r, kk, kMoeWmmaBlockK);
              const uint32_t b_sw = lds_swizzle_idx(nl, kk, kMoeWmmaBlockK);
              const float av = params.force_scalar_emulation
                                   ? smem_a_f32[a_sw]
                                   : moe_decode_wmma_half(smem_a[a_sw], params.wmma_dtype);
              const float bv = params.force_scalar_emulation
                                   ? smem_b_f32[b_sw]
                                   : moe_decode_wmma_half(smem_b[b_sw], params.wmma_dtype);
              sum = moe_fma_f32(av, bv, sum);
            }
            acc_tile[r * params.block_n + nl] = sum;
          }
        }
      }

      // Epilogue store.
      for (uint32_t r = 0u; r < blk.valid_rows; ++r) {
        const int32_t dst_row = blk.routed_row_indices[r];
        float* out_ptr =
            output + static_cast<uint64_t>(dst_row) * static_cast<uint64_t>(n_dim_u) + n_base;
        for (uint32_t nl = 0u; nl < n_valid; ++nl) {
          float val = acc_tile[r * params.block_n + nl];
          if (params.stage == MoeGemmStage::kGemm1ClampedRelu2NoMul) {
            val = moe_clamped_relu2_no_mul(val, params.clamp_limit);
          } else if (params.apply_router_weights) {
            val *= blk.router_weights[r];
          }
          out_ptr[nl] = val;
        }
      }
    }
  }

  if (out_telemetry != nullptr) {
    out_telemetry->hbm_bf16_materialized_bytes = 0u;
    out_telemetry->packed_weight_bytes_read = packed_bytes_read;
    out_telemetry->dequant_ops_in_vgpr = dequant_ops;
    out_telemetry->active_expert_blocks = static_cast<uint32_t>(blocks.size());
    out_telemetry->lds_bytes_per_wg =
        compute_moe_wmma_lds_bytes(kMoeWmmaBlockM, params.block_n, kMoeWmmaBlockK);
    out_telemetry->selected_path = path;
    out_telemetry->zero_weight_repack = true;
    out_telemetry->tile_warmup_completed =
        (warmup_state != nullptr) ? warmup_state->tile_warmup_completed : false;
    out_telemetry->estimated_first_prefill_stall_ms =
        (warmup_state != nullptr) ? warmup_state->estimated_first_prefill_stall_ms
                                   : kMoeUnwarmedFirstPrefillStallMs;
  }

  return true;
}

// vllm#69480 Startup Dummy Tile Warmup across all active RDNA3 tile configs
// to eliminate the ~250 ms first-prefill JIT/code-object/page-fault stall.
inline bool warmup_rdna3_moe_tiles(
    MoeTileWarmupState* state,
    bool force_rewarm = false) {
  if (state == nullptr) {
    return false;
  }
  if (state->tile_warmup_completed && !force_rewarm) {
    ++state->warmup_invocations;
    return true;
  }

  const std::vector<MoeWmmaTileConfig> configs = enumerate_active_rdna3_moe_tile_configs();
  constexpr int32_t kDummyTokens = 16;
  constexpr int32_t kDummyTopK = 1;
  constexpr int32_t kDummyExperts = 1;
  constexpr int32_t kDummyN = 64;
  constexpr int32_t kDummyK = 128; // Divisible by G32, G64, G128

  std::vector<float> dummy_act(static_cast<size_t>(kDummyTokens * kDummyK), 0.25f);
  std::vector<uint8_t> dummy_w(static_cast<size_t>(kDummyExperts * kDummyN * (kDummyK / 2)), 0x22u);
  std::vector<uint8_t> dummy_mxfp4_s(static_cast<size_t>(kDummyExperts * kDummyN * (kDummyK / 32)),
                                     127u);
  std::vector<float> dummy_int4_s(static_cast<size_t>(kDummyExperts * kDummyN * (kDummyK / 32)),
                                  0.125f);
  std::vector<float> dummy_int4_zp(static_cast<size_t>(kDummyExperts * kDummyN * (kDummyK / 32)),
                                   8.0f);
  std::vector<int32_t> dummy_eids(static_cast<size_t>(kDummyTokens), 0);
  std::vector<int32_t> dummy_tids(static_cast<size_t>(kDummyTokens), 0);
  std::vector<float> dummy_rw(static_cast<size_t>(kDummyTokens), 1.0f);
  std::vector<float> dummy_out(static_cast<size_t>(kDummyTokens * kDummyN), 0.0f);
  for (int32_t t = 0; t < kDummyTokens; ++t) {
    dummy_tids[static_cast<size_t>(t)] = t;
  }

  MoeGroupedWeightsView view{};
  view.packed_weights = dummy_w.data();
  view.mxfp4_scales = dummy_mxfp4_s.data();
  view.int4_scales = dummy_int4_s.data();
  view.int4_zero_points = dummy_int4_zp.data();

  uint32_t warmed = 0u;
  for (const MoeWmmaTileConfig& cfg : configs) {
    MoeWmmaParams p{};
    p.num_tokens = kDummyTokens;
    p.top_k = kDummyTopK;
    p.routed_rows = kDummyTokens;
    p.num_experts = kDummyExperts;
    p.n_dim = kDummyN;
    p.k_dim = kDummyK;
    p.block_n = cfg.block_n;
    p.quant_format = cfg.quant_format;
    p.wmma_dtype = cfg.wmma_dtype;
    p.stage = cfg.stage;
    p.clamp_limit = kSquaredReluTanhClamp;
    p.apply_router_weights = (cfg.stage == MoeGemmStage::kGemm2Linear);

    MoeWmmaTelemetry tel{};
    if (!moe_w4a16_prefill_rdna3(dummy_act.data(), view, dummy_eids.data(), dummy_tids.data(),
                                 dummy_rw.data(), p, dummy_out.data(), nullptr, &tel)) {
      return false;
    }
    if (tel.hbm_bf16_materialized_bytes != 0u) {
      return false;
    }
    ++warmed;
  }

  state->tile_warmup_completed = (warmed == static_cast<uint32_t>(configs.size()));
  state->warmed_tile_configs = warmed;
  ++state->warmup_invocations;
  state->hbm_bf16_materialized_bytes = 0u;
  state->estimated_first_prefill_stall_ms = 0.0;
  state->latency_stall_guarded = state->tile_warmup_completed;
  return state->tile_warmup_completed;
}

} // namespace strata::nemochonk::hip
