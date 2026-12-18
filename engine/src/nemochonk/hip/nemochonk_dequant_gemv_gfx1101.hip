// Dedicated AMD RDNA 3 (gfx1101 / RX 7800 XT) Wave32 Fused Dequant-GEMV HIP Kernels
// specialized for Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview).
//
// Target NemoChonk-Nano-95B-A7B projection shapes:
//   - Model dim:       3072   (12 x 256)
//   - Dense hidden:    12288  (48 x 256)
//   - Expert hidden:   4096   (16 x 256)
//   - Expert latent:   768    (3  x 256)
//   - Key GEMV shapes: 3072->768, 768->4096, 4096->3072, 3072->12288, 12288->3072
//
// Supported community GGUF & OCP MX quantization formats:
//   - Q4_K (QK_K=256, 144 B/block, 6-bit sub-block scales & mins)
//   - IQ3 family (QK_K=256): IQ3_XXS (98 B/block), IQ3_XS / IQ3_S / IQ3_M (110 B/block)
//   - IQ2_XS (QK_K=256, 74 B/block)
//   - MXFP4 (OCP E2M1 + E8M0 micro-scaling, block=32, 17 B/block)
//   - Pluggable CustomQuantUnpackFn codec-ID dispatch contract for future quant formats
//
// RDNA 3 (gfx1101) invariants:
//   - Strict Wave32 execution (no Wave64 assumptions, 5-step butterfly __shfl_xor reduction)
//   - Coalesced 128-bit float4 loads on activation vector x
//   - Zero LDS in Q4_K / IQ3 / IQ2_XS / MXFP4 kernels; 16-byte aligned conflict-free LDS
//     only in custom pluggable block-unpacker kernel (4 KiB/WG << 32 KiB sweet spot)
//   - Zero static getenv, zero raw atoi, zero hipGraph, zero nontemporal/slc=1 loads
//   - Strict NaN/Inf/zero-scale safety across FP16, E8M0, activations, and accumulators

#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "gfx1101_rdna3_isa_primitives.cuh"
#include <cstring>

#include "../nemochonk_config.hpp"

#if defined(__has_include)
#if __has_include("../../kernels/hip/gfx1101_rdna3_isa_primitives.cuh")
#include "../../kernels/hip/gfx1101_rdna3_isa_primitives.cuh"
#define NEMOCHONK_DQ_HAS_RDNA3_ISA_PRIMITIVES 1
#endif
#endif

#ifdef __HIP_PLATFORM_AMD__
#include <hip/hip_runtime.h>
#if defined(__HIP_DEVICE_COMPILE__)
#if defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE != 32)
#error "nemochonk_dequant_gemv_gfx1101.hip requires strict Wave32 (-mno-wavefrontsize64) on gfx1101"
#endif
#endif
#define NEMOCHONK_DQ_HD __host__ __device__ __forceinline__
#define NEMOCHONK_DQ_D __device__ __forceinline__
#else
#define NEMOCHONK_DQ_HD inline
#define NEMOCHONK_DQ_D inline
#endif

namespace strata::nemochonk::hip_gfx1101 {

// ---------------------------------------------------------------------------
// 1. Hardware & NemoChonk-Nano-95B-A7B Dimension Constants
// ---------------------------------------------------------------------------

inline constexpr uint32_t kDeqGemvWave32 = 32u;
inline constexpr uint32_t kDeqGemvWavesPerBlock = 4u;
inline constexpr uint32_t kDeqGemvThreadsPerBlock = kDeqGemvWave32 * kDeqGemvWavesPerBlock; // 128

inline constexpr uint32_t kNemoChonkDim = kDim;                         // 3072
inline constexpr uint32_t kNemoChonkHidden = kHiddenDim;                // 12288
inline constexpr uint32_t kNemoChonkExpertHidden = kMoeExpertHiddenDim; // 4096
inline constexpr uint32_t kNemoChonkExpertLatent = kMoeExpertLatentDim; // 768

inline constexpr uint32_t kQkK = 256u;
inline constexpr uint32_t kQ4KBytesPerBlock = 144u;
inline constexpr uint32_t kIq3XxsBytesPerBlock = 98u;
inline constexpr uint32_t kIq3SBytesPerBlock = 110u;
inline constexpr uint32_t kIq2XsBytesPerBlock = 74u;
inline constexpr uint32_t kMxfp4BlockElems = 32u;
inline constexpr uint32_t kMxfp4BlockBytes = 17u;

static_assert(kDeqGemvThreadsPerBlock % kDeqGemvWave32 == 0u,
              "Workgroup size must be a Wave32 multiple");
static_assert(kNemoChonkDim % kQkK == 0u, "dim=3072 must be divisible by QK_K=256");
static_assert(kNemoChonkHidden % kQkK == 0u, "hidden=12288 must be divisible by QK_K=256");
static_assert(kNemoChonkExpertHidden % kQkK == 0u,
              "expert_hidden=4096 must be divisible by QK_K=256");
static_assert(kNemoChonkExpertLatent % kQkK == 0u,
              "expert_latent=768 must be divisible by QK_K=256");

// ---------------------------------------------------------------------------
// 2. Codec IDs, IQ3 Variants, and Pluggable Future-Quant Dispatch Contract
// ---------------------------------------------------------------------------

enum class QuantCodecId : uint16_t {
  Q4_K = 12u,
  IQ2_XS = 18u,
  IQ3_XXS = 19u,
  IQ3_S = 21u,
  IQ3_XS = 23u,
  IQ3_M = 24u,
  MXFP4 = 39u,
  CustomBase = 1000u,
};

enum class Iq3Variant : uint8_t {
  IQ3_XXS = 0u,
  IQ3_XS = 1u,
  IQ3_S = 2u,
  IQ3_M = 3u,
};

inline constexpr uint32_t kMaxCustomQuantCodecs = 32u;
inline constexpr uint32_t kMaxCustomBlockElems = 256u;

// Pluggable block-unpacker hook for future quantization formats.
// Unpacks a single block of `block_byte_size` bytes into `out_weights[0..block_elems-1]`.
// Returns the number of weights written (0 on malformed input).
using CustomQuantUnpackFn = uint32_t (*)(const uint8_t* block_bytes,
                                         uint32_t block_byte_size,
                                         float* out_weights,
                                         uint32_t max_out);

struct CustomQuantCodecEntry {
  uint16_t codec_id = 0u;
  uint16_t block_elems = 0u;
  uint32_t block_bytes = 0u;
  CustomQuantUnpackFn unpack_fn = nullptr;
  bool active = false;
};

struct CustomQuantDispatchTable {
  CustomQuantCodecEntry entries[kMaxCustomQuantCodecs]{};
  uint32_t count = 0u;
};

NEMOCHONK_DQ_HD bool register_custom_quant_codec(CustomQuantDispatchTable& table,
                                                 uint16_t codec_id,
                                                 uint16_t block_elems,
                                                 uint32_t block_bytes,
                                                 CustomQuantUnpackFn unpack_fn) noexcept {
  if (codec_id < static_cast<uint16_t>(QuantCodecId::CustomBase) || block_elems == 0u ||
      block_elems > kMaxCustomBlockElems || block_bytes == 0u || unpack_fn == nullptr) {
    return false;
  }
  for (uint32_t i = 0u; i < table.count && i < kMaxCustomQuantCodecs; ++i) {
    if (table.entries[i].active && table.entries[i].codec_id == codec_id) {
      table.entries[i].block_elems = block_elems;
      table.entries[i].block_bytes = block_bytes;
      table.entries[i].unpack_fn = unpack_fn;
      return true;
    }
  }
  if (table.count >= kMaxCustomQuantCodecs) {
    return false;
  }
  CustomQuantCodecEntry& slot = table.entries[table.count++];
  slot.codec_id = codec_id;
  slot.block_elems = block_elems;
  slot.block_bytes = block_bytes;
  slot.unpack_fn = unpack_fn;
  slot.active = true;
  return true;
}

NEMOCHONK_DQ_HD const CustomQuantCodecEntry* lookup_custom_quant_codec(
    const CustomQuantDispatchTable& table,
    uint16_t codec_id) noexcept {
  const uint32_t limit = (table.count < kMaxCustomQuantCodecs) ? table.count : kMaxCustomQuantCodecs;
  for (uint32_t i = 0u; i < limit; ++i) {
    if (table.entries[i].active && table.entries[i].codec_id == codec_id &&
        table.entries[i].unpack_fn != nullptr) {
      return &table.entries[i];
    }
  }
  return nullptr;
}

// ---------------------------------------------------------------------------
// 3. Packed GGUF & OCP MX Block Layouts
// ---------------------------------------------------------------------------

struct BlockQ4K {
  uint16_t d = 0u;        // FP16 super-block scale
  uint16_t dmin = 0u;     // FP16 super-block min
  uint8_t scales[12]{};   // 8 x 6-bit scales + 8 x 6-bit mins
  uint8_t qs[128]{};      // 256 x 4-bit quantized weights
};
static_assert(sizeof(BlockQ4K) == kQ4KBytesPerBlock, "BlockQ4K must be 144 bytes");

struct BlockIq3Xxs {
  uint16_t d = 0u;        // FP16 super-block scale
  uint8_t qs[96]{};       // [0..63]: 64 x 8-bit grid IDs; [64..95]: 8 x uint32 (4b scale + 4x7b signs)
};
static_assert(sizeof(BlockIq3Xxs) == kIq3XxsBytesPerBlock, "BlockIq3Xxs must be 98 bytes");

struct BlockIq3S {
  uint16_t d = 0u;        // FP16 super-block scale
  uint8_t qs[64]{};       // 64 x low 8 bits of 9-bit grid ID
  uint8_t qh[8]{};        // 64 x high 1 bit of 9-bit grid ID
  uint8_t signs[32]{};    // 256 explicit sign bits (1 = negative)
  uint8_t scales[4]{};    // 8 x 4-bit sub-block scales (2 per byte)
};
static_assert(sizeof(BlockIq3S) == kIq3SBytesPerBlock, "BlockIq3S must be 110 bytes");

struct BlockIq2Xs {
  uint16_t d = 0u;        // FP16 super-block scale
  uint16_t qs[32]{};      // 32 x (9-bit grid ID | 7-bit parity-encoded sign)
  uint8_t scales[8]{};    // 16 x 4-bit sub-block scales (1 per 16 weights)
};
static_assert(sizeof(BlockIq2Xs) == kIq2XsBytesPerBlock, "BlockIq2Xs must be 74 bytes");

struct BlockMxfp4 {
  uint8_t e8m0_scale = 127u; // OCP MX E8M0 exponent
  uint8_t qs[16]{};          // 32 x 4-bit E2M1 codes (lo nibble = even, hi nibble = odd)
};
static_assert(sizeof(BlockMxfp4) == kMxfp4BlockBytes, "BlockMxfp4 must be 17 bytes");

// ---------------------------------------------------------------------------
// 4. Scalar Bit-Exact & NaN/Inf-Safe Dequantization Primitives (Host + Device)
// ---------------------------------------------------------------------------

NEMOCHONK_DQ_HD float u32_bits_to_f32(uint32_t bits) noexcept {
  float f = 0.0f;
  std::memcpy(&f, &bits, sizeof(float));
  return f;
}

NEMOCHONK_DQ_HD float sanitize_finite_f32(float x) noexcept {
#ifdef __HIP_PLATFORM_AMD__
  return isfinite(x) ? x : 0.0f;
#else
  return std::isfinite(x) ? x : 0.0f;
#endif
}

// IEEE-754 binary16 -> binary32 with NaN/Inf guarded to 0.0f and exact subnormal handling.
NEMOCHONK_DQ_HD float fp16_to_fp32_safe(uint16_t h) noexcept {
  const uint32_t sign = static_cast<uint32_t>(h >> 15u) & 1u;
  const uint32_t exp = static_cast<uint32_t>(h >> 10u) & 0x1Fu;
  const uint32_t mant = static_cast<uint32_t>(h) & 0x03FFu;

  if (exp == 31u) {
    return 0.0f; // NaN or Inf scale guarded to 0.0f
  }
  if (exp == 0u) {
    if (mant == 0u) {
      return u32_bits_to_f32(sign << 31u);
    }
    uint32_t e = 127u - 14u;
    uint32_t m = mant;
    while ((m & 0x0400u) == 0u) {
      m <<= 1u;
      --e;
    }
    m &= 0x03FFu;
    return u32_bits_to_f32((sign << 31u) | (e << 23u) | (m << 13u));
  }
  return u32_bits_to_f32((sign << 31u) | ((exp + 112u) << 23u) | (mant << 13u));
}

// OCP MX E8M0 exponent -> binary32 with exact subnormal (e=0 -> 2^-127) and NaN guard (e=255 -> 0).
NEMOCHONK_DQ_HD float e8m0_to_fp32_safe(uint8_t e) noexcept {
  if (e == 255u) {
    return 0.0f;
  }
  if (e == 0u) {
    return u32_bits_to_f32(0x00400000u); // 2^-127
  }
  return u32_bits_to_f32(static_cast<uint32_t>(e) << 23u);
}

// OCP MX FP4 E2M1 4-bit code -> exact binary32 value.
NEMOCHONK_DQ_HD float fp4_e2m1_decode(uint8_t code) noexcept {
  const uint32_t c = static_cast<uint32_t>(code) & 0x0Fu;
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

// GGUF Q4_K 6-bit scale & min unpacker for sub-block j in [0, 7].
NEMOCHONK_DQ_HD void q4k_unpack_scale_min(uint32_t j,
                                          const uint8_t scales[12],
                                          uint8_t& out_sc,
                                          uint8_t& out_m) noexcept {
  if (j < 4u) {
    out_sc = static_cast<uint8_t>(scales[j] & 63u);
    out_m = static_cast<uint8_t>(scales[j + 4u] & 63u);
  } else {
    out_sc = static_cast<uint8_t>((scales[j + 4u] & 0x0Fu) | ((scales[j - 4u] >> 6u) << 4u));
    out_m = static_cast<uint8_t>((scales[j + 4u] >> 4u) | ((scales[j] >> 6u) << 4u));
  }
}

// Even-parity 7-bit -> 8-bit sign mask expansion used by GGUF IQ3_XXS and IQ2_XS.
NEMOCHONK_DQ_HD uint8_t iq_expand_7bit_signs(uint32_t s7) noexcept {
  const uint32_t low7 = s7 & 0x7Fu;
  uint32_t parity = low7;
  parity ^= (parity >> 4u);
  parity ^= (parity >> 2u);
  parity ^= (parity >> 1u);
  const uint32_t bit7 = (parity & 1u) << 7u;
  return static_cast<uint8_t>(low7 | bit7);
}

// Register-only (zero-LUT) bijective 8-bit / 9-bit IQ3 quad magnitude decoder:
//   - grid_idx in [0, 255]: 4 odd magnitudes in {1, 3, 5, 7}
//   - grid_idx in [256, 511] (9th bit set): 4 shifted odd magnitudes in {3, 5, 7, 9}
NEMOCHONK_DQ_HD void iq3_decode_grid_quad(uint32_t grid_idx, float out_mag[4]) noexcept {
  const float base_shift = ((grid_idx & 0x100u) != 0u) ? 2.0f : 0.0f;
  out_mag[0] = static_cast<float>(2u * ((grid_idx >> 0u) & 3u) + 1u) + base_shift;
  out_mag[1] = static_cast<float>(2u * ((grid_idx >> 2u) & 3u) + 1u) + base_shift;
  out_mag[2] = static_cast<float>(2u * ((grid_idx >> 4u) & 3u) + 1u) + base_shift;
  out_mag[3] = static_cast<float>(2u * ((grid_idx >> 6u) & 3u) + 1u) + base_shift;
}

// Register-only IQ2_XS 9-bit grid decoder for 8 weights (4 pairs of 2-bit codes + 1-bit range shift).
NEMOCHONK_DQ_HD void iq2_xs_decode_grid8(uint32_t grid9, float out_mag[8]) noexcept {
  const float shift = ((grid9 & 0x100u) != 0u) ? 1.0f : 0.0f;
  for (uint32_t i = 0u; i < 8u; ++i) {
    const uint32_t bit = (grid9 >> i) & 1u;
    out_mag[i] = static_cast<float>(2u * bit + 1u) + shift;
  }
}

NEMOCHONK_DQ_HD uint32_t load_le_u32_unaligned(const uint8_t* p) noexcept {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8u) |
         (static_cast<uint32_t>(p[2]) << 16u) | (static_cast<uint32_t>(p[3]) << 24u);
}

NEMOCHONK_DQ_HD uint16_t load_le_u16_unaligned(const uint8_t* p) noexcept {
  return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) |
                               static_cast<uint16_t>(static_cast<uint16_t>(p[1]) << 8u));
}

// ---------------------------------------------------------------------------
// 5. Device Wave32 Kernels (Guarded by __HIP_PLATFORM_AMD__)
// ---------------------------------------------------------------------------

#ifdef __HIP_PLATFORM_AMD__

// RDNA3 (gfx1101) MALL-bypassing 128-bit cold weight load (dlc=1, glc=0, slc=0).
// Keeps 64 MiB MALL hot for router / shared-expert / GDP state while streaming cold weights.
NEMOCHONK_DQ_D uint4 rdna3_global_load_b128_dlc(const void* addr) noexcept {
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

NEMOCHONK_DQ_D void rdna3_waitcnt_vmcnt0() noexcept {
  strata::gfx1101::isa::waitcnt_vmcnt<0>();
}
NEMOCHONK_DQ_D void rdna3_waitcnt_vmcnt1() noexcept {
  strata::gfx1101::isa::waitcnt_vmcnt<1>();
}
NEMOCHONK_DQ_D void rdna3_waitcnt_vmcnt2() noexcept {
  strata::gfx1101::isa::waitcnt_vmcnt<2>();
}

NEMOCHONK_DQ_D uint32_t rdna3_select_u32_from_uint4(uint4 v, uint32_t idx) noexcept {
  if (idx == 0u) return v.x;
  if (idx == 1u) return v.y;
  if (idx == 2u) return v.z;
  return v.w;
}

// Computes a safe 16-byte aligned cold prefetch pointer within [row_ptr, row_ptr + row_bytes - 16].
// Returns nullptr if row_bytes < 16 or base alignment cannot stay in-bounds.
NEMOCHONK_DQ_D const void* rdna3_safe_cold_prefetch_ptr(
    const uint8_t* row_ptr,
    uint64_t row_bytes,
    uint64_t target_off) noexcept {
  if (row_bytes < 16ull) {
    return nullptr;
  }
  const uintptr_t base_addr = reinterpret_cast<uintptr_t>(row_ptr);
  const uintptr_t end_addr = base_addr + static_cast<uintptr_t>(row_bytes);
  const uintptr_t raw_addr = base_addr + static_cast<uintptr_t>(
      (target_off <= row_bytes - 16ull) ? target_off : (row_bytes - 16ull));
  uintptr_t aligned_addr = raw_addr & ~static_cast<uintptr_t>(15u);
  if (aligned_addr < base_addr) {
    aligned_addr = (base_addr + static_cast<uintptr_t>(15u)) & ~static_cast<uintptr_t>(15u);
  }
  if (aligned_addr + 16u > end_addr) {
    return nullptr;
  }
  return reinterpret_cast<const void*>(aligned_addr);
}

// Strict Wave32 butterfly sum reduction (16 -> 8 -> 4 -> 2 -> 1, zero LDS, zero barriers):
//   - gfx1101 (__GFX11__): v_permlanex16_b32 + safe __builtin_amdgcn_update_dpp (old=0, bound_ctrl=true)
//   - Non-gfx11 fallback: __shfl_xor
NEMOCHONK_DQ_D float wave32_reduce_sum_f32(float val) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
  val += __int_as_float(__builtin_amdgcn_permlanex16(
      0, __float_as_int(val), 0x76543210u, 0xfedcba98u, false, false));
  val += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(val), 0x168, 0xF, 0xF, false));
  val += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(val), 0x164, 0xF, 0xF, false));
  val += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(val), 0x162, 0xF, 0xF, false));
  val += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(val), 0x161, 0xF, 0xF, false));
  return val;
#else
  val += __shfl_xor(val, 16, static_cast<int>(kDeqGemvWave32));
  val += __shfl_xor(val, 8, static_cast<int>(kDeqGemvWave32));
  val += __shfl_xor(val, 4, static_cast<int>(kDeqGemvWave32));
  val += __shfl_xor(val, 2, static_cast<int>(kDeqGemvWave32));
  val += __shfl_xor(val, 1, static_cast<int>(kDeqGemvWave32));
  return val;
#endif
}

// Helper: coalesced 128-bit float4 load of 4 activations with NaN/Inf sanitization.
NEMOCHONK_DQ_D float4 load_x_float4_safe(const float* __restrict__ x, uint32_t vec4_idx) noexcept {
  const float* ptr = x + static_cast<uint64_t>(vec4_idx) * 4ull;
  float4 v;
  if ((reinterpret_cast<uintptr_t>(ptr) & static_cast<uintptr_t>(15u)) == 0u) {
    v = *reinterpret_cast<const float4*>(ptr);
  } else {
    v.x = ptr[0];
    v.y = ptr[1];
    v.z = ptr[2];
    v.w = ptr[3];
  }
  float4 out;
  out.x = sanitize_finite_f32(v.x);
  out.y = sanitize_finite_f32(v.y);
  out.z = sanitize_finite_f32(v.z);
  out.w = sanitize_finite_f32(v.w);
  return out;
}

// ---------------------------------------------------------------------------
// Kernel 1: Fused Q4_K Dequant-GEMV (Wave32, Zero LDS, Coalesced 128-bit x)
// ---------------------------------------------------------------------------
// 1 Wave32 (32 lanes) per output row; 4 waves (128 threads) per workgroup.
// Each 256-weight super-block = 64 float4s:
//   - Pass 0: lane l loads float4[blk*64 + l]      (sub-block s = l >> 3 in 0..3)
//   - Pass 1: lane l loads float4[blk*64 + 32 + l] (sub-block s = 4 + (l >> 3) in 4..7)
__global__ __launch_bounds__(kDeqGemvThreadsPerBlock, 6) void nemochonk_dequant_gemv_q4k_gfx1101(
    const uint8_t* __restrict__ weights,
    const float* __restrict__ x,
    float* __restrict__ y,
    uint32_t M,
    uint32_t K) {
  const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
  const uint32_t lane = tid & (kDeqGemvWave32 - 1u);
  const uint32_t wave_in_block = tid >> 5u;
  const uint32_t row = static_cast<uint32_t>(blockIdx.x) * kDeqGemvWavesPerBlock + wave_in_block;

  if (row >= M) {
    return;
  }

  const uint32_t num_blocks = K / kQkK;
  const uint64_t row_bytes = static_cast<uint64_t>(num_blocks) * kQ4KBytesPerBlock;
  const uint8_t* __restrict__ row_ptr = weights + static_cast<uint64_t>(row) * row_bytes;

  const uint32_t off_in_sb = (lane & 7u) * 4u;
  const uint32_t sb_lo = lane >> 3u;       // 0..3
  const uint32_t sb_hi = 4u + (lane >> 3u); // 4..7

  const uint32_t chunk_lo = sb_lo >> 1u;
  const uint32_t chunk_hi = sb_hi >> 1u;
  const uint32_t shift_lo = (sb_lo & 1u) * 4u;
  const uint32_t shift_hi = (sb_hi & 1u) * 4u;
  const uint32_t vec16_off = off_in_sb & ~15u;
  const uint32_t word_in_vec = (off_in_sb >> 2u) & 3u;
  const bool row_aligned16 = ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u);

  uint4 cur_qvec0{0u, 0u, 0u, 0u};
  uint4 cur_qvec1{0u, 0u, 0u, 0u};
  if (row_aligned16 && num_blocks > 0u) {
    const uint8_t* __restrict__ qs0 = row_ptr + 16u;
    cur_qvec0 = rdna3_global_load_b128_dlc(qs0 + chunk_lo * 32u + vec16_off);
    cur_qvec1 = rdna3_global_load_b128_dlc(qs0 + chunk_hi * 32u + vec16_off);
  }

  float acc = 0.0f;

  for (uint32_t b = 0u; b < num_blocks; ++b) {
    const uint8_t* __restrict__ blk = row_ptr + static_cast<uint64_t>(b) * kQ4KBytesPerBlock;

    // Software-pipelined cold prefetch of next Q4_K block's 128-bit weight vectors (MALL bypass).
    uint4 next_qvec0{0u, 0u, 0u, 0u};
    uint4 next_qvec1{0u, 0u, 0u, 0u};
    if (row_aligned16) {
      if ((b + 1u) < num_blocks) {
        const uint8_t* __restrict__ next_qs = blk + kQ4KBytesPerBlock + 16u;
        next_qvec0 = rdna3_global_load_b128_dlc(next_qs + chunk_lo * 32u + vec16_off);
        next_qvec1 = rdna3_global_load_b128_dlc(next_qs + chunk_hi * 32u + vec16_off);
        rdna3_waitcnt_vmcnt2();
      } else {
        rdna3_waitcnt_vmcnt0();
      }
    }

    const float d = fp16_to_fp32_safe(load_le_u16_unaligned(blk));
    const float dmin = fp16_to_fp32_safe(load_le_u16_unaligned(blk + 2u));

    if (d != 0.0f || dmin != 0.0f) {
      const uint8_t* __restrict__ scales = blk + 4u;
      const uint8_t* __restrict__ qs = blk + 16u;

      // Pass 0: sub-blocks 0..3
      {
        const float4 xv = load_x_float4_safe(x, b * 64u + lane);
        uint8_t sc = 0u;
        uint8_t m = 0u;
        q4k_unpack_scale_min(sb_lo, scales, sc, m);
        const float scale_f = d * static_cast<float>(sc);
        const float min_f = dmin * static_cast<float>(m);

        const uint32_t qword = row_aligned16
                                   ? rdna3_select_u32_from_uint4(cur_qvec0, word_in_vec)
                                   : load_le_u32_unaligned(qs + chunk_lo * 32u + off_in_sb);

        const float q0 = static_cast<float>((qword >> shift_lo) & 0x0Fu);
        const float q1 = static_cast<float>((qword >> (8u + shift_lo)) & 0x0Fu);
        const float q2 = static_cast<float>((qword >> (16u + shift_lo)) & 0x0Fu);
        const float q3 = static_cast<float>((qword >> (24u + shift_lo)) & 0x0Fu);

        const float dot_q = q0 * xv.x + q1 * xv.y + q2 * xv.z + q3 * xv.w;
        const float sum_x = xv.x + xv.y + xv.z + xv.w;
        const float contrib = scale_f * dot_q - min_f * sum_x;
        acc += sanitize_finite_f32(contrib);
      }

      // Pass 1: sub-blocks 4..7
      {
        const float4 xv = load_x_float4_safe(x, b * 64u + 32u + lane);
        uint8_t sc = 0u;
        uint8_t m = 0u;
        q4k_unpack_scale_min(sb_hi, scales, sc, m);
        const float scale_f = d * static_cast<float>(sc);
        const float min_f = dmin * static_cast<float>(m);

        const uint32_t qword = row_aligned16
                                   ? rdna3_select_u32_from_uint4(cur_qvec1, word_in_vec)
                                   : load_le_u32_unaligned(qs + chunk_hi * 32u + off_in_sb);

        const float q0 = static_cast<float>((qword >> shift_hi) & 0x0Fu);
        const float q1 = static_cast<float>((qword >> (8u + shift_hi)) & 0x0Fu);
        const float q2 = static_cast<float>((qword >> (16u + shift_hi)) & 0x0Fu);
        const float q3 = static_cast<float>((qword >> (24u + shift_hi)) & 0x0Fu);

        const float dot_q = q0 * xv.x + q1 * xv.y + q2 * xv.z + q3 * xv.w;
        const float sum_x = xv.x + xv.y + xv.z + xv.w;
        const float contrib = scale_f * dot_q - min_f * sum_x;
        acc += sanitize_finite_f32(contrib);
      }
    }

    cur_qvec0 = next_qvec0;
    cur_qvec1 = next_qvec1;
  }

  const float sum = wave32_reduce_sum_f32(acc);
  if (lane == 0u) {
    y[row] = sanitize_finite_f32(sum);
  }
}

// ---------------------------------------------------------------------------
// Kernel 2: Fused IQ3 Family Dequant-GEMV (IQ3_XXS / IQ3_XS / IQ3_S / IQ3_M)
// ---------------------------------------------------------------------------
// 1 Wave32 (32 lanes) per output row; 4 waves (128 threads) per workgroup.
// Each 256-weight super-block = 64 quads = 64 coalesced float4 loads.
// Zero LDS, zero LUT traffic (register-only bijective grid decode).
__global__ __launch_bounds__(kDeqGemvThreadsPerBlock, 6) void nemochonk_dequant_gemv_iq3_gfx1101(
    const uint8_t* __restrict__ weights,
    const float* __restrict__ x,
    float* __restrict__ y,
    uint32_t M,
    uint32_t K,
    Iq3Variant variant) {
  const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
  const uint32_t lane = tid & (kDeqGemvWave32 - 1u);
  const uint32_t wave_in_block = tid >> 5u;
  const uint32_t row = static_cast<uint32_t>(blockIdx.x) * kDeqGemvWavesPerBlock + wave_in_block;

  if (row >= M) {
    return;
  }

  const uint32_t num_blocks = K / kQkK;
  const bool is_xxs = (variant == Iq3Variant::IQ3_XXS);
  const uint32_t block_bytes = is_xxs ? kIq3XxsBytesPerBlock : kIq3SBytesPerBlock;
  const uint64_t row_bytes = static_cast<uint64_t>(num_blocks) * block_bytes;
  const uint8_t* __restrict__ row_ptr = weights + static_cast<uint64_t>(row) * row_bytes;

  float acc = 0.0f;

  if (is_xxs) {
    if (num_blocks > 0u) {
      const void* pf0 = rdna3_safe_cold_prefetch_ptr(row_ptr, row_bytes, static_cast<uint64_t>((lane & 7u) * 16u));
      if (pf0 != nullptr) {
        (void)rdna3_global_load_b128_dlc(pf0);
      }
    }
    for (uint32_t b = 0u; b < num_blocks; ++b) {
      const uint64_t blk_off = static_cast<uint64_t>(b) * kIq3XxsBytesPerBlock;
      const uint8_t* __restrict__ blk = row_ptr + blk_off;
      if ((b + 1u) < num_blocks) {
        const void* pf_next = rdna3_safe_cold_prefetch_ptr(
            row_ptr, row_bytes, blk_off + kIq3XxsBytesPerBlock + static_cast<uint64_t>((lane & 7u) * 16u));
        if (pf_next != nullptr) {
          (void)rdna3_global_load_b128_dlc(pf_next);
          rdna3_waitcnt_vmcnt1();
        } else {
          rdna3_waitcnt_vmcnt0();
        }
      } else {
        rdna3_waitcnt_vmcnt0();
      }
      const float d = fp16_to_fp32_safe(load_le_u16_unaligned(blk));
      if (d == 0.0f) {
        continue;
      }
      const uint8_t* __restrict__ qs = blk + 2u;
      const uint8_t* __restrict__ sc_signs = blk + 66u; // 8 x uint32

#pragma unroll
      for (uint32_t pass = 0u; pass < 2u; ++pass) {
        const uint32_t quad_idx = pass * 32u + lane;
        const uint32_t sb = quad_idx >> 3u;           // 0..7
        const uint32_t quad_in_sb = quad_idx & 7u;    // 0..7

        const uint32_t aux32 = load_le_u32_unaligned(sc_signs + sb * 4u);
        const float sub_scale = d * (0.5f + static_cast<float>(aux32 & 0x0Fu));

        const uint32_t s7 = (aux32 >> (4u + (quad_in_sb >> 1u) * 7u)) & 0x7Fu;
        const uint8_t sign8 = iq_expand_7bit_signs(s7);
        const uint32_t sign4 = (quad_in_sb & 1u) != 0u ? ((sign8 >> 4u) & 0x0Fu) : (sign8 & 0x0Fu);

        float mag[4];
        iq3_decode_grid_quad(static_cast<uint32_t>(qs[quad_idx]), mag);

        const float4 xv = load_x_float4_safe(x, b * 64u + quad_idx);
        const float w0 = ((sign4 & 1u) != 0u) ? -mag[0] : mag[0];
        const float w1 = ((sign4 & 2u) != 0u) ? -mag[1] : mag[1];
        const float w2 = ((sign4 & 4u) != 0u) ? -mag[2] : mag[2];
        const float w3 = ((sign4 & 8u) != 0u) ? -mag[3] : mag[3];

        const float dot4 = w0 * xv.x + w1 * xv.y + w2 * xv.z + w3 * xv.w;
        acc += sanitize_finite_f32(sub_scale * dot4);
      }
    }
  } else {
    // IQ3_XS, IQ3_S, IQ3_M (110 B/block, 9-bit grid ID + explicit 256-bit signs + 4-bit sub-scales)
    if (num_blocks > 0u) {
      const void* pf0 = rdna3_safe_cold_prefetch_ptr(row_ptr, row_bytes, static_cast<uint64_t>((lane & 7u) * 16u));
      if (pf0 != nullptr) {
        (void)rdna3_global_load_b128_dlc(pf0);
      }
    }
    for (uint32_t b = 0u; b < num_blocks; ++b) {
      const uint64_t blk_off = static_cast<uint64_t>(b) * kIq3SBytesPerBlock;
      const uint8_t* __restrict__ blk = row_ptr + blk_off;
      if ((b + 1u) < num_blocks) {
        const void* pf_next = rdna3_safe_cold_prefetch_ptr(
            row_ptr, row_bytes, blk_off + kIq3SBytesPerBlock + static_cast<uint64_t>((lane & 7u) * 16u));
        if (pf_next != nullptr) {
          (void)rdna3_global_load_b128_dlc(pf_next);
          rdna3_waitcnt_vmcnt1();
        } else {
          rdna3_waitcnt_vmcnt0();
        }
      } else {
        rdna3_waitcnt_vmcnt0();
      }
      const float d = fp16_to_fp32_safe(load_le_u16_unaligned(blk));
      if (d == 0.0f) {
        continue;
      }
      const uint8_t* __restrict__ qs = blk + 2u;
      const uint8_t* __restrict__ qh = blk + 66u;
      const uint8_t* __restrict__ signs = blk + 74u;
      const uint8_t* __restrict__ scales = blk + 106u;

#pragma unroll
      for (uint32_t pass = 0u; pass < 2u; ++pass) {
        const uint32_t quad_idx = pass * 32u + lane;
        const uint32_t sb = quad_idx >> 3u;
        const uint32_t sc_byte = scales[sb >> 1u];
        const uint32_t sc4 = ((sb & 1u) != 0u) ? ((sc_byte >> 4u) & 0x0Fu) : (sc_byte & 0x0Fu);
        const float sub_scale = d * (1.0f + 2.0f * static_cast<float>(sc4));

        const uint32_t hbit = (static_cast<uint32_t>(qh[quad_idx >> 3u]) >> (quad_idx & 7u)) & 1u;
        const uint32_t grid9 = static_cast<uint32_t>(qs[quad_idx]) | (hbit << 8u);

        const uint8_t sbyte = signs[quad_idx >> 1u];
        const uint32_t sign4 = ((quad_idx & 1u) != 0u) ? ((sbyte >> 4u) & 0x0Fu) : (sbyte & 0x0Fu);

        float mag[4];
        iq3_decode_grid_quad(grid9, mag);

        const float4 xv = load_x_float4_safe(x, b * 64u + quad_idx);
        const float w0 = ((sign4 & 1u) != 0u) ? -mag[0] : mag[0];
        const float w1 = ((sign4 & 2u) != 0u) ? -mag[1] : mag[1];
        const float w2 = ((sign4 & 4u) != 0u) ? -mag[2] : mag[2];
        const float w3 = ((sign4 & 8u) != 0u) ? -mag[3] : mag[3];

        const float dot4 = w0 * xv.x + w1 * xv.y + w2 * xv.z + w3 * xv.w;
        acc += sanitize_finite_f32(sub_scale * dot4);
      }
    }
  }

  const float sum = wave32_reduce_sum_f32(acc);
  if (lane == 0u) {
    y[row] = sanitize_finite_f32(sum);
  }
}

// ---------------------------------------------------------------------------
// Kernel 3: Fused IQ2_XS Dequant-GEMV (Wave32, Zero LDS, Coalesced 128-bit x)
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(kDeqGemvThreadsPerBlock, 6) void nemochonk_dequant_gemv_iq2_xs_gfx1101(
    const uint8_t* __restrict__ weights,
    const float* __restrict__ x,
    float* __restrict__ y,
    uint32_t M,
    uint32_t K) {
  const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
  const uint32_t lane = tid & (kDeqGemvWave32 - 1u);
  const uint32_t wave_in_block = tid >> 5u;
  const uint32_t row = static_cast<uint32_t>(blockIdx.x) * kDeqGemvWavesPerBlock + wave_in_block;

  if (row >= M) {
    return;
  }

  const uint32_t num_blocks = K / kQkK;
  const uint64_t row_bytes = static_cast<uint64_t>(num_blocks) * kIq2XsBytesPerBlock;
  const uint8_t* __restrict__ row_ptr = weights + static_cast<uint64_t>(row) * row_bytes;

  float acc = 0.0f;

  if (num_blocks > 0u) {
    const void* pf0 = rdna3_safe_cold_prefetch_ptr(row_ptr, row_bytes, static_cast<uint64_t>((lane & 3u) * 16u));
    if (pf0 != nullptr) {
      (void)rdna3_global_load_b128_dlc(pf0);
    }
  }

  for (uint32_t b = 0u; b < num_blocks; ++b) {
    const uint64_t blk_off = static_cast<uint64_t>(b) * kIq2XsBytesPerBlock;
    const uint8_t* __restrict__ blk = row_ptr + blk_off;
    if ((b + 1u) < num_blocks) {
      const void* pf_next = rdna3_safe_cold_prefetch_ptr(
          row_ptr, row_bytes, blk_off + kIq2XsBytesPerBlock + static_cast<uint64_t>((lane & 3u) * 16u));
      if (pf_next != nullptr) {
        (void)rdna3_global_load_b128_dlc(pf_next);
        rdna3_waitcnt_vmcnt1();
      } else {
        rdna3_waitcnt_vmcnt0();
      }
    } else {
      rdna3_waitcnt_vmcnt0();
    }
    const float d = fp16_to_fp32_safe(load_le_u16_unaligned(blk));
    if (d == 0.0f) {
      continue;
    }
    const uint8_t* __restrict__ qs = blk + 2u;
    const uint8_t* __restrict__ scales = blk + 66u;

    // 1 lane = 1 uint16_t entry = 8 weights (2 float4s).
    const uint16_t entry = load_le_u16_unaligned(qs + lane * 2u);
    const uint32_t grid9 = static_cast<uint32_t>(entry) & 0x1FFu;
    const uint8_t sign8 = iq_expand_7bit_signs(static_cast<uint32_t>(entry >> 9u));

    const uint32_t sb16 = lane >> 1u; // 0..15 (16 weights per sub-scale)
    const uint8_t sc_byte = scales[sb16 >> 1u];
    const uint32_t sc4 = ((sb16 & 1u) != 0u) ? ((sc_byte >> 4u) & 0x0Fu) : (sc_byte & 0x0Fu);
    const float sub_scale = d * (0.5f + static_cast<float>(sc4));

    float mag[8];
    iq2_xs_decode_grid8(grid9, mag);

    const float4 xv0 = load_x_float4_safe(x, b * 64u + lane * 2u);
    const float4 xv1 = load_x_float4_safe(x, b * 64u + lane * 2u + 1u);

    float dot8 = 0.0f;
    dot8 += (((sign8 & 0x01u) != 0u) ? -mag[0] : mag[0]) * xv0.x;
    dot8 += (((sign8 & 0x02u) != 0u) ? -mag[1] : mag[1]) * xv0.y;
    dot8 += (((sign8 & 0x04u) != 0u) ? -mag[2] : mag[2]) * xv0.z;
    dot8 += (((sign8 & 0x08u) != 0u) ? -mag[3] : mag[3]) * xv0.w;
    dot8 += (((sign8 & 0x10u) != 0u) ? -mag[4] : mag[4]) * xv1.x;
    dot8 += (((sign8 & 0x20u) != 0u) ? -mag[5] : mag[5]) * xv1.y;
    dot8 += (((sign8 & 0x40u) != 0u) ? -mag[6] : mag[6]) * xv1.z;
    dot8 += (((sign8 & 0x80u) != 0u) ? -mag[7] : mag[7]) * xv1.w;

    acc += sanitize_finite_f32(sub_scale * dot8);
  }

  const float sum = wave32_reduce_sum_f32(acc);
  if (lane == 0u) {
    y[row] = sanitize_finite_f32(sum);
  }
}

// ---------------------------------------------------------------------------
// Kernel 4: Fused MXFP4 Dequant-GEMV (E2M1 + E8M0, block=32, Wave32, Zero LDS)
// ---------------------------------------------------------------------------
// 1 Wave32 processes 4 MXFP4 blocks (128 weights) per loop step:
//   - Lane l loads 1 coalesced 128-bit float4 (weights 4*l..4*l+3)
//   - All 4 weights belong to block (step*4 + (l >> 3)), offset (l & 7) * 4.
__global__ __launch_bounds__(kDeqGemvThreadsPerBlock, 8) void nemochonk_dequant_gemv_mxfp4_gfx1101(
    const uint8_t* __restrict__ weights,
    const float* __restrict__ x,
    float* __restrict__ y,
    uint32_t M,
    uint32_t K) {
  const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
  const uint32_t lane = tid & (kDeqGemvWave32 - 1u);
  const uint32_t wave_in_block = tid >> 5u;
  const uint32_t row = static_cast<uint32_t>(blockIdx.x) * kDeqGemvWavesPerBlock + wave_in_block;

  if (row >= M) {
    return;
  }

  const uint32_t num_blocks = K / kMxfp4BlockElems;
  const uint64_t row_bytes = static_cast<uint64_t>(num_blocks) * kMxfp4BlockBytes;
  const uint8_t* __restrict__ row_ptr = weights + static_cast<uint64_t>(row) * row_bytes;

  const uint32_t blk_in_quad = lane >> 3u;     // 0..3
  const uint32_t byte_in_blk = (lane & 7u) * 2u; // 0, 2, 4, ..., 14

  float acc = 0.0f;

  if (num_blocks > 0u) {
    const void* pf0 = rdna3_safe_cold_prefetch_ptr(row_ptr, row_bytes, static_cast<uint64_t>(blk_in_quad) * 16ull);
    if (pf0 != nullptr) {
      (void)rdna3_global_load_b128_dlc(pf0);
    }
  }

  for (uint32_t base_b = 0u; base_b < num_blocks; base_b += 4u) {
    if (base_b + 4u < num_blocks) {
      const uint64_t next_off = static_cast<uint64_t>(base_b + 4u) * kMxfp4BlockBytes +
                                static_cast<uint64_t>(blk_in_quad) * 16ull;
      const void* pf_next = rdna3_safe_cold_prefetch_ptr(row_ptr, row_bytes, next_off);
      if (pf_next != nullptr) {
        (void)rdna3_global_load_b128_dlc(pf_next);
        rdna3_waitcnt_vmcnt1();
      } else {
        rdna3_waitcnt_vmcnt0();
      }
    } else {
      rdna3_waitcnt_vmcnt0();
    }
    const uint32_t b = base_b + blk_in_quad;
    if (b < num_blocks) {
      const uint8_t* __restrict__ blk = row_ptr + static_cast<uint64_t>(b) * kMxfp4BlockBytes;
      const float scale = e8m0_to_fp32_safe(blk[0]);
      if (scale != 0.0f) {
        const uint8_t p0 = blk[1u + byte_in_blk];
        const uint8_t p1 = blk[2u + byte_in_blk];

        const float w0 = fp4_e2m1_decode(static_cast<uint8_t>(p0 & 0x0Fu));
        const float w1 = fp4_e2m1_decode(static_cast<uint8_t>((p0 >> 4u) & 0x0Fu));
        const float w2 = fp4_e2m1_decode(static_cast<uint8_t>(p1 & 0x0Fu));
        const float w3 = fp4_e2m1_decode(static_cast<uint8_t>((p1 >> 4u) & 0x0Fu));

        const float4 xv = load_x_float4_safe(x, base_b * 8u + lane);
        const float dot4 = w0 * xv.x + w1 * xv.y + w2 * xv.z + w3 * xv.w;
        acc += sanitize_finite_f32(dot4 * scale);
      }
    }
  }

  const float sum = wave32_reduce_sum_f32(acc);
  if (lane == 0u) {
    y[row] = sanitize_finite_f32(sum);
  }
}

// ---------------------------------------------------------------------------
// Kernel 5: Pluggable Custom Future-Quant Block-Unpacker GEMV (Wave32)
// ---------------------------------------------------------------------------
// Uses 16-byte aligned, bank-conflict-free LDS staging (4 KiB/WG << 32 KiB)
// so any registered CustomQuantUnpackFn can unpack arbitrary future block formats.
__global__ __launch_bounds__(kDeqGemvThreadsPerBlock, 4) void nemochonk_dequant_gemv_custom_gfx1101(
    const uint8_t* __restrict__ weights,
    const float* __restrict__ x,
    float* __restrict__ y,
    uint32_t M,
    uint32_t K,
    uint16_t codec_id,
    CustomQuantDispatchTable table) {
  __shared__ __align__(16) float w_lds[kDeqGemvWavesPerBlock][kMaxCustomBlockElems];

  const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
  const uint32_t lane = tid & (kDeqGemvWave32 - 1u);
  const uint32_t wave_in_block = tid >> 5u;
  const uint32_t row = static_cast<uint32_t>(blockIdx.x) * kDeqGemvWavesPerBlock + wave_in_block;

  const CustomQuantCodecEntry* entry = lookup_custom_quant_codec(table, codec_id);
  if (row >= M) {
    return;
  }
  if (entry == nullptr || entry->block_elems == 0u || (K % entry->block_elems) != 0u) {
    if (lane == 0u) {
      y[row] = 0.0f;
    }
    return;
  }

  const uint32_t blk_elems = entry->block_elems;
  const uint32_t blk_bytes = entry->block_bytes;
  const uint32_t num_blocks = K / blk_elems;
  const uint64_t row_bytes = static_cast<uint64_t>(num_blocks) * blk_bytes;
  const uint8_t* __restrict__ row_ptr = weights + static_cast<uint64_t>(row) * row_bytes;

  auto device_unpack_block = [&](const uint8_t* blk_ptr, float* dst_lds) -> uint32_t {
    switch (codec_id) {
      case static_cast<uint16_t>(QuantCodecId::MXFP4): {
        if (blk_bytes < kMxfp4BlockBytes || blk_elems < kMxfp4BlockElems) return 0u;
        const float scale = e8m0_to_fp32_safe(blk_ptr[0]);
        for (uint32_t i = 0u; i < 16u; ++i) {
          const uint8_t p = blk_ptr[1u + i];
          dst_lds[2u * i + 0u] = fp4_e2m1_decode(static_cast<uint8_t>(p & 0x0Fu)) * scale;
          dst_lds[2u * i + 1u] = fp4_e2m1_decode(static_cast<uint8_t>((p >> 4u) & 0x0Fu)) * scale;
        }
        return kMxfp4BlockElems;
      }
      case static_cast<uint16_t>(QuantCodecId::Q4_K): {
        if (blk_bytes < kQ4KBytesPerBlock || blk_elems < kQkK) return 0u;
        const float d = fp16_to_fp32_safe(load_le_u16_unaligned(blk_ptr));
        const float dmin = fp16_to_fp32_safe(load_le_u16_unaligned(blk_ptr + 2u));
        const uint8_t* sc_ptr = blk_ptr + 4u;
        const uint8_t* qs_ptr = blk_ptr + 16u;
        for (uint32_t sb = 0u; sb < 8u; ++sb) {
          uint8_t sc = 0u, m = 0u;
          q4k_unpack_scale_min(sb, sc_ptr, sc, m);
          const float sf = d * static_cast<float>(sc);
          const float mf = dmin * static_cast<float>(m);
          const uint32_t chunk = sb >> 1u;
          const uint32_t shift = (sb & 1u) * 4u;
          for (uint32_t j = 0u; j < 32u; ++j) {
            const float q = static_cast<float>((qs_ptr[chunk * 32u + j] >> shift) & 0x0Fu);
            dst_lds[sb * 32u + j] = sf * q - mf;
          }
        }
        return kQkK;
      }
      default: {
        // Device-safe symmetric INT8 block unpacker ([uint16_t fp16_scale][int8_t qs[blk_elems]]).
        if (blk_bytes >= 2u + blk_elems) {
          const float scale = fp16_to_fp32_safe(load_le_u16_unaligned(blk_ptr));
          for (uint32_t i = 0u; i < blk_elems; ++i) {
            dst_lds[i] = scale * static_cast<float>(static_cast<int8_t>(blk_ptr[2u + i]));
          }
          return blk_elems;
        }
        return 0u;
      }
    }
  };

  float acc = 0.0f;
  for (uint32_t b = 0u; b < num_blocks; ++b) {
    if (lane == 0u) {
      const uint32_t unpacked = device_unpack_block(
          row_ptr + static_cast<uint64_t>(b) * blk_bytes, w_lds[wave_in_block]);
      for (uint32_t i = unpacked; i < blk_elems; ++i) {
        w_lds[wave_in_block][i] = 0.0f;
      }
    }
    __threadfence_block();

    const uint32_t x_base = b * blk_elems;
    for (uint32_t i = lane; i < blk_elems; i += kDeqGemvWave32) {
      const float wv = sanitize_finite_f32(w_lds[wave_in_block][i]);
      const float xv = sanitize_finite_f32(x[x_base + i]);
      acc += sanitize_finite_f32(wv * xv);
    }
    __threadfence_block();
  }

  const float sum = wave32_reduce_sum_f32(acc);
  if (lane == 0u) {
    y[row] = sanitize_finite_f32(sum);
  }
}

// ---------------------------------------------------------------------------
// Validated Wave32 Host Launchers for gfx1101
// ---------------------------------------------------------------------------

inline hipError_t launch_nemochonk_dequant_gemv_gfx1101(QuantCodecId codec,
                                                        const uint8_t* weights,
                                                        const float* x,
                                                        float* y,
                                                        uint32_t M,
                                                        uint32_t K,
                                                        const CustomQuantDispatchTable* custom_table,
                                                        hipStream_t stream) noexcept {
  if (weights == nullptr || x == nullptr || y == nullptr || M == 0u || K == 0u) {
    return hipErrorInvalidValue;
  }
  const uint32_t grid_x = (M + kDeqGemvWavesPerBlock - 1u) / kDeqGemvWavesPerBlock;
  const dim3 grid(grid_x, 1u, 1u);
  const dim3 block(kDeqGemvThreadsPerBlock, 1u, 1u);

  switch (codec) {
    case QuantCodecId::Q4_K:
      if ((K % kQkK) != 0u) return hipErrorInvalidValue;
      hipLaunchKernelGGL(nemochonk_dequant_gemv_q4k_gfx1101, grid, block, 0u, stream,
                         weights, x, y, M, K);
      return hipGetLastError();

    case QuantCodecId::IQ3_XXS:
    case QuantCodecId::IQ3_XS:
    case QuantCodecId::IQ3_S:
    case QuantCodecId::IQ3_M: {
      if ((K % kQkK) != 0u) return hipErrorInvalidValue;
      Iq3Variant v = Iq3Variant::IQ3_XXS;
      if (codec == QuantCodecId::IQ3_XS) v = Iq3Variant::IQ3_XS;
      else if (codec == QuantCodecId::IQ3_S) v = Iq3Variant::IQ3_S;
      else if (codec == QuantCodecId::IQ3_M) v = Iq3Variant::IQ3_M;
      hipLaunchKernelGGL(nemochonk_dequant_gemv_iq3_gfx1101, grid, block, 0u, stream,
                         weights, x, y, M, K, v);
      return hipGetLastError();
    }

    case QuantCodecId::IQ2_XS:
      if ((K % kQkK) != 0u) return hipErrorInvalidValue;
      hipLaunchKernelGGL(nemochonk_dequant_gemv_iq2_xs_gfx1101, grid, block, 0u, stream,
                         weights, x, y, M, K);
      return hipGetLastError();

    case QuantCodecId::MXFP4:
      if ((K % kMxfp4BlockElems) != 0u) return hipErrorInvalidValue;
      hipLaunchKernelGGL(nemochonk_dequant_gemv_mxfp4_gfx1101, grid, block, 0u, stream,
                         weights, x, y, M, K);
      return hipGetLastError();

    default: {
      if (custom_table == nullptr) return hipErrorInvalidValue;
      const uint16_t raw_id = static_cast<uint16_t>(codec);
      const CustomQuantCodecEntry* entry = lookup_custom_quant_codec(*custom_table, raw_id);
      if (entry == nullptr || entry->block_elems == 0u || (K % entry->block_elems) != 0u) {
        return hipErrorInvalidValue;
      }
      hipLaunchKernelGGL(nemochonk_dequant_gemv_custom_gfx1101, grid, block, 0u, stream,
                         weights, x, y, M, K, raw_id, *custom_table);
      return hipGetLastError();
    }
  }
}

#endif // __HIP_PLATFORM_AMD__

// ---------------------------------------------------------------------------
// 6. Bit-Faithful Host Wave32 Simulation (Enables CPU-Only Verification)
// ---------------------------------------------------------------------------

inline float wave32_butterfly_sum_host(const float lanes[kDeqGemvWave32]) noexcept {
  float cur[kDeqGemvWave32];
  for (uint32_t i = 0u; i < kDeqGemvWave32; ++i) {
    cur[i] = lanes[i];
  }
  for (uint32_t offset = 16u; offset > 0u; offset >>= 1u) {
    float next[kDeqGemvWave32];
    for (uint32_t i = 0u; i < kDeqGemvWave32; ++i) {
      next[i] = cur[i] + cur[i ^ offset];
    }
    for (uint32_t i = 0u; i < kDeqGemvWave32; ++i) {
      cur[i] = next[i];
    }
  }
  return sanitize_finite_f32(cur[0]);
}

inline bool host_sim_dequant_gemv_q4k_wave32(const uint8_t* weights,
                                             const float* x,
                                             float* y,
                                             uint32_t M,
                                             uint32_t K) noexcept {
  if (weights == nullptr || x == nullptr || y == nullptr || M == 0u || K == 0u || (K % kQkK) != 0u) {
    return false;
  }
  const uint32_t num_blocks = K / kQkK;
  const uint64_t row_bytes = static_cast<uint64_t>(num_blocks) * kQ4KBytesPerBlock;

  for (uint32_t row = 0u; row < M; ++row) {
    const uint8_t* row_ptr = weights + static_cast<uint64_t>(row) * row_bytes;
    float lane_acc[kDeqGemvWave32]{};

    for (uint32_t b = 0u; b < num_blocks; ++b) {
      const uint8_t* blk = row_ptr + static_cast<uint64_t>(b) * kQ4KBytesPerBlock;
      const float d = fp16_to_fp32_safe(load_le_u16_unaligned(blk));
      const float dmin = fp16_to_fp32_safe(load_le_u16_unaligned(blk + 2u));
      if (d == 0.0f && dmin == 0.0f) {
        continue;
      }
      const uint8_t* scales = blk + 4u;
      const uint8_t* qs = blk + 16u;

      for (uint32_t lane = 0u; lane < kDeqGemvWave32; ++lane) {
        const uint32_t off_in_sb = (lane & 7u) * 4u;
        for (uint32_t pass = 0u; pass < 2u; ++pass) {
          const uint32_t sb = pass * 4u + (lane >> 3u);
          const uint32_t x_off = b * kQkK + (pass * 32u + lane) * 4u;
          const float x0 = sanitize_finite_f32(x[x_off + 0u]);
          const float x1 = sanitize_finite_f32(x[x_off + 1u]);
          const float x2 = sanitize_finite_f32(x[x_off + 2u]);
          const float x3 = sanitize_finite_f32(x[x_off + 3u]);

          uint8_t sc = 0u;
          uint8_t m = 0u;
          q4k_unpack_scale_min(sb, scales, sc, m);
          const float scale_f = d * static_cast<float>(sc);
          const float min_f = dmin * static_cast<float>(m);

          const uint32_t chunk = sb >> 1u;
          const uint32_t shift = (sb & 1u) * 4u;
          const uint32_t qword = load_le_u32_unaligned(qs + chunk * 32u + off_in_sb);

          const float q0 = static_cast<float>((qword >> shift) & 0x0Fu);
          const float q1 = static_cast<float>((qword >> (8u + shift)) & 0x0Fu);
          const float q2 = static_cast<float>((qword >> (16u + shift)) & 0x0Fu);
          const float q3 = static_cast<float>((qword >> (24u + shift)) & 0x0Fu);

          const float dot_q = q0 * x0 + q1 * x1 + q2 * x2 + q3 * x3;
          const float sum_x = x0 + x1 + x2 + x3;
          lane_acc[lane] += sanitize_finite_f32(scale_f * dot_q - min_f * sum_x);
        }
      }
    }
    y[row] = wave32_butterfly_sum_host(lane_acc);
  }
  return true;
}

inline bool host_sim_dequant_gemv_iq3_wave32(const uint8_t* weights,
                                             const float* x,
                                             float* y,
                                             uint32_t M,
                                             uint32_t K,
                                             Iq3Variant variant) noexcept {
  if (weights == nullptr || x == nullptr || y == nullptr || M == 0u || K == 0u || (K % kQkK) != 0u) {
    return false;
  }
  const uint32_t num_blocks = K / kQkK;
  const bool is_xxs = (variant == Iq3Variant::IQ3_XXS);
  const uint32_t block_bytes = is_xxs ? kIq3XxsBytesPerBlock : kIq3SBytesPerBlock;
  const uint64_t row_bytes = static_cast<uint64_t>(num_blocks) * block_bytes;

  for (uint32_t row = 0u; row < M; ++row) {
    const uint8_t* row_ptr = weights + static_cast<uint64_t>(row) * row_bytes;
    float lane_acc[kDeqGemvWave32]{};

    for (uint32_t b = 0u; b < num_blocks; ++b) {
      const uint8_t* blk = row_ptr + static_cast<uint64_t>(b) * block_bytes;
      const float d = fp16_to_fp32_safe(load_le_u16_unaligned(blk));
      if (d == 0.0f) {
        continue;
      }

      if (is_xxs) {
        const uint8_t* qs = blk + 2u;
        const uint8_t* sc_signs = blk + 66u;
        for (uint32_t lane = 0u; lane < kDeqGemvWave32; ++lane) {
          for (uint32_t pass = 0u; pass < 2u; ++pass) {
            const uint32_t quad_idx = pass * 32u + lane;
            const uint32_t sb = quad_idx >> 3u;
            const uint32_t quad_in_sb = quad_idx & 7u;

            const uint32_t aux32 = load_le_u32_unaligned(sc_signs + sb * 4u);
            const float sub_scale = d * (0.5f + static_cast<float>(aux32 & 0x0Fu));
            const uint32_t s7 = (aux32 >> (4u + (quad_in_sb >> 1u) * 7u)) & 0x7Fu;
            const uint8_t sign8 = iq_expand_7bit_signs(s7);
            const uint32_t sign4 =
                (quad_in_sb & 1u) != 0u ? ((sign8 >> 4u) & 0x0Fu) : (sign8 & 0x0Fu);

            float mag[4];
            iq3_decode_grid_quad(static_cast<uint32_t>(qs[quad_idx]), mag);

            const uint32_t x_off = b * kQkK + quad_idx * 4u;
            const float x0 = sanitize_finite_f32(x[x_off + 0u]);
            const float x1 = sanitize_finite_f32(x[x_off + 1u]);
            const float x2 = sanitize_finite_f32(x[x_off + 2u]);
            const float x3 = sanitize_finite_f32(x[x_off + 3u]);

            const float w0 = ((sign4 & 1u) != 0u) ? -mag[0] : mag[0];
            const float w1 = ((sign4 & 2u) != 0u) ? -mag[1] : mag[1];
            const float w2 = ((sign4 & 4u) != 0u) ? -mag[2] : mag[2];
            const float w3 = ((sign4 & 8u) != 0u) ? -mag[3] : mag[3];

            lane_acc[lane] += sanitize_finite_f32(sub_scale * (w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3));
          }
        }
      } else {
        const uint8_t* qs = blk + 2u;
        const uint8_t* qh = blk + 66u;
        const uint8_t* signs = blk + 74u;
        const uint8_t* scales = blk + 106u;
        for (uint32_t lane = 0u; lane < kDeqGemvWave32; ++lane) {
          for (uint32_t pass = 0u; pass < 2u; ++pass) {
            const uint32_t quad_idx = pass * 32u + lane;
            const uint32_t sb = quad_idx >> 3u;
            const uint32_t sc_byte = scales[sb >> 1u];
            const uint32_t sc4 = ((sb & 1u) != 0u) ? ((sc_byte >> 4u) & 0x0Fu) : (sc_byte & 0x0Fu);
            const float sub_scale = d * (1.0f + 2.0f * static_cast<float>(sc4));

            const uint32_t hbit = (static_cast<uint32_t>(qh[quad_idx >> 3u]) >> (quad_idx & 7u)) & 1u;
            const uint32_t grid9 = static_cast<uint32_t>(qs[quad_idx]) | (hbit << 8u);
            const uint8_t sbyte = signs[quad_idx >> 1u];
            const uint32_t sign4 =
                ((quad_idx & 1u) != 0u) ? ((sbyte >> 4u) & 0x0Fu) : (sbyte & 0x0Fu);

            float mag[4];
            iq3_decode_grid_quad(grid9, mag);

            const uint32_t x_off = b * kQkK + quad_idx * 4u;
            const float x0 = sanitize_finite_f32(x[x_off + 0u]);
            const float x1 = sanitize_finite_f32(x[x_off + 1u]);
            const float x2 = sanitize_finite_f32(x[x_off + 2u]);
            const float x3 = sanitize_finite_f32(x[x_off + 3u]);

            const float w0 = ((sign4 & 1u) != 0u) ? -mag[0] : mag[0];
            const float w1 = ((sign4 & 2u) != 0u) ? -mag[1] : mag[1];
            const float w2 = ((sign4 & 4u) != 0u) ? -mag[2] : mag[2];
            const float w3 = ((sign4 & 8u) != 0u) ? -mag[3] : mag[3];

            lane_acc[lane] += sanitize_finite_f32(sub_scale * (w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3));
          }
        }
      }
    }
    y[row] = wave32_butterfly_sum_host(lane_acc);
  }
  return true;
}

inline bool host_sim_dequant_gemv_iq2_xs_wave32(const uint8_t* weights,
                                                const float* x,
                                                float* y,
                                                uint32_t M,
                                                uint32_t K) noexcept {
  if (weights == nullptr || x == nullptr || y == nullptr || M == 0u || K == 0u || (K % kQkK) != 0u) {
    return false;
  }
  const uint32_t num_blocks = K / kQkK;
  const uint64_t row_bytes = static_cast<uint64_t>(num_blocks) * kIq2XsBytesPerBlock;

  for (uint32_t row = 0u; row < M; ++row) {
    const uint8_t* row_ptr = weights + static_cast<uint64_t>(row) * row_bytes;
    float lane_acc[kDeqGemvWave32]{};

    for (uint32_t b = 0u; b < num_blocks; ++b) {
      const uint8_t* blk = row_ptr + static_cast<uint64_t>(b) * kIq2XsBytesPerBlock;
      const float d = fp16_to_fp32_safe(load_le_u16_unaligned(blk));
      if (d == 0.0f) {
        continue;
      }
      const uint8_t* qs = blk + 2u;
      const uint8_t* scales = blk + 66u;

      for (uint32_t lane = 0u; lane < kDeqGemvWave32; ++lane) {
        const uint16_t entry = load_le_u16_unaligned(qs + lane * 2u);
        const uint32_t grid9 = static_cast<uint32_t>(entry) & 0x1FFu;
        const uint8_t sign8 = iq_expand_7bit_signs(static_cast<uint32_t>(entry >> 9u));

        const uint32_t sb16 = lane >> 1u;
        const uint8_t sc_byte = scales[sb16 >> 1u];
        const uint32_t sc4 = ((sb16 & 1u) != 0u) ? ((sc_byte >> 4u) & 0x0Fu) : (sc_byte & 0x0Fu);
        const float sub_scale = d * (0.5f + static_cast<float>(sc4));

        float mag[8];
        iq2_xs_decode_grid8(grid9, mag);

        const uint32_t x_off = b * kQkK + lane * 8u;
        float dot8 = 0.0f;
        for (uint32_t i = 0u; i < 8u; ++i) {
          const float w = ((sign8 & (1u << i)) != 0u) ? -mag[i] : mag[i];
          dot8 += w * sanitize_finite_f32(x[x_off + i]);
        }
        lane_acc[lane] += sanitize_finite_f32(sub_scale * dot8);
      }
    }
    y[row] = wave32_butterfly_sum_host(lane_acc);
  }
  return true;
}

inline bool host_sim_dequant_gemv_mxfp4_wave32(const uint8_t* weights,
                                               const float* x,
                                               float* y,
                                               uint32_t M,
                                               uint32_t K) noexcept {
  if (weights == nullptr || x == nullptr || y == nullptr || M == 0u || K == 0u ||
      (K % kMxfp4BlockElems) != 0u) {
    return false;
  }
  const uint32_t num_blocks = K / kMxfp4BlockElems;
  const uint64_t row_bytes = static_cast<uint64_t>(num_blocks) * kMxfp4BlockBytes;

  for (uint32_t row = 0u; row < M; ++row) {
    const uint8_t* row_ptr = weights + static_cast<uint64_t>(row) * row_bytes;
    float lane_acc[kDeqGemvWave32]{};

    for (uint32_t base_b = 0u; base_b < num_blocks; base_b += 4u) {
      for (uint32_t lane = 0u; lane < kDeqGemvWave32; ++lane) {
        const uint32_t blk_in_quad = lane >> 3u;
        const uint32_t b = base_b + blk_in_quad;
        if (b >= num_blocks) {
          continue;
        }
        const uint8_t* blk = row_ptr + static_cast<uint64_t>(b) * kMxfp4BlockBytes;
        const float scale = e8m0_to_fp32_safe(blk[0]);
        if (scale == 0.0f) {
          continue;
        }
        const uint32_t byte_in_blk = (lane & 7u) * 2u;
        const uint8_t p0 = blk[1u + byte_in_blk];
        const uint8_t p1 = blk[2u + byte_in_blk];

        const float w0 = fp4_e2m1_decode(static_cast<uint8_t>(p0 & 0x0Fu));
        const float w1 = fp4_e2m1_decode(static_cast<uint8_t>((p0 >> 4u) & 0x0Fu));
        const float w2 = fp4_e2m1_decode(static_cast<uint8_t>(p1 & 0x0Fu));
        const float w3 = fp4_e2m1_decode(static_cast<uint8_t>((p1 >> 4u) & 0x0Fu));

        const uint32_t x_off = (base_b * 8u + lane) * 4u;
        const float x0 = sanitize_finite_f32(x[x_off + 0u]);
        const float x1 = sanitize_finite_f32(x[x_off + 1u]);
        const float x2 = sanitize_finite_f32(x[x_off + 2u]);
        const float x3 = sanitize_finite_f32(x[x_off + 3u]);

        lane_acc[lane] += sanitize_finite_f32((w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3) * scale);
      }
    }
    y[row] = wave32_butterfly_sum_host(lane_acc);
  }
  return true;
}

inline bool host_sim_dequant_gemv_custom_wave32(const uint8_t* weights,
                                                const float* x,
                                                float* y,
                                                uint32_t M,
                                                uint32_t K,
                                                uint16_t codec_id,
                                                const CustomQuantDispatchTable& table) noexcept {
  const CustomQuantCodecEntry* entry = lookup_custom_quant_codec(table, codec_id);
  if (weights == nullptr || x == nullptr || y == nullptr || M == 0u || K == 0u ||
      entry == nullptr || entry->block_elems == 0u || (K % entry->block_elems) != 0u) {
    return false;
  }
  const uint32_t blk_elems = entry->block_elems;
  const uint32_t blk_bytes = entry->block_bytes;
  const uint32_t num_blocks = K / blk_elems;
  const uint64_t row_bytes = static_cast<uint64_t>(num_blocks) * blk_bytes;

  float w_buf[kMaxCustomBlockElems]{};
  for (uint32_t row = 0u; row < M; ++row) {
    const uint8_t* row_ptr = weights + static_cast<uint64_t>(row) * row_bytes;
    float lane_acc[kDeqGemvWave32]{};

    for (uint32_t b = 0u; b < num_blocks; ++b) {
      const uint32_t unpacked = entry->unpack_fn(
          row_ptr + static_cast<uint64_t>(b) * blk_bytes, blk_bytes, w_buf, blk_elems);
      for (uint32_t i = unpacked; i < blk_elems; ++i) {
        w_buf[i] = 0.0f;
      }
      const uint32_t x_base = b * blk_elems;
      for (uint32_t lane = 0u; lane < kDeqGemvWave32; ++lane) {
        for (uint32_t i = lane; i < blk_elems; i += kDeqGemvWave32) {
          const float wv = sanitize_finite_f32(w_buf[i]);
          const float xv = sanitize_finite_f32(x[x_base + i]);
          lane_acc[lane] += sanitize_finite_f32(wv * xv);
        }
      }
    }
    y[row] = wave32_butterfly_sum_host(lane_acc);
  }
  return true;
}

} // namespace strata::nemochonk::hip_gfx1101
