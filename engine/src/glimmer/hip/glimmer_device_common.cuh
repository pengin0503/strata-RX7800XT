#pragma once
// ============================================================================
// Muse Glimmer 1.5 30B — Shared HIP/GFX1101 Device Primitives (SSOT)
//
// Consolidates duplicated Wave32 reductions, FP16/BF16 bit converters,
// align-safe LE loads, SWAR 4-byte sign negation (Lean 4 Theorem 70),
// RDNA3 sudot4_{ss,su}, and Q4_K scale/min unpacking across
// engine/src/glimmer/hip/*.hip.
//
// DO NOT copy-paste these primitives into individual glimmer/hip/*.hip files;
// #include "glimmer_device_common.cuh" instead (docs/MODEL_DEDUP_ARCHITECTURE.md).
// ============================================================================

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cstdint>

namespace strata::glimmer::hip_common {

// ----------------------------------------------------------------------------
// Wave32 reductions (gfx1101 permlanex16 + DPP suffix scan + lane 0 broadcast)
// ----------------------------------------------------------------------------
__device__ __forceinline__ float wave32_sum(float v) {
#if defined(__HIP_PLATFORM_AMD__) && defined(__gfx1101__)
  v += __int_as_float(__builtin_amdgcn_permlanex16(
      __float_as_int(v), __float_as_int(v), 0x76543210u, 0xfedcba98u, false, false));
  v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x108, 0xf, 0xf, true));
  v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x104, 0xf, 0xf, true));
  v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x102, 0xf, 0xf, true));
  v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x101, 0xf, 0xf, true));
  v = __shfl(v, 0, 32);
#else
#pragma unroll
  for (int o = 16; o >= 1; o >>= 1) {
    v += __shfl_xor(v, o, 32);
  }
#endif
  return v;
}

__device__ __forceinline__ float wave32_max(float v) {
#if defined(__HIP_PLATFORM_AMD__) && defined(__gfx1101__)
  v = fmaxf(v, __int_as_float(__builtin_amdgcn_permlanex16(
                   __float_as_int(v), __float_as_int(v), 0x76543210u, 0xfedcba98u, false, false)));
  constexpr int kNegInf = static_cast<int>(0xff800000u);
  v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(kNegInf, __float_as_int(v), 0x108, 0xf, 0xf, false)));
  v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(kNegInf, __float_as_int(v), 0x104, 0xf, 0xf, false)));
  v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(kNegInf, __float_as_int(v), 0x102, 0xf, 0xf, false)));
  v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(kNegInf, __float_as_int(v), 0x101, 0xf, 0xf, false)));
  v = __shfl(v, 0, 32);
#else
#pragma unroll
  for (int o = 16; o >= 1; o >>= 1) {
    v = fmaxf(v, __shfl_xor(v, o, 32));
  }
#endif
  return v;
}

// ----------------------------------------------------------------------------
// 16xFP16 WMMA fragment load from 16-byte aligned LDS (two uint4 loads)
// ----------------------------------------------------------------------------
using gfx_half16_t = _Float16 __attribute__((ext_vector_type(16)));

__device__ __forceinline__ gfx_half16_t load_half16_lds(const _Float16* src) {
  union {
    gfx_half16_t h;
    uint4 u[2];
  } tmp;
  const uint4* q = reinterpret_cast<const uint4*>(src);
  tmp.u[0] = q[0];
  tmp.u[1] = q[1];
  return tmp.h;
}

// ----------------------------------------------------------------------------
// Align-safe & fast aligned little-endian loads
// ----------------------------------------------------------------------------
__device__ __forceinline__ uint16_t ld_u16_unaligned(const uint8_t* p) {
  return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8U);
}

__device__ __forceinline__ uint32_t ld_u32_unaligned(const uint8_t* p) {
  return static_cast<uint32_t>(p[0]) |
         (static_cast<uint32_t>(p[1]) << 8U) |
         (static_cast<uint32_t>(p[2]) << 16U) |
         (static_cast<uint32_t>(p[3]) << 24U);
}

__device__ __forceinline__ uint16_t fast_ld_u16(const uint8_t* p) {
  return *reinterpret_cast<const uint16_t*>(p);
}

__device__ __forceinline__ uint32_t fast_ld_u32_align2(const uint8_t* p) {
  const uint16_t lo = *reinterpret_cast<const uint16_t*>(p);
  const uint16_t hi = *reinterpret_cast<const uint16_t*>(p + 2);
  return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16U);
}

__device__ __forceinline__ uint32_t fast_ld_u32_align4(const uint8_t* p) {
  return *reinterpret_cast<const uint32_t*>(p);
}

// ----------------------------------------------------------------------------
// FP16 / BF16 bit converters
// ----------------------------------------------------------------------------
__device__ __forceinline__ float f16_bits_to_f32(uint16_t h) {
  __half hh;
  __builtin_memcpy(&hh, &h, sizeof(h));
  return __half2float(hh);
}

__device__ __forceinline__ uint16_t f32_to_f16_bits(float v) {
  __half hh = __float2half(v);
  uint16_t bits = 0U;
  __builtin_memcpy(&bits, &hh, sizeof(bits));
  return bits;
}

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
  return __uint_as_float(static_cast<uint32_t>(b) << 16U);
}

// ----------------------------------------------------------------------------
// Q4_K scale/min unpacker
// ----------------------------------------------------------------------------
__device__ __forceinline__ void get_scale_min_k4_dev(
    int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
  if (j < 4) {
    d = q[j] & 63U;
    m = q[j + 4] & 63U;
  } else {
    d = (q[j + 4] & 0x0FU) | ((q[j - 4] >> 6U) << 4U);
    m = (q[j + 4] >> 4U) | ((q[j] >> 6U) << 4U);
  }
}

// ----------------------------------------------------------------------------
// Lean 4 Theorem 70: 3-op branchless SWAR 4-byte 2's complement sign negate
// (Valid for iq3xxs_grid entries where every byte >= 1 -> zero inter-byte carry)
// ----------------------------------------------------------------------------
__device__ __forceinline__ int32_t swar_sign_negate_i8x4(uint32_t g, uint32_t s4) {
  const uint32_t ones = (s4 * 0x00204081U) & 0x01010101U;
  const uint32_t mask = ones * 0xFFU;
  return static_cast<int32_t>((g ^ mask) + ones);
}

// ----------------------------------------------------------------------------
// RDNA3 v_dot4_i32_i8 / v_dot4_i32_iu8 intrinsics with portable fallback
// ----------------------------------------------------------------------------
__device__ __forceinline__ int32_t rdna3_sudot4_su(int32_t a_signed, uint32_t b_unsigned, int32_t acc) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__GFX11__) || defined(__gfx1101__) || defined(__gfx1100__) || defined(__gfx1102__) || defined(__gfx1103__))
  return __builtin_amdgcn_sudot4(true, a_signed, false, static_cast<int32_t>(b_unsigned), acc, false);
#else
  int32_t s = acc;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int8_t av = static_cast<int8_t>((a_signed >> (i * 8)) & 0xFF);
    const uint8_t bv = static_cast<uint8_t>((b_unsigned >> (i * 8)) & 0xFF);
    s += static_cast<int32_t>(av) * static_cast<int32_t>(bv);
  }
  return s;
#endif
}

__device__ __forceinline__ int32_t rdna3_sudot4_ss(int32_t a_signed, int32_t b_signed, int32_t acc) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__GFX11__) || defined(__gfx1101__) || defined(__gfx1100__) || defined(__gfx1102__) || defined(__gfx1103__))
  return __builtin_amdgcn_sudot4(true, a_signed, true, b_signed, acc, false);
#else
  int32_t s = acc;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int8_t av = static_cast<int8_t>((a_signed >> (i * 8)) & 0xFF);
    const int8_t bv = static_cast<int8_t>((b_signed >> (i * 8)) & 0xFF);
    s += static_cast<int32_t>(av) * static_cast<int32_t>(bv);
  }
  return s;
#endif
}


// Wave s11p68: canonical non-temporal load & RDNA3 fdot2 primitives.
template <bool NT, typename T>
__device__ __forceinline__ T nt_ld(const T* p) {
#if defined(__HIP_DEVICE_COMPILE__)
  if constexpr (NT) {
    return __builtin_nontemporal_load(p);
  }
#endif
  return *p;
}

using f16x2_v = _Float16 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float rdna3_fdot2_u32(uint32_t a_h2, uint32_t b_h2, float acc) {
  f16x2_v va, vb;
  __builtin_memcpy(&va, &a_h2, 4);
  __builtin_memcpy(&vb, &b_h2, 4);
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__GFX11__) || defined(__gfx1101__))
  return __builtin_amdgcn_fdot2(va, vb, acc, false);
#else
  return acc + static_cast<float>(va[0]) * static_cast<float>(vb[0]) +
               static_cast<float>(va[1]) * static_cast<float>(vb[1]);
#endif
}

}  // namespace strata::glimmer::hip_common

// A negative global capacity selects the pinned 64-token sink + 2048-token
// recent ring. Only the native 2-bit command stream passes this sentinel.
__device__ __forceinline__ int glimmer_global_store_slot(int pos, int cap) {
  return cap < 0 && pos >= 64 ? 64 + ((pos - 64) & 2047) : pos;
}
