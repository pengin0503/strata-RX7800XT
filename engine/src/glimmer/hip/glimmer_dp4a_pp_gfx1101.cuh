#pragma once
// RDNA3 (gfx1101) Wave32 HIP adaptation of upstream CUDA DP4A prefill/decode primitives (v0.2.38 b697e922).
// Uses RDNA3 native __builtin_amdgcn_sudot4 (v_dot4_i32_iu8) on gfx11+ and __builtin_amdgcn_sdot4 on gfx10.3+,
// with bit-exact host C++20 fallback for hardware-free verification.

#include <cstdint>

namespace strata::glimmer::hip_dp4a {

inline constexpr int kWaveSize = 32;

#if defined(__HIPCC__)
__device__ __forceinline__
#else
inline
#endif
int32_t dot4_i8(int32_t a, int32_t b, int32_t acc) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
#if (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) ||      defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1200__) ||      defined(__gfx1201__)) && __has_builtin(__builtin_amdgcn_sudot4)
  return __builtin_amdgcn_sudot4(true, a, true, b, acc, false);
#elif (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__)) && __has_builtin(__builtin_amdgcn_sdot4)
  return __builtin_amdgcn_sdot4(a, b, acc, false);
#else
  const uint32_t ua = static_cast<uint32_t>(a);
  const uint32_t ub = static_cast<uint32_t>(b);
  uint32_t sum = static_cast<uint32_t>(acc);
  for (int i = 0; i < 4; ++i) {
    const int32_t sa = static_cast<int8_t>((ua >> (i * 8)) & 0xFFu);
    const int32_t sb = static_cast<int8_t>((ub >> (i * 8)) & 0xFFu);
    sum += static_cast<uint32_t>(sa * sb);
  }
  return static_cast<int32_t>(sum);
#endif
#else
  const uint32_t ua = static_cast<uint32_t>(a);
  const uint32_t ub = static_cast<uint32_t>(b);
  uint32_t sum = static_cast<uint32_t>(acc);
  for (int i = 0; i < 4; ++i) {
    const int32_t sa = static_cast<int8_t>((ua >> (i * 8)) & 0xFFu);
    const int32_t sb = static_cast<int8_t>((ub >> (i * 8)) & 0xFFu);
    sum += static_cast<uint32_t>(sa * sb);
  }
  return static_cast<int32_t>(sum);
#endif
}

/// Pack 4 signed int8 lanes into a single 32-bit word for DP4A dot products.
#if defined(__HIPCC__)
__device__ __host__ __forceinline__
#else
inline
#endif
int32_t pack4_i8(int8_t b0, int8_t b1, int8_t b2, int8_t b3) noexcept {
  const uint32_t u =
      (static_cast<uint32_t>(static_cast<uint8_t>(b0))) |
      (static_cast<uint32_t>(static_cast<uint8_t>(b1)) << 8) |
      (static_cast<uint32_t>(static_cast<uint8_t>(b2)) << 16) |
      (static_cast<uint32_t>(static_cast<uint8_t>(b3)) << 24);
  return static_cast<int32_t>(u);
}

/// Checked 2D prefill tile grid calculation preventing int32 overflow on long contexts (up to 512K).
inline bool compute_dp4a_prefill_grid(int64_t rows_out, int64_t tokens, int64_t tile_n, int64_t tile_m,
                                      uint32_t& gx, uint32_t& gy) noexcept {
  if (rows_out <= 0 || tokens <= 0 || tile_n <= 0 || tile_m <= 0) return false;
  const int64_t nx = 1 + (rows_out - 1) / tile_n;
  const int64_t ny = 1 + (tokens - 1) / tile_m;
  if (nx <= 0 || ny <= 0 || nx > 0x7FFFFFFFLL || ny > 65535LL) return false;
  gx = static_cast<uint32_t>(nx);
  gy = static_cast<uint32_t>(ny);
  return true;
}

}  // namespace strata::glimmer::hip_dp4a
