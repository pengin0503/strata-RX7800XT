#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__x86_64__) && !defined(_WIN32) && defined(GLIMMER_HAVE_X86_64_ASM)
extern "C" {
void glimmer_asm_qknorm_heads_f32_avx512(
    float* qk,
    const float* weight,
    std::size_t n_heads,
    std::size_t head_dim,
    float eps);

void glimmer_asm_gated_attn_sigmoid_mul_f32_avx512(
    const float* attn,
    const float* gate,
    float* out,
    std::size_t n);

void glimmer_asm_swa_ring_kv_copy_f16_avx512(
    const std::uint16_t* src_kv,
    std::uint16_t* ring_buf,
    std::size_t slot_idx,
    std::size_t kv_dim);
}
#endif

namespace strata::glimmer::x86_asm512_p17 {

inline void qknorm_heads_f32_scalar(
    float* qk,
    const float* weight,
    std::size_t n_heads,
    std::size_t head_dim,
    float eps) noexcept {
  if (n_heads == 0 || head_dim == 0) {
    return;
  }
  const float inv_dim = 1.0f / static_cast<float>(head_dim);
  for (std::size_t h = 0; h < n_heads; ++h) {
    float* x = qk + h * head_dim;
    float sum_sq = 0.0f;
    for (std::size_t i = 0; i < head_dim; ++i) {
      sum_sq += x[i] * x[i];
    }
    const float mean_sq = sum_sq * inv_dim;
    const float inv_rms = 1.0f / std::sqrt(mean_sq + eps);
    for (std::size_t i = 0; i < head_dim; ++i) {
      x[i] = x[i] * inv_rms * weight[i];
    }
  }
}

inline void gated_attn_sigmoid_mul_f32_scalar(
    const float* attn,
    const float* gate,
    float* out,
    std::size_t n) noexcept {
  for (std::size_t i = 0; i < n; ++i) {
    out[i] = attn[i] / (1.0f + std::exp(-gate[i]));
  }
}

inline void swa_ring_kv_copy_f16_scalar(
    const std::uint16_t* src_kv,
    std::uint16_t* ring_buf,
    std::size_t slot_idx,
    std::size_t kv_dim) noexcept {
  if (kv_dim == 0) {
    return;
  }
  std::uint16_t* dst = ring_buf + slot_idx * kv_dim;
  std::memcpy(dst, src_kv, kv_dim * sizeof(std::uint16_t));
}

}  // namespace strata::glimmer::x86_asm512_p17
