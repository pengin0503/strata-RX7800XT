// src/q4lite/q4_hc.hpp - see q4_hc.cu
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace strata::q4lite::gpu {

// the fused read supports hc = 4, D = 2048, rank = 256, K = hc * D (Qwen4-35B-A3B) and 1..16 tokens
bool hc_fused_ok(int hc, int D, int rank, int K, int N);

// Resolve per-forward HC runtime env flags once (STRATA_Q4_HC_WAVE32_FUSE, STRATA_Q4_D_HC) so callers can pass
// env_flags into hc_read_fused / hc_read_fused_f with zero hot-path std::getenv() or cudaGetDevice() calls.
uint32_t hc_resolve_env_flags();

// N tokens.  h [N][hc*D] -> x [N][D] (mixed input), raw [N][hc] (inject weights, when q_inj != null), through packed S8_K matrices (q int8 + ep fp32 scales).
// scratch: hn [N][hc*D], rot [N][hc*D], t [N][rank].  Same math as hc_norm + fwht128 + down GEMV + hc_down_act + fwht128 + up GEMV + hc_mix + inject GEMV.
// When xr != nullptr and (D & 127) == 0, fuses trailing xr = fwht128(x) bit-identically into the up+mix kernel (eliminating a separate fwht128 launch + VRAM read).
void hc_read_fused(const float* h, const float* norm_w, const int8_t* q_down, const float* e_down, const int8_t* q_up, const float* e_up, const int8_t* q_inj, const float* e_inj, int hc, int D, int rank,
                   float eps, int N, float* hn, float* rot, float* t, float* raw, float* x, cudaStream_t s, float* xr = nullptr, uint32_t env_flags = 0);

// one token, the same read over the FILE form of the three S8_K matrices (262-byte superblocks): cards without packed copies (STRATA_Q4_D_S8F=1); w_inj may be null (the final mixer).
// When xr != nullptr and (D & 127) == 0, fuses trailing xr = fwht128(x) bit-identically into the up+mix kernel.
void hc_read_fused_f(const float* h, const float* norm_w, const uint8_t* w_down, const uint8_t* w_up, const uint8_t* w_inj, int hc, int D, int rank, float eps, float* hn, float* rot, float* t, float* raw,
                     float* x, cudaStream_t s, float* xr = nullptr, uint32_t env_flags = 0);

}  // namespace strata::q4lite::gpu
