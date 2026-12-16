#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels {

struct HeadScreen2BitHandle;

/// Returns true when STRATA_HEAD_SCREEN_2BIT=1 and the active device supports Wave32/Warp32 screening.
bool head_screen_2bit_enabled();

/// Build a 2-bit Lloyd-Max vocabulary screen on the GPU (group=64, 576 B/row = 136.4 MiB for 248320x2048)
/// from host Q6_K raw bytes, retaining a device-accessible pointer `d_q6k_exact` (e.g. mapped pinned host
/// or VRAM) for exact Top-256 Q6_K rescoring.
HeadScreen2BitHandle* head_screen_2bit_create(const void* h_q6k_raw, const void* d_q6k_exact,
                                              int n_in, int n_out);

void head_screen_2bit_destroy(HeadScreen2BitHandle* h);
size_t head_screen_2bit_bytes(const HeadScreen2BitHandle* h);

/// Execute 3-stage 2-bit screen + exact Q6_K Top-256 rescore + argmax for 1 <= T <= 8 tokens.
/// Writes exact argmax token IDs into `out_tokens[0..T-1]` and updates `nonfinite_flags` if non-null.
bool head_screen_2bit_argmax(HeadScreen2BitHandle* h, const float* x_f32, const void* x_q8_1,
                             int T, int32_t* out_tokens, void* stream,
                             uint32_t* nonfinite_flags = nullptr, int nf_blocks = 0);

}  // namespace strata::kernels
