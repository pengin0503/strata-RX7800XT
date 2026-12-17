#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels {

struct HeadScreen2BitHandle;

/// Returns true when STRATA_HEAD_SCREEN_2BIT=1.
bool head_screen_2bit_enabled();

/// Build a 2-bit Lloyd-Max vocabulary screen on the GPU (group=64, 576 B/row = 136.4 MiB for 248320x2048)
/// from host Q6_K raw bytes, retaining a device-accessible pointer `d_q6k_exact` (e.g. mapped pinned host
/// or VRAM) for Q6_K rescoring of a 256/512-candidate approximate shortlist.
HeadScreen2BitHandle* head_screen_2bit_create(const void* h_q6k_raw, const void* d_q6k_exact,
                                              int n_in, int n_out, bool swift_iq3 = false);

void head_screen_2bit_destroy(HeadScreen2BitHandle* h);
size_t head_screen_2bit_bytes(const HeadScreen2BitHandle* h);

/// Execute 3-stage 2-bit screen + Q6_K candidate rescore + argmax for 1 <= T <= 8 tokens.
/// Writes the shortlist winner, not a guaranteed full-vocabulary argmax; nonfinite flags
/// cover the rescored candidates only. Optional host route is populated on successful submission.
bool head_screen_2bit_argmax(HeadScreen2BitHandle* h, const float* x_f32, const void* x_q8_1,
                             int T, int32_t* out_tokens, void* stream,
                             uint32_t* nonfinite_flags = nullptr, int nf_blocks = 0, uint8_t* route = nullptr);

}  // namespace strata::kernels
