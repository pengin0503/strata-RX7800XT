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

/// Create a lightweight 2-bit screen handle sharing `parent`'s exact Q6_K pointer (and either
/// borrowing `parent`'s 2-bit weights when `d_vocab_map == nullptr` for 0 extra weight VRAM,
/// or GPU-gathering a pruned `n_sub`-row subset when `d_vocab_map != nullptr`).
/// `top_k` selects the Stage-2/3 rescore shortlist width (clamped to {64, 128, 256}).
HeadScreen2BitHandle* head_screen_2bit_create_view(const HeadScreen2BitHandle* parent,
                                                   const int32_t* d_vocab_map,
                                                   int n_sub, int top_k, void* stream = nullptr);

/// Execute 3-stage 2-bit screen + Q6_K candidate rescore + argmax for 1 <= T <= 8 tokens.
/// Writes the shortlist winner, not a guaranteed full-vocabulary argmax; nonfinite flags
/// cover the rescored candidates only. Optional host route is populated on successful submission.
bool head_screen_2bit_argmax(HeadScreen2BitHandle* h, const float* x_f32, const void* x_q8_1,
                             int T, int32_t* out_tokens, void* stream,
                             uint32_t* nonfinite_flags = nullptr, int nf_blocks = 0, uint8_t* route = nullptr);

/// Execute 3-stage 2-bit screen + exact Q6_K rescore + descending Top-16 extraction for 1 <= T <= 8 tokens
/// (DFlash2 draft head path: writes exact Q6_K logits to `out_val[T][16]` and full token IDs to `out_tok[T][16]`).
bool head_screen_2bit_topk16(HeadScreen2BitHandle* h, const void* x_q8_1, int T,
                             float* out_val, int32_t* out_tok, void* stream);

}  // namespace strata::kernels
