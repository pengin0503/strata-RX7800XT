// include/strata/prefill/kernels.hpp - plan v0.3 P5: the element-wise and stateful kernels of a prompt chunk.
//
// T tokens at a time, all row-major with the token as the slow index.  The arithmetic mirrors the per-token native
// kernels (the decode path), batched; where a step is a recurrence in time (the GDN conv and state, the PLE conv)
// the kernel walks the chunk's tokens in order inside one launch.
#pragma once
#include "strata/prefill/qsa_rope_layout.hpp"

#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/rope_scaling.hpp"
#include "strata/prefill/gdn_gram.hpp"

#include <cstddef>
#include <cstdint>

namespace strata::prefill {

// ---- hyper-connection (n_embd 2560, hc 4, hc_lr 320)
/// xn[t, c*2560 + d] = R[t,c,d] * rsqrt(mean_d R[t,c,:]^2 + eps) * w_norm[c*2560 + d]; also its BF16 image.
/// `xn16_lo` (null: none) takes bf16(x - xn16): W.xn16 + W.xn16_lo is the product with ~16 mantissa bits of x.
void gr_norm(const float* R, const float* w_norm, float eps, float* xn, uint16_t* xn16, int64_t T, void* stream,
             uint16_t* xn16_lo = nullptr, bool f16img = false);
/// F-1: gr_norm without its FP32 output: the row scales rs[t*4 + c] and the BF16 image; gr_mix_r then reads R.
void gr_norm_rs(const float* R, const float* w_norm, float eps, float* rs, uint16_t* xn16, int64_t T, void* stream,
                uint16_t* xn16_lo = nullptr, int64_t ldx = 0, bool f16img = false);   // ldx: xn16's token stride (0 = 10240)
/// gr_mix with xn recomputed from R, rs and w_norm exactly as gr_norm computes it (the same bits).
void gr_mix_r(const float* R, const float* rs, const float* w_norm, const float* gated, float* mixed, uint16_t* mixed16,
              int64_t T, void* stream, uint16_t* mixed_h = nullptr, uint16_t* mixed16_lo = nullptr);
#if defined(STRATA_USE_HIP) && defined(__linux__)
/// E-9 FP16 projections: virtual residual h[t,c,d] + e[t,d]; both inputs remain live until mix.
void draft_hc_norm(const float* h, const float* e, const float* w, float eps,
                   float* rs, uint16_t* xn16, int64_t T, void* stream);
void draft_hc_mix(const float* h, const float* e, const float* rs, const float* w,
                  const float* gated, uint16_t* mixed_h, int64_t T, void* stream);
#endif
/// F-2: gr_write, then gr_norm_rs of the next half (its norm weights) over the rows just written - the same bits as
/// the two calls, without reading R back.
/// S23 (opt-in STRATA_HC_UPMIX=1): the up projection (lo16 x w_up^T, BF16, FP32 accumulate) with gr_mix_r as its
/// epilogue - `gated` is never written.  gfx11 and CUDA sm_80+; false (nothing launched) elsewhere.
bool gr_upmix(const uint16_t* lo16, const uint16_t* w_up, const float* R, const float* rs, const float* w_norm,
              float* mixed, uint16_t* mixed16, uint16_t* mixed_h, int64_t T, void* stream);
#if defined(STRATA_USE_HIP) && defined(__linux__)
/// Like gr_upmix for an already verified Swift HC Up planar matrix. This
/// preserves S23's activation mode and K order, not a vendor GEMM's order.
/// Restricted to gfx1101 and the Swift shape. False means no launch.
bool gr_upmix_exact_q8(const uint16_t* lo16, const uint8_t* planar, const float* R, const float* rs, const float* w_norm,
                       float* mixed, uint16_t* mixed16, uint16_t* mixed_h, int64_t T, void* stream);
#endif
void gr_write_norm_rs(float* R, const float* bo, const float* inj, int64_t inj_ld, const float* w_norm_next, float eps,
                      float* rs, uint16_t* xn16, int64_t T, void* stream, uint16_t* xn16_lo = nullptr,
                      int64_t ldx = 0, bool f16img = false);
/// S23 (STRATA_CVEC_FUSE=1): gr_write, then the control vector (v_l = layer l's direction row, *s_l its scale,
/// *on the request flag, mode 0 project / 1 add; cvec_kernel's arithmetic), then gr_norm_rs with the next half's
/// norm - one pass over R, the same bits as the three kernels.
void gr_write_cvec_norm_rs(float* R, const float* bo, const float* inj, int64_t inj_ld, const float* v_l,
                           const float* s_l, const int* on, int mode, const float* w_norm_next, float eps, float* rs,
                           uint16_t* xn16, int64_t T, void* stream, uint16_t* xn16_lo = nullptr, int64_t ldx = 0, bool f16img = false);
/// lo16[t, k] = bf16(silu(lo[t, k] / hc))
void gr_silu(const float* lo, uint16_t* lo16, int64_t T, void* stream, uint16_t* lo16_lo = nullptr);
/// The BF16-weight GEMMs' activation image (gr_* kernels, to_bf16) in FP16 instead of BF16, on the current device.
void set_act_f16(bool on);
/// STRATA_F16_RANGE: count what the activation images convert to FP16 on this device (hf_sat): the largest |value| and
/// how many were beyond 65504 or NaN.  f16_range_read returns them (and resets when asked); false if the device
/// refused the copy.
void set_f16_range(bool on);
bool f16_range_read(float& max_abs, unsigned long long& over, bool reset);
/// mixed[t, d] = mean_c xn[t, c, d] * sigmoid(gated[t, c, d]); FP32, BF16 and FP16 (either image may be null).
void gr_mix(const float* xn, const float* gated, float* mixed, uint16_t* mixed16, int64_t T, void* stream,
            uint16_t* mixed_h = nullptr, uint16_t* mixed16_lo = nullptr);
/// R[t, c, d] += bo[t, d] * 2 sigmoid(inj[t, c] / hc)   (inj has row stride inj_ld)
void gr_write(float* R, const float* bo, const float* inj, int64_t inj_ld, int64_t T, void* stream);
/// R[t, c, :] = e[t, :] for all four streams (the embedding broadcast).
void gr_broadcast(const float* e, float* R, int64_t T, void* stream);

// ---- GDN (state 128, 4 taps; head counts and channels follow kCompiledGeometry)
/// gate[t,h] = softplus(ab[t,h] + dt[h]) * ssm_a[h];  beta[t,h] = sigmoid(ab[t, HV + h])  (ab: [T, 2 * HV])
void gdn_gates(const float* ab, const float* dt, const float* ssm_a, float* gate, float* beta, int64_t T, void* stream);
/// The 4-tap causal conv + SiLU over the chunk (history [C][3] in, updated to the chunk's last three inputs), then
/// the L2 norm of the q and k heads of every token.  h: [T, C].
void gdn_conv(float* history, const float* qkv, const float* conv_w, float* h, int64_t T, float eps, void* stream);
#if defined(STRATA_USE_HIP) && defined(__linux__)
// A positive result owns gates, history and all FP32 convolution outputs;
// control or declined means no kernel was enqueued.
GdnOnceRoute gdn_conv_fp32_bundle(const char* flag, float* history, const float* qkv, const float* conv_w,
                                   float* h, int64_t T, float eps, GdnGateWork job, void* stream);
/// HIP parity entry point: launch only the eligible gfx1101 register-L2 kernel and history update.
/// A false result means no launch. Production additionally requires the explicit opt-in and CONVL2=1.
bool gdn_conv_reg_l2(float* history, const float* qkv, const float* conv_w, float* h, int64_t T, float eps, void* stream);
#endif
/// The recurrence over the chunk, state in registers; y16[t] = rmsnorm(o) * gamma * sigmoid(z) in FP16 (what the
/// out projection reads); y is FP32 scratch.
void gdn_recurrence(float* state, const float* h, const float* gate, const float* beta, const float* z,
                    const float* gamma, float eps, float* y, uint16_t* y16, int64_t T, void* stream,
                    int64_t ld16 = 0);   // ld16: y16's row stride (0 = 6144; S23 STRATA_PF_PAD pads it)
/// The kernels behind gdn_recurrence, for the parity test: 0 = the column-split kernels + the norm kernel (or the
/// one-block-per-head kernel under STRATA_GDN_REC_HEADS), 1 = four lanes per column (no barrier per token) + the grid-stride norm, 2 = the
/// one-block-per-head kernel (its fused norm rounds differently).  0 and 1 give the same bits.  On HIP, 0 and 1 run the opt-in
/// chunked WMMA recurrence instead (gfx11, STRATA_GDN_CHUNKED=1, 64 tokens and more: other bits, see docs/AMD_HIP.md).
/// SYCL only: 6 = the Xe sub-group recurrence (16-lane sub-groups, one barrier per token) + the norm kernel, the same
/// bits as 0 on an Arc A770; gdn_recurrence takes it by default on Alchemist (STRATA_GDN_XE=0 off, =1 any Intel GPU).
void gdn_recurrence_variant(int variant, float* state, const float* h, const float* gate, const float* beta,
                            const float* z, const float* gamma, float eps, float* y, uint16_t* y16, int64_t T,
                            void* stream, int64_t ld16 = 0);
/// HIP gfx12 or opt-in gfx11 (STRATA_GDN_FUSE_GFX11=1), STRATA_GDN_CHUNKED=1 (STRATA_GDN_FUSE=0 off): gdn_conv + gdn_recurrence on the chunked matrix-core path with
/// the conv output kept as FP16 in `hbuf` (the FP32 h buffer of gdn_conv, reused).  Returns false, having launched nothing, when
/// it does not apply (unsupported arch, short prompt, unaligned stride, off): the caller then calls the two.
/// A non-null gram reports the actual H16/FP16 prep route, not a requested switch.
bool gdn_conv_recurrence_fused(float* history, const float* qkv, const float* conv_w, float* hbuf, float* state, const float* gate,
                               const float* beta, const float* z, const float* gamma, float eps, float l2eps, float* y,
                               uint16_t* y16, int64_t T, void* stream, int64_t ld16 = 0, GdnGramRoute* gram = nullptr,
                               GdnOnceRoute* decay = nullptr, GdnOnceRoute* rms = nullptr, GdnOnceRoute* conv_norm = nullptr,
                               GdnOnceRoute* v_half = nullptr, GdnScanRoute* scan = nullptr, const GdnGateWork* job = nullptr);
/// KVA (CUDA/HIP only): the same recurrence kernels as gdn_recurrence, bit for bit, without the output
/// normalization: state, h, gate, beta and the scratch `y` only.  The output projection and the gated residual
/// write have no consumer when only the state advances, and their input (z, the gate projection) is not needed
/// either.  Declared here for the CUDA build; the SYCL tree keeps its own recurrence and does not reference it.
void gdn_recurrence_state_only(float* state, const float* h, const float* gate, const float* beta, float* y,
                               int64_t T, void* stream);

// ---- MoE
/// softmax over 512, top-10 (ties to the lower id), weights renormalised over the ten (the native router).
void route(const float* logits, int32_t* ids, float* weights, int64_t T, int64_t n_expert, void* stream);
/// Expert blob (Strata pack layout, Q2_0) -> BF16 matrices: gate/up interleaved [1280, 2560], down [2560, 640].
void blob_dequant(const uint8_t* blob, uint16_t* gu16, uint16_t* down16, void* stream);
/// h16[n, r] = fp16(silu(gu[n, 2r]) * gu[n, 2r + 1])   (the interleaved expert gate/up)
void swiglu_interleaved(const float* gu, uint16_t* h16, int64_t n, void* stream);
/// the Volta prompt experts: SwiGLU of gate/up rows (gate first, or interleaved) to FP16, saturated like swiglu_interleaved
void swiglu_split_f16(const float* gu, uint16_t* h16, int64_t rows, int n_ff, bool interleaved, void* stream);
/// h16[n, r] = fp16(silu(g[n, r]) * u[n, r])   (the shared expert, gate and up separate, width 640)
void swiglu_pair(const float* g, const float* u, uint16_t* h16, int64_t n, void* stream);
/// dst[i] = src[i] for n int32s, as a kernel: either side may be mapped host memory, and the copy never waits
/// behind the copy engine's queue (the prompt path's grouping tables, while the expert stream fills it).
void copy_i32(int32_t* dst, const int32_t* src, int64_t n, void* stream);
#if defined(STRATA_USE_HIP) && defined(__linux__)
// Expand a host-validated, disjoint permutation and its inverse on one
// stream. K=8, n=tokens*8, packed two slots per word iff n <= 65536.
void expand_moe_slots(int32_t* slot, int32_t* src, const int32_t* packed, int32_t n, void* stream);
// Like two parallel copy_i32 calls, with disjoint sources/destinations.
// Returns 1 on paired launch, 0 for eligible stock control, -1 otherwise.
int copy_i32_pair(const char* flag, int32_t* dst_a, const int32_t* src_a,
                  int32_t* dst_b, const int32_t* src_b, int64_t n, void* stream);
#endif
/// dst[0, n) = src[0, n) in 16-byte loads (both 16-byte aligned; src may be mapped host memory: read over PCIe by
/// the kernel, not queued on a copy engine).
void copy_f32_wide(float* dst, const float* src, int64_t n, void* stream);
/// Few-row experts (fewrows.hpp): writes one expert's native_expert_grouped plan on the device, so no host buffer is
/// involved: rec = {u64 blob, i32 start[2] = {0, ne}, i32 n_groups = 1, i32 pad, i32 dst[ne] = o0 + i}.  1 <= ne <= 32.
void fewrows_record(void* rec, const void* blob, int ne, int o0, void* stream);
/// Gather rows: dst16[i, :] = x16[src[i], :] (n rows of `width` BF16).
void gather_rows16(const uint16_t* x16, const int32_t* src, uint16_t* dst16, int64_t n, int64_t width, void* stream);
/// bo[t, :] = shared[t, :] * sigmoid(sg[t]) + sum_k w[t, k] * D[slot[t, k], :]
void moe_combine(const float* D, const int32_t* slot, const float* w, const float* shared, const float* sg, float* bo,
                 int64_t T, void* stream, const float* row_sd = nullptr);
/// moe_combine with the expert rows as FP16 (2,560 halves a row, fused::dm_f16_used()); shared and bo 16-byte aligned.
#if defined(STRATA_USE_HIP) && defined(__linux__)
bool moe_metadata_gfx1101();
// Native Swift only: 256 experts, K=8, Wave32. One byte per selected ID,
// original FP32 probabilities, and no change to the rank/tie order.
void moe_route_swift_bytes(const float* logits, uint8_t* ids, float* weights, int64_t T, bool wave8, void* stream);
void moe_swift_shared_init(const float* shared, const float* sg, float* acc, int64_t T, void* stream);
/// Compact layer-major CSR: ordered[j] = 8 * local_row + router_rank.
/// The FP32 weight table stays in device memory, indexed by token and rank.
/// gfx1101 only; hidden 2048, K=8, Dm/acc 16-byte aligned.
void moe_scatter_device_weights(const float* Dm, const int32_t* tok, const int32_t* off,
                                const int32_t* ordered, const float* weights, int64_t n_u,
                                float* acc, void* stream);
// Return 1 after enqueue, 0 for an eligible stock control, -1 for other routes.
int moe_route_wave8(const char* flag, const float* logits, int32_t* ids, float* weights,
                    int64_t T, int64_t experts, void* stream);
int moe_combine_reuse(const char* flag, const void* Dm, const int32_t* slot, const float* w,
                      const float* shared, const float* sg, float* bo, int64_t T, void* stream, bool dm16);
#endif
void moe_combine16(const uint16_t* Dm16, const int32_t* slot, const float* w, const float* shared, const float* sg, float* bo, int64_t T,
                   void* stream);
/// Layer-major prefill (STRATA_PREFILL_LAYER_MAJOR=1): acc[t, :] = shared[t, :] * sigmoid(sg[t]) - the shared expert's
/// part of moe_combine, written before the routed experts are known.
void moe_shared_init(const float* shared, const float* sg, float* acc, int64_t T, void* stream);
/// Layer-major prefill: one expert group's rows added into the super-chunk's accumulator, per token in a fixed order
/// (deterministic, no atomics): for each u < n_u, acc[u_tok[u], :] += sum_{j in [u_off[u], u_off[u+1])} u_w[j] *
/// Dm[u_rows[j], :].  The sum runs in the group's row order, not moe_combine's k order (FP32 rounding only).
void moe_scatter_add(const float* Dm, const int32_t* u_tok, const int32_t* u_off, const int32_t* u_rows,
                     const float* u_w, int64_t n_u, float* acc, void* stream);
/// --peer-device's prompt share as sums: bo[t, :] = (sum over the k with slot[t, k] < rows_local of w[t, k] *
/// D[slot[t, k], :], in k order) + peer[t, :] + shared[t, :] * sigmoid(sg[t]).  `peer` (the peer's per-token sums)
/// may be mapped host memory.
void moe_combine_peer(const float* D, const int32_t* slot, const float* w, const float* shared, const float* sg,
                      const float* peer, int64_t rows_local, float* bo, int64_t T, void* stream);
/// sum[t, :] += wk[p] * rows[r, :] with p = pair[r], t = p / 10 (the routed pair's token), for n rows of ONE expert
/// (no token twice: launches in a fixed expert order make the sums repeatable).  After eddoursul/Strata's
/// moe_scatter_add (f8de703).
void peer_scatter_add(float* sum, const float* rows, const float* wk, const int32_t* pair, int64_t n, void* stream);
/// The same for a group of experts in one launch (a token may recur): token tok[b] adds its rows list[start[b] ..
/// start[b + 1]) in that order (the experts' order), row r at rows[r - r0]: bitwise the per-expert launches'.
/// eddoursul/Strata's moe_gather_add, with the weight looked up through the row's pair.
void peer_gather_add(float* sum, const float* rows, int64_t r0, const float* wk, const int32_t* pair, const int32_t* tok,
                     const int32_t* start, const int32_t* list, int64_t n_tok, void* stream);
/// moe_combine_peer with the peer's sums in FP16 (`peer16`, may be mapped host memory)
void moe_combine_peer16(const float* D, const int32_t* slot, const float* w, const float* shared, const float* sg,
                        const uint16_t* peer16, int64_t rows_local, float* bo, int64_t T, void* stream);
/// y = FP16 bits of x, saturated at +-65504 (the peer's sums on their way back; eddoursul/Strata 2acfac4)
void sums_to_f16(const float* x, uint16_t* y, int64_t n, void* stream);
/// dst[0, n) = FP32 of the FP16 src[0, n) (complete vector tiles and scalar tail; src may be mapped host memory)
void f16_to_f32_wide(float* dst, const uint16_t* src, int64_t n, void* stream);

// ---- QSA helpers
/// In place: x[r, :] = x[r, :] * rsqrt(mean x^2 + eps) * w  over rows of `cols` (row stride `ld`).
void rms_rows(float* x, const float* w, int64_t rows, int64_t cols, int64_t ld, float eps, void* stream);
#if defined(STRATA_USE_HIP) && defined(__linux__)
/// E-9 Swift: read-only 2048-wide embeddings and 8192-wide pooled residuals;
/// each side produces the FP16 image of rms_rows followed by to_f16.
void draft_rows_f16(const float* emb, const float* residual, const float* we, const float* wh,
                    uint16_t* en16, uint16_t* hn16, int64_t rows, float eps, void* stream);
#endif
/// NEOX rotary on the first 64 dims of each head: x [T, heads, dim] at positions pos0 + t.  The rope
/// scaling (rope_scaling.hpp) rides in as the process config - none is today's arithmetic exactly.
void rope(float* x, int64_t T, int64_t heads, int64_t dim, int64_t ld, int64_t pos0,
          const strata::kernels::RopeScaling& scaling, void* stream);
/// rms_rows + rope (+ split_q) in one pass, the same bits as the separate kernels (STRATA_QSA_FUSE_NR, default on):
/// out[t * out_ts + h * dim + d] = rope(rms(in[t * in_ts + h * in_hs + :]) * w), 64 <= dim <= 256, rotating the first
/// 64 dims at position pos0 + t.  `in` and `out` may be the same buffer.
enum class QsaRopeRowsPath { None, Staged, PairReload, SharedAngles };
#if defined(STRATA_USE_HIP) && defined(__linux__)
/// Enqueue the default native dynamic angle arithmetic into a bounded
/// FP32 image. Declines when another angle source is active.
bool enqueue_qsa_rope_chunk(QsaRopePair* out, int64_t pos0, int64_t rows,
                          const strata::kernels::RopeScaling& scaling, void* stream);
#endif
QsaRopeRowsPath rms_rope_rows(const float* in, int64_t in_ts, int64_t in_hs, float* out, int64_t out_ts, const float* w, int64_t T,
                   int64_t heads, int64_t dim, float eps, int64_t pos0, const strata::kernels::RopeScaling& scaling,
                   void* stream, QsaRopeChunk shared_angles = {});
/// q_full [T, compiled_heads, 2*head_dim] (q | gate per head) -> compact q.
void split_q(const float* q_full, float* q, int64_t T, void* stream);
/// attn[t, h, d] *= sigmoid(q_full[t, h, head_dim + d]) -> out16 (FP16 bits),
/// with an optional padded output row stride at least compiled_heads * head_dim.
void gate_attn(const float* attn, const float* q_full, uint16_t* out16, int64_t T, void* stream, int64_t ld16 = 0);

/// K and V of T consecutive cells (positions pos0..pos0+T-1; K normed and rotated) into the paged pools: FP16
/// (`k_pool`/`v_pool`) or INT8 codes + FP16 scale per 64 (`k_q`...), the decode append's arithmetic.
/// K, V: [T, 2, 256].
void kv_append(const float* K, const float* V, int64_t T, int64_t pos0, const int32_t* page_table, int64_t page_size,
               uint16_t* k_pool, uint16_t* v_pool, int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale,
               void* stream, const strata::kernels::KvHostPools* host = nullptr,
               const strata::kernels::KvHostPools* stage = nullptr, int64_t stage_page0 = 0);

#if defined(STRATA_USE_HIP)
/// Paged prefill: preserve both partial boundary pages; only fully new pages go through
/// the chunk-local DMA buffer. The caller owns at least floor(T/page_size) scratch pages.
/// Returns false without launching if this layout has no supported bulk append.
bool kv_append_paged_dma(const float* K, const float* V, int64_t T, int64_t pos0,
                         const int32_t* page_table, const strata::kernels::KvHostPools& cache,
                         const strata::kernels::KvHostPools& host, const strata::kernels::KvHostPools& stage, const strata::kernels::QsaShapes& s, void* stream);

/// n elements (whole 34-byte GGUF Q8_0 blocks) to act16, optional BF16 residual and optional
/// saturated FP16 native key in one enqueue. Outputs must be disjoint, 8-byte aligned and separate
/// from raw. No synchronization. Failure is terminal for the subbatch, not a request to re-enqueue.
bool enqueue_ple_q8_image(const uint8_t* raw, uint16_t* hi, uint16_t* lo, uint16_t* key, int64_t n, void* stream);
/// Indexed Swift Q8_0 images. Pass the entire immutable packed chunk, its token count,
/// distinct group count and subbatch start (in tokens); n still counts output elements.
bool enqueue_ple_q8_group_image(const uint8_t* slab, size_t tokens, size_t distinct, size_t start,
                                uint16_t* hi, uint16_t* lo, uint16_t* key, int64_t n, void* stream);
#endif

/// fp32 -> fp16 bits and fp32 -> bf16, n elements (the two activation images of the prompt GEMMs).
void to_f16(const float* x, uint16_t* y, int64_t n, void* stream);
void to_bf16(const float* x, uint16_t* y, int64_t n, void* stream, uint16_t* ylo = nullptr);
/// y = fp32(fp16(x)): what an FP16 store of x would read back (the FP16 indexer-key experiment)
void round_f16(const float* x, float* y, int64_t n, void* stream);
/// Expert blob -> FP16 (Q2_0 values are exact in FP16).
void blob_dequant_f16(const uint8_t* blob, uint16_t* gu16, uint16_t* down16, void* stream);

}  // namespace strata::prefill
