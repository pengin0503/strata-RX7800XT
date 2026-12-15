#pragma once
#include "strata/core/moe_wave_plan.hpp"
#include <cstdint>

namespace strata::kernels {
using strata::core::Gfx11MoeDedupWavePlan;
using strata::core::build_gfx11_moe_dedup_wave_plan;

// Configure before constructing/capturing sessions. Existing captures keep their
// selected kernels; changing this flag does not rewrite an existing graph.
void native_moe_combine_set_enabled(bool enabled);
bool native_moe_combine_enabled();

/// Lock-free runtime toggle for the gfx1101 Wave32 deduplicated grouped MoE path
/// (`STRATA_GFX11_MOE_DEDUP_WAVE`, default ON on gfx1101 / AMD HIP).
bool gfx11_moe_dedup_wave_enabled() noexcept;
/// Override the cached `STRATA_GFX11_MOE_DEDUP_WAVE` state (`-1` resets to env/default, `0` off, `1` on).
void gfx11_moe_dedup_wave_set_enabled(int mode) noexcept;

/// Device-side dispatch view corresponding to a `Gfx11MoeDedupWavePlan` over a verify window (T=1..5).
struct Gfx11MoeDedupDispatchView {
    const int32_t* grp_start = nullptr;   // [n_groups + 1] CSR offsets into compact entry arrays
    const int32_t* n_groups = nullptr;    // device scalar: unique active expert count across verify window
    const int32_t* ent_tok = nullptr;     // [total_entries] token index in [0, n_tokens)
    const int32_t* ent_dst = nullptr;     // [total_entries] flat slot token * top_k + rank
    int32_t n_tokens = 0;                 // T in [1, 5] for speculative verify window
    int32_t top_k = 0;                    // routed top-k (1..16)
    int32_t persistent_blocks_y = 0;      // clamped persistent grid.y (<= 60 on gfx1101)
};

// Pinned CUDA weighted-reduction contract for one token, k in [1, 15].
// The backend fuses k=2..15; k=1 is its ordinary multiply/contiguous/add path.
// parts: k contiguous F32 rows of n_embd; weights: k F32 values. The first
// product rounds to F32, following products accumulate with FMA in expert order,
// and optional shared is added once afterward. Shared is not router weighted.
// Requires a nonnull ordered stream and disjoint output. No allocation or sync.
void native_moe_combine(const float* parts, const float* weights, const float* shared,
                        float* output, int64_t n_embd, int64_t k, void* stream);
/// n_tok rows (parts [n,k,N], weights [n,k], shared/output [n,N]) in one launch, each as the single call.
/// 143-amdk: native_moe_combine_multi with moe_hit_add folded in: for the rows listed in dst[0, *count) (entry index = token * k + expert,
/// relative to `parts` and `hits`) the expert's part is parts + hits (the add moe_hit_add made in place), then the combine as before.
/// Only the k = 10 vec4 case; `native_moe_combine_hits_supported` says whether a call may use it.
bool native_moe_combine_hits_supported(const float* parts, const float* shared, const float* output, int64_t n_embd, int64_t k, int n_tok);
void native_moe_combine_multi_hits_added(const float* parts, const float* hits, const int32_t* dst, const int32_t* count,
                                         const float* weights, const float* shared, float* output, int64_t n_embd, int64_t k,
                                         int n_tok, void* stream);
/// Read CPU-owned ranks directly from mapped host output and GPU-owned ranks
/// from hits. Requires the same hit-list contract as hits_added, but no copied
/// parts buffer. Caller has waited on the CPU flag and ordered GPU producers.
void native_moe_combine_multi_rank_direct(const float* cpu, const float* hits, const int32_t* dst, const int32_t* count,
                                          const float* weights, const float* shared, float* output, int64_t n_embd, int64_t k,
                                          int n_tok, void* stream);
void native_moe_combine_multi(const float* parts, const float* weights, const float* shared, float* output,
                              int64_t n_embd, int64_t k, int n_tok, void* stream);
/// STRATA_VERIFY_RESIDENT: the same, reading every part as `0.0f + hit[i]` - bitwise what a zeroed part row plus
/// moe_hit_add (parts += hit) gave, without the zero fill and the add launch.
void native_moe_combine_multi_hits(const float* hits, const float* weights, const float* shared, float* output,
                                   int64_t n_embd, int64_t k, int n_tok, void* stream);
/// S26 STRATA_LFUSE: the same with `shared` unscaled and shared_gate[t] the shared expert's raw gate logit: the
/// row is scaled by sigmoid(shared_gate[t]) here, bitwise what shared_expert_multi's sigmoid + scale gave.
void native_moe_combine_multi_hits_gated(const float* hits, const float* weights, const float* shared,
                                         const float* shared_gate, float* output, int64_t n_embd, int64_t k, int n_tok,
                                         void* stream);
/// gfx1101 Wave32 deduplicated verify-window combine: gathers compact per-entry outputs
/// `[total_entries, n_embd]` ordered by deduplicated expert group and accumulates each token's
/// routed outputs in exact rank order `0..top_k-1` (first product rounded, subsequent FMAs).
void native_moe_combine_dedup_wave32(const float* dedup_outputs, const Gfx11MoeDedupDispatchView& view,
                                     const float* weights, const float* shared, float* output,
                                     int64_t n_embd, void* stream, const float* shared_gate = nullptr);
}
