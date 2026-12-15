#pragma once
#include <cstdint>

namespace strata::kernels {
// Configure before session capture. Existing graphs retain their selected kernels.
// This experiment is off by default and does not modify the legacy router.
void native_router_set_enabled(bool enabled);
bool native_router_enabled();

// Pinned CUDA topk-moe contract for ONE token, 512 experts, top 10, softmax,
// no selection bias, lower normalization clamp 2^-14, and scale 1.
// Reads 512 finite F32 logits; writes 10 I32 IDs and 10 F32 weights. Equal
// computed probabilities select the lower expert index. All spans must be
// four-byte aligned and outputs disjoint from each other and the input.
// Requires a nonnull ordered CUDA stream. No allocation or synchronization.
void native_router_top10(const float* logits, int32_t* ids, float* weights, void* stream);
/// n_tok rows at once (logits [n,512], ids/weights [n,10]); each row exactly as the single call.
void native_router_top10_multi(const float* logits, int32_t* ids, float* weights, int n_tok, void* stream);
/// The same contract for a model family's (experts, top-k): 512 / 10 (Flash-Next: the two calls above, unchanged) and
/// 256 / 8 (Qwen3.6-35B-A3B).  logits [n_tok, n_expert], ids / weights [n_tok, k].  CUDA / HIP.
bool native_router_topk_supported(int n_expert, int k);
void native_router_topk(const float* logits, int32_t* ids, float* weights, int n_expert, int k, int n_tok, void* stream);
/// Lane 14 (Shelf Issue #30 port): fused Wave32 256-expert top-8 softmax router + resident/hits group plan
/// in a single kernel launch for n_tok in [1, 16]. Bit-identical routing arithmetic to native_router_topk(256, 8)
/// and identical plan buffer layout (`pl`) to resident_plan / resident_hits_plan, replacing the O(n^2) scan with
/// an O(1) LDS bitmask + Wave32 __popc/__ballot prefix scan.
/// When `all_resident == true`, behaves as native_router_topk + resident_plan (sets *skip = ring or *plan_err = 1).
/// When `all_resident == false`, behaves as native_router_topk + resident_hits_plan.
void native_router_plan_256_k8_shelf(const float* logits, int32_t* ids, float* weights, int n_tok,
                                     const int32_t* res, const uint8_t* cache_base,
                                     const unsigned long long* slot_off, long long blob,
                                     int32_t* pl, long long capx, bool all_resident,
                                     uint32_t* skip, uint32_t ring, volatile uint32_t* plan_err,
                                     void* stream);
/// Returns true when STRATA_SHELF_MOE_OPT is enabled (default ON on gfx1101, opt-out via STRATA_SHELF_MOE_OPT=0).
bool native_router_shelf_moe_opt_enabled() noexcept;
#if defined(STRATA_USE_HIP)
/// Swift only: [n,256] logits, [n,8] IDs and weights, [256] resident slots.
/// Optional four-counter block as for native_route_resident below.
void native_swift_route_resident(const float* logits, int32_t* ids, float* weights, const int32_t* res_layer,
                                 int n_tok, float margin, unsigned long long* stats, void* stream);
#endif
/// STRATA_ROUTE_RESIDENT: swap non-resident tail-rank experts for resident ones within `margin` logits (see the .cu).
/// `stats` is nullptr or 4 device uint64 counters: tail entries seen, swaps, non-resident before, non-resident after.
void native_route_resident(const float* logits, int32_t* ids, float* weights, const int32_t* res_layer, int n_tok, float margin,
                           int rank_lo, int rank_hi, unsigned long long* stats, void* stream);
}
