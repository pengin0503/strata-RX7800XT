// include/strata/kernels/router_top10.hpp - the MoE router, host-callable (P2.S2).
//
// logits (n_tokens, n_expert) -> the top-k experts per token with renormalised weights.  Semantics are
// `ref/moe.py::router`'s: softmax over ALL experts, stable descending argsort (ties break by index), gather,
// then renormalise with ggml's 2**-14 lower clamp. HIP experiment STRATA_HIP_ROUTER_LOGIT_FIRST=1
// (65..256 experts, k <= 32) instead ranks logits before rounding and can change IDs and weights.
// STRATA_HIP_ROUTER_OLD still forces the portable path. The variant test API ignores both flags.
//
// The BF16 GEMV that PRODUCES the logits is a separate kernel and is not here; this handles the routing only,
// which is why `logits` is taken as an f32 buffer the caller has already filled.
#pragma once

#include <cstdint>

namespace strata::kernels {

// `stream` may be null, in which case the call synchronises before returning.  `ids` is (n_tokens, k) int32 and
// `weights` is (n_tokens, k) f32, both device pointers.  k must be <= 64.
void router_top10(const float* logits, int n_tokens, int n_expert, int k, int* ids, float* weights,
                  void* stream);

/// Tests (S6, HIP only): one router kernel by name - 0 the portable kernel, 1 the AMD fast kernel (the default there
/// for 64 < n_expert <= 512, k <= 32; bitwise the same results), 2 the fast kernel forced onto its serial-sum path.
/// False (nothing launched) on CUDA builds or outside that geometry.
bool router_top10_variant(const float* logits, int n_tokens, int n_expert, int k, int* ids, float* weights,
                          void* stream, int variant);

// Opt-in (STRATA_FUSE_ROUTER_PLAN=1): fused Wave32 router_top10 + all-resident MoE plan in a single launch.
// Eliminates one launch per resident layer (n_tokens <= 8, 65..256 experts, k <= 10).
// For the multi-WGP route, arrivals is one zero-initialized device word owned
// by this plan workspace. All launches using that workspace must be ordered;
// concurrently executable plans must have distinct words, including in graphs.
bool router_fuse_plan_enabled();
bool router_top10_resident_plan(const float* logits, int n_tokens, int n_expert, int k,
                                int* ids, float* weights,
                                const int32_t* res_layer, const uint8_t* cache_base,
                                const unsigned long long* slot_off, long long blob,
                                int32_t* plan, long long capx, uint32_t* plan_err,
                                uint32_t* arrivals, void* stream);

// Existing Wave32 router, one Swift T1 token, and its all-resident plan.
struct SwiftRouterT1Plan {
    const int32_t* res_layer = nullptr;
    const uint8_t* cache_base = nullptr;
    const unsigned long long* slot_off = nullptr;
    long long blob = 0;
    int32_t* plan = nullptr;
    long long capx = 0;
    uint32_t* plan_err = nullptr;
    bool used = false;
};
// False = untouched, caller must use the regular router and plan.
bool try_swift_router_t1_plan(const float* logits, int32_t* ids, float* weights,
                              int64_t n_expert, int64_t k, const SwiftRouterT1Plan& plan, void* stream);

}  // namespace strata::kernels
