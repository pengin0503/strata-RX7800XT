#pragma once
#include "../glimmer/hip/glimmer_rope_phase_contract.hpp"
#include <cstdint>
#include <optional>

namespace strata::kfd {
struct RopePhaseGeometry {
    uint32_t q_heads,kv_heads,head_dim;
    bool interleaved,linear,same_theta;
};
[[nodiscard]] constexpr bool linear_qk_geometry(RopePhaseGeometry g,uint32_t rows) noexcept {
    return g.q_heads&&g.kv_heads&&g.q_heads<=256&&g.kv_heads<=256&&
        g.q_heads%g.kv_heads==0&&g.head_dim==128&&g.interleaved&&g.linear&&rows&&rows<=512;
}
struct QkCacheOnlyPlan { uint32_t rows,heads; };
[[nodiscard]] constexpr std::optional<QkCacheOnlyPlan> qk_cache_only_plan(
        bool requested,bool kernel,RopePhaseGeometry g,uint32_t rows,
        bool f32_k_live,bool cache_live) noexcept {
    if(!requested||!kernel||f32_k_live||!cache_live||!linear_qk_geometry(g,rows))return {};
    return QkCacheOnlyPlan{rows,g.q_heads+g.kv_heads};
}
// The same full IB is used for terminal generation and a shorter prefix
// view. Split only the final layer, where the caller consumes cache state
// but no Q/Gate result from a nonterminal prompt chunk.
struct QkHeadRange { uint32_t first,count; };
struct QkPrefixSplitPlan { QkHeadRange kv,q; uint32_t rows; };
[[nodiscard]] constexpr std::optional<QkPrefixSplitPlan> qk_prefix_split_plan(
        bool requested,bool kernels,RopePhaseGeometry g,uint32_t rows,
        bool final_layer,bool prefix_view) noexcept {
    if(!requested||!kernels||!final_layer||!prefix_view||rows<=1||
        !linear_qk_geometry(g,rows))return {};
    return QkPrefixSplitPlan{{g.q_heads,g.kv_heads},{0,g.q_heads},rows};
}
// One ordering protocol shared by the row and wide builders. Each
// stage completion emits the existing memory barrier. Capture the short
// dispatchable IB view only after the KV normalization/store completes.
enum class QkPrefixStage : uint8_t { KvProjection,KvNorm,QProjection,QNorm };
template<typename KvProjection,typename KvNorm,typename Publish,
         typename QProjection,typename QNorm,typename Done>
[[nodiscard]] bool emit_qk_prefix_partition(KvProjection&& kv_proj,KvNorm&& kv_norm,
        Publish&& publish,QProjection&& q_proj,QNorm&& q_norm,Done&& done) {
    if(!kv_proj())return false;
    done(QkPrefixStage::KvProjection);
    if(!kv_norm())return false;
    done(QkPrefixStage::KvNorm);
    publish();
    if(!q_proj())return false;
    done(QkPrefixStage::QProjection);
    if(!q_norm())return false;
    done(QkPrefixStage::QNorm);
    return true;
}
struct RopePhasePlan { uint32_t rows,heads; uint64_t bytes; };
[[nodiscard]] constexpr std::optional<RopePhasePlan> rope_phase_plan(
    bool requested,bool kernels,RopePhaseGeometry g,uint32_t rows,
    uint64_t phase,uint64_t capacity,uint64_t pos) noexcept {
    if(!requested||!kernels||!linear_qk_geometry(g,rows)||!g.same_theta||
       !phase||(phase&7u)||!pos||(pos&3u))return {};
    const uint64_t bytes=static_cast<uint64_t>(rows)*64*2*sizeof(float);
    if(bytes>capacity||bytes>UINT64_MAX-phase)return {};
    return RopePhasePlan{rows,g.q_heads+g.kv_heads,bytes};
}
struct alignas(8) RopePhaseBuildArgs {
    uint64_t pos,phase;
    int32_t rows;
    float theta;
};
static_assert(sizeof(RopePhaseBuildArgs)==24);
struct alignas(8) QkNormRopeSharedPhaseArgs {
    uint64_t q,k,v,q_norm,k_norm,k_cache,v_cache,pos,phase;
    int32_t rows,q_heads,kv_heads,swa_cap;
    float eps;
    uint32_t reserved{0};
};
static_assert(sizeof(QkNormRopeSharedPhaseArgs)==96);
struct alignas(8) QkNormKvOnlyArgs {
    uint64_t q,k,v,q_norm,k_norm,k_cache,v_cache,pos,phase;
    int32_t rows,q_heads,kv_heads,cap,is_swa;
    float theta,eps;
    uint32_t reserved{0};
};
static_assert(sizeof(QkNormKvOnlyArgs)==104);
struct alignas(8) QkNormSubsetArgs {
    uint64_t q,k,v,q_norm,k_norm,k_cache,v_cache,pos,phase;
    int32_t rows,q_heads,kv_heads,cap,is_swa;
    float theta,eps;
    int32_t head_first;
};
static_assert(sizeof(QkNormSubsetArgs)==104);
struct alignas(8) QkNormPhaseSubsetArgs {
    uint64_t q,k,v,q_norm,k_norm,k_cache,v_cache,pos,phase;
    int32_t rows,q_heads,kv_heads,swa_cap;
    float eps;
    int32_t head_first;
};
static_assert(sizeof(QkNormPhaseSubsetArgs)==96);
} // namespace strata::kfd
